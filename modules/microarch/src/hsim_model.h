// hsim_model.h — Shared data structures and CDNA3/CDNA4 data-plane microarchitecture model (HSIM_HD for CPU & CUDA).
#pragma once
#define HSIM_VERSION "2.9"
#include <cstddef>
#include <cstdint>
#include <type_traits>
#ifndef __CUDACC__
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#endif
#include "hsim_calibration.h"

#if defined(__CUDACC__)
#define HSIM_HD __host__ __device__
#else
#define HSIM_HD
#endif

namespace hsim {

constexpr uint32_t INF32   = 0xFFFFFFFFu;
constexpr uint32_t NO_CTX  = 0xFFFFFFFFu;
constexpr uint64_t NO_TAG  = ~0ull;
constexpr int kMaxXgmiCredits = 512;

enum Stage : uint8_t { ST_L2 = 0, ST_NOC = 1, ST_XGMI_REQ = 2, ST_IC = 3, ST_HBM = 4, ST_NOC_RSP = 5, ST_LINK = 6, ST_DONE = 7, ST_JOIN = 8 };
constexpr int kNumStages = 7;

enum LdsWidth : uint32_t {
  LDS_B32   = 0u,  // 2 passes x 32 lanes (4B/lane)
  LDS_B64   = 1u,  // 4 passes x 16 lanes (8B/lane, 2 banks/lane)
  LDS_R128  = 2u,  // ds_read_b128: 8 CDNA3 non-contiguous 8-lane phase groups (16B/lane)
  LDS_W128  = 3u   // ds_write_b128: 8 contiguous 8-lane phase groups (16B/lane)
};
enum MemPattern : uint8_t {
  PAT_COALESCED = 0u,
  PAT_STRIDED   = 1u,
  PAT_GATHER    = 2u,
  PAT_BROADCAST = 3u,
};

inline uint32_t lds_aux(uint32_t word_stride, LdsWidth w = LDS_B32,
                        uint8_t pat = PAT_COALESCED, uint8_t gather_k = 0u) {
  return (word_stride & 0xFFFFu)
       | (((uint32_t)w & 0x3u) << 16)
       | (((uint32_t)pat & 0x3u) << 18)
       | (((uint32_t)gather_k & 0x3Fu) << 20);
}
inline MemPattern lds_pattern(uint32_t aux) { return (MemPattern)((aux >> 18) & 0x3u); }
inline uint8_t lds_gather_k(uint32_t aux) { return (uint8_t)((aux >> 20) & 0x3Fu); }

enum MemFlags : uint8_t {
  MEM_NONE = 0u,
  MEM_SC0  = 1u << 0,  // Scope bit 0 (group/device): bypass L1 (TCP)
  MEM_SC1  = 1u << 1,  // Scope bit 1 (device/system): bypass L1 + cross-XCD coherence probe
  MEM_NT   = 1u << 2,  // Non-Temporal: bypass L1 + streaming immediate-evict in L2 & MALL
  MEM_PARTIAL = 1u << 3,  // Partial-line store (strided or masked EXEC): requires L2 RMW
};

// Orthogonal AMD CDNA3/CDNA4 Page Table Entry (PTE) Memory Type (bits 4..6 of flags, zero ABI overhead).
// Decouples physical memory caching/coherence domain from untouched ISA modifiers (sc0/sc1/nt).
enum MemMtype : uint8_t {
  MTYPE_AUTO = 0u,  // Legacy default (local WB, remote NC)
  MTYPE_RW   = 1u,  // Local Read-Write (coarse-grain write-back cacheable)
  MTYPE_CC   = 2u,  // Local Cache-Coherent (fine-grain write-through, bypass L1, NEVER remote)
  MTYPE_NC   = 3u,  // Remote Non-Coherent (coarse-grain P2P, cacheable in remote MALL unless NT)
  MTYPE_UC   = 4u,  // Remote/Sync Uncached (fine-grain bypass L1, local L2, AND remote MALL)
};
static constexpr uint8_t MEM_MTYPE_SHIFT = 4u;
static constexpr uint8_t MEM_MTYPE_MASK  = 0x70u;
HSIM_HD inline MemMtype mem_mtype(uint8_t flags) {
  return (MemMtype)((flags & MEM_MTYPE_MASK) >> MEM_MTYPE_SHIFT);
}
HSIM_HD inline uint8_t pack_mtype(uint8_t flags, MemMtype mt) {
  return (uint8_t)((flags & ~MEM_MTYPE_MASK) | (((uint8_t)mt & 0x7u) << MEM_MTYPE_SHIFT));
}
inline uint32_t mem_aux(uint32_t line_stride = 1u, uint8_t flags = MEM_NONE,
                        uint8_t pat = PAT_COALESCED, uint8_t gather_k = 0u) {
  return (line_stride & 0xFFFFu)
       | (((uint32_t)pat & 0x3u) << 16)
       | (((uint32_t)gather_k & 0x3Fu) << 18)
       | ((uint32_t)flags << 24);
}
inline uint32_t mem_stride(uint32_t aux) {
  uint32_t s = aux & 0xFFFFu;
  return s ? s : 1u;
}
inline MemPattern mem_pattern(uint32_t aux) { return (MemPattern)((aux >> 16) & 0x3u); }
inline uint8_t mem_gather_k(uint32_t aux) { return (uint8_t)((aux >> 18) & 0x3Fu); }
inline uint8_t mem_flags(uint32_t aux) { return (uint8_t)((aux >> 24) & 0xFFu); }

// ------------------------------------------------------------------ config
struct Config {
  // ---- topology
  int num_gpu = 8;
  bool sym = true;
  int xcd_per_gpu = 2, cu_per_xcd = 4, waves_per_cu = 8;
  int gpu_shift = 40;
  // ---- latencies (cycles)
  int l1_lat = 28, noc_lat = 30, l2_lat = 50, fabric_lat = 40, ic_lat = 60;
  int link_lat = 300, link_burst = 8;
  int hbm_row_hit = 40, hbm_row_miss = 100, hbm_burst = 4;
  double hbm_burst_exact = 0.0;  // >0: fractional cycles/line per HBM channel (1/16-cycle precision)
  int smem_lat = 30, smem_atomic_extra = 12, alu_lat = 4, mma_lat = 32, mma_interval = 16;
  int salu_lat = 4, sl1_lat = 50, sfu_lat = 16, sfu_interval = 16;
  // ---- geometry
  int line_bytes = 128;
  int l1_sets = 64, l1_ways = 4;
  int l2_sets = 2048, l2_ways = 16;
  int ic_sets = 128, ic_ways = 16;
  int hbm_channels = 8, hbm_banks = 16, row_lines = 16;
  int window = 0;
  // ---- ISA / issue model
  int isa = 0;
  int simd_per_cu = 4, wave_size = 64, lds_banks = 32;
  int mfma_dep_extra = 2;
  // ---- v0.5 / v0.6 fidelity knobs (0 = off = exact v0.4 "toy" behaviour)
  int l1_cpl = 0;
  int l1_mshr = 0;
  int l2_channels = 0;
  int l2_ch_cycles = 1;
  int l2_mshr = 0;
  int ic_ch_cycles = 0;
  int hbm_timing = 0;
  int hbm_ctrl = 0, tCL = 0, tRCD = 0, tRP = 0, tCCD = 0, tREFI = 0, tRFCpb = 0;
  int tWTR = 0;
  int link_wr = 0;
  // ---- v0.7 high-fidelity CDNA3 knobs
  int tlb_en = 0;
  int utcl1_entries = 0, utcl1_miss_lat = 0;  // Per-CU TCP UTCL1 (16-entry FA, +20 clk to UTCL2)
  int tlb_sets = 1024;
  int tlb_ways = 16;
  int page_shift = 12;
  int tlb_miss_lat = 99;
  int hbm_fsm = 0;
  int hbm_bg = 4;
  int tCCD_L = 6;
  int tRRD_S = 5;
  int tRRD_L = 8;
  int tFAW = 24;
  int tRTW = 14;
  int tRAS = 0, tWR = 0;
  int l2_wb = 0;
  int l2_wb_cycles = 2;
  int mfma_coexec = 0;
  int mfma_fwd_extra = 0;
  int mfma_valu_extra = 6;
  int mfma_port_cyc = 4;
  // ---- v0.8 CDNA3 IO-centric knobs
  int vmem_q_cap = 0;
  int l1_wt_inval = 0;
  int cp_async_l1 = 0;
  int l2_wr_cycles = 0;
  int l2_atomic_cycles = 0;
  int l2_iod_cycles = 0;
  int coh_probe_lat = 0;
  int nps_mode = 0;
  int xcd_per_iod = 2;
  int cdna_gen = 3;             // 3 = CDNA3 (gfx942), 4 = CDNA4 (gfx950)
  int iod_hop_lat = 0;
  // ---- v0.9 AITER-diagnosed mechanism knobs (0 = off = exact v0.8 behaviour)
  int occ_en = 0;               // 1 = SPI CU-first dispatch + hardware VGPR/LDS occupancy cap
  int vgprs_per_simd = 512;     // CDNA3/CDNA4 unified arch VGPR+AGPR file per SIMD
  int sgprs_per_simd = 800;     // CDNA3/CDNA4 SGPR file per SIMD (~800 regs, 16-SGPR alloc granule)
  int barrier_slots_per_cu = 16;// CDNA3/CDNA4 hardware WG barrier slots per CU
  int lds_size_bytes = 65536;   // 64 KB on CDNA3 (gfx942), 160 KB (163840 B) on CDNA4 (gfx950)
  int l1_wr_cpl = 0;            // TCP write cycles/line (2 = 64 B/clk vs l1_cpl=1 128 B/clk read)
  int l1_vgpr_cpl = 0;          // CU TD->VGPR return port (2 clk/128B = 64 B/clk/CU; CP_ASYNC bypasses)
  int l2_wb_alloc = 0;          // 1 = write-back L2 write-no-read-allocate for coalesced stores
  int l2_wb_ic = 0;             // 1 = emit real REQ_WB to IC/HBM on dirty L2 eviction
  int ic_xiod_cycles = 0;       // extra MALL slice cycles on cross-IOD fabric ingress
  int ic_atomic_cycles = 0;     // MALL/IOD atomic RMW pipeline serialization (system-scope grid_sync/xgpu_barrier)
  int dir_inval_base = 0;       // Physical probe-filter coherence invalidation latency across IF (active when cycle_mode || noc_flit_en)
  double tdp_watts = 0.0;       // >0 = SMU TDP power envelope (750W on MI300X) for DVFS clock
  int launch_cyc = 0;           // hardware CP/ACE kernel dispatch + L2 flush overhead cycles
  int hbm_wr_batch = 0;         // UMC write-drain batch size (16 on MI300X HBM3) amortizing tRTW/tWTR
  // ---- v1.0 8-GPU MI300X xGMI3 Infinity Fabric interconnect knobs (0 = off = legacy ST_LINK)
  int xgmi_en = 0;              // 1 = 5-stage bidirectional xGMI3 with flit/FEC framing & credit flow control
  double xgmi_raw_gbs = 64.0;   // raw unidirectional PHY rate per xGMI3 link (16 lanes x 32 GT/s = 64 GB/s)
  int xgmi_prop_lat = 945;      // one-way SerDes + RS-FEC + UBB trace propagation latency (~450 ns @ 2.1 GHz)
  int xgmi_credits = 512;       // TX link-layer credit window (512 x 128B = 64 KB > 1 us BDP)
  int xgmi_data_wire_bytes = 170; // 128B payload + 32B IF hdr/CRC + 6.25% RS-FEC parity
  int xgmi_ctrl_wire_bytes = 34;  // 32B 1-flit req/ack + 6.25% RS-FEC parity
  int xgmi_ack_piggy_bytes = 6;   // amortized reverse coalesced credit/ack wire bytes under bidirectional load
  int xgmi_iod_map = 0;         // 1 = map 7 xGMI links across 4 IODs (2,2,2,1) with on-package cross-IOD hops
  // ---- P2 remote atomic / one-sided sync knobs
  int atomic_if_exec_cyc = 0;   // Infinity Fabric atomic RMW execution cycles at the home endpoint (0 = off)
  int granularity_coarse = 0;   // 1 = coarse-grained memory: system-scope atomics downgrade to device scope
  // ---- P3-A SDMA offload engine knobs (0 = off)
  int sdma_doorbell_cyc = 0;    // doorbell -> engine start latency
  int sdma_ctrl_cyc = 0;        // stage 1: command ring write overhead
  int sdma_tlb_cyc = 0;         // stage 3a: src+dst address translation / TLB lookup
  int sdma_signal_cyc = 0;      // stage 4: completion signal/atomic delivery
  double sdma_bw_gbs = 0.0;     // per-GPU SDMA engine payload bandwidth (0 = derive from xGMI/HBM)
  int sdma_queue_depth = 64;    // outstanding SDMA commands per GPU engine
  int sdma_engines = 16;        // SDMA engines per GPU (MI300X=16, MI350 parameterized)
  int nuna_iods = 0;            // 0 = off; 2 = CDNA4 MI355X, 4 = CDNA3 MI300X
  int nuna_port_hash = 0;       // 0 = low_bits_baseline, 1 = locality_aware, 2 = xcd_peer_affinity
  int nuna_nps = 1;             // 1 = NPS1, 2 = NPS2, 4 = NPS4
  int nuna_hop_cyc = 60;        // cycles per cross-IOD on-package hop
  int nuna_iod_queue_en = 0;    // 1 = model per-(GPU,IOD) egress port queueing & XCD-origin IO counters
  int remote_lat_stats = 0;     // 1 = record remote request latency distribution P50/P99/Max
  int zero_io_limit = 0;        // 1 = extreme self-check: zero fabric/HBM/IC delay
  int force_peer_local = 0;     // 1 = ablation self-check: rewrite peer accesses to local GPU
  // ---- P0-3 explicit transport domain timing (used when --fabric-topology is absent for rdma, or always for host)
  int fabric_topo_en = 0;       // 1 when TopologyFabric route table handles inter-node RDMA
  int rdma_lat = 4200;          // ~2.0 us one-way inter-node RDMA fabric latency @ 2.1 GHz
  int rdma_line_cyc = 6;        // serialized line occupancy per 128B RDMA transfer
  int host_pcie_lat = 1800;     // ~860 ns one-way PCIe Gen5 host pinned latency @ 2.1 GHz
  int host_pcie_line_cyc = 5;   // serialized line occupancy per 128B PCIe Gen5 transfer
  double freq_ghz = 2.1;
  // ---- v2.0 HeteroSim-Cycle (gem5 / GPGPU-Sim parity) knobs (0 = off = exact v1.8 fast mode)
  bool backend_serial = false;  // true = force serial CpuBackend::advance (for A/B bit-exact checks)
  // ---- Layer 2 opt-in controlled <=1% micro-loss acceleration (ALL default OFF -> 100% bit-exact)
  bool steady_early_stop = false;    // M1: steady-state loop/window early stop
  uint32_t adaptive_xcd_scale = 1;   // M2: representative XCD reduction factor (1, 2, 4, 8)
  double fast_window_mult = 1.0;     // M4: fast window multiplier (1.0 <= mult <= 2.0)
  int cycle_mode = 0;           // 1 = 6-stage cycle-accurate CU pipeline + Operand Collector + RAW/WAW scoreboard
  int rf_banks = 4;             // per-SIMD VGPR/AGPR register file banks (CDNA3/4 = 4 banks)
  int oc_units = 16;            // per-CU Operand Collector units (GPGPU-Sim opndcoll_rfu_t)
  int ibuf_entries = 8;         // per-wave instruction buffer depth (CDNA3/4 128B IBuffer)
  int branch_flush_lat = 4;     // taken branch fetch-to-resolve pipeline flush penalty (cycles)
  int sqc_en = 0;               // [M2] shared 64 KB 8-way SQC I-Cache (CDNA3/4 official spec)
  int sqc_sets = 128;           // 128 sets x 8 ways x 64B = 64 KB per 2 CUs
  int sqc_ways = 8;
  int sqc_prefetch = 0;         // SQC next-line hardware stream prefetcher depth (CDNA3/4 = 2 lines)
  int sl1_en = 0;               // [M2] shared 16 KB 4-way Scalar L1 Cache
  int noc_flit_en = 0;          // [M3] Flit-level 2x2 IOD Ring NoC routing (ST_NOC)
  int noc_sdf_lanes = 4;        // Parallel 128B/clk SDF channels per directed IOD link (CDNA3=4, CDNA4=8)
  int hbm_frfcfs_en = 0;        // [M3] Out-of-order FR-FCFS HBM3 Read/Write Queue controller
  int hbm_frfcfs_max_hits = 16; // FR-FCFS max consecutive row hits per bank (anti-starvation)
  // ---- Architectural latency snapshot (restored verbatim by --no-cal)
  int arch_noc_lat = 30;
  int arch_l2_lat = 50;
  int arch_fabric_lat = 40;
  int arch_hbm_ctrl = 0;
  int arch_coh_probe_lat = 0;
  int arch_launch_cyc = 0;
  int arch_xgmi_ack_piggy_bytes = 0;
  // ---- Separated empirical calibration parameters (loaded via --cal-file or disabled via --no-cal)
  CalibrationConfig cal;

  // ---- derived
  HSIM_HD int sim_gpus() const { return sym ? 1 : num_gpu; }
  HSIM_HD int cus_per_gpu() const { return xcd_per_gpu * cu_per_xcd; }
  HSIM_HD int n_xcd() const { return sim_gpus() * xcd_per_gpu; }
  HSIM_HD int n_cu() const { return sim_gpus() * cus_per_gpu(); }
  HSIM_HD int n_waves() const { return n_cu() * waves_per_cu; }
  HSIM_HD int n_iod() const {
    int d = (xcd_per_iod > 0) ? (xcd_per_gpu / xcd_per_iod) : 1;
    return d > 0 ? d : 1;
  }

  HSIM_HD int hbm_min() const { return hbm_timing ? tCL + hbm_burst + hbm_ctrl : hbm_row_hit + hbm_burst; }
  HSIM_HD int lookahead() const {
    return ((sqc_en || sl1_en) ? 0 : l1_lat) + 2 * noc_lat + l2_lat;
  }
  HSIM_HD int eff_window() const {
    int la = lookahead();
    if (xgmi_en && xgmi_prop_lat > 0 && xgmi_prop_lat < la) la = xgmi_prop_lat;
    return (window > 0 && window < la) ? window : la;
  }
  bool validate() const {
    bool ok = true;
    auto err = [&](const char* msg) { std::fprintf(stderr, "ERROR: invalid Config: %s\n", msg); ok = false; };
    auto warn = [&](const char* msg) { std::fprintf(stderr, "WARN: Config: %s\n", msg); };
    if (num_gpu <= 0) err("num_gpu must be > 0");
    if (xcd_per_gpu <= 0) err("xcd_per_gpu must be > 0");
    if (cu_per_xcd <= 0) err("cu_per_xcd must be > 0");
    if (waves_per_cu <= 0) err("waves_per_cu must be > 0");
    if (l1_sets <= 0 || l1_ways <= 0) err("l1_sets and l1_ways must be > 0");
    if (l2_sets <= 0 || l2_ways <= 0) err("l2_sets and l2_ways must be > 0");
    if (ic_sets <= 0 || ic_ways <= 0) err("ic_sets and ic_ways must be > 0");
    if (hbm_channels <= 0 || hbm_banks <= 0) err("hbm_channels and hbm_banks must be > 0");
    if (row_lines <= 0) err("row_lines must be > 0");
    if (hbm_bg < 0) err("hbm_bg must be >= 0");
    if (xcd_per_iod <= 0) err("xcd_per_iod must be > 0");
    if (line_bytes <= 0 || (line_bytes & (line_bytes - 1)) != 0) err("line_bytes must be a positive power of 2");
    if (window < 0) err("window must be >= 0");
    if (n_cu() > 16384) err("total CUs exceeds 14-bit gseq encoding limit (16384)");
    if (n_xcd() >= 4095) err("total XCDs exceeds 12-bit ctx_id encoding limit (4094)");
    if (lds_banks <= 0 || lds_banks > 64) err("lds_banks must be in 1..64");
    if (simd_per_cu <= 0 || simd_per_cu > 4) err("simd_per_cu must be in 1..4");
    if (!(freq_ghz > 0.0)) err("freq_ghz must be > 0");
    if (gpu_shift <= 0 || gpu_shift >= 64) err("gpu_shift must be in 1..63");
    if (l1_lat < 0 || noc_lat < 0 || l2_lat < 0 || fabric_lat < 0 || ic_lat < 0 || xgmi_prop_lat < 0)
      err("memory hierarchy latencies (l1/noc/l2/fabric/ic/xgmi_prop) must be >= 0");
    if (eff_window() <= 0) err("eff_window() must be > 0 (check noc_lat, l2_lat, l1_lat, xgmi_prop_lat)");
    if (sqc_en && (sqc_sets <= 0 || sqc_ways <= 0)) err("sqc_sets and sqc_ways must be > 0 when sqc_en=1");
    if (cycle_mode && rf_banks <= 0) err("rf_banks must be > 0 when cycle_mode=1");
    if (cycle_mode && oc_units <= 0) err("oc_units must be > 0 when cycle_mode=1");
    if (cycle_mode && ibuf_entries <= 0) err("ibuf_entries must be > 0 when cycle_mode=1");
    if (xgmi_en && xgmi_prop_lat <= 0) err("xgmi_prop_lat must be > 0 when xgmi_en=1");
    if (xgmi_en && xgmi_credits > kMaxXgmiCredits) warn("xgmi_credits exceeds kMaxXgmiCredits (512) and will be clamped");
    if (l2_mshr && l2_channels <= 0) warn("l2_mshr=1 with l2_channels=0 (per-set serialization)");
    if (adaptive_xcd_scale != 1u && adaptive_xcd_scale != 2u &&
        adaptive_xcd_scale != 4u && adaptive_xcd_scale != 8u)
      err("adaptive_xcd_scale must be one of 1, 2, 4, 8");
    if (!(fast_window_mult >= 1.0 && fast_window_mult <= 2.0))
      err("fast_window_mult must satisfy 1.0 <= mult <= 2.0");
    return ok;
  }
  HSIM_HD uint32_t min_arrival(int s) const {
    uint32_t m0 = (uint32_t)(((sqc_en || sl1_en) ? 0 : l1_lat) + noc_lat);
    uint32_t m1 = m0 + (uint32_t)(l2_lat + fabric_lat);
    switch (s) {
      case ST_L2: return m0;
      case ST_NOC: return m1;
      case ST_XGMI_REQ: return m1;
      case ST_IC: return m1;
      case ST_HBM: return m1 + (uint32_t)ic_lat;
      case ST_NOC_RSP: return m1 + (uint32_t)ic_lat;
      default: return m1 + (uint32_t)ic_lat;
    }
  }
};

// ------------------------------------------------------------ trace format
enum Op : uint8_t {
  OP_ALU = 0,
  OP_LD,
  OP_ST,
  OP_CP_ASYNC,
  OP_MMA,
  OP_LDS,
  OP_EXIT,
  OP_WAITCNT,
  OP_BARRIER,
  OP_SALU,
  OP_SMEM,
  OP_SFU,
  OP_ATOMIC,
  OP_SETPRIO,
  OP_LDS_ATOMIC,
  OP_BRANCH,
  OP_CBRANCH,
  OP_NOP,
  OP_SDMA,        // SDMA engine put (offload copy, does not occupy CU issue slots)
  OP_SDMA_QUIET,  // wait until this GPU's SDMA engine drained all outstanding puts
  OP_SDMA_BCST,   // SDMA broadcast copy (1 source read, 2 destinations)
  OP_SDMA_ATOMIC, // SDMA completion/signaling atomic op
  OP_FENCE,       // explicit memory fence (scope=wg|agent|system, sem=acq|rel|acq_rel)
  OP_CLAIM_TICKET,// persistent kernel atomic ticket role claim
  OP_CLAIM_TILE,  // persistent kernel atomic dynamic tile claim
  OP_PHASE        // zero-cycle instruction-stream phase marker for hardware-timer timelines
};

enum ExecFlags : uint8_t {
  EXEC_DIV = 1u << 0,         // divergent branch
  EXEC_RECONV = 1u << 1,      // reconverge point
  EXEC_VC_BULK = 1u << 2,     // 0 = VC_LATENCY (decode/sync), 1 = VC_BULK (SDMA/KV)
  EXEC_DOM_SHIFT = 3u,        // bits 3..5 encode explicit MemDomain (0..4)
  EXEC_DOM_MASK = 0x7u << 3u,
  EXEC_WG_UNIFORM = 1u << 6,  // workgroup-uniform probabilistic branch (shared seed across WG waves)
};

enum MemDomain : uint8_t {
  DOM_AUTO = 0,
  DOM_LOCAL = 1,
  DOM_XGMI = 2,
  DOM_RDMA = 3,
  DOM_HOST = 4,
};

// Canonical 7+1 semantic memory classes (3-bit IDs matching ptr_taint.py MEM_CLASS_IDS).
enum MemClass : uint8_t {
  MC_ACT = 0u,
  MC_WEIGHT = 1u,
  MC_MOE_WEIGHT = 2u,
  MC_KV_CACHE = 3u,
  MC_META_SCALE = 4u,
  MC_SYMM_DATA = 5u,
  MC_SYMM_FLAG = 6u,
  MC_HOST_IO = 7u,
  MC_COUNT = 8u,
};

HSIM_HD inline const char* mem_class_name(uint8_t mc) {
  static constexpr const char* kNames[MC_COUNT] = {
      "act", "weight", "moe_weight", "kv_cache",
      "meta_scale", "symm_data", "symm_flag", "host_io"};
  return kNames[mc & 0x7u];
}

struct MemClassTelemetry {
  uint64_t l2_hit[MC_COUNT] = {};
  uint64_t l2_miss[MC_COUNT] = {};
  uint64_t ic_hit[MC_COUNT] = {};
  uint64_t ic_miss[MC_COUNT] = {};
  uint64_t ic_bypass_uc[MC_COUNT] = {};
  uint64_t hbm_rd_lines[MC_COUNT] = {};
  uint64_t hbm_wr_lines[MC_COUNT] = {};
  uint64_t hbm_row_hit[MC_COUNT] = {};
  uint64_t hbm_row_miss[MC_COUNT] = {};
  uint64_t hbm_wr_drain_turns[MC_COUNT] = {};
  uint64_t hbm_wait_cycles[MC_COUNT] = {};
  uint64_t noc_queue_cycles[MC_COUNT] = {};
  uint64_t noc_cross_iod_reqs[MC_COUNT] = {};
  uint64_t xgmi_tx_bytes[MC_COUNT] = {};
  uint64_t l2_evict_mat[MC_COUNT][MC_COUNT] = {};  // [evictor][victim]
  uint64_t ic_evict_mat[MC_COUNT][MC_COUNT] = {};  // [evictor][victim]

  void reset() {
    for (int i = 0; i < (int)MC_COUNT; ++i) {
      l2_hit[i] = l2_miss[i] = ic_hit[i] = ic_miss[i] = ic_bypass_uc[i] = 0;
      hbm_rd_lines[i] = hbm_wr_lines[i] = hbm_row_hit[i] = hbm_row_miss[i] = 0;
      hbm_wr_drain_turns[i] = hbm_wait_cycles[i] = noc_queue_cycles[i] = 0;
      noc_cross_iod_reqs[i] = xgmi_tx_bytes[i] = 0;
      for (int j = 0; j < (int)MC_COUNT; ++j) {
        l2_evict_mat[i][j] = 0;
        ic_evict_mat[i][j] = 0;
      }
    }
  }
  void merge(const MemClassTelemetry& o) {
    for (int i = 0; i < (int)MC_COUNT; ++i) {
      l2_hit[i] += o.l2_hit[i];
      l2_miss[i] += o.l2_miss[i];
      ic_hit[i] += o.ic_hit[i];
      ic_miss[i] += o.ic_miss[i];
      ic_bypass_uc[i] += o.ic_bypass_uc[i];
      hbm_rd_lines[i] += o.hbm_rd_lines[i];
      hbm_wr_lines[i] += o.hbm_wr_lines[i];
      hbm_row_hit[i] += o.hbm_row_hit[i];
      hbm_row_miss[i] += o.hbm_row_miss[i];
      hbm_wr_drain_turns[i] += o.hbm_wr_drain_turns[i];
      hbm_wait_cycles[i] += o.hbm_wait_cycles[i];
      noc_queue_cycles[i] += o.noc_queue_cycles[i];
      noc_cross_iod_reqs[i] += o.noc_cross_iod_reqs[i];
      xgmi_tx_bytes[i] += o.xgmi_tx_bytes[i];
      for (int j = 0; j < (int)MC_COUNT; ++j) {
        l2_evict_mat[i][j] += o.l2_evict_mat[i][j];
        ic_evict_mat[i][j] += o.ic_evict_mat[i][j];
      }
    }
  }
};

struct AddrRegion {
  uint64_t base = 0;
  uint64_t size = 0;
  uint8_t domain = DOM_AUTO;
  uint8_t mtype = MTYPE_AUTO;
  int16_t gpu = -1;
  uint8_t mem_class = 0xFFu;  // 0xFF = unspecified; 0..7 = MemClass
  uint8_t _pad_mc[3] = {0, 0, 0};
};

#ifndef __CUDACC__
struct Layer2Disclosure {
  std::string layer = "L1";
  std::string code;
  std::string kind = "approximation";  // "approximation" | "fallback"
  std::string policy;                  // "M1" | "M2" | "M4"
  std::string summary;
  std::string source;
  double error_budget_pct = 1.0;
  std::string skip_reason;
  bool fallback_triggered = false;
  // M1 metrics
  bool has_m1_metrics = false;
  uint64_t sampled_iters = 0;
  uint64_t total_iters = 0;
  double cv_max = 0.0;
  uint64_t extrapolated_cycles = 0;
  uint64_t saved_cycles = 0;
  // M2 metrics
  bool has_m2_metrics = false;
  uint32_t scale = 1;
  uint32_t active_xcds = 0;
  uint32_t orig_xcds = 0;
  // M4 metrics
  bool has_m4_metrics = false;
  double fast_window_mult = 1.0;
  uint64_t fast_windows = 0;
  uint64_t exact_windows = 0;
  uint64_t fallback_to_1x_events = 0;
};

struct TraceHeader {
  uint32_t schema_ver = 0;   // 0 = no HEADER line seen; >=1 when present
  uint32_t grid = 0;
  uint32_t block = 0;
  uint32_t gpus = 0;
  double k_tile_scale = 1.0;
  std::string arch;
  std::string name;
  std::vector<AddrRegion> regions;
};
#endif

struct PhaseSpan {
  int gpu = 0;
  int phase_id = 0;
  uint32_t start_cycle = INF32;
  uint32_t end_cycle = 0;
  uint64_t insts = 0;
  uint64_t mfma_cyc = 0;
  uint64_t ev_wait_cyc = 0;
  uint64_t fence_cyc = 0;
  uint64_t vmcnt_cyc = 0;
};

struct WakeFlow {
  int src_gpu = -1;
  int dst_gpu = -1;
  int phase_id = -1;
  int kernel_idx = -1;
  uint32_t wait_start_cycle = 0;
  uint32_t signal_cycle = 0;
  uint32_t wake_cycle = 0;
  uint64_t addr = 0;
};

struct GpuFabricCounters {
  uint64_t remote_reqs = 0;
  uint64_t tx_bytes = 0;
  uint64_t rx_bytes = 0;
  uint64_t queue_cycles = 0;
  uint64_t vc0_queue_cycles = 0;
  uint64_t vc1_queue_cycles = 0;
  uint64_t credit_stall_cycles = 0;
  uint64_t ecn_marks = 0;
  uint64_t pfc_pause_cycles = 0;
  uint32_t first_io_cycle = INF32;
  uint32_t last_io_cycle = 0;
  uint32_t win_first_io_cycle = INF32;
  uint32_t win_last_io_cycle = 0;
};

struct XcdIoCounters {
  int gpu_id = 0;
  int xcd_id = 0;
  int src_iod = 0;
  uint64_t total_reqs = 0;
  uint64_t local_iod_reqs = 0;
  uint64_t cross_iod_reqs = 0;
  uint64_t tx_bytes = 0;
  uint64_t hop_cycles = 0;
  uint64_t iod_queue_cycles = 0;
};

struct FabricTimeBucket {
  uint32_t start_cycle = 0;
  uint32_t end_cycle = 0;
  uint64_t tx_bytes = 0;
  uint64_t queue_cycles = 0;
  uint64_t vc0_queue_cycles = 0;
  uint64_t vc1_queue_cycles = 0;
  uint64_t remote_reqs = 0;
};

#ifndef __CUDACC__
struct PhaseRegistry {
  std::mutex mu;
  std::unordered_map<std::string, uint32_t> name_to_id;
  std::vector<std::string> id_to_name;
  static PhaseRegistry& instance() {
    static PhaseRegistry reg;
    return reg;
  }
  uint32_t intern(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = name_to_id.find(name);
    if (it != name_to_id.end()) return it->second;
    const uint32_t id = (uint32_t)id_to_name.size();
    id_to_name.push_back(name);
    name_to_id[name] = id;
    return id;
  }
  std::string name(int id) {
    std::lock_guard<std::mutex> lk(mu);
    if (id < 0 || (size_t)id >= id_to_name.size()) return "unknown";
    return id_to_name[(size_t)id];
  }
};
inline uint32_t intern_phase(const std::string& name) {
  return PhaseRegistry::instance().intern(name);
}
inline std::string phase_name(int id) {
  return PhaseRegistry::instance().name(id);
}
#endif
enum FenceScope : uint8_t { FENCE_WG = 0, FENCE_AGENT = 1, FENCE_SYSTEM = 2 };
enum FenceSem : uint8_t { FENCE_ACQ = 1, FENCE_REL = 2, FENCE_ACQ_REL = 3 };
inline uint32_t fence_aux(FenceScope sc, FenceSem sm) {
  return ((uint32_t)sc & 0xFFu) | (((uint32_t)sm & 0xFFu) << 8);
}
enum BranchMode : uint32_t {
  BR_PROB = 0u,  // nlines = taken probability in basis points (0..10000)
  BR_LOOP = 1u,  // nlines = loop trip count N, addr = per-iteration address stride (bytes)
  BR_MASK = 2u,  // addr = 64-bit dynamic taken bitmask (bit exec%64)
  BR_EVENT = 3u  // event-driven spin wait: addr = watched signal address, wait_val/wait_op/poll/timeout
};
enum WaitOp : uint8_t { WAIT_GE = 0, WAIT_EQ = 1, WAIT_LE = 2, WAIT_NE = 3 };
enum AtomicOp : uint8_t {
  ATOMIC_ADD = 0, ATOMIC_MIN, ATOMIC_MAX, ATOMIC_CAS, ATOMIC_SWAP,
  ATOMIC_INC, ATOMIC_DEC, ATOMIC_AND, ATOMIC_OR, ATOMIC_XOR
};
enum AtomicDtype : uint8_t { ADT_I32 = 0, ADT_I64, ADT_F32, ADT_F64, ADT_F16X2, ADT_BF16X2 };
enum AtomicScope : uint8_t { ASCOPE_DEVICE = 0, ASCOPE_SYSTEM = 1 };
// MI300/MI350 Infinity Fabric atomic capability (ROCm "Hardware atomics operation support"):
// integer/bitwise atomics, FP32 atomic add, packed FP16/BF16 atomic add, FP64 add/min/max.
inline bool atomic_if_supported(uint8_t op, uint8_t dtype) {
  const bool int_op = (op == ATOMIC_ADD || op == ATOMIC_MIN || op == ATOMIC_MAX || op == ATOMIC_CAS ||
                       op == ATOMIC_SWAP || op == ATOMIC_INC || op == ATOMIC_DEC ||
                       op == ATOMIC_AND || op == ATOMIC_OR || op == ATOMIC_XOR);
  if (dtype == ADT_I32 || dtype == ADT_I64) return int_op;
  if (dtype == ADT_F32) return op == ATOMIC_ADD;
  if (dtype == ADT_F16X2 || dtype == ADT_BF16X2) return op == ATOMIC_ADD;
  if (dtype == ADT_F64) return (op == ATOMIC_ADD || op == ATOMIC_MIN || op == ATOMIC_MAX);
  return false;
}
inline uint32_t branch_aux(uint32_t target_pc, BranchMode mode = BR_PROB) {
  return (target_pc & 0x00FFFFFFu) | (((uint32_t)mode & 0xFu) << 24);
}
inline uint32_t branch_target(uint32_t aux) { return aux & 0x00FFFFFFu; }
inline BranchMode branch_mode(uint32_t aux) { return (BranchMode)((aux >> 24) & 0xFu); }
enum AluRate : uint32_t { ALU_FULL = 0u, ALU_HALF = 1u, ALU_QUARTER = 2u, ALU_PK_F32 = 3u };
constexpr uint32_t WAIT_NONE = 0xFFu;
inline uint32_t waitcnt_aux(uint32_t vm, uint32_t lgkm, uint32_t vs = WAIT_NONE, uint32_t depctr = WAIT_NONE) {
  return (vm & 0xFFu) | ((lgkm & 0xFFu) << 8) | ((vs & 0xFFu) << 16) | ((depctr & 0xFFu) << 24);
}

struct MfmaSpec { const char* name; int m, n, k, flops_per_clk_simd; uint8_t src_regs, dst_regs; };
// Wave64 CDNA3/CDNA4 ISA operand widths (32-bit VGPRs per A/B source, 32-bit AGPRs/VGPRs for C/D):
//   src_regs = ceil(M * K * elem_bytes / (64 * 4)), dst_regs = ceil(blocks * M * N * acc_bytes / (64 * 4))
constexpr MfmaSpec kMfma[] = {
  {"v_mfma_f32_32x32x8_f16",        32, 32,   8,  512, 2, 16},  // 0: 32 clk
  {"v_mfma_f32_16x16x16_f16",       16, 16,  16,  512, 2,  4},  // 1: 16 clk
  {"v_mfma_f32_32x32x8_bf16",       32, 32,   8,  512, 2, 16},  // 2: 32 clk
  {"v_mfma_f32_16x16x16_bf16",      16, 16,  16,  512, 2,  4},  // 3: 16 clk
  {"v_mfma_f32_32x32x16_fp8",       32, 32,  16, 1024, 2, 16},  // 4: 32 clk
  {"v_mfma_f32_16x16x32_fp8",       16, 16,  32, 1024, 2,  4},  // 5: 16 clk (16x32x1B / 256B = 2 VGPRs)
  {"v_mfma_f32_32x32x2_f32",        32, 32,   2,   64, 1, 16},  // 6: 64 clk (32x2x4B / 256B = 1 VGPR)
  {"v_mfma_f32_16x16x4_f32",        16, 16,   4,   64, 1,  4},  // 7: 32 clk (16x4x4B / 256B = 1 VGPR)
  {"v_mfma_f64_16x16x4_f64",        16, 16,   4,   64, 2,  8},  // 8: 32 clk (16x16x8B / 256B = 8 AGPRs)
  {"v_mfma_scale_f32_16x16x128_f4", 16, 16, 128, 4096, 4,  4},  // 9: 16 clk (CDNA4 MXFP4: 16x128x0.5B / 256B = 4 VGPRs)
  {"v_mfma_scale_f32_32x32x64_f4",  32, 32,  64, 4096, 4, 16},  // 10: 32 clk (CDNA4 MXFP4: 32x64x0.5B / 256B = 4 VGPRs)
  {"v_mfma_scale_f32_16x16x128_f8", 16, 16, 128, 2048, 8,  4},  // 11: 32 clk (CDNA4 MXFP8: 16x128x1B / 256B = 8 VGPRs)
  {"v_mfma_f32_16x16x64_fp8_c4",    16, 16,  64, 2048, 4,  4},  // 12: 16 clk (CDNA4 FP8: 16x64x1B / 256B = 4 VGPRs)
  {"v_mfma_f32_16x16x32_bf16_c4",   16, 16,  32, 1024, 4,  4},  // 13: 16 clk (CDNA4 BF16: 16x32x2B / 256B = 4 VGPRs)
  {"v_mfma_f32_32x32x16_bf16_c4",   32, 32,  16, 1024, 4, 16},  // 14: 32 clk (CDNA4 BF16: 32x16x2B / 256B = 4 VGPRs)
  {"v_mfma_f32_4x4x1_f32",           4,  4,   1,    4, 1,  4},  // 15:  8 clk (16x 4x4x1 FP32 blocks -> 1 src VGPR, 4 dst AGPRs)
};
constexpr int kNumMfma = (int)(sizeof(kMfma) / sizeof(kMfma[0]));
inline int mfma_norm_idx(int i) {
  int idx = i % kNumMfma;
  return idx < 0 ? idx + kNumMfma : idx;
}
inline int mfma_cycles(int i, int cdna_gen = 3) {
  const int idx = mfma_norm_idx(i);
  const MfmaSpec& m = kMfma[idx];
  int cyc = 2 * m.m * m.n * m.k / m.flops_per_clk_simd;
  if (cdna_gen == 4 && idx == 8) cyc *= 2;  // CDNA4 Table 1: Matrix FP64 halved to 128 FLOPS/clk/CU (78.6 TF)
  return cyc;
}
inline uint64_t mfma_flops(int i) {
  const MfmaSpec& m = kMfma[mfma_norm_idx(i)];
  return 2ull * (uint64_t)m.m * (uint64_t)m.n * (uint64_t)m.k;
}

inline uint8_t mfma_dst_regs(int idx) {
  return kMfma[mfma_norm_idx(idx)].dst_regs;
}
inline uint8_t mfma_src_regs(int idx) {
  return kMfma[mfma_norm_idx(idx)].src_regs;
}

struct InstExt {
  // BR_EVENT spin-wait (`CBR <label> wait=<addr> until=<v> op=ge|eq|le|ne poll=<cyc> timeout=<cyc>`)
  uint64_t wait_val = 0;
  // SDMA / explicit signal metadata
  uint64_t sdma_src = 0;          // SDMA source VA for local HBM/L2 read contention
  uint64_t sdma_signal_addr = 0;  // completion signal address (0 = none)
  uint64_t sdma_signal_val = 0;
  uint64_t dst_addr2 = 0;         // OP_SDMA_BCST second destination address
  uint32_t wait_timeout = 0;
  // Persistent kernel dynamic claiming metadata (OP_CLAIM_TICKET / OP_CLAIM_TILE)
  uint32_t claim_lbl0 = 0, claim_lbl1 = 0, claim_lbl2 = 0;
  uint32_t claim_limit = 0;
  uint32_t claim_stride = 0;
  uint16_t wait_poll = 0;
  int16_t peer_gpu2 = -1;         // OP_SDMA_BCST second destination peer GPU
  uint8_t wait_op = WAIT_GE;
  uint8_t atomic_op = ATOMIC_ADD;
  uint8_t atomic_dtype = ADT_I32;
  uint8_t atomic_scope = ASCOPE_DEVICE;
  uint8_t has_explicit_signal = 0;  // 1 = signal=<val> explicitly specified (causal delivery on apply_done)
};

// Compact hot instruction struct (48 bytes; cold BR_EVENT / ATOMIC / SDMA / CLAIM metadata lives in InstExt).
struct Inst {
  uint8_t op = OP_ALU;
  uint8_t dst_w = 1, src0_w = 1, src1_w = 1, src2_w = 1, src3_w = 1;
  uint8_t inst_bytes = 4;   // 4, 8, or 16 bytes for SQC I-Cache fetch alignment
  uint8_t exec_flags = 0;   // ExecFlags (EXEC_DIV | EXEC_RECONV | EXEC_VC_BULK)
  uint16_t nlines = 1;
  int16_t dst = -1, dst1 = -1;
  int16_t src0 = -1, src1 = -1, src2 = -1, src3 = -1;
  uint8_t mem_class = 0;    // MemClass (0..7); occupies former 2B alignment padding before aux -> sizeof(Inst) stays 48B
  uint8_t _mc_flags = 0;    // bit 0: explicit mclass set on instruction
  uint32_t aux = 0;
  uint32_t byte_pc = 0;     // byte offset in .co binary for SQC I-Cache
  uint64_t addr = 0;
  int32_t ext_idx = -1;     // index into WaveTemplate::exts / Workgroup::wave_exts (-1 = default InstExt)

  uint8_t vc_class() const { return (exec_flags & EXEC_VC_BULK) ? 1u : 0u; }
  void set_vc_class(uint8_t vc) {
    if (vc) exec_flags |= EXEC_VC_BULK;
    else exec_flags &= (uint8_t)~EXEC_VC_BULK;
  }
  MemDomain domain() const { return (MemDomain)((exec_flags & EXEC_DOM_MASK) >> EXEC_DOM_SHIFT); }
  void set_domain(MemDomain d) {
    exec_flags = (uint8_t)((exec_flags & ~EXEC_DOM_MASK) | (((uint8_t)d & 0x7u) << EXEC_DOM_SHIFT));
  }
  uint8_t mclass() const { return mem_class & 0x7u; }
  void set_mclass(uint8_t mc, bool explicit_flag = true) {
    mem_class = mc & 0x7u;
    if (explicit_flag) _mc_flags |= 1u;
  }
  bool has_explicit_mclass() const { return (_mc_flags & 1u) != 0u; }
};
static_assert(sizeof(Inst) <= 48, "Inst must stay compact <= 48B");
static_assert(std::is_trivially_copyable<Inst>::value, "Inst must be trivially copyable for .htrb");
static_assert(std::is_trivially_copyable<InstExt>::value, "InstExt must be trivially copyable for .htrb");

// ------------------------------------------------- control <-> data plane
enum ReqKind : uint8_t { REQ_LD = 0, REQ_ST = 1, REQ_ASYNC = 2, REQ_ATOMIC = 3, REQ_WB = 4 };

struct MemReq {          // 48 bytes
  uint64_t addr;
  uint64_t gseq;
  uint64_t dep;
  uint32_t t;
  uint32_t ctx_id;
  uint16_t cu;
  uint8_t kind;
  uint8_t stage;
  uint8_t level;
  uint8_t wb;            // 1 if this request triggered a dirty L2 write-back
  uint8_t flags;         // MemFlags (MEM_SC0 | MEM_SC1 | MEM_NT)
  uint8_t iod_rem;       // bits 0..6: cross-IOD hops; bit 7 (0x80): inbound xGMI pending dst ST_NOC
  uint8_t vc_class = 0;  // bit 0: VC (0=LAT, 1=BULK); bits 4..6: 3-bit MemClass (0..7)
  uint8_t domain = DOM_AUTO;   // Explicit MemDomain override (DOM_AUTO = infer from home_gpu)
  uint16_t io_scale_x16 = 16;  // Fixed-point 1/16x IO multiplier (16 = 1.0x; >16 = per-XCD representative CTA)
  uint32_t arrive_t = 0;       // One-way destination commit cycle for remote requests (before return ST_LINK)
};
static_assert(sizeof(MemReq) == 48, "MemReq must stay compact 48B");

HSIM_HD inline uint8_t req_vc(const MemReq& r) { return r.vc_class & 0x1u; }
HSIM_HD inline uint8_t req_mclass(const MemReq& r) { return (r.vc_class >> 4) & 0x7u; }
HSIM_HD inline uint8_t pack_vc_mclass(uint8_t vc, uint8_t mc) {
  return (uint8_t)((vc & 0x1u) | ((mc & 0x7u) << 4));
}

struct Done {            // 24 bytes (arrive_t fills former 4-byte tail padding; stays 8-byte uint2 aligned)
  uint64_t gseq;
  uint32_t t;
  uint32_t ctx_id;
  uint8_t level;
  uint8_t remote;
  uint8_t wb;
  uint8_t iod_rem;
  uint32_t arrive_t = 0;
};

constexpr uint32_t DIRTY_BIT = 0x80000000u;
constexpr uint32_t USE_MASK  = 0x7FFFFFFFu;

struct CacheLine {       // 16 bytes
  uint64_t tag;
  uint32_t last_use;     // bit 31 = dirty flag, bits 0..30 = last-use cycle (0 = streaming NT victim)
  uint32_t ready;
};

struct L1Line {
  uint64_t tag;
  uint32_t last_use;
  uint32_t ready;
  int32_t pend;
};

struct BankState {
  uint64_t open_row;
  uint32_t free_at;
  uint32_t last;
  uint32_t last_wr;
  uint32_t act_t;
  uint32_t hit_streak;   // per-bank FR-FCFS consecutive row-hit counter (anti-starvation)
};

struct HbmChanState {
  uint32_t bus_free;
  uint64_t bus_free_subtick;  // 1/16-cycle fixed-point HBM data-bus serializer
  uint32_t last_cmd_t;   // actual scheduled CAS command cycle (distinct from data-bus t0)
  uint32_t last_cmd_bg;
  uint32_t last_cmd_wr;
  uint32_t last_act_t;
  uint32_t last_act_bg;
  uint32_t act_ring[4];
  uint32_t act_pos;
  uint32_t frfcfs_state;  // bit 0: wr_drain (persisted across windows)
};

struct XgmiLinkState {
  uint64_t next_subtick;                  // 1/16-cycle fixed-point TX wire serializer
  uint32_t cred_ring[kMaxXgmiCredits];    // link-layer TX credit return timestamps
  uint32_t cred_head;                     // circular cursor
  uint32_t last_active_t;                 // last active TX cycle (for bidi ack piggyback)
  uint32_t credit_stalls;                 // telemetry
  uint32_t pkts;                          // telemetry
};

struct DevState {
  CacheLine* l2;
  CacheLine* ic;
  BankState* banks;
  HbmChanState* hbm_ch;
  uint32_t* link;
  uint32_t* l2ch;
  uint32_t* icch;
  uint64_t* l2dep;
  uint64_t* wb_addr;     // optional per-pool dirty victim address (NO_TAG = none)
  uint32_t* wb_time;     // optional per-pool dirty victim arrival time at ST_IC
  XgmiLinkState* xgmi_req; // VC0 Request directed xGMI links [num_gpu * num_gpu]
  XgmiLinkState* xgmi_rsp; // VC1 Response directed xGMI links [num_gpu * num_gpu]
  uint32_t* noc_ring;      // Flit-level IOD ring serializers [sim_gpus * 128] (0..63 req/wr, 64..127 rsp)
  uint64_t* ic_sharers;    // MALL Snoop Filter XCD sharers bitmask [ic_lines] (64-bit: 8 GPUs x 8 XCDs)
  uint8_t* l2_mclass = nullptr;       // Parallel resident line MemClass [l2_lines] (zero CacheLine bloat)
  uint8_t* ic_mclass = nullptr;       // Parallel resident line MemClass [ic_lines] (zero CacheLine bloat)
  uint8_t* wb_mclass = nullptr;       // Optional per-pool dirty victim MemClass for REQ_WB propagation
  MemClassTelemetry* mc_tel = nullptr;// Per-thread contention telemetry (merged deterministically after stage)
};

// ------------------------------------------------------- address & chiplet mapping
HSIM_HD inline uint64_t mix64(uint64_t x) {
  x ^= x >> 17; x *= 0x9E3779B97F4A7C15ull; x ^= x >> 29; return x;
}
HSIM_HD inline uint64_t line_of(const Config& c, uint64_t a) { return a / (uint64_t)c.line_bytes; }
HSIM_HD inline uint32_t gpu_of_cu(const Config& c, uint32_t cu) { return cu / (uint32_t)c.cus_per_gpu(); }
HSIM_HD inline uint32_t home_gpu(const Config& c, uint64_t a) { return (uint32_t)((a >> c.gpu_shift) % (uint64_t)c.num_gpu); }
HSIM_HD inline bool is_remote(const Config& c, const MemReq& r) {
  if (r.domain == DOM_LOCAL) return false;
  if (r.domain == DOM_RDMA || r.domain == DOM_HOST) return true;
  return home_gpu(c, r.addr) != gpu_of_cu(c, r.cu);
}

HSIM_HD inline bool domain_link_override(const Config& c, uint8_t dom, uint32_t& prop_lat, uint32_t& burst) {
  if (dom == DOM_HOST) {
    prop_lat = (uint32_t)(c.host_pcie_lat > 0 ? c.host_pcie_lat : c.link_lat);
    burst = (uint32_t)(c.host_pcie_line_cyc > 0 ? c.host_pcie_line_cyc : c.link_burst);
    return true;
  }
  if (dom == DOM_RDMA && !c.fabric_topo_en) {
    prop_lat = (uint32_t)(c.rdma_lat > 0 ? c.rdma_lat : c.link_lat);
    burst = (uint32_t)(c.rdma_line_cyc > 0 ? c.rdma_line_cyc : c.link_burst);
    return true;
  }
  return false;
}
HSIM_HD inline uint32_t inst_of(const Config& c, uint32_t home) { return c.sym ? 0u : home; }
HSIM_HD inline uint64_t fold_line(const Config& c, uint64_t a) { return line_of(c, a & ((1ull << c.gpu_shift) - 1ull)); }

// Add `off` to the intra-GPU VA of `a` without ever carrying into the `gpu << gpu_shift` home-GPU
// field.  Remote (peer) addresses therefore keep their target GPU under loop / template offsets,
// so `is_remote()` and the `remote` counters stay exact for fused load/store communication kernels.
HSIM_HD inline uint64_t va_fold_off(const Config& c, uint64_t a, uint64_t off) {
  const uint64_t va_mask = (1ull << c.gpu_shift) - 1ull;
  return (a & ~va_mask) | ((a + off) & va_mask);
}

HSIM_HD inline uint32_t local_iod_of_cu(const Config& c, uint32_t cu) {
  const uint32_t xcd_in_gpu = (cu / (uint32_t)c.cu_per_xcd) % (uint32_t)c.xcd_per_gpu;
  const uint32_t xpi = (c.xcd_per_iod > 0) ? (uint32_t)c.xcd_per_iod : 1u;
  return xcd_in_gpu / xpi;
}

HSIM_HD inline uint32_t hbm_channel_raw(const Config& c, uint64_t f) {
  // Hardware 256B channel interleave with 4KB-page XOR swizzle (preserves intra-page spatial & row locality)
  const uint64_t interleave = f >> 1;   // 256B = 2 x 128B cache lines per channel
  const uint64_t page_xor   = f >> 5;   // 4KB page bits XORed to avoid power-of-2 stride camping
  return (uint32_t)((interleave ^ page_xor) % (uint64_t)c.hbm_channels);
}

HSIM_HD inline uint32_t hbm_channel_req(const Config& c, const MemReq& r, uint64_t f) {
  const uint32_t raw = hbm_channel_raw(c, f);
  if (c.nps_mode >= c.n_iod() && c.n_iod() > 1 && c.hbm_channels >= c.n_iod()) {
    const uint32_t niod = (uint32_t)c.n_iod();
    const uint32_t ch_per_iod = (uint32_t)c.hbm_channels / niod;
    const uint32_t liod = local_iod_of_cu(c, r.cu) % niod;
    return liod * ch_per_iod + (raw % ch_per_iod);
  }
  return raw;
}

// Exact 4-IOD 2x2 ring Manhattan hop distance: 0 (Local), 1 (Adjacent WE/NS), 2 (Opposite/Diagonal)
// Verified by UW-Madison PingPoint (SIGCOMM'26: +53/+104 ns) & SJTU arXiv:2609.24270 (+110/+219 clk).
HSIM_HD inline uint32_t iod_hop_dist_n(uint32_t niod, uint32_t src_iod, uint32_t dst_iod) {
  if (src_iod == dst_iod || niod <= 1u) return 0u;
  if (niod == 4u) {
    const uint32_t sx = src_iod & 1u, sy = (src_iod >> 1) & 1u;
    const uint32_t dx = dst_iod & 1u, dy = (dst_iod >> 1) & 1u;
    return (sx != dx ? 1u : 0u) + (sy != dy ? 1u : 0u);
  }
  const uint32_t diff = src_iod > dst_iod ? (src_iod - dst_iod) : (dst_iod - src_iod);
  return diff < (niod - diff) ? diff : (niod - diff);
}

HSIM_HD inline uint32_t iod_hop_dist(const Config& c, uint32_t src_iod, uint32_t dst_iod) {
  return iod_hop_dist_n((uint32_t)c.n_iod(), src_iod, dst_iod);
}

HSIM_HD inline uint32_t iod_hops_req(const Config& c, const MemReq& r, uint32_t ch) {
  if (c.nps_mode != 1 || c.iod_hop_lat <= 0 || c.n_iod() <= 1 || c.hbm_channels < c.n_iod())
    return 0u;
  const uint32_t niod = (uint32_t)c.n_iod();
  const uint32_t ch_per_iod = (uint32_t)c.hbm_channels / niod;
  const uint32_t target_iod = ch / ch_per_iod;
  const uint32_t local_iod = local_iod_of_cu(c, r.cu) % niod;
  return iod_hop_dist(c, local_iod, target_iod);
}

HSIM_HD inline bool is_cross_iod(const Config& c, const MemReq& r, uint32_t ch) {
  return iod_hops_req(c, r, ch) > 0u;
}

HSIM_HD inline uint32_t xgmi_port_iod_n(uint32_t niod, uint32_t local_gpu, uint32_t peer_gpu) {
  if (niod <= 1u || peer_gpu == local_gpu) return 0u;
  const uint32_t pidx = (peer_gpu > local_gpu) ? (peer_gpu - 1u) : peer_gpu;
  return (pidx / 2u) % niod;
}

HSIM_HD inline uint32_t xgmi_port_iod(const Config& c, uint32_t local_gpu, uint32_t peer_gpu) {
  return xgmi_port_iod_n((uint32_t)c.n_iod(), local_gpu, peer_gpu);
}

// Exact physical xGMI link count owned by `iod_id` on `local_gpu` (matches xgmi_port_iod_n:
// e.g. 8-GPU MI300X 4-IOD -> (2, 2, 2, 1), 8-GPU MI350X 2-IOD -> (4, 3)).
HSIM_HD inline uint32_t iod_physical_links_n(uint32_t niod, uint32_t sim_gpus, uint32_t local_gpu, uint32_t iod_id) {
  if (niod <= 1u) return (sim_gpus > 1u) ? (sim_gpus - 1u) : 1u;
  uint32_t cnt = 0u;
  const uint32_t n = (sim_gpus > 1u) ? sim_gpus : 2u;
  for (uint32_t peer = 0u; peer < n; ++peer) {
    if (peer == local_gpu) continue;
    if (xgmi_port_iod_n(niod, local_gpu, peer) == iod_id) ++cnt;
  }
  return cnt > 0u ? cnt : 1u;
}

// Scale data-plane occupancy/wire bytes by representative-CTA multiplier io_scale_x16 (16 = 1.0x).
// Control-plane atomics remain 1:1 (apply = false) and default io_scale_x16 <= 16 is an exact no-op.
HSIM_HD inline uint32_t scale_by_io(uint32_t base, uint16_t io_scale_x16, bool apply) {
  if (!apply || io_scale_x16 <= 16u || base == 0u) return base;
  const uint64_t v = ((uint64_t)base * (uint64_t)io_scale_x16 + 8ull) >> 4;
  return v > 0ull ? (uint32_t)v : 1u;
}

HSIM_HD inline uint32_t xgmi_wire_subticks(const Config& c, uint32_t wire_bytes) {
  const double raw = c.xgmi_raw_gbs > 0.0 ? c.xgmi_raw_gbs : 64.0;
  const double st = 16.0 * (double)wire_bytes * c.freq_ghz / raw;
  const uint32_t v = (uint32_t)(st + 0.5);
  return v > 0u ? v : 1u;
}

HSIM_HD inline uint32_t xgmi_tx_packet(const Config& c, XgmiLinkState& ls, uint64_t& wire_next_subtick,
                                       uint32_t arr_t, uint32_t wire_bytes, bool use_credit,
                                       uint32_t cred_cnt = 1u) {
  uint32_t start = arr_t;
  const int ncred = (c.xgmi_credits > 0)
                        ? (c.xgmi_credits < kMaxXgmiCredits ? c.xgmi_credits : kMaxXgmiCredits)
                        : 0;
  const uint32_t n_consume = (use_credit && ncred > 0)
                                 ? (cred_cnt <= 1u ? 1u : (cred_cnt < (uint32_t)ncred ? cred_cnt : (uint32_t)ncred))
                                 : 0u;
  if (n_consume > 0u) {
    uint32_t c_ready = ls.cred_ring[ls.cred_head];
    for (uint32_t k = 1u; k < n_consume; ++k) {
      const uint32_t cr = ls.cred_ring[(ls.cred_head + k) % (uint32_t)ncred];
      if (cr > c_ready) c_ready = cr;
    }
    if (c_ready > start) { start = c_ready; ++ls.credit_stalls; }
  }
  const uint32_t ser_sub = xgmi_wire_subticks(c, wire_bytes);
  uint64_t s_sub = (uint64_t)start << 4;
  if (wire_next_subtick > s_sub) s_sub = wire_next_subtick;
  const uint64_t end_sub = s_sub + (uint64_t)ser_sub;
  wire_next_subtick = end_sub;
  ls.next_subtick = end_sub;
  const uint32_t dep_t = (uint32_t)((end_sub + 15ull) >> 4);
  if (n_consume > 0u) {
    const uint32_t extra = (c.cal.xgmi_cred_turn_extra > 0) ? (uint32_t)c.cal.xgmi_cred_turn_extra : 0u;
    const uint32_t ret_t = dep_t + (uint32_t)(2 * c.xgmi_prop_lat) + extra;
    for (uint32_t k = 0u; k < n_consume; ++k) {
      ls.cred_ring[ls.cred_head] = ret_t;
      ls.cred_head = (ls.cred_head + 1u) % (uint32_t)ncred;
    }
  }
  ls.last_active_t = dep_t;
  ++ls.pkts;
  return dep_t;
}

HSIM_HD inline uint32_t hbm_bank(const Config& c, uint64_t f) { return (uint32_t)((f / (uint64_t)c.hbm_channels) % (uint64_t)c.hbm_banks); }
HSIM_HD inline uint64_t hbm_row(const Config& c, uint64_t f) {
  return f / ((uint64_t)c.hbm_channels * c.hbm_banks * c.row_lines);
}

HSIM_HD inline size_t swizzle_set(uint64_t line, int sets, int shift) {
  return (size_t)((line ^ (line >> shift)) % (uint64_t)sets);
}

HSIM_HD inline uint32_t stage_unit(const Config& c, int s, const MemReq& r) {
  const uint32_t home = home_gpu(c, r.addr), src = gpu_of_cu(c, r.cu);
  const uint64_t f = fold_line(c, r.addr);
  switch (s) {
    case ST_L2: {
      const uint32_t xcd = r.cu / (uint32_t)c.cu_per_xcd;
      const uint32_t set = (uint32_t)swizzle_set(line_of(c, r.addr), c.l2_sets, 11);
      return c.l2_channels ? xcd * (uint32_t)c.l2_channels + set % (uint32_t)c.l2_channels
                           : xcd * (uint32_t)c.l2_sets + set;
    }
    case ST_NOC:
      return (r.iod_rem & 0x80u) ? inst_of(c, home) : inst_of(c, src);
    case ST_XGMI_REQ:
      return src * (uint32_t)c.num_gpu + home;
    case ST_IC: {
      const uint32_t ch = hbm_channel_req(c, r, f);
      const uint32_t slice = inst_of(c, home) * (uint32_t)c.hbm_channels + ch;
      return c.ic_ch_cycles ? slice
                            : slice * (uint32_t)c.ic_sets + (uint32_t)((f / (uint64_t)c.hbm_channels) % (uint64_t)c.ic_sets);
    }
    case ST_HBM: return inst_of(c, home) * (uint32_t)c.hbm_channels + hbm_channel_req(c, r, f);
    case ST_NOC_RSP:
      return inst_of(c, home);
    default:
      if (c.xgmi_en) return home * (uint32_t)c.num_gpu + src;
      if (c.link_wr && (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB)) return src * (uint32_t)c.num_gpu + home;
      return home * (uint32_t)c.num_gpu + src;
  }
}

HSIM_HD inline size_t l2_set_slot(const Config& c, const MemReq& r) {
  return (size_t)(r.cu / (uint32_t)c.cu_per_xcd) * c.l2_sets + swizzle_set(line_of(c, r.addr), c.l2_sets, 11);
}
HSIM_HD inline size_t ic_set_slot(const Config& c, const MemReq& r) {
  const uint64_t f = fold_line(c, r.addr);
  const uint32_t ch = hbm_channel_req(c, r, f);
  return ((size_t)inst_of(c, home_gpu(c, r.addr)) * c.hbm_channels + ch) * c.ic_sets +
         (size_t)((f / (uint64_t)c.hbm_channels) % (uint64_t)c.ic_sets);
}
HSIM_HD inline uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

// ------------------------------------------------------------ cache core
template <typename LineT>
HSIM_HD inline LineT* cache_lookup(LineT* set, int ways, uint64_t tag, LineT** victim) {
  for (int w = 0; w < ways; ++w)
    if (set[w].tag == tag) return &set[w];
  int vi = 0;
  for (int w = 0; w < ways; ++w) {
    if (set[w].tag == NO_TAG) { vi = w; break; }
    if ((set[w].last_use & USE_MASK) < (set[vi].last_use & USE_MASK)) vi = w;
  }
  *victim = &set[vi];
  return nullptr;
}

// Multi-lane 128B/clk SDF IOD Ring Router (CDNA3 4 lanes/link, CDNA4 8 lanes/link).
// Uses separate VC rings (req/wr: [0..63], rsp: [64..127]) per GPU to preserve stage ordering.
HSIM_HD inline uint32_t noc_route_ring(const Config& c, uint32_t* noc_ring, uint32_t gpu_inst,
                                       uint32_t src_iod, uint32_t dst_iod, uint32_t arr_t,
                                       uint32_t flits, uint32_t lane_key = 0u, bool is_rsp = false,
                                       uint32_t* out_q_cyc = nullptr) {
  if (out_q_cyc) *out_q_cyc = 0u;
  if (!noc_ring || src_iod == dst_iod || c.n_iod() <= 1) return arr_t;
  uint32_t t = arr_t;
  uint32_t cur = src_iod;
  uint32_t q_acc = 0u;
  const uint32_t lanes = (c.noc_sdf_lanes > 0 && c.noc_sdf_lanes <= 8) ? (uint32_t)c.noc_sdf_lanes : 4u;
  const uint32_t lane = lane_key % lanes;
  const uint32_t base = gpu_inst * 128u + (is_rsp ? 64u : 0u);
  // XY routing on 2x2 IOD ring (0..3: x = bit0, y = bit1); 2-IOD CDNA4 takes 1 direct horizontal hop
  if ((cur & 1u) != (dst_iod & 1u)) {
    const uint32_t nxt = cur ^ 1u;
    const uint32_t lid = base + (cur * 2u + 0u) * 8u + lane;  // horizontal SDF channel
    uint32_t st = umax(t, noc_ring[lid]);
    if (st > t) q_acc += (st - t);
    noc_ring[lid] = st + flits;
    t = st + flits + (uint32_t)c.iod_hop_lat;
    cur = nxt;
  }
  if (((cur >> 1) & 1u) != ((dst_iod >> 1) & 1u)) {
    const uint32_t nxt = cur ^ 2u;
    const uint32_t lid = base + (cur * 2u + 1u) * 8u + lane;  // vertical SDF channel
    uint32_t st = umax(t, noc_ring[lid]);
    if (st > t) q_acc += (st - t);
    noc_ring[lid] = st + flits;
    t = st + flits + (uint32_t)c.iod_hop_lat;
    cur = nxt;
  }
  if (out_q_cyc) *out_q_cyc = q_acc;
  return t;
}

// Fractional-cycle HBM channel data-bus serializer (1/16-cycle precision; bit-exact when hbm_burst_exact == 0).
HSIM_HD inline uint32_t hbm_bus_schedule(const Config& c, HbmChanState& ch, uint32_t ready_t,
                                         uint16_t io_scale_x16, bool apply_scale) {
  if (c.hbm_burst_exact <= 0.0) {
    const uint32_t t0 = umax(ready_t, ch.bus_free);
    ch.bus_free = t0 + scale_by_io((uint32_t)c.hbm_burst, io_scale_x16, apply_scale);
    ch.bus_free_subtick = (uint64_t)ch.bus_free * 16ull;
    return t0;
  }
  const uint64_t ready_sub = (uint64_t)ready_t * 16ull;
  const uint64_t cur_sub = (ch.bus_free_subtick > ((uint64_t)ch.bus_free * 16ull))
                               ? ch.bus_free_subtick
                               : ((uint64_t)ch.bus_free * 16ull);
  const uint64_t start_sub = (ready_sub > cur_sub) ? ready_sub : cur_sub;
  const double mult = (apply_scale && io_scale_x16 > 16u) ? ((double)io_scale_x16 / 16.0) : 1.0;
  uint64_t dur_sub = (uint64_t)(c.hbm_burst_exact * mult * 16.0 + 0.5);
  if (dur_sub < 1ull) dur_sub = 1ull;
  ch.bus_free_subtick = start_sub + dur_sub;
  ch.bus_free = (uint32_t)((ch.bus_free_subtick + 15ull) >> 4);
  return (uint32_t)(start_sub >> 4);
}

// Non-recursive single-request HBM3/HBM3E timing kernel (shared by FR-FCFS & in-order ST_HBM)
HSIM_HD inline void hbm_issue_one(const Config& c, const DevState& d, MemReq& r, uint32_t unit,
                                  bool from_frfcfs) {
  const bool remote = is_remote(c, r);
  const uint32_t a = r.t;
  const uint64_t f = fold_line(c, r.addr);
  const uint32_t bank = hbm_bank(c, f);
  BankState& bk = d.banks[(size_t)unit * c.hbm_banks + bank];
  HbmChanState& ch = d.hbm_ch[unit];
  const uint64_t row = hbm_row(c, f);
  const uint32_t is_wr = (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB) ? 1u : 0u;
  const uint8_t mc = req_mclass(r);
  const bool was_row_hit = (bk.open_row == row);
  const bool was_rw_turn = (ch.last_cmd_t > 0 && ch.last_cmd_wr != is_wr);
  uint32_t start = umax(a, bk.free_at);
  uint32_t t0 = 0u, ctrl = 0u;

  if (c.hbm_timing) {
    if (c.tREFI > 0) {
      const uint64_t off = (uint64_t)bank * (uint64_t)(c.tREFI / c.hbm_banks);
      if ((uint64_t)start >= off) {
        const uint64_t ph = ((uint64_t)start - off) % (uint64_t)c.tREFI;
        const uint64_t ref0 = (uint64_t)start - ph;
        if (ph < (uint64_t)c.tRFCpb) { start += (uint32_t)((uint64_t)c.tRFCpb - ph); bk.open_row = NO_TAG; bk.hit_streak = 0u; }
        else if ((uint64_t)bk.last < ref0) { bk.open_row = NO_TAG; bk.hit_streak = 0u; }
      }
    }
    if (from_frfcfs) { if (bk.open_row == row) ++bk.hit_streak; else bk.hit_streak = 0u; }
    if (c.hbm_fsm) {
      const uint32_t bg = (c.hbm_bg > 0) ? (bank % (uint32_t)c.hbm_bg) : 0u;
      const bool need_act = (bk.open_row != row);
      uint32_t cas_t = start;

      if (need_act) {
        uint32_t pre_t = start;
        if (bk.open_row != NO_TAG) {
          if (c.tRAS > 0 && bk.act_t > 0)
            pre_t = umax(pre_t, bk.act_t + (uint32_t)c.tRAS);
          if (c.tWR > 0 && bk.last_wr && bk.last > 0)
            pre_t = umax(pre_t, bk.last + (uint32_t)c.hbm_burst + (uint32_t)c.tWR);
        }
        uint32_t act_t = pre_t + (bk.open_row == NO_TAG ? 0u : (uint32_t)c.tRP);
        const uint32_t rrd = (bg == ch.last_act_bg) ? (uint32_t)c.tRRD_L : (uint32_t)c.tRRD_S;
        if (ch.last_act_t > 0) {
          act_t = umax(act_t, ch.last_act_t + rrd);
          if (c.tFAW > 0 && ch.act_ring[ch.act_pos] > 0)
            act_t = umax(act_t, ch.act_ring[ch.act_pos] + (uint32_t)c.tFAW);
        }
        ch.last_act_t = act_t;
        ch.last_act_bg = bg;
        ch.act_ring[ch.act_pos] = act_t;
        ch.act_pos = (ch.act_pos + 1u) & 3u;
        bk.act_t = act_t;
        cas_t = act_t + (uint32_t)c.tRCD;
      }

      // Enforce channel-level CAS command spacing (tCCD_S / tCCD_L / tRTW / tWTR) in CAS command domain
      uint32_t cas_sched = cas_t;
      if (ch.last_cmd_t > 0) {
        if (ch.last_cmd_wr != is_wr) {
          // JEDEC: RD->WR = tRTW; WR->RD = write data burst + tWTR
          uint32_t turn = is_wr ? (uint32_t)c.tRTW : ((uint32_t)c.hbm_burst + (uint32_t)c.tWTR);
          if (!from_frfcfs && c.hbm_wr_batch > 1)
            turn = (turn + (uint32_t)c.hbm_wr_batch - 1u) / (uint32_t)c.hbm_wr_batch;
          cas_sched = umax(cas_sched, ch.last_cmd_t + turn);
        } else {
          const uint32_t ccd = (bg == ch.last_cmd_bg) ? (uint32_t)c.tCCD_L : (uint32_t)c.tCCD;
          cas_sched = umax(cas_sched, ch.last_cmd_t + ccd);
        }
      }
      t0 = hbm_bus_schedule(c, ch, cas_sched + (uint32_t)c.tCL, r.io_scale_x16, r.kind != REQ_ATOMIC);
      const uint32_t eff_cas = (t0 > (uint32_t)c.tCL) ? (t0 - (uint32_t)c.tCL) : cas_sched;
      const uint32_t final_cas = umax(cas_sched, eff_cas);
      bk.free_at = final_cas + (uint32_t)c.tCCD;
      bk.last = final_cas;
      bk.last_wr = is_wr;
      bk.open_row = row;
      ch.last_cmd_t = final_cas;
      ch.last_cmd_bg = bg;
      ch.last_cmd_wr = is_wr;
      ctrl = (uint32_t)c.hbm_ctrl;
    } else {
      if (c.tWTR > 0 && bk.last > 0 && bk.last_wr != is_wr) {
        uint32_t turn = bk.last + (uint32_t)c.tWTR;
        if (turn > start) start = turn;
      }
      uint32_t lat, occ;
      if (bk.open_row == row)          { lat = c.tCL;                   occ = c.tCCD; }
      else if (bk.open_row == NO_TAG)  { lat = c.tRCD + c.tCL;          occ = c.tRCD + c.tCCD; }
      else                             { lat = c.tRP + c.tRCD + c.tCL;  occ = c.tRP + c.tRCD + c.tCCD; }
      const uint32_t ready = start + lat;
      bk.free_at = start + occ; bk.last = start; bk.last_wr = is_wr; bk.open_row = row;
      t0 = hbm_bus_schedule(c, ch, ready, r.io_scale_x16, r.kind != REQ_ATOMIC);
      ctrl = (uint32_t)c.hbm_ctrl;
    }
  } else {
    if (from_frfcfs) { if (bk.open_row == row) ++bk.hit_streak; else bk.hit_streak = 0u; }
    const uint32_t lat = (bk.open_row == row) ? (uint32_t)c.hbm_row_hit : (uint32_t)c.hbm_row_miss;
    const uint32_t ready = start + lat;
    bk.free_at = ready; bk.last = start; bk.last_wr = is_wr; bk.open_row = row;
    t0 = hbm_bus_schedule(c, ch, ready, r.io_scale_x16, r.kind != REQ_ATOMIC);
  }

  if (d.mc_tel) {
    const uint64_t line_w = (r.kind != REQ_ATOMIC && r.io_scale_x16 > 16u)
                                ? ((uint64_t)r.io_scale_x16 + 8ull) >> 4
                                : 1ull;
    if (is_wr) d.mc_tel->hbm_wr_lines[mc] += line_w;
    else d.mc_tel->hbm_rd_lines[mc] += line_w;
    if (was_row_hit) ++d.mc_tel->hbm_row_hit[mc];
    else ++d.mc_tel->hbm_row_miss[mc];
    if (was_rw_turn) ++d.mc_tel->hbm_wr_drain_turns[mc];
    const uint32_t hbm_done_t = t0 + (uint32_t)c.hbm_burst + ctrl;
    if (hbm_done_t > a) d.mc_tel->hbm_wait_cycles[mc] += (uint64_t)(hbm_done_t - a);
  }
  const uint32_t hop = (uint32_t)(r.iod_rem & 0x7Fu) * (uint32_t)c.iod_hop_lat;
  r.level = 4;
  if (remote && r.kind != REQ_WB) {
    // One-way destination commit time at target HBM (before return-leg IOD hop & ST_LINK)
    const uint32_t arrive = t0 + (uint32_t)c.hbm_burst + ctrl;
    r.arrive_t = arrive;
    // Include home-side IOD hop before entering ST_LINK so ST_LINK sorts by actual egress arrival
    const uint32_t dst_hop = c.xgmi_en ? hop : 0u;
    r.t = arrive + dst_hop;
    r.stage = ST_LINK;
  } else if (!remote && r.kind != REQ_WB && c.noc_flit_en && r.iod_rem > 0u &&
             (r.kind == REQ_LD || r.kind == REQ_ASYNC)) {
    r.t = t0 + (uint32_t)c.hbm_burst + ctrl + (uint32_t)c.fabric_lat;
    r.stage = ST_NOC_RSP;
  } else {
    r.t = t0 + (uint32_t)c.hbm_burst + ctrl + (uint32_t)c.fabric_lat + hop + (uint32_t)c.noc_lat;
    r.stage = ST_DONE;
  }
}

// ------------------------------------------------------- one stage, one unit
HSIM_HD inline void stage_segment(const Config& c, int s, const DevState& d, MemReq* items,
                                  const uint32_t* idx, int b, int e, uint32_t horizon = INF32) {
  // Out-of-Order FR-FCFS HBM3/HBM3E Controller (64-RDQ + 64-WRQ + Watermark Drain + RAW/WAR Hazard Check)
  // Window-invariant: commits only when admit_limit() < horizon (or horizon == INF32) and persists wr_drain + per-bank hit_streak
  if (s == ST_HBM && c.hbm_frfcfs_en && (e - b) > 0) {
    constexpr int kMaxQ = 64;
    // Standard architectural 75%/25% WRQ drain watermarks (48/16) when --no-cal is used
    const uint32_t kFrWin = (uint32_t)((c.cal.enabled && c.cal.hbm_frfcfs_win > 0) ? c.cal.hbm_frfcfs_win : 32);
    const int hi_wm = (c.cal.enabled && c.cal.hbm_wr_hi_wm > 0 && c.cal.hbm_wr_hi_wm <= kMaxQ) ? c.cal.hbm_wr_hi_wm : ((kMaxQ * 3) / 4);
    const int lo_wm = (c.cal.enabled && c.cal.hbm_wr_lo_wm > 0 && c.cal.hbm_wr_lo_wm < hi_wm) ? c.cal.hbm_wr_lo_wm : (kMaxQ / 4);
    const uint32_t max_hits = (uint32_t)((c.hbm_frfcfs_max_hits > 0) ? c.hbm_frfcfs_max_hits : 16);
    const uint32_t ch_unit = stage_unit(c, ST_HBM, items[idx[b]]);
    int rd_q[kMaxQ], wr_q[kMaxQ];
    int rd_n = 0, wr_n = 0;
    int next_k = b;
    bool wr_drain = (d.hbm_ch[ch_unit].frfcfs_state & 1u) != 0u;
    uint32_t cur_t = items[idx[b]].t;

    auto sched_now = [&]() -> uint32_t {
      const uint32_t bf = d.hbm_ch[ch_unit].bus_free;
      const uint32_t cas_now = (c.hbm_timing && bf > (uint32_t)c.tCL) ? (bf - (uint32_t)c.tCL) : bf;
      return umax(cur_t, cas_now);
    };
    auto admit_limit = [&]() -> uint32_t {
      return umax(cur_t, d.hbm_ch[ch_unit].bus_free) + kFrWin;
    };

    auto admit = [&]() {
      if (rd_n == 0 && wr_n == 0 && next_k < e) {
        cur_t = umax(cur_t, items[idx[next_k]].t);
      }
      const uint32_t lim = admit_limit();
      while (next_k < e) {
        const MemReq& cand = items[idx[next_k]];
        // Route latency-critical returning REQ_ATOMIC via rd_q so it cannot starve behind 48 reads
        const bool is_w = (cand.kind == REQ_ST || cand.kind == REQ_WB);
        if (cand.t > lim) break;
        if (is_w) {
          if (wr_n >= kMaxQ) break;
          wr_q[wr_n++] = next_k++;
        } else {
          if (rd_n >= kMaxQ) break;
          rd_q[rd_n++] = next_k++;
        }
      }
    };

    auto pick_from_q = [&](const int* q, int qn, const int* opp_q, int opp_n, uint32_t now_t) -> int {
      int best_i = -1;
      uint32_t best_score = 0xFFFFFFFFu;
      const HbmChanState& ch_ro = d.hbm_ch[ch_unit];
      for (int i = 0; i < qn; ++i) {
        const MemReq& r = items[idx[q[i]]];
        const uint64_t r_line = line_of(c, r.addr);
        // Same-line RAW / WAR hazard check against older requests in the opposite queue
        bool blocked = false;
        for (int j = 0; j < opp_n; ++j) {
          const MemReq& o = items[idx[opp_q[j]]];
          if (line_of(c, o.addr) == r_line && (o.t < r.t || (o.t == r.t && o.gseq < r.gseq))) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;
        const uint64_t f = fold_line(c, r.addr);
        const uint32_t bank = hbm_bank(c, f);
        const uint64_t row = hbm_row(c, f);
        const BankState& bk = d.banks[(size_t)ch_unit * c.hbm_banks + bank];
        const uint32_t bg = (c.hbm_bg > 0) ? (bank % (uint32_t)c.hbm_bg) : 0u;
        const bool arrived = (r.t <= now_t);
        const bool row_hit = (bk.open_row == row) && (bk.hit_streak < max_hits);
        const bool diff_bg = (bg != ch_ro.last_cmd_bg);
        const uint32_t est = umax(r.t, bk.free_at);
        // Never allow a not-yet-arrived future request to stall an already-arrived ready request
        const uint32_t score = (arrived ? 0u : 10000000u) + (row_hit ? 0u : 1000000u) +
                               (diff_bg ? 0u : 10000u) + (est > cur_t ? (est - cur_t) : 0u);
        if (score < best_score) { best_score = score; best_i = i; }
      }
      return best_i;
    };

    while (rd_n > 0 || wr_n > 0 || next_k < e) {
      admit();
      if (rd_n == 0 && wr_n == 0) break;
      if (horizon != INF32 && admit_limit() >= horizon) break;
      if (wr_n >= hi_wm || rd_n == 0) wr_drain = true;
      else if (wr_n <= lo_wm && rd_n > 0) wr_drain = false;
      int* q = wr_drain ? wr_q : rd_q;
      int* qn = wr_drain ? &wr_n : &rd_n;
      const int* opp_q = wr_drain ? rd_q : wr_q;
      int opp_n = wr_drain ? rd_n : wr_n;
      if (*qn == 0) {
        wr_drain = !wr_drain;
        q = wr_drain ? wr_q : rd_q;
        qn = wr_drain ? &wr_n : &rd_n;
        opp_q = wr_drain ? rd_q : wr_q;
        opp_n = wr_drain ? rd_n : wr_n;
      }

      const uint32_t now_t = sched_now();
      int best_i = pick_from_q(q, *qn, opp_q, opp_n, now_t);
      if (best_i < 0) {
        // All entries in preferred queue are RAW/WAR-blocked by older opposite-queue entries; drain opposite
        wr_drain = !wr_drain;
        q = wr_drain ? wr_q : rd_q;
        qn = wr_drain ? &wr_n : &rd_n;
        opp_q = wr_drain ? rd_q : wr_q;
        opp_n = wr_drain ? rd_n : wr_n;
        best_i = pick_from_q(q, *qn, opp_q, opp_n, now_t);
        if (best_i < 0) best_i = 0;  // defensive fallback (total order guarantees >= 1 unblocked)
      }

      const int picked_k = q[best_i];
      MemReq& pr = items[idx[picked_k]];
      for (int i = best_i + 1; i < *qn; ++i) q[i - 1] = q[i];
      --(*qn);

      // Non-recursive HBM timing execution (zero GPU stack recursion)
      hbm_issue_one(c, d, pr, ch_unit, /*from_frfcfs=*/true);
      d.hbm_ch[ch_unit].frfcfs_state = wr_drain ? 1u : 0u;
      // Window-invariant cur_t: always equal to earliest arrival among remaining unscheduled items
      uint32_t min_rem = INF32;
      for (int i = 0; i < rd_n; ++i) if (items[idx[rd_q[i]]].t < min_rem) min_rem = items[idx[rd_q[i]]].t;
      for (int i = 0; i < wr_n; ++i) if (items[idx[wr_q[i]]].t < min_rem) min_rem = items[idx[wr_q[i]]].t;
      if (min_rem != INF32) cur_t = min_rem;
      else if (next_k < e) cur_t = items[idx[next_k]].t;
    }
    return;
  }
  for (int k = b; k < e; ++k) {
    const uint32_t id = idx[k];
    MemReq& r = items[id];
    const uint32_t unit = stage_unit(c, s, r);
    const bool remote = is_remote(c, r);
    const uint64_t line = line_of(c, r.addr);
    const uint32_t a = r.t;
    const bool is_nt = (r.flags & MEM_NT) != 0;
    const bool is_sc1 = (r.flags & MEM_SC1) != 0;
    switch (s) {
      case ST_L2: {
        const size_t slot = l2_set_slot(c, r);
        CacheLine* set = d.l2 + slot * c.l2_ways;
        uint64_t* dep = d.l2dep + slot * c.l2_ways;
        uint32_t st = a;
        int ch_occ = c.l2_ch_cycles;
        if (r.kind == REQ_ST && c.l2_wr_cycles > 0) ch_occ = c.l2_wr_cycles;
        else if (r.kind == REQ_ATOMIC && c.l2_atomic_cycles > 0) {
          const int sc1_m = (c.cal.enabled && c.cal.sc1_atomic_mult > 0) ? c.cal.sc1_atomic_mult : 1;
          ch_occ = is_sc1 ? (c.l2_atomic_cycles * sc1_m) : c.l2_atomic_cycles;
        }
        const bool scale_io = (r.kind != REQ_ATOMIC && r.io_scale_x16 > 16u);
        if (c.l2_channels) { st = umax(a, d.l2ch[unit]); d.l2ch[unit] = st + scale_by_io((uint32_t)ch_occ, r.io_scale_x16, scale_io); }

        if (remote && (c.xgmi_en || c.fabric_topo_en)) {
          // Fine-grained P2P remote GPU accesses bypass local XCD L2 caching.
          if (c.l2_channels && c.l2_iod_cycles > ch_occ)
            d.l2ch[unit] += scale_by_io((uint32_t)(c.l2_iod_cycles - ch_occ), r.io_scale_x16, scale_io);
          const uint32_t coh_pen_r = (is_sc1 && c.coh_probe_lat > 0) ? (uint32_t)c.coh_probe_lat : 0u;
          uint32_t dummy_lat = 0u, dummy_burst = 0u;
          if (c.xgmi_en || domain_link_override(c, r.domain, dummy_lat, dummy_burst)) {
            const uint32_t src_gpu = gpu_of_cu(c, r.cu);
            const uint32_t dst_gpu = home_gpu(c, r.addr);
            const uint32_t niod = (uint32_t)c.n_iod();
            const uint32_t liod = local_iod_of_cu(c, r.cu) % niod;
            const uint32_t eiod = xgmi_port_iod(c, src_gpu, dst_gpu);
            const uint32_t src_h = (c.xgmi_en && c.xgmi_iod_map && c.iod_hop_lat > 0)
                                       ? iod_hop_dist(c, liod, eiod)
                                       : 0u;
            const bool carries_data_out = (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB);
            if (c.noc_flit_en && c.xgmi_en && src_h > 0u && carries_data_out) {
              // Route outbound cross-IOD xGMI data through shared SDF IOD Ring (contends with local memory!)
              r.iod_rem = (uint8_t)src_h;
              r.t = st + (uint32_t)c.l2_lat + coh_pen_r + (uint32_t)c.fabric_lat;
              r.stage = ST_NOC;
            } else {
              const uint32_t src_hop = src_h * (uint32_t)c.iod_hop_lat;
              r.t = st + (uint32_t)c.l2_lat + coh_pen_r + (uint32_t)c.fabric_lat + src_hop;
              r.stage = ST_XGMI_REQ;
            }
          } else {
            // TopologyFabric is authoritative for inter-GPU link timing; proceed directly to destination IC/HBM.
            r.t = st + (uint32_t)c.l2_lat + coh_pen_r + (uint32_t)c.fabric_lat;
            r.stage = ST_IC;
          }
          break;
        }
        CacheLine* vic = nullptr;
        CacheLine* h = cache_lookup(set, c.l2_ways, line, &vic);
        const bool modifies = (r.kind == REQ_ST || r.kind == REQ_ATOMIC);
        const uint32_t dirty_flag = (c.l2_wb && modifies) ? DIRTY_BIT : 0u;
        const uint32_t coh_pen = (is_sc1 && c.coh_probe_lat > 0) ? (uint32_t)c.coh_probe_lat : 0u;
        const uint8_t mc = req_mclass(r);

        if (h) {
          if (d.mc_tel) ++d.mc_tel->l2_hit[mc];
          const uint32_t use_ts = is_nt ? 0u : (st & USE_MASK);
          h->last_use = (h->last_use & DIRTY_BIT) | dirty_flag | use_ts;
          uint32_t data = st + (uint32_t)c.l2_lat + coh_pen;
          if (r.kind == REQ_ATOMIC && c.l2_atomic_cycles > 0) data += (uint32_t)c.l2_atomic_cycles;
          const int w = (int)(h - set);
          if (c.l2_mshr && dep[w] != NO_TAG) {
            r.dep = dep[w]; r.t = data; r.level = 2; r.stage = ST_JOIN;
            break;
          }
          uint8_t lvl = 2;
          if (h->ready > data) { data = h->ready; if (c.l2_mshr) lvl = 5; }
          if (r.kind == REQ_ATOMIC) h->ready = data;
          r.t = data + (uint32_t)c.noc_lat; r.level = lvl; r.stage = ST_DONE;
        } else {
          if (d.mc_tel) ++d.mc_tel->l2_miss[mc];
          // Prefer evicting a way not currently awaiting an in-flight MSHR fill
          if (c.l2_mshr && dep[vic - set] != NO_TAG) {
            CacheLine* alt = nullptr;
            uint32_t alt_use = INF32;
            for (int w = 0; w < c.l2_ways; ++w) {
              if (dep[w] != NO_TAG) continue;
              if (set[w].tag == NO_TAG) { alt = &set[w]; break; }
              uint32_t u = set[w].last_use & USE_MASK;
              if (u < alt_use) { alt_use = u; alt = &set[w]; }
            }
            if (alt) vic = alt;
          }
          const size_t l2_line_idx = slot * (size_t)c.l2_ways + (size_t)(vic - set);
          const uint8_t vic_mc = d.l2_mclass ? (d.l2_mclass[l2_line_idx] & 0x7u) : 0u;
          if (d.mc_tel && vic->tag != NO_TAG) {
            ++d.mc_tel->l2_evict_mat[mc][vic_mc];
          }
          // Dirty L2 eviction: charge L2 WB port + emit real downstream REQ_WB if l2_wb_ic=1
          if (c.l2_wb && vic->tag != NO_TAG && (vic->last_use & DIRTY_BIT)) {
            if (c.l2_channels) d.l2ch[unit] += (uint32_t)c.l2_wb_cycles;
            r.wb = 1;
            if (c.l2_wb_ic && d.wb_addr && d.wb_time) {
              const uint64_t vaddr = vic->tag * (uint64_t)c.line_bytes;
              const uint64_t vf = fold_line(c, vaddr);
              const uint32_t vch = hbm_channel_req(c, r, vf);
              const uint32_t vhops = (home_gpu(c, vaddr) == gpu_of_cu(c, r.cu)) ? iod_hops_req(c, r, vch) : 0u;
              const uint32_t vhop = (c.noc_flit_en && vhops > 0u) ? 0u : (vhops * (uint32_t)c.iod_hop_lat);
              d.wb_addr[id] = vaddr;
              d.wb_time[id] = st + (uint32_t)c.l2_lat + (uint32_t)c.fabric_lat + vhop;
              if (d.wb_mclass) d.wb_mclass[id] = vic_mc;
            }
          }
          // Write-back L2 write-no-read-allocate for coalesced non-NT, non-SC1 stores:
          // allocates dirty in L2 and retires at L2 latency without fetching from HBM.
          const bool is_partial = (r.flags & MEM_PARTIAL) != 0;
          if (c.l2_wb_alloc && r.kind == REQ_ST && !is_nt && !is_sc1 && !is_partial && !remote) {
            vic->tag = line;
            vic->last_use = dirty_flag | (st & USE_MASK);
            if (d.l2_mclass) d.l2_mclass[l2_line_idx] = mc;
            const uint32_t data = st + (uint32_t)c.l2_lat;
            vic->ready = data;
            if (c.l2_mshr) dep[vic - set] = NO_TAG;
            r.t = data + (uint32_t)c.noc_lat;
            r.level = 2;
            r.stage = ST_DONE;
            break;
          }

          if (c.l2_channels && c.l2_iod_cycles > ch_occ) {
            d.l2ch[unit] += scale_by_io((uint32_t)(c.l2_iod_cycles - ch_occ), r.io_scale_x16, scale_io);
          }
          const uint64_t f = fold_line(c, r.addr);
          const uint32_t ch = hbm_channel_req(c, r, f);
          const uint32_t hops = remote ? 0u : iod_hops_req(c, r, ch);
          r.iod_rem = (uint8_t)hops;
          const uint32_t hop = hops * (uint32_t)c.iod_hop_lat;

          vic->tag = line;
          vic->last_use = dirty_flag | (is_nt ? 0u : (st & USE_MASK));
          if (d.l2_mclass) d.l2_mclass[l2_line_idx] = mc;
          if (c.l2_mshr) { dep[vic - set] = r.gseq; vic->ready = 0; }
          else vic->ready = st + (uint32_t)c.l2_lat + (uint32_t)c.fabric_lat + hop + (uint32_t)c.ic_lat + (uint32_t)c.hbm_min();
          if (c.noc_flit_en && !remote && hops > 0u) {
            r.t = st + (uint32_t)c.l2_lat + coh_pen + (uint32_t)c.fabric_lat;
            r.stage = ST_NOC;
          } else {
            r.t = st + (uint32_t)c.l2_lat + coh_pen + (uint32_t)c.fabric_lat + hop + (remote ? (uint32_t)c.link_lat : 0u);
            r.stage = ST_IC;
          }
        }
        break;
      }
      case ST_NOC: {
        // Shared 2x2 IOD SDF Ring (window-invariant chronological arbiter):
        //   (1) Local cross-IOD writes/atomics/WBs: src_iod -> dst_iod -> ST_IC
        //   (2) Outbound xGMI cross-IOD writes/atomics (remote, iod_rem bit7==0): liod -> eiod -> ST_XGMI_REQ
        //   (3) Inbound xGMI cross-IOD writes/atomics (remote, iod_rem bit7==1): in_iod -> tgt_iod -> ST_IC
        const uint8_t mc = req_mclass(r);
        uint32_t q_cyc = 0u;
        const bool carries_data = (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB);
        if (remote && (r.iod_rem & 0x80u) == 0u) {
          // Outbound xGMI on source GPU: local_iod -> egress xGMI IOD
          const uint32_t src_gpu = gpu_of_cu(c, r.cu);
          const uint32_t dst_gpu = home_gpu(c, r.addr);
          const uint32_t niod = (uint32_t)c.n_iod();
          const uint32_t liod = local_iod_of_cu(c, r.cu) % niod;
          const uint32_t eiod = xgmi_port_iod(c, src_gpu, dst_gpu);
          const uint32_t gpu_inst = inst_of(c, src_gpu);
          r.t = noc_route_ring(c, d.noc_ring, gpu_inst, liod, eiod, a, 1u, dst_gpu, false, &q_cyc);
          r.iod_rem = 0u;
          r.stage = ST_XGMI_REQ;
        } else if (remote && (r.iod_rem & 0x80u) != 0u) {
          // Inbound xGMI on destination GPU: ingress xGMI IOD -> target MALL/HBM IOD
          const uint32_t src_gpu = gpu_of_cu(c, r.cu);
          const uint32_t dst_gpu = home_gpu(c, r.addr);
          const uint32_t niod = (uint32_t)c.n_iod();
          const uint32_t in_iod = xgmi_port_iod(c, dst_gpu, src_gpu);
          const uint64_t f = fold_line(c, r.addr);
          const uint32_t ch = hbm_channel_req(c, r, f);
          const uint32_t tgt_iod = (c.hbm_channels >= c.n_iod()) ? (ch / ((uint32_t)c.hbm_channels / niod)) : in_iod;
          const uint32_t gpu_inst = inst_of(c, dst_gpu);
          r.t = noc_route_ring(c, d.noc_ring, gpu_inst, in_iod, tgt_iod, a, 1u, ch, false, &q_cyc);
          r.iod_rem &= 0x7Fu;
          r.stage = ST_IC;
        } else if (carries_data) {
          const uint64_t f = fold_line(c, r.addr);
          const uint32_t ch = hbm_channel_req(c, r, f);
          const uint32_t niod = (uint32_t)c.n_iod();
          const uint32_t src_iod = local_iod_of_cu(c, r.cu) % niod;
          const uint32_t dst_iod = (c.hbm_channels >= c.n_iod()) ? (ch / ((uint32_t)c.hbm_channels / niod)) : src_iod;
          const uint32_t gpu_inst = inst_of(c, gpu_of_cu(c, r.cu));
          r.t = noc_route_ring(c, d.noc_ring, gpu_inst, src_iod, dst_iod, a, 1u, ch, false, &q_cyc);
          r.stage = ST_IC;
        } else {
          r.t = a + (uint32_t)(r.iod_rem & 0x7Fu) * (uint32_t)c.iod_hop_lat;
          r.stage = ST_IC;
        }
        if (d.mc_tel) {
          ++d.mc_tel->noc_cross_iod_reqs[mc];
          d.mc_tel->noc_queue_cycles[mc] += q_cyc;
        }
        break;
      }
      case ST_XGMI_REQ: {
        const uint8_t mc = req_mclass(r);
        // Explicit non-xGMI transport domain override (HOST always; RDMA when TopologyFabric is absent).
        uint32_t d_lat = 0u, d_burst = 0u;
        if (domain_link_override(c, r.domain, d_lat, d_burst)) {
          const bool scale_io = (r.kind != REQ_ATOMIC && r.io_scale_x16 > 16u);
          uint32_t start = a > d.link[unit] ? a : d.link[unit];
          d.link[unit] = start + scale_by_io(d_burst, r.io_scale_x16, scale_io);
          r.t = start + d_lat;
          r.stage = ST_IC;
          break;
        }
        // Directed xGMI3 Request VC (src -> home):
        //   REQ_ST / REQ_ATOMIC / REQ_WB carry 128B data (170B wire); REQ_LD / REQ_ASYNC carry 1-flit req (34B wire).
        const bool carries_data = (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB);
        const bool scale_io = (r.kind != REQ_ATOMIC && r.io_scale_x16 > 16u);
        uint32_t wb = carries_data ? (uint32_t)c.xgmi_data_wire_bytes : (uint32_t)c.xgmi_ctrl_wire_bytes;
        // If opposite-direction writes are active, rsp_link[unit] carries reverse acks on the same physical wire
        if (carries_data && c.xgmi_ack_piggy_bytes > 0 && d.xgmi_rsp) {
          const uint32_t rsp_t = d.xgmi_rsp[unit].last_active_t;
          const uint32_t arch_bdp_win = (uint32_t)(c.xgmi_prop_lat > 0 ? 2 * c.xgmi_prop_lat : 2048);
          const uint32_t bwin = (c.cal.enabled && c.cal.xgmi_bidi_win_cyc > 0) ? (uint32_t)c.cal.xgmi_bidi_win_cyc : arch_bdp_win;
          if (rsp_t > 0u && a <= rsp_t + bwin) wb += (uint32_t)c.xgmi_ack_piggy_bytes;
        }
        wb = scale_by_io(wb, r.io_scale_x16, scale_io);
        if (d.mc_tel) d.mc_tel->xgmi_tx_bytes[mc] += wb;
        const uint32_t cred_cnt = (carries_data && scale_io) ? (((uint32_t)r.io_scale_x16 + 8u) >> 4) : 1u;
        const uint32_t dep_t = xgmi_tx_packet(c, d.xgmi_req[unit], d.xgmi_req[unit].next_subtick, a, wb, carries_data, cred_cnt);
        // On destination GPU, route from ingress xGMI IOD to target MALL/HBM IOD
        uint32_t dh = 0u;
        if (c.xgmi_iod_map && c.iod_hop_lat > 0 && c.n_iod() > 1 && c.hbm_channels >= c.n_iod()) {
          const uint32_t src_gpu = gpu_of_cu(c, r.cu);
          const uint32_t dst_gpu = home_gpu(c, r.addr);
          const uint32_t niod = (uint32_t)c.n_iod();
          const uint32_t in_iod = xgmi_port_iod(c, dst_gpu, src_gpu);
          const uint64_t f = fold_line(c, r.addr);
          const uint32_t ch = hbm_channel_req(c, r, f);
          const uint32_t tgt_iod = ch / ((uint32_t)c.hbm_channels / niod);
          dh = iod_hop_dist(c, in_iod, tgt_iod);
        }
        if (c.noc_flit_en && dh > 0u && carries_data) {
          r.iod_rem = (uint8_t)(0x80u | dh);
          r.t = dep_t + (uint32_t)c.xgmi_prop_lat;
          r.stage = ST_NOC;
        } else {
          const uint32_t dst_hop = dh * (uint32_t)c.iod_hop_lat;
          if (dh > 0u) r.iod_rem = (uint8_t)dh;
          r.t = dep_t + (uint32_t)c.xgmi_prop_lat + dst_hop;
          r.stage = ST_IC;
        }
        break;
      }
      case ST_IC: {
        CacheLine* set = d.ic + ic_set_slot(c, r) * c.ic_ways;
        uint32_t st = a;
        const uint8_t mc = req_mclass(r);
        const uint32_t hops_ic = (uint32_t)(r.iod_rem & 0x7Fu);
        if (c.ic_ch_cycles) {
          const bool paid_noc = c.noc_flit_en && (!remote || r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB);
          const uint32_t xiod_occ = paid_noc ? 0u : (hops_ic * (uint32_t)c.ic_xiod_cycles);
          const uint32_t atom_occ = (r.kind == REQ_ATOMIC) ? (uint32_t)c.ic_atomic_cycles : 0u;
          const bool scale_io = (r.kind != REQ_ATOMIC && r.io_scale_x16 > 16u);
          const uint32_t occ = scale_by_io((uint32_t)c.ic_ch_cycles + xiod_occ + atom_occ, r.io_scale_x16, scale_io);
          st = umax(a, d.icch[unit]);
          d.icch[unit] = st + occ;
        }
        CacheLine* vic = nullptr;
        CacheLine* h = cache_lookup(set, c.ic_ways, line, &vic);
        const uint32_t hop = hops_ic * (uint32_t)c.iod_hop_lat;
        if (r.kind == REQ_WB) {
          // Dirty L2 write-back: update in place on MALL hit, or stream write-through to HBM on miss
          if (h) {
            if (d.mc_tel) ++d.mc_tel->ic_hit[mc];
            h->last_use = (h->last_use & DIRTY_BIT) | DIRTY_BIT | (st & USE_MASK);
            r.level = 3;
            r.t = st + (uint32_t)c.ic_lat;
            r.stage = ST_DONE;
          } else {
            if (d.mc_tel) ++d.mc_tel->ic_miss[mc];
            r.t = st + (uint32_t)c.ic_lat;
            r.stage = ST_HBM;
          }
          break;
        }
        const size_t ic_base = ic_set_slot(c, r) * (size_t)c.ic_ways;
        const uint64_t xcd_bit = 1ull << ((r.cu / (uint32_t)c.cu_per_xcd) % 64u);
        const MemMtype mt = mem_mtype(r.flags);
        // Orthogonal PTE MTYPE=UC (Uncached remote fine-grain / sync flags): bypass remote MALL
        // cache allocation & hit lookup, traversing straight to remote HBM/IF (no false 97% MALL hits).
        if (mt == MTYPE_UC) {
          if (d.mc_tel) ++d.mc_tel->ic_bypass_uc[mc];
          r.t = st + (uint32_t)c.ic_lat;
          r.stage = ST_HBM;
          break;
        }
        if (h) {
          if (d.mc_tel) ++d.mc_tel->ic_hit[mc];
          const int hw = (int)(h - set);
          uint32_t dir_pen = 0u;
          if (d.ic_sharers) {
            uint64_t& sh = d.ic_sharers[ic_base + (size_t)hw];
            if (is_sc1 && (r.kind == REQ_ST || r.kind == REQ_ATOMIC)) {
              if ((sh & ~xcd_bit) != 0u) { dir_pen = (uint32_t)((c.cal.enabled && c.cal.dir_inval_pen > 0) ? c.cal.dir_inval_pen : c.dir_inval_base); sh = xcd_bit; }
            } else {
              sh |= xcd_bit;
            }
          }
          h->last_use = is_nt ? 0u : (st & USE_MASK);
          uint32_t data = umax(st + (uint32_t)c.ic_lat + dir_pen, h->ready);
          r.level = 3;
          if (remote) {
            // One-way destination commit time at target MALL (before return-leg IOD hop & ST_LINK)
            r.arrive_t = data;
            const uint32_t dst_hop = c.xgmi_en ? hop : 0u;
            r.t = data + dst_hop;
            r.stage = ST_LINK;
          } else if (c.noc_flit_en && hops_ic > 0u && (r.kind == REQ_LD || r.kind == REQ_ASYNC)) {
            r.t = data + (uint32_t)c.fabric_lat;
            r.stage = ST_NOC_RSP;
          } else {
            r.t = data + (uint32_t)c.fabric_lat + hop + (uint32_t)c.noc_lat;
            r.stage = ST_DONE;
          }
        } else {
          const size_t ic_line_idx = ic_base + (size_t)(vic - set);
          if (d.mc_tel) {
            ++d.mc_tel->ic_miss[mc];
            if (vic->tag != NO_TAG && d.ic_mclass) {
              ++d.mc_tel->ic_evict_mat[mc][d.ic_mclass[ic_line_idx] & 0x7u];
            }
          }
          vic->tag = line;
          vic->last_use = is_nt ? 0u : (st & USE_MASK);
          vic->ready = st + (uint32_t)c.ic_lat + (uint32_t)c.hbm_min();
          if (d.ic_mclass) d.ic_mclass[ic_line_idx] = mc;
          if (d.ic_sharers) d.ic_sharers[ic_line_idx] = xcd_bit;
          r.t = st + (uint32_t)c.ic_lat; r.stage = ST_HBM;
        }
        break;
      }
      case ST_HBM: {
        hbm_issue_one(c, d, r, unit, /*from_frfcfs=*/false);
        break;
      }
      case ST_NOC_RSP: {
        // Return-path cross-IOD SDF ring (dst_iod -> src_iod) for 128B read responses
        const uint8_t mc = req_mclass(r);
        uint32_t q_cyc = 0u;
        const uint64_t f = fold_line(c, r.addr);
        const uint32_t ch = hbm_channel_req(c, r, f);
        const uint32_t niod = (uint32_t)c.n_iod();
        const uint32_t src_iod = local_iod_of_cu(c, r.cu) % niod;
        const uint32_t dst_iod = (c.hbm_channels >= c.n_iod()) ? (ch / ((uint32_t)c.hbm_channels / niod)) : src_iod;
        const uint32_t gpu_inst = inst_of(c, home_gpu(c, r.addr));
        const uint32_t routed = noc_route_ring(c, d.noc_ring, gpu_inst, dst_iod, src_iod, a, 1u, ch, true, &q_cyc);
        if (d.mc_tel) {
          ++d.mc_tel->noc_cross_iod_reqs[mc];
          d.mc_tel->noc_queue_cycles[mc] += q_cyc;
        }
        r.t = routed + (uint32_t)c.noc_lat;
        r.stage = ST_DONE;
        break;
      }
      default: {  // ST_LINK / ST_XGMI_RSP (and combined ST_XGMI_REQ on shared physical wire)
        const uint8_t mc = req_mclass(r);
        const bool scale_io = (r.kind != REQ_ATOMIC && r.io_scale_x16 > 16u);
        uint32_t d_lat = 0u, d_burst = 0u;
        if (domain_link_override(c, r.domain, d_lat, d_burst)) {
          const uint32_t wunit = (r.stage == ST_XGMI_REQ) ? stage_unit(c, ST_XGMI_REQ, r) : unit;
          uint32_t start = a > d.link[wunit] ? a : d.link[wunit];
          d.link[wunit] = start + scale_by_io(d_burst, r.io_scale_x16, scale_io);
          if (r.stage == ST_XGMI_REQ) {
            r.t = start + d_lat;
            r.stage = ST_IC;
          } else {
            r.t = start + d_lat + (uint32_t)c.fabric_lat + (uint32_t)c.noc_lat;
            r.stage = ST_DONE;
          }
          break;
        }
        if (c.xgmi_en && r.stage == ST_XGMI_REQ) {
          const uint32_t wunit = stage_unit(c, ST_XGMI_REQ, r);
          const bool carries_data = (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB);
          uint32_t wb = carries_data ? (uint32_t)c.xgmi_data_wire_bytes : (uint32_t)c.xgmi_ctrl_wire_bytes;
          if (carries_data && c.xgmi_ack_piggy_bytes > 0 && d.xgmi_rsp) {
            const uint32_t rsp_t = d.xgmi_rsp[wunit].last_active_t;
            const uint32_t arch_bdp_win = (uint32_t)(c.xgmi_prop_lat > 0 ? 2 * c.xgmi_prop_lat : 2048);
            const uint32_t bwin = (c.cal.enabled && c.cal.xgmi_bidi_win_cyc > 0) ? (uint32_t)c.cal.xgmi_bidi_win_cyc : arch_bdp_win;
            if (rsp_t > 0u && a <= rsp_t + bwin) wb += (uint32_t)c.xgmi_ack_piggy_bytes;
          }
          wb = scale_by_io(wb, r.io_scale_x16, scale_io);
          if (d.mc_tel) d.mc_tel->xgmi_tx_bytes[mc] += wb;
          const uint32_t cred_cnt = (carries_data && scale_io) ? (((uint32_t)r.io_scale_x16 + 8u) >> 4) : 1u;
          const uint32_t dep_t = xgmi_tx_packet(c, d.xgmi_req[wunit], d.xgmi_req[wunit].next_subtick, a, wb, carries_data, cred_cnt);
          uint32_t dh = 0u;
          if (c.xgmi_iod_map && c.iod_hop_lat > 0 && c.n_iod() > 1 && c.hbm_channels >= c.n_iod()) {
            const uint32_t src_gpu = gpu_of_cu(c, r.cu);
            const uint32_t dst_gpu = home_gpu(c, r.addr);
            const uint32_t niod = (uint32_t)c.n_iod();
            const uint32_t in_iod = xgmi_port_iod(c, dst_gpu, src_gpu);
            const uint64_t f = fold_line(c, r.addr);
            const uint32_t ch = hbm_channel_req(c, r, f);
            const uint32_t tgt_iod = ch / ((uint32_t)c.hbm_channels / niod);
            dh = iod_hop_dist(c, in_iod, tgt_iod);
          }
          if (c.noc_flit_en && dh > 0u && carries_data) {
            r.iod_rem = (uint8_t)(0x80u | dh);
            r.t = dep_t + (uint32_t)c.xgmi_prop_lat;
            r.stage = ST_NOC;
          } else {
            const uint32_t dst_hop = dh * (uint32_t)c.iod_hop_lat;
            if (dh > 0u) r.iod_rem = (uint8_t)dh;
            r.t = dep_t + (uint32_t)c.xgmi_prop_lat + dst_hop;
            r.stage = ST_IC;
          }
        } else if (c.xgmi_en) {
          // Directed xGMI3 Response VC (home -> src) sharing physical wire serializer with Request VC on wire (home -> src).
          // Home-side dst_hop was already added upon ST_IC/ST_HBM -> ST_LINK transition, so `a` is exact egress arrival.
          const bool carries_data = (r.kind == REQ_LD || r.kind == REQ_ASYNC);
          uint32_t wb = carries_data ? (uint32_t)c.xgmi_data_wire_bytes : (uint32_t)c.xgmi_ctrl_wire_bytes;
          if (carries_data && c.xgmi_ack_piggy_bytes > 0 && d.xgmi_req) {
            const uint32_t req_t = d.xgmi_req[unit].last_active_t;
            const uint32_t arch_bdp_win = (uint32_t)(c.xgmi_prop_lat > 0 ? 2 * c.xgmi_prop_lat : 2048);
            const uint32_t bwin = (c.cal.enabled && c.cal.xgmi_bidi_win_cyc > 0) ? (uint32_t)c.cal.xgmi_bidi_win_cyc : arch_bdp_win;
            if (req_t > 0u && a <= req_t + bwin) wb += (uint32_t)c.xgmi_ack_piggy_bytes;
          }
          wb = scale_by_io(wb, r.io_scale_x16, scale_io);
          if (d.mc_tel) d.mc_tel->xgmi_tx_bytes[mc] += wb;
          const uint32_t cred_cnt = (carries_data && scale_io) ? (((uint32_t)r.io_scale_x16 + 8u) >> 4) : 1u;
          const uint32_t dep_t = xgmi_tx_packet(c, d.xgmi_rsp[unit], d.xgmi_req[unit].next_subtick, a, wb, carries_data, cred_cnt);
          uint32_t src_hop = 0u;
          if (c.xgmi_iod_map && c.iod_hop_lat > 0 && c.n_iod() > 1) {
            const uint32_t src_gpu = gpu_of_cu(c, r.cu);
            const uint32_t dst_gpu = home_gpu(c, r.addr);
            const uint32_t niod = (uint32_t)c.n_iod();
            const uint32_t liod = local_iod_of_cu(c, r.cu) % niod;
            const uint32_t eiod = xgmi_port_iod(c, src_gpu, dst_gpu);
            src_hop = iod_hop_dist(c, liod, eiod) * (uint32_t)c.iod_hop_lat;
          }
          r.t = dep_t + (uint32_t)c.xgmi_prop_lat + src_hop + (uint32_t)c.fabric_lat + (uint32_t)c.noc_lat;
          r.stage = ST_DONE;
        } else if (c.fabric_topo_en) {
          // Authoritative TopologyFabric prices inter-GPU link delay in FabricFeedbackBackend;
          // charge only local return-path on-package fabric/NoC without legacy link_lat double counting.
          r.t = a + (uint32_t)c.fabric_lat + (uint32_t)c.noc_lat;
          r.stage = ST_DONE;
        } else {
          uint32_t start = a > d.link[unit] ? a : d.link[unit];
          d.link[unit] = start + scale_by_io((uint32_t)c.link_burst, r.io_scale_x16, scale_io);
          r.t = start + (uint32_t)c.link_lat + (uint32_t)c.fabric_lat + (uint32_t)c.noc_lat; r.stage = ST_DONE;
        }
        break;
      }
    }
  }
}

// ---------------------------------------------- L2 MSHR join (cfg.l2_mshr)
HSIM_HD inline bool is_l2_primary(const MemReq& r) { return r.stage == ST_DONE && (r.level == 3 || r.level == 4) && r.kind != REQ_WB; }
HSIM_HD inline void l2_fill_update(const Config& c, const DevState& d, const MemReq& p) {
  const size_t slot = l2_set_slot(c, p);
  CacheLine* set = d.l2 + slot * c.l2_ways;
  uint64_t* dep = d.l2dep + slot * c.l2_ways;
  const uint64_t line = line_of(c, p.addr);
  for (int w = 0; w < c.l2_ways; ++w)
    if (set[w].tag == line && dep[w] == p.gseq) { set[w].ready = p.t - (uint32_t)c.noc_lat; dep[w] = NO_TAG; }
}
HSIM_HD inline void join_resolve(const Config& c, MemReq& j, uint32_t primary_t) {
  const uint32_t fill = primary_t - (uint32_t)c.noc_lat;
  uint32_t data = j.t; uint8_t lvl = 2;
  if (fill > data) { data = fill; lvl = 5; }
  j.t = data + (uint32_t)c.noc_lat; j.level = lvl; j.stage = ST_DONE;
}

HSIM_HD inline uint32_t stage_horizon(const Config& c, int s, uint32_t B) {
  return B == INF32 ? INF32 : B + c.min_arrival(s);
}

// ------------------------------------------------ control-plane LDS helpers
HSIM_HD inline int smem_conflict_degree(const uint32_t* byte_addr) {
  int cnt[32];
  for (int i = 0; i < 32; ++i) cnt[i] = 0;
  int deg = 1;
  for (int l = 0; l < 32; ++l) {
    uint32_t w = byte_addr[l] >> 2;
    bool dup = false;
    for (int j = 0; j < l; ++j) if ((byte_addr[j] >> 2) == w) { dup = true; break; }
    if (dup) continue;
    int b = (int)(w & 31u);
    if (++cnt[b] > deg) deg = cnt[b];
  }
  return deg;
}

inline int lds_cycles_cdna3(const uint32_t* byte_addr, int lanes, int banks, LdsWidth width, int* ideal_out,
                            uint64_t exec_mask = ~0ull) {
  auto group_conflict = [&](const int* grp_lanes, int n, int words_per_lane, bool broadcast) {
    int cnt[64] = {0};
    uint32_t seen_w[128];
    int n_seen = 0;
    int deg = 1;
    bool any_active = false;
    for (int i = 0; i < n; ++i) {
      const int lane = grp_lanes[i];
      if (lane < 64 && ((exec_mask >> (uint32_t)lane) & 1ull) == 0ull) continue;
      any_active = true;
      const uint32_t w0 = byte_addr[lane] >> 2;
      for (int k = 0; k < words_per_lane; ++k) {
        const uint32_t w = w0 + (uint32_t)k;
        bool dup = false;
        if (broadcast) {
          for (int j = 0; j < n_seen; ++j) if (seen_w[j] == w) { dup = true; break; }
        }
        if (dup) continue;
        if (n_seen < 128) seen_w[n_seen++] = w;
        const int b = (int)(w % (uint32_t)banks);
        if (++cnt[b] > deg) deg = cnt[b];
      }
    }
    return any_active ? deg : 0;
  };

  // CDNA4 64-bank (256 B/clk) LDS: 2x read/write bandwidth (1/2/4 passes vs CDNA3 2/4/8 passes)
  if (banks == 64 && lanes == 64) {
    const int wpl = (width == LDS_B32) ? 1 : ((width == LDS_B64) ? 2 : 4);
    const int lpg = 64 / wpl;  // 64 lanes (B32), 32 lanes (B64), 16 lanes (R128/W128)
    const bool bcast = (width != LDS_W128);
    int total = 0, passes = 0;
    int grp[64];
    for (int g = 0; g < 64; g += lpg) {
      for (int i = 0; i < lpg; ++i) grp[i] = g + i;
      total += group_conflict(grp, lpg, wpl, bcast);
      ++passes;
    }
    if (ideal_out) *ideal_out = passes;
    return total > 0 ? total : 1;
  }

  if (width == LDS_B32 || lanes < 64 || banks != 32) {
    int total = 0, passes = 0;
    int grp[64];
    for (int g = 0; g < lanes; g += banks) {
      int n = lanes - g < banks ? lanes - g : banks;
      for (int i = 0; i < n; ++i) grp[i] = g + i;
      total += group_conflict(grp, n, 1, true);
      ++passes;
    }
    if (ideal_out) *ideal_out = passes;
    return total > 0 ? total : 1;
  }

  if (width == LDS_B64) {
    int total = 0;
    int grp[16];
    for (int g = 0; g < 64; g += 16) {
      for (int i = 0; i < 16; ++i) grp[i] = g + i;
      total += group_conflict(grp, 16, 2, true);
    }
    if (ideal_out) *ideal_out = 4;
    return total > 0 ? total : 1;
  }

  if (width == LDS_R128) {
    static constexpr int kR128[8][8] = {
      { 0, 1, 2, 3, 20, 21, 22, 23},
      { 4, 5, 6, 7, 16, 17, 18, 19},
      { 8, 9,10,11, 28, 29, 30, 31},
      {12,13,14,15, 24, 25, 26, 27},
      {32,33,34,35, 52, 53, 54, 55},
      {36,37,38,39, 48, 49, 50, 51},
      {40,41,42,43, 60, 61, 62, 63},
      {44,45,46,47, 56, 57, 58, 59},
    };
    int total = 0;
    for (int p = 0; p < 8; ++p) total += group_conflict(kR128[p], 8, 4, true);
    if (ideal_out) *ideal_out = 8;
    return total > 0 ? total : 1;
  }

  int total = 0;
  int grp[8];
  for (int g = 0; g < 64; g += 8) {
    for (int i = 0; i < 8; ++i) grp[i] = g + i;
    total += group_conflict(grp, 8, 4, false);
  }
  if (ideal_out) *ideal_out = 8;
  return total > 0 ? total : 1;
}

}  // namespace hsim
