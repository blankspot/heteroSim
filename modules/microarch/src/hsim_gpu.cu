// hsim_gpu.cu — High-Throughput Bit-Exact CUDA Data-Plane Backend (100% bit-exact with CpuBackend).
//
// Key Optimizations (all strictly preserving bit-exactness & causality order):
//   1. Packed dynamic-width keys `((u << t_bits) | r.t)` using 32-bit CUB DeviceRadixSort whenever
//      `u_bits + t_bits + 1 <= 32` (automatic 64-bit packed fallback for `H == INF32` or ultra-long runs).
//   2. Zero-sort L2 MSHR fill & join: direct race-free parallel `l2_fill_update` (each non-WB gseq is
//      globally unique) + lock-free open-addressing GPU hash table for `ST_JOIN` resolution.
//   3. Warp-cooperative 32-thread `ST_L2` & `ST_IC` kernels (1 warp/unit spread across all SMs,
//      coalesced 16/32-way tag lookup via `__ballot_sync` + warp-shuffle LRU victim selection).
//   4. Zero-divergence 1-unit-per-block (`blockDim = 1`) dispatch for scalar stages (`ST_HBM`, `ST_LINK`,
//      `ST_XGMI_REQ`, `ST_NOC`, `ST_NOC_RSP`), FR-FCFS-free fast `ST_HBM` when `hbm_frfcfs_en == 0`,
//      register-cached xGMI link state + precomputed integer subtick LUT (zero FP64 on GPU).
//   5. Exact `FastAddr` constant-memory address/modulo helper (power-of-2 bit shifts/masks + exact
//      Granlund-Montgomery 32-bit multiply-high division, eliminating ~80-cycle 64-bit software div/mod).
//   6. Coalesced VRAM-to-mapped-pinned `Done` transfer with 1 host sync per clean-L2 window.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

#include "hsim_backend.h"

#define HSIM_CK(x)                                                                \
  do {                                                                            \
    cudaError_t e_ = (x);                                                         \
    if (e_ != cudaSuccess) {                                                      \
      std::fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_),  \
                   __FILE__, __LINE__);                                           \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

namespace hsim {
namespace {

constexpr int kBlock = 128;
inline int grid_for(int n, int blk = kBlock) { return (n + blk - 1) / blk; }

inline int bits_needed(size_t max_val) {
  int b = 1;
  while ((1ull << b) <= max_val && b < 32) ++b;
  return b;
}

inline uint32_t next_pow2_u32(uint32_t v) {
  uint32_t p = 1u;
  while (p < v && p < (1u << 30)) p <<= 1;
  return p;
}

// Exact bit-identical power-of-2 fast divisor (falls back to exact `/` `%` for non-pow2)
struct Pow2Div64 {
  uint64_t d;
  uint64_t mask;
  int shift;  // >= 0 iff d is a power of 2
  static Pow2Div64 make(uint64_t val) {
    Pow2Div64 p{val > 0 ? val : 1ull, 0ull, -1};
    if ((p.d & (p.d - 1ull)) == 0ull) {
      p.mask = p.d - 1ull;
      int s = 0;
      while ((1ull << s) < p.d) ++s;
      p.shift = s;
    }
    return p;
  }
  __device__ __forceinline__ uint64_t div(uint64_t x) const {
    return (shift >= 0) ? (x >> shift) : (x / d);
  }
  __device__ __forceinline__ uint64_t mod(uint64_t x) const {
    return (shift >= 0) ? (x & mask) : (x % d);
  }
};

// Exact Granlund-Montgomery (1994) Lemma 4.2 unsigned 32-bit divisor (100% bit-exact for all uint32_t)
struct FastU32Div {
  uint32_t d;
  uint32_t m;
  uint8_t sh;
  uint8_t is_pow2;  // 1 if d is power of 2 (use >> sh), 0 otherwise (use __umulhi)
  static FastU32Div make(uint32_t val) {
    if (val <= 1u) return FastU32Div{1u, 0u, 0u, 1u};
    if ((val & (val - 1u)) == 0u) {
      uint8_t s = 0;
      while ((1u << s) < val) ++s;
      return FastU32Div{val, 0u, s, 1u};
    }
    uint32_t l = 1u;
    while ((1ull << l) < (uint64_t)val) ++l;
    uint64_t m64 = (((1ull << 32) * ((1ull << l) - (uint64_t)val)) / (uint64_t)val) + 1ull;
    return FastU32Div{val, (uint32_t)m64, (uint8_t)(l - 1u), 0u};
  }
  __device__ __forceinline__ uint32_t div(uint32_t x) const {
    if (is_pow2) return x >> sh;
    const uint32_t t1 = __umulhi(m, x);
    return (t1 + ((x - t1) >> 1)) >> sh;
  }
  __device__ __forceinline__ uint32_t mod(uint32_t x) const {
    if (is_pow2) return x & (d - 1u);
    return x - div(x) * d;
  }
};

// Constant-memory fast address-mapping & xGMI subtick parameters (zero 64-bit div/mod on GPU)
struct FastAddr {
  Pow2Div64 line_bytes;
  Pow2Div64 l2_sets;
  Pow2Div64 ic_sets;
  Pow2Div64 hbm_ch;
  Pow2Div64 hbm_banks;
  Pow2Div64 row_div;
  Pow2Div64 num_gpu64;
  FastU32Div cus_per_gpu;
  FastU32Div cu_per_xcd;
  FastU32Div xcd_per_gpu;
  FastU32Div l2_channels;
  FastU32Div n_iod;
  FastU32Div ch_per_iod;
  FastU32Div hbm_bg;
  FastU32Div trefi;
  uint64_t gpu_mask;
  uint32_t gpu_shift;
  uint32_t trefi_per_bank;
  uint32_t xcd_per_iod;
  uint32_t niod_u;
  uint32_t nps_remap;  // 1 if nps_mode >= n_iod && n_iod > 1 && hbm_channels >= n_iod
  uint32_t sym;
  uint32_t xgmi_data_sub;
  uint32_t xgmi_ctrl_sub;
  uint32_t xgmi_data_piggy_sub;

  static FastAddr make(const Config& c) {
    FastAddr f{};
    f.line_bytes = Pow2Div64::make((uint64_t)c.line_bytes);
    f.l2_sets = Pow2Div64::make((uint64_t)c.l2_sets);
    f.ic_sets = Pow2Div64::make((uint64_t)c.ic_sets);
    f.hbm_ch = Pow2Div64::make((uint64_t)c.hbm_channels);
    f.hbm_banks = Pow2Div64::make((uint64_t)c.hbm_banks);
    f.row_div = Pow2Div64::make((uint64_t)c.hbm_channels * (uint64_t)c.hbm_banks * (uint64_t)c.row_lines);
    f.num_gpu64 = Pow2Div64::make((uint64_t)c.num_gpu);
    f.cus_per_gpu = FastU32Div::make((uint32_t)c.cus_per_gpu());
    f.cu_per_xcd = FastU32Div::make((uint32_t)c.cu_per_xcd);
    f.xcd_per_gpu = FastU32Div::make((uint32_t)c.xcd_per_gpu);
    f.l2_channels = FastU32Div::make((uint32_t)(c.l2_channels > 0 ? c.l2_channels : 1));
    const uint32_t niod = (uint32_t)std::max(1, c.n_iod());
    f.niod_u = niod;
    f.n_iod = FastU32Div::make(niod);
    f.ch_per_iod = FastU32Div::make((uint32_t)std::max(1, c.hbm_channels / (int)niod));
    f.hbm_bg = FastU32Div::make((uint32_t)(c.hbm_bg > 0 ? c.hbm_bg : 1));
    f.trefi = FastU32Div::make((uint32_t)(c.tREFI > 0 ? c.tREFI : 1));
    f.trefi_per_bank = (c.tREFI > 0 && c.hbm_banks > 0) ? (uint32_t)(c.tREFI / c.hbm_banks) : 0u;
    f.gpu_shift = (uint32_t)c.gpu_shift;
    f.gpu_mask = (1ull << c.gpu_shift) - 1ull;
    f.xcd_per_iod = (c.xcd_per_iod > 0) ? (uint32_t)c.xcd_per_iod : 1u;
    f.nps_remap = (c.nps_mode >= c.n_iod() && c.n_iod() > 1 && c.hbm_channels >= c.n_iod()) ? 1u : 0u;
    f.sym = c.sym ? 1u : 0u;
    f.xgmi_data_sub = xgmi_wire_subticks(c, (uint32_t)c.xgmi_data_wire_bytes);
    f.xgmi_ctrl_sub = xgmi_wire_subticks(c, (uint32_t)c.xgmi_ctrl_wire_bytes);
    f.xgmi_data_piggy_sub = xgmi_wire_subticks(
        c, (uint32_t)c.xgmi_data_wire_bytes + (uint32_t)std::max(0, c.xgmi_ack_piggy_bytes));
    return f;
  }

  __device__ __forceinline__ uint64_t line_of(uint64_t a) const { return line_bytes.div(a); }
  __device__ __forceinline__ uint64_t fold_line(uint64_t a) const { return line_bytes.div(a & gpu_mask); }
  __device__ __forceinline__ uint32_t gpu_of_cu(uint32_t cu) const { return cus_per_gpu.div(cu); }
  __device__ __forceinline__ uint32_t home_gpu(uint64_t a) const { return (uint32_t)num_gpu64.mod(a >> gpu_shift); }
  __device__ __forceinline__ uint32_t inst_of(uint32_t home) const { return sym ? 0u : home; }
  __device__ __forceinline__ bool is_remote(const MemReq& r) const { return home_gpu(r.addr) != gpu_of_cu(r.cu); }
  __device__ __forceinline__ uint32_t xcd_of_cu(uint32_t cu) const { return cu_per_xcd.div(cu); }
  __device__ __forceinline__ uint32_t local_iod(uint32_t cu) const {
    const uint32_t xcd_in_gpu = xcd_per_gpu.mod(xcd_of_cu(cu));
    return (xcd_per_iod == 1u) ? xcd_in_gpu
         : (xcd_per_iod == 2u) ? (xcd_in_gpu >> 1)
         : (xcd_per_iod == 4u) ? (xcd_in_gpu >> 2)
                               : (xcd_in_gpu / xcd_per_iod);
  }
  __device__ __forceinline__ uint32_t hbm_ch_raw(uint64_t fl) const {
    return (uint32_t)hbm_ch.mod((fl >> 1) ^ (fl >> 5));
  }
  __device__ __forceinline__ uint32_t hbm_ch_req(const MemReq& r, uint64_t fl) const {
    const uint32_t raw = hbm_ch_raw(fl);
    if (nps_remap) {
      const uint32_t liod = n_iod.mod(local_iod(r.cu));
      return liod * ch_per_iod.d + ch_per_iod.mod(raw);
    }
    return raw;
  }
  __device__ __forceinline__ uint32_t hbm_bank(uint64_t fl) const {
    return (uint32_t)hbm_banks.mod(hbm_ch.div(fl));
  }
  __device__ __forceinline__ uint64_t hbm_row(uint64_t fl) const { return row_div.div(fl); }
  __device__ __forceinline__ uint32_t l2_set(uint64_t line) const {
    return (uint32_t)l2_sets.mod(line ^ (line >> 11));
  }
  __device__ __forceinline__ size_t l2_set_slot(const MemReq& r) const {
    return (size_t)xcd_of_cu(r.cu) * (size_t)l2_sets.d + (size_t)l2_set(line_of(r.addr));
  }
  __device__ __forceinline__ size_t ic_set_slot(const MemReq& r) const {
    const uint64_t fl = fold_line(r.addr);
    const uint32_t ch = hbm_ch_req(r, fl);
    return ((size_t)inst_of(home_gpu(r.addr)) * (size_t)hbm_ch.d + (size_t)ch) * (size_t)ic_sets.d +
           (size_t)ic_sets.mod(hbm_ch.div(fl));
  }
  __device__ __forceinline__ uint32_t iod_hops(const Config& c, const MemReq& r, uint32_t ch) const {
    if (c.nps_mode != 1 || c.iod_hop_lat <= 0 || niod_u <= 1u || hbm_ch.d < niod_u) return 0u;
    const uint32_t tgt_iod = ch_per_iod.div(ch);
    const uint32_t liod = n_iod.mod(local_iod(r.cu));
    return iod_hop_dist(c, liod, tgt_iod);
  }
  __device__ __forceinline__ uint32_t stage_unit_fast(const Config& c, int s, const MemReq& r) const {
    const uint32_t home = home_gpu(r.addr), src = gpu_of_cu(r.cu);
    switch (s) {
      case ST_L2: {
        const uint32_t xcd = xcd_of_cu(r.cu);
        const uint32_t set = l2_set(line_of(r.addr));
        return c.l2_channels ? xcd * l2_channels.d + l2_channels.mod(set)
                             : xcd * (uint32_t)l2_sets.d + set;
      }
      case ST_NOC:
        return inst_of(src);
      case ST_XGMI_REQ:
        return src * (uint32_t)num_gpu64.d + home;
      case ST_IC: {
        const uint64_t fl = fold_line(r.addr);
        const uint32_t ch = hbm_ch_req(r, fl);
        const uint32_t slice = inst_of(home) * (uint32_t)hbm_ch.d + ch;
        return c.ic_ch_cycles ? slice
                              : slice * (uint32_t)ic_sets.d + (uint32_t)ic_sets.mod(hbm_ch.div(fl));
      }
      case ST_HBM: {
        const uint64_t fl = fold_line(r.addr);
        return inst_of(home) * (uint32_t)hbm_ch.d + hbm_ch_req(r, fl);
      }
      case ST_NOC_RSP:
        return inst_of(home);
      default:
        if (c.xgmi_en) return home * (uint32_t)num_gpu64.d + src;
        if (c.link_wr && (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB))
          return src * (uint32_t)num_gpu64.d + home;
        return home * (uint32_t)num_gpu64.d + src;
    }
  }
};

#ifdef HSIM_CHECK_ORDER
struct OrderViolInfo {
  uint32_t count;
  int stage;
  uint32_t unit;
  uint32_t first_t;
  uint32_t prev_t;
  uint32_t horizon;
};
#endif

// ------------------------------------------------------------------ init & reset kernels
__global__ void k_init_cache_lines(CacheLine* lines, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) lines[i] = CacheLine{NO_TAG, 0u, 0u};
}

__global__ void k_init_banks(BankState* banks, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) banks[i] = BankState{NO_TAG, 0u, 0u, 0u, 0u, 0u};
}

__global__ void k_reset_cache_clock(CacheLine* lines, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    lines[i].ready = 0u;
    lines[i].last_use &= DIRTY_BIT;
  }
}

__global__ void k_reset_bank_clock(BankState* banks, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    banks[i].free_at = 0u;
    banks[i].last = 0u;
    banks[i].last_wr = 0u;
    banks[i].act_t = 0u;
    banks[i].hit_streak = 0u;
  }
}

// ------------------------------------------------------------------ Packed sentinel-bit keygen & segment find
template <int S, bool CombinedXgmi, typename KeyT>
__global__ void k_stage_keys_packed(const Config* cfg, FastAddr fa, const MemReq* pool, int n,
                                    uint32_t horizon, int t_bits, KeyT sentinel, KeyT* key,
                                    uint32_t* idx, uint64_t* wb_addr_clear) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const MemReq& r = pool[i];
  if (wb_addr_clear) wb_addr_clear[i] = NO_TAG;
  const bool match = CombinedXgmi ? (r.stage == ST_XGMI_REQ || r.stage == ST_LINK)
                                  : (r.stage == (uint8_t)S);
  if (match && r.t < horizon) {
    const uint32_t u = fa.stage_unit_fast(*cfg, (int)r.stage, r);
    key[i] = ((KeyT)u << t_bits) | (KeyT)r.t;
  } else {
    key[i] = sentinel;
  }
  idx[i] = (uint32_t)i;
}

template <typename KeyT>
__global__ void k_find_segs_packed(const KeyT* key, int n, int t_bits, KeyT sentinel,
                                   uint32_t* seg_starts, uint32_t* n_segs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const KeyT ki = key[i];
  if (ki >= sentinel) return;
  const uint32_t unit = (uint32_t)(ki >> t_bits);
  if (i == 0 || (uint32_t)(key[i - 1] >> t_bits) != unit) {
    uint32_t pos = atomicAdd(n_segs, 1u);
    seg_starts[pos] = (uint32_t)i;
  }
}

template <typename KeyT>
__device__ __forceinline__ int find_seg_end(const KeyT* key, int i, int n, int t_bits,
                                            KeyT sentinel, uint32_t unit) {
  int lo = i + 1, hi = n;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    const KeyT km = key[mid];
    if (km < sentinel && (uint32_t)(km >> t_bits) == unit) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// ------------------------------------------------------------------ Fast In-Order HBM3/HBM3E (using FastAddr)
__device__ __forceinline__ void hbm_issue_one_fast(const Config& c, const FastAddr& fa,
                                                   const DevState& d, MemReq& r, uint32_t unit) {
  const bool remote = fa.is_remote(r);
  const uint32_t a = r.t;
  const uint64_t fl = fa.fold_line(r.addr);
  const uint32_t bank = fa.hbm_bank(fl);
  BankState& bk = d.banks[(size_t)unit * c.hbm_banks + bank];
  HbmChanState& ch = d.hbm_ch[unit];
  const uint64_t row = fa.hbm_row(fl);
  const uint32_t is_wr = (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB) ? 1u : 0u;
  uint32_t start = umax(a, bk.free_at);
  uint32_t t0 = 0u, ctrl = 0u;

  if (c.hbm_timing) {
    if (c.tREFI > 0) {
      const uint32_t off = bank * fa.trefi_per_bank;
      if (start >= off) {
        const uint32_t diff = start - off;
        const uint32_t ph = fa.trefi.mod(diff);
        const uint32_t ref0 = start - ph;
        if (ph < (uint32_t)c.tRFCpb) { start += (uint32_t)c.tRFCpb - ph; bk.open_row = NO_TAG; }
        else if (bk.last < ref0) bk.open_row = NO_TAG;
      }
    }
    if (c.hbm_fsm) {
      const uint32_t bg = (c.hbm_bg > 0) ? fa.hbm_bg.mod(bank) : 0u;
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

      uint32_t cas_sched = cas_t;
      if (ch.last_cmd_t > 0) {
        if (ch.last_cmd_wr != is_wr) {
          uint32_t turn = is_wr ? (uint32_t)c.tRTW : ((uint32_t)c.hbm_burst + (uint32_t)c.tWTR);
          if (c.hbm_wr_batch > 1)
            turn = (turn + (uint32_t)c.hbm_wr_batch - 1u) / (uint32_t)c.hbm_wr_batch;
          cas_sched = umax(cas_sched, ch.last_cmd_t + turn);
        } else {
          const uint32_t ccd = (bg == ch.last_cmd_bg) ? (uint32_t)c.tCCD_L : (uint32_t)c.tCCD;
          cas_sched = umax(cas_sched, ch.last_cmd_t + ccd);
        }
      }
      t0 = umax(cas_sched + (uint32_t)c.tCL, ch.bus_free);
      const uint32_t eff_cas = (t0 > (uint32_t)c.tCL) ? (t0 - (uint32_t)c.tCL) : cas_sched;
      const uint32_t final_cas = umax(cas_sched, eff_cas);
      bk.free_at = final_cas + (uint32_t)c.tCCD;
      bk.last = final_cas;
      bk.last_wr = is_wr;
      bk.open_row = row;
      ch.bus_free = t0 + (uint32_t)c.hbm_burst;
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
      if (bk.open_row == row)         { lat = c.tCL;                  occ = c.tCCD; }
      else if (bk.open_row == NO_TAG) { lat = c.tRCD + c.tCL;         occ = c.tRCD + c.tCCD; }
      else                            { lat = c.tRP + c.tRCD + c.tCL; occ = c.tRP + c.tRCD + c.tCCD; }
      const uint32_t ready = start + lat;
      bk.free_at = start + occ; bk.last = start; bk.last_wr = is_wr; bk.open_row = row;
      t0 = umax(ready, ch.bus_free);
      ch.bus_free = t0 + (uint32_t)c.hbm_burst;
      ctrl = (uint32_t)c.hbm_ctrl;
    }
  } else {
    const uint32_t lat = (bk.open_row == row) ? (uint32_t)c.hbm_row_hit : (uint32_t)c.hbm_row_miss;
    const uint32_t ready = start + lat;
    bk.free_at = ready; bk.last = start; bk.last_wr = is_wr; bk.open_row = row;
    t0 = umax(ready, ch.bus_free);
    ch.bus_free = t0 + (uint32_t)c.hbm_burst;
  }

  const uint32_t hop = (uint32_t)r.iod_rem * (uint32_t)c.iod_hop_lat;
  r.level = 4;
  if (remote && r.kind != REQ_WB) {
    const uint32_t dst_hop = c.xgmi_en ? hop : 0u;
    r.t = t0 + (uint32_t)c.hbm_burst + ctrl + dst_hop;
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

// ------------------------------------------------------------------ Warp-cooperative ST_L2 (ways <= 32)
template <typename KeyT>
__global__ void k_stage_segs_l2_warp(const Config* cfg, FastAddr fa, uint32_t horizon, int t_bits,
                                     KeyT sentinel, DevState d, MemReq* pool,
                                     const KeyT* key, const uint32_t* idx, int n,
                                     const uint32_t* seg_starts, const uint32_t* n_segs
#ifdef HSIM_CHECK_ORDER
                                     , uint32_t* last_t, uint32_t last_t_len, OrderViolInfo* viol
#endif
) {
  const uint32_t ns = *n_segs;
  const int lane = threadIdx.x & 31;
  const uint32_t warp_id = ((uint32_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t n_warps = ((uint32_t)gridDim.x * blockDim.x) >> 5;
  const Config& c = *cfg;
  const int ways = c.l2_ways;
  const uint64_t t_mask = (t_bits >= 32) ? 0xFFFFFFFFull : ((1ull << t_bits) - 1ull);
  (void)horizon; (void)t_mask;

  for (uint32_t si = warp_id; si < ns; si += n_warps) {
    int i = 0, e = 0;
    uint32_t unit = 0u;
    if (lane == 0) {
      i = (int)seg_starts[si];
      unit = (uint32_t)(key[i] >> t_bits);
      e = find_seg_end(key, i, n, t_bits, sentinel, unit);
#ifdef HSIM_CHECK_ORDER
      if (e > i && unit < last_t_len) {
        uint32_t first_t = (uint32_t)((uint64_t)key[i] & t_mask);
        uint32_t prev_t = last_t[unit];
        if (first_t < prev_t) {
          if (atomicAdd(&viol->count, 1u) == 0u) {
            viol->stage = ST_L2;
            viol->unit = unit;
            viol->first_t = first_t;
            viol->prev_t = prev_t;
            viol->horizon = horizon;
          }
        }
      }
#endif
    }
    i = __shfl_sync(0xFFFFFFFFu, i, 0);
    e = __shfl_sync(0xFFFFFFFFu, e, 0);
    unit = __shfl_sync(0xFFFFFFFFu, unit, 0);

    uint32_t l2ch_cur = (lane == 0 && c.l2_channels) ? d.l2ch[unit] : 0u;

    for (int k = i; k < e; ++k) {
      const uint32_t id = idx[k];
      MemReq& r = pool[id];
      const uint32_t home = fa.home_gpu(r.addr);
      const uint32_t src = fa.gpu_of_cu(r.cu);
      const bool remote = (home != src);
      const uint32_t a = r.t;

      if (remote && c.xgmi_en) {
        if (lane == 0) {
          uint32_t st = a;
          int ch_occ = c.l2_ch_cycles;
          const bool is_sc1 = (r.flags & MEM_SC1) != 0;
          if (r.kind == REQ_ST && c.l2_wr_cycles > 0) ch_occ = c.l2_wr_cycles;
          else if (r.kind == REQ_ATOMIC && c.l2_atomic_cycles > 0) {
            const int sc1_m = (c.cal.enabled && c.cal.sc1_atomic_mult > 0) ? c.cal.sc1_atomic_mult : 1;
            ch_occ = is_sc1 ? (c.l2_atomic_cycles * sc1_m) : c.l2_atomic_cycles;
          }
          if (c.l2_channels) {
            st = umax(a, l2ch_cur);
            l2ch_cur = st + (uint32_t)(c.l2_iod_cycles > ch_occ ? c.l2_iod_cycles : ch_occ);
          }
          const uint32_t liod = fa.n_iod.mod(fa.local_iod(r.cu));
          const uint32_t eiod = xgmi_port_iod(c, src, home);
          const uint32_t src_hop = (c.xgmi_iod_map && c.iod_hop_lat > 0)
                                       ? iod_hop_dist(c, liod, eiod) * (uint32_t)c.iod_hop_lat : 0u;
          const uint32_t coh_pen_r = (is_sc1 && c.coh_probe_lat > 0) ? (uint32_t)c.coh_probe_lat : 0u;
          r.t = st + (uint32_t)c.l2_lat + coh_pen_r + (uint32_t)c.fabric_lat + src_hop;
          r.stage = ST_XGMI_REQ;
        }
        __syncwarp();
        continue;
      }

      const uint64_t line = fa.line_of(r.addr);
      const size_t slot = (size_t)fa.xcd_of_cu(r.cu) * (size_t)fa.l2_sets.d + (size_t)fa.l2_set(line);
      CacheLine* set = d.l2 + slot * ways;
      uint64_t* dep = d.l2dep + slot * ways;

      CacheLine cl{NO_TAG, 0u, 0u};
      if (lane < ways) cl = set[lane];
      const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, lane < ways && cl.tag == line);

      int hw = -1;
      int vi = 0;
      if (hit_mask != 0u) {
        hw = __ffs(hit_mask) - 1;
      } else {
        const uint32_t empty_mask = __ballot_sync(0xFFFFFFFFu, lane < ways && cl.tag == NO_TAG);
        if (empty_mask != 0u) {
          vi = __ffs(empty_mask) - 1;
        } else {
          uint64_t vkey = (lane < ways)
                              ? (((uint64_t)(cl.last_use & USE_MASK) << 5) | (uint64_t)lane)
                              : 0xFFFFFFFFFFFFFFFFull;
          for (int off = 16; off > 0; off >>= 1) {
            uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, vkey, off);
            if (other < vkey) vkey = other;
          }
          vi = (int)(vkey & 31ull);
        }
        if (c.l2_mshr) {
          const uint64_t my_dep = (lane < ways) ? dep[lane] : 0ull;
          const uint64_t vic_dep = __shfl_sync(0xFFFFFFFFu, my_dep, vi);
          if (vic_dep != NO_TAG) {
            const bool elig = (lane < ways && my_dep == NO_TAG);
            const uint32_t elig_empty = __ballot_sync(0xFFFFFFFFu, elig && cl.tag == NO_TAG);
            if (elig_empty != 0u) {
              vi = __ffs(elig_empty) - 1;
            } else {
              uint64_t akey = elig
                                  ? (((uint64_t)(cl.last_use & USE_MASK) << 5) | (uint64_t)lane)
                                  : 0xFFFFFFFFFFFFFFFFull;
              for (int off = 16; off > 0; off >>= 1) {
                uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, akey, off);
                if (other < akey) akey = other;
              }
              if (akey != 0xFFFFFFFFFFFFFFFFull) vi = (int)(akey & 31ull);
            }
          }
        }
      }

      if (lane == 0) {
        const bool is_nt = (r.flags & MEM_NT) != 0;
        const bool is_sc1 = (r.flags & MEM_SC1) != 0;
        uint32_t st = a;
        int ch_occ = c.l2_ch_cycles;
        if (r.kind == REQ_ST && c.l2_wr_cycles > 0) ch_occ = c.l2_wr_cycles;
        else if (r.kind == REQ_ATOMIC && c.l2_atomic_cycles > 0) {
          const int sc1_m = (c.cal.enabled && c.cal.sc1_atomic_mult > 0) ? c.cal.sc1_atomic_mult : 1;
          ch_occ = is_sc1 ? (c.l2_atomic_cycles * sc1_m) : c.l2_atomic_cycles;
        }
        if (c.l2_channels) { st = umax(a, l2ch_cur); l2ch_cur = st + (uint32_t)ch_occ; }

        const bool modifies = (r.kind == REQ_ST || r.kind == REQ_ATOMIC);
        const uint32_t dirty_flag = (c.l2_wb && modifies) ? DIRTY_BIT : 0u;
        const uint32_t coh_pen = (is_sc1 && c.coh_probe_lat > 0) ? (uint32_t)c.coh_probe_lat : 0u;

        if (hw >= 0) {
          CacheLine* h = &set[hw];
          const uint32_t use_ts = is_nt ? 0u : (st & USE_MASK);
          h->last_use = (h->last_use & DIRTY_BIT) | dirty_flag | use_ts;
          uint32_t data = st + (uint32_t)c.l2_lat + coh_pen;
          if (r.kind == REQ_ATOMIC && c.l2_atomic_cycles > 0) data += (uint32_t)c.l2_atomic_cycles;
          if (c.l2_mshr && dep[hw] != NO_TAG) {
            r.dep = dep[hw]; r.t = data; r.level = 2; r.stage = ST_JOIN;
          } else {
            uint8_t lvl = 2;
            if (h->ready > data) { data = h->ready; if (c.l2_mshr) lvl = 5; }
            if (r.kind == REQ_ATOMIC) h->ready = data;
            r.t = data + (uint32_t)c.noc_lat; r.level = lvl; r.stage = ST_DONE;
          }
        } else {
          CacheLine* vic = &set[vi];
          if (c.l2_wb && vic->tag != NO_TAG && (vic->last_use & DIRTY_BIT)) {
            if (c.l2_channels) l2ch_cur += (uint32_t)c.l2_wb_cycles;
            r.wb = 1;
            if (c.l2_wb_ic && d.wb_addr && d.wb_time) {
              const uint64_t vaddr = vic->tag * (uint64_t)c.line_bytes;
              const uint64_t vf = fa.fold_line(vaddr);
              const uint32_t vch = fa.hbm_ch_req(r, vf);
              const uint32_t vhops = (fa.home_gpu(vaddr) == src) ? fa.iod_hops(c, r, vch) : 0u;
              const uint32_t vhop = (c.noc_flit_en && vhops > 0u) ? 0u : (vhops * (uint32_t)c.iod_hop_lat);
              d.wb_addr[id] = vaddr;
              d.wb_time[id] = st + (uint32_t)c.l2_lat + (uint32_t)c.fabric_lat + vhop;
            }
          }
          const bool is_partial = (r.flags & MEM_PARTIAL) != 0;
          if (c.l2_wb_alloc && r.kind == REQ_ST && !is_nt && !is_sc1 && !is_partial && !remote) {
            vic->tag = line;
            vic->last_use = dirty_flag | (st & USE_MASK);
            const uint32_t data = st + (uint32_t)c.l2_lat;
            vic->ready = data;
            if (c.l2_mshr) dep[vi] = NO_TAG;
            r.t = data + (uint32_t)c.noc_lat;
            r.level = 2;
            r.stage = ST_DONE;
          } else {
            if (c.l2_channels && c.l2_iod_cycles > ch_occ)
              l2ch_cur += (uint32_t)(c.l2_iod_cycles - ch_occ);
            const uint64_t fl = fa.fold_line(r.addr);
            const uint32_t ch = fa.hbm_ch_req(r, fl);
            const uint32_t hops = remote ? 0u : fa.iod_hops(c, r, ch);
            r.iod_rem = (uint8_t)hops;
            const uint32_t hop = hops * (uint32_t)c.iod_hop_lat;

            vic->tag = line;
            vic->last_use = dirty_flag | (is_nt ? 0u : (st & USE_MASK));
            if (c.l2_mshr) { dep[vi] = r.gseq; vic->ready = 0; }
            else vic->ready = st + (uint32_t)c.l2_lat + (uint32_t)c.fabric_lat + hop + (uint32_t)c.ic_lat + (uint32_t)c.hbm_min();
            if (c.noc_flit_en && !remote && hops > 0u) {
              r.t = st + (uint32_t)c.l2_lat + coh_pen + (uint32_t)c.fabric_lat;
              r.stage = ST_NOC;
            } else {
              r.t = st + (uint32_t)c.l2_lat + coh_pen + (uint32_t)c.fabric_lat + hop + (remote ? (uint32_t)c.link_lat : 0u);
              r.stage = ST_IC;
            }
          }
        }
      }
      __syncwarp();
    }

    if (lane == 0 && c.l2_channels) d.l2ch[unit] = l2ch_cur;

#ifdef HSIM_CHECK_ORDER
    if (lane == 0 && e > i && unit < last_t_len) {
      uint32_t adv = last_t[unit];
      for (int k = i; k < e; ++k) {
        if (pool[idx[k]].stage != (uint8_t)ST_L2) {
          uint32_t kt = (uint32_t)((uint64_t)key[k] & t_mask);
          if (kt > adv) adv = kt;
        } else {
          break;
        }
      }
      last_t[unit] = adv;
    }
#endif
  }
}

// ------------------------------------------------------------------ Warp-cooperative ST_IC (ways <= 32)
template <typename KeyT>
__global__ void k_stage_segs_ic_warp(const Config* cfg, FastAddr fa, uint32_t horizon, int t_bits,
                                     KeyT sentinel, DevState d, MemReq* pool,
                                     const KeyT* key, const uint32_t* idx, int n,
                                     const uint32_t* seg_starts, const uint32_t* n_segs
#ifdef HSIM_CHECK_ORDER
                                     , uint32_t* last_t, uint32_t last_t_len, OrderViolInfo* viol
#endif
) {
  const uint32_t ns = *n_segs;
  const int lane = threadIdx.x & 31;
  const uint32_t warp_id = ((uint32_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t n_warps = ((uint32_t)gridDim.x * blockDim.x) >> 5;
  const Config& c = *cfg;
  const int ways = c.ic_ways;
  const uint64_t t_mask = (t_bits >= 32) ? 0xFFFFFFFFull : ((1ull << t_bits) - 1ull);
  (void)horizon; (void)t_mask;

  for (uint32_t si = warp_id; si < ns; si += n_warps) {
    int i = 0, e = 0;
    uint32_t unit = 0u;
    if (lane == 0) {
      i = (int)seg_starts[si];
      unit = (uint32_t)(key[i] >> t_bits);
      e = find_seg_end(key, i, n, t_bits, sentinel, unit);
#ifdef HSIM_CHECK_ORDER
      if (e > i && unit < last_t_len) {
        uint32_t first_t = (uint32_t)((uint64_t)key[i] & t_mask);
        uint32_t prev_t = last_t[unit];
        if (first_t < prev_t) {
          if (atomicAdd(&viol->count, 1u) == 0u) {
            viol->stage = ST_IC;
            viol->unit = unit;
            viol->first_t = first_t;
            viol->prev_t = prev_t;
            viol->horizon = horizon;
          }
        }
      }
#endif
    }
    i = __shfl_sync(0xFFFFFFFFu, i, 0);
    e = __shfl_sync(0xFFFFFFFFu, e, 0);
    unit = __shfl_sync(0xFFFFFFFFu, unit, 0);

    uint32_t icch_cur = (lane == 0 && c.ic_ch_cycles) ? d.icch[unit] : 0u;

    for (int k = i; k < e; ++k) {
      const uint32_t id = idx[k];
      MemReq& r = pool[id];
      const uint64_t line = fa.line_of(r.addr);
      const size_t ic_slot = fa.ic_set_slot(r);
      const size_t ic_base = ic_slot * (size_t)ways;
      CacheLine* set = d.ic + ic_base;

      CacheLine cl{NO_TAG, 0u, 0u};
      if (lane < ways) cl = set[lane];
      const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, lane < ways && cl.tag == line);

      int hw = -1;
      int vi = 0;
      if (hit_mask != 0u) {
        hw = __ffs(hit_mask) - 1;
      } else {
        const uint32_t empty_mask = __ballot_sync(0xFFFFFFFFu, lane < ways && cl.tag == NO_TAG);
        if (empty_mask != 0u) {
          vi = __ffs(empty_mask) - 1;
        } else {
          uint64_t vkey = (lane < ways)
                              ? (((uint64_t)(cl.last_use & USE_MASK) << 5) | (uint64_t)lane)
                              : 0xFFFFFFFFFFFFFFFFull;
          for (int off = 16; off > 0; off >>= 1) {
            uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, vkey, off);
            if (other < vkey) vkey = other;
          }
          vi = (int)(vkey & 31ull);
        }
      }

      if (lane == 0) {
        const uint32_t a = r.t;
        const bool remote = fa.is_remote(r);
        const bool is_nt = (r.flags & MEM_NT) != 0;
        const bool is_sc1 = (r.flags & MEM_SC1) != 0;
        uint32_t st = a;
        if (c.ic_ch_cycles) {
          const uint32_t xiod_occ = (c.noc_flit_en && !remote) ? 0u : ((uint32_t)r.iod_rem * (uint32_t)c.ic_xiod_cycles);
          const uint32_t atom_occ = (r.kind == REQ_ATOMIC) ? (uint32_t)c.ic_atomic_cycles : 0u;
          const uint32_t occ = (uint32_t)c.ic_ch_cycles + xiod_occ + atom_occ;
          st = umax(a, icch_cur);
          icch_cur = st + occ;
        }
        const uint32_t hop = (uint32_t)r.iod_rem * (uint32_t)c.iod_hop_lat;
        if (r.kind == REQ_WB) {
          if (hw >= 0) {
            CacheLine* h = &set[hw];
            h->last_use = (h->last_use & DIRTY_BIT) | DIRTY_BIT | (st & USE_MASK);
            r.level = 3;
            r.t = st + (uint32_t)c.ic_lat;
            r.stage = ST_DONE;
          } else {
            r.t = st + (uint32_t)c.ic_lat;
            r.stage = ST_HBM;
          }
        } else {
          const uint64_t xcd_bit = 1ull << (fa.xcd_of_cu(r.cu) & 63u);
          if (hw >= 0) {
            CacheLine* h = &set[hw];
            uint32_t dir_pen = 0u;
            if (d.ic_sharers) {
              uint64_t& sh = d.ic_sharers[ic_base + (size_t)hw];
              if (is_sc1 && (r.kind == REQ_ST || r.kind == REQ_ATOMIC)) {
                if ((sh & ~xcd_bit) != 0u) {
                  dir_pen = (uint32_t)((c.cal.enabled && c.cal.dir_inval_pen > 0) ? c.cal.dir_inval_pen : c.dir_inval_base);
                  sh = xcd_bit;
                }
              } else {
                sh |= xcd_bit;
              }
            }
            h->last_use = is_nt ? 0u : (st & USE_MASK);
            uint32_t data = umax(st + (uint32_t)c.ic_lat + dir_pen, h->ready);
            r.level = 3;
            if (remote) {
              const uint32_t dst_hop = c.xgmi_en ? hop : 0u;
              r.t = data + dst_hop;
              r.stage = ST_LINK;
            } else if (c.noc_flit_en && r.iod_rem > 0u && (r.kind == REQ_LD || r.kind == REQ_ASYNC)) {
              r.t = data + (uint32_t)c.fabric_lat;
              r.stage = ST_NOC_RSP;
            } else {
              r.t = data + (uint32_t)c.fabric_lat + hop + (uint32_t)c.noc_lat;
              r.stage = ST_DONE;
            }
          } else {
            CacheLine* vic = &set[vi];
            vic->tag = line;
            vic->last_use = is_nt ? 0u : (st & USE_MASK);
            vic->ready = st + (uint32_t)c.ic_lat + (uint32_t)c.hbm_min();
            if (d.ic_sharers) d.ic_sharers[ic_base + (size_t)vi] = xcd_bit;
            r.t = st + (uint32_t)c.ic_lat;
            r.stage = ST_HBM;
          }
        }
      }
      __syncwarp();
    }

    if (lane == 0 && c.ic_ch_cycles) d.icch[unit] = icch_cur;

#ifdef HSIM_CHECK_ORDER
    if (lane == 0 && e > i && unit < last_t_len) {
      uint32_t adv = last_t[unit];
      for (int k = i; k < e; ++k) {
        if (pool[idx[k]].stage != (uint8_t)ST_IC) {
          uint32_t kt = (uint32_t)((uint64_t)key[k] & t_mask);
          if (kt > adv) adv = kt;
        } else {
          break;
        }
      }
      last_t[unit] = adv;
    }
#endif
  }
}

// ------------------------------------------------------------------ Fast In-Order ST_HBM (no FR-FCFS stack, zero 64-bit div)
template <typename KeyT>
__global__ void k_stage_segs_hbm_inorder(const Config* cfg, FastAddr fa, uint32_t horizon, int t_bits,
                                         KeyT sentinel, DevState d, MemReq* pool,
                                         const KeyT* key, const uint32_t* idx, int n,
                                         const uint32_t* seg_starts, const uint32_t* n_segs
#ifdef HSIM_CHECK_ORDER
                                         , uint32_t* last_t, uint32_t last_t_len, OrderViolInfo* viol
#endif
) {
  const uint32_t ns = *n_segs;
  const uint32_t stride = (uint32_t)gridDim.x * blockDim.x;
  const Config& c = *cfg;
  const uint64_t t_mask = (t_bits >= 32) ? 0xFFFFFFFFull : ((1ull << t_bits) - 1ull);
  (void)horizon; (void)t_mask;

  for (uint32_t si = (uint32_t)blockIdx.x * blockDim.x + threadIdx.x; si < ns; si += stride) {
    const int i = (int)seg_starts[si];
    const uint32_t unit = (uint32_t)(key[i] >> t_bits);
    const int e = find_seg_end(key, i, n, t_bits, sentinel, unit);
#ifdef HSIM_CHECK_ORDER
    if (e > i && unit < last_t_len) {
      uint32_t first_t = (uint32_t)((uint64_t)key[i] & t_mask);
      uint32_t prev_t = last_t[unit];
      if (first_t < prev_t) {
        if (atomicAdd(&viol->count, 1u) == 0u) {
          viol->stage = ST_HBM;
          viol->unit = unit;
          viol->first_t = first_t;
          viol->prev_t = prev_t;
          viol->horizon = horizon;
        }
      }
    }
#endif
    for (int k = i; k < e; ++k) {
      hbm_issue_one_fast(c, fa, d, pool[idx[k]], unit);
    }
#ifdef HSIM_CHECK_ORDER
    if (e > i && unit < last_t_len) {
      uint32_t adv = last_t[unit];
      for (int k = i; k < e; ++k) {
        if (pool[idx[k]].stage != (uint8_t)ST_HBM) {
          uint32_t kt = (uint32_t)((uint64_t)key[k] & t_mask);
          if (kt > adv) adv = kt;
        } else {
          break;
        }
      }
      last_t[unit] = adv;
    }
#endif
  }
}

// ------------------------------------------------------------------ Fast Register-Cached xGMI ST_LINK / ST_XGMI_REQ
template <int S, typename KeyT>
__global__ void k_stage_segs_xgmi_fast(const Config* cfg, FastAddr fa, uint32_t horizon,
                                       int t_bits, KeyT sentinel, DevState d, MemReq* pool,
                                       const KeyT* key, const uint32_t* idx, int n,
                                       const uint32_t* seg_starts, const uint32_t* n_segs
#ifdef HSIM_CHECK_ORDER
                                       , uint32_t* last_t, uint32_t last_t_len, OrderViolInfo* viol
#endif
) {
  const uint32_t ns = *n_segs;
  const uint32_t stride = (uint32_t)gridDim.x * blockDim.x;
  const Config& c = *cfg;
  const uint64_t t_mask = (t_bits >= 32) ? 0xFFFFFFFFull : ((1ull << t_bits) - 1ull);
  const uint32_t arch_bdp_win = (uint32_t)(c.xgmi_prop_lat > 0 ? 2 * c.xgmi_prop_lat : 2048);
  const uint32_t bwin = (c.cal.enabled && c.cal.xgmi_bidi_win_cyc > 0)
                            ? (uint32_t)c.cal.xgmi_bidi_win_cyc : arch_bdp_win;
  const uint32_t ncred = (c.xgmi_credits > 0)
                             ? (uint32_t)(c.xgmi_credits < kMaxXgmiCredits ? c.xgmi_credits : kMaxXgmiCredits)
                             : 0u;
  const uint32_t cred_ret = (uint32_t)(2 * c.xgmi_prop_lat) +
                            ((c.cal.xgmi_cred_turn_extra > 0) ? (uint32_t)c.cal.xgmi_cred_turn_extra : 0u);
  const bool do_iod_map = (c.xgmi_iod_map && c.iod_hop_lat > 0 && fa.niod_u > 1u);
  (void)horizon; (void)t_mask;

  for (uint32_t si = (uint32_t)blockIdx.x * blockDim.x + threadIdx.x; si < ns; si += stride) {
    const int i = (int)seg_starts[si];
    const uint32_t unit = (uint32_t)(key[i] >> t_bits);
    const int e = find_seg_end(key, i, n, t_bits, sentinel, unit);
#ifdef HSIM_CHECK_ORDER
    if (e > i && unit < last_t_len) {
      uint32_t first_t = (uint32_t)((uint64_t)key[i] & t_mask);
      uint32_t prev_t = last_t[unit];
      if (first_t < prev_t) {
        if (atomicAdd(&viol->count, 1u) == 0u) {
          viol->stage = S;
          viol->unit = unit;
          viol->first_t = first_t;
          viol->prev_t = prev_t;
          viol->horizon = horizon;
        }
      }
    }
#endif
    if (!c.xgmi_en) {
      uint32_t lk = d.link[unit];
      const uint32_t fixed_lat = (uint32_t)c.link_lat + (uint32_t)c.fabric_lat + (uint32_t)c.noc_lat;
      for (int k = i; k < e; ++k) {
        MemReq& r = pool[idx[k]];
        const uint32_t start = umax(r.t, lk);
        lk = start + (uint32_t)c.link_burst;
        r.t = start + fixed_lat;
        r.stage = ST_DONE;
      }
      d.link[unit] = lk;
    } else {
      // Loop-invariant link endpoints for this directed physical wire (from_gpu -> to_gpu)
      const uint32_t from_gpu = (uint32_t)fa.num_gpu64.div((uint64_t)unit);
      const uint32_t to_gpu = (uint32_t)fa.num_gpu64.mod((uint64_t)unit);
      // For ST_XGMI_REQ on `unit`: src_gpu == from_gpu, dst_gpu == to_gpu -> in_iod on dst_gpu is constant!
      const uint32_t req_in_iod = do_iod_map ? xgmi_port_iod(c, to_gpu, from_gpu) : 0u;
      // For ST_LINK (response) on `unit`: home == from_gpu, src == to_gpu -> eiod on src (to_gpu) is constant!
      const uint32_t rsp_eiod = do_iod_map ? xgmi_port_iod(c, to_gpu, from_gpu) : 0u;

      // Register-cache shared physical wire & VC state for the entire segment
      XgmiLinkState& req_ls = d.xgmi_req[unit];
      XgmiLinkState& rsp_ls = d.xgmi_rsp[unit];
      uint64_t wire_sub = req_ls.next_subtick;
      uint64_t rsp_sub = rsp_ls.next_subtick;
      uint32_t req_head = req_ls.cred_head;
      uint32_t rsp_head = rsp_ls.cred_head;
      uint32_t req_last = req_ls.last_active_t;
      uint32_t rsp_last = rsp_ls.last_active_t;
      uint64_t req_pkts = req_ls.pkts;
      uint64_t rsp_pkts = rsp_ls.pkts;
      uint64_t req_stalls = req_ls.credit_stalls;
      uint64_t rsp_stalls = rsp_ls.credit_stalls;
      const uint32_t rsp_fixed = (uint32_t)c.xgmi_prop_lat + (uint32_t)c.fabric_lat + (uint32_t)c.noc_lat;

      for (int k = i; k < e; ++k) {
        MemReq& r = pool[idx[k]];
        const uint32_t a = r.t;
        if (S == ST_XGMI_REQ || r.stage == ST_XGMI_REQ) {
          const bool carries_data = (r.kind == REQ_ST || r.kind == REQ_ATOMIC || r.kind == REQ_WB);
          uint32_t ser_sub = carries_data ? fa.xgmi_data_sub : fa.xgmi_ctrl_sub;
          if (carries_data && c.xgmi_ack_piggy_bytes > 0 && rsp_last > 0u && a <= rsp_last + bwin)
            ser_sub = fa.xgmi_data_piggy_sub;

          uint32_t start = a;
          if (carries_data && ncred > 0u) {
            const uint32_t c_ready = req_ls.cred_ring[req_head];
            if (c_ready > start) { start = c_ready; ++req_stalls; }
          }
          uint64_t s_sub = (uint64_t)start << 4;
          if (wire_sub > s_sub) s_sub = wire_sub;
          wire_sub = s_sub + (uint64_t)ser_sub;
          const uint32_t dep_t = (uint32_t)((wire_sub + 15ull) >> 4);
          if (carries_data && ncred > 0u) {
            req_ls.cred_ring[req_head] = dep_t + cred_ret;
            if (++req_head == ncred) req_head = 0u;
          }
          req_last = dep_t;
          ++req_pkts;

          uint32_t dst_hop = 0u;
          if (do_iod_map && fa.hbm_ch.d >= fa.niod_u) {
            const uint64_t fl = fa.fold_line(r.addr);
            const uint32_t ch = fa.hbm_ch_req(r, fl);
            const uint32_t tgt_iod = fa.ch_per_iod.div(ch);
            const uint32_t dh = iod_hop_dist(c, req_in_iod, tgt_iod);
            if (dh > 0u) { dst_hop = dh * (uint32_t)c.iod_hop_lat; r.iod_rem = (uint8_t)dh; }
          }
          r.t = dep_t + (uint32_t)c.xgmi_prop_lat + dst_hop;
          r.stage = ST_IC;
        } else {
          const bool carries_data = (r.kind == REQ_LD || r.kind == REQ_ASYNC);
          uint32_t ser_sub = carries_data ? fa.xgmi_data_sub : fa.xgmi_ctrl_sub;
          if (carries_data && c.xgmi_ack_piggy_bytes > 0 && req_last > 0u && a <= req_last + bwin)
            ser_sub = fa.xgmi_data_piggy_sub;

          uint32_t start = a;
          if (carries_data && ncred > 0u) {
            const uint32_t c_ready = rsp_ls.cred_ring[rsp_head];
            if (c_ready > start) { start = c_ready; ++rsp_stalls; }
          }
          uint64_t s_sub = (uint64_t)start << 4;
          if (wire_sub > s_sub) s_sub = wire_sub;
          wire_sub = s_sub + (uint64_t)ser_sub;
          rsp_sub = wire_sub;
          const uint32_t dep_t = (uint32_t)((wire_sub + 15ull) >> 4);
          if (carries_data && ncred > 0u) {
            rsp_ls.cred_ring[rsp_head] = dep_t + cred_ret;
            if (++rsp_head == ncred) rsp_head = 0u;
          }
          rsp_last = dep_t;
          ++rsp_pkts;

          uint32_t src_hop = 0u;
          if (do_iod_map) {
            const uint32_t liod = fa.n_iod.mod(fa.local_iod(r.cu));
            src_hop = iod_hop_dist(c, liod, rsp_eiod) * (uint32_t)c.iod_hop_lat;
          }
          r.t = dep_t + rsp_fixed + src_hop;
          r.stage = ST_DONE;
        }
      }

      req_ls.next_subtick = wire_sub;
      req_ls.cred_head = req_head;
      req_ls.last_active_t = req_last;
      req_ls.pkts = req_pkts;
      req_ls.credit_stalls = req_stalls;
      rsp_ls.next_subtick = rsp_sub;
      rsp_ls.cred_head = rsp_head;
      rsp_ls.last_active_t = rsp_last;
      rsp_ls.pkts = rsp_pkts;
      rsp_ls.credit_stalls = rsp_stalls;
    }
#ifdef HSIM_CHECK_ORDER
    if (e > i && unit < last_t_len) {
      uint32_t adv = last_t[unit];
      for (int k = i; k < e; ++k) {
        if (pool[idx[k]].stage != (uint8_t)S) {
          uint32_t kt = (uint32_t)((uint64_t)key[k] & t_mask);
          if (kt > adv) adv = kt;
        } else {
          break;
        }
      }
      last_t[unit] = adv;
    }
#endif
  }
}

// ------------------------------------------------------------------ Generic compile-time specialized fallback
template <int S, typename KeyT>
__global__ void k_stage_segs_generic(const Config* cfg, uint32_t horizon, int t_bits, KeyT sentinel,
                                     DevState d, MemReq* pool,
                                     const KeyT* key, const uint32_t* idx, int n,
                                     const uint32_t* seg_starts, const uint32_t* n_segs
#ifdef HSIM_CHECK_ORDER
                                     , uint32_t* last_t, uint32_t last_t_len, OrderViolInfo* viol
#endif
) {
  const uint32_t ns = *n_segs;
  const uint32_t stride = (uint32_t)gridDim.x * blockDim.x;
  const Config& c = *cfg;
  const uint64_t t_mask = (t_bits >= 32) ? 0xFFFFFFFFull : ((1ull << t_bits) - 1ull);
  (void)t_mask;

  for (uint32_t si = (uint32_t)blockIdx.x * blockDim.x + threadIdx.x; si < ns; si += stride) {
    const int i = (int)seg_starts[si];
    const uint32_t unit = (uint32_t)(key[i] >> t_bits);
    const int e = find_seg_end(key, i, n, t_bits, sentinel, unit);
#ifdef HSIM_CHECK_ORDER
    if (e > i && unit < last_t_len) {
      uint32_t first_t = (uint32_t)((uint64_t)key[i] & t_mask);
      uint32_t prev_t = last_t[unit];
      if (first_t < prev_t) {
        if (atomicAdd(&viol->count, 1u) == 0u) {
          viol->stage = S;
          viol->unit = unit;
          viol->first_t = first_t;
          viol->prev_t = prev_t;
          viol->horizon = horizon;
        }
      }
    }
#endif
    stage_segment(c, S, d, pool, idx, i, e, horizon);
#ifdef HSIM_CHECK_ORDER
    if (e > i && unit < last_t_len) {
      uint32_t adv = last_t[unit];
      for (int k = i; k < e; ++k) {
        if (pool[idx[k]].stage != (uint8_t)S) {
          uint32_t kt = (uint32_t)((uint64_t)key[k] & t_mask);
          if (kt > adv) adv = kt;
        } else {
          break;
        }
      }
      last_t[unit] = adv;
    }
#endif
  }
}

struct HasWbPred {
  const uint64_t* a;
  __device__ __forceinline__ bool operator()(uint32_t id) const { return a[id] != NO_TAG; }
};

__global__ void k_spawn_wb(const Config* cfg, const MemReq* pool, const uint64_t* wb_addr,
                           const uint32_t* wb_time, const uint32_t* wb_sel, int nw, MemReq* dst) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= nw) return;
  const uint32_t id = wb_sel[j];
  dst[j] = make_wb_req(*cfg, pool[id], wb_addr[id], wb_time[id]);
}

// ------------------------------------------------------------------ Zero-sort L2 MSHR fill & hash-table join
__global__ void k_l2_fill_and_ht_insert(const Config* cfg, FastAddr fa, DevState d, const MemReq* pool,
                                        int n, uint64_t* ht_k, uint32_t* ht_v, uint32_t ht_mask,
                                        uint32_t* has_prim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const MemReq& r = pool[i];
  if (!is_l2_primary(r)) return;
  // Race-free in parallel: every non-WB gseq is strictly globally unique, so at most one primary
  // can ever match `dep[w] == r.gseq` for any cache way `w`.
  const Config& c = *cfg;
  const size_t slot = fa.l2_set_slot(r);
  CacheLine* set = d.l2 + slot * c.l2_ways;
  uint64_t* dep = d.l2dep + slot * c.l2_ways;
  const uint64_t line = fa.line_of(r.addr);
  const uint32_t fill_t = r.t - (uint32_t)c.noc_lat;
  for (int w = 0; w < c.l2_ways; ++w) {
    if (set[w].tag == line && dep[w] == r.gseq) {
      set[w].ready = fill_t;
      dep[w] = NO_TAG;
      break;
    }
  }
  const uint64_t gk = r.gseq;
  uint32_t hslot = (uint32_t)mix64(gk) & ht_mask;
  while (true) {
    unsigned long long prev = atomicCAS(reinterpret_cast<unsigned long long*>(&ht_k[hslot]),
                                        static_cast<unsigned long long>(NO_TAG),
                                        static_cast<unsigned long long>(gk));
    if (prev == static_cast<unsigned long long>(NO_TAG)) {
      ht_v[hslot] = r.t;
      break;
    }
    hslot = (hslot + 1u) & ht_mask;
  }
  atomicOr(has_prim, 1u);
}

__global__ void k_join_ht_lookup(const Config* cfg, MemReq* pool, int n,
                                 const uint64_t* ht_k, const uint32_t* ht_v,
                                 uint32_t ht_mask, const uint32_t* has_prim) {
  if (*has_prim == 0u) return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || pool[i].stage != ST_JOIN) return;
  const uint64_t want = pool[i].dep;
  uint32_t slot = (uint32_t)mix64(want) & ht_mask;
  while (true) {
    const uint64_t k = ht_k[slot];
    if (k == want) {
      join_resolve(*cfg, pool[i], ht_v[slot]);
      return;
    }
    if (k == NO_TAG) return;
    slot = (slot + 1u) & ht_mask;
  }
}

// ------------------------------------------------------------------ Single-pass fused Done + NotDone compaction
__global__ void k_done_flags(const MemReq* pool, int n, uint32_t* flags) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) flags[i] = (pool[i].stage == ST_DONE) ? 1u : 0u;
}

__global__ void k_scatter_done_and_keep(FastAddr fa, const MemReq* pool, int n,
                                        const uint32_t* flags, const uint32_t* done_pos,
                                        Done* done_dev, MemReq* keep_out, uint32_t* out_counts) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const MemReq& r = pool[i];
  const uint32_t dp = done_pos[i];
  const uint32_t is_d = flags[i];
  if (is_d) {
    done_dev[dp] = Done{r.gseq, r.t, r.ctx_id, r.level, (uint8_t)fa.is_remote(r), r.wb, r.iod_rem, r.arrive_t};
  } else {
    keep_out[(uint32_t)i - dp] = r;
  }
  if (i == n - 1) {
    const uint32_t nd = dp + is_d;
    out_counts[0] = nd;
    out_counts[1] = (uint32_t)n - nd;
  }
}

static_assert(sizeof(Done) % sizeof(uint2) == 0 && alignof(Done) >= alignof(uint2),
              "Done must be 8-byte aligned for uint2 mapped copy");
__global__ void k_copy_done_mapped(const Done* __restrict__ src, Done* __restrict__ dst_mapped, const uint32_t* __restrict__ counts) {
  const uint32_t nd = counts[0];
  if (nd == 0u) return;
  const uint32_t n_u2 = nd * (uint32_t)(sizeof(Done) / sizeof(uint2));
  const uint2* s2 = reinterpret_cast<const uint2*>(src);
  uint2* d2 = reinterpret_cast<uint2*>(dst_mapped);
  const uint32_t stride = (uint32_t)gridDim.x * blockDim.x;
  for (uint32_t i = (uint32_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u2; i += stride) {
    d2[i] = s2[i];
  }
}

// ------------------------------------------------------------------ GpuBackend
class GpuBackend : public IMemBackend {
 public:
  explicit GpuBackend(const Config& c) : c_(c), z_(c), fa_(FastAddr::make(c)) {
    HSIM_CK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));

    HSIM_CK(cudaMalloc(&d_cfg_, sizeof(Config)));
    HSIM_CK(cudaMemcpyAsync(d_cfg_, &c_, sizeof(Config), cudaMemcpyHostToDevice, s_));

    max_units_[ST_L2]       = std::max<size_t>(1, c.l2_channels ? z_.l2ch : (size_t)c.n_xcd() * (size_t)c.l2_sets);
    max_units_[ST_NOC]      = std::max<size_t>(1, (size_t)c.sim_gpus());
    max_units_[ST_XGMI_REQ] = std::max<size_t>(1, z_.link);
    max_units_[ST_IC]       = std::max<size_t>(1, c.ic_ch_cycles ? z_.icch : z_.ic / (size_t)c.ic_ways);
    max_units_[ST_HBM]      = std::max<size_t>(1, z_.hbm_ch);
    max_units_[ST_NOC_RSP]  = std::max<size_t>(1, (size_t)c.sim_gpus());
    max_units_[ST_LINK]     = std::max<size_t>(1, z_.link);
    int dev_id = 0, can_map = 0;
    HSIM_CK(cudaGetDevice(&dev_id));
    HSIM_CK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev_id));
    can_map_host_ = (can_map != 0);
    for (int s = 0; s < kNumStages; ++s) {
      stage_u_bits_[s] = (max_units_[s] <= 1) ? 0 : bits_needed(max_units_[s] - 1);
      if (stage_u_bits_[s] > 31) {
        std::fprintf(stderr, "ERROR: GpuBackend stage %d requires %d unit bits (> 31 max for 64-bit packed sentinel)\n",
                     s, stage_u_bits_[s]);
        std::exit(1);
      }
    }

    HSIM_CK(cudaMalloc(&d_l2_, z_.l2 * sizeof(CacheLine)));
    HSIM_CK(cudaMalloc(&d_ic_, z_.ic * sizeof(CacheLine)));
    HSIM_CK(cudaMalloc(&d_bank_, z_.banks * sizeof(BankState)));
    HSIM_CK(cudaMalloc(&d_hbm_ch_, z_.hbm_ch * sizeof(HbmChanState)));
    HSIM_CK(cudaMalloc(&d_link_, z_.link * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_l2ch_, z_.l2ch * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_icch_, z_.icch * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_l2dep_, z_.l2 * sizeof(uint64_t)));
    HSIM_CK(cudaMalloc(&d_xgmi_req_, z_.link * sizeof(XgmiLinkState)));
    HSIM_CK(cudaMalloc(&d_xgmi_rsp_, z_.link * sizeof(XgmiLinkState)));
    noc_ring_len_ = (size_t)c.sim_gpus() * 128u;
    HSIM_CK(cudaMalloc(&d_noc_ring_, noc_ring_len_ * sizeof(uint32_t)));
    if (c.cycle_mode || c.noc_flit_en) {
      HSIM_CK(cudaMalloc(&d_ic_sharers_, z_.ic * sizeof(uint64_t)));
      HSIM_CK(cudaMemsetAsync(d_ic_sharers_, 0, z_.ic * sizeof(uint64_t), s_));
    }

    k_init_cache_lines<<<(unsigned)((z_.l2 + kBlock - 1) / kBlock), kBlock, 0, s_>>>(d_l2_, z_.l2);
    k_init_cache_lines<<<(unsigned)((z_.ic + kBlock - 1) / kBlock), kBlock, 0, s_>>>(d_ic_, z_.ic);
    k_init_banks<<<(unsigned)((z_.banks + kBlock - 1) / kBlock), kBlock, 0, s_>>>(d_bank_, z_.banks);
    HSIM_CK(cudaMemsetAsync(d_hbm_ch_, 0, z_.hbm_ch * sizeof(HbmChanState), s_));
    HSIM_CK(cudaMemsetAsync(d_link_, 0, z_.link * sizeof(uint32_t), s_));
    HSIM_CK(cudaMemsetAsync(d_l2ch_, 0, z_.l2ch * sizeof(uint32_t), s_));
    HSIM_CK(cudaMemsetAsync(d_icch_, 0, z_.icch * sizeof(uint32_t), s_));
    HSIM_CK(cudaMemsetAsync(d_l2dep_, 0xFF, z_.l2 * sizeof(uint64_t), s_));
    HSIM_CK(cudaMemsetAsync(d_xgmi_req_, 0, z_.link * sizeof(XgmiLinkState), s_));
    HSIM_CK(cudaMemsetAsync(d_xgmi_rsp_, 0, z_.link * sizeof(XgmiLinkState), s_));
    HSIM_CK(cudaMemsetAsync(d_noc_ring_, 0, noc_ring_len_ * sizeof(uint32_t), s_));

    HSIM_CK(cudaMalloc(&d_cnt_, 4 * sizeof(uint32_t)));
    HSIM_CK(cudaMallocHost((void**)&h_cnt_, 4 * sizeof(uint32_t)));

#ifdef HSIM_CHECK_ORDER
    for (int s = 0; s < kNumStages; ++s) {
      HSIM_CK(cudaMalloc(&d_last_t_[s], max_units_[s] * sizeof(uint32_t)));
      HSIM_CK(cudaMemsetAsync(d_last_t_[s], 0, max_units_[s] * sizeof(uint32_t), s_));
    }
    HSIM_CK(cudaMalloc(&d_viol_, sizeof(OrderViolInfo)));
    HSIM_CK(cudaMemsetAsync(d_viol_, 0, sizeof(OrderViolInfo), s_));
    HSIM_CK(cudaMallocHost((void**)&h_viol_, sizeof(OrderViolInfo)));
#endif

    reserve(4096);
    HSIM_CK(cudaGetLastError());
    HSIM_CK(cudaStreamSynchronize(s_));
  }

  size_t pending() const override { return (size_t)npool_; }
  const char* name() const override { return "cuda-gpu"; }

  void reset_clocks_preserve_tags() override {
    k_reset_cache_clock<<<(unsigned)((z_.l2 + kBlock - 1) / kBlock), kBlock, 0, s_>>>(d_l2_, z_.l2);
    k_reset_cache_clock<<<(unsigned)((z_.ic + kBlock - 1) / kBlock), kBlock, 0, s_>>>(d_ic_, z_.ic);
    k_reset_bank_clock<<<(unsigned)((z_.banks + kBlock - 1) / kBlock), kBlock, 0, s_>>>(d_bank_, z_.banks);
    HSIM_CK(cudaMemsetAsync(d_hbm_ch_, 0, z_.hbm_ch * sizeof(HbmChanState), s_));
    HSIM_CK(cudaMemsetAsync(d_link_, 0, z_.link * sizeof(uint32_t), s_));
    HSIM_CK(cudaMemsetAsync(d_l2ch_, 0, z_.l2ch * sizeof(uint32_t), s_));
    HSIM_CK(cudaMemsetAsync(d_icch_, 0, z_.icch * sizeof(uint32_t), s_));
    HSIM_CK(cudaMemsetAsync(d_l2dep_, 0xFF, z_.l2 * sizeof(uint64_t), s_));
    HSIM_CK(cudaMemsetAsync(d_xgmi_req_, 0, z_.link * sizeof(XgmiLinkState), s_));
    HSIM_CK(cudaMemsetAsync(d_xgmi_rsp_, 0, z_.link * sizeof(XgmiLinkState), s_));
    HSIM_CK(cudaMemsetAsync(d_noc_ring_, 0, noc_ring_len_ * sizeof(uint32_t), s_));
    npool_ = 0;
#ifdef HSIM_CHECK_ORDER
    for (int s = 0; s < kNumStages; ++s)
      HSIM_CK(cudaMemsetAsync(d_last_t_[s], 0, max_units_[s] * sizeof(uint32_t), s_));
    HSIM_CK(cudaMemsetAsync(d_viol_, 0, sizeof(OrderViolInfo), s_));
#endif
    HSIM_CK(cudaGetLastError());
HSIM_CK(cudaStreamSynchronize(s_));
  }

  ~GpuBackend() override {
    if (d_cfg_) cudaFree(d_cfg_);
    if (d_l2_) cudaFree(d_l2_);
    if (d_ic_) cudaFree(d_ic_);
    if (d_bank_) cudaFree(d_bank_);
    if (d_hbm_ch_) cudaFree(d_hbm_ch_);
    if (d_link_) cudaFree(d_link_);
    if (d_l2ch_) cudaFree(d_l2ch_);
    if (d_icch_) cudaFree(d_icch_);
    if (d_l2dep_) cudaFree(d_l2dep_);
    if (d_xgmi_req_) cudaFree(d_xgmi_req_);
    if (d_xgmi_rsp_) cudaFree(d_xgmi_rsp_);
    if (d_noc_ring_) cudaFree(d_noc_ring_);
    if (d_ic_sharers_) cudaFree(d_ic_sharers_);
    if (d_cnt_) cudaFree(d_cnt_);
    if (h_cnt_) cudaFreeHost(h_cnt_);
    free_pool_buffers();
    if (d_cub_temp_) cudaFree(d_cub_temp_);
#ifdef HSIM_CHECK_ORDER
    for (int s = 0; s < kNumStages; ++s) if (d_last_t_[s]) cudaFree(d_last_t_[s]);
    if (d_viol_) cudaFree(d_viol_);
    if (h_viol_) cudaFreeHost(h_viol_);
#endif
    if (s_) cudaStreamDestroy(s_);
  }

  void advance(const std::vector<MemReq>& nr, uint32_t B, std::vector<Done>& done) override {
    done.clear();
    const int nn = (int)nr.size();
    reserve((npool_ + nn) * (c_.l2_wb_ic ? 2 : 1));

    if (nn > 0) {
      if (c_.l2_wb_ic && !l2_may_have_dirty_) {
        for (int i = 0; i < nn; ++i) {
          if (nr[i].kind == REQ_ST || nr[i].kind == REQ_ATOMIC) {
            l2_may_have_dirty_ = true;
            break;
          }
        }
      }
      std::memcpy(h_buf_, nr.data(), (size_t)nn * sizeof(MemReq));
      HSIM_CK(cudaMemcpyAsync(d_pool_ + npool_, h_buf_,
                              (size_t)nn * sizeof(MemReq), cudaMemcpyHostToDevice, s_));
      npool_ += nn;
    }
    if (npool_ == 0) return;

    const bool do_wb = (c_.l2_wb_ic && l2_may_have_dirty_);
    DevState d{d_l2_, d_ic_, d_bank_, d_hbm_ch_, d_link_, d_l2ch_, d_icch_, d_l2dep_,
               do_wb ? d_wb_addr_ : nullptr,
               do_wb ? d_wb_time_ : nullptr,
               d_xgmi_req_, d_xgmi_rsp_,
               c_.noc_flit_en ? d_noc_ring_ : nullptr,
               d_ic_sharers_};

    const bool combined_xgmi = (c_.xgmi_en && c_.xgmi_prop_lat >= c_.eff_window());

    run_stage_async<ST_L2, false>(d, B, do_wb ? d_wb_addr_ : nullptr);

    if (do_wb) {
      auto cnt_it = thrust::make_counting_iterator<uint32_t>(0u);
      size_t wb_bytes = 0;
      cub::DeviceSelect::If(nullptr, wb_bytes, cnt_it, d_wb_sel_, d_cnt_, npool_, HasWbPred{d_wb_addr_}, s_);
      ensure_cub_temp(wb_bytes);
      HSIM_CK(cub::DeviceSelect::If(d_cub_temp_, cub_temp_bytes_, cnt_it, d_wb_sel_, d_cnt_, npool_,
                                    HasWbPred{d_wb_addr_}, s_));
      HSIM_CK(cudaMemcpyAsync(h_cnt_, d_cnt_, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_));
      HSIM_CK(cudaGetLastError());
      HSIM_CK(cudaStreamSynchronize(s_));
      const int nw = (int)h_cnt_[0];
      if (nw > 0) {
        k_spawn_wb<<<grid_for(nw), kBlock, 0, s_>>>(
            d_cfg_, d_pool_, d_wb_addr_, d_wb_time_, d_wb_sel_, nw, d_pool_ + npool_);
        npool_ += nw;
      }
      d.wb_addr = nullptr;
      d.wb_time = nullptr;
    }

    if (c_.noc_flit_en) run_stage_async<ST_NOC, false>(d, B, nullptr);
    if (c_.xgmi_en && !combined_xgmi) run_stage_async<ST_XGMI_REQ, false>(d, B, nullptr);
    run_stage_async<ST_IC, false>(d, B, nullptr);
    run_stage_async<ST_HBM, false>(d, B, nullptr);
    if (c_.noc_flit_en) run_stage_async<ST_NOC_RSP, false>(d, B, nullptr);
    if (c_.num_gpu > 1) {
      if (combined_xgmi) run_stage_async<ST_LINK, true>(d, B, nullptr);
      else run_stage_async<ST_LINK, false>(d, B, nullptr);
    }

    if (c_.l2_mshr) {
      const uint32_t ht_sz = next_pow2_u32(std::max<uint32_t>(256u, (uint32_t)npool_ * 2u));
      const uint32_t ht_mask = ht_sz - 1u;
      HSIM_CK(cudaMemsetAsync(d_ht_k_, 0xFF, (size_t)ht_sz * sizeof(uint64_t), s_));
      HSIM_CK(cudaMemsetAsync(d_cnt_, 0, sizeof(uint32_t), s_));
      k_l2_fill_and_ht_insert<<<grid_for(npool_), kBlock, 0, s_>>>(
          d_cfg_, fa_, d, d_pool_, npool_, d_ht_k_, d_ht_v_, ht_mask, d_cnt_);
      k_join_ht_lookup<<<grid_for(npool_), kBlock, 0, s_>>>(
          d_cfg_, d_pool_, npool_, d_ht_k_, d_ht_v_, ht_mask, d_cnt_);
    }

    k_done_flags<<<grid_for(npool_), kBlock, 0, s_>>>(d_pool_, npool_, d_flags_);
    size_t sc_bytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, sc_bytes, d_flags_, d_done_pos_, npool_, s_);
    ensure_cub_temp(sc_bytes);
    HSIM_CK(cub::DeviceScan::ExclusiveSum(d_cub_temp_, cub_temp_bytes_, d_flags_, d_done_pos_, npool_, s_));
    k_scatter_done_and_keep<<<grid_for(npool_), kBlock, 0, s_>>>(
        fa_, d_pool_, npool_, d_flags_, d_done_pos_, d_done_dev_, d_pool2_, d_cnt_);
    if (can_map_host_) {
      const int copy_grid = std::min(64, grid_for(npool_ * (int)(sizeof(Done) / sizeof(uint2)), 256));
      k_copy_done_mapped<<<copy_grid, 256, 0, s_>>>(d_done_dev_, d_done_mapped_, d_cnt_);
    }
    HSIM_CK(cudaMemcpyAsync(h_cnt_, d_cnt_, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_));
#ifdef HSIM_CHECK_ORDER
    HSIM_CK(cudaMemcpyAsync(h_viol_, d_viol_, sizeof(OrderViolInfo), cudaMemcpyDeviceToHost, s_));
#endif
    HSIM_CK(cudaGetLastError());
    HSIM_CK(cudaStreamSynchronize(s_));
    const int nd = (int)h_cnt_[0];
    npool_ = (int)h_cnt_[1];
    std::swap(d_pool_, d_pool2_);
    if (nd > 0) {
      if (!can_map_host_) {
        HSIM_CK(cudaMemcpyAsync(h_done_, d_done_dev_, (size_t)nd * sizeof(Done), cudaMemcpyDeviceToHost, s_));
        HSIM_CK(cudaStreamSynchronize(s_));
      }
      done.assign(h_done_, h_done_ + nd);
    }

#ifdef HSIM_CHECK_ORDER
    if (h_viol_->count > 0u) {
      std::fprintf(stderr, "GPU ORDER VIOLATION stage=%d unit=%u: %u < %u (H=%u, total=%u)\n",
                   h_viol_->stage, h_viol_->unit, h_viol_->first_t, h_viol_->prev_t,
                   h_viol_->horizon, h_viol_->count);
      std::exit(4);
    }
#endif
  }

 private:
  template <int S, typename KeyT>
  void launch_stage_segs(const DevState& d, uint32_t H, int t_bits, KeyT sentinel,
                         const KeyT* sorted_keys) {
    const int max_u = (int)std::min<size_t>((size_t)npool_, max_units_[S]);
    if (S == ST_L2 && c_.l2_ways <= 32) {
      const int nwarps = std::min(max_u, 384);
      k_stage_segs_l2_warp<KeyT><<<nwarps, 32, 0, s_>>>(
          d_cfg_, fa_, H, t_bits, sentinel, d, d_pool_, sorted_keys, d_idx2_, npool_, d_seg_starts_, d_cnt_
#ifdef HSIM_CHECK_ORDER
          , d_last_t_[S], (uint32_t)max_units_[S], d_viol_
#endif
      );
      return;
    }
    if (S == ST_IC && c_.ic_ways <= 32) {
      const int nwarps = std::min(max_u, 384);
      k_stage_segs_ic_warp<KeyT><<<nwarps, 32, 0, s_>>>(
          d_cfg_, fa_, H, t_bits, sentinel, d, d_pool_, sorted_keys, d_idx2_, npool_, d_seg_starts_, d_cnt_
#ifdef HSIM_CHECK_ORDER
          , d_last_t_[S], (uint32_t)max_units_[S], d_viol_
#endif
      );
      return;
    }
    if (S == ST_HBM && !c_.hbm_frfcfs_en) {
      const int grid = std::min(max_u, 384);
      k_stage_segs_hbm_inorder<KeyT><<<grid, 1, 0, s_>>>(
          d_cfg_, fa_, H, t_bits, sentinel, d, d_pool_, sorted_keys, d_idx2_, npool_, d_seg_starts_, d_cnt_
#ifdef HSIM_CHECK_ORDER
          , d_last_t_[S], (uint32_t)max_units_[S], d_viol_
#endif
      );
      return;
    }
    if (S == ST_LINK || S == ST_XGMI_REQ) {
      const int grid = std::min(max_u, 384);
      k_stage_segs_xgmi_fast<S, KeyT><<<grid, 1, 0, s_>>>(
          d_cfg_, fa_, H, t_bits, sentinel, d, d_pool_, sorted_keys, d_idx2_, npool_, d_seg_starts_, d_cnt_
#ifdef HSIM_CHECK_ORDER
          , d_last_t_[S], (uint32_t)max_units_[S], d_viol_
#endif
      );
      return;
    }
    const int grid = std::min(max_u, 384);
    k_stage_segs_generic<S, KeyT><<<grid, 1, 0, s_>>>(
        d_cfg_, H, t_bits, sentinel, d, d_pool_, sorted_keys, d_idx2_, npool_, d_seg_starts_, d_cnt_
#ifdef HSIM_CHECK_ORDER
        , d_last_t_[S], (uint32_t)max_units_[S], d_viol_
#endif
    );
  }

  template <int S, bool CombinedXgmi>
  void run_stage_async(const DevState& d, uint32_t B, uint64_t* wb_clr) {
    const uint32_t H = CombinedXgmi ? stage_horizon(c_, ST_XGMI_REQ, B) : stage_horizon(c_, S, B);
    if (H == 0u) {
      if (wb_clr) HSIM_CK(cudaMemsetAsync(wb_clr, 0xFF, (size_t)npool_ * sizeof(uint64_t), s_));
      return;
    }
    const int u_bits = CombinedXgmi
                           ? std::max(stage_u_bits_[ST_XGMI_REQ], stage_u_bits_[ST_LINK])
                           : stage_u_bits_[S];
    const int t_bits = (H == INF32) ? 32 : ((H <= 1u) ? 1 : bits_needed((size_t)(H - 1u)));
    const int sbit = u_bits + t_bits;
    const int end_bit = sbit + 1;

    if (end_bit <= 32) {
      const uint32_t sentinel = 1u << sbit;
      k_stage_keys_packed<S, CombinedXgmi, uint32_t><<<grid_for(npool_), kBlock, 0, s_>>>(
          d_cfg_, fa_, d_pool_, npool_, H, t_bits, sentinel, d_key32_, d_idx_, wb_clr);

      size_t sort_bytes = 0;
      cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_key32_, d_key32_2_, d_idx_, d_idx2_,
                                      npool_, 0, end_bit, s_);
      ensure_cub_temp(sort_bytes);
      HSIM_CK(cub::DeviceRadixSort::SortPairs(d_cub_temp_, cub_temp_bytes_,
                                              d_key32_, d_key32_2_, d_idx_, d_idx2_,
                                              npool_, 0, end_bit, s_));

      HSIM_CK(cudaMemsetAsync(d_cnt_, 0, sizeof(uint32_t), s_));
      k_find_segs_packed<uint32_t><<<grid_for(npool_), kBlock, 0, s_>>>(
          d_key32_2_, npool_, t_bits, sentinel, d_seg_starts_, d_cnt_);
      launch_stage_segs<S, uint32_t>(d, H, t_bits, sentinel, d_key32_2_);
    } else {
      const int sbit64 = std::min(63, sbit);
      const uint64_t sentinel = 1ull << sbit64;
      const int end_bit64 = std::min(64, sbit64 + 1);
      k_stage_keys_packed<S, CombinedXgmi, uint64_t><<<grid_for(npool_), kBlock, 0, s_>>>(
          d_cfg_, fa_, d_pool_, npool_, H, t_bits, sentinel, d_key64_, d_idx_, wb_clr);

      size_t sort_bytes = 0;
      cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_key64_, d_key64_2_, d_idx_, d_idx2_,
                                      npool_, 0, end_bit64, s_);
      ensure_cub_temp(sort_bytes);
      HSIM_CK(cub::DeviceRadixSort::SortPairs(d_cub_temp_, cub_temp_bytes_,
                                              d_key64_, d_key64_2_, d_idx_, d_idx2_,
                                              npool_, 0, end_bit64, s_));

      HSIM_CK(cudaMemsetAsync(d_cnt_, 0, sizeof(uint32_t), s_));
      k_find_segs_packed<uint64_t><<<grid_for(npool_), kBlock, 0, s_>>>(
          d_key64_2_, npool_, t_bits, sentinel, d_seg_starts_, d_cnt_);
      launch_stage_segs<S, uint64_t>(d, H, t_bits, sentinel, d_key64_2_);
    }
  }

  void ensure_cub_temp(size_t bytes) {
    if (bytes <= cub_temp_bytes_) return;
    if (d_cub_temp_) HSIM_CK(cudaFree(d_cub_temp_));
    cub_temp_bytes_ = std::max(bytes, (size_t)65536);
    HSIM_CK(cudaMalloc(&d_cub_temp_, cub_temp_bytes_));
  }

  void free_pool_buffers() {
    if (d_pool_) { cudaFree(d_pool_); d_pool_ = nullptr; }
    if (d_pool2_) { cudaFree(d_pool2_); d_pool2_ = nullptr; }
    if (d_key64_) { cudaFree(d_key64_); d_key64_ = nullptr; }
    if (d_key64_2_) { cudaFree(d_key64_2_); d_key64_2_ = nullptr; }
    d_key32_ = nullptr;
    d_key32_2_ = nullptr;
    if (d_idx_) { cudaFree(d_idx_); d_idx_ = nullptr; }
    if (d_idx2_) { cudaFree(d_idx2_); d_idx2_ = nullptr; }
    if (d_wb_sel_) { cudaFree(d_wb_sel_); d_wb_sel_ = nullptr; }
    if (d_seg_starts_) { cudaFree(d_seg_starts_); d_seg_starts_ = nullptr; }
    if (d_flags_) { cudaFree(d_flags_); d_flags_ = nullptr; }
    if (d_done_pos_) { cudaFree(d_done_pos_); d_done_pos_ = nullptr; }
    if (d_wb_addr_) { cudaFree(d_wb_addr_); d_wb_addr_ = nullptr; }
    if (d_wb_time_) { cudaFree(d_wb_time_); d_wb_time_ = nullptr; }
    if (d_ht_k_) { cudaFree(d_ht_k_); d_ht_k_ = nullptr; }
    if (d_ht_v_) { cudaFree(d_ht_v_); d_ht_v_ = nullptr; }
    if (d_done_dev_) { cudaFree(d_done_dev_); d_done_dev_ = nullptr; }
    if (h_buf_) { cudaFreeHost(h_buf_); h_buf_ = nullptr; }
    if (h_done_) { cudaFreeHost(h_done_); h_done_ = nullptr; d_done_mapped_ = nullptr; }
  }

  void reserve(int n) {
    if (n <= cap_) return;
    int new_cap = cap_ ? cap_ : 4096;
    while (new_cap < n) new_cap *= 2;
    const uint32_t new_ht_cap = next_pow2_u32(std::max<uint32_t>(256u, (uint32_t)new_cap * 2u));

    MemReq* new_pool = nullptr;
    HSIM_CK(cudaMalloc(&new_pool, (size_t)new_cap * sizeof(MemReq)));
    if (npool_ > 0 && d_pool_) {
      HSIM_CK(cudaMemcpyAsync(new_pool, d_pool_, (size_t)npool_ * sizeof(MemReq), cudaMemcpyDeviceToDevice, s_));
      HSIM_CK(cudaStreamSynchronize(s_));
    }
    free_pool_buffers();
    d_pool_ = new_pool;
    HSIM_CK(cudaMalloc(&d_pool2_, (size_t)new_cap * sizeof(MemReq)));
    HSIM_CK(cudaMalloc(&d_key64_, (size_t)new_cap * sizeof(uint64_t)));
    HSIM_CK(cudaMalloc(&d_key64_2_, (size_t)new_cap * sizeof(uint64_t)));
    d_key32_ = reinterpret_cast<uint32_t*>(d_key64_);
    d_key32_2_ = reinterpret_cast<uint32_t*>(d_key64_2_);
    HSIM_CK(cudaMalloc(&d_idx_, (size_t)new_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_idx2_, (size_t)new_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_wb_sel_, (size_t)new_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_seg_starts_, (size_t)new_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_flags_, (size_t)new_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_done_pos_, (size_t)new_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_wb_addr_, (size_t)new_cap * sizeof(uint64_t)));
    HSIM_CK(cudaMalloc(&d_wb_time_, (size_t)new_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_ht_k_, (size_t)new_ht_cap * sizeof(uint64_t)));
    HSIM_CK(cudaMalloc(&d_ht_v_, (size_t)new_ht_cap * sizeof(uint32_t)));
    HSIM_CK(cudaMalloc(&d_done_dev_, (size_t)new_cap * sizeof(Done)));
    HSIM_CK(cudaMallocHost((void**)&h_buf_, (size_t)new_cap * sizeof(MemReq)));
    if (can_map_host_) {
      HSIM_CK(cudaHostAlloc((void**)&h_done_, (size_t)new_cap * sizeof(Done), cudaHostAllocMapped));
      HSIM_CK(cudaHostGetDevicePointer((void**)&d_done_mapped_, h_done_, 0));
    } else {
      HSIM_CK(cudaMallocHost((void**)&h_done_, (size_t)new_cap * sizeof(Done)));
      d_done_mapped_ = nullptr;
    }
    cap_ = new_cap;
  }

  Config c_;
  StateSizes z_;
  FastAddr fa_;
  cudaStream_t s_ = nullptr;
  Config* d_cfg_ = nullptr;
  int cap_ = 0, npool_ = 0;
  bool l2_may_have_dirty_ = false;
  bool can_map_host_ = true;
  size_t noc_ring_len_ = 0;
  size_t max_units_[kNumStages] = {};
  int stage_u_bits_[kNumStages] = {};

  void* d_cub_temp_ = nullptr;
  size_t cub_temp_bytes_ = 0;
  uint32_t* d_cnt_ = nullptr;
  uint32_t* h_cnt_ = nullptr;

  MemReq* h_buf_ = nullptr;
  Done* h_done_ = nullptr;
  Done* d_done_mapped_ = nullptr;
  Done* d_done_dev_ = nullptr;
  MemReq* d_pool_ = nullptr;
  MemReq* d_pool2_ = nullptr;
  uint64_t* d_key64_ = nullptr;
  uint64_t* d_key64_2_ = nullptr;
  uint32_t* d_key32_ = nullptr;
  uint32_t* d_key32_2_ = nullptr;
  uint32_t* d_idx_ = nullptr;
  uint32_t* d_idx2_ = nullptr;
  uint32_t* d_wb_sel_ = nullptr;
  uint32_t* d_seg_starts_ = nullptr;
  uint32_t* d_flags_ = nullptr;
  uint32_t* d_done_pos_ = nullptr;
  uint64_t* d_wb_addr_ = nullptr;
  uint32_t* d_wb_time_ = nullptr;
  uint64_t* d_ht_k_ = nullptr;
  uint32_t* d_ht_v_ = nullptr;

  CacheLine* d_l2_ = nullptr;
  CacheLine* d_ic_ = nullptr;
  BankState* d_bank_ = nullptr;
  HbmChanState* d_hbm_ch_ = nullptr;
  uint32_t* d_link_ = nullptr;
  uint32_t* d_l2ch_ = nullptr;
  uint32_t* d_icch_ = nullptr;
  uint64_t* d_l2dep_ = nullptr;
  XgmiLinkState* d_xgmi_req_ = nullptr;
  XgmiLinkState* d_xgmi_rsp_ = nullptr;
  uint32_t* d_noc_ring_ = nullptr;
  uint64_t* d_ic_sharers_ = nullptr;
#ifdef HSIM_CHECK_ORDER
  uint32_t* d_last_t_[kNumStages] = {};
  OrderViolInfo* d_viol_ = nullptr;
  OrderViolInfo* h_viol_ = nullptr;
#endif
};

}  // namespace

std::unique_ptr<IMemBackend> make_gpu_backend(const Config& c) {
  return std::unique_ptr<IMemBackend>(new GpuBackend(c));
}

}  // namespace hsim
