// main.cpp — HeteroSim CLI driver, synthetic workload generators, and microbenchmark suite.
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "hsim_arch.h"
#include "hsim_core.h"
#include "hsim_cosim.h"
#include "hsim_io_engine.h"
#include "hsim_trace.h"

using namespace hsim;

static Inst mk(Op op, int dst = -1, int s0 = -1, int s1 = -1, uint64_t addr = 0,
               uint16_t nl = 1, uint32_t aux = 0) {
  assert(dst == -1 || (dst >= 0 && dst < 640));
  assert(s0 == -1 || (s0 >= 0 && s0 < 640));
  assert(s1 == -1 || (s1 >= 0 && s1 < 640));
  Inst i; i.op = op; i.dst = (int16_t)dst; i.src0 = (int16_t)s0; i.src1 = (int16_t)s1;
  i.addr = addr; i.nlines = nl; i.aux = aux; return i;
}

// ------------------------------------------------------------------ v0.5 baseline
static std::vector<std::vector<Inst>> gen_attention_like(const Config& c, int kv_blocks,
                                                         int ctas_per_head, int remote_every, int mfma) {
  const int lines_per_wave = 4;
  std::vector<std::vector<Inst>> out(c.n_waves());
  for (int cu = 0; cu < c.n_cu(); ++cu) {
    const uint32_t g = gpu_of_cu(c, cu);
    const uint32_t cu_in_gpu = (uint32_t)cu % (uint32_t)c.cus_per_gpu();
    const uint64_t head = cu_in_gpu / (uint32_t)ctas_per_head;
    for (int w = 0; w < c.waves_per_cu; ++w) {
      auto& t = out[cu * c.waves_per_cu + w];
      auto owner = [&](int j) -> uint64_t {
        bool rem = remote_every > 0 && (j % remote_every) == remote_every - 1;
        return (uint64_t)((g + (rem ? 1 : 0)) % (uint32_t)c.num_gpu);
      };
      auto gbase = [&](uint64_t gpu) { return gpu << c.gpu_shift; };
      auto blk = [&](uint64_t region, int j) {
        return gbase(owner(j)) + region + head * (1ull << 24) +
               ((uint64_t)j * c.waves_per_cu + w) * lines_per_wave * c.line_bytes;
      };
      const uint64_t Kr = 0x10000000ull, Vr = 0x20000000ull;
      const uint64_t wid = (uint64_t)cu_in_gpu * c.waves_per_cu + w;
      const uint64_t Qa = gbase(g) + 0x30000000ull + wid * c.line_bytes;
      const uint64_t Oa = gbase(g) + 0x40000000ull + wid * c.line_bytes;
      t.push_back(mk(OP_LD, 0, -1, -1, Qa));
      t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Kr, 0), lines_per_wave));
      t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Vr, 0), lines_per_wave));
      for (int j = 0; j < kv_blocks; ++j) {
        const bool more = j + 1 < kv_blocks;
        if (more) {
          t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Kr, j + 1), lines_per_wave));
          t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Vr, j + 1), lines_per_wave));
        }
        t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(more ? 2u : 0u, WAIT_NONE, WAIT_NONE)));
        t.push_back(mk(OP_LDS, 1, -1, -1, 0, 1, 1));
        t.push_back(mk(OP_LDS, 2, -1, -1, 0, 1, 32));
        if (c.isa) t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(WAIT_NONE, 0)));
        for (int k = 0; k < 4; ++k) t.push_back(mk(OP_MMA, 4 + k, 0, 1, 0, 1, (uint32_t)mfma));
        t.push_back(mk(OP_ALU, 8, 4, 5));
        for (int k = 0; k < 5; ++k) t.push_back(mk(OP_ALU, 9 + k, 8 + k, 6));
        for (int k = 0; k < 4; ++k) t.push_back(mk(OP_MMA, 16 + k, 13, 2, 0, 1, (uint32_t)mfma));
      }
      t.push_back(mk(OP_ST, -1, 19, -1, Oa));
      t.push_back(mk(OP_EXIT));
    }
  }
  return out;
}

// ------------------------------------------------------------------ AITER Workloads
static std::vector<Workgroup> gen_aiter_fmha(const Config& c, int kv_blocks,
                                             int num_ctas, int remote_every, int mfma) {
  const int wg_waves = std::min(4, c.waves_per_cu);
  const int ctas_per_gpu = num_ctas > 0 ? num_ctas : (c.cus_per_gpu() * 3);
  const int gqa_group = 4;
  std::vector<Workgroup> grid;
  grid.reserve((size_t)c.sim_gpus() * ctas_per_gpu);

  for (int g = 0; g < c.sim_gpus(); ++g) {
    for (int cta = 0; cta < ctas_per_gpu; ++cta) {
      Workgroup wg;
      wg.target_gpu = g;
      wg.waves.resize(wg_waves);
      const uint64_t kv_head = (uint64_t)(cta / gqa_group);
      auto owner = [&](int j) -> uint64_t {
        bool rem = remote_every > 0 && c.num_gpu > 1 && (j % remote_every) == remote_every - 1;
        return (uint64_t)((g + (rem ? 1 : 0)) % c.num_gpu);
      };
      auto gbase = [&](uint64_t gpu) { return gpu << c.gpu_shift; };

      for (int w = 0; w < wg_waves; ++w) {
        auto& t = wg.waves[w];
        const uint64_t Kr = 0x10000000ull, Vr = 0x20000000ull;
        const uint64_t Qa = gbase(g) + 0x30000000ull + ((uint64_t)cta * wg_waves + w) * 4 * c.line_bytes;
        const uint64_t Oa = gbase(g) + 0x40000000ull + ((uint64_t)cta * wg_waves + w) * 4 * c.line_bytes;
        auto blk = [&](uint64_t region, int j) {
          return gbase(owner(j)) + region + kv_head * (1ull << 24) +
                 ((uint64_t)j * wg_waves + w) * 4 * c.line_bytes;
        };
        t.push_back(mk(OP_SMEM, 30, -1, -1));
        t.push_back(mk(OP_SALU, 31, 30, -1));
        t.push_back(mk(OP_LD, 0, 31, -1, Qa, 4));
        t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Kr, 0), 4));
        t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Vr, 0), 4));
        t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, 0)));
        t.push_back(mk(OP_BARRIER));

        for (int j = 0; j < kv_blocks; ++j) {
          const bool more = j + 1 < kv_blocks;
          t.push_back(mk(OP_SALU, 32, 31, -1));
          if (more) {
            t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Kr, j + 1), 4));
            t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, blk(Vr, j + 1), 4));
          }
          t.push_back(mk(OP_LDS, 1, -1, -1, 0, 1, lds_aux(4, LDS_R128)));
          t.push_back(mk(OP_LDS, 2, -1, -1, 0, 1, lds_aux(4, LDS_R128)));
          t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(WAIT_NONE, 0)));
          for (int k = 0; k < 4; ++k) t.push_back(mk(OP_MMA, 4 + k, 0, 1, 0, 1, (uint32_t)mfma));
          t.push_back(mk(OP_ALU, 8, 4, 5));
          t.push_back(mk(OP_ALU, 9, 6, 7));
          t.push_back(mk(OP_ALU, 10, 8, 9));
          for (int k = 0; k < 4; ++k) t.push_back(mk(OP_SFU, 11 + k, 10, 4 + k));
          t.push_back(mk(OP_ALU, 15, 11, 12));
          t.push_back(mk(OP_ALU, 16, 13, 14));
          t.push_back(mk(OP_SFU, 17, 15, 16));
          for (int k = 0; k < 4; ++k) t.push_back(mk(OP_MMA, 20 + k, 17, 2, 0, 1, (uint32_t)mfma));
          if (more) {
            t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
            t.push_back(mk(OP_BARRIER));
          }
        }
        t.push_back(mk(OP_ST, -1, 23, -1, Oa, 4));
        t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        t.push_back(mk(OP_EXIT));
      }
      grid.push_back(std::move(wg));
    }
  }
  return grid;
}

static std::vector<Workgroup> gen_aiter_mla(const Config& c, int kv_blocks, int num_ctas, int mfma) {
  const int wg_waves = std::min(4, c.waves_per_cu);
  const int ctas_per_gpu = num_ctas > 0 ? num_ctas : (c.cus_per_gpu() * 2);
  std::vector<Workgroup> grid;
  grid.reserve((size_t)c.sim_gpus() * ctas_per_gpu);

  for (int g = 0; g < c.sim_gpus(); ++g) {
    const uint64_t gb = (uint64_t)g << c.gpu_shift;
    for (int cta = 0; cta < ctas_per_gpu; ++cta) {
      Workgroup wg;
      wg.target_gpu = g;
      wg.waves.resize(wg_waves);
      for (int w = 0; w < wg_waves; ++w) {
        auto& t = wg.waves[w];
        t.push_back(mk(OP_SMEM, 0, -1, -1));
        t.push_back(mk(OP_LD, 1, 0, -1, gb + 0x01000000ull + (uint64_t)w * 4 * c.line_bytes, 4));
        for (int j = 0; j < kv_blocks; ++j) {
          uint64_t kv_addr = gb + 0x20000000ull +
                             (((uint64_t)cta * kv_blocks + j) * wg_waves + w) * 8 * c.line_bytes;
          t.push_back(mk(OP_SALU, 2, 0, -1));
          t.push_back(mk(OP_LD, 4, 2, -1, kv_addr, 4));
          t.push_back(mk(OP_LD, 5, 2, -1, kv_addr + 4 * c.line_bytes, 4));
          t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
          t.push_back(mk(OP_MMA, 6, 1, 4, 0, 1, (uint32_t)mfma));
          t.push_back(mk(OP_MMA, 7, 1, 5, 0, 1, (uint32_t)mfma));
          t.push_back(mk(OP_SFU, 8, 6, 7));
          t.push_back(mk(OP_ALU, 9, 8, 6));
        }
        t.push_back(mk(OP_ST, -1, 9, -1, gb + 0x50000000ull + ((uint64_t)cta * wg_waves + w) * 2 * c.line_bytes, 2));
        t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        t.push_back(mk(OP_EXIT));
      }
      grid.push_back(std::move(wg));
    }
  }
  return grid;
}

static std::vector<Workgroup> gen_aiter_gemm(const Config& c, int k_tiles, int num_ctas, int mfma) {
  const int wg_waves = std::min(4, c.waves_per_cu);
  const int ctas_per_gpu = num_ctas > 0 ? num_ctas : (c.cus_per_gpu() * 2);
  std::vector<Workgroup> grid;
  grid.reserve((size_t)c.sim_gpus() * ctas_per_gpu);

  for (int g = 0; g < c.sim_gpus(); ++g) {
    const uint64_t gb = (uint64_t)g << c.gpu_shift;
    const uint64_t next_gb = (uint64_t)((g + 1) % c.num_gpu) << c.gpu_shift;
    for (int cta = 0; cta < ctas_per_gpu; ++cta) {
      Workgroup wg;
      wg.target_gpu = g;
      wg.waves.resize(wg_waves);
      const uint64_t tile_m = (uint64_t)(cta / 16);
      const uint64_t tile_n = (uint64_t)(cta % 16);
      for (int w = 0; w < wg_waves; ++w) {
        auto& t = wg.waves[w];
        auto a_addr = [&](int k) { return gb + 0x10000000ull + (tile_m * 64 + k) * wg_waves * 2 * c.line_bytes + w * 2 * c.line_bytes; };
        auto b_addr = [&](int k) { return gb + 0x20000000ull + (tile_n * 64 + k) * wg_waves * 2 * c.line_bytes + w * 2 * c.line_bytes; };
        t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, a_addr(0), 2));
        t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, b_addr(0), 2));
        t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        t.push_back(mk(OP_BARRIER));
        for (int k = 0; k < k_tiles; ++k) {
          const bool more = k + 1 < k_tiles;
          if (more) {
            t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, a_addr(k + 1), 2));
            t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, b_addr(k + 1), 2));
          }
          t.push_back(mk(OP_LDS, 1, -1, -1, 0, 1, lds_aux(4, LDS_R128)));
          t.push_back(mk(OP_LDS, 2, -1, -1, 0, 1, lds_aux(4, LDS_R128)));
          t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(WAIT_NONE, 0)));
          for (int m = 0; m < 8; ++m)
            t.push_back(mk(OP_MMA, 10 + (m & 3), 1, 2, 0, 1, (uint32_t)mfma));
          if (more) {
            t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
            t.push_back(mk(OP_BARRIER));
          }
        }
        uint64_t off = ((uint64_t)cta * wg_waves + w) * 4 * c.line_bytes;
        t.push_back(mk(OP_ST, -1, 10, -1, gb + 0x40000000ull + off, 4));
        if (c.num_gpu > 1) t.push_back(mk(OP_ST, -1, 11, -1, next_gb + 0x48000000ull + off, 4));
        t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        t.push_back(mk(OP_EXIT));
      }
      grid.push_back(std::move(wg));
    }
  }
  return grid;
}

static std::vector<Workgroup> gen_aiter_moe(const Config& c, int k_tiles, int mfma) {
  const int wg_waves = std::min(4, c.waves_per_cu);
  std::vector<Workgroup> grid;
  for (int g = 0; g < c.sim_gpus(); ++g) {
    const int base_ctas = c.cus_per_gpu();
    const int ctas_here = (g == 0) ? (base_ctas * 5 / 2) : (g == 1 ? (base_ctas * 3 / 2) : base_ctas);
    const uint64_t gb = (uint64_t)g << c.gpu_shift;
    for (int cta = 0; cta < ctas_here; ++cta) {
      Workgroup wg;
      wg.target_gpu = g;
      wg.waves.resize(wg_waves);
      const uint64_t src_gpu = (uint64_t)((g + (cta % c.num_gpu)) % c.num_gpu);
      const uint64_t src_gb = src_gpu << c.gpu_shift;
      for (int w = 0; w < wg_waves; ++w) {
        auto& t = wg.waves[w];
        t.push_back(mk(OP_LD, 1, -1, -1, src_gb + 0x10000000ull + ((uint64_t)cta * wg_waves + w) * 4 * c.line_bytes, 4));
        for (int k = 0; k < k_tiles; ++k) {
          uint64_t w_addr = gb + 0x20000000ull + (((uint64_t)k * wg_waves + w) * 4) * c.line_bytes;
          t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, w_addr, 4));
          t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
          t.push_back(mk(OP_BARRIER));
          t.push_back(mk(OP_LDS, 2, -1, -1, 0, 1, lds_aux(4, LDS_R128)));
          t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(WAIT_NONE, 0)));
          for (int m = 0; m < 4; ++m) t.push_back(mk(OP_MMA, 6 + m, 1, 2, 0, 1, (uint32_t)mfma));
        }
        t.push_back(mk(OP_SFU, 10, 6, -1));
        t.push_back(mk(OP_ALU, 11, 10, 7));
        t.push_back(mk(OP_ST, -1, 11, -1, gb + 0x40000000ull + ((uint64_t)cta * wg_waves + w) * 2 * c.line_bytes, 2));
        t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        t.push_back(mk(OP_EXIT));
      }
      grid.push_back(std::move(wg));
    }
  }
  return grid;
}

// Realistic AITER Fused MoE LLM Inference Workload (DeepSeek-V3 / Qwen3-MoE FP8):
//   - Models Zipfian Top-K expert routing skew (hot experts get 4x-8x more token tiles)
//   - Phase 1: Uncoalesced strided token gather (stride = 56 lines = 7168 B hidden dim)
//   - Phase 2: Stage-1 Gate+Up Grouped GEMM (buffer_load_to_lds with optional NT=1 + LDS_R128 + FP8 MFMA + SiLU)
//   - Phase 3: Stage-2 Down Grouped GEMM + Weighted Combine (OP_ATOMIC scatter-add with SC1 device scope)
//   - Supports XCD-aware expert swizzling (--xcd-swizzle 1) vs naive round-robin (--xcd-swizzle 0)
struct MoeParams {
  bool is_prefill = false;
  int experts = 32;      // local experts per GPU (e.g., 256 / EP8 = 32)
  int topk = 8;
  int tokens = 16;       // decode default=16, prefill default=256
  double skew = 0.8;     // Zipf exponent (0 = uniform, 0.8 = realistic hot-expert skew)
  bool use_nt = true;    // CDNA3 __builtin_nontemporal_load on streaming expert weights
  bool xcd_swizzle = true;
};

static std::vector<Workgroup> gen_aiter_moe_llm(const Config& c, const MoeParams& mp, int mfma) {
  const int wg_waves = std::min(4, c.waves_per_cu);
  const int n_exp = std::max(1, mp.experts);
  const int tot_assign = std::max(n_exp, mp.tokens * mp.topk);

  // Zipfian token distribution across local experts
  std::vector<double> wts(n_exp, 0.0);
  double wsum = 0.0;
  for (int e = 0; e < n_exp; ++e) {
    wts[e] = 1.0 / std::pow((double)(e + 1), mp.skew);
    wsum += wts[e];
  }
  std::vector<int> exp_toks(n_exp, 0);
  int assigned = 0;
  for (int e = 0; e < n_exp; ++e) {
    int cnt = (int)std::round((double)tot_assign * wts[e] / wsum);
    if (cnt < 1 && mp.is_prefill) cnt = 1;
    exp_toks[e] = cnt;
    assigned += cnt;
  }
  exp_toks[0] += std::max(0, tot_assign - assigned);

  // Tile parameters: decode is memory-bound (1-2 M tiles/expert, small MFMA/tile),
  // prefill is compute-bound (many M tiles/expert, deeper K reuse)
  const int tile_m = mp.is_prefill ? 32 : 8;
  const int n_tiles = mp.is_prefill ? 4 : 4;  // N-dimension tiles per expert
  const int k_steps = mp.is_prefill ? 12 : 8; // K-dimension steps (hidden 7168 / K-tile)
  const uint32_t hidden_stride_lines = 56u;   // 7168 B / 128 B = 56 cache lines between token rows
  const uint8_t w_flags = mp.use_nt ? MEM_NT : MEM_NONE;

  std::vector<Workgroup> grid;
  for (int g = 0; g < c.sim_gpus(); ++g) {
    const uint64_t gb = (uint64_t)g << c.gpu_shift;
    // Hot shared activation buffer (2 MB): benefits from NT=1 not thrashing L2!
    const uint64_t act_base = gb + 0x01000000ull;
    // Streaming expert weights: 16 MB per expert (32 experts = 512 MB > 256 MB MALL!)
    const uint64_t w1_base  = gb + 0x20000000ull;
    const uint64_t w2_base  = gb + 0x60000000ull;
    // Output combine buffer (shared across top-k experts -> atomic scatter-add)
    const uint64_t out_base = gb + 0x04000000ull;

    for (int e = 0; e < n_exp; ++e) {
      if (exp_toks[e] <= 0) continue;
      const int m_tiles = (exp_toks[e] + tile_m - 1) / tile_m;
      const int mfma_per_k = mp.is_prefill ? 6 : 2;  // higher arithmetic intensity in prefill

      for (int mt = 0; mt < m_tiles; ++mt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
          Workgroup wg;
          wg.target_gpu = g;
          // XCD swizzling: pin all tiles of expert e to the same XCD for 4 MB L2 weight reuse
          wg.target_xcd = mp.xcd_swizzle ? (e % c.xcd_per_gpu) : -1;
          wg.waves.resize(wg_waves);

          for (int w = 0; w < wg_waves; ++w) {
            auto& t = wg.waves[w];
            // Load router metadata / scales from sL1
            t.push_back(mk(OP_SMEM, 30, -1, -1));
            t.push_back(mk(OP_SALU, 31, 30, -1));

            // Phase 1: Uncoalesced strided token gather (stride=56 lines -> TLB + row-miss pressure)
            const uint64_t tok_id = (uint64_t)((e * 7 + mt * tile_m + w) % std::max(1, mp.tokens));
            const uint64_t tok_addr = act_base + tok_id * hidden_stride_lines * c.line_bytes;
            t.push_back(mk(OP_LD, 0, 31, -1, tok_addr, 4, mem_aux(hidden_stride_lines, MEM_NONE)));

            auto w1_addr = [&](int k) {
              return w1_base + (uint64_t)e * (16ull << 20) +
                     ((uint64_t)nt * k_steps + k) * wg_waves * 4 * c.line_bytes + w * 4 * c.line_bytes;
            };
            auto w2_addr = [&](int k) {
              return w2_base + (uint64_t)e * (16ull << 20) +
                     ((uint64_t)nt * k_steps + k) * wg_waves * 4 * c.line_bytes + w * 4 * c.line_bytes;
            };

            // Phase 2: Stage-1 Gate+Up Grouped GEMM (software pipelined buffer_load_to_lds)
            t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, w1_addr(0), 4, mem_aux(1, w_flags)));
            t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, 0)));
            t.push_back(mk(OP_BARRIER));

            for (int k = 0; k < k_steps; ++k) {
              const bool more = k + 1 < k_steps;
              if (more) t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, w1_addr(k + 1), 4, mem_aux(1, w_flags)));
              // Reload hot activation slice (tests whether weights thrashed L2!)
              t.push_back(mk(OP_LD, 1, -1, -1, tok_addr + (uint64_t)(k & 3) * 4 * c.line_bytes, 2));
              t.push_back(mk(OP_LDS, 2, -1, -1, 0, 1, lds_aux(4, LDS_R128)));
              t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(more ? 1 : 0, 0)));
              for (int m = 0; m < mfma_per_k; ++m)
                t.push_back(mk(OP_MMA, 8 + (m & 3), 1, 2, 0, 1, (uint32_t)mfma));
              if (more) t.push_back(mk(OP_BARRIER));
            }
            // SiLU activation (SFU exp + VALU mul)
            t.push_back(mk(OP_SFU, 12, 8, -1));
            t.push_back(mk(OP_ALU, 13, 12, 9));

            // Phase 3: Stage-2 Down Grouped GEMM (half K steps) + Weighted Combine Atomic Scatter-Add
            const int k2 = std::max(2, k_steps / 2);
            t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, w2_addr(0), 4, mem_aux(1, w_flags)));
            t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
            t.push_back(mk(OP_BARRIER));
            for (int k = 0; k < k2; ++k) {
              const bool more = k + 1 < k2;
              if (more) t.push_back(mk(OP_CP_ASYNC, -1, -1, -1, w2_addr(k + 1), 4, mem_aux(1, w_flags)));
              t.push_back(mk(OP_LDS, 3, -1, -1, 0, 1, lds_aux(4, LDS_R128)));
              t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(more ? 1 : 0, 0)));
              for (int m = 0; m < mfma_per_k; ++m)
                t.push_back(mk(OP_MMA, 16 + (m & 3), 13, 3, 0, 1, (uint32_t)mfma));
              if (more) t.push_back(mk(OP_BARRIER));
            }
            // Weighted combine: global_atomic_pk_add_bf16 back to shared output hidden states (SC1 device scope)
            const uint64_t out_addr = out_base + tok_id * hidden_stride_lines * c.line_bytes +
                                      (uint64_t)nt * 4 * c.line_bytes;
            t.push_back(mk(OP_ATOMIC, -1, 16, -1, out_addr, 2, mem_aux(1, MEM_SC1)));
            t.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
            t.push_back(mk(OP_EXIT));
          }
          grid.push_back(std::move(wg));
        }
      }
    }
  }
  return grid;
}

static SharedCycleClock* g_shared_clock = nullptr;
static FabricFeedbackBackend* g_fabric_backend = nullptr;

// P3-A external (cross-GPU / cross-kernel) signal injection: `--signal-events <json>`
struct ExternalSignal {
  uint32_t t = 0;
  uint64_t addr = 0;
  uint8_t mode = 0;  // 0 = SET, 1 = ADD
  uint64_t val = 0;
};
static std::vector<ExternalSignal> g_signal_events;
static void inject_signals(Sim& sim) {
  for (const auto& e : g_signal_events) sim.add_external_signal(e.t, e.addr, e.mode, e.val);
}
static bool load_signal_events(const std::string& path, std::string& err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) { err = "cannot open " + path; return false; }
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string text = ss.str();
  hsim_io::JVal root;
  hsim_io::JParser jp(text);
  if (!jp.parse(root)) { err = "invalid JSON in " + path; return false; }
  const hsim_io::JVal* arr = (root.type == hsim_io::JVal::ARR) ? &root : root.get("events");
  if (!arr || arr->type != hsim_io::JVal::ARR) { err = "expected an array of events in " + path; return false; }
  for (const auto& ev : arr->arr) {
    ExternalSignal s;
    s.t = (uint32_t)hsim_io::jnum(ev.get("cycle"), 0.0);
    const hsim_io::JVal* a = ev.get("addr");
    if (a && a->type == hsim_io::JVal::STR) s.addr = std::strtoull(a->str.c_str(), nullptr, 0);
    else s.addr = (uint64_t)hsim_io::jnum(a, 0.0);
    s.val = (uint64_t)hsim_io::jnum(ev.get("value"), 1.0);
    const std::string op = hsim_io::jstr(ev.get("op"), "set");
    s.mode = (op == "add" || op == "inc") ? 1 : 0;
    g_signal_events.push_back(s);
  }
  return !g_signal_events.empty();
}
static void print_p2a(const Stats& s) {
  if (s.ev_waits || s.ev_wakes || s.ev_timeouts || s.ev_polls || s.signal_writes || s.stall_event)
    std::printf("  [Events] waits=%llu wakes=%llu timeouts=%llu polls=%llu | signal_writes=%llu | stall_event_cycles=%llu\n",
                (unsigned long long)s.ev_waits, (unsigned long long)s.ev_wakes,
                (unsigned long long)s.ev_timeouts, (unsigned long long)s.ev_polls,
                (unsigned long long)s.signal_writes, (unsigned long long)s.stall_event);
  if (s.sdma_ops)
    std::printf("  [SDMA] ops=%llu bytes=%llu src_read_lines=%llu stall_cycles=%llu\n",
                (unsigned long long)s.sdma_ops, (unsigned long long)s.sdma_bytes,
                (unsigned long long)s.sdma_src_read_lines,
                (unsigned long long)s.sdma_stall_cycles);
  if (s.dom_xgmi_reqs || s.dom_rdma_reqs || s.dom_host_reqs)
    std::printf("  [Domains] xgmi=%llu rdma=%llu host=%llu | rdma_bytes=%llu host_bytes=%llu\n",
                (unsigned long long)s.dom_xgmi_reqs, (unsigned long long)s.dom_rdma_reqs,
                (unsigned long long)s.dom_host_reqs,
                (unsigned long long)s.dom_rdma_bytes, (unsigned long long)s.dom_host_bytes);
  if (s.sdma_ctrl_cycles || s.sdma_sched_cycles || s.sdma_copy_cycles || s.sdma_sync_cycles ||
      s.sdma_bcst_ops || s.sdma_atomic_ops)
    std::printf("  [SDMAStages] ctrl=%llu sched=%llu copy=%llu sync=%llu | bcst=%llu atomic=%llu\n",
                (unsigned long long)s.sdma_ctrl_cycles, (unsigned long long)s.sdma_sched_cycles,
                (unsigned long long)s.sdma_copy_cycles, (unsigned long long)s.sdma_sync_cycles,
                (unsigned long long)s.sdma_bcst_ops, (unsigned long long)s.sdma_atomic_ops);
  if (s.atomic_if_reqs || s.atomic_downgraded || s.atomic_unsupported)
    std::printf("  [Atomic] if_reqs=%llu downgraded=%llu unsupported=%llu\n",
                (unsigned long long)s.atomic_if_reqs, (unsigned long long)s.atomic_downgraded,
                (unsigned long long)s.atomic_unsupported);
  if (s.fence_insts)
    std::printf("  [Fence] ops=%llu wb_lines=%llu stall_cycles=%llu\n",
                (unsigned long long)s.fence_insts, (unsigned long long)s.fence_wb_lines,
                (unsigned long long)s.stall_fence);
  if (s.tickets_claimed || s.tiles_claimed)
    std::printf("  [Persistent] tickets=%llu tiles=%llu\n",
                (unsigned long long)s.tickets_claimed, (unsigned long long)s.tiles_claimed);
  if (s.gather_vmem_insts || s.addrtable_hits)
    std::printf("  [Pattern] gather_vmem=%llu addrtable_hits=%llu\n",
                (unsigned long long)s.gather_vmem_insts, (unsigned long long)s.addrtable_hits);
}

static void print_trace_header(const TraceHeader& hdr) {
  if (hdr.schema_ver == 0) return;
  std::printf("  [Header] schema_ver=%u arch=%s grid=%u block=%u k_tile_scale=%.4f regions=%zu\n",
              hdr.schema_ver, hdr.arch.empty() ? "unknown" : hdr.arch.c_str(),
              hdr.grid, hdr.block, hdr.k_tile_scale, hdr.regions.size());
}

// Parse `--fabric-feedback <bw_gbps>,<latency_us>,<credit_bytes>,<mtu_bytes>` with validation
// (review M-6: the previous code ignored sscanf failures and parsed the spec twice).
static bool parse_fabric_spec(const std::string& spec, CycleFabricConfig& fc, std::string& err) {
  double bw = 0.0, lat = 0.0;
  long long credit = 0;
  int mtu = 0;
  const int n = std::sscanf(spec.c_str(), "%lf,%lf,%lld,%d", &bw, &lat, &credit, &mtu);
  if (n != 4) {
    err = "expected <bw_gbps>,<latency_us>,<credit_bytes>,<mtu_bytes>";
    return false;
  }
  if (!(bw > 0.0) || !(lat >= 0.0) || credit < 0 || mtu <= 0) {
    err = "require bw_gbps > 0, latency_us >= 0, credit_bytes >= 0, mtu_bytes > 0";
    return false;
  }
  fc.bw_gbps = bw;
  fc.latency_us = lat;
  fc.credit_bytes = credit;
  fc.mtu_bytes = mtu;
  return true;
}

static std::vector<Sim::TilePlan> g_routing_plan;
static bool load_routing_plan(const std::string& path, std::string& err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) { err = "cannot open " + path; return false; }
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string text = ss.str();
  hsim_io::JVal root;
  hsim_io::JParser jp(text);
  if (!jp.parse(root)) { err = "invalid JSON in " + path; return false; }
  const hsim_io::JVal* arr = (root.type == hsim_io::JVal::ARR) ? &root : root.get("tiles");
  if (!arr || arr->type != hsim_io::JVal::ARR) { err = "expected tiles array in " + path; return false; }
  g_routing_plan.clear();
  for (const auto& t : arr->arr) {
    Sim::TilePlan tp;
    tp.expected_sends = (uint32_t)hsim_io::jnum(t.get("expected_sends"), 0.0);
    tp.dst_gpu = (uint32_t)hsim_io::jnum(t.get("dst_gpu"), 0.0);
    tp.weight_off = (uint64_t)hsim_io::jnum(t.get("weight_off"), 0.0);
    g_routing_plan.push_back(tp);
  }
  return true;
}

static Stats run_one(const Config& c, IMemBackend* be, SchedPolicy p,
                     const std::vector<std::vector<Inst>>& tr, double* ms,
                     TimelineSnapshot* out_tl = nullptr) {
  Sim sim(c, be, p);
  sim.set_shared_clock(g_shared_clock);
  if (!g_routing_plan.empty()) sim.set_routing_plan(g_routing_plan);
  sim.load(tr);
  inject_signals(sim);
  auto t0 = std::chrono::steady_clock::now();
  Stats s = sim.run();
  *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out_tl) *out_tl = sim.timeline_snapshot();
  return s;
}

static Stats run_grid(const Config& c, IMemBackend* be, SchedPolicy p,
                      const std::vector<Workgroup>& grid, double* ms,
                      TimelineSnapshot* out_tl = nullptr) {
  Sim sim(c, be, p);
  sim.set_shared_clock(g_shared_clock);
  if (!g_routing_plan.empty()) sim.set_routing_plan(g_routing_plan);
  sim.load_grid(grid);
  inject_signals(sim);
  auto t0 = std::chrono::steady_clock::now();
  Stats s = sim.run();
  *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out_tl) *out_tl = sim.timeline_snapshot();
  return s;
}

static std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char ch : s) {
    if (ch == '\\') out += "\\\\";
    else if (ch == '"') out += "\\\"";
    else if (ch == '\b') out += "\\b";
    else if (ch == '\f') out += "\\f";
    else if (ch == '\n') out += "\\n";
    else if (ch == '\r') out += "\\r";
    else if (ch == '\t') out += "\\t";
    else if (ch < 0x20u) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)ch);
      out += buf;
    } else {
      out.push_back((char)ch);
    }
  }
  return out;
}

static bool load_lockstep_manifest(const std::string& path,
                                   std::vector<KernelDispatch>& out_kernels,
                                   int& out_gpus,
                                   int gpu_shift,
                                   std::string& err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) { err = "cannot open lockstep manifest " + path; return false; }
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string text = ss.str();
  hsim_io::JVal root;
  hsim_io::JParser jp(text);
  if (!jp.parse(root) || root.type != hsim_io::JVal::OBJ) {
    err = "invalid JSON in lockstep manifest " + path;
    return false;
  }
  out_gpus = (int)hsim_io::jnum(root.get("gpus"), 0.0);
  const hsim_io::JVal* ks = root.get("kernels");
  if (!ks || ks->type != hsim_io::JVal::ARR || ks->arr.empty()) {
    err = "lockstep manifest missing non-empty kernels[]";
    return false;
  }
  std::string base_dir;
  const size_t sl = path.find_last_of("/\\");
  if (sl != std::string::npos) base_dir = path.substr(0, sl + 1);

  auto resolve_path = [&](const std::string& p) -> std::string {
    if (p.empty() || p[0] == '/' || base_dir.empty()) return p;
    std::ifstream chk(p);
    if (chk.is_open()) return p;
    return base_dir + p;
  };

  out_kernels.clear();
  out_kernels.reserve(ks->arr.size());
  for (size_t i = 0; i < ks->arr.size(); ++i) {
    const auto& item = ks->arr[i];
    if (item.type != hsim_io::JVal::OBJ) continue;
    KernelDispatch kd;
    kd.name = hsim_io::jstr(item.get("name"), "kernel_" + std::to_string(i));
    kd.role = hsim_io::jstr(item.get("role"), "compute");
    kd.co_source = hsim_io::jstr(item.get("co_source"), "");
    kd.binding_mode = hsim_io::jstr(item.get("binding_mode"), "real_co_compute");
    kd.launch_cyc = (int)hsim_io::jnum(item.get("launch_cyc"), -1.0);
    kd.start_delay_cyc = (uint32_t)std::max(0.0, hsim_io::jnum(item.get("start_delay_cyc"), 0.0));
    if (const hsim_io::JVal* aov = item.get("arrival_offset_cyc_by_gpu"); aov && aov->type == hsim_io::JVal::ARR) {
      kd.arrival_offset_cyc_by_gpu.reserve(aov->arr.size());
      for (const auto& elem : aov->arr) {
        kd.arrival_offset_cyc_by_gpu.push_back((uint32_t)std::max(0.0, hsim_io::jnum(&elem, 0.0)));
      }
    }
    kd.flush_l1 = hsim_io::jbool(item.get("flush_l1"), true);
    kd.flush_l2 = hsim_io::jbool(item.get("flush_l2"), false);
    if (const hsim_io::JVal* sv = item.get("stream")) {
      if (sv->type == hsim_io::JVal::STR && !sv->str.empty()) kd.stream = sv->str;
      else if (sv->type == hsim_io::JVal::NUM) kd.stream = std::to_string((int)sv->num);
    }
    if (const hsim_io::JVal* wev = item.get("wait_events"); wev && wev->type == hsim_io::JVal::ARR) {
      for (const auto& elem : wev->arr)
        if (elem.type == hsim_io::JVal::STR && !elem.str.empty()) kd.wait_events.push_back(elem.str);
    }
    if (const hsim_io::JVal* rev = item.get("record_events"); rev && rev->type == hsim_io::JVal::ARR) {
      for (const auto& elem : rev->arr)
        if (elem.type == hsim_io::JVal::STR && !elem.str.empty()) kd.record_events.push_back(elem.str);
    }
    const std::string tpath = resolve_path(hsim_io::jstr(item.get("trace"), ""));
    if (tpath.empty()) {
      err = "kernel[" + std::to_string(i) + "] (" + kd.name + ") missing trace path";
      return false;
    }
    if (!load_htr_trace(tpath, kd.grid, gpu_shift)) {
      err = "failed to load trace " + tpath + " for kernel " + kd.name;
      return false;
    }
    const std::string apath = resolve_path(hsim_io::jstr(item.get("addr_trace"), ""));
    if (!apath.empty()) {
      if (!load_dynamic_addr_trace(apath, kd.grid, gpu_shift)) {
        err = "failed to load addr_trace " + apath + " for kernel " + kd.name;
        return false;
      }
    }
    out_kernels.push_back(std::move(kd));
  }
  if (out_kernels.empty()) { err = "no kernels loaded from lockstep manifest"; return false; }
  return true;
}

static LockstepResult run_lockstep_grid(const Config& c, IMemBackend* be, SchedPolicy p,
                                        const std::vector<KernelDispatch>& kernels, double* ms) {
  Sim sim(c, be, p);
  sim.set_shared_clock(g_shared_clock);
  if (!g_routing_plan.empty()) sim.set_routing_plan(g_routing_plan);
  inject_signals(sim);
  auto t0 = std::chrono::steady_clock::now();
  LockstepResult res = sim.run_lockstep(kernels);
  *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

static void write_wake_and_buckets_json(std::ofstream& ofs,
                                        const std::vector<WakeFlow>& wake_flows,
                                        const FabricFeedbackBackend* fb,
                                        uint64_t total_cycles,
                                        double cyc_to_us,
                                        bool trailing_comma) {
  ofs << "  \"wake_flows\": [\n";
  for (size_t i = 0; i < wake_flows.size(); ++i) {
    const auto& wf = wake_flows[i];
    const uint32_t sig_c = std::min(wf.signal_cycle, wf.wake_cycle);
    ofs << "    {\"src_gpu\": " << wf.src_gpu
        << ", \"dst_gpu\": " << wf.dst_gpu
        << ", \"phase\": \"" << json_escape(wf.phase_id >= 0 ? phase_name(wf.phase_id) : "") << "\""
        << ", \"kernel_idx\": " << wf.kernel_idx
        << ", \"wait_start_cycle\": " << wf.wait_start_cycle
        << ", \"signal_cycle\": " << sig_c
        << ", \"wake_cycle\": " << wf.wake_cycle
        << ", \"wait_start_us\": " << ((double)wf.wait_start_cycle * cyc_to_us)
        << ", \"signal_us\": " << ((double)sig_c * cyc_to_us)
        << ", \"wake_us\": " << ((double)wf.wake_cycle * cyc_to_us)
        << ", \"addr\": " << wf.addr << "}";
    if (i + 1 < wake_flows.size()) ofs << ",";
    ofs << "\n";
  }
  ofs << "  ],\n";
  std::vector<FabricTimeBucket> buckets;
  if (fb) buckets = fb->build_time_buckets((uint32_t)std::min<uint64_t>(total_cycles, (uint64_t)INF32 - 1u), 24);
  ofs << "  \"counter_buckets\": [\n";
  for (size_t i = 0; i < buckets.size(); ++i) {
    const auto& b = buckets[i];
    const double dt_s = (double)(b.end_cycle > b.start_cycle ? (b.end_cycle - b.start_cycle) : 1u) * cyc_to_us * 1e-6;
    const double bw_gbps = (dt_s > 0.0) ? ((double)b.tx_bytes / 1e9 / dt_s) : 0.0;
    const double mid_us = 0.5 * ((double)b.start_cycle + (double)b.end_cycle) * cyc_to_us;
    ofs << "    {\"ts_us\": " << mid_us
        << ", \"start_cycle\": " << b.start_cycle
        << ", \"end_cycle\": " << b.end_cycle
        << ", \"tx_bytes\": " << b.tx_bytes
        << ", \"bw_gbps\": " << bw_gbps
        << ", \"queue_cycles\": " << b.queue_cycles
        << ", \"vc0_queue_cycles\": " << b.vc0_queue_cycles
        << ", \"vc1_queue_cycles\": " << b.vc1_queue_cycles
        << ", \"remote_reqs\": " << b.remote_reqs << "}";
    if (i + 1 < buckets.size()) ofs << ",";
    ofs << "\n";
  }
  ofs << "  ]" << (trailing_comma ? "," : "") << "\n";
}

static void write_layer2_disclosures_json(std::ostream& os,
                                          const std::vector<Layer2Disclosure>& ds,
                                          bool indent_key = true) {
  if (indent_key) os << "  \"layer2_disclosures\": [\n";
  else os << "[";
  for (size_t i = 0; i < ds.size(); ++i) {
    const auto& d = ds[i];
    if (indent_key) os << "    ";
    os << "{\"layer\": \"" << json_escape(d.layer)
       << "\", \"policy\": \"" << json_escape(d.policy)
       << "\", \"code\": \"" << json_escape(d.code)
       << "\", \"kind\": \"" << json_escape(d.kind)
       << "\", \"summary\": \"" << json_escape(d.summary)
       << "\", \"source\": \"" << json_escape(d.source)
       << "\", \"error_budget_pct\": " << d.error_budget_pct
       << ", \"fallback_triggered\": " << (d.fallback_triggered ? "true" : "false");
    if (!d.skip_reason.empty()) {
      os << ", \"skip_reason\": \"" << json_escape(d.skip_reason) << "\"";
    }
    if (d.has_m1_metrics) {
      os << ", \"sampled_iters\": " << d.sampled_iters
         << ", \"total_iters\": " << d.total_iters
         << ", \"cv_max\": " << d.cv_max
         << ", \"extrapolated_cycles\": " << d.extrapolated_cycles
         << ", \"saved_cycles\": " << d.saved_cycles;
    }
    if (d.has_m2_metrics) {
      os << ", \"scale\": " << d.scale
         << ", \"active_xcds\": " << d.active_xcds
         << ", \"orig_xcds\": " << d.orig_xcds;
    }
    if (d.has_m4_metrics) {
      os << ", \"fast_window_mult\": " << d.fast_window_mult
         << ", \"fast_windows\": " << d.fast_windows
         << ", \"exact_windows\": " << d.exact_windows
         << ", \"fallback_to_1x_events\": " << d.fallback_to_1x_events;
    }
    os << "}";
    if (i + 1 < ds.size()) os << (indent_key ? ",\n" : ", ");
    else if (indent_key) os << "\n";
  }
  if (indent_key) os << "  ]";
  else os << "]";
}

static void print_layer2_disclosures(const std::vector<Layer2Disclosure>& ds) {
  if (ds.empty()) return;
  for (const auto& d : ds) {
    std::printf("  [AccelL2] policy=%s code=%s kind=%s fallback=%d",
                d.policy.c_str(), d.code.c_str(), d.kind.c_str(),
                d.fallback_triggered ? 1 : 0);
    if (!d.skip_reason.empty()) std::printf(" reason=%s", d.skip_reason.c_str());
    if (d.has_m1_metrics) {
      std::printf(" sampled_iters=%llu total_iters=%llu cv_max=%.6f extrapolated_cycles=%llu saved_cycles=%llu",
                  (unsigned long long)d.sampled_iters, (unsigned long long)d.total_iters,
                  d.cv_max, (unsigned long long)d.extrapolated_cycles, (unsigned long long)d.saved_cycles);
    }
    if (d.has_m2_metrics) {
      std::printf(" scale=%u active_xcds=%u orig_xcds=%u", d.scale, d.active_xcds, d.orig_xcds);
    }
    if (d.has_m4_metrics) {
      std::printf(" fast_window_mult=%.3f fast_windows=%llu exact_windows=%llu fallback_to_1x_events=%llu",
                  d.fast_window_mult, (unsigned long long)d.fast_windows,
                  (unsigned long long)d.exact_windows, (unsigned long long)d.fallback_to_1x_events);
    }
    std::printf("\n");
  }
  std::ostringstream oss;
  write_layer2_disclosures_json(oss, ds, false);
  std::printf("  [AccelL2JSON] {\"layer2_disclosures\": %s}\n", oss.str().c_str());
}

static void scale_stats_for_m2(Stats& s, uint32_t S) {
  if (S <= 1u) return;
  const uint64_t m = (uint64_t)S;
  s.reqs *= m; s.insts *= m;
  s.l1_hit *= m; s.l1_merge *= m; s.l1_miss *= m; s.l1_bypass *= m;
  s.l2_hit *= m; s.ic_hit *= m; s.hbm *= m; s.remote *= m;
  s.l2_merge *= m; s.l2_wb *= m;
  s.tlb_hit *= m; s.tlb_miss *= m;
  s.utcl1_hit *= m; s.utcl1_miss *= m;
  s.nt_reqs *= m; s.iod_local *= m; s.iod_remote *= m;
  s.smem_conflict_cycles *= m;
  s.valu_insts *= m; s.sfu_insts *= m; s.mfma_insts *= m;
  s.salu_insts *= m; s.smem_insts *= m; s.lds_insts *= m; s.lds_atomic_insts *= m;
  s.vmem_insts *= m; s.atomic_insts *= m; s.barrier_insts *= m;
  s.total_flops *= m; s.mfma_busy_cycles *= m;
  s.mfma_fp16_cyc *= m; s.mfma_bf16_cyc *= m; s.mfma_fp8_cyc *= m; s.mfma_fp4_cyc *= m;
  s.stall_vmcnt *= m; s.stall_vscnt *= m; s.stall_lgkm *= m; s.stall_barrier *= m;
  s.stall_dep *= m; s.stall_waw *= m; s.stall_pipe *= m; s.stall_mshr *= m;
  s.stall_vmemq *= m; s.stall_rf_bank *= m; s.stall_oc_full *= m; s.stall_ifetch *= m;
  s.rf_bank_conflicts *= m; s.wb_bank_conflicts *= m; s.oc_dispatched *= m;
  s.sqc_hit *= m; s.sqc_miss *= m; s.sqc_pf *= m;
  s.sl1_hit *= m; s.sl1_miss *= m; s.simt_div_branches *= m;
  s.branches_taken *= m; s.branches_not_taken *= m;
  s.dyn_addr_replayed *= m; s.dyn_addr_wraps *= m; s.dyn_addr_unique *= m;
  s.gather_vmem_insts *= m; s.addrtable_hits *= m;
  s.ctas_completed *= m;
}

static bool write_timeline_json(const std::string& out_path,
                                const Config& c,
                                const Stats& s,
                                const TimelineSnapshot& tl,
                                const FabricFeedbackBackend* fb,
                                bool emit_l2_disclosures = false) {
  std::ofstream ofs(out_path);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "ERROR: cannot write --timeline-out %s\n", out_path.c_str());
    return false;
  }
  const double f_eff = effective_freq_ghz(c, s);
  const double cyc_to_us = (f_eff > 0.0) ? (1e-3 / f_eff) : (1e-3 / std::max(0.1, c.freq_ghz));
  const std::vector<GpuFabricCounters>* gfc = fb ? fb->gpu_fabric_counters() : nullptr;
  ofs << "{\n";
  ofs << "  \"schema\": \"hsim.hw_timeline.v1\",\n";
  ofs << "  \"num_gpus\": " << c.sim_gpus() << ",\n";
  ofs << "  \"fidelity\": \"" << (c.cycle_mode ? "cycle" : "fast") << "\",\n";
  ofs << "  \"freq_ghz\": " << c.freq_ghz << ",\n";
  ofs << "  \"effective_freq_ghz\": " << f_eff << ",\n";
  ofs << "  \"total_cycles\": " << s.cycles << ",\n";
  ofs << "  \"total_us\": " << ((double)s.cycles * cyc_to_us) << ",\n";
  ofs << "  \"stall_event_cycles\": " << s.stall_event << ",\n";
  ofs << "  \"ev_waits\": " << s.ev_waits << ",\n";
  ofs << "  \"ev_wakes\": " << s.ev_wakes << ",\n";
  ofs << "  \"stall_fence_cycles\": " << s.stall_fence << ",\n";
  ofs << "  \"per_gpu\": [\n";
  for (size_t g = 0; g < tl.per_gpu.size(); ++g) {
    const auto& pg = tl.per_gpu[g];
    GpuFabricCounters fc{};
    if (gfc && g < gfc->size()) fc = (*gfc)[g];
    const uint32_t f_io = (fc.first_io_cycle == INF32) ? 0u : fc.first_io_cycle;
    ofs << "    {\"gpu_id\": " << pg.gpu_id
        << ", \"finish_cycle\": " << pg.finish_cycle
        << ", \"finish_us\": " << ((double)pg.finish_cycle * cyc_to_us)
        << ", \"insts\": " << pg.insts
        << ", \"mfma_busy_cycles\": " << pg.mfma_busy_cycles
        << ", \"stall_vmcnt\": " << pg.stall_vmcnt
        << ", \"stall_vscnt\": " << pg.stall_vscnt
        << ", \"stall_lgkm\": " << pg.stall_lgkm
        << ", \"stall_barrier\": " << pg.stall_barrier
        << ", \"stall_pipe\": " << pg.stall_pipe
        << ", \"stall_event\": " << pg.stall_event
        << ", \"stall_fence\": " << pg.stall_fence
        << ", \"ev_waits\": " << pg.ev_waits
        << ", \"l1_hit\": " << pg.l1_hit
        << ", \"l1_miss\": " << pg.l1_miss
        << ", \"l2_hit\": " << pg.l2_hit
        << ", \"ic_hit\": " << pg.ic_hit
        << ", \"hbm\": " << pg.hbm
        << ", \"remote\": " << pg.remote
        << ", \"ctas_completed\": " << pg.ctas_completed
        << ", \"remote_reqs\": " << fc.remote_reqs
        << ", \"tx_bytes\": " << fc.tx_bytes
        << ", \"rx_bytes\": " << fc.rx_bytes
        << ", \"queue_cycles\": " << fc.queue_cycles
        << ", \"vc0_queue_cycles\": " << fc.vc0_queue_cycles
        << ", \"vc1_queue_cycles\": " << fc.vc1_queue_cycles
        << ", \"credit_stall_cycles\": " << fc.credit_stall_cycles
        << ", \"ecn_marks\": " << fc.ecn_marks
        << ", \"pfc_pause_cycles\": " << fc.pfc_pause_cycles
        << ", \"first_io_cycle\": " << f_io
        << ", \"last_io_cycle\": " << fc.last_io_cycle
        << ", \"first_io_us\": " << ((double)f_io * cyc_to_us)
        << ", \"last_io_us\": " << ((double)fc.last_io_cycle * cyc_to_us)
        << ", \"phases\": [";
    bool first_p = true;
    for (const auto& ph : tl.phases) {
      if (ph.gpu != pg.gpu_id) continue;
      if (!first_p) ofs << ", ";
      first_p = false;
      const uint32_t end_c = std::max(ph.start_cycle, ph.end_cycle);
      ofs << "{\"name\": \"" << json_escape(phase_name(ph.phase_id)) << "\""
          << ", \"start_cycle\": " << ph.start_cycle
          << ", \"end_cycle\": " << end_c
          << ", \"start_us\": " << ((double)ph.start_cycle * cyc_to_us)
          << ", \"end_us\": " << ((double)end_c * cyc_to_us)
          << ", \"insts\": " << ph.insts
          << ", \"mfma_cyc\": " << ph.mfma_cyc
          << ", \"ev_wait_cyc\": " << ph.ev_wait_cyc
          << ", \"fence_cyc\": " << ph.fence_cyc
          << ", \"vmcnt_cyc\": " << ph.vmcnt_cyc << "}";
    }
    ofs << "]}";
    if (g + 1 < tl.per_gpu.size()) ofs << ",";
    ofs << "\n";
  }
  ofs << "  ],\n";
  write_wake_and_buckets_json(ofs, tl.wake_flows, fb, s.cycles, cyc_to_us, emit_l2_disclosures);
  if (emit_l2_disclosures) {
    write_layer2_disclosures_json(ofs, s.layer2_disclosures, true);
    ofs << "\n";
  }
  ofs << "}\n";
  return true;
}

static void write_mem_class_telemetry_json(std::ofstream& ofs, const MemClassTelemetry* mc,
                                           int line_bytes, double cyc_to_us, bool trailing_comma) {
  ofs << "  \"mem_class_telemetry\": ";
  if (!mc) {
    ofs << "null" << (trailing_comma ? "," : "") << "\n";
    return;
  }
  ofs << "{\n";
  ofs << "    \"classes\": [\"act\", \"weight\", \"moe_weight\", \"kv_cache\", \"meta_scale\", \"symm_data\", \"symm_flag\", \"host_io\"],\n";
  ofs << "    \"per_class\": {\n";
  for (int i = 0; i < (int)MC_COUNT; ++i) {
    const uint64_t l2_tot = mc->l2_hit[i] + mc->l2_miss[i];
    const uint64_t ic_tot = mc->ic_hit[i] + mc->ic_miss[i];
    const uint64_t hbm_lines = mc->hbm_rd_lines[i] + mc->hbm_wr_lines[i];
    const uint64_t hbm_row_tot = mc->hbm_row_hit[i] + mc->hbm_row_miss[i];
    ofs << "      \"" << mem_class_name((uint8_t)i) << "\": {"
        << "\"l2_hit\": " << mc->l2_hit[i]
        << ", \"l2_miss\": " << mc->l2_miss[i]
        << ", \"l2_hit_pct\": " << (l2_tot > 0 ? (100.0 * (double)mc->l2_hit[i] / (double)l2_tot) : 0.0)
        << ", \"ic_hit\": " << mc->ic_hit[i]
        << ", \"ic_miss\": " << mc->ic_miss[i]
        << ", \"ic_bypass_uc\": " << mc->ic_bypass_uc[i]
        << ", \"ic_hit_pct\": " << (ic_tot > 0 ? (100.0 * (double)mc->ic_hit[i] / (double)ic_tot) : 0.0)
        << ", \"hbm_rd_bytes\": " << (mc->hbm_rd_lines[i] * (uint64_t)line_bytes)
        << ", \"hbm_wr_bytes\": " << (mc->hbm_wr_lines[i] * (uint64_t)line_bytes)
        << ", \"hbm_row_hit\": " << mc->hbm_row_hit[i]
        << ", \"hbm_row_miss\": " << mc->hbm_row_miss[i]
        << ", \"hbm_row_hit_pct\": " << (hbm_row_tot > 0 ? (100.0 * (double)mc->hbm_row_hit[i] / (double)hbm_row_tot) : 0.0)
        << ", \"hbm_wr_drain_turns\": " << mc->hbm_wr_drain_turns[i]
        << ", \"hbm_avg_lat_cyc\": " << (hbm_lines > 0 ? ((double)mc->hbm_wait_cycles[i] / (double)hbm_lines) : 0.0)
        << ", \"noc_cross_iod_reqs\": " << mc->noc_cross_iod_reqs[i]
        << ", \"noc_queue_cycles\": " << mc->noc_queue_cycles[i]
        << ", \"noc_queue_us\": " << ((double)mc->noc_queue_cycles[i] * cyc_to_us)
        << ", \"xgmi_tx_bytes\": " << mc->xgmi_tx_bytes[i]
        << "}" << (i + 1 < (int)MC_COUNT ? "," : "") << "\n";
  }
  ofs << "    },\n";
  auto emit_mat = [&](const char* key, const uint64_t mat[MC_COUNT][MC_COUNT], bool comma) {
    ofs << "    \"" << key << "\": [\n";
    for (int i = 0; i < (int)MC_COUNT; ++i) {
      ofs << "      [";
      for (int j = 0; j < (int)MC_COUNT; ++j) {
        if (j) ofs << ", ";
        ofs << mat[i][j];
      }
      ofs << "]" << (i + 1 < (int)MC_COUNT ? "," : "") << "\n";
    }
    ofs << "    ]" << (comma ? "," : "") << "\n";
  };
  emit_mat("l2_evict_matrix", mc->l2_evict_mat, true);
  emit_mat("ic_evict_matrix", mc->ic_evict_mat, false);
  ofs << "  }" << (trailing_comma ? "," : "") << "\n";
}

static bool write_lockstep_json(const std::string& out_path,
                                const Config& c,
                                const LockstepResult& res,
                                double host_ms,
                                const TopologyFabric* topo,
                                const FabricFeedbackBackend* fb = nullptr,
                                bool emit_l2_disclosures = false,
                                const MemClassTelemetry* mc_tel = nullptr) {
  std::ofstream ofs(out_path);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "ERROR: cannot write --lockstep-out %s\n", out_path.c_str());
    return false;
  }
  const double f_eff = effective_freq_ghz(c, res.total);
  const double cyc_to_us = (f_eff > 0.0) ? (1e-3 / f_eff) : (1e-3 / std::max(0.1, c.freq_ghz));
  ofs << "{\n";
  ofs << "  \"schema\": \"hsim.lockstep_engine_out.v1\",\n";
  ofs << "  \"num_gpus\": " << c.sim_gpus() << ",\n";
  ofs << "  \"fidelity\": \"" << (c.cycle_mode ? "cycle" : "fast") << "\",\n";
  ofs << "  \"freq_ghz\": " << c.freq_ghz << ",\n";
  ofs << "  \"effective_freq_ghz\": " << f_eff << ",\n";
  ofs << "  \"total_cycles\": " << res.total.cycles << ",\n";
  ofs << "  \"total_us\": " << ((double)res.total.cycles * cyc_to_us) << ",\n";
  ofs << "  \"host_ms\": " << host_ms << ",\n";
  ofs << "  \"total_insts\": " << res.total.insts << ",\n";
  ofs << "  \"total_ctas\": " << res.total.ctas_completed << ",\n";
  ofs << "  \"l1_hit\": " << res.total.l1_hit << ", \"l1_miss\": " << res.total.l1_miss << ",\n";
  ofs << "  \"l2_hit\": " << res.total.l2_hit << ", \"ic_hit\": " << res.total.ic_hit << ", \"hbm\": " << res.total.hbm << ",\n";
  ofs << "  \"remote_lines\": " << res.total.remote << ",\n";
  ofs << "  \"stall_event\": " << res.total.stall_event << ", \"stall_fence\": " << res.total.stall_fence << ",\n";
  ofs << "  \"deadlock_guard_wakes\": " << res.total.deadlock_guard_wakes << ",\n";
  ofs << "  \"cross_kernel_l2_hits\": " << res.cross_kernel_l2_hits << ",\n";
  ofs << "  \"cross_kernel_ic_hits\": " << res.cross_kernel_ic_hits << ",\n";
  ofs << "  \"concurrent_overlap_cycles\": " << res.concurrent_overlap_cycles << ",\n";
  ofs << "  \"gpu_finish_cycles\": [";
  for (size_t g = 0; g < res.total.gpu_finish.size(); ++g) {
    if (g) ofs << ", ";
    ofs << res.total.gpu_finish[g];
  }
  ofs << "],\n";
  if (topo) {
    ofs << "  \"fabric\": {\n";
    ofs << "    \"routes\": " << topo->route_count() << ",\n";
    ofs << "    \"packets\": " << topo->packets() << ",\n";
    ofs << "    \"tx_bytes\": " << topo->tx_bytes() << ",\n";
    ofs << "    \"queue_cycles\": " << topo->queue_cycles() << ",\n";
    ofs << "    \"credit_stall_cycles\": " << topo->credit_stall_cycles() << ",\n";
    ofs << "    \"ecn_marks\": " << topo->ecn_marks() << ",\n";
    ofs << "    \"pfc_frames\": " << topo->pfc_frames() << ",\n";
    ofs << "    \"pfc_pause_cycles\": " << topo->pfc_pause_cycles() << ",\n";
    ofs << "    \"atomic_reqs\": " << topo->atomic_reqs() << "\n";
    ofs << "  },\n";
  } else {
    ofs << "  \"fabric\": null,\n";
  }
  ofs << "  \"kernels\": [\n";
  for (size_t k = 0; k < res.kernel_names.size(); ++k) {
    ofs << "    {\"index\": " << k
        << ", \"name\": \"" << json_escape(res.kernel_names[k]) << "\""
        << ", \"role\": \"" << json_escape(res.kernel_roles[k]) << "\""
        << ", \"stream\": \"" << json_escape(k < res.kernel_streams.size() ? res.kernel_streams[k] : std::string("default")) << "\""
        << ", \"co_source\": \"" << json_escape(res.kernel_co_sources[k]) << "\""
        << ", \"binding_mode\": \"" << json_escape(res.kernel_binding_modes[k]) << "\"}";
    if (k + 1 < res.kernel_names.size()) ofs << ",";
    ofs << "\n";
  }
  ofs << "  ],\n";
  ofs << "  \"records\": [\n";
  for (size_t i = 0; i < res.records.size(); ++i) {
    const auto& r = res.records[i];
    ofs << "    {\"kernel_idx\": " << r.kernel_idx
        << ", \"gpu_id\": " << r.gpu_id
        << ", \"stream\": \"" << json_escape(r.stream) << "\""
        << ", \"start_cycle\": " << r.start_cycle
        << ", \"end_cycle\": " << r.end_cycle
        << ", \"start_us\": " << ((double)r.start_cycle * cyc_to_us)
        << ", \"end_us\": " << ((double)r.end_cycle * cyc_to_us)
        << ", \"launch_overhead_cycles\": " << r.launch_overhead_cycles
        << ", \"arrival_offset_cycles\": " << r.arrival_offset_cycles
        << ", \"insts\": " << r.insts
        << ", \"mfma_busy_cycles\": " << r.mfma_busy_cycles
        << ", \"stall_event\": " << r.stall_event
        << ", \"stall_event_wall\": " << r.stall_event_wall
        << ", \"ev_wait_start_cycle\": " << r.ev_wait_start_cycle
        << ", \"ev_wait_end_cycle\": " << r.ev_wait_end_cycle
        << ", \"ev_wait_start_us\": " << ((double)r.ev_wait_start_cycle * cyc_to_us)
        << ", \"ev_wait_end_us\": " << ((double)r.ev_wait_end_cycle * cyc_to_us)
        << ", \"stall_fence\": " << r.stall_fence
        << ", \"stall_vmcnt\": " << r.stall_vmcnt
        << ", \"l1_hit\": " << r.l1_hit
        << ", \"l1_miss\": " << r.l1_miss
        << ", \"l2_hit\": " << r.l2_hit
        << ", \"ic_hit\": " << r.ic_hit
        << ", \"hbm\": " << r.hbm
        << ", \"remote\": " << r.remote
        << ", \"tx_bytes\": " << r.tx_bytes
        << ", \"queue_cycles\": " << r.queue_cycles
        << ", \"first_io_cycle\": " << r.first_io_cycle
        << ", \"last_io_cycle\": " << r.last_io_cycle
        << ", \"first_io_us\": " << ((double)r.first_io_cycle * cyc_to_us)
        << ", \"last_io_us\": " << ((double)r.last_io_cycle * cyc_to_us)
        << ", \"ctas_completed\": " << r.ctas_completed << "}";
    if (i + 1 < res.records.size()) ofs << ",";
    ofs << "\n";
  }
  ofs << "  ],\n";
  ofs << "  \"phases\": [\n";
  for (size_t i = 0; i < res.phases.size(); ++i) {
    const auto& p = res.phases[i];
    const uint32_t sc = (p.start_cycle == INF32) ? 0u : p.start_cycle;
    const uint32_t ec = (p.end_cycle >= sc) ? p.end_cycle : sc;
    ofs << "    {\"gpu\": " << p.gpu
        << ", \"name\": \"" << json_escape(phase_name(p.phase_id)) << "\""
        << ", \"start_cycle\": " << sc
        << ", \"end_cycle\": " << ec
        << ", \"start_us\": " << ((double)sc * cyc_to_us)
        << ", \"end_us\": " << ((double)ec * cyc_to_us)
        << ", \"dur_us\": " << ((double)(ec - sc) * cyc_to_us)
        << ", \"insts\": " << p.insts
        << ", \"mfma_cyc\": " << p.mfma_cyc
        << ", \"ev_wait_cyc\": " << p.ev_wait_cyc
        << ", \"ev_wait_us\": " << ((double)p.ev_wait_cyc * cyc_to_us)
        << ", \"fence_cyc\": " << p.fence_cyc
        << ", \"vmcnt_cyc\": " << p.vmcnt_cyc << "}";
    if (i + 1 < res.phases.size()) ofs << ",";
    ofs << "\n";
  }
  ofs << "  ],\n";
  ofs << "  \"xcd_io_stats\": [\n";
  if (fb) {
    const auto& xcs = fb->xcd_io_counters();
    bool first_xc = true;
    for (size_t i = 0; i < xcs.size(); ++i) {
      const auto& xc = xcs[i];
      if (xc.total_reqs == 0) continue;
      if (!first_xc) ofs << ",\n";
      first_xc = false;
      ofs << "    {\"gpu\": " << xc.gpu_id
          << ", \"xcd\": " << xc.xcd_id
          << ", \"src_iod\": " << xc.src_iod
          << ", \"total_reqs\": " << xc.total_reqs
          << ", \"local_iod_reqs\": " << xc.local_iod_reqs
          << ", \"cross_iod_reqs\": " << xc.cross_iod_reqs
          << ", \"tx_bytes\": " << xc.tx_bytes
          << ", \"hop_cycles\": " << xc.hop_cycles
          << ", \"hop_us\": " << ((double)xc.hop_cycles * cyc_to_us)
          << ", \"iod_queue_cycles\": " << xc.iod_queue_cycles
          << ", \"iod_queue_us\": " << ((double)xc.iod_queue_cycles * cyc_to_us) << "}";
    }
    if (!first_xc) ofs << "\n";
  }
  ofs << "  ],\n";
  write_mem_class_telemetry_json(ofs, mc_tel, c.line_bytes, cyc_to_us, true);
  write_wake_and_buckets_json(ofs, res.wake_flows, fb, res.total.cycles, cyc_to_us, emit_l2_disclosures);
  if (emit_l2_disclosures) {
    write_layer2_disclosures_json(ofs, res.total.layer2_disclosures, true);
    ofs << "\n";
  }
  ofs << "}\n";
  return true;
}

// ------------------------------------------------------------------ --bench chase
static std::vector<std::vector<Inst>> gen_chase(const Config& c, uint64_t base, uint64_t lines,
                                                int warm, int n, uint64_t stride_bytes = 0) {
  std::vector<std::vector<Inst>> out(c.n_waves());
  for (int w = 1; w < c.n_waves(); ++w) out[w].push_back(mk(OP_EXIT));
  auto& t = out[0];
  const uint64_t step = stride_bytes ? stride_bytes : (uint64_t)c.line_bytes;
  std::vector<uint64_t> perm;
  if (lines) {
    perm.resize(lines);
    for (uint64_t i = 0; i < lines; ++i) perm[i] = i;
    for (uint64_t i = lines - 1; i > 0; --i) std::swap(perm[i], perm[mix64(i * 7919 + 13) % (i + 1)]);
    for (int p = 0; p < warm; ++p)
      for (uint64_t i = 0; i < lines; ++i) t.push_back(mk(OP_LD, 0, 0, -1, base + perm[i] * step));
  }
  const uint64_t span = (8ull << 30) / step;
  for (int i = 0; i < n; ++i) {
    uint64_t l = lines ? perm[(uint64_t)i % lines] : mix64((uint64_t)i + 777) % span;
    t.push_back(mk(OP_LD, 0, 0, -1, base + l * step));
  }
  t.push_back(mk(OP_ALU, 1, 0));
  t.push_back(mk(OP_EXIT));
  return out;
}

static int bench_chase(Config c) {
  c.cu_per_xcd = 1; c.waves_per_cu = 1; c.sym = true;
  if (c.num_gpu < 2) c.num_gpu = 2;
  const double ns = 1.0 / c.freq_ghz;
  const uint64_t remote_base = 1ull << c.gpu_shift;
  struct Row { const char* lvl; uint64_t base, lines; int warm; double ref_ns; };
  const double sl1 = 218.0 / 9.09;
  const Row rows[] = {
    {"L1  (16 KB)", 0, (16u << 10) / 128, 1, sl1},
    {"L2  (1 MB)", 0, (1u << 20) / 128, 1, 3.86 * sl1},
    {"IC  (8 MB)", 0, (8u << 20) / 128, 1, 218.0},
    {"HBM (8 GB rnd)", 0, 0, 0, 17.5 * sl1},
    {"remote HBM", remote_base, 0, 0, 0},
  };
  const int n = 1000;
  std::printf("pointer chase (model cycles @ %.1f GHz; tlb=%d, hbmfsm=%d, nps=%d; n=%d)\n",
              c.freq_ghz, c.tlb_en, c.hbm_fsm, c.nps_mode, n);
  std::printf("  %-15s %9s %9s %14s\n", "level", "cycles", "ns", "ref scalar ns");
  for (const Row& r : rows) {
    double ms;
    auto be1 = make_cpu_backend(c);
    Stats a = run_one(c, be1.get(), SchedPolicy::GTO, gen_chase(c, r.base, r.lines, r.warm, n), &ms);
    auto be0 = make_cpu_backend(c);
    Stats b = run_one(c, be0.get(), SchedPolicy::GTO, gen_chase(c, r.base, r.lines, r.warm, 0), &ms);
    const double cyc = (double)(a.cycles - b.cycles) / n;
    if (r.ref_ns > 0) std::printf("  %-15s %9.1f %9.1f %14.1f\n", r.lvl, cyc, cyc * ns, r.ref_ns);
    else std::printf("  %-15s %9.1f %9.1f %14s\n", r.lvl, cyc, cyc * ns, "n/a");
  }
  return 0;
}

// ------------------------------------------------------------------ --bench tlb
static int bench_tlb(Config c) {
  c.cu_per_xcd = 1; c.waves_per_cu = 1; c.sym = true;
  const double ns = 1.0 / c.freq_ghz;
  const int sizes_mb[] = {16, 32, 48, 64, 96, 128, 192};
  const int n = 4000;
  std::printf("4KB-strided TLB pointer chase (tlb=%d, entries=%d, page=%dKB, miss=+%d clk, nps=%d @ %.1f GHz)\n",
              c.tlb_en, c.tlb_sets * c.tlb_ways, 1 << (c.page_shift - 10), c.tlb_miss_lat, c.nps_mode, c.freq_ghz);
  std::printf("  %-10s %10s %9s %9s %10s\n", "span(MB)", "pages", "cycles", "ns", "TLB hit%");
  for (int mb : sizes_mb) {
    const uint64_t pages = ((uint64_t)mb << 20) / 4096ull;
    double ms;
    auto be1 = make_cpu_backend(c);
    Stats a = run_one(c, be1.get(), SchedPolicy::GTO, gen_chase(c, 0, pages, 1, n, 4096ull), &ms);
    auto be0 = make_cpu_backend(c);
    Stats b = run_one(c, be0.get(), SchedPolicy::GTO, gen_chase(c, 0, pages, 1, 0, 4096ull), &ms);
    const double cyc = (double)(a.cycles - b.cycles) / n;
    const uint64_t th = a.tlb_hit - b.tlb_hit, tm = a.tlb_miss - b.tlb_miss;
    const double hr = (th + tm) ? (100.0 * (double)th / (double)(th + tm)) : 100.0;
    std::printf("  %-10d %10llu %9.1f %9.1f %9.1f%%\n", mb, (unsigned long long)pages, cyc, cyc * ns, hr);
  }
  return 0;
}

// ------------------------------------------------------------------ --bench lds
static int bench_lds(Config c) {
  c.xcd_per_gpu = 1; c.cu_per_xcd = 1; c.waves_per_cu = 1; c.sym = true; c.launch_cyc = 0;
  std::printf("CDNA3 LDS phase-group & MFMA latency microbenchmarks (@ %.1f GHz, mfmaco=%d)\n",
              c.freq_ghz, c.mfma_coexec);
  struct LdsCase { const char* name; uint32_t stride; LdsWidth w; };
  const LdsCase lds_cases[] = {
    {"ds_read_b32  stride=1 (conflict-free)", 1,  LDS_B32},
    {"ds_read_b32  stride=2 (2-way)",         2,  LDS_B32},
    {"ds_read_b64  stride=2 (conflict-free)", 2,  LDS_B64},
    {"ds_read_b128 stride=4 (conflict-free)", 4,  LDS_R128},
    {"ds_read_b128 stride=8 (2-way)",         8,  LDS_R128},
    {"ds_read_b128 stride=32 (8-way worst)",  32, LDS_R128},
  };
  for (const auto& lc : lds_cases) {
    uint32_t a[64];
    for (int l = 0; l < 64; ++l) a[l] = (uint32_t)l * lc.stride * 4u;
    int ideal = 0;
    int cyc = lds_cycles_cdna3(a, 64, 32, lc.w, &ideal);
    std::printf("  %-40s -> %2d clk (ideal %d, conflict +%d)\n", lc.name, cyc, ideal, cyc - ideal);
  }
  auto measure_chain = [&](Op consumer, int mfma_idx) {
    std::vector<std::vector<Inst>> tr(1);
    const int reps = 100;
    for (int i = 0; i < reps; ++i) {
      tr[0].push_back(mk(OP_MMA, 0, 0, -1, 0, 1, (uint32_t)mfma_idx));
      if (consumer != OP_MMA) tr[0].push_back(mk(consumer, 0, 0, -1));
    }
    tr[0].push_back(mk(OP_EXIT));
    double ms;
    auto be = make_cpu_backend(c);
    Stats s = run_one(c, be.get(), SchedPolicy::GTO, tr, &ms);
    return (double)s.cycles / reps;
  };
  std::printf("  MFMA 16x16x16 -> MFMA (accum fwd)        -> %.1f clk/op (silicon ref: 16.9 clk)\n", measure_chain(OP_MMA, 3));
  std::printf("  MFMA 32x32x8  -> MFMA (accum fwd)        -> %.1f clk/op (silicon ref: 32.4 clk)\n", measure_chain(OP_MMA, 2));
  std::printf("  MFMA 16x16x16 -> VALU (XDL drain + ALU)  -> %.1f clk/pair\n", measure_chain(OP_ALU, 3));
  return 0;
}

// ------------------------------------------------------------------ --bench io (v0.8)
// Verifies CDNA3 IO microarchitecture:
//   1. TCP 12-entry VMEM queue (clustered loads vs MFMA-interleaved)
//   2. L2 R/W/Atomic bandwidth asymmetry (128 B/clk read vs 64 B/clk write vs atomic RMW)
//   3. CDNA3 NT=1 streaming vs NT=0 LRU (protecting 2 MB hot activations from 8 MB streaming weights)
//   4. MI300X NPS1 vs NPS4 on-package MALL & HBM latency
static int bench_io(Config c) {
  c.sym = true;
  const double clk_hz = c.freq_ghz * 1e9;
  const double ns = 1.0 / c.freq_ghz;
  std::printf("=== CDNA3 IO Microarchitecture Suite (@ %.1f GHz) ===\n", c.freq_ghz);

  // 1. TCP 12-entry VMEM queue: clustered loads at loop head vs spread across MFMAs (2-stage pipeline)
  {
    Config t = c;
    t.xcd_per_gpu = 1; t.cu_per_xcd = 1; t.waves_per_cu = 4;
    auto build = [&](bool spread) {
      std::vector<std::vector<Inst>> tr(t.n_waves());
      for (int w = 0; w < t.n_waves(); ++w) {
        auto& v = tr[w];
        for (int rep = 0; rep < 4; ++rep) {
          if (!spread) {
            // Cluster 6 loads per wave (24 loads on CU) at top -> hits 12-entry TCP VMEM queue!
            for (int k = 0; k < 6; ++k)
              v.push_back(mk(OP_LD, k, -1, -1, ((uint64_t)(rep * 24 + w * 6 + k)) * 128ull, 1));
            for (int m = 0; m < 18; ++m) v.push_back(mk(OP_MMA, 10 + (m & 3), -1, -1, 0, 1, 5));
          } else {
            // Spread 1 load per 3 MFMAs (every 48 clk) -> stays below 12-entry TCP VMEM queue!
            for (int k = 0; k < 6; ++k) {
              v.push_back(mk(OP_LD, k, -1, -1, ((uint64_t)(rep * 24 + w * 6 + k)) * 128ull, 1));
              for (int m = 0; m < 3; ++m) v.push_back(mk(OP_MMA, 10 + ((k * 3 + m) & 3), -1, -1, 0, 1, 5));
            }
          }
        }
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        v.push_back(mk(OP_EXIT));
      }
      return tr;
    };
    double ms;
    auto be1 = make_cpu_backend(t); Stats s_clu = run_one(t, be1.get(), SchedPolicy::GTO, build(false), &ms);
    auto be2 = make_cpu_backend(t); Stats s_spr = run_one(t, be2.get(), SchedPolicy::GTO, build(true), &ms);
    std::printf("  [1] TCP %d-entry VMEM queue: clustered %llu clk (vmemq stalls %llu) vs spread %llu clk (vmemq stalls %llu)\n",
                t.vmem_q_cap, (unsigned long long)s_clu.cycles, (unsigned long long)s_clu.stall_vmemq,
                (unsigned long long)s_spr.cycles, (unsigned long long)s_spr.stall_vmemq);
  }

  // 2. L2 R/W/Atomic bandwidth asymmetry (1 XCD scaled x 8, barrier-synchronized warm vs measure)
  {
    Config t = c;
    t.xcd_per_gpu = 1; t.cu_per_xcd = c.cu_per_xcd; t.waves_per_cu = 8;
    const int nw = t.n_waves();
    const int iters = 32;
    const uint64_t wlines = 8192;  // 1 MB fits inside 4 MB L2
    auto run_op = [&](Op op) {
      std::vector<std::vector<Inst>> tr(nw), warm_only(nw);
      for (int w = 0; w < nw; ++w) {
        auto& v = tr[w];
        auto& wv = warm_only[w];
        for (int k = 0; k < 16; ++k) {
          uint64_t li = ((((uint64_t)w * 16 + k) * 4ull) % wlines);
          Inst ld = mk(OP_LD, 0, -1, -1, li * 128ull, 4, mem_aux(1, MEM_SC0));
          v.push_back(ld); wv.push_back(ld);
        }
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        v.push_back(mk(OP_BARRIER));
        wv.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        wv.push_back(mk(OP_BARRIER));
        wv.push_back(mk(OP_EXIT));
        for (int k = 0; k < iters; ++k) {
          uint64_t li = ((((uint64_t)w * iters + k) * 4ull) % wlines);
          if (op == OP_LD) v.push_back(mk(OP_CP_ASYNC, -1, -1, -1, li * 128ull, 4, mem_aux(1, MEM_SC0)));
          else if (op == OP_ST) v.push_back(mk(OP_ST, -1, -1, -1, li * 128ull, 4, mem_aux(1, MEM_SC0)));
          else v.push_back(mk(OP_ATOMIC, -1, -1, -1, li * 128ull, 4, mem_aux(1, MEM_SC0)));
        }
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        v.push_back(mk(OP_EXIT));
      }
      double ms;
      auto b1 = make_cpu_backend(t); Stats a = run_one(t, b1.get(), SchedPolicy::GTO, tr, &ms);
      auto b0 = make_cpu_backend(t); Stats b = run_one(t, b0.get(), SchedPolicy::GTO, warm_only, &ms);
      uint64_t cyc = (a.cycles > b.cycles) ? (a.cycles - b.cycles) : a.cycles;
      double bytes = (double)nw * iters * 4.0 * 128.0 * c.xcd_per_gpu;
      return (bytes / 1e9) / ((double)cyc / clk_hz);
    };
    double bw_r = run_op(OP_LD);
    double bw_w = run_op(OP_ST);
    double bw_a = run_op(OP_ATOMIC);
    std::printf("  [2] L2 8-XCD BW asymmetry: Read %.0f GB/s | Write %.0f GB/s | Atomic RMW %.0f GB/s\n",
                bw_r, bw_w, bw_a);
  }

  // 3. CDNA3 NT=1 streaming vs NT=0 LRU cache-pollution test (MoE weight streaming vs hot activations)
  {
    Config t = c;
    t.xcd_per_gpu = 1; t.cu_per_xcd = 1; t.waves_per_cu = 1;
    auto run_nt = [&](bool use_nt) {
      std::vector<std::vector<Inst>> tr(1);
      auto& v = tr[0];
      const uint32_t hot_lines = 4096;     // 512 KB hot activations (fits in 4 MB L2)
      const uint32_t stream_lines = 49152; // 6 MB streaming MoE weights (> 4 MB L2!)
      const uint8_t sf = use_nt ? MEM_NT : MEM_SC0;
      // Warm hot activations in L2 (bypass L1 with SC0 to isolate L2)
      for (uint32_t i = 0; i < hot_lines; i += 4)
        v.push_back(mk(OP_LD, 0, -1, -1, (uint64_t)i * 128ull, 4, mem_aux(1, MEM_SC0)));
      v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
      // Stream 6 MB of expert weights through L2
      for (uint32_t i = 0; i < stream_lines; i += 4)
        v.push_back(mk(OP_LD, 1, -1, -1, 0x10000000ull + (uint64_t)i * 128ull, 4, mem_aux(1, sf)));
      v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
      // Re-read hot activations -> check L2 survival!
      for (uint32_t i = 0; i < hot_lines; i += 4)
        v.push_back(mk(OP_LD, 2, -1, -1, (uint64_t)i * 128ull, 4, mem_aux(1, MEM_SC0)));
      v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
      v.push_back(mk(OP_EXIT));
      double ms;
      auto be = make_cpu_backend(t);
      return run_one(t, be.get(), SchedPolicy::GTO, tr, &ms);
    };
    Stats s0 = run_nt(false);
    Stats s1 = run_nt(true);
    std::printf("  [3] CDNA3 NT streaming (512KB hot + 6MB weights): NT=0 L2_hit=%llu (%llu clk) vs NT=1 L2_hit=%llu (%llu clk)\n",
                (unsigned long long)s0.l2_hit, (unsigned long long)s0.cycles,
                (unsigned long long)s1.l2_hit, (unsigned long long)s1.cycles);
  }

  // 4. MI300X NPS1 vs NPS4 on-package MALL & HBM latency
  {
    auto chase_one = [&](int nps, uint64_t lines, int warm) {
      Config t = c;
      t.nps_mode = nps; t.cu_per_xcd = 1; t.waves_per_cu = 1;
      double ms;
      const int n = 800;
      auto b1 = make_cpu_backend(t); Stats a = run_one(t, b1.get(), SchedPolicy::GTO, gen_chase(t, 0, lines, warm, n), &ms);
      auto b0 = make_cpu_backend(t); Stats b = run_one(t, b0.get(), SchedPolicy::GTO, gen_chase(t, 0, lines, warm, 0), &ms);
      return (double)(a.cycles - b.cycles) / n;
    };
    double mall_nps1 = chase_one(1, (8u << 20) / 128, 1);
    double mall_nps4 = chase_one(4, (8u << 20) / 128, 1);
    double hbm_nps1  = chase_one(1, 0, 0);
    double hbm_nps4  = chase_one(4, 0, 0);
    std::printf("  [4] MI300X NPS1 vs NPS4: MALL %.1f ns -> %.1f ns (%.2fx) | HBM %.1f ns -> %.1f ns (%.2fx)\n",
                mall_nps1 * ns, mall_nps4 * ns, mall_nps1 / mall_nps4,
                hbm_nps1 * ns, hbm_nps4 * ns, hbm_nps1 / hbm_nps4);
  }
  return 0;
}

// ------------------------------------------------------------------ --bench stream
static int bench_stream(Config c) {
  c.sym = true;
  if (c.num_gpu < 2) c.num_gpu = 2;
  const double clk_hz = c.freq_ghz * 1e9;
  std::printf("streaming bandwidth calibration (@ %.1f GHz, %d XCD x %d CU x %d waves, hbmfsm=%d, tlb=%d, nps=%d)\n",
              c.freq_ghz, c.xcd_per_gpu, c.cu_per_xcd, c.waves_per_cu, c.hbm_fsm, c.tlb_en, c.nps_mode);
  std::printf("  %-18s %10s %10s %12s %14s\n", "level", "bytes(MB)", "cycles", "BW (GB/s)", "MI300X peak");

  struct Case { const char* name; int xcds; int cus; uint64_t base; uint64_t working_lines; int iters; int warm; bool bypass_l1; const char* peak; };
  const Case cases[] = {
    {"vL1 (1 CU x 304)",   1, 1,             0, 64,            128, 1, false, "~40,800 GB/s"},
    {"L2  (1 XCD x 8)",    1, c.cu_per_xcd,  0, 8192,           32, 1, true,  "~34,400 GB/s"},
    {"IC  (full GPU)",     c.xcd_per_gpu, c.cu_per_xcd, 0, 524288, 48, 1, true, " 17,200 GB/s"},
    {"HBM3 (full GPU)",    c.xcd_per_gpu, c.cu_per_xcd, 0, 0,       24, 0, true, "  5,300 GB/s"},
    {"xGMI (1 link)",      1, c.cu_per_xcd,  1ull << c.gpu_shift, 0, 8, 0, true, "     64 GB/s"},
  };

  for (const Case& cs : cases) {
    Config t = c;
    t.xcd_per_gpu = cs.xcds;
    t.cu_per_xcd = cs.cus;
    const int nw = t.n_waves();
    const int scale = (cs.xcds == 1 && cs.cus == 1) ? (c.xcd_per_gpu * c.cu_per_xcd)
                    : (cs.xcds == 1 && std::strstr(cs.name, "L2")) ? c.xcd_per_gpu : 1;

    auto emit_req = [&](std::vector<Inst>& v, int k, uint64_t addr) {
      if (cs.bypass_l1) v.push_back(mk(OP_CP_ASYNC, -1, -1, -1, addr, 4, mem_aux(1, MEM_SC0)));
      else v.push_back(mk(OP_LD, (k & 7), -1, -1, addr, 4));
    };

    auto build = [&](int iters) {
      std::vector<std::vector<Inst>> tr(nw);
      for (int w = 0; w < nw; ++w) {
        auto& v = tr[w];
        auto emit_pass = [&](int pass_id, bool cold) {
          for (int k = 0; k < iters; ++k) {
            uint64_t line_idx = cold
                ? ((uint64_t)pass_id * nw * iters + (uint64_t)w * iters + k) * 4ull
                : ((((uint64_t)w * iters + k) * 4ull) % cs.working_lines);
            emit_req(v, k, cs.base + line_idx * (uint64_t)t.line_bytes);
          }
        };
        if (cs.warm) {
          emit_pass(0, false);
          v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        }
        emit_pass(1, cs.working_lines == 0);
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        v.push_back(mk(OP_EXIT));
      }
      return tr;
    };

    double ms;
    auto be1 = make_cpu_backend(t);
    Stats a = run_one(t, be1.get(), SchedPolicy::GTO, build(cs.iters), &ms);
    uint64_t meas_cyc = a.cycles;
    if (cs.warm) {
      auto be0 = make_cpu_backend(t);
      std::vector<std::vector<Inst>> tr0(nw);
      for (int w = 0; w < nw; ++w) {
        auto& v = tr0[w];
        for (int k = 0; k < cs.iters; ++k) {
          uint64_t line_idx = ((((uint64_t)w * cs.iters + k) * 4ull) % cs.working_lines);
          emit_req(v, k, cs.base + line_idx * (uint64_t)t.line_bytes);
        }
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        v.push_back(mk(OP_EXIT));
      }
      Stats b = run_one(t, be0.get(), SchedPolicy::GTO, tr0, &ms);
      if (a.cycles > b.cycles) meas_cyc = a.cycles - b.cycles;
    }
    const double bytes = (double)nw * cs.iters * 4.0 * t.line_bytes * scale;
    const double secs = (double)meas_cyc / clk_hz;
    const double gbps = (bytes / 1e9) / secs;
    std::printf("  %-18s %10.2f %10llu %12.1f %14s\n",
                cs.name, bytes / (1024.0 * 1024.0), (unsigned long long)meas_cyc, gbps, cs.peak);
  }
  return 0;
}

// ------------------------------------------------------------------ --bench xgmi (v1.0)
// Verifies 8-GPU MI300X xGMI3 Infinity Fabric from first principles:
//   1. Unidirectional P2P latency (MALL hit & HBM) + sustained 1-pair BW (ref: ~48 GB/s uni)
//   2. Full 8-GPU TransferBench All-to-All (56 simultaneous P2P pushes, ref: 46.55 GB/s/link, ~2607 GB/s agg)
static int bench_xgmi(Config c) {
  const double clk_hz = c.freq_ghz * 1e9;
  const double ns = 1.0 / c.freq_ghz;
  std::printf("=== MI300X 8-GPU xGMI3 Interconnect Suite (@ %.1f GHz, raw=%.1f GB/s, wire=%dB/%dB+%dB, credits=%d, iod_map=%d) ===\n",
              c.freq_ghz, c.xgmi_raw_gbs, c.xgmi_data_wire_bytes, c.xgmi_ctrl_wire_bytes,
              c.xgmi_ack_piggy_bytes, c.xgmi_credits, c.xgmi_iod_map);

  // [1] 1-pair P2P round-trip latency (GPU 0 -> GPU 1 remote load)
  {
    Config t = c;
    t.num_gpu = 2; t.sym = false; t.xcd_per_gpu = 1; t.cu_per_xcd = 1; t.waves_per_cu = 1;
    t.launch_cyc = 0; t.tdp_watts = 0.0;
    auto run_lat = [&](bool warm_mall) {
      std::vector<Workgroup> grid;
      Workgroup wg; wg.target_gpu = 0; wg.target_xcd = 0;
      std::vector<Inst> v;
      const uint64_t rbase = 1ull << t.gpu_shift;
      const int n = 64;
      if (warm_mall) {
        for (int i = 0; i < n; ++i)
          v.push_back(mk(OP_LD, 0, -1, -1, rbase + (uint64_t)i * 4096ull, 1, mem_aux(1, MEM_SC0)));
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
      }
      for (int i = 0; i < n; ++i) {
        uint64_t a = rbase + (warm_mall ? (uint64_t)i * 4096ull : (0x10000000ull + (uint64_t)i * 4096ull));
        v.push_back(mk(OP_LD, 1, 1, -1, a, 1, mem_aux(1, MEM_SC0)));
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
      }
      v.push_back(mk(OP_EXIT));
      wg.waves.push_back(v);
      grid.push_back(wg);
      double ms;
      auto be = make_cpu_backend(t);
      Stats s = run_grid(t, be.get(), SchedPolicy::GTO, grid, &ms);
      // subtract warmup pass if warm_mall
      if (warm_mall) {
        std::vector<Workgroup> g0;
        Workgroup w0; w0.target_gpu = 0; w0.target_xcd = 0;
        std::vector<Inst> v0;
        for (int i = 0; i < n; ++i)
          v0.push_back(mk(OP_LD, 0, -1, -1, rbase + (uint64_t)i * 4096ull, 1, mem_aux(1, MEM_SC0)));
        v0.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        v0.push_back(mk(OP_EXIT));
        w0.waves.push_back(v0); g0.push_back(w0);
        auto b0 = make_cpu_backend(t);
        Stats s0 = run_grid(t, b0.get(), SchedPolicy::GTO, g0, &ms);
        return (double)(s.cycles - s0.cycles) / n;
      }
      return (double)s.cycles / n;
    };
    double c_mall = run_lat(true);
    double c_hbm  = run_lat(false);
    std::printf("  [1] xGMI P2P RTT Latency: Remote MALL %.1f clk (%.0f ns) | Remote HBM %.1f clk (%.0f ns)\n",
                c_mall, c_mall * ns, c_hbm, c_hbm * ns);
  }

  // [2] Unidirectional 1-pair P2P Push BW (GPU 0 -> GPU 1, 8 CUs x 4 waves, 2 MB push)
  {
    Config t = c;
    t.num_gpu = 2; t.sym = false; t.xcd_per_gpu = 2; t.cu_per_xcd = 4; t.waves_per_cu = 4;
    t.launch_cyc = 0; t.tdp_watts = 0.0;
    const int n_wg = 8, w_per_wg = 4, iters = 128; // 8 * 4 * 128 * 4 * 128B = 2.097 MB
    std::vector<Workgroup> grid;
    const uint64_t rbase = 1ull << t.gpu_shift;
    for (int g = 0; g < n_wg; ++g) {
      Workgroup wg; wg.target_gpu = 0; wg.target_xcd = g % t.xcd_per_gpu;
      for (int w = 0; w < w_per_wg; ++w) {
        std::vector<Inst> v;
        for (int k = 0; k < iters; ++k) {
          uint64_t off = ((uint64_t)((g * w_per_wg + w) * iters + k)) * 4ull * 128ull;
          v.push_back(mk(OP_ST, -1, -1, -1, rbase + off, 4, mem_aux(1, MEM_SC0)));
          if ((k & 7) == 7) v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(4, WAIT_NONE)));
        }
        v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
        v.push_back(mk(OP_EXIT));
        wg.waves.push_back(std::move(v));
      }
      grid.push_back(std::move(wg));
    }
    double ms;
    auto be = make_cpu_backend(t);
    Stats s = run_grid(t, be.get(), SchedPolicy::GTO, grid, &ms);
    double bytes = (double)n_wg * w_per_wg * iters * 4.0 * 128.0;
    double gbs = (bytes / 1e9) / ((double)s.cycles / clk_hz);
    std::printf("  [2] Unidirectional 1-Pair P2P Push (2 MB): %.2f GB/s (%llu clk, ref: ~48.0 GB/s)\n",
                gbs, (unsigned long long)s.cycles);
  }

  // [3] Full 8-GPU TransferBench All-to-All (56 simultaneous P2P pushes across all 8 GPUs)
  {
    Config t = c;
    t.num_gpu = 8; t.sym = false; t.xcd_per_gpu = 8; t.cu_per_xcd = 8; t.waves_per_cu = 4;
    t.launch_cyc = 0; t.tdp_watts = 0.0;
    // Match TransferBench `a2a 64M 8`: 8 CUs (8 WGs x 4 waves) per peer transfer = 56 CUs/GPU
    const int wgs_per_peer = 8, w_per_wg = 4, iters = 64; // 1.0 MB/link x 56 links = 56.0 MB total
    std::vector<Workgroup> grid;
    for (int src = 0; src < 8; ++src) {
      int pcnt = 0;
      for (int dst = 0; dst < 8; ++dst) {
        if (dst == src) continue;
        const uint64_t rbase = ((uint64_t)dst << t.gpu_shift) + ((uint64_t)src << 24);
        for (int u = 0; u < wgs_per_peer; ++u) {
          Workgroup wg;
          wg.target_gpu = src;
          wg.target_xcd = u % t.xcd_per_gpu;
          for (int w = 0; w < w_per_wg; ++w) {
            std::vector<Inst> v;
            for (int k = 0; k < iters; ++k) {
              uint64_t off = ((uint64_t)((u * w_per_wg + w) * iters + k)) * 4ull * 128ull;
              v.push_back(mk(OP_ST, -1, -1, -1, rbase + off, 4, mem_aux(1, MEM_SC0)));
              if ((k & 7) == 7) v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(4, WAIT_NONE)));
            }
            v.push_back(mk(OP_WAITCNT, -1, -1, -1, 0, 1, waitcnt_aux(0, WAIT_NONE)));
            v.push_back(mk(OP_EXIT));
            wg.waves.push_back(std::move(v));
          }
          grid.push_back(std::move(wg));
        }
        ++pcnt;
      }
    }
    double ms;
    auto be = make_cpu_backend(t);
    Stats s = run_grid(t, be.get(), SchedPolicy::GTO, grid, &ms);
    const double link_bytes = (double)wgs_per_peer * w_per_wg * iters * 4.0 * 128.0;
    const double total_bytes = link_bytes * 56.0;
    const double sec = (double)s.cycles / clk_hz;
    const double agg_gbs = (total_bytes / 1e9) / sec;
    const double gpu_gbs = agg_gbs / 8.0;
    const double avg_link_gbs = agg_gbs / 56.0;
    std::printf("  [3] 8-GPU TransferBench All-to-All (56 links, %.1f MB): avg %.2f GB/s/link | %.1f GB/s/GPU | %.1f GB/s agg (host %.1f ms)\n",
                total_bytes / (1024.0 * 1024.0), avg_link_gbs, gpu_gbs, agg_gbs, ms);
    std::printf("      MI300X Silicon Ref (AMD ROCm Blog): avg 46.55 GB/s/link | 315.7-319.3 GB/s/GPU | 2606.9 GB/s agg\n");
  }
  return 0;
}

static void print(const char* name, const Config& c, const Stats& s, double ms) {
  const double f_eff = effective_freq_ghz(c, s);
  const double sec = (double)s.cycles / (f_eff * 1e9);
  const double us = sec * 1e6;
  std::printf("[%s]\n  sim cycles %llu (%.2f us @ %.3f GHz) | windows %llu | batches %llu | host %.1f ms\n",
              name, (unsigned long long)s.cycles, us, f_eff,
              (unsigned long long)s.windows, (unsigned long long)s.batches, ms);
  std::printf("  insts %llu | CTAs %llu | reqs->data plane %llu (remote %llu, NT %llu)\n",
              (unsigned long long)s.insts, (unsigned long long)s.ctas_completed,
              (unsigned long long)s.reqs, (unsigned long long)s.remote, (unsigned long long)s.nt_reqs);
  std::printf("  L1 hit %llu merge %llu miss %llu bypass %llu | L2 hit %llu merge %llu wb %llu | IC hit %llu | HBM %llu | LDS conflict cyc %llu\n",
              (unsigned long long)s.l1_hit, (unsigned long long)s.l1_merge,
              (unsigned long long)s.l1_miss, (unsigned long long)s.l1_bypass,
              (unsigned long long)s.l2_hit, (unsigned long long)s.l2_merge,
              (unsigned long long)s.l2_wb, (unsigned long long)s.ic_hit, (unsigned long long)s.hbm,
              (unsigned long long)s.smem_conflict_cycles);
  if (c.tlb_en && (s.utcl1_hit + s.utcl1_miss + s.tlb_hit + s.tlb_miss) > 0) {
    if (s.utcl1_hit + s.utcl1_miss > 0) {
      std::printf("  UTCL1: hit %llu / miss %llu (%.2f%%) | ",
                  (unsigned long long)s.utcl1_hit, (unsigned long long)s.utcl1_miss,
                  100.0 * (double)s.utcl1_hit / (double)(s.utcl1_hit + s.utcl1_miss));
    } else {
      std::printf("  ");
    }
    if (s.tlb_hit + s.tlb_miss > 0) {
      std::printf("UTCL2: hit %llu / miss %llu (%.2f%%)",
                  (unsigned long long)s.tlb_hit, (unsigned long long)s.tlb_miss,
                  100.0 * (double)s.tlb_hit / (double)(s.tlb_hit + s.tlb_miss));
    } else {
      std::printf("UTCL2: 0 lookups");
    }
    if (s.iod_local + s.iod_remote > 0) {
      std::printf(" | IOD fabric: local %llu / cross-IOD %llu (%.1f%% local)",
                  (unsigned long long)s.iod_local, (unsigned long long)s.iod_remote,
                  100.0 * (double)s.iod_local / (double)(s.iod_local + s.iod_remote));
    }
    std::printf("\n");
  }
  if (c.isa && s.cycles > 0) {
    const double scale = c.sym ? (double)c.num_gpu : 1.0;
    const double tflops = (double)s.total_flops * scale / (sec * 1e12);
    const double hbm_gbps = (double)s.hbm * c.line_bytes * scale / (sec * 1e9);
    const double ic_gbps  = (double)(s.ic_hit + s.hbm) * c.line_bytes * scale / (sec * 1e9);
    const double xgm_gbps = (double)s.remote * c.line_bytes * scale / (sec * 1e9);
    const double mfma_util = 100.0 * (double)s.mfma_busy_cycles /
                             ((double)s.cycles * c.n_cu() * c.simd_per_cu);
    const uint64_t tot_stalls = s.stall_vmcnt + s.stall_vscnt + s.stall_lgkm + s.stall_barrier +
                                s.stall_dep + s.stall_waw + s.stall_pipe + s.stall_mshr +
                                s.stall_vmemq + s.stall_rf_bank + s.stall_oc_full + s.stall_ifetch;
    std::printf("  [Roofline %d-GPU] %.1f TFLOPS (MFMA util %.1f%%) | HBM %.0f GB/s | IC %.0f GB/s | xGMI %.0f GB/s\n",
                c.num_gpu, tflops, mfma_util, hbm_gbps, ic_gbps, xgm_gbps);
    const double valu_per_mfma = (s.mfma_insts > 0) ? ((double)s.valu_insts / (double)s.mfma_insts) : 0.0;
    std::printf("  [Inst Mix] MFMA %llu | VALU %llu (VALU/MFMA %.2f) | SFU %llu | LDS %llu | VMEM %llu (ATOMIC %llu) | SALU %llu | SMEM %llu | BAR %llu\n",
                (unsigned long long)s.mfma_insts, (unsigned long long)s.valu_insts, valu_per_mfma,
                (unsigned long long)s.sfu_insts, (unsigned long long)s.lds_insts,
                (unsigned long long)s.vmem_insts, (unsigned long long)s.atomic_insts,
                (unsigned long long)s.salu_insts, (unsigned long long)s.smem_insts,
                (unsigned long long)s.barrier_insts);
    if (tot_stalls > 0) {
      if (c.cycle_mode) {
        std::printf("  [Stalls-Cycle] ifetch %.1f%% | raw %.1f%% | waw %.1f%% | rf_bank %.1f%% | oc_full %.1f%% | pipe %.1f%% | vmcnt %.1f%% | vscnt %.1f%% | lgkm %.1f%% | mshr %.1f%% | vmemq %.1f%% | bar %.1f%%\n",
                    100.0 * s.stall_ifetch / tot_stalls, 100.0 * s.stall_dep / tot_stalls,
                    100.0 * s.stall_waw / tot_stalls, 100.0 * s.stall_rf_bank / tot_stalls,
                    100.0 * s.stall_oc_full / tot_stalls, 100.0 * s.stall_pipe / tot_stalls,
                    100.0 * s.stall_vmcnt / tot_stalls, 100.0 * s.stall_vscnt / tot_stalls,
                    100.0 * s.stall_lgkm / tot_stalls, 100.0 * s.stall_mshr / tot_stalls,
                    100.0 * s.stall_vmemq / tot_stalls, 100.0 * s.stall_barrier / tot_stalls);
        std::printf("  [OperandCollector] dispatched %llu | rf_rd_bank_conflicts %llu | rf_wb_bank_conflicts %llu\n",
                    (unsigned long long)s.oc_dispatched, (unsigned long long)s.rf_bank_conflicts,
                    (unsigned long long)s.wb_bank_conflicts);
        if (s.sqc_hit + s.sqc_miss + s.sl1_hit + s.sl1_miss > 0 || s.simt_div_branches > 0) {
          double sqc_r = (s.sqc_hit + s.sqc_miss) > 0 ? 100.0 * (double)s.sqc_hit / (double)(s.sqc_hit + s.sqc_miss) : 0.0;
          double sl1_r = (s.sl1_hit + s.sl1_miss) > 0 ? 100.0 * (double)s.sl1_hit / (double)(s.sl1_hit + s.sl1_miss) : 0.0;
          std::printf("  [SQC/sL1/SIMT] SQC hit %llu / miss %llu (%.2f%%, pf %llu) | sL1 hit %llu / miss %llu (%.2f%%) | SIMT div %llu\n",
                      (unsigned long long)s.sqc_hit, (unsigned long long)s.sqc_miss, sqc_r, (unsigned long long)s.sqc_pf,
                      (unsigned long long)s.sl1_hit, (unsigned long long)s.sl1_miss, sl1_r,
                      (unsigned long long)s.simt_div_branches);
        }
      } else {
        std::printf("  [Stalls] vmcnt %.1f%% | lgkm %.1f%% | barrier %.1f%% | dep %.1f%% | pipe %.1f%% | mshr %.1f%% | vmemq %.1f%%\n",
                    100.0 * s.stall_vmcnt / tot_stalls, 100.0 * s.stall_lgkm / tot_stalls,
                    100.0 * s.stall_barrier / tot_stalls, 100.0 * s.stall_dep / tot_stalls,
                    100.0 * s.stall_pipe / tot_stalls, 100.0 * s.stall_mshr / tot_stalls,
                    100.0 * s.stall_vmemq / tot_stalls);
      }
    }
    if (s.branches_taken + s.branches_not_taken > 0 || s.dyn_addr_replayed > 0) {
      const uint64_t btot = s.branches_taken + s.branches_not_taken;
      const double bpct = btot > 0 ? (100.0 * (double)s.branches_taken / (double)btot) : 0.0;
      const double cov_pct = (s.dyn_addr_replayed > 0)
                                 ? (100.0 * (double)s.dyn_addr_unique / (double)s.dyn_addr_replayed)
                                 : 100.0;
      std::printf("  [CFG/Trace] branches taken %llu / not-taken %llu (%.1f%% taken) | dyn addrs replayed %llu (unique %.1f%%, wraps %llu)\n",
                  (unsigned long long)s.branches_taken, (unsigned long long)s.branches_not_taken,
                  bpct, (unsigned long long)s.dyn_addr_replayed, cov_pct,
                  (unsigned long long)s.dyn_addr_wraps);
      if (s.dyn_addr_wraps > 0) {
        std::fprintf(stderr,
                     "[WARN] Dynamic address trace exhausted: %llu/%llu accesses wrapped modulo stream length (%.1f%% unique coverage)\n",
                     (unsigned long long)s.dyn_addr_wraps, (unsigned long long)s.dyn_addr_replayed, cov_pct);
      }
    }
  }
  if (s.remote > 0 && sec > 0.0) {
    const double xgmi_gbs = ((double)s.remote * c.line_bytes / 1e9) / sec;
    std::printf("  [xGMI3] remote lines %llu (%.2f MB) | agg xGMI BW %.1f GB/s (%.1f GB/s/GPU)\n",
                (unsigned long long)s.remote, (double)s.remote * c.line_bytes / (1024.0 * 1024.0),
                xgmi_gbs, xgmi_gbs / (double)c.sim_gpus());
  }
  if (c.cal.pwr.enabled && c.tdp_watts > 0.0) {
    std::printf("  [Calibration] enabled=%d | noc=%d l2=%d fabric=%d hbm_ctrl=%d coh_probe=%d launch=%d | dvfs=%d (%.1f W est)\n",
                c.cal.enabled, c.noc_lat, c.l2_lat, c.fabric_lat, c.hbm_ctrl, c.coh_probe_lat, c.launch_cyc, c.cal.pwr.enabled,
                estimated_power_watts(c, s));
  } else {
    std::printf("  [Calibration] enabled=%d | noc=%d l2=%d fabric=%d hbm_ctrl=%d coh_probe=%d launch=%d | dvfs=%d\n",
                c.cal.enabled, c.noc_lat, c.l2_lat, c.fabric_lat, c.hbm_ctrl, c.coh_probe_lat, c.launch_cyc, c.cal.pwr.enabled);
  }
  if (c.sim_gpus() > 1 && !s.gpu_finish.empty()) {
    std::printf("  [Per-GPU cyc (excl. launch=%d)]", c.launch_cyc);
    for (int g = 0; g < (int)s.gpu_finish.size(); ++g)
      std::printf(" G%d=%u", g, s.gpu_finish[g]);
    std::printf("\n");
  }
}

static void reset_cli_globals() {
  g_shared_clock = nullptr;
  g_fabric_backend = nullptr;
  g_signal_events.clear();
  g_routing_plan.clear();
  hsim::reset_sim_warning_flags();
}

struct CliGlobalGuard {
  CliGlobalGuard() { reset_cli_globals(); }
  ~CliGlobalGuard() { reset_cli_globals(); }
};

#ifdef _OPENMP
static int compute_auto_omp_threads(const Config& cfg, int max_threads) {
  const int domains = std::max(1, cfg.sim_gpus() * cfg.xcd_per_gpu);
  return std::min(std::max(1, max_threads), std::max(1, std::min(8, domains)));
}

struct OmpThreadsGuard {
  int restore_to;
  explicit OmpThreadsGuard(int n) : restore_to(n) {}
  ~OmpThreadsGuard() {
    if (restore_to > 0) omp_set_num_threads(restore_to);
  }
};
#endif

static int run_cli(int argc, char** argv) {
  CliGlobalGuard cli_guard;
#ifdef _OPENMP
  static const int k_initial_omp_threads = omp_get_max_threads();
  const int default_omp_threads = k_initial_omp_threads;
  OmpThreadsGuard omp_guard(default_omp_threads);
  const char* env_omp_threads = std::getenv("OMP_NUM_THREADS");
  const bool omp_env_explicit = (env_omp_threads != nullptr && env_omp_threads[0] != '\0');
#endif
  Config c;
  int kv = 16, remote = 4, threads = 0, mfma = -1, ctas = 0;
  std::string backend = "cpu", bench, workload = "attn", trace_path, addr_trace_path, cal_file, arch_override_json;
  std::string io_stream_path, io_out_path, io_fidelity = "flow";
  long long io_max_packets = -1;
  std::string cosim_stream_path, cosim_out_path, fabric_spec, fabric_topology_path, signal_events_path, routing_plan_path;
  std::string lockstep_manifest_path, lockstep_out_path, timeline_out_path, compile_htrb_path;
  int fabric_dcqcn = -1, fabric_pfc = -1, fabric_qos = -1;
  bool xgmi_explicit = false, gpus_explicit = false;
  bool est_4060 = false, no_cal = false;
  SchedPolicy pol = SchedPolicy::GTO;
  MoeParams mp;
  bool tokens_set = false;

  auto is_bool_flag = [](const char* a) {
    return !std::strcmp(a, "--estimate-4060") || !std::strcmp(a, "--no-cal") ||
           !std::strcmp(a, "--backend-serial") || !std::strcmp(a, "--steady-early-stop") ||
           !std::strcmp(a, "--help") || !std::strcmp(a, "-h");
  };
  auto print_help = [&]() {
    std::printf(
      "HeteroSim v%s — CDNA3/CDNA4 Hetero GPU Architectural Simulator\n"
      "Usage: %s [options]\n"
      "Core options:\n"
      "  -h, --help                Show this help and exit\n"
      "  --arch <preset>           toy|mi300x[-hf|-8g]|mi325x[-hf|-8g]|mi350x[-hf|-8g]|mi355x[-hf|-8g]\n"
      "  --backend <cpu>           Execution backend (default: cpu)\n"
      "  --backend-serial          Disable OpenMP domain-parallel backend (A/B bit-exact reference)\n"
      "  --steady-early-stop       [L2/M1] Opt-in steady-state loop early stop (hard-skipped on comm/sync)\n"
      "  --adaptive-xcd-scale <S>  [L2/M2] Opt-in symmetric XCD reduction (S in {1,2,4,8}, default 1)\n"
      "  --fast-window <mult>      [L2/M4] Opt-in fast backend window multiplier (1.0<=mult<=2.0, default 1.0)\n"
      "  --fidelity <fast|cycle>   Execution fidelity mode (default: fast)\n"
      "  --policy <gto|lrr>        Wavefront scheduling policy (default: gto)\n"
      "  --workload <name>         attn|fmha|mla|gemm|moe|moe-decode|moe-prefill (default: attn)\n"
      "  --trace <file.htr|.htrb>  Load static/ISA trace file (comma-separated for multi-kernel)\n"
      "  --compile-htrb <out.htrb> Compile --trace <in.htr> into compact binary .htrb and exit\n"
      "  --addr-trace <file.csv>   Load dynamic rocprofv3 address trace\n"
      "  --bench <name>            chase|stream|tlb|lds|io|xgmi\n"
      "  --io-stream <json>        Run C++ flow/packet IO trace engine (contracts-derived trace)\n"
      "  --io-fidelity <flow|packet>  IO trace fidelity (default: flow)\n"
      "  --io-out <json>           Output path for IO trace result JSON\n"
      "  --io-max-packets <N>      Packet budget override (default: trace params)\n"
      "  --cosim-stream <json>     Run joint compute/comm co-simulation on one timeline\n"
      "  --cosim-out <json>        Output path for co-simulation result JSON\n"
      "  --lockstep-manifest <j>   Run arbitrary N-GPU cross-layer continuous lockstep manifest\n"
      "  --lockstep-out <json>     Output path for lockstep multi-kernel per-GPU JSON report\n"
      "  --timeline-out <json>     Output path for real hardware-timer timeline JSON (hsim.hw_timeline.v1)\n"
      "  --fabric-feedback <bw_gbps>,<lat_us>,<credit_bytes>,<mtu>  Feed cycle-exact packet/credit\n"
      "                            fabric completion cycles into the kernel memory scoreboard\n"
      "  --fabric-topology <json>  Route remote LD/ST/ATOMIC through a SystemTopology-derived route table\n"
      "                            (per (src,dst) xGMI / PCIe-NIC-Leaf-Spine hops, credit/ECN/DCQCN/PFC)\n"
      "  --fabric-dcqcn <0|1>      Override DCQCN in --fabric-topology params\n"
      "  --fabric-pfc <0|1>        Override PFC in --fabric-topology params\n"
      "  --qos-vc-isolation <0|1>  Override QoS VC isolation (VC0=lat, VC1=bulk) in --fabric-topology\n"
      "  --signal-events <json>     Inject external signal writes [{cycle,addr,value,op=set|add}] (P3-A)\n"
      "  --routing-plan <json>      Optional persistent-kernel tile routing plan for CLAIM_TILE\n"
      "  --sdma-bw <GB/s>           SDMA offload engine payload bandwidth (default: xGMI payload / 0.25 HBM)\n"
      "  --sdma-doorbell <cyc>      SDMA doorbell -> engine start latency\n"
      "  --sdma-engines <N>         Number of SDMA engines per GPU (default: 16)\n"
      "  --sdma-ctrl-cyc <N>        SDMA stage-1 command ring write cycles (default: 0)\n"
      "  --sdma-tlb-cyc <N>         SDMA stage-3a src/dst TLB lookup cycles (default: 0)\n"
      "  --sdma-signal-cyc <N>      SDMA stage-4 completion signal cycles (default: 0)\n"
      "  --nuna-iods <N>            Enable NUNA multi-IOD routing (2=MI355X, 4=MI300X, 0=off)\n"
      "  --nuna-port-hash <0|1|2>   0=low_bits_baseline, 1=locality_aware, 2=xcd_peer_affinity\n"
      "  --nuna-iod-queue <0|1>     Enable per-(GPU,IOD) egress port queueing & XCD IO counters\n"
      "  --nuna-nps <1|2|4>         Memory partition NPS mode for NUNA routing\n"
      "  --nuna-hop-cyc <N>         On-package cross-IOD hop cycles (default: 60)\n"
      "  --remote-lat-stats <0|1>   Collect remote request latency P50/P99/Max & dispersion\n"
      "  --zero-io-limit <0|1>      Extreme self-check: zero fabric/HBM/IC delay\n"
      "  --force-peer-local <0|1>   Ablation self-check: rewrite peer accesses to local GPU\n"
      "  --atomic-if-exec <cyc>     Infinity Fabric atomic RMW execution cycles at the home endpoint (P2)\n"
      "  --coarse-granularity <0|1> Coarse-grained memory: system-scope atomics downgrade to device scope\n"
      "  --cal-file <file.json>    Load empirical calibration JSON\n"
      "  --arch-override-json <f>  Override microarch parameters from custom hardware JSON\n"
      "  --no-cal                  Disable empirical calibration (pure arch specs)\n"
      "  --estimate-4060           Print VRAM & Host RAM resource budget\n"
      "Scale & Workload: --gpus, --sym, --xcds, --cus, --waves, --window, --threads, --isa, --mfma, --ctas,\n"
      "                  --kv, --remote, --experts, --topk, --tokens, --skew, --nt, --xcd-swizzle\n"
      "Memory & Cache:   --l1cpl, --l1mshr, --l2ch, --l2mshr, --l2wb, --l2wballoc, --l2wbic, --icport,\n"
      "                  --icxiod, --hbmt, --twtr, --hbmfsm, --linkwr, --tlb, --page-kb, --vmemq, --nps\n"
      "xGMI & Power:     --xgmi, --xgmi-gbs, --xgmi-lat, --xgmi-credits, --xgmi-iod, --tdp, --launch-cyc\n"
      "Cycle Mode & OCC: --occ, --mfmaco, --sqc, --sqc-pf, --sl1, --noc-flit, --hbm-frfcfs,\n"
      "                  --rf-banks, --oc-units, --ibuf, --branch-flush\n",
      HSIM_VERSION, argv[0]);
  };

  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) { print_help(); return 0; }
    if (!std::strcmp(argv[i], "--estimate-4060")) { est_4060 = true; continue; }
    if (!std::strcmp(argv[i], "--no-cal")) { no_cal = true; continue; }
    if (i + 1 < argc && !std::strcmp(argv[i], "--cal-file")) { cal_file = argv[++i]; continue; }
    if (i + 1 < argc && !std::strcmp(argv[i], "--arch-override-json")) { arch_override_json = argv[++i]; continue; }
    if (i + 1 < argc && !std::strcmp(argv[i], "--arch")) {
      if (!apply_arch(c, argv[i + 1])) {
        std::fprintf(stderr, "unknown arch %s (toy|mi300x[-hf|-8g]|mi325x[-hf|-8g]|mi350x[-hf|-8g]|mi355x[-hf|-8g])\n", argv[i + 1]); return 1;
      }
      ++i;
      continue;
    }
    if (!is_bool_flag(argv[i]) && i + 1 < argc) ++i;  // skip flag value so values cannot collide with pass-1 flags
  }
  const bool explicit_cal = !cal_file.empty();
  if (!no_cal && !explicit_cal && c.tdp_watts > 0.0) {
    // Auto-load calibration.json for calibrated arch presets so JSON is the single source of truth.
    // Search order (Review M-03): canonical module config first, then cwd/exe-relative fallbacks.
    // The repo root no longer holds a pointer-text `calibration.json`.
    {
      const char* cwd_cands[] = {
        "modules/microarch/config/calibration.json",
        "config/calibration.json",
        "calibration.json"
      };
      for (const char* rel : cwd_cands) {
        if (FILE* fchk = std::fopen(rel, "r")) {
          std::fclose(fchk);
          cal_file = rel;
          break;
        }
      }
      if (cal_file.empty() && argc > 0 && argv[0]) {
        std::string exe_path(argv[0]);
        size_t sl = exe_path.find_last_of("/\\");
        if (sl != std::string::npos) {
          std::string exe_dir = exe_path.substr(0, sl + 1);
          const char* cands[] = {
            "modules/microarch/config/calibration.json",
            "config/calibration.json",
            "../config/calibration.json",
            "calibration.json"
          };
          for (const char* rel : cands) {
            std::string beside = exe_dir + rel;
            if (FILE* fchk2 = std::fopen(beside.c_str(), "r")) {
              std::fclose(fchk2);
              cal_file = beside;
              break;
            }
          }
        }
      }
    }
  }
  if (!cal_file.empty()) {
    if (!load_calibration_json(cal_file, c.cal)) return 1;
    apply_calibration(c);
  }
  if (no_cal) {
    disable_calibration(c.cal);
    apply_calibration(c);
  }
  if (!arch_override_json.empty()) {
    if (!apply_arch_override_json(c, arch_override_json)) return 1;
  }
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--estimate-4060" || k == "--no-cal" || k == "--help" || k == "-h") continue;
    if (k == "--backend-serial") { c.backend_serial = true; continue; }
    if (k == "--steady-early-stop") { c.steady_early_stop = true; continue; }
    if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); return 1; }
    std::string vs = argv[++i];
    int v = std::atoi(vs.c_str());
    if (k == "--gpus") { c.num_gpu = v; gpus_explicit = true; }
    else if (k == "--sym") c.sym = v != 0;
    else if (k == "--xcds") c.xcd_per_gpu = v;
    else if (k == "--cus") c.cu_per_xcd = v;
    else if (k == "--waves") c.waves_per_cu = v;
    else if (k == "--kv") kv = v;
    else if (k == "--remote") remote = v;
    else if (k == "--window") c.window = v;
    else if (k == "--threads") threads = v;
    else if (k == "--isa") c.isa = v;
    else if (k == "--mfma") mfma = v;
    else if (k == "--ctas") ctas = v;
    else if (k == "--workload") workload = vs;
    else if (k == "--trace") trace_path = vs;
    else if (k == "--compile-htrb") compile_htrb_path = vs;
    else if (k == "--addr-trace") addr_trace_path = vs;
    else if (k == "--policy") {
      if (vs == "lrr") pol = SchedPolicy::LRR;
      else if (vs == "gto") pol = SchedPolicy::GTO;
      else { std::fprintf(stderr, "unknown policy '%s' (expected: gto|lrr)\n", vs.c_str()); return 1; }
    }
    else if (k == "--backend") {
      if (vs != "cpu") {
        std::fprintf(stderr, "unknown backend '%s' (expected: cpu)\n", vs.c_str()); return 1;
      }
      backend = vs;
    }
    else if (k == "--arch" || k == "--cal-file" || k == "--arch-override-json") {}
    else if (k == "--l1cpl") c.l1_cpl = v;
    else if (k == "--l1mshr") c.l1_mshr = v;
    else if (k == "--l2ch") c.l2_channels = v;
    else if (k == "--l2mshr") c.l2_mshr = v;
    else if (k == "--icport") c.ic_ch_cycles = v;
    else if (k == "--hbmt") c.hbm_timing = v;
    else if (k == "--twtr") c.tWTR = v;
    else if (k == "--linkwr") c.link_wr = v;
    else if (k == "--tlb") c.tlb_en = v;
    else if (k == "--page-kb") c.page_shift = (v >= 2048) ? 21 : 12;
    else if (k == "--hbmfsm") c.hbm_fsm = v;
    else if (k == "--l2wb") c.l2_wb = v;
    else if (k == "--mfmaco") c.mfma_coexec = v;
    else if (k == "--nps") c.nps_mode = v;
    else if (k == "--vmemq") c.vmem_q_cap = v;
    else if (k == "--nt") mp.use_nt = (v != 0);
    else if (k == "--xcd-swizzle") mp.xcd_swizzle = (v != 0);
    else if (k == "--experts") mp.experts = v;
    else if (k == "--topk") mp.topk = v;
    else if (k == "--tokens") { mp.tokens = v; tokens_set = true; }
    else if (k == "--skew") mp.skew = std::atof(vs.c_str());
    else if (k == "--occ") c.occ_en = v;
    else if (k == "--l2wballoc") c.l2_wb_alloc = v;
    else if (k == "--l2wbic") c.l2_wb_ic = v;
    else if (k == "--icxiod") c.ic_xiod_cycles = v;
    else if (k == "--tdp") c.tdp_watts = std::atof(vs.c_str());
    else if (k == "--launch-cyc") c.launch_cyc = v;
    else if (k == "--xgmi") { c.xgmi_en = v; xgmi_explicit = true; }
    else if (k == "--xgmi-gbs") c.xgmi_raw_gbs = std::atof(vs.c_str());
    else if (k == "--xgmi-lat") c.xgmi_prop_lat = v;
    else if (k == "--xgmi-credits") c.xgmi_credits = v;
    else if (k == "--xgmi-iod") c.xgmi_iod_map = v;
    else if (k == "--fidelity") {
      if (vs != "cycle" && vs != "fast") {
        std::fprintf(stderr, "unknown fidelity '%s' (expected: fast|cycle)\n", vs.c_str()); return 1;
      }
      int on = (vs == "cycle") ? 1 : 0;
      c.cycle_mode = on; c.sqc_en = on; c.sqc_prefetch = on ? 2 : 0; c.sl1_en = on;
      c.noc_flit_en = on; c.hbm_frfcfs_en = on;
    }
    else if (k == "--sqc") c.sqc_en = v;
    else if (k == "--sqc-pf") c.sqc_prefetch = v;
    else if (k == "--sl1") c.sl1_en = v;
    else if (k == "--noc-flit") c.noc_flit_en = v;
    else if (k == "--hbm-frfcfs") c.hbm_frfcfs_en = v;
    else if (k == "--rf-banks") c.rf_banks = v;
    else if (k == "--oc-units") c.oc_units = v;
    else if (k == "--ibuf") c.ibuf_entries = v;
    else if (k == "--branch-flush") c.branch_flush_lat = v;
    else if (k == "--sdma-bw") c.sdma_bw_gbs = std::atof(vs.c_str());
    else if (k == "--sdma-doorbell") c.sdma_doorbell_cyc = v;
    else if (k == "--sdma-ctrl-cyc") c.sdma_ctrl_cyc = std::max(0, v);
    else if (k == "--sdma-tlb-cyc") c.sdma_tlb_cyc = std::max(0, v);
    else if (k == "--sdma-signal-cyc") c.sdma_signal_cyc = std::max(0, v);
    else if (k == "--sdma-engines") c.sdma_engines = std::max(1, v);
    else if (k == "--nuna-iods") c.nuna_iods = std::max(0, v);
    else if (k == "--nuna-port-hash") c.nuna_port_hash = std::max(0, std::min(2, v));
    else if (k == "--nuna-iod-queue") c.nuna_iod_queue_en = (v != 0) ? 1 : 0;
    else if (k == "--nuna-nps") c.nuna_nps = std::max(1, v);
    else if (k == "--nuna-hop-cyc") c.nuna_hop_cyc = std::max(0, v);
    else if (k == "--remote-lat-stats") c.remote_lat_stats = (v != 0) ? 1 : 0;
    else if (k == "--zero-io-limit") c.zero_io_limit = (v != 0) ? 1 : 0;
    else if (k == "--force-peer-local") c.force_peer_local = (v != 0) ? 1 : 0;
    else if (k == "--atomic-if-exec") c.atomic_if_exec_cyc = v;
    else if (k == "--coarse-granularity") c.granularity_coarse = v;
    else if (k == "--signal-events") signal_events_path = vs;
    else if (k == "--routing-plan") routing_plan_path = vs;
    else if (k == "--io-stream") io_stream_path = vs;
    else if (k == "--io-out") io_out_path = vs;
    else if (k == "--io-fidelity") io_fidelity = vs;
    else if (k == "--io-max-packets") io_max_packets = std::atoll(vs.c_str());
    else if (k == "--cosim-stream") cosim_stream_path = vs;
    else if (k == "--cosim-out") cosim_out_path = vs;
    else if (k == "--lockstep-manifest") lockstep_manifest_path = vs;
    else if (k == "--lockstep-out") lockstep_out_path = vs;
    else if (k == "--timeline-out") timeline_out_path = vs;
    else if (k == "--fabric-feedback") fabric_spec = vs;
    else if (k == "--fabric-topology") fabric_topology_path = vs;
    else if (k == "--fabric-dcqcn") fabric_dcqcn = v;
    else if (k == "--fabric-pfc") fabric_pfc = v;
    else if (k == "--qos-vc-isolation") fabric_qos = v;
    else if (k == "--adaptive-xcd-scale") {
      if (v != 1 && v != 2 && v != 4 && v != 8) {
        std::fprintf(stderr, "ERROR: --adaptive-xcd-scale must be one of 1, 2, 4, 8 (got %s)\n", vs.c_str());
        return 1;
      }
      c.adaptive_xcd_scale = (uint32_t)v;
    }
    else if (k == "--fast-window") {
      char* endp = nullptr;
      const double m = std::strtod(vs.c_str(), &endp);
      if (endp == vs.c_str() || *endp != '\0' || !std::isfinite(m) || m < 1.0 || m > 2.0) {
        std::fprintf(stderr, "ERROR: --fast-window must be a finite number in [1.0, 2.0] (got %s)\n", vs.c_str());
        return 1;
      }
      c.fast_window_mult = m;
    }
    else if (k == "--bench") bench = vs;
    else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 1; }
  }
#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
#endif
  if (!cosim_stream_path.empty()) {
    return hsim_cosim::run_cosim_file(cosim_stream_path, cosim_out_path);
  }
  if (!io_stream_path.empty()) {
    if (io_fidelity != "flow" && io_fidelity != "packet") {
      std::fprintf(stderr, "unknown --io-fidelity '%s' (expected flow|packet)\n", io_fidelity.c_str());
      return 1;
    }
    return hsim_io::run_io_trace_file(io_stream_path, io_fidelity, io_out_path, io_max_packets);
  }
  std::vector<KernelDispatch> lockstep_kernels;
  if (!lockstep_manifest_path.empty()) {
    int manifest_gpus = 0;
    std::string lerr;
    if (!load_lockstep_manifest(lockstep_manifest_path, lockstep_kernels, manifest_gpus, c.gpu_shift, lerr)) {
      std::fprintf(stderr, "ERROR: %s\n", lerr.c_str());
      return 1;
    }
    if (!gpus_explicit && manifest_gpus > 0) c.num_gpu = manifest_gpus;
    c.sym = false;  // lockstep multi-GPU always simulates every GPU explicitly
  }
  if (!c.validate()) return 1;
#ifdef _OPENMP
  if (threads == 0 && !omp_env_explicit) {
    omp_set_num_threads(compute_auto_omp_threads(c, default_omp_threads));
  }
#endif
  if (c.nps_mode > c.n_iod() && c.n_iod() > 1) {
    std::fprintf(stderr, "warning: --nps %d exceeds arch IOD count (%d); applying per-IOD NPS%d locality\n",
                 c.nps_mode, c.n_iod(), c.n_iod());
  }
  if (est_4060) print_4060_budget(c);
  if (bench == "chase") return bench_chase(c);
  if (bench == "stream") return bench_stream(c);
  if (bench == "tlb") return bench_tlb(c);
  if (bench == "lds") return bench_lds(c);
  if (bench == "io") return bench_io(c);
  if (bench == "xgmi") return bench_xgmi(c);
  if (!bench.empty()) {
    std::fprintf(stderr, "unknown bench %s (chase|stream|tlb|lds|io|xgmi)\n", bench.c_str());
    return 1;
  }

  const bool is_moe_llm = (workload == "moe-decode" || workload == "moe-prefill");
  if (mfma < 0) mfma = is_moe_llm ? 5 : 0;  // default FP8 16x16x32 for MoE LLM, FP16 32x32x8 for others

  std::printf("HeteroSim v" HSIM_VERSION " (%s) | isa %s | cal=%s | workload %s | target %d GPU | simulated %d GPU x %d XCD x %d CU x %d waves"
              " | lookahead %d | window %d | sym=%d | hf(tlb=%d fsm=%d wb=%d co=%d vq=%d nps=%d xgmi=%d)\n",
              c.cycle_mode ? "cycle" : "fast", c.isa ? "cdna" : "legacy", c.cal.enabled ? "on" : "off",
              trace_path.empty() ? workload.c_str() : trace_path.c_str(),
              c.num_gpu, c.sim_gpus(), c.xcd_per_gpu, c.cu_per_xcd, c.waves_per_cu,
              c.lookahead(), c.eff_window(), (int)c.sym,
              c.tlb_en, c.hbm_fsm, c.l2_wb, c.mfma_coexec, c.vmem_q_cap, c.nps_mode, c.xgmi_en);
  if (c.isa) std::printf("MFMA: %s (%d cycles)\n", kMfma[mfma_norm_idx(mfma)].name, mfma_cycles(mfma, c.cdna_gen));

  bool use_grid = false;
  std::vector<std::vector<Inst>> static_tr;
  std::vector<Workgroup> grid_tr;

  if (!compile_htrb_path.empty()) {
    if (trace_path.empty()) {
      std::fprintf(stderr, "ERROR: --compile-htrb requires --trace <in.htr>\n");
      return 1;
    }
    std::vector<Workgroup> g;
    TraceHeader hdr;
    if (!load_htr_trace(trace_path, g, c.gpu_shift, &hdr)) return 1;
    if (!save_htrb_trace(compile_htrb_path, g, hdr.schema_ver > 0 ? &hdr : nullptr)) return 1;
    struct stat st {};
    const size_t sz = (::stat(compile_htrb_path.c_str(), &st) == 0) ? (size_t)st.st_size : 0;
    std::printf("[HTRB] wrote %s (workgroups=%zu bytes=%zu)\n", compile_htrb_path.c_str(), g.size(), sz);
    return 0;
  }

  std::vector<std::string> trace_paths;
  std::vector<std::vector<Workgroup>> multi_grids;
  if (!lockstep_manifest_path.empty()) {
    use_grid = true;
    std::printf("Loaded %zu lockstep kernels (%d GPUs) from %s\n",
                lockstep_kernels.size(), c.sim_gpus(), lockstep_manifest_path.c_str());
  } else if (!trace_path.empty()) {
    size_t pos = 0;
    while (pos <= trace_path.size()) {
      size_t comma = trace_path.find(',', pos);
      std::string part = (comma == std::string::npos) ? trace_path.substr(pos) : trace_path.substr(pos, comma - pos);
      if (!part.empty()) trace_paths.push_back(part);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    use_grid = true;
    if (trace_paths.size() == 1) {
      std::vector<KernelDispatch> prog_kernels;
      TraceHeader prog_hdr;
      if (load_htr_program(trace_paths[0], prog_kernels, &prog_hdr, c.gpu_shift)) {
        if (!gpus_explicit && prog_hdr.gpus > 0) c.num_gpu = (int)prog_hdr.gpus;
        if (c.num_gpu > 1) c.sym = false;
        lockstep_kernels = std::move(prog_kernels);
        std::printf("Loaded %zu orchestrated kernels (%d GPUs) from %s\n",
                    lockstep_kernels.size(), c.sim_gpus(), trace_paths[0].c_str());
        print_trace_header(prog_hdr);
      } else {
        std::vector<Workgroup> g;
        TraceHeader hdr;
        if (!load_htr_trace(trace_paths[0], g, c.gpu_shift, &hdr)) return 1;
        std::printf("Loaded %zu workgroups from %s\n", g.size(), trace_paths[0].c_str());
        print_trace_header(hdr);
        grid_tr = std::move(g);
      }
    } else {
      for (const auto& tp : trace_paths) {
        std::vector<Workgroup> g;
        TraceHeader hdr;
        if (!load_htr_trace(tp, g, c.gpu_shift, &hdr)) return 1;
        std::printf("Loaded %zu workgroups from %s\n", g.size(), tp.c_str());
        print_trace_header(hdr);
        multi_grids.push_back(std::move(g));
      }
    }
  } else if (workload == "attn") {
    static_tr = gen_attention_like(c, kv, 2, remote, mfma);
  } else if (workload == "fmha") {
    use_grid = true;
    grid_tr = gen_aiter_fmha(c, kv, ctas, remote, mfma);
  } else if (workload == "mla") {
    use_grid = true;
    grid_tr = gen_aiter_mla(c, kv, ctas, mfma);
  } else if (workload == "gemm") {
    use_grid = true;
    grid_tr = gen_aiter_gemm(c, kv, ctas, mfma);
  } else if (workload == "moe") {
    use_grid = true;
    grid_tr = gen_aiter_moe(c, kv, mfma);
  } else if (is_moe_llm) {
    use_grid = true;
    mp.is_prefill = (workload == "moe-prefill");
    if (!tokens_set) mp.tokens = mp.is_prefill ? 256 : 16;
    grid_tr = gen_aiter_moe_llm(c, mp, mfma);
    std::printf("MoE LLM (%s): experts=%d topk=%d tokens=%d skew=%.2f nt=%d xcd_swizzle=%d -> %zu CTAs\n",
                mp.is_prefill ? "prefill" : "decode", mp.experts, mp.topk, mp.tokens,
                mp.skew, (int)mp.use_nt, (int)mp.xcd_swizzle, grid_tr.size());
  } else {
    std::fprintf(stderr, "unknown workload %s (attn|fmha|mla|gemm|moe|moe-decode|moe-prefill)\n", workload.c_str());
    return 1;
  }

  if (!addr_trace_path.empty()) {
    if (!use_grid) {
      std::fprintf(stderr, "ERROR: --addr-trace requires a grid workload or --trace <.htr>\n");
      return 1;
    }
    if (multi_grids.size() > 1) {
      for (auto& mg : multi_grids) {
        if (!load_dynamic_addr_trace(addr_trace_path, mg, c.gpu_shift)) return 1;
      }
    } else {
      if (!load_dynamic_addr_trace(addr_trace_path, grid_tr, c.gpu_shift)) return 1;
    }
  }

  const bool l2_requested = c.steady_early_stop || c.adaptive_xcd_scale > 1u || c.fast_window_mult > 1.0;
  // ---- M2 (--adaptive-xcd-scale <S>): prepare reduced symmetric Config & workset when eligible
  Config c_sim = c;
  bool m2_active = false;
  uint32_t m2_scale = 1u;
  std::string m2_skip_reason;
  std::vector<Workgroup> m2_grid_tr;
  std::vector<std::vector<Inst>> m2_static_tr;
  if (c.adaptive_xcd_scale > 1u) {
    const uint32_t S = c.adaptive_xcd_scale;
    const int nx = c.n_xcd();
    if (!lockstep_kernels.empty()) {
      m2_skip_reason = (c.sim_gpus() > 1) ? "multi_gpu_lockstep" : "lockstep_program";
    } else if (multi_grids.size() > 1) {
      m2_skip_reason = "multi_kernel";
    } else if (!signal_events_path.empty()) {
      m2_skip_reason = "external_events";
    } else {
      m2_skip_reason = Sim::detect_comm_sync_reason(use_grid ? nullptr : &static_tr,
                                                    use_grid ? &grid_tr : nullptr, c, false);
    }
    if (m2_skip_reason.empty()) {
      if (nx < (int)S || (nx % (int)S) != 0) {
        m2_skip_reason = "xcd_not_divisible";
      } else if (c.hbm_channels < (int)S || (c.hbm_channels % (int)S) != 0) {
        m2_skip_reason = "hbm_channels_not_divisible";
      } else if (use_grid) {
        const int nx_sim = nx / (int)S;
        if ((int)grid_tr.size() < nx || ((int)grid_tr.size() % nx) != 0) {
          m2_skip_reason = "grid_not_xcd_symmetric";
        } else {
          // Verify XCD CTA count symmetry and uniform wave/inst shape across XCD slots.
          std::vector<int> xcd_cnt(nx, 0);
          size_t ref_waves = 0, ref_insts = 0;
          bool sym_ok = true;
          int rr = 0;
          for (size_t i = 0; i < grid_tr.size(); ++i) {
            const Workgroup& wg = grid_tr[i];
            int x = (wg.target_xcd >= 0) ? (wg.target_xcd % c.xcd_per_gpu) : (rr++ % nx);
            ++xcd_cnt[x];
            if (i == 0) {
              ref_waves = wg.num_waves();
              ref_insts = (ref_waves > 0) ? wg.wave_insts(0).size() : 0;
            } else if (wg.num_waves() != ref_waves ||
                       (ref_waves > 0 && wg.wave_insts(0).size() != ref_insts)) {
              sym_ok = false;
              break;
            }
          }
          if (sym_ok) {
            for (int x = 1; x < nx; ++x) {
              if (xcd_cnt[x] != xcd_cnt[0]) { sym_ok = false; break; }
            }
          }
          if (!sym_ok) {
            m2_skip_reason = "asymmetric_grid";
          } else {
            m2_grid_tr.reserve(grid_tr.size() / (size_t)S);
            int rr2 = 0;
            for (size_t i = 0; i < grid_tr.size(); ++i) {
              const Workgroup& wg = grid_tr[i];
              int x = (wg.target_xcd >= 0) ? (wg.target_xcd % c.xcd_per_gpu) : (rr2++ % nx);
              if (x < nx_sim) m2_grid_tr.push_back(wg);
            }
            if (m2_grid_tr.empty()) m2_skip_reason = "empty_reduced_grid";
          }
        }
      } else {
        const int keep_waves = (c.xcd_per_gpu / (int)S) * c.cu_per_xcd * c.waves_per_cu;
        if (keep_waves <= 0 || keep_waves > (int)static_tr.size()) {
          m2_skip_reason = "insufficient_waves";
        } else {
          m2_static_tr.assign(static_tr.begin(), static_tr.begin() + keep_waves);
        }
      }
    }
    if (m2_skip_reason.empty()) {
      c_sim.xcd_per_gpu = c.xcd_per_gpu / (int)S;
      c_sim.hbm_channels = c.hbm_channels / (int)S;
      if (c_sim.xcd_per_iod > c_sim.xcd_per_gpu) c_sim.xcd_per_iod = c_sim.xcd_per_gpu;
      if (!c_sim.validate()) {
        c_sim = c;
        m2_skip_reason = "invalid_reduced_config";
      } else {
        m2_active = true;
        m2_scale = S;
      }
    }
  }

  auto make_m2_disclosure = [&]() -> Layer2Disclosure {
    Layer2Disclosure d;
    d.policy = "M2";
    d.source = "hsim_core.adaptive_xcd_scaler";
    d.has_m2_metrics = true;
    d.scale = m2_active ? m2_scale : c.adaptive_xcd_scale;
    d.orig_xcds = (uint32_t)c.n_xcd();
    if (m2_active) {
      d.code = "l1.accel.m2_adaptive_xcd_scale";
      d.kind = "approximation";
      d.active_xcds = (uint32_t)c_sim.n_xcd();
      d.summary = "M2 adaptive XCD reduction active: simulated " + std::to_string(d.active_xcds) +
                  "/" + std::to_string(d.orig_xcds) + " XCDs (scale=" + std::to_string(d.scale) +
                  "x) with proportional L2/IC/HBM";
    } else {
      const bool is_comm = (m2_skip_reason != "xcd_not_divisible" &&
                            m2_skip_reason != "hbm_channels_not_divisible" &&
                            m2_skip_reason != "grid_not_xcd_symmetric" &&
                            m2_skip_reason != "asymmetric_grid" &&
                            m2_skip_reason != "empty_reduced_grid" &&
                            m2_skip_reason != "insufficient_waves" &&
                            m2_skip_reason != "multi_kernel");
      d.code = is_comm ? "l1.accel.m2_skipped_comm_sync" : ("l1.accel.m2_skipped_" + m2_skip_reason);
      d.kind = "fallback";
      d.fallback_triggered = true;
      d.skip_reason = m2_skip_reason;
      d.active_xcds = d.orig_xcds;
      d.summary = "M2 adaptive XCD reduction skipped (" + m2_skip_reason + "); ran full " +
                  std::to_string(d.orig_xcds) + " XCDs";
    }
    return d;
  };

  LockstepResult last_lockstep;
  TimelineSnapshot last_timeline;
  double last_lockstep_ms = 0.0;
  MemClassTelemetry last_mc_tel;
  bool have_mc_tel = false;
#ifdef _OPENMP
  if (threads == 0 && !omp_env_explicit) {
    omp_set_num_threads(compute_auto_omp_threads(c_sim, default_omp_threads));
  }
#endif
  auto run_backend = [&](IMemBackend* be) -> Stats {
    Stats last_s;
    if (!lockstep_kernels.empty()) {
      double kms = 0.0;
      last_lockstep = run_lockstep_grid(c_sim, be, pol, lockstep_kernels, &kms);
      last_lockstep_ms = kms;
      if (const MemClassTelemetry* mct = be->mem_class_telemetry()) {
        last_mc_tel = *mct;
        have_mc_tel = true;
      }
      if (c.adaptive_xcd_scale > 1u) last_lockstep.total.layer2_disclosures.push_back(make_m2_disclosure());
      last_s = last_lockstep.total;
      std::printf("\n[Lockstep Cross-Layer Multi-GPU Total] gpus=%d | kernels=%zu | total_cycles=%llu (%.2f us @ %.3f GHz) | cross_kernel_L2_hit=%llu | cross_kernel_IC_hit=%llu | host=%.1f ms\n",
                  c.sim_gpus(), lockstep_kernels.size(), (unsigned long long)last_s.cycles,
                  (double)last_s.cycles / (effective_freq_ghz(c, last_s) * 1e3),
                  effective_freq_ghz(c, last_s),
                  (unsigned long long)last_lockstep.cross_kernel_l2_hits,
                  (unsigned long long)last_lockstep.cross_kernel_ic_hits, kms);
      print(be->name(), c, last_s, kms);
      print_p2a(last_s);
      if (l2_requested) print_layer2_disclosures(last_s.layer2_disclosures);
      return last_s;
    }
    if (multi_grids.size() > 1) {
      uint64_t tot_cyc = 0, tot_l2_hit = 0, tot_l2_miss = 0, tot_ic_hit = 0, tot_hbm = 0;
      double tot_ms = 0.0, tot_ns = 0.0;
      for (size_t ki = 0; ki < multi_grids.size(); ++ki) {
        if (ki > 0) be->reset_clocks_preserve_tags((uint64_t)last_s.cycles);
        double kms = 0.0;
        // Persistent backend preserves L2, MALL (IC), and HBM row-buffer tags across kernels while resetting clocks
        Stats ks = run_grid(c_sim, be, pol, multi_grids[ki], &kms);
        if (ki + 1 == multi_grids.size() && c.adaptive_xcd_scale > 1u)
          ks.layer2_disclosures.push_back(make_m2_disclosure());
        std::printf("\n--- Kernel %zu/%zu: %s (persistent L2/MALL) ---\n", ki + 1, multi_grids.size(), trace_paths[ki].c_str());
        print(be->name(), c, ks, kms);
        print_p2a(ks);
        if (l2_requested) print_layer2_disclosures(ks.layer2_disclosures);
        const double k_f = effective_freq_ghz(c, ks);
        tot_ns += (ks.cycles > 0 && k_f > 0.0) ? ((double)ks.cycles / k_f) : 0.0;
        tot_cyc += ks.cycles;
        tot_l2_hit += ks.l2_hit;
        tot_l2_miss += (ks.ic_hit + ks.hbm);
        tot_ic_hit += ks.ic_hit;
        tot_hbm += ks.hbm;
        tot_ms += kms;
        last_s = ks;
      }
      const double tot_us = tot_ns * 1e-3;
      const double eff_f = (tot_ns > 0.0) ? ((double)tot_cyc / tot_ns) : c.freq_ghz;
      std::printf("\n[Multi-Kernel Persistent L2/MALL Total] kernels=%zu | total_cycles=%llu (%.2f us @ %.3f GHz) | L2_hit=%llu | IC_hit=%llu | HBM=%llu | host=%.1f ms\n",
                  multi_grids.size(), (unsigned long long)tot_cyc, tot_us, eff_f, (unsigned long long)tot_l2_hit, (unsigned long long)tot_ic_hit, (unsigned long long)tot_hbm, tot_ms);
    } else {
      double kms = 0.0;
      if (m2_active) {
        last_s = use_grid ? run_grid(c_sim, be, pol, m2_grid_tr, &kms, &last_timeline)
                          : run_one(c_sim, be, pol, m2_static_tr, &kms, &last_timeline);
        scale_stats_for_m2(last_s, m2_scale);
      } else {
        last_s = use_grid ? run_grid(c_sim, be, pol, grid_tr, &kms, &last_timeline)
                          : run_one(c_sim, be, pol, static_tr, &kms, &last_timeline);
      }
      if (c.adaptive_xcd_scale > 1u) last_s.layer2_disclosures.push_back(make_m2_disclosure());
      print(be->name(), c, last_s, kms);
      print_p2a(last_s);
      if (l2_requested) print_layer2_disclosures(last_s.layer2_disclosures);
    }
    return last_s;
  };

  Stats cpu_s;
  bool have_cpu = false;
  CycleFabricConfig fc;
  const bool fabric_on = !fabric_spec.empty() || !fabric_topology_path.empty();
  std::unique_ptr<TopologyFabric> topo_fabric;
  if (!fabric_spec.empty()) {
    std::string ferr;
    if (!parse_fabric_spec(fabric_spec, fc, ferr)) {
      std::fprintf(stderr, "ERROR: invalid --fabric-feedback %s: %s\n", fabric_spec.c_str(), ferr.c_str());
      return 1;
    }
  }
  SharedCycleClock sclk;
  if (fabric_on) {
    sclk.freq_ghz = c.freq_ghz;
    g_shared_clock = &sclk;
  }
  if (!fabric_topology_path.empty()) {
    topo_fabric.reset(new TopologyFabric(c.freq_ghz));
    std::string terr;
    if (!topo_fabric->load_json(fabric_topology_path, terr)) {
      std::fprintf(stderr, "ERROR: --fabric-topology %s: %s\n", fabric_topology_path.c_str(), terr.c_str());
      return 1;
    }
    if (fabric_dcqcn >= 0 || fabric_pfc >= 0 || fabric_qos >= 0) {
      TopologyFabricParams tp = topo_fabric->params();
      if (fabric_dcqcn >= 0) tp.dcqcn = fabric_dcqcn != 0;
      if (fabric_pfc >= 0) tp.pfc = fabric_pfc != 0;
      if (fabric_qos >= 0) tp.qos_vc_isolation = fabric_qos != 0;
      topo_fabric->set_params(tp);
    }
    std::printf("Loaded %zu fabric routes from %s (dcqcn=%d pfc=%d)\n", topo_fabric->route_count(),
                fabric_topology_path.c_str(), (int)topo_fabric->params().dcqcn,
                (int)topo_fabric->params().pfc);
    c.fabric_topo_en = 1;
    // The route table already evaluates the per-(src,dst) xGMI / PCIe-NIC-Leaf-Spine hops, so the
    // in-core aggregate xGMI link model would double count them.  Keep both only on explicit request.
    if (!xgmi_explicit && c.xgmi_en) {
      c.xgmi_en = 0;
      std::printf("note: --fabric-topology disabled the in-core xGMI link model (pass --xgmi 1 to keep both)\n");
    }
    c_sim.fabric_topo_en = c.fabric_topo_en;
    c_sim.xgmi_en = c.xgmi_en;
  }
  if (!signal_events_path.empty()) {
    std::string serr;
    if (!load_signal_events(signal_events_path, serr)) {
      std::fprintf(stderr, "ERROR: --signal-events %s: %s\n", signal_events_path.c_str(), serr.c_str());
      return 1;
    }
    std::printf("Loaded %zu external signal events from %s\n", g_signal_events.size(), signal_events_path.c_str());
  }
  if (!routing_plan_path.empty()) {
    std::string rerr;
    if (!load_routing_plan(routing_plan_path, rerr)) {
      std::fprintf(stderr, "ERROR: --routing-plan %s: %s\n", routing_plan_path.c_str(), rerr.c_str());
      return 1;
    }
    std::printf("Loaded %zu tile plans from %s\n", g_routing_plan.size(), routing_plan_path.c_str());
  }
  if (backend == "cpu" || backend == "both") {
    std::unique_ptr<IMemBackend> be;
    if (fabric_on) {
      auto fb = std::unique_ptr<FabricFeedbackBackend>(new FabricFeedbackBackend(
          c_sim, make_cpu_backend(c_sim), g_shared_clock, fc));
      if (topo_fabric) fb->set_topology_fabric(topo_fabric.get());
      g_fabric_backend = fb.get();
      be = std::move(fb);
    } else {
      be = make_cpu_backend(c_sim);
    }
    cpu_s = run_backend(be.get());
    if (g_fabric_backend) {
      if (topo_fabric) {
        std::printf("  [FabricTopology] routes=%zu remote reqs=%llu (stalled %llu) | packets=%llu tx_bytes=%llu | "
                    "credit_stall_cycles=%llu queue_cycles=%llu | ecn_marks=%llu cnp=%llu pfc_frames=%llu pfc_pause_cycles=%llu | "
                    "unrouted=%llu | fabric_extra_lat_cycles=%llu | fabric_makespan_cycle=%llu (shared clock cycle=%llu)\n",
                    topo_fabric->route_count(),
                    (unsigned long long)g_fabric_backend->fabric_requests(),
                    (unsigned long long)g_fabric_backend->fabric_stalled(),
                    (unsigned long long)topo_fabric->packets(), (unsigned long long)topo_fabric->tx_bytes(),
                    (unsigned long long)topo_fabric->credit_stall_cycles(),
                    (unsigned long long)topo_fabric->queue_cycles(),
                    (unsigned long long)topo_fabric->ecn_marks(), (unsigned long long)topo_fabric->cnp_sent(),
                    (unsigned long long)topo_fabric->pfc_frames(),
                    (unsigned long long)topo_fabric->pfc_pause_cycles(),
                    (unsigned long long)topo_fabric->unrouted(),
                    (unsigned long long)g_fabric_backend->fabric_extra_lat_cycles(),
                    (unsigned long long)topo_fabric->last_completion_cycle(),
                    (unsigned long long)(g_shared_clock ? g_shared_clock->now() : 0));
        if (topo_fabric->atomic_reqs() > 0)
          std::printf("  [FabricAtomic] if_atomic_reqs=%llu serialize_cycles=%llu exec_cycles=%llu\n",
                      (unsigned long long)topo_fabric->atomic_reqs(),
                      (unsigned long long)topo_fabric->atomic_serialize_cycles(),
                      (unsigned long long)topo_fabric->atomic_exec_cycles());
        if (topo_fabric->vc0_queue_cycles() > 0 || topo_fabric->vc1_queue_cycles() > 0)
          std::printf("  [FabricQoS] isolation=%d vc0_queue_cycles=%llu vc1_queue_cycles=%llu\n",
                      (int)topo_fabric->params().qos_vc_isolation,
                      (unsigned long long)topo_fabric->vc0_queue_cycles(),
                      (unsigned long long)topo_fabric->vc1_queue_cycles());
        if (c.nuna_iods > 1)
          std::printf("  [NunaStats] iods=%d hash=%d nps=%d local=%llu cross=%llu hop_cycles=%llu\n",
                      c.nuna_iods, c.nuna_port_hash, c.nuna_nps,
                      (unsigned long long)g_fabric_backend->nuna_local_iod_reqs(),
                      (unsigned long long)g_fabric_backend->nuna_cross_iod_reqs(),
                      (unsigned long long)g_fabric_backend->nuna_hop_cycles());
        if (c.remote_lat_stats) {
          uint64_t rc = 0, rp50 = 0, rp99 = 0, rmin = 0, rmax = 0;
          g_fabric_backend->compute_remote_lat_summary(rc, rp50, rp99, rmin, rmax);
          if (rc > 0) {
            const double disp = (double)rmax / (double)std::max<uint64_t>(1ull, rmin);
            std::printf("  [RemoteLatency] count=%llu min=%llu p50=%llu p99=%llu max=%llu dispersion=%.3f\n",
                        (unsigned long long)rc, (unsigned long long)rmin, (unsigned long long)rp50,
                        (unsigned long long)rp99, (unsigned long long)rmax, disp);
          }
        }
        std::vector<TopologyFabric::LinkView> views = topo_fabric->link_views();
        std::sort(views.begin(), views.end(),
                  [](const TopologyFabric::LinkView& a, const TopologyFabric::LinkView& b) {
                    return a.tx_bytes != b.tx_bytes ? a.tx_bytes > b.tx_bytes : a.id < b.id;
                  });
        const size_t top_n = std::min<size_t>(8, views.size());
        for (size_t i = 0; i < top_n; ++i) {
          const TopologyFabric::LinkView& v = views[i];
          if (v.tx_bytes == 0) break;
          std::printf("  [FabricLink] %s kind=%s bw=%.2fGB/s lat=%.3fus credit=%lld mtu=%d | tx_bytes=%llu pkts=%llu "
                      "queue_cycles=%llu max_queue=%llu credit_stall=%llu ecn=%llu pfc_frames=%llu pfc_pause=%llu\n",
                      v.id.c_str(), v.kind.c_str(), v.bw_gbps, v.latency_us, v.credit_bytes, v.mtu_bytes,
                      (unsigned long long)v.tx_bytes, (unsigned long long)v.packets,
                      (unsigned long long)v.queue_cycles, (unsigned long long)v.max_queue_cycles,
                      (unsigned long long)v.credit_stall_cycles, (unsigned long long)v.ecn_marks,
                      (unsigned long long)v.pfc_frames, (unsigned long long)v.pfc_pause_cycles);
        }
      } else {
        const CycleFabric& f = g_fabric_backend->fabric();
        std::printf("  [FabricFeedback] remote reqs=%llu (stalled %llu) | packets=%llu tx_bytes=%llu | "
                    "credit_stall_cycles=%llu queue_cycles=%llu | fabric_extra_lat_cycles=%llu | "
                    "fabric_makespan_cycle=%llu (shared clock cycle=%llu)\n",
                    (unsigned long long)g_fabric_backend->fabric_requests(),
                    (unsigned long long)g_fabric_backend->fabric_stalled(),
                    (unsigned long long)f.packets(), (unsigned long long)f.tx_bytes(),
                    (unsigned long long)f.credit_stall_cycles(), (unsigned long long)f.queue_cycles(),
                    (unsigned long long)g_fabric_backend->fabric_extra_lat_cycles(),
                    (unsigned long long)f.last_completion_cycle(),
                    (unsigned long long)(g_shared_clock ? g_shared_clock->now() : 0));
      }
    }
    if (!lockstep_out_path.empty() && !lockstep_kernels.empty()) {
      if (!write_lockstep_json(lockstep_out_path, c, last_lockstep, last_lockstep_ms, topo_fabric.get(), g_fabric_backend, l2_requested, have_mc_tel ? &last_mc_tel : nullptr))
        return 1;
      std::printf("Wrote lockstep report JSON to %s\n", lockstep_out_path.c_str());
    }
    if (!timeline_out_path.empty() && lockstep_kernels.empty()) {
      if (!write_timeline_json(timeline_out_path, c, cpu_s, last_timeline, g_fabric_backend, l2_requested))
        return 1;
      std::printf("Wrote hardware timeline JSON to %s\n", timeline_out_path.c_str());
    }
    have_cpu = true;
  }
  return have_cpu ? 0 : 1;
}

// ------------------------------------------------------------------ --server NDJSON daemon
namespace {

struct SrvJsonParser {
  const std::string& s;
  size_t i = 0;

  void skip_ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
  }

  static bool hex4(const std::string& str, size_t pos, uint32_t& out) {
    if (pos + 4 > str.size()) return false;
    uint32_t v = 0;
    for (size_t k = 0; k < 4; ++k) {
      const char ch = str[pos + k];
      uint32_t d = 0;
      if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
      else if (ch >= 'a' && ch <= 'f') d = (uint32_t)(ch - 'a' + 10);
      else if (ch >= 'A' && ch <= 'F') d = (uint32_t)(ch - 'A' + 10);
      else return false;
      v = (v << 4) | d;
    }
    out = v;
    return true;
  }

  static void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
      out.push_back((char)cp);
    } else if (cp <= 0x7FFu) {
      out.push_back((char)(0xC0u | (cp >> 6)));
      out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back((char)(0xE0u | (cp >> 12)));
      out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back((char)(0xF0u | (cp >> 18)));
      out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
  }

  bool parse_string(std::string& out, bool& has_nul, std::string& err) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') { err = "expected JSON string"; return false; }
    ++i;
    out.clear();
    has_nul = false;
    while (i < s.size()) {
      const unsigned char ch = (unsigned char)s[i++];
      if (ch == '"') return true;
      if (ch < 0x20u) { err = "unescaped control character in JSON string"; return false; }
      if (ch != '\\') {
        out.push_back((char)ch);
        continue;
      }
      if (i >= s.size()) { err = "unterminated escape in JSON string"; return false; }
      const char esc = s[i++];
      switch (esc) {
        case '"':  out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/':  out.push_back('/'); break;
        case 'b':  out.push_back('\b'); break;
        case 'f':  out.push_back('\f'); break;
        case 'n':  out.push_back('\n'); break;
        case 'r':  out.push_back('\r'); break;
        case 't':  out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!hex4(s, i, cp)) { err = "invalid \\uXXXX escape in JSON string"; return false; }
          i += 4;
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 6 > s.size() || s[i] != '\\' || s[i + 1] != 'u') {
              err = "missing low surrogate after high surrogate";
              return false;
            }
            uint32_t low = 0;
            if (!hex4(s, i + 2, low) || low < 0xDC00u || low > 0xDFFFu) {
              err = "invalid low surrogate in JSON string";
              return false;
            }
            i += 6;
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            err = "unexpected lone low surrogate in JSON string";
            return false;
          }
          if (cp == 0u) has_nul = true;
          append_utf8(cp, out);
          break;
        }
        default:
          err = "invalid escape sequence in JSON string";
          return false;
      }
    }
    err = "unterminated JSON string";
    return false;
  }

  bool parse_string_array(std::vector<std::string>& out, std::string& err) {
    skip_ws();
    if (i >= s.size() || s[i] != '[') { err = "expected JSON array for 'argv'"; return false; }
    ++i;
    out.clear();
    skip_ws();
    if (i < s.size() && s[i] == ']') { ++i; return true; }
    while (i < s.size()) {
      std::string elem;
      bool has_nul = false;
      if (!parse_string(elem, has_nul, err)) return false;
      if (has_nul) { err = "NUL byte is not allowed in 'argv' element"; return false; }
      out.push_back(std::move(elem));
      skip_ws();
      if (i >= s.size()) { err = "unterminated JSON array"; return false; }
      if (s[i] == ']') { ++i; return true; }
      if (s[i] != ',') { err = "expected ',' or ']' in 'argv' array"; return false; }
      ++i;
    }
    err = "unterminated JSON array";
    return false;
  }

  bool skip_value(std::string& err, int depth = 0) {
    if (depth > 32) { err = "JSON nesting too deep"; return false; }
    skip_ws();
    if (i >= s.size()) { err = "unexpected end of JSON"; return false; }
    const char ch = s[i];
    if (ch == '"') {
      std::string tmp;
      bool has_nul = false;
      return parse_string(tmp, has_nul, err);
    }
    if (ch == '[') {
      ++i;
      skip_ws();
      if (i < s.size() && s[i] == ']') { ++i; return true; }
      while (i < s.size()) {
        if (!skip_value(err, depth + 1)) return false;
        skip_ws();
        if (i >= s.size()) { err = "unterminated JSON array"; return false; }
        if (s[i] == ']') { ++i; return true; }
        if (s[i] != ',') { err = "expected ',' or ']'"; return false; }
        ++i;
      }
      err = "unterminated JSON array";
      return false;
    }
    if (ch == '{') {
      ++i;
      skip_ws();
      if (i < s.size() && s[i] == '}') { ++i; return true; }
      while (i < s.size()) {
        std::string k;
        bool has_nul = false;
        if (!parse_string(k, has_nul, err)) return false;
        skip_ws();
        if (i >= s.size() || s[i] != ':') { err = "expected ':'"; return false; }
        ++i;
        if (!skip_value(err, depth + 1)) return false;
        skip_ws();
        if (i >= s.size()) { err = "unterminated JSON object"; return false; }
        if (s[i] == '}') { ++i; return true; }
        if (s[i] != ',') { err = "expected ',' or '}'"; return false; }
        ++i;
      }
      err = "unterminated JSON object";
      return false;
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
      const char* start = s.c_str() + i;
      char* end = nullptr;
      (void)std::strtod(start, &end);
      if (end == start) { err = "invalid JSON number"; return false; }
      i = (size_t)(end - s.c_str());
      return true;
    }
    err = "unexpected token in JSON";
    return false;
  }
};

struct BatchItem {
  bool valid = false;
  std::vector<std::string> argv;
  std::string error;
};

static bool parse_batch_item(SrvJsonParser& p, BatchItem& item, std::string& syntax_err) {
  item = BatchItem{};
  p.skip_ws();
  if (p.i >= p.s.size()) { syntax_err = "unexpected end of JSON in 'batch'"; return false; }
  if (p.s[p.i] != '{') {
    if (!p.skip_value(syntax_err, 1)) return false;
    item.valid = false;
    item.error = "ERROR: batch item must be a JSON object with 'argv'\n";
    return true;
  }
  ++p.i;
  p.skip_ws();
  if (p.i < p.s.size() && p.s[p.i] == '}') {
    ++p.i;
    item.valid = false;
    item.error = "ERROR: batch item missing 'argv'\n";
    return true;
  }
  bool has_argv = false;
  bool argv_invalid = false;
  bool has_cmd = false;
  std::string item_err;
  while (p.i < p.s.size()) {
    std::string key;
    bool has_nul = false;
    if (!p.parse_string(key, has_nul, syntax_err)) return false;
    p.skip_ws();
    if (p.i >= p.s.size() || p.s[p.i] != ':') {
      syntax_err = "expected ':' after JSON key in batch item";
      return false;
    }
    ++p.i;
    p.skip_ws();
    if (key == "argv") {
      has_argv = true;
      if (p.i >= p.s.size()) { syntax_err = "unexpected end of JSON in 'argv'"; return false; }
      if (p.s[p.i] != '[') {
        if (!p.skip_value(syntax_err, 1)) return false;
        argv_invalid = true;
        if (item_err.empty()) item_err = "ERROR: batch item 'argv' must be an array of strings\n";
      } else {
        ++p.i;
        item.argv.clear();
        p.skip_ws();
        if (p.i < p.s.size() && p.s[p.i] == ']') {
          ++p.i;
        } else {
          while (true) {
            p.skip_ws();
            if (p.i >= p.s.size()) { syntax_err = "unterminated JSON array in batch item"; return false; }
            if (p.s[p.i] == '"') {
              std::string elem;
              bool elem_nul = false;
              if (!p.parse_string(elem, elem_nul, syntax_err)) return false;
              if (elem_nul) {
                argv_invalid = true;
                if (item_err.empty()) item_err = "ERROR: NUL byte is not allowed in 'argv' element\n";
              } else if (!argv_invalid) {
                item.argv.push_back(std::move(elem));
              }
            } else {
              if (!p.skip_value(syntax_err, 2)) return false;
              argv_invalid = true;
              if (item_err.empty()) item_err = "ERROR: batch item 'argv' elements must be strings\n";
            }
            p.skip_ws();
            if (p.i >= p.s.size()) { syntax_err = "unterminated JSON array in batch item"; return false; }
            if (p.s[p.i] == ']') { ++p.i; break; }
            if (p.s[p.i] != ',') { syntax_err = "expected ',' or ']' in batch item 'argv'"; return false; }
            ++p.i;
          }
        }
      }
    } else if (key == "cmd") {
      has_cmd = true;
      if (!p.skip_value(syntax_err, 1)) return false;
      if (item_err.empty()) item_err = "ERROR: 'cmd' is not allowed inside a batch item\n";
    } else {
      if (!p.skip_value(syntax_err, 1)) return false;
    }
    p.skip_ws();
    if (p.i >= p.s.size()) { syntax_err = "unterminated JSON object in batch item"; return false; }
    if (p.s[p.i] == '}') {
      ++p.i;
      break;
    }
    if (p.s[p.i] != ',') { syntax_err = "expected ',' or '}' in batch item"; return false; }
    ++p.i;
  }
  if (!has_argv) {
    item.valid = false;
    item.error = !item_err.empty() ? item_err : "ERROR: batch item missing 'argv'\n";
  } else if (has_cmd || argv_invalid) {
    item.valid = false;
    item.argv.clear();
    item.error = !item_err.empty() ? item_err : "ERROR: invalid batch item\n";
  } else {
    item.valid = true;
  }
  return true;
}

static bool parse_batch_array(SrvJsonParser& p, std::vector<BatchItem>& out, std::string& err) {
  p.skip_ws();
  if (p.i >= p.s.size() || p.s[p.i] != '[') { err = "expected JSON array for 'batch'"; return false; }
  ++p.i;
  out.clear();
  p.skip_ws();
  if (p.i < p.s.size() && p.s[p.i] == ']') { ++p.i; return true; }
  while (p.i < p.s.size()) {
    BatchItem item;
    if (!parse_batch_item(p, item, err)) return false;
    out.push_back(std::move(item));
    p.skip_ws();
    if (p.i >= p.s.size()) { err = "unterminated JSON array for 'batch'"; return false; }
    if (p.s[p.i] == ']') { ++p.i; return true; }
    if (p.s[p.i] != ',') { err = "expected ',' or ']' in 'batch' array"; return false; }
    ++p.i;
  }
  err = "unterminated JSON array for 'batch'";
  return false;
}

static bool parse_server_request(const std::string& line,
                                 bool& is_quit,
                                 bool& has_argv,
                                 std::vector<std::string>& argv_out,
                                 bool& has_batch,
                                 std::vector<BatchItem>& batch_out,
                                 std::string& err) {
  is_quit = false;
  has_argv = false;
  has_batch = false;
  argv_out.clear();
  batch_out.clear();
  SrvJsonParser p{line, 0};
  p.skip_ws();
  if (p.i >= line.size() || line[p.i] != '{') {
    err = "request line must be a JSON object";
    return false;
  }
  ++p.i;
  p.skip_ws();
  if (p.i < line.size() && line[p.i] == '}') {
    err = "request object missing 'argv', 'batch', or 'cmd'";
    return false;
  }
  while (p.i < line.size()) {
    std::string key;
    bool has_nul = false;
    if (!p.parse_string(key, has_nul, err)) return false;
    p.skip_ws();
    if (p.i >= line.size() || line[p.i] != ':') {
      err = "expected ':' after JSON key";
      return false;
    }
    ++p.i;
    if (key == "argv") {
      if (!p.parse_string_array(argv_out, err)) return false;
      has_argv = true;
    } else if (key == "batch") {
      if (!parse_batch_array(p, batch_out, err)) return false;
      has_batch = true;
    } else if (key == "cmd") {
      std::string cmd;
      bool cmd_nul = false;
      if (!p.parse_string(cmd, cmd_nul, err)) return false;
      if (cmd == "quit") is_quit = true;
      else { err = "unknown cmd '" + cmd + "' (expected 'quit')"; return false; }
    } else {
      if (!p.skip_value(err)) return false;
    }
    p.skip_ws();
    if (p.i >= line.size()) { err = "unterminated JSON object"; return false; }
    if (line[p.i] == '}') {
      ++p.i;
      p.skip_ws();
      if (p.i != line.size()) { err = "trailing characters after JSON object"; return false; }
      if (has_batch && (has_argv || is_quit)) {
        err = "cannot combine 'batch' with 'argv' or 'cmd'";
        return false;
      }
      if (!is_quit && !has_argv && !has_batch) {
        err = "request object missing 'argv', 'batch', or 'cmd'";
        return false;
      }
      return true;
    }
    if (line[p.i] != ',') { err = "expected ',' or '}' in JSON object"; return false; }
    ++p.i;
  }
  err = "unterminated JSON object";
  return false;
}

static bool write_all_fd(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n > 0) {
      off += (size_t)n;
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

static void append_server_result_json(std::string& dst, int rc, const std::string& out_s, const std::string& err_s) {
  dst += "{\"rc\":";
  dst += std::to_string(rc);
  dst += ",\"stdout\":\"";
  dst += json_escape(out_s);
  dst += "\",\"stderr\":\"";
  dst += json_escape(err_s);
  dst += "\"}";
}

static void send_server_response(int orig_out_fd, int rc, const std::string& out_s, const std::string& err_s) {
  std::string resp;
  resp.reserve(out_s.size() + err_s.size() + 64);
  append_server_result_json(resp, rc, out_s, err_s);
  resp.push_back('\n');
  (void)write_all_fd(orig_out_fd, resp.data(), resp.size());
}

static std::string read_all_tmpfile(FILE* f) {
  std::string res;
  if (!f) return res;
  std::fflush(f);
  if (std::fseek(f, 0, SEEK_END) == 0) {
    const long sz = std::ftell(f);
    if (sz > 0) res.reserve((size_t)sz);
  }
  std::fseek(f, 0, SEEK_SET);
  char buf[16384];
  while (true) {
    const size_t n = std::fread(buf, 1, sizeof(buf), f);
    if (n > 0) res.append(buf, n);
    if (n < sizeof(buf)) break;
  }
  return res;
}

struct ServerItemGuard {
  int orig_out;
  int orig_err;
#ifdef _OPENMP
  int default_omp_threads;
#endif
  FILE* cap_out = nullptr;
  FILE* cap_err = nullptr;
  bool redirected = false;
  CliGlobalGuard cli_guard;

  ServerItemGuard(int out_fd, int err_fd, int omp_threads)
      : orig_out(out_fd), orig_err(err_fd)
#ifdef _OPENMP
        , default_omp_threads(omp_threads)
#endif
  {
#ifndef _OPENMP
    (void)omp_threads;
#else
    if (default_omp_threads > 0) omp_set_num_threads(default_omp_threads);
#endif
  }

  bool open_and_redirect() {
    cap_out = std::tmpfile();
    cap_err = std::tmpfile();
    if (!cap_out || !cap_err) return false;
    std::cout.flush();
    std::cerr.flush();
    std::fflush(stdout);
    std::fflush(stderr);
    std::clearerr(stdout);
    std::clearerr(stderr);
    const int rc1 = ::dup2(::fileno(cap_out), STDOUT_FILENO);
    const int rc2 = ::dup2(::fileno(cap_err), STDERR_FILENO);
    redirected = (rc1 >= 0 && rc2 >= 0);
    if (!redirected) {
      if (rc1 >= 0) (void)::dup2(orig_out, STDOUT_FILENO);
      if (rc2 >= 0) (void)::dup2(orig_err, STDERR_FILENO);
    }
    return redirected;
  }

  void restore() {
    if (!redirected) return;
    std::cout.flush();
    std::cerr.flush();
    std::fflush(stdout);
    std::fflush(stderr);
    (void)::dup2(orig_out, STDOUT_FILENO);
    (void)::dup2(orig_err, STDERR_FILENO);
    std::clearerr(stdout);
    std::clearerr(stderr);
    redirected = false;
  }

  ~ServerItemGuard() {
    restore();
    if (cap_out) std::fclose(cap_out);
    if (cap_err) std::fclose(cap_err);
#ifdef _OPENMP
    if (default_omp_threads > 0) omp_set_num_threads(default_omp_threads);
#endif
  }
};

static void exec_server_item(const std::string& prog_name,
                             int orig_out,
                             int orig_err,
                             int default_omp_threads,
                             const std::vector<std::string>& req_args,
                             int& rc_out,
                             std::string& out_s,
                             std::string& err_s) {
  out_s.clear();
  err_s.clear();
  for (const auto& a : req_args) {
    if (a == "--server") {
      rc_out = 2;
      err_s = "ERROR: --server is not allowed inside a server request\n";
      return;
    }
  }

  ServerItemGuard guard(orig_out, orig_err, default_omp_threads);
  if (!guard.open_and_redirect()) {
    rc_out = 2;
    err_s = (!guard.cap_out || !guard.cap_err)
                ? "ERROR: failed to create capture tmpfile\n"
                : "ERROR: failed to redirect stdout/stderr\n";
    return;
  }

  std::vector<std::string> full_args;
  full_args.reserve(req_args.size() + 1);
  full_args.push_back(prog_name);
  for (const auto& a : req_args) full_args.push_back(a);
  std::vector<char*> c_argv;
  c_argv.reserve(full_args.size() + 1);
  for (auto& a : full_args) c_argv.push_back(const_cast<char*>(a.c_str()));
  c_argv.push_back(nullptr);

  rc_out = run_cli((int)full_args.size(), c_argv.data());
  guard.restore();

  out_s = read_all_tmpfile(guard.cap_out);
  err_s = read_all_tmpfile(guard.cap_err);
}

static int run_server(const char* argv0) {
  const int orig_out = ::dup(STDOUT_FILENO);
  const int orig_err = ::dup(STDERR_FILENO);
  if (orig_out < 0 || orig_err < 0) {
    std::fprintf(stderr, "ERROR: --server failed to duplicate stdout/stderr fds\n");
    if (orig_out >= 0) ::close(orig_out);
    if (orig_err >= 0) ::close(orig_err);
    return 1;
  }
#ifdef _OPENMP
  const int default_omp_threads = omp_get_max_threads();
#else
  const int default_omp_threads = 0;
#endif
  const std::string prog_name = (argv0 && argv0[0]) ? argv0 : "heterosim_cpu";
  char* line_buf = nullptr;
  size_t line_cap = 0;

  while (true) {
    const ssize_t nread = ::getline(&line_buf, &line_cap, stdin);
    if (nread < 0) break;  // EOF exits cleanly with rc 0
    std::string line(line_buf, (size_t)nread);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' ||
                             line.back() == ' ' || line.back() == '\t')) {
      line.pop_back();
    }
    if (line.empty()) continue;

    bool is_quit = false;
    bool has_argv = false;
    bool has_batch = false;
    std::vector<std::string> req_args;
    std::vector<BatchItem> batch_items;
    std::string perr;
    if (!parse_server_request(line, is_quit, has_argv, req_args, has_batch, batch_items, perr)) {
      send_server_response(orig_out, 2, "", "ERROR: invalid request JSON: " + perr + "\n");
      continue;
    }
    if (is_quit) break;

    if (has_batch) {
      std::string resp;
      resp.reserve(batch_items.size() * 256 + 32);
      resp += "{\"results\":[";
      for (size_t idx = 0; idx < batch_items.size(); ++idx) {
        if (idx > 0) resp.push_back(',');
        int rc = 2;
        std::string out_s;
        std::string err_s;
        if (!batch_items[idx].valid) {
          err_s = batch_items[idx].error;
        } else {
          exec_server_item(prog_name, orig_out, orig_err, default_omp_threads,
                           batch_items[idx].argv, rc, out_s, err_s);
        }
        append_server_result_json(resp, rc, out_s, err_s);
      }
      resp += "]}\n";
      (void)write_all_fd(orig_out, resp.data(), resp.size());
      continue;
    }

    int rc = 2;
    std::string out_s;
    std::string err_s;
    exec_server_item(prog_name, orig_out, orig_err, default_omp_threads,
                     req_args, rc, out_s, err_s);
    send_server_response(orig_out, rc, out_s, err_s);
  }

  std::free(line_buf);
  ::close(orig_out);
  ::close(orig_err);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--server") == 0) {
    return run_server(argv[0]);
  }
  return run_cli(argc, argv);
}
