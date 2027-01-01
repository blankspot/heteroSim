// hsim_backend.h — Data-plane backend interface and CPU reference implementation.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "hsim_fabric.h"
#include "hsim_model.h"

namespace hsim {

struct IMemBackend {
  virtual ~IMemBackend() {}
  virtual const char* name() const = 0;
  virtual void advance(const std::vector<MemReq>& new_reqs, uint32_t boundary,
                       std::vector<Done>& done) = 0;
  virtual size_t pending() const = 0;
  virtual void reset_clocks_preserve_tags(uint64_t prev_end_cycle = 0ull) = 0;
  // P2: attach atomic metadata (op / dtype / scope / Infinity-Fabric atomic-unit eligibility) to a
  // remote atomic request so the fabric can model IF atomic RMW serialization.
  virtual void annotate_atomic(uint64_t gseq, uint8_t op, uint8_t dtype, uint8_t scope, bool if_unit) {
    (void)gseq; (void)op; (void)dtype; (void)scope; (void)if_unit;
  }
  // P3-A: submit an offload-engine (SDMA) transfer to the fabric; returns the completion cycle
  // (0 = no fabric attached).
  virtual uint64_t fabric_submit(uint64_t now, int src, int dst, uint64_t bytes, int vc = 0) {
    (void)now; (void)src; (void)dst; (void)bytes; (void)vc;
    return 0;
  }
  // Explicit agent/system release fence: flush all dirty L2 lines belonging to `xcd`.
  virtual uint32_t flush_xcd_l2_dirty(int xcd, uint32_t now_t, uint32_t& flushed_lines) {
    (void)xcd;
    flushed_lines = 0;
    return now_t;
  }
  // Optional per-GPU fabric counter snapshot (implemented by FabricFeedbackBackend).
  virtual const std::vector<GpuFabricCounters>* gpu_fabric_counters() const { return nullptr; }
  // Reset per-kernel IO time window for `gpu` without clearing cumulative tx_bytes/queue_cycles.
  virtual void reset_gpu_io_window(int /*gpu*/) {}
  // Per-mem_class contention telemetry (L2/MALL hits & cross-class eviction matrices, HBM rw turns, SDF Ring queueing).
  virtual const MemClassTelemetry* mem_class_telemetry() const { return nullptr; }
};

struct StateSizes {
  size_t l2, ic, banks, hbm_ch, link, l2ch, icch;
  explicit StateSizes(const Config& c) {
    l2 = (size_t)c.n_xcd() * c.l2_sets * c.l2_ways;
    l2ch = (size_t)c.n_xcd() * (c.l2_channels > 0 ? c.l2_channels : 1);
    icch = (size_t)c.sim_gpus() * c.hbm_channels;
    ic = (size_t)c.sim_gpus() * c.hbm_channels * c.ic_sets * c.ic_ways;
    banks = (size_t)c.sim_gpus() * c.hbm_channels * c.hbm_banks;
    hbm_ch = (size_t)c.sim_gpus() * c.hbm_channels;
    link = (size_t)c.num_gpu * c.num_gpu;
  }
};

HSIM_HD inline MemReq make_wb_req(const Config& c, const MemReq& src, uint64_t wb_addr, uint32_t wb_time,
                                  uint8_t wb_mc = MC_ACT) {
  MemReq wb;
  wb.addr = wb_addr;
  wb.gseq = (1ull << 63) | src.gseq;
  wb.dep = NO_TAG;
  wb.t = wb_time;
  wb.ctx_id = NO_CTX;
  wb.cu = src.cu;
  wb.kind = REQ_WB;
  wb.level = 0;
  wb.wb = 0;
  wb.flags = MEM_NONE;
  wb.vc_class = pack_vc_mclass(1u, wb_mc);
  wb.domain = DOM_LOCAL;
  const bool rem = is_remote(c, wb);
  const uint32_t ch = hbm_channel_req(c, wb, fold_line(c, wb.addr));
  wb.iod_rem = (!rem && is_cross_iod(c, wb, ch)) ? (uint8_t)iod_hops_req(c, wb, ch) : 0u;
  wb.stage = (c.noc_flit_en && !rem && wb.iod_rem > 0u) ? ST_NOC : ST_IC;
  return wb;
}

class CpuBackend : public IMemBackend {
 public:
  explicit CpuBackend(const Config& c) : c_(c) {
    StateSizes z(c);
    l2_.assign(z.l2, CacheLine{NO_TAG, 0, 0});
    ic_.assign(z.ic, CacheLine{NO_TAG, 0, 0});
    l2_mclass_.assign(z.l2, 0u);
    ic_mclass_.assign(z.ic, 0u);
    banks_.assign(z.banks, BankState{NO_TAG, 0, 0, 0, 0, 0});
    hbm_ch_.assign(z.hbm_ch, HbmChanState{});
    link_.assign(z.link, 0u);
    l2ch_.assign(z.l2ch, 0u);
    icch_.assign(z.icch, 0u);
    l2dep_.assign(z.l2, NO_TAG);
    XgmiLinkState zlink{};
    xgmi_req_.assign(z.link, zlink);
    xgmi_rsp_.assign(z.link, zlink);
    noc_ring_.assign((size_t)c.sim_gpus() * 128u, 0u);
    if (c.cycle_mode || c.noc_flit_en) ic_sharers_.assign(z.ic, 0ull);
#ifdef _OPENMP
    tls_mc_.resize((size_t)std::max(1, omp_get_max_threads()));
#else
    tls_mc_.resize(1);
#endif
    mc_tel_.reset();
  }
  size_t pending() const override { return pool_.size(); }
  const char* name() const override { return "cpu-reference"; }
  const MemClassTelemetry* mem_class_telemetry() const override { return &mc_tel_; }
  void reset_clocks_preserve_tags(uint64_t /*prev_end_cycle*/ = 0ull) override {
    for (auto& ln : l2_) { ln.ready = 0u; ln.last_use &= DIRTY_BIT; }
    for (auto& ln : ic_) { ln.ready = 0u; ln.last_use &= DIRTY_BIT; }
    for (auto& bk : banks_) { bk.free_at = 0u; bk.last = 0u; bk.last_wr = 0u; bk.act_t = 0u; bk.hit_streak = 0u; }
    std::fill(hbm_ch_.begin(), hbm_ch_.end(), HbmChanState{});
    std::fill(link_.begin(), link_.end(), 0u);
    std::fill(l2ch_.begin(), l2ch_.end(), 0u);
    std::fill(icch_.begin(), icch_.end(), 0u);
    std::fill(l2dep_.begin(), l2dep_.end(), NO_TAG);
    XgmiLinkState zlink{};
    std::fill(xgmi_req_.begin(), xgmi_req_.end(), zlink);
    std::fill(xgmi_rsp_.begin(), xgmi_rsp_.end(), zlink);
    std::fill(noc_ring_.begin(), noc_ring_.end(), 0u);
    mc_tel_.reset();
    for (auto& tm : tls_mc_) tm.reset();
    pool_.clear();
#ifdef HSIM_CHECK_ORDER
    for (int s = 0; s < kNumStages; ++s) std::fill(last_t_[s].begin(), last_t_[s].end(), 0u);
#endif
  }

  uint32_t flush_xcd_l2_dirty(int xcd, uint32_t now_t, uint32_t& flushed_lines) override {
    flushed_lines = 0;
    if (xcd < 0 || xcd >= c_.n_xcd()) return now_t;
    const size_t per_xcd = (size_t)c_.l2_sets * (size_t)c_.l2_ways;
    const size_t start = (size_t)xcd * per_xcd;
    const size_t end = std::min(l2_.size(), start + per_xcd);
    const uint32_t base_cu = (uint32_t)xcd * (uint32_t)c_.cu_per_xcd;
    const uint32_t ch = (uint32_t)std::max(1, c_.l2_channels);
    const uint32_t wb_cyc = (uint32_t)std::max(1, c_.l2_wb_cycles);
    for (size_t i = start; i < end; ++i) {
      CacheLine& ln = l2_[i];
      if (ln.tag == NO_TAG || (ln.last_use & DIRTY_BIT) == 0u) continue;
      ln.last_use &= ~DIRTY_BIT;
      if (c_.l2_wb_ic && !c_.zero_io_limit) {
        MemReq dummy{};
        dummy.cu = (uint16_t)base_cu;
        dummy.gseq = (1ull << 62) | (uint64_t)i;
        const uint64_t vaddr = ln.tag * (uint64_t)c_.line_bytes;
        const uint32_t wb_t = now_t + (uint32_t)c_.l2_lat + (flushed_lines * wb_cyc) / ch;
        pool_.push_back(make_wb_req(c_, dummy, vaddr, wb_t));
      }
      ++flushed_lines;
    }
    if (flushed_lines == 0 || c_.zero_io_limit) return now_t;
    const uint32_t drain_cyc = (flushed_lines * wb_cyc + ch - 1u) / ch;
    return now_t + (uint32_t)c_.l2_lat + drain_cyc + (uint32_t)c_.fabric_lat + (uint32_t)c_.ic_lat;
  }

  void advance(const std::vector<MemReq>& nr, uint32_t B, std::vector<Done>& done) override {
    done.clear();
    pool_.insert(pool_.end(), nr.begin(), nr.end());
    if (c_.l2_wb_ic && wb_addr_.size() < pool_.size()) {
      wb_addr_.resize(pool_.size(), NO_TAG);
      wb_time_.resize(pool_.size(), 0u);
      wb_mclass_.resize(pool_.size(), 0u);
    }
    DevState d{l2_.data(), ic_.data(), banks_.data(), hbm_ch_.data(), link_.data(),
               l2ch_.data(), icch_.data(), l2dep_.data(),
               c_.l2_wb_ic ? wb_addr_.data() : nullptr,
               c_.l2_wb_ic ? wb_time_.data() : nullptr,
               xgmi_req_.data(), xgmi_rsp_.data(),
               c_.noc_flit_en ? noc_ring_.data() : nullptr,
               !ic_sharers_.empty() ? ic_sharers_.data() : nullptr,
               l2_mclass_.data(), ic_mclass_.data(),
               c_.l2_wb_ic ? wb_mclass_.data() : nullptr,
               &mc_tel_};
    // Single-pass stage bucketing avoids O(kNumStages * pool.size()) scans
    for (int s = 0; s < kNumStages; ++s) buckets_[s].clear();
    for (size_t i = 0; i < pool_.size(); ++i) {
      const uint8_t st = pool_[i].stage;
      if (st < kNumStages) buckets_[st].push_back((uint32_t)i);
    }
    const bool combined_xgmi = (c_.xgmi_en && c_.xgmi_prop_lat >= c_.eff_window());
    for (int s = 0; s < kNumStages; ++s) {
      if (combined_xgmi && s == ST_XGMI_REQ) continue;
      const uint32_t H = (combined_xgmi && s == ST_LINK) ? stage_horizon(c_, ST_XGMI_REQ, B) : stage_horizon(c_, s, B);
      const size_t n_in = (combined_xgmi && s == ST_LINK)
                              ? (buckets_[ST_XGMI_REQ].size() + buckets_[ST_LINK].size())
                              : buckets_[s].size();
      if (n_in > 0) {
        // ---- Level 1: bucket by stage_unit() (O(N + U) prefix-sum; std::sort fallback for wide sparse unit IDs)
        kv_.clear();
        kv_.reserve(n_in);
        uint32_t min_unit = INF32, max_unit = 0;
        if (combined_xgmi && s == ST_LINK) {
          for (uint32_t id : buckets_[ST_XGMI_REQ]) {
            const uint32_t u = stage_unit(c_, ST_XGMI_REQ, pool_[id]);
            if (u < min_unit) min_unit = u;
            if (u > max_unit) max_unit = u;
            kv_.push_back({((uint64_t)u << 32) | pool_[id].t, id});
          }
          for (uint32_t id : buckets_[ST_LINK]) {
            const uint32_t u = stage_unit(c_, ST_LINK, pool_[id]);
            if (u < min_unit) min_unit = u;
            if (u > max_unit) max_unit = u;
            kv_.push_back({((uint64_t)u << 32) | pool_[id].t, id});
          }
        } else {
          for (uint32_t id : buckets_[s]) {
            const uint32_t u = stage_unit(c_, s, pool_[id]);
            if (u < min_unit) min_unit = u;
            if (u > max_unit) max_unit = u;
            kv_.push_back({((uint64_t)u << 32) | pool_[id].t, id});
          }
        }

        const uint64_t u_span = (min_unit <= max_unit) ? ((uint64_t)max_unit - (uint64_t)min_unit + 1ull) : 0ull;
        const bool use_l1_bucket = (n_in >= 32 && u_span > 0ull && u_span <= 65536ull);
        if (use_l1_bucket) {
          unit_cnt_.assign((size_t)u_span + 1u, 0u);
          for (size_t i = 0; i < n_in; ++i) {
            const uint32_t u = (uint32_t)(kv_[i].first >> 32) - min_unit;
            ++unit_cnt_[u + 1u];
          }
          for (size_t u = 1; u <= (size_t)u_span; ++u) unit_cnt_[u] += unit_cnt_[u - 1];
          kv_tmp_.resize(n_in);
          unit_pos_.assign(unit_cnt_.begin(), unit_cnt_.end());
          for (size_t i = 0; i < n_in; ++i) {
            const uint32_t u = (uint32_t)(kv_[i].first >> 32) - min_unit;
            kv_tmp_[unit_pos_[u]++] = kv_[i];
          }
          kv_.swap(kv_tmp_);
        } else {
          std::sort(kv_.begin(), kv_.end(),
                    [](const std::pair<uint64_t, uint32_t>& a, const std::pair<uint64_t, uint32_t>& b) {
                      return a.first != b.first ? (a.first < b.first) : (a.second < b.second);
                    });
        }

        // ---- Level 2: sort within each unit bucket by (t, pool_idx) + build unit/group descriptors
        idx_.resize(n_in);
        unit_ranges_.clear();
        group_ranges_.clear();
        const int m = (int)n_in;
        uint32_t total_stage_reqs = 0;
        const uint32_t l2_per_xcd = (uint32_t)(c_.l2_channels ? c_.l2_channels : std::max(1, c_.l2_sets));
        const uint32_t ic_per_slice = (uint32_t)(c_.ic_ch_cycles ? 1 : std::max(1, c_.ic_sets));
        const bool l2_group_by_ch = (s == ST_L2 && c_.l2_channels > 0 && c_.n_xcd() == 1);

        auto owner_group = [&](uint32_t unit) -> uint32_t {
          if (s == ST_L2) return l2_group_by_ch ? unit : (unit / l2_per_xcd);
          if (s == ST_IC) return unit / ic_per_slice;
          return unit;  // ST_HBM=(gpu,ch), ST_NOC/ST_NOC_RSP=gpu, ST_XGMI_REQ/ST_LINK=directed link
        };

        for (int b = 0; b < m;) {
          const uint32_t unit = (uint32_t)(kv_[b].first >> 32);
          int e = b + 1;
          while (e < m && (uint32_t)(kv_[e].first >> 32) == unit) ++e;

          if (use_l1_bucket && (e - b) > 1) {
            uint32_t tmin = INF32, tmax = 0;
            bool sorted_ti = true;
            uint32_t prev_t = (uint32_t)(kv_[b].first & 0xFFFFFFFFull);
            uint32_t prev_id = kv_[b].second;
            tmin = tmax = prev_t;
            for (int k = b + 1; k < e; ++k) {
              const uint32_t kt = (uint32_t)(kv_[k].first & 0xFFFFFFFFull);
              const uint32_t kid = kv_[k].second;
              if (kt < tmin) tmin = kt;
              if (kt > tmax) tmax = kt;
              if (kt < prev_t || (kt == prev_t && kid < prev_id)) sorted_ti = false;
              prev_t = kt;
              prev_id = kid;
            }
            if (!sorted_ti) {
              const int ulen = e - b;
              const uint64_t t_span = (uint64_t)tmax - (uint64_t)tmin + 1ull;
              if (ulen >= 32 && t_span <= 8192ull) {
                t_cnt_.assign((size_t)t_span + 1u, 0u);
                for (int k = b; k < e; ++k) {
                  const uint32_t dt = (uint32_t)(kv_[k].first & 0xFFFFFFFFull) - tmin;
                  ++t_cnt_[dt + 1u];
                }
                for (size_t ti = 1; ti <= (size_t)t_span; ++ti) t_cnt_[ti] += t_cnt_[ti - 1];
                kv_tmp_.resize((size_t)ulen);
                t_pos_.assign(t_cnt_.begin(), t_cnt_.end());
                for (int k = b; k < e; ++k) {
                  const uint32_t dt = (uint32_t)(kv_[k].first & 0xFFFFFFFFull) - tmin;
                  kv_tmp_[t_pos_[dt]++] = kv_[k];
                }
                // Preserve exact ascending pool_idx order within equal-timestamp ties
                for (size_t ti = 0; ti < (size_t)t_span; ++ti) {
                  const uint32_t sb = t_cnt_[ti];
                  const uint32_t se = t_cnt_[ti + 1];
                  if (se - sb > 1u) {
                    bool id_sorted = true;
                    for (uint32_t j = sb + 1u; j < se; ++j) {
                      if (kv_tmp_[j].second < kv_tmp_[j - 1u].second) { id_sorted = false; break; }
                    }
                    if (!id_sorted) {
                      std::sort(kv_tmp_.begin() + (long)sb, kv_tmp_.begin() + (long)se,
                                [](const std::pair<uint64_t, uint32_t>& a, const std::pair<uint64_t, uint32_t>& b) {
                                  return a.second < b.second;
                                });
                    }
                  }
                }
                for (int j = 0; j < ulen; ++j) kv_[b + j] = kv_tmp_[(size_t)j];
              } else {
                std::sort(kv_.begin() + b, kv_.begin() + e,
                          [](const std::pair<uint64_t, uint32_t>& a, const std::pair<uint64_t, uint32_t>& b) {
                            return a.first != b.first ? (a.first < b.first) : (a.second < b.second);
                          });
              }
            }
          }

          int ke = b;
          while (ke < e && (uint32_t)(kv_[ke].first & 0xFFFFFFFFull) < H) {
            idx_[ke] = kv_[ke].second;
            ++ke;
          }
          if (ke > b) {
            const uint32_t grp = owner_group(unit);
            const int ui = (int)unit_ranges_.size();
            unit_ranges_.push_back(UnitRange{unit, b, ke, (uint32_t)(kv_[b].first & 0xFFFFFFFFull)});
            total_stage_reqs += (uint32_t)(ke - b);
            if (group_ranges_.empty() || group_ranges_.back().group != grp) {
              group_ranges_.push_back(GroupRange{grp, ui, ui + 1});
            } else {
              group_ranges_.back().u_end = ui + 1;
            }
          }
          b = e;
        }

#ifdef HSIM_CHECK_ORDER
        for (const UnitRange& ur : unit_ranges_) {
          if (last_t_[s].size() <= ur.unit) last_t_[s].resize(ur.unit + 1u, 0u);
          if (ur.first_t < last_t_[s][ur.unit]) {
            std::fprintf(stderr, "ORDER VIOLATION stage=%d unit=%u: %u < %u (H=%u)\n",
                         s, ur.unit, ur.first_t, last_t_[s][ur.unit], H);
            std::exit(4);
          }
        }
#endif

        // ---- Lock-free OpenMP parallel execution over strictly disjoint hardware ownership groups
        const int num_active_groups = (int)group_ranges_.size();
        const bool run_par = (num_active_groups >= 2 && total_stage_reqs >= 64u && !c_.backend_serial);
        if (run_par) {
#ifdef _OPENMP
          const int max_t = std::max(1, omp_get_max_threads());
          if ((int)tls_mc_.size() < max_t) tls_mc_.resize((size_t)max_t);
          for (int ti = 0; ti < max_t; ++ti) tls_mc_[(size_t)ti].reset();
#pragma omp parallel for schedule(dynamic, 1)
#else
          tls_mc_[0].reset();
#endif
          for (int g = 0; g < num_active_groups; ++g) {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            DevState d_tls = d;
            d_tls.mc_tel = &tls_mc_[(size_t)tid];
            const GroupRange& gr = group_ranges_[g];
            for (int ui = gr.u_beg; ui < gr.u_end; ++ui) {
              const UnitRange& ur = unit_ranges_[ui];
              stage_segment(c_, s, d_tls, pool_.data(), idx_.data(), ur.b, ur.ke, H);
            }
          }
          for (const auto& tm : tls_mc_) mc_tel_.merge(tm);
        } else {
          for (const UnitRange& ur : unit_ranges_) {
            stage_segment(c_, s, d, pool_.data(), idx_.data(), ur.b, ur.ke, H);
          }
        }

        // ---- Deterministic post-barrier transitions in exact ascending original bucket order
        for (const UnitRange& ur : unit_ranges_) {
          for (int k = ur.b; k < ur.ke; ++k) {
            const uint32_t id = idx_[k];
            const uint8_t ns = pool_[id].stage;
            if (ns > (uint8_t)s && ns < kNumStages) buckets_[ns].push_back(id);
          }
#ifdef HSIM_CHECK_ORDER
          uint32_t adv = last_t_[s][ur.unit];
          for (int k = ur.b; k < ur.ke; ++k) {
            if (pool_[idx_[k]].stage != s) {
              const uint32_t kt = (uint32_t)(kv_[k].first & 0xFFFFFFFFull);
              if (kt > adv) adv = kt;
            } else {
              break;  // stop at first deferred FR-FCFS item
            }
          }
          last_t_[s][ur.unit] = adv;
#endif
        }
      }
      // After ST_L2, spawn real non-blocking REQ_WB requests for dirty L2 evictions
      // buckets_[ST_L2] is in ascending pool index order; reset touched wb_addr_ entries in-place
      if (s == ST_L2 && c_.l2_wb_ic) {
        for (uint32_t id : buckets_[ST_L2]) {
          if (wb_addr_[id] != NO_TAG) {
            const uint64_t wa = wb_addr_[id];
            const uint32_t wt = wb_time_[id];
            const uint8_t wmc = (id < wb_mclass_.size()) ? wb_mclass_[id] : 0u;
            wb_addr_[id] = NO_TAG;
            wb_time_[id] = 0u;
            if (id < wb_mclass_.size()) wb_mclass_[id] = 0u;
            const uint32_t new_id = (uint32_t)pool_.size();
            pool_.push_back(make_wb_req(c_, pool_[id], wa, wt, wmc));
            const uint8_t ws = pool_.back().stage;
            if (ws < kNumStages) buckets_[ws].push_back(new_id);
          }
        }
        // Guard against any later stage accessing wb_addr/wb_time after pool_ may have grown
        d.wb_addr = nullptr;
        d.wb_time = nullptr;
        d.wb_mclass = nullptr;
      }
    }
    if (c_.l2_mshr) {
      prim_.clear();
      for (const MemReq& r : pool_)
        if (is_l2_primary(r)) { l2_fill_update(c_, d, r); prim_.push_back({r.gseq, r.t}); }
      if (!prim_.empty()) {
        std::sort(prim_.begin(), prim_.end());
        for (MemReq& r : pool_) {
          if (r.stage != ST_JOIN) continue;
          auto it = std::lower_bound(prim_.begin(), prim_.end(), std::make_pair(r.dep, 0u));
          if (it != prim_.end() && it->first == r.dep) join_resolve(c_, r, it->second);
        }
      }
    }
    keep_.clear();
    keep_.reserve(pool_.size());
    for (const MemReq& r : pool_) {
      if (r.stage == ST_DONE)
        done.push_back(Done{r.gseq, r.t, r.ctx_id, r.level, (uint8_t)is_remote(c_, r), r.wb, r.iod_rem, r.arrive_t});
      else
        keep_.push_back(r);
    }
    pool_.swap(keep_);
  }

 private:
  Config c_;
  std::vector<CacheLine> l2_, ic_;
  std::vector<BankState> banks_;
  std::vector<HbmChanState> hbm_ch_;
  std::vector<uint32_t> link_, l2ch_, icch_;
  std::vector<XgmiLinkState> xgmi_req_, xgmi_rsp_;
  std::vector<uint32_t> noc_ring_;
  std::vector<uint64_t> ic_sharers_;
  std::vector<uint64_t> l2dep_;
  std::vector<uint64_t> wb_addr_;
  std::vector<uint32_t> wb_time_;
  std::vector<uint8_t> l2_mclass_, ic_mclass_, wb_mclass_;
  MemClassTelemetry mc_tel_;
  std::vector<MemClassTelemetry> tls_mc_;
  std::vector<MemReq> pool_, keep_;
  std::vector<uint32_t> buckets_[kNumStages];
  struct UnitRange { uint32_t unit; int b; int ke; uint32_t first_t; };
  struct GroupRange { uint32_t group; int u_beg; int u_end; };
  std::vector<std::pair<uint64_t, uint32_t>> kv_, kv_tmp_, prim_;
  std::vector<uint32_t> idx_, unit_cnt_, unit_pos_, t_cnt_, t_pos_;
  std::vector<UnitRange> unit_ranges_;
  std::vector<GroupRange> group_ranges_;
#ifdef HSIM_CHECK_ORDER
  std::vector<uint32_t> last_t_[kNumStages];
#endif
};

// ---------------------------------------------------------------------------
// Shared cycle clock + cycle-exact packet/credit fabric feedback
//
// `SharedCycleClock` is the single cycle-domain clock shared by the kernel
// issue/scoreboard model (`Sim`) and the memory data-plane backend.  Requests for
// remote GPUs can additionally be routed through `CycleFabric` (packetized
// store-and-forward with credit flow control in integer cycles); the resulting
// packet/credit completion cycle is fed back into the kernel memory scoreboard by
// extending `Done::t` (so dependent waves stall until the fabric delivers data).
// ---------------------------------------------------------------------------
struct SharedCycleClock {
  uint64_t cycle = 0;
  double freq_ghz = 2.1;
  uint64_t now() const { return cycle; }
  void advance_to(uint64_t c) { if (c > cycle) cycle = c; }
  void advance_by(uint64_t d) { cycle += d; }
  double cycles_to_us(uint64_t c) const { return freq_ghz > 0.0 ? (double)c / (freq_ghz * 1000.0) : 0.0; }
  uint64_t us_to_cycles(double us) const {
    if (freq_ghz <= 0.0 || us <= 0.0) return 0;
    return (uint64_t)std::llround(us * freq_ghz * 1000.0);
  }
};

struct CycleFabricConfig {
  double bw_gbps = 5.0;
  double latency_us = 1.2;
  long long credit_bytes = 1048576;
  int mtu_bytes = 4096;
};

class CycleFabric {
 public:
  CycleFabric(const CycleFabricConfig& cfg, double freq_ghz) : cfg_(cfg), freq_(freq_ghz > 0.0 ? freq_ghz : 2.1) {
    bytes_per_cycle_ = std::max(1e-9, cfg_.bw_gbps / freq_);  // GB/s / GHz = B/cycle
    prop_cycles_ = (uint64_t)std::max<long long>(0, std::llround(cfg_.latency_us * freq_ * 1000.0));
  }
  void reset() {
    link_free_ = 0; last_completion_ = 0; last_completion_ever_ = 0;
    requests_ = 0; packets_ = 0; tx_bytes_ = 0; credit_stall_cycles_ = 0; queue_cycles_ = 0;
    last_reported_ = 0;
    credit_returns_.clear();
  }
  uint64_t submit(uint64_t now_cycle, uint64_t bytes) {
    if (bytes == 0) return now_cycle;
    requests_++;
    tx_bytes_ += bytes;
    const uint64_t mtu = (uint64_t)std::max(1, cfg_.mtu_bytes);
    const uint64_t pkt_count = (bytes + mtu - 1) / mtu;
    uint64_t remain = bytes;
    uint64_t last_done = now_cycle;
    for (uint64_t i = 0; i < pkt_count; ++i) {
      const uint64_t psz = std::min<uint64_t>(mtu, remain);
      remain -= psz;
      const uint64_t tx_cycles = (uint64_t)std::max(1.0, std::ceil((double)psz / bytes_per_cycle_));
      const uint64_t base_start = std::max(link_free_, now_cycle);
      uint64_t start = base_start;
      if (cfg_.credit_bytes > 0) {
        long long outst = 0;
        for (const auto& cr : credit_returns_) if (cr.first > start) outst += cr.second;
        if (outst > 0 && outst + (long long)psz > cfg_.credit_bytes) {
          long long need = outst + (long long)psz - cfg_.credit_bytes;
          long long freed = 0;
          uint64_t wait_until = start;
          for (const auto& cr : credit_returns_) {
            if (cr.first <= start) continue;
            freed += cr.second;
            if (cr.first > wait_until) wait_until = cr.first;
            if (freed >= need) break;
          }
          if (wait_until > start) {
            credit_stall_cycles_ += wait_until - start;
            start = wait_until;
          }
        }
      }
      if (start > base_start) queue_cycles_ += start - base_start;
      link_free_ = start + tx_cycles;
      const uint64_t done = link_free_ + prop_cycles_;
      if (done > last_done) last_done = done;
      if (cfg_.credit_bytes > 0) {
        const uint64_t credit_back = done + prop_cycles_;
        credit_returns_.push_back({credit_back, (long long)psz});
        // prune credits already returned before now_cycle
        while (!credit_returns_.empty() && credit_returns_.front().first <= now_cycle) credit_returns_.pop_front();
      }
    }
    packets_ += pkt_count;
    last_completion_ = last_done;
    if (last_done > last_completion_ever_) last_completion_ever_ = last_done;
    last_reported_ = last_done;
    return last_done;
  }
  uint64_t metadata() const { return last_reported_; }
  uint64_t requests() const { return requests_; }
  uint64_t packets() const { return packets_; }
  uint64_t tx_bytes() const { return tx_bytes_; }
  uint64_t credit_stall_cycles() const { return credit_stall_cycles_; }
  uint64_t queue_cycles() const { return queue_cycles_; }
  uint64_t last_completion_cycle() const { return last_completion_ever_; }

 private:
  CycleFabricConfig cfg_;
  double freq_ = 2.1, bytes_per_cycle_ = 1.0;
  uint64_t prop_cycles_ = 0;
  uint64_t link_free_ = 0, last_completion_ = 0, last_completion_ever_ = 0, last_reported_ = 0;
  uint64_t requests_ = 0, packets_ = 0, tx_bytes_ = 0, credit_stall_cycles_ = 0, queue_cycles_ = 0;
  std::deque<std::pair<uint64_t, long long>> credit_returns_;
};

class FabricFeedbackBackend : public IMemBackend {
 public:
  FabricFeedbackBackend(const Config& c, std::unique_ptr<IMemBackend> inner, SharedCycleClock* clock,
                        const CycleFabricConfig& fcfg)
      : c_(c), inner_(std::move(inner)), clock_(clock), fabric_(fcfg, c.freq_ghz) {
    req_info_.reserve(1024);
    atomic_meta_.reserve(64);
  }
  // Route remote requests through a SystemTopology-derived route table instead of the scalar
  // `CycleFabric` approximation (per (src_gpu, dst_gpu) xGMI / PCIe-NIC-Leaf-Spine path).
  void set_topology_fabric(TopologyFabric* topo) { topo_ = topo; }
  TopologyFabric* topology_fabric() const { return topo_; }
  const char* name() const override { return topo_ ? "cpu-reference+fabric-topology" : "cpu-reference+fabric-feedback"; }
  size_t pending() const override { return inner_ ? inner_->pending() : 0; }
  const MemClassTelemetry* mem_class_telemetry() const override {
    std::lock_guard<std::mutex> lk(mu_);
    merged_mc_tel_.reset();
    if (inner_) {
      if (const MemClassTelemetry* in_mc = inner_->mem_class_telemetry()) {
        merged_mc_tel_ = *in_mc;
      }
    }
    merged_mc_tel_.merge(fab_mc_tel_);
    return &merged_mc_tel_;
  }
  void reset_clocks_preserve_tags(uint64_t prev_end_cycle = 0ull) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (inner_) inner_->reset_clocks_preserve_tags(prev_end_cycle);
    fabric_.reset();
    if (topo_) topo_->reset();
    req_info_.clear();
    atomic_meta_.clear();
    fabric_requests_ = fabric_stalled_ = fabric_extra_lat_cycles_ = 0;
    nuna_cross_iod_reqs_ = nuna_local_iod_reqs_ = nuna_hop_cycles_ = nuna_iod_queue_cycles_ = 0;
    remote_lats_.clear();
    remote_lat_seen_ = 0;
    nuna_min_lat_ = UINT64_MAX;
    nuna_max_lat_ = 0;
    gpu_fab_.assign((size_t)std::max(1, c_.sim_gpus()), GpuFabricCounters{});
    if (prev_end_cycle > 0ull) {
      // Shift IOD port busy horizons relative to the new kernel clock (t=0) so back-to-back
      // persistent multi-grid kernels preserve real IOD port queueing continuity.
      for (uint64_t& t : iod_egress_free_) t = (t > prev_end_cycle) ? (t - prev_end_cycle) : 0ull;
      for (uint64_t& t : iod_ingress_free_) t = (t > prev_end_cycle) ? (t - prev_end_cycle) : 0ull;
    } else {
      std::fill(iod_egress_free_.begin(), iod_egress_free_.end(), 0ull);
      std::fill(iod_ingress_free_.begin(), iod_ingress_free_.end(), 0ull);
    }
    xcd_io_.clear();
    fab_samples_.clear();
    fab_sample_seen_ = 0;
    fab_mc_tel_.reset();
  }
  void reset_gpu_io_window(int gpu) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_gpu_fab();
    if (gpu >= 0 && (size_t)gpu < gpu_fab_.size()) {
      gpu_fab_[(size_t)gpu].win_first_io_cycle = INF32;
      gpu_fab_[(size_t)gpu].win_last_io_cycle = 0u;
    }
  }
  void annotate_atomic(uint64_t gseq, uint8_t op, uint8_t dtype, uint8_t scope, bool if_unit) override {
    // Called from parallel per-XCD windows: the metadata map and the fabric are shared state.
    std::lock_guard<std::mutex> lk(mu_);
    if (atomic_meta_.size() > kPruneThreshold) atomic_meta_.clear();
    atomic_meta_[gseq] = AtomicMeta{op, dtype, scope, if_unit};
  }
  uint64_t fabric_submit(uint64_t now, int src, int dst, uint64_t bytes, int vc = 0) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (c_.zero_io_limit) return now;
    ensure_gpu_fab();
    const uint64_t prev_tx = topo_ ? topo_->tx_bytes() : fabric_.tx_bytes();
    const uint64_t prev_q = topo_ ? topo_->queue_cycles() : fabric_.queue_cycles();
    const uint64_t prev_vc0 = topo_ ? topo_->vc0_queue_cycles() : 0ull;
    const uint64_t prev_vc1 = topo_ ? topo_->vc1_queue_cycles() : 0ull;
    const uint64_t prev_cred = topo_ ? topo_->credit_stall_cycles() : fabric_.credit_stall_cycles();
    const uint64_t prev_ecn = topo_ ? topo_->ecn_marks() : 0ull;
    const uint64_t prev_pfc = topo_ ? topo_->pfc_pause_cycles() : 0ull;
    const uint64_t fd = topo_ ? topo_->submit(now, src, dst, bytes, vc) : fabric_.submit(now, bytes);
    const uint64_t dtx = (topo_ ? topo_->tx_bytes() : fabric_.tx_bytes()) - prev_tx;
    const uint64_t dq = (topo_ ? topo_->queue_cycles() : fabric_.queue_cycles()) - prev_q;
    const uint64_t dvc0 = (topo_ ? topo_->vc0_queue_cycles() : 0ull) - prev_vc0;
    const uint64_t dvc1 = (topo_ ? topo_->vc1_queue_cycles() : 0ull) - prev_vc1;
    const uint64_t dcred = (topo_ ? topo_->credit_stall_cycles() : fabric_.credit_stall_cycles()) - prev_cred;
    const uint64_t decn = (topo_ ? topo_->ecn_marks() : 0ull) - prev_ecn;
    const uint64_t dpfc = (topo_ ? topo_->pfc_pause_cycles() : 0ull) - prev_pfc;
    record_gpu_fab(src, dst, now, fd, dtx, (uint8_t)(vc ? 1 : 0), dq, dvc0, dvc1, dcred, decn, dpfc);
    return fd;
  }
  uint32_t flush_xcd_l2_dirty(int xcd, uint32_t now_t, uint32_t& flushed_lines) override {
    std::lock_guard<std::mutex> lk(mu_);
    return inner_ ? inner_->flush_xcd_l2_dirty(xcd, now_t, flushed_lines) : now_t;
  }
  void advance(const std::vector<MemReq>& nr, uint32_t B, std::vector<Done>& done) override {
    std::lock_guard<std::mutex> lk(mu_);
    ++advance_stamp_;
    // Drop stale entries (requests that never produced a Done) so the map stays bounded (review M-8).
    if (req_info_.size() > kPruneThreshold) {
      for (auto it = req_info_.begin(); it != req_info_.end();) {
        if (advance_stamp_ - it->second.stamp > kPruneWindow) it = req_info_.erase(it);
        else ++it;
      }
    }
    for (const MemReq& r : nr) {
      if (!is_remote(c_, r)) continue;
      ReqInfo info;
      const bool is_at = (r.kind == REQ_ATOMIC);
      // Representative CTA full-CTA IO scaling: scale non-atomic payload bytes by io_scale_x16/16
      // while preserving 1:1 causal atomic signal delivery counts.
      if (!is_at && r.io_scale_x16 > 16u) {
        info.bytes = (uint64_t)std::max<int64_t>(
            (int64_t)c_.line_bytes,
            (int64_t)std::llround((double)c_.line_bytes * ((double)r.io_scale_x16 / 16.0)));
      } else {
        info.bytes = (uint64_t)c_.line_bytes;
      }
      info.stamp = advance_stamp_;
      info.issue_t = r.t;
      info.src = (int)gpu_of_cu(c_, r.cu);
      info.dst = (int)home_gpu(c_, r.addr);
      info.cu = r.cu;
      info.addr = r.addr;
      info.is_atomic = is_at;
      info.vc = req_vc(r);
      info.domain = r.domain;
      info.mclass = req_mclass(r);
      info.io_scale_x16 = r.io_scale_x16;
      if (is_at && !atomic_meta_.empty()) {
        auto am = atomic_meta_.find(r.gseq);
        if (am != atomic_meta_.end()) {
          info.if_unit = am->second.if_unit;
          atomic_meta_.erase(am);
        }
      }
      req_info_[r.gseq] = info;
    }
    inner_->advance(nr, B, done);
    if (c_.zero_io_limit || req_info_.empty()) return;
    ensure_gpu_fab();
    for (Done& d : done) {
      if (!d.remote) continue;
      auto it = req_info_.find(d.gseq);
      if (it == req_info_.end()) continue;
      const ReqInfo info = it->second;
      req_info_.erase(it);
      // Host PCIe domain (and self-addressed domain overrides) are priced directly
      // inside CpuBackend; skip GPU-to-GPU TopologyFabric submission to avoid double charging.
      if (info.domain == DOM_HOST || info.src == info.dst) continue;
      uint64_t fd = 0ull;
      const uint64_t submit_t = info.issue_t > 0 ? info.issue_t : (clock_ ? clock_->now() : (uint64_t)B);
      const uint64_t prev_tx = topo_ ? topo_->tx_bytes() : fabric_.tx_bytes();
      const uint64_t prev_q = topo_ ? topo_->queue_cycles() : fabric_.queue_cycles();
      const uint64_t prev_vc0 = topo_ ? topo_->vc0_queue_cycles() : 0ull;
      const uint64_t prev_vc1 = topo_ ? topo_->vc1_queue_cycles() : 0ull;
      const uint64_t prev_cred = topo_ ? topo_->credit_stall_cycles() : fabric_.credit_stall_cycles();
      const uint64_t prev_ecn = topo_ ? topo_->ecn_marks() : 0ull;
      const uint64_t prev_pfc = topo_ ? topo_->pfc_pause_cycles() : 0ull;
      // Split scaled representative-CTA data-plane transfers into staggered CU micro-bursts so
      // concurrent CUs saturate link bandwidth without artificial jumbo-packet HOL blocking on vc=lat flags.
      int n_bursts = 1;
      if (!info.is_atomic && info.io_scale_x16 > 16u) {
        n_bursts = std::max(1, std::min(8, (int)((info.io_scale_x16 + 8u) >> 4)));
      }
      if (topo_ && info.is_atomic && info.if_unit) {
        // MI300/MI350: remote atomicRMW executes in Infinity Fabric, serialized per (dst, line).
        fd = topo_->submit_atomic(submit_t, info.src, info.dst,
                                  (uint64_t)(info.addr / (uint64_t)c_.line_bytes), info.bytes,
                                  (uint64_t)std::max(0, c_.atomic_if_exec_cyc));
      } else if (topo_) {
        if (n_bursts <= 1) {
          fd = topo_->submit(submit_t, info.src, info.dst, info.bytes, info.vc);
        } else {
          const uint64_t base_b = std::max<uint64_t>(1ull, info.bytes / (uint64_t)n_bursts);
          uint64_t rem_b = info.bytes;
          constexpr uint64_t kCuBurstStride = 2ull;
          for (int bi = 0; bi < n_bursts && rem_b > 0ull; ++bi) {
            const uint64_t psz = (bi == n_bursts - 1) ? rem_b : std::min(base_b, rem_b);
            rem_b -= psz;
            const uint64_t bi_fd = topo_->submit(submit_t + (uint64_t)bi * kCuBurstStride,
                                                 info.src, info.dst, psz, info.vc);
            if (bi_fd > fd) fd = bi_fd;
          }
        }
      } else {
        fd = fabric_.submit(submit_t, info.bytes);
      }
      const uint64_t dtx = (topo_ ? topo_->tx_bytes() : fabric_.tx_bytes()) - prev_tx;
      const uint64_t dq = (topo_ ? topo_->queue_cycles() : fabric_.queue_cycles()) - prev_q;
      const uint64_t dvc0 = (topo_ ? topo_->vc0_queue_cycles() : 0ull) - prev_vc0;
      const uint64_t dvc1 = (topo_ ? topo_->vc1_queue_cycles() : 0ull) - prev_vc1;
      const uint64_t dcred = (topo_ ? topo_->credit_stall_cycles() : fabric_.credit_stall_cycles()) - prev_cred;
      const uint64_t decn = (topo_ ? topo_->ecn_marks() : 0ull) - prev_ecn;
      const uint64_t dpfc = (topo_ ? topo_->pfc_pause_cycles() : 0ull) - prev_pfc;
      record_gpu_fab(info.src, info.dst, submit_t, fd, dtx, info.vc, dq, dvc0, dvc1, dcred, decn, dpfc);
      const uint8_t mc_idx = (info.mclass < MC_COUNT) ? info.mclass : (uint8_t)MC_ACT;
      if (dtx > 0ull) {
        fab_mc_tel_.xgmi_tx_bytes[mc_idx] += dtx;
      }
      uint64_t nuna_total_pen = 0ull;
      if (c_.nuna_iods > 1 && !c_.zero_io_limit) {
        const int xpg = std::max(1, c_.xcd_per_gpu);
        const int cpx = std::max(1, c_.cu_per_xcd);
        const int src_xcd = (int)(info.cu / (uint32_t)cpx) % xpg;
        const int src_iod = (src_xcd * c_.nuna_iods) / xpg;
        int egress_iod = src_iod;
        if (c_.nuna_port_hash == 2) {
          // Unified physical peer-to-IOD affinity (matches hsim_model.h xgmi_port_iod_n):
          // MI300X 4 IODs: (2,2,2,1); MI350X 2 IODs: (4,3).
          egress_iod = (int)xgmi_port_iod_n((uint32_t)c_.nuna_iods, (uint32_t)info.src, (uint32_t)info.dst);
        } else if (c_.nuna_port_hash != 1) {
          egress_iod = (int)((info.addr / (uint64_t)std::max(1, c_.line_bytes)) % (uint64_t)c_.nuna_iods);
          if (c_.nuna_nps == 2) {
            if (c_.nuna_iods >= 4) {
              egress_iod = (src_iod / 2) * 2 + (egress_iod % 2);
            } else {
              egress_iod = src_iod;  // NPS2 on 2-IOD pools per IOD
            }
          } else if (c_.nuna_nps >= 4) {
            egress_iod = src_iod;
          }
        }
        const int hops = (int)iod_hop_dist_n((uint32_t)c_.nuna_iods, (uint32_t)src_iod, (uint32_t)egress_iod);
        const uint64_t cu_skew = (uint64_t)(info.cu % (uint32_t)cpx) * (uint64_t)(c_.nuna_port_hash == 0 ? 4u : 1u);
        const uint64_t nuna_pen = (uint64_t)hops * (uint64_t)std::max(0, c_.nuna_hop_cyc) + cu_skew;
        uint64_t iod_q = 0ull;
        uint64_t in_end = submit_t + nuna_pen;
        if (c_.nuna_iod_queue_en) {
          ensure_iod_state();
          // Use exact per-IOD physical link counts from xgmi_port_iod_n (e.g. MI300X 2/2/2/1)
          // instead of uniform average `(sim_gpus - 1) / nuna_iods`.
          const uint32_t ng_u = (uint32_t)std::max(2, c_.sim_gpus());
          const uint32_t eg_links = iod_physical_links_n(
              (uint32_t)c_.nuna_iods, ng_u, (uint32_t)std::max(0, info.src), (uint32_t)std::max(0, egress_iod));
          const double eg_bw_bpc = std::max(16.0, (c_.xgmi_raw_gbs * (double)eg_links) / std::max(0.5, c_.freq_ghz));
          const uint64_t eg_svc = std::max<uint64_t>(1ull, (uint64_t)std::ceil((double)info.bytes / eg_bw_bpc));
          // Source egress IOD port queueing (concurrent multi-CU TX)
          uint64_t eg_end = submit_t + nuna_pen + eg_svc;
          const size_t eg_slot = (size_t)std::max(0, info.src) * (size_t)c_.nuna_iods + (size_t)egress_iod;
          if (eg_slot < iod_egress_free_.size()) {
            const uint64_t t_arr = submit_t + nuna_pen;
            const uint64_t t_start = std::max(t_arr, iod_egress_free_[eg_slot]);
            eg_end = t_start + eg_svc;
            iod_egress_free_[eg_slot] = eg_end;
            iod_q += (t_start - t_arr);
          }
          // Destination ingress IOD port queueing (concurrent multi-CU RX / incast)
          const int ingress_iod = (int)xgmi_port_iod_n((uint32_t)c_.nuna_iods, (uint32_t)info.dst, (uint32_t)info.src);
          const uint32_t in_links = iod_physical_links_n(
              (uint32_t)c_.nuna_iods, ng_u, (uint32_t)std::max(0, info.dst), (uint32_t)std::max(0, ingress_iod));
          const double in_bw_bpc = std::max(16.0, (c_.xgmi_raw_gbs * (double)in_links) / std::max(0.5, c_.freq_ghz));
          const uint64_t in_svc = std::max<uint64_t>(1ull, (uint64_t)std::ceil((double)info.bytes / in_bw_bpc));
          const size_t in_slot = (size_t)std::max(0, info.dst) * (size_t)c_.nuna_iods + (size_t)ingress_iod;
          in_end = eg_end + (uint64_t)std::max(0, c_.xgmi_prop_lat) + in_svc;
          if (in_slot < iod_ingress_free_.size()) {
            const uint64_t t_in_arr = eg_end + (uint64_t)std::max(0, c_.xgmi_prop_lat);
            const uint64_t t_in_start = std::max(t_in_arr, iod_ingress_free_[in_slot]);
            in_end = t_in_start + in_svc;
            iod_ingress_free_[in_slot] = in_end;
            iod_q += (t_in_start - t_in_arr);
          }
          const size_t xslot = (size_t)std::max(0, info.src) * (size_t)xpg + (size_t)src_xcd;
          if (xslot < xcd_io_.size()) {
            XcdIoCounters& xc = xcd_io_[xslot];
            ++xc.total_reqs;
            if (hops > 0) ++xc.cross_iod_reqs;
            else ++xc.local_iod_reqs;
            xc.tx_bytes += info.bytes;
            xc.hop_cycles += nuna_pen;
            xc.iod_queue_cycles += iod_q;
          }
          nuna_iod_queue_cycles_ += iod_q;
        }
        // Pipeline cross-IOD NoC hop + IOD egress/ingress port serialization with TopologyFabric
        // wire transit rather than additively double-counting link serialization onto fd.
        const uint64_t base_fd = fd + nuna_pen;
        const uint64_t pipe_fd = c_.nuna_iod_queue_en ? std::max(base_fd, in_end) : base_fd;
        nuna_total_pen = nuna_pen + (pipe_fd > base_fd ? (pipe_fd - base_fd) : 0ull);
        fd = pipe_fd;
        if (hops > 0) {
          ++nuna_cross_iod_reqs_;
          ++fab_mc_tel_.noc_cross_iod_reqs[mc_idx];
        } else {
          ++nuna_local_iod_reqs_;
        }
        if (nuna_total_pen > 0ull) {
          fab_mc_tel_.noc_queue_cycles[mc_idx] += nuna_total_pen;
        }
        nuna_hop_cycles_ += nuna_pen;
      }
      if (c_.remote_lat_stats && fd >= submit_t) {
        const uint64_t lat = fd - submit_t;
        ++remote_lat_seen_;
        if (remote_lats_.size() < kMaxRemoteLatSamples) {
          remote_lats_.push_back(lat);
        } else {
          const uint64_t slot = det_reservoir_hash(remote_lat_seen_) % remote_lat_seen_;
          if (slot < kMaxRemoteLatSamples) remote_lats_[(size_t)slot] = lat;
        }
        if (lat < nuna_min_lat_) nuna_min_lat_ = lat;
        if (lat > nuna_max_lat_) nuna_max_lat_ = lat;
      }
      fabric_requests_++;
      if (topo_ && c_.fabric_topo_en && !c_.xgmi_en) {
        // CpuBackend skipped legacy ST_LINK/xGMI delay and ran remote IC/HBM queueing in parallel
        // with TopologyFabric xGMI wire queueing. Pipeline the two streaming stages (instead of
        // adding cumulative HBM queue on top of cumulative xGMI queue) while preserving full
        // single-request RTT (local NoC + remote IC/HBM + return fabric/NoC) for isolated requests.
        const uint64_t mem_ovh = (d.t > submit_t) ? ((uint64_t)d.t - submit_t) : 0ull;
        const uint64_t arr_ovh = (d.arrive_t > submit_t) ? ((uint64_t)d.arrive_t - submit_t) : 0ull;
        const uint64_t base_arr_lat = (uint64_t)std::max(0, c_.l1_lat + c_.noc_lat + c_.l2_lat + c_.fabric_lat + c_.ic_lat);
        const uint64_t base_mem_lat =
            base_arr_lat + (uint64_t)std::max(0, c_.fabric_lat + c_.noc_lat) +
            ((d.level >= 4) ? (uint64_t)c_.hbm_min() : 0ull);
        const uint64_t single_arr_svc = std::min<uint64_t>(arr_ovh, base_arr_lat);
        const uint64_t single_mem_svc = std::min<uint64_t>(mem_ovh, base_mem_lat);
        const uint64_t fab_lat = (fd > submit_t) ? (fd - submit_t) : 0ull;
        const uint64_t min_prop = std::min<uint64_t>(
            fab_lat, (uint64_t)std::max(0, c_.xgmi_prop_lat) + nuna_total_pen);
        const uint64_t target_arr = std::max<uint64_t>(fd + single_arr_svc, (uint64_t)d.arrive_t + min_prop);
        const uint64_t target_t = std::max<uint64_t>(fd + single_mem_svc, (uint64_t)d.t + min_prop);
        if (target_arr > 0ull) {
          d.arrive_t = (uint32_t)std::min<uint64_t>(target_arr, (uint64_t)INF32 - 1u);
        }
        if (target_t > d.t) {
          fabric_extra_lat_cycles_ += (target_t - (uint64_t)d.t);
          d.t = (uint32_t)std::min<uint64_t>(target_t, (uint64_t)INF32 - 1u);
          fabric_stalled_++;
        }
      } else {
        // Legacy / dual-model mode: CpuBackend models inter-GPU xGMI + remote HBM but NOT
        // intra-GPU XCD->IOD NUNA hops/queueing, so preserve nuna_total_pen additively.
        const uint64_t target_arr = std::max<uint64_t>(fd, (uint64_t)d.arrive_t + nuna_total_pen);
        const uint64_t target_t = std::max<uint64_t>(fd, (uint64_t)d.t + nuna_total_pen);
        if (target_arr > 0ull && (d.arrive_t == 0u || target_arr > (uint64_t)d.arrive_t)) {
          d.arrive_t = (uint32_t)std::min<uint64_t>(target_arr, (uint64_t)INF32 - 1u);
        }
        if (target_t > d.t) {
          fabric_extra_lat_cycles_ += (target_t - (uint64_t)d.t);
          d.t = (uint32_t)std::min<uint64_t>(target_t, (uint64_t)INF32 - 1u);
          fabric_stalled_++;
        }
      }
    }
  }
  uint64_t fabric_requests() const { return fabric_requests_; }
  uint64_t fabric_stalled() const { return fabric_stalled_; }
  uint64_t fabric_extra_lat_cycles() const { return fabric_extra_lat_cycles_; }
  uint64_t scoreboard_stall_cycles() const { return fabric_extra_lat_cycles_; }
  uint64_t nuna_cross_iod_reqs() const { return nuna_cross_iod_reqs_; }
  uint64_t nuna_local_iod_reqs() const { return nuna_local_iod_reqs_; }
  uint64_t nuna_hop_cycles() const { return nuna_hop_cycles_; }
  uint64_t nuna_iod_queue_cycles() const { return nuna_iod_queue_cycles_; }
  const std::vector<XcdIoCounters>& xcd_io_counters() const { return xcd_io_; }
  void compute_remote_lat_summary(uint64_t& count, uint64_t& p50, uint64_t& p99,
                                  uint64_t& min_v, uint64_t& max_v) const {
    std::lock_guard<std::mutex> lk(mu_);
    count = (uint64_t)remote_lats_.size();
    if (remote_lats_.empty()) { p50 = p99 = min_v = max_v = 0; return; }
    std::vector<uint64_t> tmp = remote_lats_;
    std::sort(tmp.begin(), tmp.end());
    min_v = nuna_min_lat_ == UINT64_MAX ? tmp.front() : nuna_min_lat_;
    max_v = nuna_max_lat_;
    p50 = tmp[tmp.size() / 2];
    const size_t i99 = std::min(tmp.size() - 1, (size_t)((double)tmp.size() * 0.99));
    p99 = tmp[i99];
  }
  const CycleFabric& fabric() const { return fabric_; }
  const std::vector<GpuFabricCounters>* gpu_fabric_counters() const override { return &gpu_fab_; }
  std::vector<FabricTimeBucket> build_time_buckets(uint32_t total_cycles, int n_buckets = 24) const {
    std::lock_guard<std::mutex> lk(mu_);
    const int nb = std::max(1, n_buckets);
    std::vector<FabricTimeBucket> out((size_t)nb);
    const uint64_t tot = std::max<uint64_t>(1ull, (uint64_t)total_cycles);
    for (int i = 0; i < nb; ++i) {
      out[i].start_cycle = (uint32_t)(((uint64_t)i * tot) / (uint64_t)nb);
      out[i].end_cycle = (uint32_t)(((uint64_t)(i + 1) * tot) / (uint64_t)nb);
    }
    const double scale = (fab_sample_seen_ > fab_samples_.size() && !fab_samples_.empty())
                             ? ((double)fab_sample_seen_ / (double)fab_samples_.size())
                             : 1.0;
    for (const auto& s : fab_samples_) {
      const uint64_t t_mid = ((uint64_t)s.submit_t + (uint64_t)std::max(s.submit_t, s.finish_t)) / 2ull;
      int idx = (int)((std::min<uint64_t>(t_mid, tot - 1ull) * (uint64_t)nb) / tot);
      if (idx < 0) idx = 0;
      if (idx >= nb) idx = nb - 1;
      FabricTimeBucket& b = out[(size_t)idx];
      b.tx_bytes += (uint64_t)std::llround((double)s.bytes * scale);
      b.queue_cycles += (uint64_t)std::llround((double)s.q_cyc * scale);
      if (s.vc == 0) b.vc0_queue_cycles += (uint64_t)std::llround((double)s.q_cyc * scale);
      else b.vc1_queue_cycles += (uint64_t)std::llround((double)s.q_cyc * scale);
      b.remote_reqs += (uint64_t)std::llround(scale);
    }
    return out;
  }

 private:
  struct FabricSample {
    uint32_t submit_t = 0;
    uint32_t finish_t = 0;
    uint32_t bytes = 0;
    uint32_t q_cyc = 0;
    uint8_t vc = 0;
    int16_t src = -1;
    int16_t dst = -1;
  };
  void ensure_gpu_fab() {
    if (gpu_fab_.size() < (size_t)std::max(1, c_.sim_gpus()))
      gpu_fab_.resize((size_t)std::max(1, c_.sim_gpus()));
  }
  void ensure_iod_state() {
    const int ng = std::max(1, c_.sim_gpus());
    const int niod = std::max(1, c_.nuna_iods);
    const int xpg = std::max(1, c_.xcd_per_gpu);
    if (iod_egress_free_.size() < (size_t)ng * (size_t)niod)
      iod_egress_free_.assign((size_t)ng * (size_t)niod, 0ull);
    if (iod_ingress_free_.size() < (size_t)ng * (size_t)niod)
      iod_ingress_free_.assign((size_t)ng * (size_t)niod, 0ull);
    if (xcd_io_.size() < (size_t)ng * (size_t)xpg) {
      xcd_io_.resize((size_t)ng * (size_t)xpg);
      for (int g = 0; g < ng; ++g) {
        for (int x = 0; x < xpg; ++x) {
          XcdIoCounters& xc = xcd_io_[(size_t)g * (size_t)xpg + (size_t)x];
          xc.gpu_id = g;
          xc.xcd_id = x;
          xc.src_iod = (x * niod) / xpg;
        }
      }
    }
  }
  void record_gpu_fab(int src, int dst, uint64_t submit_t, uint64_t finish_t, uint64_t bytes, uint8_t vc,
                      uint64_t dq, uint64_t dvc0, uint64_t dvc1, uint64_t dcred, uint64_t decn, uint64_t dpfc) {
    ensure_gpu_fab();
    const uint32_t st32 = (uint32_t)std::min<uint64_t>(submit_t, (uint64_t)INF32 - 1u);
    const uint32_t ft32 = (uint32_t)std::min<uint64_t>(finish_t, (uint64_t)INF32 - 1u);
    if (src >= 0 && (size_t)src < gpu_fab_.size()) {
      GpuFabricCounters& gf = gpu_fab_[(size_t)src];
      ++gf.remote_reqs;
      gf.tx_bytes += bytes;
      gf.queue_cycles += dq;
      gf.vc0_queue_cycles += dvc0;
      gf.vc1_queue_cycles += dvc1;
      gf.credit_stall_cycles += dcred;
      gf.ecn_marks += decn;
      gf.pfc_pause_cycles += dpfc;
      if (st32 < gf.first_io_cycle) gf.first_io_cycle = st32;
      if (ft32 > gf.last_io_cycle) gf.last_io_cycle = ft32;
      if (st32 > gf.last_io_cycle) gf.last_io_cycle = st32;
      if (st32 < gf.win_first_io_cycle) gf.win_first_io_cycle = st32;
      if (ft32 > gf.win_last_io_cycle) gf.win_last_io_cycle = ft32;
      if (st32 > gf.win_last_io_cycle) gf.win_last_io_cycle = st32;
    }
    if (dst >= 0 && (size_t)dst < gpu_fab_.size()) {
      gpu_fab_[(size_t)dst].rx_bytes += bytes;
    }
    ++fab_sample_seen_;
    const FabricSample sample{
        st32, ft32,
        (uint32_t)std::min<uint64_t>(bytes, 0xFFFFFFFFull),
        (uint32_t)std::min<uint64_t>(dq, 0xFFFFFFFFull),
        vc, (int16_t)src, (int16_t)dst};
    if (fab_samples_.size() < kMaxFabSamples) {
      fab_samples_.push_back(sample);
    } else {
      // Deterministic Algorithm R reservoir sampling so counter_buckets cover the entire lockstep timeline
      const uint64_t slot = det_reservoir_hash(fab_sample_seen_) % fab_sample_seen_;
      if (slot < kMaxFabSamples) fab_samples_[(size_t)slot] = sample;
    }
  }
  static uint64_t det_reservoir_hash(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }
  struct AtomicMeta {
    uint8_t op = 0, dtype = 0, scope = 0;
    bool if_unit = false;
  };
  struct ReqInfo {
    uint64_t bytes = 0;
    uint64_t stamp = 0;
    uint64_t issue_t = 0;
    uint32_t cu = 0;
    int src = 0;
    int dst = 0;
    uint64_t addr = 0;
    bool is_atomic = false;
    bool if_unit = false;
    uint8_t vc = 0;
    uint8_t domain = DOM_AUTO;
    uint8_t mclass = MC_ACT;
    uint16_t io_scale_x16 = 16;
  };
  Config c_;
  std::unique_ptr<IMemBackend> inner_;
  SharedCycleClock* clock_;
  CycleFabric fabric_;
  TopologyFabric* topo_ = nullptr;
  mutable std::mutex mu_;  // guards req_info_ / atomic_meta_ / fabric state across parallel windows
  std::unordered_map<uint64_t, ReqInfo> req_info_;       // gseq -> remote request info
  std::unordered_map<uint64_t, AtomicMeta> atomic_meta_;  // gseq -> atomic metadata (P2)
  uint64_t advance_stamp_ = 0;
  static constexpr size_t kPruneThreshold = 8192;
  static constexpr uint64_t kPruneWindow = 4096;
  static constexpr size_t kMaxRemoteLatSamples = 65536;
  static constexpr size_t kMaxFabSamples = 65536;
  uint64_t fabric_requests_ = 0, fabric_stalled_ = 0, fabric_extra_lat_cycles_ = 0;
  uint64_t nuna_cross_iod_reqs_ = 0, nuna_local_iod_reqs_ = 0, nuna_hop_cycles_ = 0, nuna_iod_queue_cycles_ = 0;
  std::vector<uint64_t> remote_lats_;
  uint64_t remote_lat_seen_ = 0;
  uint64_t nuna_min_lat_ = UINT64_MAX, nuna_max_lat_ = 0;
  std::vector<GpuFabricCounters> gpu_fab_;
  std::vector<uint64_t> iod_egress_free_;
  std::vector<uint64_t> iod_ingress_free_;
  std::vector<XcdIoCounters> xcd_io_;
  std::vector<FabricSample> fab_samples_;
  uint64_t fab_sample_seen_ = 0;
  MemClassTelemetry fab_mc_tel_;
  mutable MemClassTelemetry merged_mc_tel_;
};

std::unique_ptr<IMemBackend> make_cpu_backend(const Config& c);
#ifdef HSIM_WITH_CUDA
std::unique_ptr<IMemBackend> make_gpu_backend(const Config& c);
#endif
inline std::unique_ptr<IMemBackend> make_cpu_backend(const Config& c) {
  return std::unique_ptr<IMemBackend>(new CpuBackend(c));
}

}  // namespace hsim
