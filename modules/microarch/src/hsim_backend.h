// hsim_backend.h — Data-plane backend interface and CPU reference implementation (bit-exact with GpuBackend).
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>
#include "hsim_model.h"

namespace hsim {

struct IMemBackend {
  virtual ~IMemBackend() {}
  virtual const char* name() const = 0;
  virtual void advance(const std::vector<MemReq>& new_reqs, uint32_t boundary,
                       std::vector<Done>& done) = 0;
  virtual size_t pending() const = 0;
  virtual void reset_clocks_preserve_tags() = 0;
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

HSIM_HD inline MemReq make_wb_req(const Config& c, const MemReq& src, uint64_t wb_addr, uint32_t wb_time) {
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
    banks_.assign(z.banks, BankState{NO_TAG, 0, 0, 0, 0, 0});
    hbm_ch_.assign(z.hbm_ch, HbmChanState{0, 0, 0, 0, 0, 0, {0, 0, 0, 0}, 0, 0});
    link_.assign(z.link, 0u);
    l2ch_.assign(z.l2ch, 0u);
    icch_.assign(z.icch, 0u);
    l2dep_.assign(z.l2, NO_TAG);
    XgmiLinkState zlink{};
    xgmi_req_.assign(z.link, zlink);
    xgmi_rsp_.assign(z.link, zlink);
    noc_ring_.assign((size_t)c.sim_gpus() * 128u, 0u);
    if (c.cycle_mode || c.noc_flit_en) ic_sharers_.assign(z.ic, 0ull);
  }
  size_t pending() const override { return pool_.size(); }
  const char* name() const override { return "cpu-reference"; }
  void reset_clocks_preserve_tags() override {
    for (auto& ln : l2_) { ln.ready = 0u; ln.last_use &= DIRTY_BIT; }
    for (auto& ln : ic_) { ln.ready = 0u; ln.last_use &= DIRTY_BIT; }
    for (auto& bk : banks_) { bk.free_at = 0u; bk.last = 0u; bk.last_wr = 0u; bk.act_t = 0u; bk.hit_streak = 0u; }
    std::fill(hbm_ch_.begin(), hbm_ch_.end(), HbmChanState{0, 0, 0, 0, 0, 0, {0, 0, 0, 0}, 0, 0});
    std::fill(link_.begin(), link_.end(), 0u);
    std::fill(l2ch_.begin(), l2ch_.end(), 0u);
    std::fill(icch_.begin(), icch_.end(), 0u);
    std::fill(l2dep_.begin(), l2dep_.end(), NO_TAG);
    XgmiLinkState zlink{};
    std::fill(xgmi_req_.begin(), xgmi_req_.end(), zlink);
    std::fill(xgmi_rsp_.begin(), xgmi_rsp_.end(), zlink);
    std::fill(noc_ring_.begin(), noc_ring_.end(), 0u);
    pool_.clear();
#ifdef HSIM_CHECK_ORDER
    for (int s = 0; s < kNumStages; ++s) std::fill(last_t_[s].begin(), last_t_[s].end(), 0u);
#endif
  }

  void advance(const std::vector<MemReq>& nr, uint32_t B, std::vector<Done>& done) override {
    done.clear();
    pool_.insert(pool_.end(), nr.begin(), nr.end());
    if (c_.l2_wb_ic && wb_addr_.size() < pool_.size()) {
      wb_addr_.resize(pool_.size(), NO_TAG);
      wb_time_.resize(pool_.size(), 0u);
    }
    DevState d{l2_.data(), ic_.data(), banks_.data(), hbm_ch_.data(), link_.data(),
               l2ch_.data(), icch_.data(), l2dep_.data(),
               c_.l2_wb_ic ? wb_addr_.data() : nullptr,
               c_.l2_wb_ic ? wb_time_.data() : nullptr,
               xgmi_req_.data(), xgmi_rsp_.data(),
               c_.noc_flit_en ? noc_ring_.data() : nullptr,
               !ic_sharers_.empty() ? ic_sharers_.data() : nullptr};
    // Single-pass stage bucketing avoids O(kNumStages * pool.size()) scans
    for (int s = 0; s < kNumStages; ++s) buckets_[s].clear();
    for (size_t i = 0; i < pool_.size(); ++i) {
      const uint8_t st = pool_[i].stage;
      if (st < kNumStages) buckets_[st].push_back((uint32_t)i);
    }
    const bool combined_xgmi = (c_.xgmi_en && c_.xgmi_prop_lat >= c_.eff_window());
    for (int s = 0; s < kNumStages; ++s) {
      if (combined_xgmi && s == ST_XGMI_REQ) continue;
      kv_.clear();
      if (combined_xgmi && s == ST_LINK) {
        kv_.reserve(buckets_[ST_XGMI_REQ].size() + buckets_[ST_LINK].size());
        for (uint32_t id : buckets_[ST_XGMI_REQ])
          kv_.push_back({((uint64_t)stage_unit(c_, ST_XGMI_REQ, pool_[id]) << 32) | pool_[id].t, id});
        for (uint32_t id : buckets_[ST_LINK])
          kv_.push_back({((uint64_t)stage_unit(c_, ST_LINK, pool_[id]) << 32) | pool_[id].t, id});
      } else {
        const auto& bkt = buckets_[s];
        kv_.reserve(bkt.size());
        for (uint32_t id : bkt)
          kv_.push_back({((uint64_t)stage_unit(c_, s, pool_[id]) << 32) | pool_[id].t, id});
      }
      if (!kv_.empty()) {
        std::sort(kv_.begin(), kv_.end(),
                  [](const std::pair<uint64_t, uint32_t>& a, const std::pair<uint64_t, uint32_t>& b) {
                    return a.first != b.first ? (a.first < b.first) : (a.second < b.second);
                  });
        idx_.resize(kv_.size());
        for (size_t i = 0; i < kv_.size(); ++i) idx_[i] = kv_[i].second;
        const uint32_t H = (combined_xgmi && s == ST_LINK) ? stage_horizon(c_, ST_XGMI_REQ, B) : stage_horizon(c_, s, B);
        const int m = (int)kv_.size();
        for (int b = 0; b < m;) {
          const uint64_t unit = kv_[b].first >> 32;
          int e = b + 1;
          while (e < m && (kv_[e].first >> 32) == unit) ++e;
          int ke = b;
          while (ke < e && (uint32_t)(kv_[ke].first & 0xFFFFFFFFull) < H) ++ke;
#ifdef HSIM_CHECK_ORDER
          if (ke > b) {
            if (last_t_[s].size() <= unit) last_t_[s].resize(unit + 1, 0);
            uint32_t first_t = (uint32_t)(kv_[b].first & 0xFFFFFFFFull);
            if (first_t < last_t_[s][unit]) {
              std::fprintf(stderr, "ORDER VIOLATION stage=%d unit=%llu: %u < %u (H=%u)\n",
                           s, (unsigned long long)unit, first_t, last_t_[s][unit], H);
              std::exit(4);
            }
          }
#endif
          stage_segment(c_, s, d, pool_.data(), idx_.data(), b, ke, H);
          for (int k = b; k < ke; ++k) {
            const uint32_t id = idx_[k];
            const uint8_t ns = pool_[id].stage;
            if (ns > (uint8_t)s && ns < kNumStages) buckets_[ns].push_back(id);
          }
#ifdef HSIM_CHECK_ORDER
          if (ke > b) {
            uint32_t adv = last_t_[s][unit];
            for (int k = b; k < ke; ++k) {
              if (pool_[idx_[k]].stage != s) {
                uint32_t kt = (uint32_t)(kv_[k].first & 0xFFFFFFFFull);
                if (kt > adv) adv = kt;
              } else {
                break;  // stop at first deferred FR-FCFS item
              }
            }
            last_t_[s][unit] = adv;
          }
#endif
          b = e;
        }
      }
      // After ST_L2, spawn real non-blocking REQ_WB requests for dirty L2 evictions
      // buckets_[ST_L2] is in ascending pool index order; reset touched wb_addr_ entries in-place
      if (s == ST_L2 && c_.l2_wb_ic) {
        for (uint32_t id : buckets_[ST_L2]) {
          if (wb_addr_[id] != NO_TAG) {
            const uint64_t wa = wb_addr_[id];
            const uint32_t wt = wb_time_[id];
            wb_addr_[id] = NO_TAG;
            wb_time_[id] = 0u;
            const uint32_t new_id = (uint32_t)pool_.size();
            pool_.push_back(make_wb_req(c_, pool_[id], wa, wt));
            const uint8_t ws = pool_.back().stage;
            if (ws < kNumStages) buckets_[ws].push_back(new_id);
          }
        }
        // Guard against any later stage accessing wb_addr/wb_time after pool_ may have grown
        d.wb_addr = nullptr;
        d.wb_time = nullptr;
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
        done.push_back(Done{r.gseq, r.t, r.ctx_id, r.level, (uint8_t)is_remote(c_, r), r.wb, r.iod_rem});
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
  std::vector<MemReq> pool_, keep_;
  std::vector<uint32_t> buckets_[kNumStages];
  std::vector<std::pair<uint64_t, uint32_t>> kv_, prim_;
  std::vector<uint32_t> idx_;
#ifdef HSIM_CHECK_ORDER
  std::vector<uint32_t> last_t_[kNumStages];
#endif
};

std::unique_ptr<IMemBackend> make_cpu_backend(const Config& c);
#ifdef HSIM_WITH_CUDA
std::unique_ptr<IMemBackend> make_gpu_backend(const Config& c);
#endif
inline std::unique_ptr<IMemBackend> make_cpu_backend(const Config& c) {
  return std::unique_ptr<IMemBackend>(new CpuBackend(c));
}

}  // namespace hsim
