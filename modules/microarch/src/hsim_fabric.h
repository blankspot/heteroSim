// hsim_fabric.h — topology-aware cycle fabric for L1 remote LD/ST/ATOMIC feedback.
//
// `TopologyFabric` consumes a route table exported from the versioned `SystemTopology`
// (`contracts/topology.py`) by `modules/microarch/python/fabric_topology.py` and evaluates every
// remote memory request of a `.htr` kernel on its real die/link path:
//
//   * intra-node  : gpu-iod -> xGMI3 peer link -> gpu-iod
//   * scale-out   : gpu-iod -> PCIe -> NIC(rail) -> leaf -> (spine) -> leaf -> NIC -> PCIe -> gpu-iod
//
// Each hop models FIFO serialization at the credit-window-capped payload bandwidth, MTU
// packetization with store-and-forward, credit return after one round trip, ECN marking driven by
// queueing delay, DCQCN sender rate control (CNP -> multiplicative decrease, additive increase) and
// PFC pause of the upstream hop.  The resulting completion cycle is fed back into the kernel memory
// scoreboard (`Done::t`), so fused compute-communication kernels that communicate through plain
// `LD/ST/ATOMIC` to peer GPU addresses stall exactly as long as the fabric needs to deliver data.
//
// All state is integer-cycle and deterministic (no RNG): the ECN decision uses a fixed hash of
// (src, dst, packet sequence, hop), so repeated runs are bit-identical.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hsim_io_engine.h"  // hsim_io::JVal / JParser / jnum / jstr / jbool

namespace hsim {

struct FabricHopSpec {
  std::string id;
  std::string kind;
  double bw_gbps = 0.0;       // payload bandwidth (wire efficiency already applied by the topology)
  double latency_us = 0.0;    // one-way propagation latency
  long long credit_bytes = 0; // receiver credit window (0 = unlimited)
  int mtu_bytes = 4096;
  int count = 1;
};

struct TopologyFabricParams {
  bool dcqcn = false;             // ECN marking + CNP-driven sender rate control
  bool pfc = false;               // PFC pause of the upstream hop on buffer overflow
  double ecn_min_us = 5.0;        // queueing delay where ECN marking starts
  double ecn_max_us = 50.0;       // queueing delay where marking probability saturates
  double ecn_max_prob = 0.5;
  double cnp_interval_us = 1.0;   // additive-increase interval
  double ai_rate_frac = 0.02;     // additive increase per interval (fraction of line rate)
  double min_rate_frac = 0.15;    // DCQCN rate floor
  double alpha = 0.5;             // multiplicative decrease factor
  double pfc_quantum_us = 0.5;    // PFC pause quantum
  double pfc_headroom_frac = 0.25;  // headroom above the credit window before pausing
  bool qos_vc_isolation = true;   // true: VC_LATENCY (0) isolated from VC_BULK (1) queueing
};

class TopologyFabric {
 public:
  TopologyFabric(double freq_ghz, const TopologyFabricParams& p = TopologyFabricParams())
      : freq_(freq_ghz > 0.0 ? freq_ghz : 2.1), params_(p) {}

  void set_params(const TopologyFabricParams& p) { params_ = p; }
  const TopologyFabricParams& params() const { return params_; }

  // Load a route table JSON: {"params": {...}, "routes": [{"src":0,"dst":1,"hops":[{...}]}]}
  bool load_json(const std::string& path, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
      err = "cannot open " + path;
      return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    hsim_io::JVal root;
    hsim_io::JParser jp(text);
    if (!jp.parse(root) || root.type != hsim_io::JVal::OBJ) {
      err = "invalid JSON in " + path;
      return false;
    }
    if (const hsim_io::JVal* p = root.get("params")) {
      params_.dcqcn = hsim_io::jbool(p->get("dcqcn"), params_.dcqcn);
      params_.pfc = hsim_io::jbool(p->get("pfc"), params_.pfc);
      params_.ecn_min_us = hsim_io::jnum(p->get("ecn_min_us"), params_.ecn_min_us);
      params_.ecn_max_us = hsim_io::jnum(p->get("ecn_max_us"), params_.ecn_max_us);
      params_.ecn_max_prob = hsim_io::jnum(p->get("ecn_max_prob"), params_.ecn_max_prob);
      params_.cnp_interval_us = hsim_io::jnum(p->get("cnp_interval_us"), params_.cnp_interval_us);
      params_.ai_rate_frac = hsim_io::jnum(p->get("ai_rate_frac"), params_.ai_rate_frac);
      params_.min_rate_frac = hsim_io::jnum(p->get("min_rate_frac"), params_.min_rate_frac);
      params_.alpha = hsim_io::jnum(p->get("alpha"), params_.alpha);
      params_.pfc_quantum_us = hsim_io::jnum(p->get("pfc_quantum_us"), params_.pfc_quantum_us);
      params_.pfc_headroom_frac = hsim_io::jnum(p->get("pfc_headroom_frac"), params_.pfc_headroom_frac);
      params_.qos_vc_isolation = hsim_io::jbool(p->get("qos_vc_isolation"), params_.qos_vc_isolation);
    }
    const hsim_io::JVal* routes = root.get("routes");
    if (!routes || routes->type != hsim_io::JVal::ARR) {
      err = "missing routes[] in " + path;
      return false;
    }
    int loaded = 0;
    for (const auto& r : routes->arr) {
      const int src = (int)hsim_io::jnum(r.get("src"), -1.0);
      const int dst = (int)hsim_io::jnum(r.get("dst"), -1.0);
      const hsim_io::JVal* hops = r.get("hops");
      if (src < 0 || dst < 0 || !hops || hops->type != hsim_io::JVal::ARR || hops->arr.empty()) continue;
      std::vector<FabricHopSpec> hs;
      for (const auto& h : hops->arr) {
        FabricHopSpec s;
        s.id = hsim_io::jstr(h.get("id"), "");
        s.kind = hsim_io::jstr(h.get("kind"), "");
        s.bw_gbps = hsim_io::jnum(h.get("bw_gbps"), 0.0);
        s.latency_us = hsim_io::jnum(h.get("latency_us"), 0.0);
        s.credit_bytes = (long long)hsim_io::jnum(h.get("credit_bytes"), 0.0);
        s.mtu_bytes = (int)hsim_io::jnum(h.get("mtu_bytes"), 4096.0);
        s.count = (int)hsim_io::jnum(h.get("count"), 1.0);
        if (s.bw_gbps <= 0.0) continue;
        if (s.id.empty()) s.id = "hop" + std::to_string(src) + "-" + std::to_string(dst) + "-" + std::to_string(hs.size());
        hs.push_back(std::move(s));
      }
      if (hs.empty()) continue;
      set_route(src, dst, hs);
      ++loaded;
    }
    if (loaded == 0) {
      err = "no usable routes in " + path;
      return false;
    }
    return true;
  }

  static bool is_intranode_credit_link(const std::string& kind) {
    return kind == "xgmi" || kind == "nvlink" || kind == "pcie" ||
           kind == "infinity_fabric" || kind == "intra_node" || kind == "if";
  }

  void set_route(int src, int dst, const std::vector<FabricHopSpec>& hops) {
    Route R;
    R.mtu = UINT64_MAX;
    R.has_scaleout = false;
    for (const auto& s : hops) {
      R.links.push_back(add_link(s));
      R.mtu = std::min<uint64_t>(R.mtu, (uint64_t)std::max(1, s.mtu_bytes));
      R.prop_total += us_to_cycles(s.latency_us);
      if (!is_intranode_credit_link(s.kind)) R.has_scaleout = true;
    }
    if (R.mtu == UINT64_MAX) R.mtu = 4096;
    routes_[std::make_pair(src, dst)] = std::move(R);
  }

  bool has_route(int src, int dst) const { return routes_.count(std::make_pair(src, dst)) > 0; }

  void reset() {
    for (auto& L : links_) {
      L.free_at = 0;
      L.free_at_vc[0] = 0;
      L.free_at_vc[1] = 0;
      L.vc_queue_cycles[0] = 0;
      L.vc_queue_cycles[1] = 0;
      L.paused_until = 0;
      L.outstanding = 0;
      L.credits.clear();
      L.tx_bytes = L.packets = 0;
      L.queue_cycles = L.max_queue_cycles = L.credit_stall_cycles = 0;
      L.ecn_marks = L.pfc_frames = L.pfc_pause_cycles = 0;
      L.peak_outstanding = 0;
    }
    for (auto& kv : routes_) kv.second.pkt_seq = 0;
    senders_.clear();
    requests_ = packets_ = tx_bytes_ = 0;
    queue_cycles_ = credit_stall_cycles_ = 0;
    vc_queue_cycles_[0] = vc_queue_cycles_[1] = 0;
    ecn_marks_ = cnp_sent_ = pfc_frames_ = pfc_pause_cycles_ = 0;
    unrouted_ = 0;
    last_completion_ = 0;
    atomic_reqs_ = atomic_serialize_cycles_ = atomic_exec_cycles_ = 0;
    atomic_slots_.clear();
  }

  // Evaluate one remote request; returns the cycle at which the last byte is delivered.
  // vc: 0 = VC_LATENCY (decode / sync / atomic), 1 = VC_BULK (SDMA / KV transfer)
  uint64_t submit(uint64_t now, int src, int dst, uint64_t bytes, int vc = 0) {
    if (bytes == 0) return now;
    const int vc_idx = (vc != 0) ? 1 : 0;
    const auto rk = std::make_pair(src, dst);
    auto it = routes_.find(rk);
    if (it == routes_.end()) {
      ++unrouted_;
      return now;
    }
    Route& R = it->second;
    Sender& S = senders_[rk];
    ++requests_;
    const bool route_dcqcn = params_.dcqcn && R.has_scaleout;
    if (route_dcqcn) update_sender(S, now);
    const uint64_t mtu = std::max<uint64_t>(1, R.mtu);
    const uint64_t pkt_count = (bytes + mtu - 1) / mtu;
    uint64_t remain = bytes;
    uint64_t last_done = now;
    for (uint64_t i = 0; i < pkt_count; ++i) {
      const uint64_t psz = std::min<uint64_t>(mtu, remain);
      remain -= psz;
      uint64_t arrive = now;
      for (size_t h = 0; h < R.links.size(); ++h) {
        Link& L = links_[(size_t)R.links[h]];
        const bool link_scaleout = !is_intranode_credit_link(L.spec.kind);
        const double avail_f = params_.qos_vc_isolation ? L.free_at_vc_f[vc_idx] : L.free_at_f;
        const uint64_t link_avail = (uint64_t)std::floor(avail_f);
        const uint64_t earliest = std::max(arrive, link_avail);
        prune_credits(L, earliest);
        uint64_t start = std::max(earliest, L.paused_until);
        if (L.spec.credit_bytes > 0) {
          if (params_.pfc && link_scaleout) {
            const double hwm_frac = std::max(0.0, std::min(1.0, 1.0 - params_.pfc_headroom_frac));
            const long long pfc_thresh = (long long)((double)L.spec.credit_bytes * hwm_frac);
            if (L.outstanding + (long long)psz > pfc_thresh) {
              const uint64_t q = us_to_cycles(params_.pfc_quantum_us);
              ++L.pfc_frames;
              ++pfc_frames_;
              if (h > 0) {
                Link& up = links_[(size_t)R.links[h - 1]];
                if (start + q > up.paused_until) {
                  up.paused_until = start + q;
                  up.pfc_pause_cycles += q;
                  pfc_pause_cycles_ += q;
                  ++up.pfc_frames;
                }
              }
            }
          }
          if (L.outstanding + (long long)psz > L.spec.credit_bytes) {
            const long long need = L.outstanding + (long long)psz - L.spec.credit_bytes;
            long long freed = 0;
            uint64_t wait_until = start;
            for (const auto& cr : L.credits) {
              if (cr.first <= start) continue;
              freed += cr.second;
              if (cr.first > wait_until) wait_until = cr.first;
              if (freed >= need) break;
            }
            if (wait_until > start) {
              L.credit_stall_cycles += wait_until - start;
              credit_stall_cycles_ += wait_until - start;
              start = wait_until;
              prune_credits(L, start);
            }
          }
        }
        if (start > arrive) {
          const uint64_t qd = start - arrive;
          L.queue_cycles += qd;
          queue_cycles_ += qd;
          L.vc_queue_cycles[vc_idx] += qd;
          vc_queue_cycles_[vc_idx] += qd;
          if (qd > L.max_queue_cycles) L.max_queue_cycles = qd;
        }
        const double rate = (h == 0 && route_dcqcn) ? std::max(1e-3, S.rate) : 1.0;
        const double tx_f = (double)psz / (L.bpc * rate);
        // Fractional sub-cycle wire clock prevents permanent integer ceil() tax on 128B xGMI packets.
        const double start_f = std::max((double)start, avail_f);
        const double end_f = start_f + tx_f;
        L.free_at_vc_f[vc_idx] = end_f;
        if (end_f > L.free_at_f) L.free_at_f = end_f;
        const uint64_t end_cyc = std::max<uint64_t>(start + 1ull, (uint64_t)std::ceil(end_f));
        L.free_at_vc[vc_idx] = end_cyc;
        L.free_at = std::max(L.free_at, end_cyc);
        const uint64_t done = end_cyc + L.prop;
        L.tx_bytes += psz;
        ++L.packets;
        if (h == 0) tx_bytes_ += psz;
        if (L.spec.credit_bytes > 0) {
          L.credits.push_back({done + L.prop, (long long)psz});
          L.outstanding += (long long)psz;
          if ((uint64_t)L.outstanding > L.peak_outstanding) L.peak_outstanding = (uint64_t)L.outstanding;
        }
        if (route_dcqcn && link_scaleout) {
          const double q_us = (double)(start - arrive) / (freq_ * 1000.0);
          if (q_us > params_.ecn_min_us) {
            const double span = std::max(1e-9, params_.ecn_max_us - params_.ecn_min_us);
            const double prob = std::min(params_.ecn_max_prob,
                                         std::max(0.0, (q_us - params_.ecn_min_us) / span) * params_.ecn_max_prob);
            if (hash_unit(src, dst, R.pkt_seq + i, h) < prob) {
              ++L.ecn_marks;
              ++ecn_marks_;
              const uint64_t cnp_at = done + 2 * R.prop_total;
              if (cnp_at < S.pending_cnp) {
                S.pending_cnp = cnp_at;
                ++S.cnp_count;
                ++cnp_sent_;
              }
            }
          }
        }
        arrive = done;
      }
      ++packets_;
      if (arrive > last_done) last_done = arrive;
    }
    R.pkt_seq += pkt_count;
    if (last_done > last_completion_) last_completion_ = last_done;
    return last_done;
  }

  // Infinity-Fabric atomic RMW (MI300/MI350: "all atomicRMW operations are forwarded out to the
  // Infinity Fabric"): request flit(s) traverse the path, the RMW executes at the home endpoint's
  // atomic unit (serialized per (dst_gpu, cache line)), and the response flit(s) come back.
  uint64_t submit_atomic(uint64_t now, int src, int dst, uint64_t line, uint64_t bytes, uint64_t exec_cycles) {
    if (bytes == 0) return now;
    if (!has_route(src, dst)) {
      ++unrouted_;
      return now;
    }
    ++atomic_reqs_;
    const uint64_t req_done = submit(now, src, dst, bytes);
    auto& slot = atomic_slots_[std::make_pair(dst, line)];
    const uint64_t start = std::max(req_done, slot);
    const uint64_t done = start + exec_cycles;
    if (start > req_done) atomic_serialize_cycles_ += start - req_done;
    atomic_exec_cycles_ += exec_cycles;
    slot = done;
    const uint64_t rsp_done = submit(done, dst, src, bytes);
    return rsp_done;
  }

  uint64_t atomic_reqs() const { return atomic_reqs_; }
  uint64_t atomic_serialize_cycles() const { return atomic_serialize_cycles_; }
  uint64_t atomic_exec_cycles() const { return atomic_exec_cycles_; }

  uint64_t requests() const { return requests_; }  uint64_t packets() const { return packets_; }
  uint64_t tx_bytes() const { return tx_bytes_; }
  uint64_t queue_cycles() const { return queue_cycles_; }
  uint64_t vc0_queue_cycles() const { return vc_queue_cycles_[0]; }
  uint64_t vc1_queue_cycles() const { return vc_queue_cycles_[1]; }
  uint64_t credit_stall_cycles() const { return credit_stall_cycles_; }
  uint64_t ecn_marks() const { return ecn_marks_; }
  uint64_t cnp_sent() const { return cnp_sent_; }
  uint64_t pfc_frames() const { return pfc_frames_; }
  uint64_t pfc_pause_cycles() const { return pfc_pause_cycles_; }
  uint64_t unrouted() const { return unrouted_; }
  uint64_t last_completion_cycle() const { return last_completion_; }
  size_t route_count() const { return routes_.size(); }
  double freq_ghz() const { return freq_; }

  struct LinkView {
    std::string id, kind;
    double bw_gbps = 0.0;
    double latency_us = 0.0;
    long long credit_bytes = 0;
    int mtu_bytes = 4096;
    uint64_t tx_bytes = 0, packets = 0;
    uint64_t queue_cycles = 0, max_queue_cycles = 0, credit_stall_cycles = 0;
    uint64_t ecn_marks = 0, pfc_frames = 0, pfc_pause_cycles = 0, peak_outstanding = 0;
  };
  std::vector<LinkView> link_views() const {
    std::vector<LinkView> out;
    out.reserve(links_.size());
    for (const auto& L : links_) {
      LinkView v;
      v.id = L.spec.id;
      v.kind = L.spec.kind;
      v.bw_gbps = L.spec.bw_gbps;
      v.latency_us = L.spec.latency_us;
      v.credit_bytes = L.spec.credit_bytes;
      v.mtu_bytes = L.spec.mtu_bytes;
      v.tx_bytes = L.tx_bytes;
      v.packets = L.packets;
      v.queue_cycles = L.queue_cycles;
      v.max_queue_cycles = L.max_queue_cycles;
      v.credit_stall_cycles = L.credit_stall_cycles;
      v.ecn_marks = L.ecn_marks;
      v.pfc_frames = L.pfc_frames;
      v.pfc_pause_cycles = L.pfc_pause_cycles;
      v.peak_outstanding = L.peak_outstanding;
      out.push_back(std::move(v));
    }
    return out;
  }

 private:
  struct Link {
    FabricHopSpec spec;
    double bpc = 1.0;   // effective bytes per cycle (credit-window capped)
    bool credit_limited = false;
    uint64_t prop = 0;  // one-way propagation cycles
    uint64_t free_at = 0;
    uint64_t free_at_vc[2] = {0, 0};
    double free_at_f = 0.0;
    double free_at_vc_f[2] = {0.0, 0.0};
    uint64_t vc_queue_cycles[2] = {0, 0};
    uint64_t paused_until = 0;
    long long outstanding = 0;
    std::deque<std::pair<uint64_t, long long>> credits;  // (credit return cycle, bytes)
    uint64_t tx_bytes = 0, packets = 0;
    uint64_t queue_cycles = 0, max_queue_cycles = 0, credit_stall_cycles = 0;
    uint64_t ecn_marks = 0, pfc_frames = 0, pfc_pause_cycles = 0, peak_outstanding = 0;
  };
  struct Route {
    std::vector<int> links;
    uint64_t mtu = 4096;
    uint64_t prop_total = 0;
    uint64_t pkt_seq = 0;
    bool has_scaleout = false;
  };
  struct Sender {
    double rate = 1.0;
    uint64_t last_ai = 0;
    uint64_t pending_cnp = UINT64_MAX;
    uint64_t cnp_count = 0, cuts = 0;
  };

  uint64_t us_to_cycles(double us) const {
    if (us <= 0.0) return 0;
    return (uint64_t)std::llround(us * freq_ * 1000.0);
  }

  int add_link(const FabricHopSpec& s) {
    auto it = link_idx_.find(s.id);
    if (it != link_idx_.end()) return it->second;
    Link L;
    L.spec = s;
    double bw = s.bw_gbps > 0.0 ? s.bw_gbps : 1e-6;
    if (s.credit_bytes > 0 && s.latency_us > 0.0) {
      const double credit_gbps = (double)s.credit_bytes / (2.0 * s.latency_us * 1e-6) / 1e9;
      if (credit_gbps < bw) {
        bw = std::max(1e-6, credit_gbps);
        L.credit_limited = true;
      }
    }
    L.bpc = std::max(1e-9, bw / freq_);
    L.prop = us_to_cycles(s.latency_us);
    links_.push_back(std::move(L));
    const int idx = (int)links_.size() - 1;
    link_idx_[s.id] = idx;
    return idx;
  }

  static void prune_credits(Link& L, uint64_t t) {
    while (!L.credits.empty() && L.credits.front().first <= t) {
      L.outstanding -= L.credits.front().second;
      L.credits.pop_front();
    }
    if (L.outstanding < 0) L.outstanding = 0;
  }

  void update_sender(Sender& S, uint64_t now) {
    if (S.pending_cnp != UINT64_MAX && now >= S.pending_cnp) {
      S.rate = std::max(params_.min_rate_frac, S.rate * (1.0 - params_.alpha / 2.0));
      ++S.cuts;
      S.pending_cnp = UINT64_MAX;
      S.last_ai = now;
      return;
    }
    const uint64_t step = us_to_cycles(params_.cnp_interval_us);
    if (step > 0 && now > S.last_ai + step) {
      const double steps = (double)(now - S.last_ai) / (double)step;
      S.rate = std::min(1.0, S.rate + params_.ai_rate_frac * steps);
      S.last_ai = now;
    }
  }

  static double hash_unit(int src, int dst, uint64_t pkt, size_t hop) {
    uint64_t seed = ((uint64_t)(src + 1) * 2654435761ull) ^ ((uint64_t)(dst + 1) * 40503ull) ^
                    (pkt * 97ull) ^ ((uint64_t)hop * 0x9E3779B97F4A7C15ull);
    seed ^= seed >> 33;
    seed *= 0xff51afd7ed558ccdull;
    seed ^= seed >> 33;
    return (double)(seed & 0xFFFFFFull) / (double)0x1000000ull;
  }

  double freq_;
  TopologyFabricParams params_;
  std::vector<Link> links_;
  std::unordered_map<std::string, int> link_idx_;
  std::map<std::pair<int, int>, Route> routes_;
  std::map<std::pair<int, int>, Sender> senders_;
  uint64_t requests_ = 0, packets_ = 0, tx_bytes_ = 0;
  uint64_t queue_cycles_ = 0, credit_stall_cycles_ = 0;
  uint64_t vc_queue_cycles_[2] = {0, 0};
  uint64_t ecn_marks_ = 0, cnp_sent_ = 0, pfc_frames_ = 0, pfc_pause_cycles_ = 0;
  uint64_t unrouted_ = 0, last_completion_ = 0;
  uint64_t atomic_reqs_ = 0, atomic_serialize_cycles_ = 0, atomic_exec_cycles_ = 0;
  std::map<std::pair<int, uint64_t>, uint64_t> atomic_slots_;  // (dst_gpu, line) -> busy_until cycle
};

}  // namespace hsim
