// hsim_io_engine.h — C++ accelerated die-aware flow/packet IO trace engine.
//
// Consumes an IO trace materialized from the versioned contracts
// (SystemTopology + MemRequestStream + FabricMessageStream -> routed flows) and runs
// the same flow-level FIFO / packet-level store-and-forward model as L1-memio
// (`modules/microarch/python/memio.py`), including link credit flow control,
// ECN/PFC metrics and DCQCN sender rate control.  Large packet traces can therefore
// be executed by the C++ binary (`heterosim_cpu --io-stream trace.json --io-out out.json`)
// without Python heap overhead.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace hsim_io {

// ---------------------------------------------------------------------------
// Minimal JSON reader (objects, arrays, numbers, strings, bool, null)
// ---------------------------------------------------------------------------
struct JVal {
  enum Type { NIL, BOOL, NUM, STR, ARR, OBJ } type = NIL;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;

  const JVal* get(const std::string& k) const {
    if (type != OBJ) return nullptr;
    auto it = obj.find(k);
    return it == obj.end() ? nullptr : &it->second;
  }
};

class JParser {
 public:
  explicit JParser(const std::string& text) : s_(text), n_(text.size()), i_(0) {}
  bool parse(JVal& out) {
    ws();
    if (!value(out)) return false;
    ws();
    return i_ == n_;
  }
  size_t position() const { return i_; }
 private:
  const std::string& s_;
  size_t n_, i_;
  void ws() {
    while (i_ < n_ && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
  }
  bool value(JVal& out) {
    ws();
    if (i_ >= n_) return false;
    const char c = s_[i_];
    if (c == '{') return object(out);
    if (c == '[') return array(out);
    if (c == '"') { out.type = JVal::STR; return string(out.str); }
    if (c == 't' && s_.compare(i_, 4, "true") == 0) { i_ += 4; out.type = JVal::BOOL; out.b = true; return true; }
    if (c == 'f' && s_.compare(i_, 5, "false") == 0) { i_ += 5; out.type = JVal::BOOL; out.b = false; return true; }
    if (c == 'n' && s_.compare(i_, 4, "null") == 0) { i_ += 4; out.type = JVal::NIL; return true; }
    char* endp = nullptr;
    const char* start = s_.c_str() + i_;
    double v = std::strtod(start, &endp);
    if (endp == start) return false;
    i_ += (size_t)(endp - start);
    out.type = JVal::NUM;
    out.num = v;
    return true;
  }
  bool string(std::string& out) {
    if (s_[i_] != '"') return false;
    ++i_;
    out.clear();
    while (i_ < n_) {
      char c = s_[i_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (i_ >= n_) return false;
        char e = s_[i_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (i_ + 4 > n_) return false;
            unsigned cp = 0;
            for (int k = 0; k < 4; ++k) {
              char h = s_[i_++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
              else return false;
            }
            if (cp < 128) out.push_back((char)cp);
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool array(JVal& out) {
    out.type = JVal::ARR;
    ++i_;
    ws();
    if (i_ < n_ && s_[i_] == ']') { ++i_; return true; }
    while (i_ < n_) {
      JVal v;
      if (!value(v)) return false;
      out.arr.push_back(std::move(v));
      ws();
      if (i_ >= n_) return false;
      if (s_[i_] == ',') { ++i_; continue; }
      if (s_[i_] == ']') { ++i_; return true; }
      return false;
    }
    return false;
  }
  bool object(JVal& out) {
    out.type = JVal::OBJ;
    ++i_;
    ws();
    if (i_ < n_ && s_[i_] == '}') { ++i_; return true; }
    while (i_ < n_) {
      ws();
      std::string key;
      if (i_ >= n_ || !string(key)) return false;
      ws();
      if (i_ >= n_ || s_[i_] != ':') return false;
      ++i_;
      JVal v;
      if (!value(v)) return false;
      out.obj[key] = std::move(v);
      ws();
      if (i_ >= n_) return false;
      if (s_[i_] == ',') { ++i_; continue; }
      if (s_[i_] == '}') { ++i_; return true; }
      return false;
    }
    return false;
  }
};

inline double jnum(const JVal* v, double d = 0.0) { return (v && v->type == JVal::NUM) ? v->num : d; }
inline std::string jstr(const JVal* v, const std::string& d = "") { return (v && v->type == JVal::STR) ? v->str : d; }
inline bool jbool(const JVal* v, bool d = false) {
  if (!v) return d;
  if (v->type == JVal::BOOL) return v->b;
  if (v->type == JVal::NUM) return v->num != 0.0;
  return d;
}

inline std::string jesc(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default: o.push_back(c); break;
    }
  }
  return o;
}

// ---------------------------------------------------------------------------
// Engine data structures
// ---------------------------------------------------------------------------
struct Edge {
  std::string link_id, kind, src, dst;
  double bw = 0.0, latency = 0.0, wire_eff = 1.0;
  int mtu = 4096;
  long long credit = 0;
  long long buffer_bytes = 0;
};

struct Flow {
  std::string flow_id, kind, protocol;
  long long size_bytes = 0;
  double ready_us = 0.0, extra_us = 0.0, coherence_us = 0.0;
  int phase = 0, src_gpu = 0, dst_gpu = 0;
  int pfc_priority = 0;
  std::vector<Edge> edges;
};

inline bool is_switch_die(const std::string& s) {
  return s.rfind("leaf", 0) == 0 || s.rfind("spine", 0) == 0;
}

struct Pkt {
  int flow_idx = -1;
  int pkt_idx = 0;
  int size = 0;
  double ready_us = 0.0;
  int hop = 0;
  std::map<int, double> arrival;
  double send_t = 0.0;
  bool ecn = false;
  bool cnp_sent = false;
  int prio = 0;
};

struct LinkState {
  Edge edge;
  double busy_us = 0.0, free_at = 0.0;
  long long tx_bytes = 0, inflight_bytes = 0, queue_bytes = 0, max_queue_bytes = 0;
  int num_flows = 0, packets = 0, credit_stalls = 0, ecn_marks = 0, cnp_sent = 0;
  int cnp_suppressed = 0, pfc_pause_frames = 0, pfc_watchdog_hits = 0;
  double queue_delay_sum = 0.0, max_queue_delay_us = 0.0, credit_stall_us = 0.0, pfc_pause_us = 0.0;
  double credit_block_start = -1.0, next_pfc_frame_us = 0.0;
  std::map<int, double> next_pfc_frame_by_prio;
  std::map<int, int> pfc_pause_frames_by_prio;
  std::string switch_die;
  bool serving = false;
  std::deque<Pkt*> queue;
};

struct PauseState {
  double until = 0.0, start = 0.0;
  bool watchdog_counted = false;
};

struct FlowState {
  int flow_idx = -1;
  int mtu = 1, n = 0;
  long long size = 0, sent_bytes = 0, inflight = 0;
  double ready = 0.0, next_send = 0.0;
  double rate = 0.0, max_rate = 0.0, min_rate = 0.0;
  double cwnd = 0.0, max_cwnd = 0.0, min_cwnd = 0.0;
  int next_pkt = 0;
  bool waiting = false;
  int rate_reductions = 0, cnp_received = 0, recoveries = 0;
  double last_reduce_us = -1e18, last_ai_us = -1e18, rtt_us = 1e-3, final_rate = 0.0;
  double next_cnp_allowed_us = -1e18;
  double alpha = 0.2, last_alpha_us = 0.0;
  int priority = 0;
  std::map<int, PauseState> pause;
  int qcn_state = 0;  // 0 active, 1 fast_recovery, 2 hyper_increase
  long long bc = 0;
  int ai_streak = 0;
  int fast_recovery_transitions = 0, fast_recovery_exits = 0;
  int active_increase_steps = 0, hyper_increase_entries = 0, hyper_increase_steps = 0;
};

struct DcqcnCfg {
  bool enabled = false;
  double alpha = 0.5, min_rate_frac = 0.15, ai_rate_frac = 0.02, cnp_interval_us = 1.0;
  int cwnd_init_bytes = 262144, min_cwnd_bytes = 16384;
  double alpha_init = 0.2, alpha_g = 0.125, alpha_decay_interval_us = 4.0, cnp_suppress_us = 0.25;
  std::string ecn_mode = "probabilistic";
  double ecn_min_us = 0.0, ecn_max_us = 0.0, ecn_max_prob = 0.5;
  int pfc_enable = 1;
  double pfc_quantum_us = 0.5, pfc_watchdog_us = 2.0;
  bool qcn_state_machine = true;
  long long fast_recovery_bytes = 65536;
  int hyper_increase_rounds = 3;
  double hyper_increase_ai_mult = 2.0;
  bool pfc_priority_aware = true, pfc_deadlock_detect = true;
  long long pfc_headroom_bytes = 0, shared_buffer_pool_bytes = 67108864;
};

struct Params {
  double ecn_delay_us = 5.0, pfc_delay_us = 50.0;
  long long max_packets = 200000;
  DcqcnCfg dcqcn;
  // Authoritative switch-die ids (review M-5).  Empty => fall back to the leaf*/spine* heuristic.
  std::set<std::string> switch_dies;
};

struct SimResult {
  double makespan_us = 0.0;
  long long num_packets = 0;
  bool packet_mode_fallback = false;
  std::vector<double> flow_latencies;
  // flow_ends rendered directly to JSON fragments later
  struct FlowEnd {
    int flow_idx = -1;
    double end_us = 0.0, latency_us = 0.0;
  };
  std::vector<FlowEnd> flow_ends;
  std::vector<LinkState> links;
  bool dcqcn_enabled = false;
  int rate_reductions = 0, cnp_received = 0, rate_recoveries = 0, flows_congested = 0;
  int total_cnp_sent = 0, cnp_suppressed = 0, pfc_pause_frames = 0, pfc_watchdog_hits = 0;
  double avg_rate_drop_pct = 0.0, max_rate_drop_pct = 0.0, min_final_rate_gbps = 0.0;
  std::map<std::string, double> final_rate_gbps;
  // round 3: QCN timer state machine + PFC priority/deadlock/switch shared buffer
  int fast_recovery_transitions = 0, fast_recovery_exits = 0;
  int active_increase_steps = 0, hyper_increase_entries = 0, hyper_increase_steps = 0;
  int pfc_xoff_frames = 0, pfc_xon_frames = 0;
  int pfc_deadlock_events = 0, pfc_deadlock_watchdog_breaks = 0;
  double pfc_deadlock_cycles = 0.0;
  int switch_count = 0;
  long long switch_buffer_peak_bytes = 0;
  int switch_buffer_headroom_hits = 0, switch_buffer_pool_hits = 0;
  std::map<int, int> pfc_pause_frames_by_priority;
  std::set<int> pfc_priorities_seen;
};

inline double effective_bw(const Edge& e, bool* credit_limited = nullptr) {
  double bw = e.bw;
  if (e.credit > 0) {
    const double lat = std::max(1e-3, e.latency);
    const double credit_gbps = (double)e.credit / (2.0 * lat * 1e-6) / 1e9;
    if (credit_gbps < bw) {
      if (credit_limited) *credit_limited = true;
      return std::max(1e-6, credit_gbps);
    }
  }
  if (credit_limited) *credit_limited = false;
  return bw;
}

inline std::vector<LinkState> run_flow_mode(const std::vector<Flow>& flows, const Params& P, SimResult& R) {
  std::vector<LinkState> states;
  std::unordered_map<std::string, int> idx;
  R.flow_latencies.clear();
  R.flow_ends.clear();
  R.makespan_us = 0.0;
  long long n_pkt = 0;
  for (int fi = 0; fi < (int)flows.size(); ++fi) {
    const Flow& f = flows[fi];
    double cursor = f.ready_us + f.extra_us;
    const double size = (double)f.size_bytes;
    for (const Edge& e : f.edges) {
      int si;
      auto it = idx.find(e.link_id);
      if (it == idx.end()) {
        si = (int)states.size();
        LinkState st;
        st.edge = e;
        states.push_back(st);
        idx[e.link_id] = si;
      } else {
        si = it->second;
      }
      LinkState& st = states[si];
      bool cred_lim = false;
      const double bw = effective_bw(e, &cred_lim);
      const double service = bw > 0 ? size / (bw * 1000.0) : 0.0;
      const double start = std::max(cursor, st.free_at);
      const double delay = std::max(0.0, start - cursor);
      if (delay > 0.0) {
        st.queue_delay_sum += delay;
        if (delay > st.max_queue_delay_us) st.max_queue_delay_us = delay;
        if (delay > P.ecn_delay_us) st.ecn_marks++;
        if (delay > P.pfc_delay_us) st.pfc_pause_us += delay;
      }
      if (cred_lim) {
        const double base_bw = std::max(1e-9, e.bw);
        const double base_service = base_bw > 0 ? size / (base_bw * 1000.0) : 0.0;
        st.credit_stalls++;
        st.credit_stall_us += std::max(0.0, service - base_service) + delay;
      }
      st.free_at = start + service;
      st.busy_us += service;
      st.tx_bytes += f.size_bytes;
      st.num_flows++;
      st.packets++;
      st.max_queue_bytes = std::max(st.max_queue_bytes, delay > 0.0 ? f.size_bytes : 0LL);
      cursor = start + service + e.latency;
    }
    const double end = cursor;
    const double lat = f.edges.empty() ? 0.0 : std::max(0.0, end - f.ready_us);
    R.flow_latencies.push_back(lat);
    R.flow_ends.push_back({fi, end, lat});
    if (end > R.makespan_us) R.makespan_us = end;
  }
  (void)n_pkt;
  R.links = states;
  // Flow-level mode does not instantiate packets (matches Python metadata.num_packets == 0).
  R.num_packets = 0;
  R.packet_mode_fallback = false;
  R.dcqcn_enabled = false;
  return states;
}

struct Ev {
  double t = 0.0;
  uint64_t seq = 0;
  int type = 0;  // 0 FLOW_SEND, 1 ARRIVE, 2 DEPART, 3 CREDIT, 4 ACK, 5 CNP
  int a = 0, b = 0;
  Pkt* pkt = nullptr;
};
struct EvCmp {
  bool operator()(const Ev& x, const Ev& y) const {
    if (x.t != y.t) return x.t > y.t;
    return x.seq > y.seq;
  }
};

inline double hash_unit(int flow_idx, int pkt_idx, int hop) {
  uint64_t seed = ((uint64_t)(flow_idx + 1) * 2654435761ull + (uint64_t)pkt_idx * 40503ull + (uint64_t)hop * 97ull) & 0x7FFFFFFFull;
  uint64_t h = (seed * 1103515245ull + 12345ull) & 0x7FFFFFFFull;
  return (double)(h % 100000ull) / 100000.0;
}

inline double ecn_probability(double delay_us, double ecn_delay_us, const DcqcnCfg& D) {
  if (delay_us <= ecn_delay_us) return 0.0;
  if (D.ecn_mode == "threshold") return 1.0;
  double emin = D.ecn_min_us > 0.0 ? D.ecn_min_us : ecn_delay_us;
  double emax = D.ecn_max_us;
  if (emax <= emin) emax = emin + std::max(1e-6, std::fabs(emin) * 3.0);
  double x = std::min(1.0, std::max(0.0, (delay_us - emin) / std::max(1e-12, emax - emin)));
  return std::min(1.0, std::max(0.0, D.ecn_max_prob * x));
}

inline void run_packet_mode(const std::vector<Flow>& flows, const Params& P, SimResult& R) {
  const DcqcnCfg& D = P.dcqcn;
  const bool use_dcqcn = D.enabled;
  R.flow_latencies.assign(flows.size(), 0.0);
  R.flow_ends.clear();

  // Compute packet counts and fall back if too large.
  struct PlanItem { int fi; int mtu; int n; };
  std::vector<PlanItem> plan;
  long long total_pkts = 0;
  for (int fi = 0; fi < (int)flows.size(); ++fi) {
    const Flow& f = flows[fi];
    if (f.edges.empty()) { plan.push_back({fi, 0, 0}); continue; }
    int mtu = 4096;
    for (const Edge& e : f.edges) mtu = std::min(mtu, std::max(1, e.mtu));
    const int n = std::max(1, (int)std::ceil((double)f.size_bytes / (double)mtu));
    plan.push_back({fi, mtu, n});
    total_pkts += n;
  }
  R.num_packets = total_pkts;
  if (total_pkts > P.max_packets) {
    // Caller falls back to Python flow mode when `packet_mode_fallback` is reported.
    R.packet_mode_fallback = true;
    R.makespan_us = 0.0;
    return;
  }

  const bool qsm = D.qcn_state_machine;
  const long long fast_recovery_bytes = std::max(1LL, D.fast_recovery_bytes);
  const int hyper_rounds = std::max(1, D.hyper_increase_rounds);
  const double hyper_mult = D.hyper_increase_ai_mult;
  const bool prio_aware = D.pfc_priority_aware;
  const bool deadlock_detect = D.pfc_deadlock_detect;
  const long long headroom_bytes = std::max(0LL, D.pfc_headroom_bytes);
  const long long shared_pool = std::max(0LL, D.shared_buffer_pool_bytes);
  const bool pfc_on = D.pfc_enable != 0;

  std::vector<LinkState> links;
  std::unordered_map<std::string, int> link_idx;
  auto is_switch = [&](const std::string& id) -> bool {
    if (!P.switch_dies.empty()) return P.switch_dies.count(id) > 0;
    return is_switch_die(id);
  };
  auto get_link = [&](const Edge& e) -> int {
    auto it = link_idx.find(e.link_id);
    if (it != link_idx.end()) return it->second;
    int si = (int)links.size();
    LinkState st;
    st.edge = e;
    if (is_switch(e.src)) st.switch_die = e.src;
    else if (is_switch(e.dst)) st.switch_die = e.dst;
    links.push_back(st);
    link_idx[e.link_id] = si;
    return si;
  };

  std::vector<FlowState> states(flows.size());
  for (const auto& pi : plan) {
    const Flow& f = flows[pi.fi];
    if (pi.n == 0) continue;
    FlowState& st = states[pi.fi];
    st.flow_idx = pi.fi;
    st.mtu = pi.mtu;
    st.n = pi.n;
    st.size = f.size_bytes;
    st.ready = f.ready_us + f.extra_us;
    st.next_send = st.ready;
    st.priority = f.pfc_priority;
    double path_bw = 1e30;
    double lat_sum = 0.0;
    for (const Edge& e : f.edges) {
      double bw = effective_bw(e);
      if (bw < path_bw) path_bw = bw;
      lat_sum += e.latency;
    }
    path_bw = std::max(1e-6, path_bw);
    st.rate = st.max_rate = path_bw;
    st.min_rate = std::max(1e-6, path_bw * D.min_rate_frac);
    double cwnd0 = (double)std::max(pi.mtu, D.cwnd_init_bytes);
    cwnd0 = std::max((double)pi.mtu, std::min(cwnd0, (double)std::max(pi.mtu, (int)f.size_bytes)));
    st.cwnd = cwnd0;
    st.max_cwnd = (double)std::max(pi.mtu, (int)f.size_bytes);
    st.min_cwnd = (double)std::max(pi.mtu, D.min_cwnd_bytes);
    st.rtt_us = std::max(1e-3, 2.0 * lat_sum);
    st.final_rate = path_bw;
    st.next_cnp_allowed_us = -1e18;
    st.alpha = D.alpha_init;
    st.last_alpha_us = st.ready;
    st.qcn_state = 0;
    st.bc = 0;
    st.ai_streak = 0;
  }

  std::priority_queue<Ev, std::vector<Ev>, EvCmp> heap;
  uint64_t seq = 0;
  auto push = [&](double t, int type, int a, int b, Pkt* pkt) {
    Ev ev; ev.t = t; ev.seq = ++seq; ev.type = type; ev.a = a; ev.b = b; ev.pkt = pkt;
    heap.push(ev);
  };
  std::deque<Pkt> pkt_pool;
  std::vector<std::vector<double>> flow_pkt_ends(flows.size());
  std::vector<std::vector<int>> flow_routes(flows.size());
  for (int fi = 0; fi < (int)flows.size(); ++fi) {
    flow_routes[fi].reserve(flows[fi].edges.size());
    for (const Edge& e : flows[fi].edges) flow_routes[fi].push_back(get_link(e));
  }
  for (const auto& pi : plan) {
    if (pi.n > 0) push(states[pi.fi].ready, 0, pi.fi, 0, nullptr);
  }

  // ---- PFC / QCN / switch shared-buffer state ---------------------------------
  struct SwState {
    long long used = 0, peak = 0;
    std::map<int, long long> used_by_prio;
    int headroom_hits = 0, pool_hits = 0, xoff_total = 0, xon_total = 0;
    std::map<int, int> xoff, xon;
    std::set<int> active;
  };
  std::map<std::string, SwState> sw_state;
  double deadlock_since = -1.0, deadlock_cycles = 0.0;
  int deadlock_events = 0, deadlock_watchdog_breaks = 0, pfc_xoff_frames = 0, pfc_xon_frames = 0;
  std::set<std::string> deadlock_flows;

  auto pause_of = [](FlowState& fs, int pr) -> PauseState& {
    return fs.pause[pr];
  };

  auto detect_deadlock = [&](double now) {
    if (!deadlock_detect) return;
    std::map<std::pair<int, int>, std::set<std::pair<int, int>>> adj;
    struct FE { std::pair<int, int> a, b; std::string fid; };
    std::vector<FE> fedges;
    for (int fi = 0; fi < (int)flows.size(); ++fi) {
      FlowState& st = states[fi];
      if (st.n <= 0) continue;
      int pr = prio_aware ? st.priority : 0;
      auto it = st.pause.find(pr);
      if (it == st.pause.end() || it->second.until <= now + 1e-12) continue;
      int a = flows[fi].src_gpu, b = flows[fi].dst_gpu;
      if (a == b) continue;
      adj[{pr, a}].insert({pr, b});
      fedges.push_back({{pr, a}, {pr, b}, flows[fi].flow_id});
    }
    std::set<std::pair<int, int>> cyc_nodes;
    std::map<std::pair<int, int>, int> color;
    std::function<void(std::pair<int, int>, std::vector<std::pair<int, int>>&)> dfs;
    dfs = [&](std::pair<int, int> u, std::vector<std::pair<int, int>>& stack) {
      color[u] = 1;
      stack.push_back(u);
      auto it = adj.find(u);
      if (it != adj.end()) {
        for (const auto& v : it->second) {
          int c = color.count(v) ? color[v] : 0;
          if (c == 1) {
            auto pos = std::find(stack.begin(), stack.end(), v);
            if (pos != stack.end()) cyc_nodes.insert(pos, stack.end());
          } else if (c == 0) {
            dfs(v, stack);
          }
        }
      }
      stack.pop_back();
      color[u] = 2;
    };
    for (const auto& kv : adj) {
      int c = color.count(kv.first) ? color[kv.first] : 0;
      if (c == 0) {
        std::vector<std::pair<int, int>> stack;
        dfs(kv.first, stack);
      }
    }
    std::set<std::string> in_cycle;
    for (const auto& fe : fedges) {
      if (cyc_nodes.count(fe.a) && cyc_nodes.count(fe.b)) in_cycle.insert(fe.fid);
    }
    if (!in_cycle.empty()) {
      deadlock_flows.insert(in_cycle.begin(), in_cycle.end());
      if (deadlock_since < 0.0) {
        deadlock_since = now;
        deadlock_events++;
      }
    } else if (deadlock_since >= 0.0) {
      deadlock_cycles += std::max(0.0, now - deadlock_since);
      deadlock_since = -1.0;
    }
  };

  std::function<void(FlowState&, LinkState&, int, double)> apply_pause;
  apply_pause = [&](FlowState& fs, LinkState& st, int pr, double now) {
    const double quantum = std::max(0.0, D.pfc_quantum_us);
    const double watchdog = std::max(quantum, D.pfc_watchdog_us);
    if (quantum <= 0.0) return;
    auto nit = st.next_pfc_frame_by_prio.find(pr);
    const double nxt = (nit != st.next_pfc_frame_by_prio.end()) ? nit->second : 0.0;
    if (now < nxt - 1e-12) return;
    st.next_pfc_frame_by_prio[pr] = now + quantum;
    PauseState& p = pause_of(fs, pr);
    if (p.until <= now + 1e-12) {
      p.start = now;
      p.watchdog_counted = false;
    }
    const double old_until = p.until;
    double new_until = std::max(old_until, now + quantum);
    if (new_until - p.start > watchdog + 1e-12) {
      if (!p.watchdog_counted) {
        st.pfc_watchdog_hits++;
        p.watchdog_counted = true;
        if (deadlock_flows.count(flows[fs.flow_idx].flow_id)) deadlock_watchdog_breaks++;
      }
      new_until = p.start + watchdog;
    }
    const double added = std::max(0.0, new_until - std::max(now, old_until));
    if (added > 0.0) {
      st.pfc_pause_frames++;
      st.pfc_pause_us += added;
      st.pfc_pause_frames_by_prio[pr]++;
      p.until = std::max(old_until, new_until);
      detect_deadlock(now);
    }
  };

  auto try_start = [&](LinkState& st, double now) {
    while (!st.serving && !st.queue.empty()) {
      Pkt* pkt = st.queue.front();
      const int psz = pkt->size;
      const long long cred = st.edge.credit;
      const bool need_credit = (cred > 0 && st.inflight_bytes > 0 && st.inflight_bytes + psz > cred);
      if (need_credit) {
        if (st.credit_block_start < 0.0) st.credit_block_start = now;
        return;
      }
      if (st.credit_block_start >= 0.0) {
        st.credit_stalls++;
        st.credit_stall_us += std::max(0.0, now - st.credit_block_start);
        st.credit_block_start = -1.0;
      }
      st.queue.pop_front();
      st.queue_bytes = std::max(0LL, st.queue_bytes - psz);
      // switch shared buffer release (on dequeue) + xon check
      if (!st.switch_die.empty()) {
        SwState& sw = sw_state[st.switch_die];
        const int pr = prio_aware ? pkt->prio : 0;
        sw.used = std::max(0LL, sw.used - psz);
        sw.used_by_prio[pr] = std::max(0LL, sw.used_by_prio[pr] - psz);
        if (sw.active.count(pr)) {
          const bool still_head = headroom_bytes > 0 &&
              sw.used_by_prio[pr] > static_cast<long long>(static_cast<double>(headroom_bytes) * 0.8);
          const bool still_pool = shared_pool > 0 &&
              sw.used > static_cast<long long>(static_cast<double>(shared_pool) * 0.8);
          if (!still_head && !still_pool) {
            sw.active.erase(pr);
            sw.xon[pr]++;
            sw.xon_total++;
            pfc_xon_frames++;
          }
        }
      }
      const int hop = pkt->hop;
      auto it = pkt->arrival.find(hop);
      const double arrival = (it != pkt->arrival.end()) ? it->second : now;
      const double delay = std::max(0.0, now - arrival);
      st.queue_delay_sum += delay;
      if (delay > st.max_queue_delay_us) st.max_queue_delay_us = delay;
      if (delay > P.ecn_delay_us) {
        const double p_ecn = ecn_probability(delay, P.ecn_delay_us, D);
        bool mark = p_ecn >= 1.0;
        if (p_ecn > 0.0 && p_ecn < 1.0) {
          mark = hash_unit(pkt->flow_idx, pkt->pkt_idx, hop) < p_ecn;
        }
        if (mark) {
          st.ecn_marks++;
          if (use_dcqcn && !pkt->cnp_sent) {
            FlowState& fs = states[pkt->flow_idx];
            if (now >= fs.next_cnp_allowed_us - 1e-12) {
              pkt->cnp_sent = true;
              pkt->ecn = true;
              st.cnp_sent++;
              fs.next_cnp_allowed_us = now + D.cnp_suppress_us;
              const double cnp_delay = std::max(1e-3, st.edge.latency > 0.0 ? st.edge.latency : 1e-3);
              push(now + cnp_delay, 5, pkt->flow_idx, 0, pkt);
            } else {
              st.cnp_suppressed++;
            }
          }
        }
      }
      if (delay > P.pfc_delay_us && pfc_on) {
        FlowState& fs = states[pkt->flow_idx];
        const int pr = prio_aware ? fs.priority : 0;
        apply_pause(fs, st, pr, now);
      }
      const double bw = effective_bw(st.edge);
      const double service = bw > 0.0 ? psz / (bw * 1000.0) : 0.0;
      st.serving = true;
      st.inflight_bytes += psz;
      st.busy_us += service;
      st.tx_bytes += psz;
      st.packets++;
      push(now + service, 2, hop, 0, pkt);
      return;
    }
  };

  auto flow_send = [&](int fi, double now) {
    FlowState& st = states[fi];
    if (st.n <= 0 || st.next_pkt >= st.n) return;
    if (now < st.next_send - 1e-12) { push(st.next_send, 0, fi, 0, nullptr); return; }
    const int pr = prio_aware ? st.priority : 0;
    auto pit = st.pause.find(pr);
    const double p_until = (pit != st.pause.end()) ? pit->second.until : 0.0;
    if (now < p_until - 1e-12) {
      push(std::max(p_until, st.next_send), 0, fi, 0, nullptr);
      return;
    }
    if (pit != st.pause.end() && p_until > 0.0 && now >= p_until - 1e-12) {
      pit->second.start = 0.0;
      pit->second.watchdog_counted = false;
    }
    const long long remaining = st.size - st.sent_bytes;
    if (remaining <= 0) return;
    const int psz = (int)std::min((long long)st.mtu, remaining);
    if (use_dcqcn && st.inflight > 0 && st.inflight + psz > (long long)st.cwnd) {
      st.waiting = true;
      return;
    }
    st.waiting = false;
    Pkt pkt;
    pkt.flow_idx = fi;
    pkt.pkt_idx = st.next_pkt;
    pkt.size = psz;
    pkt.ready_us = st.ready;
    pkt.hop = 0;
    pkt.send_t = now;
    pkt.prio = st.priority;
    pkt_pool.push_back(pkt);
    Pkt* pp = &pkt_pool.back();
    st.next_pkt++;
    st.sent_bytes += psz;
    if (qsm) {
      st.bc += psz;
      if (st.qcn_state == 1 && st.bc >= fast_recovery_bytes) {
        st.qcn_state = 0;
        st.fast_recovery_exits++;
        st.ai_streak = 0;
      }
    }
    if (use_dcqcn) {
      st.inflight += psz;
      const double spacing = (double)psz / (std::max(1e-9, st.rate) * 1000.0);
      st.next_send = now + std::max(0.0, spacing);
    } else {
      st.next_send = now;
    }
    push(now, 1, 0, 0, pp);
    if (st.next_pkt < st.n) push(st.next_send, 0, fi, 0, nullptr);
  };

  auto wake = [&](int fi, double now) {
    FlowState& st = states[fi];
    if (!st.waiting || st.next_pkt >= st.n) return;
    st.waiting = false;
    const int pr = prio_aware ? st.priority : 0;
    auto pit = st.pause.find(pr);
    const double pu = (pit != st.pause.end()) ? pit->second.until : 0.0;
    push(std::max({now, st.next_send, pu}), 0, fi, 0, nullptr);
  };

  while (!heap.empty()) {
    Ev ev = heap.top();
    heap.pop();
    const double t = ev.t;
    if (ev.type == 0) {  // FLOW_SEND
      flow_send(ev.a, t);
      continue;
    }
    if (ev.type == 5) {  // CNP
      Pkt* pkt = ev.pkt;
      FlowState& st = states[pkt->flow_idx];
      st.cnp_received++;
      const double g = D.alpha_g;
      const double iv = D.alpha_decay_interval_us;
      if (iv > 0.0 && t > st.last_alpha_us + 1e-12) {
        const int n_iv = (int)std::floor((t - st.last_alpha_us) / iv);
        if (n_iv > 0) {
          st.alpha *= std::pow(1.0 - g, n_iv);
          st.last_alpha_us += n_iv * iv;
        }
      }
      if (qsm && st.qcn_state != 1) {
        st.qcn_state = 1;
        st.fast_recovery_transitions++;
        st.bc = 0;
        st.ai_streak = 0;
      }
      if (t - st.last_reduce_us >= D.cnp_interval_us - 1e-12) {
        st.alpha = (1.0 - g) * st.alpha + g;
        st.last_alpha_us = t;
        const double factor = std::max(0.05, 1.0 - st.alpha * 0.5);
        st.rate = std::max(st.min_rate, st.rate * factor);
        st.cwnd = std::max(st.min_cwnd, st.cwnd * factor);
        st.last_reduce_us = t;
        st.rate_reductions++;
        st.final_rate = st.rate;
      }
      continue;
    }
    if (ev.type == 4) {  // ACK
      Pkt* pkt = ev.pkt;
      FlowState& st = states[pkt->flow_idx];
      st.inflight = std::max(0LL, st.inflight - (long long)pkt->size);
      if (use_dcqcn && t - st.last_ai_us >= st.rtt_us) {
        st.last_ai_us = t;
        const double g = D.alpha_g;
        const double iv = D.alpha_decay_interval_us;
        if (iv > 0.0 && t > st.last_alpha_us + 1e-12) {
          const int n_iv = (int)std::floor((t - st.last_alpha_us) / iv);
          if (n_iv > 0) {
            st.alpha *= std::pow(1.0 - g, n_iv);
            st.last_alpha_us += n_iv * iv;
          }
        }
        double ai_step = st.max_rate * D.ai_rate_frac * 0.25;
        if (qsm) {
          if (st.qcn_state == 2) {
            ai_step *= hyper_mult;
            st.hyper_increase_steps++;
          } else if (st.qcn_state == 0) {
            st.active_increase_steps++;
            st.ai_streak++;
            if (st.ai_streak >= hyper_rounds) {
              st.qcn_state = 2;
              st.hyper_increase_entries++;
            }
          }
        }
        const double old_cwnd = st.cwnd, old_rate = st.rate;
        st.cwnd = std::min(st.max_cwnd, st.cwnd + st.mtu);
        st.rate = std::min(st.max_rate, st.rate + ai_step);
        st.final_rate = st.rate;
        if (st.cwnd != old_cwnd || st.rate != old_rate) st.recoveries++;
      }
      if (st.waiting) wake(pkt->flow_idx, t);
      continue;
    }
    if (ev.type == 3) {  // CREDIT
      LinkState& st = links[ev.a];
      st.inflight_bytes = std::max(0LL, st.inflight_bytes - (long long)ev.b);
      try_start(st, t);
      continue;
    }
    Pkt* pkt = ev.pkt;
    const int hop = ev.a;
    const int li = flow_routes[pkt->flow_idx][hop];
    LinkState& st = links[li];
    if (ev.type == 1) {  // ARRIVE
      pkt->hop = hop;
      pkt->arrival[hop] = t;
      st.queue.push_back(pkt);
      st.queue_bytes += pkt->size;
      if (st.queue_bytes > st.max_queue_bytes) st.max_queue_bytes = st.queue_bytes;
      if (!st.switch_die.empty()) {
        SwState& sw = sw_state[st.switch_die];
        const int pr = prio_aware ? states[pkt->flow_idx].priority : 0;
        sw.used += pkt->size;
        sw.used_by_prio[pr] += pkt->size;
        if (sw.used > sw.peak) sw.peak = sw.used;
        if (pfc_on) {
          const bool hit_head = headroom_bytes > 0 && sw.used_by_prio[pr] > headroom_bytes;
          const bool hit_pool = shared_pool > 0 && sw.used > shared_pool;
          if (hit_head) sw.headroom_hits++;
          if (hit_pool) sw.pool_hits++;
          if ((hit_head || hit_pool) && !sw.active.count(pr)) {
            sw.active.insert(pr);
            sw.xoff[pr]++;
            sw.xoff_total++;
            pfc_xoff_frames++;
            FlowState& fs = states[pkt->flow_idx];
            apply_pause(fs, st, prio_aware ? pr : 0, t);
          }
        }
      }
      st.num_flows++;
      try_start(st, t);
    } else if (ev.type == 2) {  // DEPART
      const double lat = st.edge.latency;
      st.serving = false;
      const int psz = pkt->size;
      push(t + lat, 3, li, psz, nullptr);
      const double next_t = t + lat;
      const std::vector<int>& route = flow_routes[pkt->flow_idx];
      if (hop + 1 < (int)route.size()) {
        push(next_t, 1, hop + 1, 0, pkt);
      } else {
        flow_pkt_ends[pkt->flow_idx].push_back(next_t);
        if (use_dcqcn) push(next_t, 4, pkt->flow_idx, 0, pkt);
      }
      try_start(st, t);
    }
  }

  R.makespan_us = 0.0;
  R.flow_ends.clear();
  for (int fi = 0; fi < (int)flows.size(); ++fi) {
    const Flow& f = flows[fi];
    const bool has_edges = !f.edges.empty();
    double end = f.ready_us;
    if (!flow_pkt_ends[fi].empty()) {
      end = *std::max_element(flow_pkt_ends[fi].begin(), flow_pkt_ends[fi].end());
    } else if (!has_edges) {
      end = f.ready_us;
    } else {
      end = f.ready_us + f.extra_us;
    }
    const double lat = has_edges ? std::max(0.0, end - f.ready_us) : 0.0;
    R.flow_latencies[fi] = lat;
    R.flow_ends.push_back({fi, end, lat});
    if (end > R.makespan_us) R.makespan_us = end;
  }
  if (deadlock_detect && deadlock_since >= 0.0) {
    deadlock_cycles += std::max(0.0, R.makespan_us - deadlock_since);
  }

  // DCQCN telemetry
  R.dcqcn_enabled = use_dcqcn;
  double drop_sum = 0.0, drop_max = 0.0;
  int active = 0;
  double min_final = 1e30;
  for (int fi = 0; fi < (int)states.size(); ++fi) {
    const FlowState& st = states[fi];
    if (st.n <= 0) continue;
    active++;
    R.rate_reductions += st.rate_reductions;
    R.cnp_received += st.cnp_received;
    R.rate_recoveries += st.recoveries;
    if (st.rate_reductions > 0) R.flows_congested++;
    const double drop = 100.0 * (1.0 - st.final_rate / std::max(1e-12, st.max_rate));
    drop_sum += drop;
    if (drop > drop_max) drop_max = drop;
    if (st.final_rate < min_final) min_final = st.final_rate;
    R.final_rate_gbps[flows[fi].flow_id] = st.final_rate;
    R.fast_recovery_transitions += st.fast_recovery_transitions;
    R.fast_recovery_exits += st.fast_recovery_exits;
    R.active_increase_steps += st.active_increase_steps;
    R.hyper_increase_entries += st.hyper_increase_entries;
    R.hyper_increase_steps += st.hyper_increase_steps;
    R.pfc_priorities_seen.insert(st.priority);
  }
  R.total_cnp_sent = 0; R.cnp_suppressed = 0; R.pfc_pause_frames = 0; R.pfc_watchdog_hits = 0;
  R.pfc_pause_frames_by_priority.clear();
  for (const auto& l : links) {
    R.total_cnp_sent += l.cnp_sent;
    R.cnp_suppressed += l.cnp_suppressed;
    R.pfc_pause_frames += l.pfc_pause_frames;
    R.pfc_watchdog_hits += l.pfc_watchdog_hits;
    for (const auto& kv : l.pfc_pause_frames_by_prio) R.pfc_pause_frames_by_priority[kv.first] += kv.second;
  }
  R.avg_rate_drop_pct = active > 0 ? drop_sum / active : 0.0;
  R.max_rate_drop_pct = drop_max;
  R.min_final_rate_gbps = active > 0 ? min_final : 0.0;
  R.pfc_xoff_frames = pfc_xoff_frames;
  R.pfc_xon_frames = pfc_xon_frames;
  R.pfc_deadlock_events = deadlock_events;
  R.pfc_deadlock_cycles = deadlock_cycles;
  R.pfc_deadlock_watchdog_breaks = deadlock_watchdog_breaks;
  R.switch_count = (int)sw_state.size();
  R.switch_buffer_peak_bytes = 0;
  R.switch_buffer_headroom_hits = 0;
  R.switch_buffer_pool_hits = 0;
  for (const auto& kv : sw_state) {
    R.switch_buffer_peak_bytes = std::max(R.switch_buffer_peak_bytes, kv.second.peak);
    R.switch_buffer_headroom_hits += kv.second.headroom_hits;
    R.switch_buffer_pool_hits += kv.second.pool_hits;
  }
  R.links = links;
}

inline void write_result_json(const std::string& path, const std::vector<Flow>& flows,
                              const Params& P, const SimResult& R, const std::string& fidelity) {
  std::ofstream o(path, std::ios::binary);
  if (!o) return;
  o << std::setprecision(12);
  o << "{\n";
  o << "  \"engine\": \"cpp\",\n";
  o << "  \"fidelity\": \"" << jesc(fidelity) << "\",\n";
  o << "  \"makespan_us\": " << R.makespan_us << ",\n";
  o << "  \"num_packets\": " << R.num_packets << ",\n";
  o << "  \"packet_mode_fallback\": " << (R.packet_mode_fallback ? "true" : "false") << ",\n";
  o << "  \"flow_latencies\": [";
  for (size_t i = 0; i < R.flow_latencies.size(); ++i) {
    if (i) o << ", ";
    o << R.flow_latencies[i];
  }
  o << "],\n  \"flow_ends\": [\n";
  for (size_t i = 0; i < R.flow_ends.size(); ++i) {
    const auto& fe = R.flow_ends[i];
    const Flow& f = flows[fe.flow_idx];
    o << "    {\"flow_id\": \"" << jesc(f.flow_id) << "\", \"end_us\": " << fe.end_us
      << ", \"latency_us\": " << fe.latency_us
      << ", \"kind\": \"" << jesc(f.kind) << "\", \"phase\": " << f.phase
      << ", \"src_gpu\": " << f.src_gpu << ", \"dst_gpu\": " << f.dst_gpu
      << ", \"size_bytes\": " << f.size_bytes
      << ", \"protocol\": \"" << jesc(f.protocol) << "\""
      << ", \"coherence_us\": " << f.coherence_us
      << ", \"extra_us\": " << f.extra_us << "}";
    if (i + 1 < R.flow_ends.size()) o << ",";
    o << "\n";
  }
  o << "  ],\n  \"links\": [\n";
  for (size_t i = 0; i < R.links.size(); ++i) {
    const LinkState& st = R.links[i];
    const Edge& e = st.edge;
    o << "    {\"edge\": {\"link_id\": \"" << jesc(e.link_id) << "\", \"kind\": \"" << jesc(e.kind)
      << "\", \"src\": \"" << jesc(e.src) << "\", \"dst\": \"" << jesc(e.dst)
      << "\", \"bandwidth_gbps\": " << e.bw << ", \"latency_us\": " << e.latency
      << ", \"mtu_bytes\": " << e.mtu << ", \"credit_bytes\": " << e.credit
      << ", \"buffer_bytes\": " << e.buffer_bytes << "}"
      << ", \"busy_us\": " << st.busy_us << ", \"tx_bytes\": " << st.tx_bytes
      << ", \"num_flows\": " << st.num_flows << ", \"packets\": " << st.packets
      << ", \"queue_delay_sum\": " << st.queue_delay_sum
      << ", \"max_queue_delay_us\": " << st.max_queue_delay_us
      << ", \"credit_stalls\": " << st.credit_stalls
      << ", \"credit_stall_us\": " << st.credit_stall_us
      << ", \"ecn_marks\": " << st.ecn_marks << ", \"cnp_sent\": " << st.cnp_sent
      << ", \"cnp_suppressed\": " << st.cnp_suppressed
      << ", \"pfc_pause_us\": " << st.pfc_pause_us
      << ", \"pfc_pause_frames\": " << st.pfc_pause_frames
      << ", \"pfc_watchdog_hits\": " << st.pfc_watchdog_hits
      << ", \"max_queue_bytes\": " << st.max_queue_bytes << "}";
    if (i + 1 < R.links.size()) o << ",";
    o << "\n";
  }
  o << "  ],\n  \"dcqcn\": {\"enabled\": " << (R.dcqcn_enabled ? "true" : "false")
    << (R.packet_mode_fallback ? ", \"fallback_to_flow\": true" : "")
    << ", \"alpha\": " << P.dcqcn.alpha
    << ", \"alpha_init\": " << P.dcqcn.alpha_init << ", \"alpha_g\": " << P.dcqcn.alpha_g
    << ", \"ecn_mode\": \"" << jesc(P.dcqcn.ecn_mode) << "\""
    << ", \"ecn_max_prob\": " << P.dcqcn.ecn_max_prob
    << ", \"cnp_suppress_us\": " << P.dcqcn.cnp_suppress_us
    << ", \"pfc_enable\": " << (P.dcqcn.pfc_enable ? "true" : "false")
    << ", \"pfc_quantum_us\": " << P.dcqcn.pfc_quantum_us
    << ", \"pfc_watchdog_us\": " << P.dcqcn.pfc_watchdog_us
    << ", \"min_rate_frac\": " << P.dcqcn.min_rate_frac
    << ", \"cwnd_init_bytes\": " << P.dcqcn.cwnd_init_bytes << ", \"cnp_interval_us\": " << P.dcqcn.cnp_interval_us
    << ", \"rate_reductions\": " << R.rate_reductions << ", \"cnp_received\": " << R.cnp_received
    << ", \"rate_recoveries\": " << R.rate_recoveries << ", \"flows_congested\": " << R.flows_congested
    << ", \"total_cnp_sent\": " << R.total_cnp_sent
    << ", \"cnp_suppressed\": " << R.cnp_suppressed
    << ", \"pfc_pause_frames\": " << R.pfc_pause_frames
    << ", \"pfc_watchdog_hits\": " << R.pfc_watchdog_hits
    << ", \"avg_rate_drop_pct\": " << R.avg_rate_drop_pct
    << ", \"max_rate_drop_pct\": " << R.max_rate_drop_pct
    << ", \"min_final_rate_gbps\": " << R.min_final_rate_gbps
    << ", \"qcn_state_machine\": " << (P.dcqcn.qcn_state_machine ? "true" : "false")
    << ", \"fast_recovery_bytes\": " << P.dcqcn.fast_recovery_bytes
    << ", \"hyper_increase_rounds\": " << P.dcqcn.hyper_increase_rounds
    << ", \"hyper_increase_ai_mult\": " << P.dcqcn.hyper_increase_ai_mult
    << ", \"fast_recovery_transitions\": " << R.fast_recovery_transitions
    << ", \"fast_recovery_exits\": " << R.fast_recovery_exits
    << ", \"active_increase_steps\": " << R.active_increase_steps
    << ", \"hyper_increase_entries\": " << R.hyper_increase_entries
    << ", \"hyper_increase_steps\": " << R.hyper_increase_steps
    << ", \"pfc_priority_aware\": " << (P.dcqcn.pfc_priority_aware ? "true" : "false")
    << ", \"pfc_headroom_bytes\": " << P.dcqcn.pfc_headroom_bytes
    << ", \"shared_buffer_pool_bytes\": " << P.dcqcn.shared_buffer_pool_bytes
    << ", \"pfc_priorities_seen\": [";
  { bool f1 = true; for (int pr : R.pfc_priorities_seen) { if (!f1) o << ", "; f1 = false; o << pr; } }
  o << "], \"pfc_pause_frames_by_priority\": {";
  { bool f1 = true; for (const auto& kv : R.pfc_pause_frames_by_priority) {
      if (!f1) { o << ", "; }
      f1 = false;
      o << "\"" << kv.first << "\": " << kv.second; } }
  o << "}\n    , \"pfc_xoff_frames\": " << R.pfc_xoff_frames
    << ", \"pfc_xon_frames\": " << R.pfc_xon_frames
    << ", \"pfc_deadlock_events\": " << R.pfc_deadlock_events
    << ", \"pfc_deadlock_cycles\": " << R.pfc_deadlock_cycles
    << ", \"pfc_deadlock_watchdog_breaks\": " << R.pfc_deadlock_watchdog_breaks
    << ", \"switch_count\": " << R.switch_count
    << ", \"switch_buffer_peak_bytes\": " << R.switch_buffer_peak_bytes
    << ", \"switch_buffer_headroom_hits\": " << R.switch_buffer_headroom_hits
    << ", \"switch_buffer_pool_hits\": " << R.switch_buffer_pool_hits
    << ", \"final_rate_gbps\": {";
  bool first = true;
  for (const auto& kv : R.final_rate_gbps) {
    if (!first) o << ", ";
    first = false;
    o << "\"" << jesc(kv.first) << "\": " << kv.second;
  }
  o << "}}\n}\n";
}

inline bool load_trace(const std::string& path, std::vector<Flow>& flows, Params& P, std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { err = "cannot open IO trace: " + path; return false; }
  std::ostringstream ss;
  ss << in.rdbuf();
  JVal root;
  const std::string text = ss.str();
  JParser parser(text);
  if (!parser.parse(root) || root.type != JVal::OBJ) {
    const size_t p = parser.position();
    std::ostringstream em;
    em << "invalid IO trace JSON at byte " << p << " near: "
       << text.substr(p > 24 ? p - 24 : 0, 64);
    err = em.str();
    return false;
  }
  const JVal* pj = root.get("params");
  if (pj && pj->type == JVal::OBJ) {
    P.ecn_delay_us = jnum(pj->get("ecn_delay_us"), P.ecn_delay_us);
    P.pfc_delay_us = jnum(pj->get("pfc_delay_us"), P.pfc_delay_us);
    P.max_packets = (long long)jnum(pj->get("max_packets"), (double)P.max_packets);
    const JVal* sdj = pj->get("switch_dies");
    if (sdj && sdj->type == JVal::ARR) {
      P.switch_dies.clear();
      for (const JVal& x : sdj->arr) if (x.type == JVal::STR) P.switch_dies.insert(x.str);
    }
    const JVal* dj = pj->get("dcqcn");
    if (dj && dj->type == JVal::OBJ) {
      P.dcqcn.enabled = jbool(dj->get("enabled"), false);
      P.dcqcn.alpha = jnum(dj->get("alpha"), P.dcqcn.alpha);
      P.dcqcn.min_rate_frac = jnum(dj->get("min_rate_frac"), P.dcqcn.min_rate_frac);
      P.dcqcn.ai_rate_frac = jnum(dj->get("ai_rate_frac"), P.dcqcn.ai_rate_frac);
      P.dcqcn.cnp_interval_us = jnum(dj->get("cnp_interval_us"), P.dcqcn.cnp_interval_us);
      P.dcqcn.cwnd_init_bytes = (int)jnum(dj->get("cwnd_init_bytes"), P.dcqcn.cwnd_init_bytes);
      P.dcqcn.min_cwnd_bytes = (int)jnum(dj->get("min_cwnd_bytes"), P.dcqcn.min_cwnd_bytes);
      P.dcqcn.alpha_init = jnum(dj->get("alpha_init"), P.dcqcn.alpha_init);
      P.dcqcn.alpha_g = jnum(dj->get("alpha_g"), P.dcqcn.alpha_g);
      P.dcqcn.alpha_decay_interval_us = jnum(dj->get("alpha_decay_interval_us"), P.dcqcn.alpha_decay_interval_us);
      P.dcqcn.cnp_suppress_us = jnum(dj->get("cnp_suppress_us"), P.dcqcn.cnp_suppress_us);
      P.dcqcn.ecn_mode = jstr(dj->get("ecn_mode"), P.dcqcn.ecn_mode);
      P.dcqcn.ecn_min_us = jnum(dj->get("ecn_min_us"), P.dcqcn.ecn_min_us);
      P.dcqcn.ecn_max_us = jnum(dj->get("ecn_max_us"), P.dcqcn.ecn_max_us);
      P.dcqcn.ecn_max_prob = jnum(dj->get("ecn_max_prob"), P.dcqcn.ecn_max_prob);
      P.dcqcn.pfc_enable = jbool(dj->get("pfc_enable"), P.dcqcn.pfc_enable != 0) ? 1 : 0;
      P.dcqcn.pfc_quantum_us = jnum(dj->get("pfc_quantum_us"), P.dcqcn.pfc_quantum_us);
      P.dcqcn.pfc_watchdog_us = jnum(dj->get("pfc_watchdog_us"), P.dcqcn.pfc_watchdog_us);
      P.dcqcn.qcn_state_machine = jbool(dj->get("qcn_state_machine"), P.dcqcn.qcn_state_machine);
      P.dcqcn.fast_recovery_bytes = (long long)jnum(dj->get("fast_recovery_bytes"), (double)P.dcqcn.fast_recovery_bytes);
      P.dcqcn.hyper_increase_rounds = (int)jnum(dj->get("hyper_increase_rounds"), P.dcqcn.hyper_increase_rounds);
      P.dcqcn.hyper_increase_ai_mult = jnum(dj->get("hyper_increase_ai_mult"), P.dcqcn.hyper_increase_ai_mult);
      P.dcqcn.pfc_priority_aware = jbool(dj->get("pfc_priority_aware"), P.dcqcn.pfc_priority_aware);
      P.dcqcn.pfc_deadlock_detect = jbool(dj->get("pfc_deadlock_detect"), P.dcqcn.pfc_deadlock_detect);
      P.dcqcn.pfc_headroom_bytes = (long long)jnum(dj->get("pfc_headroom_bytes"), (double)P.dcqcn.pfc_headroom_bytes);
      P.dcqcn.shared_buffer_pool_bytes = (long long)jnum(dj->get("shared_buffer_pool_bytes"), (double)P.dcqcn.shared_buffer_pool_bytes);
    }
  }
  const JVal* fl = root.get("flows");
  if (!fl || fl->type != JVal::ARR) { err = "IO trace missing flows[]"; return false; }
  flows.clear();
  for (const JVal& fj : fl->arr) {
    if (fj.type != JVal::OBJ) continue;
    Flow f;
    f.flow_id = jstr(fj.get("flow_id"));
    f.kind = jstr(fj.get("kind"));
    f.protocol = jstr(fj.get("protocol"));
    f.size_bytes = (long long)jnum(fj.get("size_bytes"), 0.0);
    f.ready_us = jnum(fj.get("ready_us"), 0.0);
    f.extra_us = jnum(fj.get("extra_us"), 0.0);
    f.coherence_us = jnum(fj.get("coherence_us"), 0.0);
    f.phase = (int)jnum(fj.get("phase"), 0.0);
    f.src_gpu = (int)jnum(fj.get("src_gpu"), 0.0);
    f.dst_gpu = (int)jnum(fj.get("dst_gpu"), 0.0);
    f.pfc_priority = (int)jnum(fj.get("pfc_priority"), 0.0);
    const JVal* ej = fj.get("edges");
    if (ej && ej->type == JVal::ARR) {
      for (const JVal& e : ej->arr) {
        if (e.type != JVal::OBJ) continue;
        Edge ed;
        ed.link_id = jstr(e.get("link_id"));
        ed.kind = jstr(e.get("kind"));
        ed.src = jstr(e.get("src"));
        ed.dst = jstr(e.get("dst"));
        ed.bw = jnum(e.get("bandwidth_gbps"), 0.0);
        ed.latency = jnum(e.get("latency_us"), 0.0);
        ed.wire_eff = jnum(e.get("wire_efficiency"), 1.0);
        ed.mtu = (int)jnum(e.get("mtu_bytes"), 4096.0);
        ed.credit = (long long)jnum(e.get("credit_bytes"), 0.0);
        ed.buffer_bytes = (long long)jnum(e.get("buffer_bytes"), 0.0);
        f.edges.push_back(ed);
      }
    }
    flows.push_back(std::move(f));
  }
  return true;
}

inline int run_io_trace_file(const std::string& in_path, const std::string& fidelity,
                             const std::string& out_path, long long max_packets_override = -1) {
  std::vector<Flow> flows;
  Params P;
  std::string err;
  if (!load_trace(in_path, flows, P, err)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }
  if (max_packets_override > 0) P.max_packets = max_packets_override;
  SimResult R;
  bool fallback = false;
  if (fidelity == "packet") {
    run_packet_mode(flows, P, R);
    if (R.packet_mode_fallback) {
      // Honour requested packet fidelity only when within budget; otherwise report fallback
      // and run flow mode so the caller still gets a usable timing.
      fallback = true;
      SimResult RF;
      run_flow_mode(flows, P, RF);
      RF.packet_mode_fallback = true;
      RF.num_packets = R.num_packets;
      R = RF;
    }
  } else {
    run_flow_mode(flows, P, R);
  }
  std::string out = out_path.empty() ? (in_path + ".out.json") : out_path;
  write_result_json(out, flows, P, R, fidelity);
  std::printf("C++ IO engine: %zu flows, %lld packets, makespan %.3f us%s -> %s\n",
              flows.size(), R.num_packets, R.makespan_us,
              fallback ? " (packet fallback to flow)" : "", out.c_str());
  return 0;
}

}  // namespace hsim_io
