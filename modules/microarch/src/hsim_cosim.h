// hsim_cosim.h — joint cycle-timeline compute / communication co-simulation engine.
//
// Consumes a co-sim trace whose compute tasks carry cycle-derived durations
// (`cycles / freq_ghz / 1000` us) and whose fabric flows may be launched at task start
// (true compute/comm overlap) or task end, with task/flow dependency gating.
//
// Round 3 additions (mirrors modules/microarch/python/cosim.py):
//   - kernel memory-scoreboard coupling: a task may list `wait_flows` (+ `load_issue_us`);
//     those flows are released at `task_start + load_issue_us` and the task cannot retire
//     until all waited flows complete; the excess over the base compute duration is
//     accounted as scoreboard stall;
//   - shared cycle clock (`params.clock == "cycle"`): all event timestamps are quantized
//     onto the integer GPU clock grid `1 / (freq_ghz * 1000)` us, matching the kernel /
//     memory-backend shared `SharedCycleClock` cycle domain.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "hsim_io_engine.h"

namespace hsim_cosim {

using hsim_io::Edge;
using hsim_io::JVal;
using hsim_io::JParser;
using hsim_io::jnum;
using hsim_io::jstr;
using hsim_io::jbool;
using hsim_io::jesc;
using hsim_io::effective_bw;
using hsim_io::LinkState;

struct CosimTask {
  std::string task_id;
  int gpu = 0;
  double duration_us = 0.0;
  std::vector<std::string> depends_on;
  std::vector<std::string> flows_start;
  std::vector<std::string> flows_end;
  std::vector<std::string> wait_flows;
  double load_issue_us = 0.0;
};

struct CosimFlow {
  std::string flow_id, kind, protocol;
  int phase = 0, src_gpu = 0, dst_gpu = 0;
  long long size_bytes = 0;
  double ready_us = 0.0, extra_us = 0.0, coherence_us = 0.0;
  std::vector<std::string> depends_on;
  bool attached = false;
  std::vector<Edge> edges;
};

struct CosimParams {
  bool cycle_clock = false;
  double freq_ghz = 2.1;
};

struct CosimResult {
  double total_us = 0.0;
  double compute_busy_us = 0.0, compute_active_us = 0.0, compute_span_us = 0.0;
  double comm_span_us = 0.0, comm_active_us = 0.0;
  double overlap_us = 0.0, comm_exposed_us = 0.0, compute_only_us = 0.0;
  double serial_us = 0.0, speedup = 0.0;
  std::vector<double> task_start, task_end, task_base_end;
  std::vector<char> task_stalled;
  std::vector<double> flow_start, flow_end, flow_latency, flow_release;
  std::vector<LinkState> links;
  double timeline_origin_us = 0.0, timeline_end_us = 0.0;
  int scoreboard_stalls = 0;
  double scoreboard_stall_us = 0.0;
  bool cycle_clock = false;
  double freq_ghz = 2.1;
};

struct CEv {
  double t = 0.0;
  uint64_t seq = 0;
  int type = 0;  // 0 FLOW_LAUNCH, 1 FLOW_DONE, 2 TASK_DONE, 3 RELEASE
  int idx = 0;
};
struct CEvCmp {
  bool operator()(const CEv& a, const CEv& b) const {
    if (a.t != b.t) return a.t > b.t;
    return a.seq > b.seq;
  }
};

inline void merge_intervals(std::vector<std::pair<double, double>> iv,
                            double& total_len, std::vector<std::pair<double, double>>& merged) {
  total_len = 0.0;
  merged.clear();
  std::vector<std::pair<double, double>> clean;
  for (auto& p : iv) {
    double a = std::max(0.0, p.first), b = p.second;
    if (b > a) clean.push_back({a, b});
  }
  std::sort(clean.begin(), clean.end());
  for (auto& p : clean) {
    if (merged.empty() || p.first > merged.back().second + 1e-12) merged.push_back(p);
    else merged.back().second = std::max(merged.back().second, p.second);
  }
  for (auto& p : merged) total_len += p.second - p.first;
}

inline double intersection_len(const std::vector<std::pair<double, double>>& a,
                               const std::vector<std::pair<double, double>>& b) {
  size_t i = 0, j = 0;
  double total = 0.0;
  while (i < a.size() && j < b.size()) {
    const double lo = std::max(a[i].first, b[j].first);
    const double hi = std::min(a[i].second, b[j].second);
    if (hi > lo) total += hi - lo;
    if (a[i].second < b[j].second) ++i; else ++j;
  }
  return total;
}

inline bool load_cosim_trace(const std::string& path, std::vector<CosimTask>& tasks,
                             std::vector<CosimFlow>& flows, std::string& err,
                             CosimParams* params = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { err = "cannot open co-sim trace: " + path; return false; }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  JVal root;
  JParser parser(text);
  if (!parser.parse(root) || root.type != JVal::OBJ) {
    err = "invalid co-sim trace JSON near byte " + std::to_string(parser.position());
    return false;
  }
  if (params) {
    const JVal* pj = root.get("params");
    if (pj && pj->type == JVal::OBJ) {
      params->cycle_clock = (jstr(pj->get("clock"), "us") == "cycle");
      params->freq_ghz = std::max(1e-6, jnum(pj->get("freq_ghz"), 2.1));
    }
  }
  tasks.clear();
  const JVal* tj = root.get("compute_tasks");
  if (tj && tj->type == JVal::ARR) {
    for (const JVal& t : tj->arr) {
      if (t.type != JVal::OBJ) continue;
      CosimTask ct;
      ct.task_id = jstr(t.get("task_id"));
      ct.gpu = (int)jnum(t.get("gpu"), 0.0);
      ct.duration_us = jnum(t.get("duration_us"), 0.0);
      if (ct.duration_us <= 0.0) {
        const double cyc = jnum(t.get("cycles"), 0.0);
        const double f = jnum(t.get("freq_ghz"), 2.1);
        if (cyc > 0.0) ct.duration_us = cyc / (std::max(1e-6, f) * 1000.0);
      }
      ct.load_issue_us = std::max(0.0, jnum(t.get("load_issue_us"), 0.0));
      const JVal* d = t.get("depends_on");
      if (d && d->type == JVal::ARR) for (const auto& x : d->arr) ct.depends_on.push_back(x.str);
      const JVal* fs = t.get("flows_start");
      if (fs && fs->type == JVal::ARR) for (const auto& x : fs->arr) ct.flows_start.push_back(x.str);
      const JVal* fe = t.get("flows_end");
      if (fe && fe->type == JVal::ARR) for (const auto& x : fe->arr) ct.flows_end.push_back(x.str);
      const JVal* wf = t.get("wait_flows");
      if (wf && wf->type == JVal::ARR) for (const auto& x : wf->arr) ct.wait_flows.push_back(x.str);
      tasks.push_back(std::move(ct));
    }
  }
  flows.clear();
  const JVal* fj = root.get("flows");
  if (fj && fj->type == JVal::ARR) {
    for (const JVal& f : fj->arr) {
      if (f.type != JVal::OBJ) continue;
      CosimFlow cf;
      cf.flow_id = jstr(f.get("flow_id"));
      cf.kind = jstr(f.get("kind"));
      cf.protocol = jstr(f.get("protocol"));
      cf.phase = (int)jnum(f.get("phase"), 0.0);
      cf.src_gpu = (int)jnum(f.get("src_gpu"), 0.0);
      cf.dst_gpu = (int)jnum(f.get("dst_gpu"), 0.0);
      cf.size_bytes = (long long)jnum(f.get("size_bytes"), 0.0);
      cf.ready_us = jnum(f.get("ready_us"), 0.0);
      cf.extra_us = jnum(f.get("extra_us"), 0.0);
      cf.coherence_us = jnum(f.get("coherence_us"), 0.0);
      cf.attached = jbool(f.get("attached"), false);
      const JVal* dep = f.get("depends_on");
      if (dep && dep->type == JVal::ARR) for (const auto& x : dep->arr) cf.depends_on.push_back(x.str);
      const JVal* ej = f.get("edges");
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
          cf.edges.push_back(ed);
        }
      }
      flows.push_back(std::move(cf));
    }
  }
  return true;
}

inline bool run_cosim(const std::vector<CosimTask>& tasks, const std::vector<CosimFlow>& flows,
                      CosimResult& R, std::string& err, const CosimParams& P = CosimParams()) {
  const int nt = (int)tasks.size(), nf = (int)flows.size();
  const bool cycle_clock = P.cycle_clock;
  const double freq_ghz = std::max(1e-6, P.freq_ghz);
  const double cyc_per_us = freq_ghz * 1000.0;
  auto Q = [&](double x) -> double {
    if (!cycle_clock) return x;
    return std::floor(x * cyc_per_us + 0.5) / cyc_per_us;
  };
  R.cycle_clock = cycle_clock;
  R.freq_ghz = freq_ghz;
  std::unordered_map<std::string, int> task_idx, flow_idx;
  for (int i = 0; i < nt; ++i) task_idx[tasks[i].task_id] = i;
  for (int i = 0; i < nf; ++i) flow_idx[flows[i].flow_id] = i;
  std::vector<int> t_state(nt, 0), f_state(nf, 0);
  std::vector<char> t_waiting(nt, 0), t_stalled(nt, 0);
  R.task_start.assign(nt, 0.0); R.task_end.assign(nt, 0.0); R.task_base_end.assign(nt, 0.0);
  R.task_stalled.assign(nt, 0);
  R.flow_start.assign(nf, 0.0); R.flow_end.assign(nf, 0.0); R.flow_latency.assign(nf, 0.0); R.flow_release.assign(nf, 0.0);
  std::unordered_map<int, int> gpu_busy;
  std::unordered_set<std::string> done_ids, release_req;
  std::unordered_map<int, double> release_at;
  std::vector<LinkState> links;
  std::unordered_map<std::string, int> link_idx;
  auto get_link = [&](const Edge& e) -> int {
    auto it = link_idx.find(e.link_id);
    if (it != link_idx.end()) return it->second;
    int si = (int)links.size();
    LinkState st;
    st.edge = e;
    links.push_back(st);
    link_idx[e.link_id] = si;
    return si;
  };
  auto deps_done = [&](const std::vector<std::string>& deps) -> bool {
    for (const auto& d : deps) if (!done_ids.count(d)) return false;
    return true;
  };
  std::priority_queue<CEv, std::vector<CEv>, CEvCmp> heap;
  uint64_t seq = 0;
  auto push = [&](double t, int type, int idx) {
    CEv ev; ev.t = Q(t); ev.seq = ++seq; ev.type = type; ev.idx = idx;
    heap.push(ev);
  };

  std::function<void(double)> try_release_flows;
  std::function<void(double)> try_start_tasks;
  std::function<void(int, double)> finish_task;
  std::function<void(const std::string&, double)> schedule_release;
  std::function<void(double)> finish_waiters;

  schedule_release = [&](const std::string& fid, double at) {
    auto it = flow_idx.find(fid);
    if (it == flow_idx.end()) return;
    int fi = it->second;
    if (f_state[fi] != 0) return;
    auto ra = release_at.find(fi);
    if (ra != release_at.end() && ra->second <= at) return;
    release_at[fi] = at;
    push(at, 3, fi);
  };

  try_release_flows = [&](double now) {
    for (int i = 0; i < nf; ++i) {
      if (f_state[i] != 0) continue;
      const CosimFlow& f = flows[i];
      if (f.attached && !release_req.count(f.flow_id)) continue;
      if (!deps_done(f.depends_on)) continue;
      f_state[i] = 1;
      push(std::max(now, f.ready_us), 0, i);
    }
  };

  finish_task = [&](int i, double t) {
    t_state[i] = 2;
    R.task_end[i] = t;
    const int gpu = tasks[i].gpu;
    auto it = gpu_busy.find(gpu);
    if (it != gpu_busy.end() && it->second == i) gpu_busy.erase(it);
    done_ids.insert(tasks[i].task_id);
    const double stall = std::max(0.0, t - R.task_base_end[i]);
    if (stall > 1e-9) {
      t_stalled[i] = 1;
      R.task_stalled[i] = 1;
      R.scoreboard_stalls++;
      R.scoreboard_stall_us += stall;
    }
    for (const auto& fid : tasks[i].flows_end) schedule_release(fid, t);
    try_start_tasks(t);
    try_release_flows(t);
  };

  try_start_tasks = [&](double now) {
    bool changed = true;
    while (changed) {
      changed = false;
      for (int i = 0; i < nt; ++i) {
        if (t_state[i] != 0) continue;
        const CosimTask& t = tasks[i];
        if (gpu_busy.count(t.gpu)) continue;
        if (!deps_done(t.depends_on)) continue;
        bool earlier_pending = false;
        for (int j = 0; j < i; ++j) {
          if (t_state[j] == 0 && tasks[j].gpu == t.gpu) { earlier_pending = true; break; }
        }
        if (earlier_pending) continue;
        t_state[i] = 1;
        R.task_start[i] = now;
        R.task_base_end[i] = Q(now + t.duration_us);
        gpu_busy[t.gpu] = i;
        push(R.task_base_end[i], 2, i);
        for (const auto& fid : t.flows_start) schedule_release(fid, now);
        for (const auto& fid : t.wait_flows) schedule_release(fid, now + t.load_issue_us);
        changed = true;
      }
    }
  };

  finish_waiters = [&](double now) {
    bool again = true;
    while (again) {
      again = false;
      for (int i = 0; i < nt; ++i) {
        if (t_state[i] != 1 || !t_waiting[i]) continue;
        if (now < R.task_base_end[i] - 1e-9) continue;
        bool all_done = true;
        for (const auto& w : tasks[i].wait_flows) {
          if (!done_ids.count(w)) { all_done = false; break; }
        }
        if (all_done) {
          t_waiting[i] = 0;
          finish_task(i, std::max(now, R.task_base_end[i]));
          again = true;
          break;
        }
      }
    }
  };

  try_release_flows(0.0);
  try_start_tasks(0.0);
  try_release_flows(0.0);

  while (!heap.empty()) {
    CEv ev = heap.top();
    heap.pop();
    const double t = ev.t;
    if (ev.type == 0) {  // FLOW_LAUNCH
      if (f_state[ev.idx] != 1) continue;
      const CosimFlow& f = flows[ev.idx];
      f_state[ev.idx] = 2;
      const double ready = f.ready_us;
      double cursor = std::max(t, ready + f.extra_us);
      R.flow_release[ev.idx] = Q(std::max(t, ready));
      const double size = (double)f.size_bytes;
      bool has_first = false;
      double first_start = t;
      for (const Edge& e : f.edges) {
        LinkState& st = links[get_link(e)];
        const double bw = effective_bw(e);
        const double service = bw > 0.0 ? size / (bw * 1000.0) : 0.0;
        const double start = std::max(cursor, st.free_at);
        const double delay = std::max(0.0, start - cursor);
        if (delay > 0.0) {
          st.queue_delay_sum += delay;
          if (delay > st.max_queue_delay_us) st.max_queue_delay_us = delay;
        }
        if (!has_first) { first_start = start; has_first = true; }
        st.free_at = start + service;
        st.busy_us += service;
        st.tx_bytes += f.size_bytes;
        st.num_flows++;
        st.packets++;
        cursor = start + service + e.latency;
      }
      R.flow_start[ev.idx] = Q(has_first ? first_start : t);
      R.flow_end[ev.idx] = Q(cursor);
      R.flow_latency[ev.idx] = f.edges.empty() ? 0.0 : std::max(0.0, R.flow_end[ev.idx] - ready);
      push(R.flow_end[ev.idx], 1, ev.idx);
    } else if (ev.type == 3) {  // RELEASE
      auto ra = release_at.find(ev.idx);
      if (ev.idx < nf && ra != release_at.end() && ra->second <= t + 1e-9) {
        release_req.insert(flows[ev.idx].flow_id);
        try_release_flows(t);
      }
    } else if (ev.type == 2) {  // TASK_DONE (base compute end; gated by wait_flows)
      if (t_state[ev.idx] != 1) continue;
      bool waiting = false;
      for (const auto& w : tasks[ev.idx].wait_flows) {
        if (!done_ids.count(w)) { waiting = true; break; }
      }
      if (waiting) { t_waiting[ev.idx] = 1; continue; }
      finish_task(ev.idx, std::max(t, R.task_base_end[ev.idx]));
    } else if (ev.type == 1) {  // FLOW_DONE
      if (f_state[ev.idx] != 2) continue;
      f_state[ev.idx] = 3;
      done_ids.insert(flows[ev.idx].flow_id);
      finish_waiters(t);
      try_start_tasks(t);
      try_release_flows(t);
    }
  }

  std::vector<std::string> unresolved;
  for (int i = 0; i < nt; ++i) if (t_state[i] != 2) unresolved.push_back(tasks[i].task_id);
  for (int i = 0; i < nf; ++i) if (f_state[i] != 3) unresolved.push_back(flows[i].flow_id);
  if (!unresolved.empty()) {
    std::ostringstream em;
    em << "co-sim unresolved tasks/flows (" << unresolved.size() << "), first: ";
    for (size_t i = 0; i < unresolved.size() && i < 6; ++i) em << unresolved[i] << " ";
    err = em.str();
    return false;
  }

  std::vector<std::pair<double, double>> comp_iv, comm_iv;
  double compute_busy = 0.0, serial_comm = 0.0;
  double t_end_max = 0.0, t_start_min = 1e30;
  for (int i = 0; i < nt; ++i) {
    comp_iv.push_back({R.task_start[i], R.task_end[i]});
    compute_busy += std::max(0.0, R.task_end[i] - R.task_start[i]);
    t_end_max = std::max(t_end_max, R.task_end[i]);
    t_start_min = std::min(t_start_min, R.task_start[i]);
  }
  double f_end_max = 0.0, f_start_min = 1e30;
  for (int i = 0; i < nf; ++i) {
    comm_iv.push_back({R.flow_start[i], R.flow_end[i]});
    serial_comm += R.flow_latency[i];
    f_end_max = std::max(f_end_max, R.flow_end[i]);
    f_start_min = std::min(f_start_min, R.flow_start[i]);
  }
  double comp_len = 0.0, comm_len = 0.0;
  std::vector<std::pair<double, double>> comp_u, comm_u;
  merge_intervals(comp_iv, comp_len, comp_u);
  merge_intervals(comm_iv, comm_len, comm_u);
  const double overlap = intersection_len(comp_u, comm_u);
  const double total = std::max(t_end_max, f_end_max);
  R.total_us = total;
  R.compute_busy_us = compute_busy;
  R.compute_active_us = comp_len;
  R.compute_span_us = nt > 0 ? std::max(0.0, t_end_max - t_start_min) : 0.0;
  R.comm_active_us = comm_len;
  R.comm_span_us = nf > 0 ? std::max(0.0, f_end_max - f_start_min) : 0.0;
  R.overlap_us = overlap;
  R.comm_exposed_us = std::max(0.0, comm_len - overlap);
  R.compute_only_us = std::max(0.0, comp_len - overlap);
  R.serial_us = compute_busy + serial_comm;
  R.speedup = total > 0.0 ? R.serial_us / total : 0.0;
  double origin = 0.0;
  if (nt > 0 || nf > 0) {
    origin = std::min(0.0, std::min(t_start_min, f_start_min));
  }
  R.timeline_origin_us = origin;
  R.timeline_end_us = total;
  std::sort(links.begin(), links.end(), [](const LinkState& a, const LinkState& b) {
    if (a.busy_us != b.busy_us) return a.busy_us > b.busy_us;
    return a.edge.link_id < b.edge.link_id;
  });
  R.links = links;
  return true;
}

inline void write_cosim_json(const std::string& path, const std::vector<CosimTask>& tasks,
                             const std::vector<CosimFlow>& flows, const CosimResult& R) {
  std::ofstream o(path, std::ios::binary);
  if (!o) return;
  o << std::setprecision(12);
  o << "{\n  \"engine\": \"cpp\",\n";
  o << "  \"total_us\": " << R.total_us << ",\n";
  o << "  \"compute_busy_us\": " << R.compute_busy_us << ",\n";
  o << "  \"compute_active_us\": " << R.compute_active_us << ",\n";
  o << "  \"compute_span_us\": " << R.compute_span_us << ",\n";
  o << "  \"comm_span_us\": " << R.comm_span_us << ",\n";
  o << "  \"comm_active_us\": " << R.comm_active_us << ",\n";
  o << "  \"overlap_us\": " << R.overlap_us << ",\n";
  o << "  \"comm_exposed_us\": " << R.comm_exposed_us << ",\n";
  o << "  \"compute_only_us\": " << R.compute_only_us << ",\n";
  o << "  \"serial_us\": " << R.serial_us << ",\n";
  o << "  \"speedup\": " << R.speedup << ",\n";
  o << "  \"flow_latencies\": [";
  for (size_t i = 0; i < R.flow_latency.size(); ++i) { if (i) o << ", "; o << R.flow_latency[i]; }
  o << "],\n  \"tasks\": [\n";
  for (size_t i = 0; i < tasks.size(); ++i) {
    const double stall = std::max(0.0, R.task_end[i] - R.task_base_end[i]);
    o << "    {\"task_id\": \"" << jesc(tasks[i].task_id) << "\", \"gpu\": " << tasks[i].gpu
      << ", \"start_us\": " << R.task_start[i] << ", \"end_us\": " << R.task_end[i]
      << ", \"duration_us\": " << (R.task_end[i] - R.task_start[i])
      << ", \"base_end_us\": " << R.task_base_end[i]
      << ", \"stall_us\": " << stall
      << ", \"stalled\": " << (R.task_stalled[i] ? "true" : "false") << "}";
    if (i + 1 < tasks.size()) o << ",";
    o << "\n";
  }
  o << "  ],\n  \"flows\": [\n";
  for (size_t i = 0; i < flows.size(); ++i) {
    o << "    {\"flow_id\": \"" << jesc(flows[i].flow_id) << "\", \"start_us\": " << R.flow_start[i]
      << ", \"end_us\": " << R.flow_end[i] << ", \"latency_us\": " << R.flow_latency[i]
      << ", \"size_bytes\": " << flows[i].size_bytes << ", \"src_gpu\": " << flows[i].src_gpu
      << ", \"dst_gpu\": " << flows[i].dst_gpu << ", \"release_us\": " << R.flow_release[i] << "}";
    if (i + 1 < flows.size()) o << ",";
    o << "\n";
  }
  o << "  ],\n  \"link_metrics\": [\n";
  for (size_t i = 0; i < R.links.size(); ++i) {
    const LinkState& st = R.links[i];
    const Edge& e = st.edge;
    o << "    {\"link_id\": \"" << jesc(e.link_id) << "\", \"kind\": \"" << jesc(e.kind)
      << "\", \"src\": \"" << jesc(e.src) << "\", \"dst\": \"" << jesc(e.dst)
      << "\", \"tx_bytes\": " << st.tx_bytes << ", \"busy_us\": " << st.busy_us
      << ", \"utilization_pct\": " << (R.total_us > 0.0 ? std::min(100.0, 100.0 * st.busy_us / R.total_us) : 0.0)
      << ", \"num_flows\": " << st.num_flows << ", \"num_packets\": " << st.packets
      << ", \"avg_queue_delay_us\": " << (st.num_flows > 0 ? st.queue_delay_sum / st.num_flows : 0.0)
      << ", \"max_queue_delay_us\": " << st.max_queue_delay_us
      << ", \"credit_stalls\": 0, \"credit_stall_us\": 0.0"
      << ", \"ecn_marks\": " << st.ecn_marks
      << ", \"cnp_sent\": 0, \"cnp_suppressed\": 0, \"pfc_pause_us\": 0.0"
      << ", \"pfc_pause_frames\": 0, \"pfc_watchdog_hits\": 0"
      << ", \"max_queue_bytes\": " << st.max_queue_bytes
      << ", \"bandwidth_gbps\": " << e.bw << ", \"buffer_bytes\": " << e.buffer_bytes << "}";
    if (i + 1 < R.links.size()) o << ",";
    o << "\n";
  }
  o << "  ],\n  \"bottlenecks\": [\n";
  size_t nb = 0;
  for (const auto& st : R.links) {
    if (nb >= 5 || st.busy_us <= 0.0) continue;
    if (nb) o << ",\n";
    const double util = R.total_us > 0.0 ? std::min(100.0, 100.0 * st.busy_us / R.total_us) : 0.0;
    o << "    \"" << jesc(st.edge.link_id) << " (" << jesc(st.edge.kind) << ") util=" << util << "%\"";
    ++nb;
  }
  const long long total_cycles = R.cycle_clock ? (long long)std::llround(R.total_us * R.freq_ghz * 1000.0) : -1;
  o << "\n  ],\n  \"metadata\": {\"engine\": \"cpp\", \"compute_tasks\": " << tasks.size()
    << ", \"flows\": " << flows.size()
    << ", \"timeline_origin_us\": " << R.timeline_origin_us
    << ", \"timeline_end_us\": " << R.timeline_end_us
    << ", \"clock\": \"" << (R.cycle_clock ? "cycle" : "us") << "\""
    << ", \"freq_ghz\": " << R.freq_ghz
    << ", \"total_cycles\": " << (R.cycle_clock ? std::to_string(total_cycles) : "null")
    << ", \"scoreboard_stall_us\": " << R.scoreboard_stall_us
    << ", \"scoreboard_stalls\": " << R.scoreboard_stalls
    << ", \"stalled_tasks\": " << (int)std::count(R.task_stalled.begin(), R.task_stalled.end(), (char)1)
    << ", \"flow_end_override\": false"
    << ", \"overlap_definition\": \"union(compute active) intersect union(flow active)\"}\n}\n";
}

inline int run_cosim_file(const std::string& in_path, const std::string& out_path) {
  std::vector<CosimTask> tasks;
  std::vector<CosimFlow> flows;
  CosimParams P;
  std::string err;
  if (!load_cosim_trace(in_path, tasks, flows, err, &P)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }
  CosimResult R;
  if (!run_cosim(tasks, flows, R, err, P)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }
  std::string out = out_path.empty() ? (in_path + ".out.json") : out_path;
  write_cosim_json(out, tasks, flows, R);
  std::printf("C++ co-sim: %zu tasks, %zu flows, total %.3f us, compute_busy %.3f us, comm_active %.3f us, overlap %.3f us -> %s\n",
              tasks.size(), flows.size(), R.total_us, R.compute_busy_us, R.comm_active_us, R.overlap_us, out.c_str());
  return 0;
}

}  // namespace hsim_cosim
