// hsim_calibration.h — Separation of empirical calibration coefficients from hardware architecture specs.
//
// Architectural constants (CU count, SIMD width, cache geometry, HBM JEDEC timings, MFMA throughput,
// xGMI PHY link rate) live in hsim_arch.h / Config.
// Empirical / calibrated parameters (unmeasured sub-path latency splits, SMU DVFS power weights,
// protocol framing overheads, FR-FCFS watermarks, and kernel launch overhead) live here and can be
// loaded from calibration.json (--cal-file) or disabled entirely (--no-cal) for pure architectural runs.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>

namespace hsim {

struct PowerCal {
  int enabled = 1;            // 0 = disable empirical TDP DVFS throttling (run at nominal freq_ghz)
  double w_fp16 = 1.18;       // empirical MFMA switching weight (FP16)
  double w_bf16 = 1.00;       // empirical MFMA switching weight (BF16)
  double w_fp8  = 0.88;       // empirical MFMA switching weight (FP8)
  double w_fp4  = 0.80;       // empirical MFMA switching weight (FP4)
  double p_cu   = 160.0;      // empirical baseline CU dynamic power @ ref (W)
  double p_mfma = 1750.0;     // empirical full-MFMA dynamic power @ ref (W)
  double p_valu = 260.0;      // empirical full-VALU dynamic power @ ref (W)
  double p_hbm  = 120.0;      // empirical full-HBM dynamic power (W)
  double p_static_c3 = 140.0; // empirical static power for CDNA3 (<=1000W TDP)
  double p_static_c4 = 180.0; // empirical static power for CDNA4 (>1000W TDP)
  double u_cu_floor   = 0.15; // minimum active CU utilization floor
  double u_cu_ipc_ref = 0.25; // reference IPC per CU for u_cu normalization
  double ref_cus      = 304.0;
  double ref_freq_ghz = 2.1;
  double dvfs_exp     = 0.5;  // frequency scaling exponent: f_eff = f_boost * (avail/p_dyn)^dvfs_exp
};

struct CalibrationConfig {
  int enabled = 1;            // 1 = calibrated mode, 0 = pure architectural baseline (--no-cal)

  // Empirical latency decomposition of measured cache/memory round-trips (cycles @ nominal freq)
  int noc_lat_cal       = 25;
  int l2_lat_cal        = 45;
  int fabric_lat_cal    = 60;
  int hbm_ctrl_cal      = 250;
  int coh_probe_lat_cal = 175;
  int dir_inval_pen     = 35;   // MALL snoop filter cross-XCD invalidation penalty
  int sc1_atomic_mult   = 4;    // cross-XCD SC1 atomic serialization multiplier in L2
  int launch_cyc_cal    = 5250; // CP/ACE kernel dispatch + L2 flush overhead (~2.5 us @ 2.1 GHz)

  // Empirical xGMI3 link-layer framing / credit-return calibration
  int xgmi_ack_piggy_bytes = 6;
  int xgmi_bidi_win_cyc    = 8192;
  int xgmi_cred_turn_extra = 64;

  // HBM FR-FCFS controller queue watermarks & scheduling window (non-public UMC internals)
  int hbm_frfcfs_win = 32;
  int hbm_wr_hi_wm   = 48;
  int hbm_wr_lo_wm   = 16;

  // MFMA producer -> consumer extra wait-states (beyond ISA forwarding)
  int mfma_nonacc_extra = 2;    // MFMA -> MFMA non-accumulator src0/src1
  int mfma_mem_extra    = 7;    // MFMA -> VMEM/LDS consumer

  // Empirical CMOS TDP DVFS power model
  PowerCal pwr;
};

// Zeroes out non-architectural calibration adjustments (keeps only hardware specs).
inline void disable_calibration(CalibrationConfig& cal) {
  cal.enabled = 0;
  cal.pwr.enabled = 0;
  cal.dir_inval_pen = 0;
  cal.sc1_atomic_mult = 1;
  cal.launch_cyc_cal = 0;
  cal.xgmi_ack_piggy_bytes = 0;
  cal.xgmi_cred_turn_extra = 0;
  cal.xgmi_bidi_win_cyc = 0;
  cal.hbm_frfcfs_win = 0;
  cal.hbm_wr_hi_wm = 0;
  cal.hbm_wr_lo_wm = 0;
  cal.mfma_nonacc_extra = 0;
  cal.mfma_mem_extra = 0;
}

// Dependency-free section-scoped JSON parser for calibration.json.
// Scopes lookups to top-level, "microarch", and "power_dvfs" blocks (ignoring Python-only "e2e"/"extractor"/"provenance" sections)
// and warns on unrecognized keys inside C++-consumed sections.
inline bool load_calibration_json(const std::string& path, CalibrationConfig& cal) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "failed to open calibration file: %s\n", path.c_str());
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string txt = ss.str();

  // Extract a top-level (depth 1) JSON object substring for a given section name
  auto extract_section = [&](const char* sec) -> std::string {
    const std::string pat = std::string("\"") + sec + "\"";
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = 0; i < txt.size(); ++i) {
      char ch = txt[i];
      if (in_str) {
        if (esc) { esc = false; continue; }
        if (ch == '\\') { esc = true; continue; }
        if (ch == '"') in_str = false;
        continue;
      }
      if (ch == '{') { ++depth; continue; }
      if (ch == '}') { --depth; continue; }
      if (ch == '"') {
        if (depth == 1 && txt.compare(i, pat.size(), pat) == 0) {
          size_t j = i + pat.size();
          while (j < txt.size() && (txt[j] == ' ' || txt[j] == '\t' || txt[j] == '\r' || txt[j] == '\n')) ++j;
          if (j < txt.size() && txt[j] == ':') {
            ++j;
            while (j < txt.size() && (txt[j] == ' ' || txt[j] == '\t' || txt[j] == '\r' || txt[j] == '\n')) ++j;
            if (j < txt.size() && txt[j] == '{') {
              int od = 0;
              bool os = false, oe = false;
              for (size_t k = j; k < txt.size(); ++k) {
                char c2 = txt[k];
                if (os) {
                  if (oe) { oe = false; continue; }
                  if (c2 == '\\') { oe = true; continue; }
                  if (c2 == '"') os = false;
                  continue;
                }
                if (c2 == '"') { os = true; continue; }
                if (c2 == '{') ++od;
                else if (c2 == '}' && --od == 0) return txt.substr(j, k - j + 1);
              }
              return "";
            }
          }
        }
        in_str = true;
      }
    }
    return "";
  };

  // Parse a numeric/boolean key within a specific JSON object string (depth 1 only)
  auto parse_num_in = [](const std::string& obj, const char* key, double& out) -> bool {
    if (obj.empty()) return false;
    std::string pat = std::string("\"") + key + "\"";
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = 0; i < obj.size(); ++i) {
      char ch = obj[i];
      if (in_str) {
        if (esc) { esc = false; continue; }
        if (ch == '\\') { esc = true; continue; }
        if (ch == '"') in_str = false;
        continue;
      }
      if (ch == '{') { ++depth; continue; }
      if (ch == '}') { --depth; continue; }
      if (ch == '"') {
        if (depth == 1 && obj.compare(i, pat.size(), pat) == 0) {
          size_t p = i + pat.size();
          while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\r' || obj[p] == '\n')) ++p;
          if (p < obj.size() && obj[p] == ':') {
            ++p;
            while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\r' || obj[p] == '\n')) ++p;
            if (p >= obj.size()) return false;
            if (obj.compare(p, 4, "true") == 0)  { out = 1.0; return true; }
            if (obj.compare(p, 5, "false") == 0) { out = 0.0; return true; }
            char* endp = nullptr;
            double v = std::strtod(obj.c_str() + p, &endp);
            if (endp == obj.c_str() + p) return false;
            out = v;
            return true;
          }
        }
        in_str = true;
      }
    }
    return false;
  };

  // Warn on any unrecognized depth-1 keys in a given JSON object
  auto warn_unknown_keys = [&](const std::string& obj, const char* sec_name,
                               const std::unordered_set<std::string>& known) {
    if (obj.empty()) return;
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = 0; i < obj.size(); ++i) {
      char ch = obj[i];
      if (in_str) {
        if (esc) { esc = false; continue; }
        if (ch == '\\') { esc = true; continue; }
        if (ch == '"') in_str = false;
        continue;
      }
      if (ch == '{') { ++depth; continue; }
      if (ch == '}') { --depth; continue; }
      if (ch == '"') {
        if (depth == 1) {
          size_t j = i + 1;
          bool ke = false;
          while (j < obj.size()) {
            if (ke) { ke = false; ++j; continue; }
            if (obj[j] == '\\') { ke = true; ++j; continue; }
            if (obj[j] == '"') break;
            ++j;
          }
          if (j >= obj.size()) break;
          std::string k = obj.substr(i + 1, j - i - 1);
          size_t colon = j + 1;
          while (colon < obj.size() && (obj[colon] == ' ' || obj[colon] == '\t' || obj[colon] == '\r' || obj[colon] == '\n')) ++colon;
          if (colon < obj.size() && obj[colon] == ':') {
            if (known.find(k) == known.end()) {
              std::fprintf(stderr, "WARN: calibration %s: unknown key '%s' in section '%s'\n",
                           path.c_str(), k.c_str(), sec_name);
            }
          }
          i = j;
          continue;
        }
        in_str = true;
      }
    }
  };

  // Structural validation (Review M-03): a calibration file must be a single top-level JSON
  // object containing at least one recognized microarch/power_dvfs key. Pointer text or
  // unrelated JSON must fail loudly instead of silently falling back to built-in defaults.
  {
    size_t first = txt.find_first_not_of(" \t\r\n");
    size_t last = txt.find_last_not_of(" \t\r\n");
    if (first == std::string::npos || last == std::string::npos || txt[first] != '{' || txt[last] != '}') {
      std::fprintf(stderr, "ERROR: calibration %s is not a JSON object (got: %.80s)\n", path.c_str(), txt.c_str());
      return false;
    }
  }

  const std::string sec_micro = extract_section("microarch");
  const std::string sec_pwr   = extract_section("power_dvfs");
  if (txt.find("\"microarch\"") != std::string::npos && sec_micro.empty()) {
    std::fprintf(stderr, "ERROR: calibration %s has a malformed or non-object 'microarch' section\n", path.c_str());
    return false;
  }
  if (txt.find("\"power_dvfs\"") != std::string::npos && sec_pwr.empty()) {
    std::fprintf(stderr, "ERROR: calibration %s has a malformed or non-object 'power_dvfs' section\n", path.c_str());
    return false;
  }
  const std::string& micro_src = sec_micro.empty() ? txt : sec_micro;
  const std::string& pwr_src   = sec_pwr.empty() ? txt : sec_pwr;

  int recognized = 0;
  auto grab_i = [&](const std::string& src, const char* key, int& dst, int min_v = 0) {
    double v = 0.0;
    if (parse_num_in(src, key, v)) {
      ++recognized;
      int iv = (int)(v >= 0.0 ? (v + 0.5) : (v - 0.5));
      if (iv < min_v) {
        std::fprintf(stderr, "WARN: calibration %s: clamping '%s'=%d to min %d\n", path.c_str(), key, iv, min_v);
        iv = min_v;
      }
      dst = iv;
    }
  };
  auto grab_d = [&](const std::string& src, const char* key, double& dst, double min_v = 0.0) {
    double v = 0.0;
    if (parse_num_in(src, key, v)) {
      ++recognized;
      if (v < min_v) {
        std::fprintf(stderr, "WARN: calibration %s: clamping '%s'=%.4g to min %.4g\n", path.c_str(), key, v, min_v);
        v = min_v;
      }
      dst = v;
    }
  };

  grab_i(txt, "enabled", cal.enabled, 0);

  grab_i(micro_src, "noc_lat_cal",          cal.noc_lat_cal, 0);
  grab_i(micro_src, "l2_lat_cal",           cal.l2_lat_cal, 0);
  grab_i(micro_src, "fabric_lat_cal",       cal.fabric_lat_cal, 0);
  grab_i(micro_src, "hbm_ctrl_cal",         cal.hbm_ctrl_cal, 0);
  grab_i(micro_src, "coh_probe_lat_cal",    cal.coh_probe_lat_cal, 0);
  grab_i(micro_src, "dir_inval_pen",        cal.dir_inval_pen, 0);
  grab_i(micro_src, "sc1_atomic_mult",      cal.sc1_atomic_mult, 1);
  grab_i(micro_src, "launch_cyc_cal",       cal.launch_cyc_cal, 0);
  grab_i(micro_src, "xgmi_ack_piggy_bytes", cal.xgmi_ack_piggy_bytes, 0);
  grab_i(micro_src, "xgmi_bidi_win_cyc",    cal.xgmi_bidi_win_cyc, 0);
  grab_i(micro_src, "xgmi_cred_turn_extra", cal.xgmi_cred_turn_extra, 0);
  grab_i(micro_src, "hbm_frfcfs_win",       cal.hbm_frfcfs_win, 0);
  grab_i(micro_src, "hbm_wr_hi_wm",         cal.hbm_wr_hi_wm, 0);
  grab_i(micro_src, "hbm_wr_lo_wm",         cal.hbm_wr_lo_wm, 0);
  grab_i(micro_src, "mfma_nonacc_extra",    cal.mfma_nonacc_extra, 0);
  grab_i(micro_src, "mfma_mem_extra",       cal.mfma_mem_extra, 0);

  grab_i(pwr_src, "dvfs_enabled", cal.pwr.enabled, 0);
  grab_d(pwr_src, "w_fp16",       cal.pwr.w_fp16, 0.0);
  grab_d(pwr_src, "w_bf16",       cal.pwr.w_bf16, 0.0);
  grab_d(pwr_src, "w_fp8",        cal.pwr.w_fp8, 0.0);
  grab_d(pwr_src, "w_fp4",        cal.pwr.w_fp4, 0.0);
  grab_d(pwr_src, "p_cu",         cal.pwr.p_cu, 0.0);
  grab_d(pwr_src, "p_mfma",       cal.pwr.p_mfma, 0.0);
  grab_d(pwr_src, "p_valu",       cal.pwr.p_valu, 0.0);
  grab_d(pwr_src, "p_hbm",        cal.pwr.p_hbm, 0.0);
  grab_d(pwr_src, "p_static_c3",  cal.pwr.p_static_c3, 0.0);
  grab_d(pwr_src, "p_static_c4",  cal.pwr.p_static_c4, 0.0);
  grab_d(pwr_src, "u_cu_floor",   cal.pwr.u_cu_floor, 0.0);
  grab_d(pwr_src, "u_cu_ipc_ref", cal.pwr.u_cu_ipc_ref, 1e-6);
  grab_d(pwr_src, "ref_cus",      cal.pwr.ref_cus, 1.0);
  grab_d(pwr_src, "ref_freq_ghz", cal.pwr.ref_freq_ghz, 1e-3);
  grab_d(pwr_src, "dvfs_exp",     cal.pwr.dvfs_exp, 0.0);

  if (!sec_micro.empty()) {
    static const std::unordered_set<std::string> kMicro = {
      "noc_lat_cal", "l2_lat_cal", "fabric_lat_cal", "hbm_ctrl_cal", "coh_probe_lat_cal",
      "dir_inval_pen", "sc1_atomic_mult", "launch_cyc_cal", "xgmi_ack_piggy_bytes",
      "xgmi_bidi_win_cyc", "xgmi_cred_turn_extra", "hbm_frfcfs_win", "hbm_wr_hi_wm",
      "hbm_wr_lo_wm", "mfma_nonacc_extra", "mfma_mem_extra"
    };
    warn_unknown_keys(sec_micro, "microarch", kMicro);
  }
  if (!sec_pwr.empty()) {
    static const std::unordered_set<std::string> kPwr = {
      "dvfs_enabled", "w_fp16", "w_bf16", "w_fp8", "w_fp4", "p_cu", "p_mfma", "p_valu",
      "p_hbm", "p_static_c3", "p_static_c4", "u_cu_floor", "u_cu_ipc_ref", "ref_cus",
      "ref_freq_ghz", "dvfs_exp"
    };
    warn_unknown_keys(sec_pwr, "power_dvfs", kPwr);
  }

  if (recognized == 0) {
    std::fprintf(stderr, "ERROR: calibration %s contains no recognized microarch/power_dvfs keys\n", path.c_str());
    return false;
  }

  if (!cal.enabled) disable_calibration(cal);
  return true;
}

}  // namespace hsim
