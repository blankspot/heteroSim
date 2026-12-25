// hsim_arch.h — Hardware architecture presets:
//   toy, mi300x, mi300x-hf, mi300x-8g, mi325x, mi325x-hf, mi325x-8g,
//   mi350x, mi350x-hf, mi350x-8g, mi355x, mi355x-hf, mi355x-8g.
//   mi325x*   : AMD Instinct MI325X (CDNA3, 256 GB HBM3E, 6.0 TB/s, 1000W TDP).
//   mi350x*   : AMD Instinct MI350X (CDNA4, 288 GB HBM3E, 8.0 TB/s, 1000W TDP, 2.2 GHz).
//   mi355x*   : AMD Instinct MI355X (CDNA4, 288 GB HBM3E, 8.0 TB/s, 1400W TDP, 2.4 GHz).
#pragma once
#include <cstdio>
#include <cstring>
#include "hsim_model.h"

namespace hsim {

// Snapshot architectural latencies before any empirical calibration is applied.
inline void snapshot_arch_latencies(Config& c) {
  c.arch_noc_lat              = c.noc_lat;
  c.arch_l2_lat               = c.l2_lat;
  c.arch_fabric_lat           = c.fabric_lat;
  c.arch_hbm_ctrl             = c.hbm_ctrl;
  c.arch_coh_probe_lat        = c.coh_probe_lat;
  c.arch_launch_cyc           = c.launch_cyc;
  c.arch_xgmi_ack_piggy_bytes = 0;
}

// Apply empirical calibration overrides onto a Config, or restore pure architectural snapshot when disabled.
inline void apply_calibration(Config& c) {
  if (c.cal.enabled) {
    const double fscale = (c.cal.pwr.ref_freq_ghz > 0.0 && c.freq_ghz > 0.0)
                              ? (c.freq_ghz / c.cal.pwr.ref_freq_ghz) : 1.0;
    auto scale_cyc = [&](int v) -> int { return v > 0 ? (int)(v * fscale + 0.5) : v; };
    c.noc_lat              = scale_cyc(c.cal.noc_lat_cal);
    c.l2_lat               = scale_cyc(c.cal.l2_lat_cal);
    c.fabric_lat           = scale_cyc(c.cal.fabric_lat_cal);
    c.hbm_ctrl             = scale_cyc(c.cal.hbm_ctrl_cal);
    c.coh_probe_lat        = scale_cyc(c.cal.coh_probe_lat_cal);
    c.launch_cyc           = scale_cyc(c.cal.launch_cyc_cal);
    c.xgmi_ack_piggy_bytes = c.cal.xgmi_ack_piggy_bytes;
  } else {
    c.noc_lat              = c.arch_noc_lat;
    c.l2_lat               = c.arch_l2_lat;
    c.fabric_lat           = c.arch_fabric_lat;
    c.hbm_ctrl             = c.arch_hbm_ctrl;
    c.coh_probe_lat        = c.arch_coh_probe_lat;
    c.launch_cyc           = c.arch_launch_cyc;
    c.xgmi_ack_piggy_bytes = c.arch_xgmi_ack_piggy_bytes;
  }
}

inline bool apply_arch(Config& c, const char* name) {
  if (!std::strcmp(name, "toy")) {
    Config d;
    d.cal = c.cal;
    d.window = c.window;
    d.sym = c.sym;
    snapshot_arch_latencies(d);
    c = d;
    return true;
  }
  const bool is_300    = !std::strcmp(name, "mi300x");
  const bool is_300_hf = !std::strcmp(name, "mi300x-hf");
  const bool is_300_8g = !std::strcmp(name, "mi300x-8g");
  const bool is_325    = !std::strcmp(name, "mi325x");
  const bool is_325_hf = !std::strcmp(name, "mi325x-hf");
  const bool is_325_8g = !std::strcmp(name, "mi325x-8g");
  const bool is_350    = !std::strcmp(name, "mi350x");
  const bool is_350_hf = !std::strcmp(name, "mi350x-hf");
  const bool is_350_8g = !std::strcmp(name, "mi350x-8g");
  const bool is_355    = !std::strcmp(name, "mi355x");
  const bool is_355_hf = !std::strcmp(name, "mi355x-hf");
  const bool is_355_8g = !std::strcmp(name, "mi355x-8g");
  const bool any_325   = (is_325 || is_325_hf || is_325_8g);
  const bool any_350   = (is_350 || is_350_hf || is_350_8g);
  const bool any_355   = (is_355 || is_355_hf || is_355_8g);
  const bool any_cdna4 = (any_350 || any_355);
  const bool any_hf    = (is_300_hf || is_325_hf || is_350_hf || is_355_hf);
  const bool any_8g    = (is_300_8g || is_325_8g || is_350_8g || is_355_8g);
  if (!is_300 && !is_300_hf && !is_300_8g && !any_325 && !any_cdna4) return false;

  Config d;
  d.cal = c.cal;  // preserve any calibration config loaded prior to apply_arch()
  d.isa = 1; d.simd_per_cu = 4; d.wave_size = 64; d.lds_banks = 32;
  d.num_gpu = any_hf ? 1 : 8;     // *-hf focuses on single-GPU high-fidelity first
  d.xcd_per_gpu = 8; d.cu_per_xcd = any_cdna4 ? 32 : 38; d.waves_per_cu = 8;
  d.line_bytes = 128;
  d.l1_sets = 64; d.l1_ways = 4;     // 32 KB vL1 / 128 B
  d.l1_cpl = 2;                      // v0.5 baseline default
  d.l1_mshr = 64;
  d.l2_sets = 2048; d.l2_ways = 16;  // 4 MB per XCD, 16-way, 128 B
  d.l2_channels = 16; d.l2_ch_cycles = 1;  // 16 slices x 128 B/clk read per XCD
  d.l2_mshr = 1;
  d.hbm_channels = 128;              // 8 HBM3/3E stacks x 16 pseudo-channels
  d.ic_sets = 1024; d.ic_ways = 16;  // 2 MB slice x 128 = 256 MB MALL
  d.ic_ch_cycles = 2;                // 64 B/clk per slice (17.2 TB/s)
  d.hbm_burst = any_cdna4 ? 5 : (any_325 ? 6 : 7);
  d.hbm_banks = 16; d.row_lines = 8;
  d.hbm_timing = 1;
  d.freq_ghz = any_355 ? 2.4 : (any_350 ? 2.2 : 2.1);
  auto ns_cyc = [&](int cyc_21) -> int {
    return (d.freq_ghz != 2.1) ? (int)(cyc_21 * (d.freq_ghz / 2.1) + 0.5) : cyc_21;
  };
  d.tCL = ns_cyc(32); d.tRCD = ns_cyc(29); d.tRP = ns_cyc(29); d.tCCD = ns_cyc(4);
  d.tREFI = ns_cyc(8190); d.tRFCpb = ns_cyc(200);
  d.l1_lat = ns_cyc(120);
  d.noc_lat = ns_cyc(40); d.l2_lat = ns_cyc(65);
  d.fabric_lat = ns_cyc(90); d.ic_lat = ns_cyc(83);
  d.hbm_ctrl = ns_cyc(327);
  d.link_lat = ns_cyc(1000); d.link_burst = any_cdna4 ? 3 : 4;
  d.smem_lat = 64; d.alu_lat = 4;
  d.salu_lat = 4; d.sl1_lat = 50;
  d.sfu_lat = 16; d.sfu_interval = 16;
  d.mfma_dep_extra = 2;
  if (any_hf || any_8g) {
    // Architectural baseline cross-XCD SC1 probe latency (restored verbatim under --no-cal)
    d.coh_probe_lat = ns_cyc(150);
  }
  snapshot_arch_latencies(d);

  if (any_hf || any_8g) {
    // UTCL2 TLB, HBM3 FSM, L2 dirty WB, MFMA co-exec
    d.tlb_en = 1;
    d.tlb_sets = 1024; d.tlb_ways = 16;  // 16,384 entries/XCD -> 64 MB @ 4 KB pages
    d.page_shift = 12;                   // 4 KB pages
    d.tlb_miss_lat = ns_cyc(99);         // 47.1 ns (Chips & Cheese MI300X, scaled to freq_ghz)
    d.utcl1_entries = 16;                // Per-CU TCP UTCL1 16-entry fully-associative L1 TLB
    d.utcl1_miss_lat = ns_cyc(20);       // CU UTCL1 -> XCD UTCL2 lookup round-trip (~9.5 ns)
    // Official AMD CDNA 3/4 hardware specs: 32 waves/CU (8/SIMD), 64 KB 8-way SQC I-Cache
    d.waves_per_cu = 32;                 // CDNA3/4 hardware max: 8 waves/SIMD x 4 SIMDs = 32 waves/CU
    d.sqc_sets = 128; d.sqc_ways = 8;    // CDNA3/4 official spec: 64 KB 8-way I-Cache shared per 2 CUs
    // Empirical sub-path latencies are applied below via apply_calibration(d)
    d.hbm_fsm = 1;
    d.hbm_bg = 4;
    d.tCCD_L = ns_cyc(6); d.tRRD_S = ns_cyc(5); d.tRRD_L = ns_cyc(8); d.tFAW = ns_cyc(24);
    d.tRTW = ns_cyc(14); d.tWTR = ns_cyc(16);
    d.tRAS = ns_cyc(58);                 // JEDEC HBM3/3E tRAS (~27.6 ns)
    d.tWR  = ns_cyc(24);                 // JEDEC HBM3/3E tWR (~11.4 ns)
    d.noc_sdf_lanes = any_cdna4 ? 8 : 4; // CDNA3 4x128B/clk, CDNA4 8x128B/clk SDF links
    d.l2_wb = 1; d.l2_wb_cycles = 2;
    d.mfma_coexec = 1;
    d.mfma_fwd_extra = 0;                // 15.9 / 31.7 clk on 4-clk SIMD beat (arXiv:2611.07198)
    d.mfma_valu_extra = 6;
    d.mfma_port_cyc = 4;

    // CDNA3/4 IO-centric upgrades
    d.vmem_q_cap = 12;                   // TCP 12-entry VMEM queue per CU (ROCm MI300 Opt Guide)
    d.l1_wt_inval = 1;                   // Write-through L1 invalidation on ST/ATOMIC
    d.cp_async_l1 = 1;                   // buffer_load_to_lds checks L1 & respects SC0/SC1/NT
    d.l2_wr_cycles = 2;                  // L2 64 B/clk write vs 128 B/clk read (CDNA3 Whitepaper)
    d.l2_atomic_cycles = 4;              // L2 atomic RMW occupancy
    d.l2_iod_cycles = 2;                 // 64 B/clk XCD-to-IOD link (1 KB/clk per XCD)
    d.smem_atomic_extra = 12;            // LDS atomic RMW extra latency (+12 clk -> 76 clk = 36.2 ns)
    d.nps_mode = 1;                      // Default NPS1 (override with --nps 4)
    d.cdna_gen = any_cdna4 ? 4 : 3;      // CDNA3 (gfx942) vs CDNA4 (gfx950) ISA/microarch generation
    d.l1_sets = 4; d.l1_ways = 64;       // Official CDNA3/4 WP p.9: 32 KB vL1, 128 B line, 64-way set-associative
    d.lds_banks = any_cdna4 ? 64 : 32;   // Official CDNA4 WP p.9: 160 KB LDS, 64 banks = 256 B/clk (2x CDNA3)
    d.sfu_interval = any_cdna4 ? 8 : 16; // Official CDNA4 WP p.9: 2x transcendental rate for Attention Softmax
    d.xcd_per_iod = any_cdna4 ? 4 : 2;   // Official CDNA4 WP p.4/10: 2 IODs (4 XCDs/IOD) vs CDNA3 4 IODs
    d.iod_hop_lat = any_cdna4 ? 48 : 55; // CDNA4 direct 2-IOD link ~14% faster (WP p.11) vs CDNA3 55 clk/hop

    // AITER-diagnosed microarchitectural mechanism fixes
    d.occ_en = 1;                        // SPI CU-first dispatch + hardware VGPR/LDS occupancy cap
    d.vgprs_per_simd = 512;              // 512 unified arch regs/SIMD (VGPR+AGPR)
    d.lds_size_bytes = any_cdna4 ? 163840 : 65536; // 64 KB CDNA3 (gfx942) vs 160 KB CDNA4 (gfx950)
    d.l1_cpl = 1;                        // CDNA3/4 TCP 128 B/clk read
    d.l1_wr_cpl = 2;                     // CDNA3/4 TCP 64 B/clk write
    d.l1_vgpr_cpl = 2;                   // CU TD->VGPR writeback port 64 B/clk
    d.l1_mshr = 128;                     // TCP 128-entry miss tracker per CU
    d.l2_wb_alloc = 1;                   // Write-back L2 write-no-read-allocate for coalesced stores
    d.l2_wb_ic = 1;                      // Inject real REQ_WB traffic on dirty L2 evictions to IC/HBM
    d.ic_xiod_cycles = 1;                // Per-hop IO-IO ingress contention
    d.ic_atomic_cycles = 4;              // MALL/IOD system-scope atomic RMW serialization
    d.dir_inval_base = any_cdna4 ? 68 : 80;// Physical IF probe-filter invalidation round-trip
    // MI300X: 750W | MI325X: 1000W | MI350X (air): 1000W | MI355X (liquid): 1400W
    d.tdp_watts = any_355 ? 1400.0 : ((any_325 || any_350) ? 1000.0 : 750.0);
    d.hbm_wr_batch = 16;                 // Fast-mode UMC write-drain batching (Cycle FR-FCFS disables this & batches natively)
    apply_calibration(d);
  }

  if (any_8g) {
    // 8-GPU OAM UBB fully-connected K8 xGMI3 mesh
    d.num_gpu = 8;
    d.sym = false;
    d.xgmi_en = 1;
    d.xgmi_raw_gbs = any_cdna4 ? 76.8 : 64.0;           // CDNA4 76.8 GB/s/link vs CDNA3 64.0 GB/s/link
    d.xgmi_prop_lat = ns_cyc(945);  // ~450 ns one-way SerDes + RS-FEC + UBB trace scaled to freq_ghz
    d.xgmi_credits = 512;            // 64 KB credit/replay window per directed link (> 1 us BDP)
    d.xgmi_data_wire_bytes = 170;    // 128B payload + 32B IF hdr/CRC + 6.25% RS-FEC
    d.xgmi_ctrl_wire_bytes = 34;     // 32B 1-flit req/ack + 6.25% RS-FEC
    d.xgmi_ack_piggy_bytes = d.cal.enabled ? d.cal.xgmi_ack_piggy_bytes : 0;
    d.xgmi_iod_map = 1;              // 7 xGMI links mapped across IODs
    d.window = c.window;
    c = d;
    return true;
  }

  d.sym = c.sym; d.window = c.window;
  c = d;
  return true;
}

// Minimal JSON numeric/bool key reader for --arch-override-json (R-03).
// Supports both flat JSON and nested {"gpu": {...}, "io": {...}} layouts emitted by HSIM_CUSTOM_HW_JSON.
inline bool _json_find_number(const std::string& text, const char* key, double& out) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    size_t p = pos + needle.size();
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
    if (p >= text.size() || text[p] != ':') { pos += needle.size(); continue; }
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
    if (p >= text.size()) return false;
    char* endp = nullptr;
    double val = std::strtod(text.c_str() + p, &endp);
    if (endp != text.c_str() + p) { out = val; return true; }
    pos += needle.size();
  }
  return false;
}

inline bool _json_find_bool(const std::string& text, const char* key, bool& out) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    size_t p = pos + needle.size();
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
    if (p >= text.size() || text[p] != ':') { pos += needle.size(); continue; }
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
    if (text.compare(p, 4, "true") == 0) { out = true; return true; }
    if (text.compare(p, 5, "false") == 0) { out = false; return true; }
    pos += needle.size();
  }
  return false;
}

// Extract a brace-matched JSON sub-object for a given key (e.g. "gpu" or "io").
inline std::string _json_extract_object(const std::string& text, const char* key) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    size_t p = pos + needle.size();
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
    if (p >= text.size() || text[p] != ':') { pos += needle.size(); continue; }
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
    if (p >= text.size() || text[p] != '{') { pos += needle.size(); continue; }
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    size_t start = p;
    for (size_t i = p; i < text.size(); ++i) {
      char ch = text[i];
      if (in_str) {
        if (esc) { esc = false; }
        else if (ch == '\\') { esc = true; }
        else if (ch == '"') { in_str = false; }
      } else {
        if (ch == '"') { in_str = true; }
        else if (ch == '{') { ++depth; }
        else if (ch == '}') {
          --depth;
          if (depth == 0) return text.substr(start, i - start + 1);
        }
      }
    }
    break;
  }
  return "";
}

inline bool apply_arch_override_json(Config& c, const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "error: cannot open --arch-override-json file '%s'\n", path.c_str());
    return false;
  }
  std::string buf;
  char chunk[4096];
  size_t n = 0;
  while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) buf.append(chunk, n);
  std::fclose(f);
  if (buf.empty()) {
    std::fprintf(stderr, "error: empty --arch-override-json file '%s'\n", path.c_str());
    return false;
  }

  // Scope parsing to "gpu" and "io" blocks when nested, falling back to flat JSON root.
  const std::string gpu_sub = _json_extract_object(buf, "gpu");
  const std::string io_sub  = _json_extract_object(buf, "io");
  const std::string& gbuf = gpu_sub.empty() ? buf : gpu_sub;
  const std::string& ibuf = io_sub.empty()  ? buf : io_sub;

  double v = 0.0;
  bool bv = false;
  if (_json_find_number(gbuf, "xcds", v) && v >= 1.0 && v <= 64.0) c.xcd_per_gpu = (int)(v + 0.5);
  if (_json_find_number(gbuf, "iods", v) && v >= 1.0 && v <= 32.0) {
    int iods = std::max(1, (int)(v + 0.5));
    c.xcd_per_iod = std::max(1, (c.xcd_per_gpu + iods - 1) / iods);
  }
  if (_json_find_number(gbuf, "cu_per_xcd", v) && v >= 1.0 && v <= 512.0) {
    c.cu_per_xcd = (int)(v + 0.5);
  } else if (_json_find_number(gbuf, "cus", v) && v >= 1.0 && v <= 4096.0) {
    int xcds = std::max(1, c.xcd_per_gpu);
    c.cu_per_xcd = std::max(1, (int)(v / xcds + 0.5));
  }
  if (_json_find_number(gbuf, "simds_per_cu", v) && v >= 1.0 && v <= 4.0) c.simd_per_cu = (int)(v + 0.5);
  if (_json_find_number(gbuf, "wave_size", v) && (v == 32.0 || v == 64.0)) c.wave_size = (int)(v + 0.5);
  if (_json_find_number(gbuf, "waves_per_cu", v) && v >= 1.0 && v <= 64.0) c.waves_per_cu = (int)(v + 0.5);
  if (_json_find_number(gbuf, "clock_ghz", v) && v >= 0.3 && v <= 5.0) c.freq_ghz = v;
  else if (_json_find_number(gbuf, "freq_ghz", v) && v >= 0.3 && v <= 5.0) c.freq_ghz = v;
  if (_json_find_number(gbuf, "tdp_watts", v) && v >= 50.0 && v <= 5000.0) c.tdp_watts = v;
  if (_json_find_number(gbuf, "vgprs_per_simd", v) && v >= 64.0 && v <= 2048.0) c.vgprs_per_simd = (int)(v + 0.5);
  if (_json_find_number(gbuf, "lds_kb_per_cu", v) && v >= 16.0 && v <= 1024.0) c.lds_size_bytes = (int)(v * 1024.0 + 0.5);
  else if (_json_find_number(gbuf, "lds_kb", v) && v >= 16.0 && v <= 1024.0) c.lds_size_bytes = (int)(v * 1024.0 + 0.5);
  if (_json_find_number(gbuf, "lds_banks", v) && v >= 16.0 && v <= 64.0) c.lds_banks = (int)(v + 0.5);
  if (_json_find_number(gbuf, "l1_mshr", v) && v >= 8.0 && v <= 1024.0) c.l1_mshr = (int)(v + 0.5);
  if (_json_find_number(gbuf, "l1_kb_per_cu", v) && v >= 4.0 && v <= 1024.0 && c.line_bytes > 0) {
    int total_lines = std::max(16, (int)((v * 1024.0) / (double)c.line_bytes + 0.5));
    if (c.l1_ways > 0 && total_lines >= c.l1_ways) {
      c.l1_sets = std::max(1, (int)((double)total_lines / (double)c.l1_ways + 0.5));
    } else {
      c.l1_ways = std::max(4, std::min(64, total_lines));
      c.l1_sets = std::max(1, total_lines / c.l1_ways);
    }
  }
  if (_json_find_number(gbuf, "l1_lat_cyc", v) && v >= 4.0 && v <= 1000.0) c.l1_lat = (int)(v + 0.5);
  if (_json_find_bool(gbuf, "native_fp4", bv) && bv && c.cdna_gen < 4) c.cdna_gen = 4;
  if (_json_find_number(gbuf, "sfu_ops_clk_cu", v) && v >= 1.0 && v <= 64.0) {
    c.sfu_interval = std::max(1, std::min(64, (int)((double)c.wave_size / v + 0.5)));
  }
  if (_json_find_number(gbuf, "launch_lat_us", v) && v >= 0.0 && v <= 500.0) {
    c.launch_cyc = std::max(0, (int)(v * 1000.0 * c.freq_ghz + 0.5));
  }
  if (_json_find_number(gbuf, "sdf_lanes", v) && v >= 1.0 && v <= 16.0) {
    c.noc_sdf_lanes = std::max(1, std::min(16, (int)(v + 0.5)));
  }

  // HBM geometry (must precede MALL & HBM bandwidth derivations)
  if (_json_find_number(gbuf, "hbm_channels", v) && v >= 8.0 && v <= 512.0) c.hbm_channels = (int)(v + 0.5);
  if (_json_find_number(gbuf, "hbm_banks", v) && v >= 4.0 && v <= 64.0) c.hbm_banks = (int)(v + 0.5);

  // Exact non-power-of-two L2 & MALL sizing (swizzle_set & ic_set_slot use exact modulo indexing)
  if (_json_find_number(gbuf, "l2_mb_total", v) && v > 0.0 && c.xcd_per_gpu > 0 && c.l2_ways > 0) {
    double bytes_per_xcd = (v * 1024.0 * 1024.0) / c.xcd_per_gpu;
    int sets = std::max(16, std::min(16384, (int)(bytes_per_xcd / (c.line_bytes * c.l2_ways) + 0.5)));
    c.l2_sets = sets;
  }
  if (_json_find_number(gbuf, "l2_bw_gbps", v) && v >= 500.0 && c.xcd_per_gpu > 0 && c.freq_ghz > 0.0) {
    double bytes_per_clk_xcd = (v / c.freq_ghz) / (double)c.xcd_per_gpu;
    int ch = std::max(1, std::min(64, (int)(bytes_per_clk_xcd / (double)c.line_bytes + 0.5)));
    c.l2_channels = ch;
    c.l2_ch_cycles = 1;
  }
  if (_json_find_number(gbuf, "mall_mb", v) && v > 0.0 && c.hbm_channels > 0 && c.ic_ways > 0) {
    double bytes_per_ch = (v * 1024.0 * 1024.0) / c.hbm_channels;
    int sets = std::max(16, std::min(8192, (int)(bytes_per_ch / (c.line_bytes * c.ic_ways) + 0.5)));
    c.ic_sets = sets;
  }
  if (_json_find_number(gbuf, "mall_bw_gbps", v) && v >= 500.0 && c.hbm_channels > 0 && c.freq_ghz > 0.0) {
    double peak_1cyc = (double)c.hbm_channels * (double)c.line_bytes * c.freq_ghz;
    c.ic_ch_cycles = std::max(1, std::min(16, (int)(peak_1cyc / v + 0.5)));
  }

  // Fractional-cycle HBM bandwidth -> eliminates integer hbm_burst quantization cliffs
  double hbm_gbs = 0.0;
  if (_json_find_number(gbuf, "hbm_peak_gbps", v) && v > 100.0) hbm_gbs = v;
  else if (_json_find_number(gbuf, "hbm_bw_tb_s", v) && v > 0.1) hbm_gbs = v * 1000.0;
  double hbm_eff = 0.0;
  if (_json_find_number(gbuf, "hbm_stream_eff", v) && v > 0.05 && v <= 1.0) hbm_eff = v;
  if (hbm_gbs > 0.0 && c.hbm_channels > 0 && c.freq_ghz > 0.0) {
    const double eff_scale = (hbm_eff > 0.0) ? std::max(0.15, std::min(1.18, hbm_eff / 0.85)) : 1.0;
    const double bytes_per_clk_ch = ((hbm_gbs * eff_scale) / c.freq_ghz) / (double)c.hbm_channels;
    if (bytes_per_clk_ch > 0.1) {
      const double exact_burst = std::max(0.5, std::min(64.0, (double)c.line_bytes / bytes_per_clk_ch));
      c.hbm_burst_exact = exact_burst;
      c.hbm_burst = std::max(1, std::min(64, (int)(exact_burst + 0.5)));
    }
  }
  if (_json_find_number(gbuf, "hbm_lat_ns", v) && v >= 50.0 && v <= 2000.0) {
    int total_cyc = (int)(v * c.freq_ghz + 0.5);
    c.hbm_ctrl = std::max(20, total_cyc - c.tCL - c.hbm_burst);
  }
  if (_json_find_number(gbuf, "l2_lat_cyc", v) && v >= 8.0 && v <= 1000.0) {
    c.l2_lat = (int)(v + 0.5);
  } else if (_json_find_number(gbuf, "l2_lat_ns", v) && v >= 5.0 && v <= 500.0) {
    c.l2_lat = std::max(8, (int)(v * c.freq_ghz + 0.5));
  }
  if (_json_find_number(gbuf, "noc_lat_ns", v) && v >= 2.0 && v <= 500.0) {
    c.noc_lat = std::max(4, (int)(v * c.freq_ghz + 0.5));
  }

  // IO fabric parameters from "io" block (or flat root)
  if (_json_find_number(ibuf, "scale_up_bw_per_link_gbs", v) && v > 1.0 && v <= 2000.0) {
    c.xgmi_raw_gbs = v;
  } else if (_json_find_number(ibuf, "xgmi_raw_gbs", v) && v > 1.0 && v <= 2000.0) {
    c.xgmi_raw_gbs = v;
  }
  if (_json_find_number(ibuf, "scale_up_wire_eff", v) && v >= 0.1 && v <= 0.995) {
    c.xgmi_data_wire_bytes = std::max(c.line_bytes, (int)((double)c.line_bytes / v + 0.5));
  } else if (_json_find_number(ibuf, "xgmi_wire_eff", v) && v >= 0.1 && v <= 0.995) {
    c.xgmi_data_wire_bytes = std::max(c.line_bytes, (int)((double)c.line_bytes / v + 0.5));
  }
  if (_json_find_number(ibuf, "scale_up_link_lat_ns", v) && v >= 20.0 && v <= 100000.0) {
    c.xgmi_prop_lat = std::max(20, (int)(v * c.freq_ghz + 0.5));
  }
  if (_json_find_number(ibuf, "scale_up_credit_kb", v) && v >= 1.0 && v <= 4096.0) {
    c.xgmi_credits = std::max(16, std::min(kMaxXgmiCredits, (int)((v * 1024.0) / (double)c.line_bytes + 0.5)));
  }

  snapshot_arch_latencies(c);
  return true;
}

inline void print_4060_budget(const Config& c) {
  const size_t l2_n = (size_t)c.n_xcd() * c.l2_sets * c.l2_ways;
  const size_t ic_n = (size_t)c.sim_gpus() * c.hbm_channels * c.ic_sets * c.ic_ways;
  const size_t bk_n = (size_t)c.sim_gpus() * c.hbm_channels * c.hbm_banks;
  const size_t est_pool = (size_t)c.n_cu() * (c.l1_mshr > 0 ? c.l1_mshr : 64);
  size_t cap = 4096;
  while (cap < est_pool) cap *= 2;

  const double mb_l2   = (double)(l2_n * (sizeof(CacheLine) + sizeof(uint64_t))) / (1024.0 * 1024.0);
  const double mb_ic   = (double)(ic_n * sizeof(CacheLine)) / (1024.0 * 1024.0);
  const double mb_sharers = (c.cycle_mode || c.noc_flit_en)
                                ? (double)(ic_n * sizeof(uint64_t)) / (1024.0 * 1024.0) : 0.0;
  const double mb_hbm  = (double)(bk_n * sizeof(BankState) + (size_t)c.sim_gpus() * c.hbm_channels * sizeof(HbmChanState)) / (1024.0 * 1024.0);
  // +12 bytes/slot for v0.9 wb_addr (8B) + wb_time (4B) side buffer
  const double mb_xgmi = (double)(2 * (size_t)c.num_gpu * c.num_gpu * sizeof(XgmiLinkState)) / (1024.0 * 1024.0);
  const double mb_pool = (double)(cap * (2 * sizeof(MemReq) + sizeof(Done) + 5 * sizeof(uint64_t) + 9 * sizeof(uint32_t))) / (1024.0 * 1024.0);
  const double mb_tot  = mb_l2 + mb_ic + mb_sharers + mb_hbm + mb_xgmi + mb_pool + 32.0;

  const double vram_4060 = 8192.0;
  std::printf("=== RTX 4060 (8 GB VRAM, sm_89) Resource Budget ===\n");
  std::printf("  Target: %d GPU(s) (simulated: %d GPU x %d XCD x %d CU = %d CUs, sym=%d, nps=%d)\n",
              c.num_gpu, c.sim_gpus(), c.xcd_per_gpu, c.cu_per_xcd, c.n_cu(), (int)c.sym, c.nps_mode);
  std::printf("  VRAM Breakdown (CacheLine=%zuB, MemReq=%zuB, Done=%zuB):\n",
              sizeof(CacheLine), sizeof(MemReq), sizeof(Done));
  std::printf("    L2 + MSHR deps : %7.1f MB\n", mb_l2);
  std::printf("    Infinity Cache : %7.1f MB\n", mb_ic);
  if (mb_sharers > 0.0) std::printf("    IC Dir Sharers : %7.1f MB\n", mb_sharers);
  std::printf("    HBM Banks/FSM  : %7.1f MB\n", mb_hbm);
  std::printf("    xGMI3 Links/VC : %7.2f MB (%d directed links)\n", mb_xgmi, c.num_gpu * (c.num_gpu - 1));
  std::printf("    In-flight Pool : %7.1f MB (cap %zu reqs)\n", mb_pool, cap);
  std::printf("    Total VRAM Est : %7.1f MB / %.0f MB (%.1f%%) -> %s\n",
              mb_tot, vram_4060, 100.0 * mb_tot / vram_4060,
              mb_tot < vram_4060 * 0.85 ? "FITS COMFORTABLY" : "OVER BUDGET");

  // Host RAM estimate (control plane Wave state ~5.7 KB/wave + L1/TLB + CPU backend mirror)
  const size_t n_waves = (size_t)c.n_cu() * (size_t)c.waves_per_cu;
  const double mb_waves = (double)(n_waves * 5800ull) / (1024.0 * 1024.0);
  const double mb_l1 = (double)((size_t)c.n_cu() * c.l1_sets * c.l1_ways * 24ull) / (1024.0 * 1024.0);
  const double mb_host = mb_waves + mb_l1 + mb_l2 + mb_ic + mb_sharers + mb_hbm + mb_xgmi + mb_pool;
  std::printf("  Host RAM Breakdown (est. %zu waves):\n", n_waves);
  std::printf("    Wave States    : %7.1f MB (~5.7 KB/wave)\n", mb_waves);
  std::printf("    L1/Data Plane  : %7.1f MB\n", mb_l1 + mb_l2 + mb_ic + mb_sharers + mb_hbm + mb_xgmi + mb_pool);
  std::printf("    Total Host Est : %7.1f MB\n", mb_host);
}

}  // namespace hsim
