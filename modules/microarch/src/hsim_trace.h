// hsim_trace.h — Wave/Workgroup trace loader (.htr) and dynamic rocprofv3 address stream injector.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#endif
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "hsim_core.h"

namespace hsim {

inline uint64_t parse_u64(const std::string& s) { return std::strtoull(s.c_str(), nullptr, 0); }
inline int parse_i32(const std::string& s) { return (int)std::strtol(s.c_str(), nullptr, 0); }

inline LdsWidth parse_lds_width(const std::string& s) {
  if (s == "b64") return LDS_B64;
  if (s == "r128") return LDS_R128;
  if (s == "w128") return LDS_W128;
  return LDS_B32;
}

inline bool apply_cycle_attr(Inst& ins, const std::string& s) {
  if (s.rfind("src2=", 0) == 0) { ins.src2 = (int16_t)parse_i32(s.substr(5)); return true; }
  if (s.rfind("src3=", 0) == 0) { ins.src3 = (int16_t)parse_i32(s.substr(5)); return true; }
  if (s.rfind("dst1=", 0) == 0) { ins.dst1 = (int16_t)parse_i32(s.substr(5)); return true; }
  if (s.rfind("dw=", 0) == 0)   { ins.dst_w = (uint8_t)std::max(1, std::min(32, parse_i32(s.substr(3)))); return true; }
  if (s.rfind("s0w=", 0) == 0)  { ins.src0_w = (uint8_t)std::max(1, std::min(32, parse_i32(s.substr(4)))); return true; }
  if (s.rfind("s1w=", 0) == 0)  { ins.src1_w = (uint8_t)std::max(1, std::min(32, parse_i32(s.substr(4)))); return true; }
  if (s.rfind("s2w=", 0) == 0)  { ins.src2_w = (uint8_t)std::max(1, std::min(32, parse_i32(s.substr(4)))); return true; }
  if (s.rfind("s3w=", 0) == 0)  { ins.src3_w = (uint8_t)std::max(1, std::min(32, parse_i32(s.substr(4)))); return true; }
  if (s.rfind("bytes=", 0) == 0){ ins.inst_bytes = (uint8_t)std::max(4, std::min(16, parse_i32(s.substr(6)))); return true; }
  if (s.rfind("pc=", 0) == 0)   { ins.byte_pc = (uint32_t)parse_u64(s.substr(3)); return true; }
  if (s.rfind("div=", 0) == 0)  { if (parse_i32(s.substr(4))) ins.exec_flags |= 1u; return true; }
  return false;
}

inline bool is_mem_modifier(const std::string& s) {
  return s == "nt" || s == "sc0" || s == "sc1" || s.rfind("stride=", 0) == 0;
}

inline void apply_mem_modifier(const std::string& s, uint32_t& stride, uint8_t& flags) {
  if (s == "nt") flags |= MEM_NT;
  else if (s == "sc0") flags |= MEM_SC0;
  else if (s == "sc1") flags |= MEM_SC1;
  else if (s.rfind("stride=", 0) == 0) stride = (uint32_t)parse_i32(s.substr(7));
}

inline void parse_mem_pattern(const std::string& raw, MemPattern& out_pat, uint8_t& out_k) {
  out_pat = PAT_COALESCED;
  out_k = 0;
  if (raw == "strided") { out_pat = PAT_STRIDED; return; }
  if (raw == "broadcast") { out_pat = PAT_BROADCAST; return; }
  if (raw == "gather") { out_pat = PAT_GATHER; out_k = 0; return; }
  if (raw.rfind("gather(", 0) == 0) {
    size_t rp = raw.find(')');
    std::string num = (rp == std::string::npos) ? raw.substr(7) : raw.substr(7, rp - 7);
    int k = parse_i32(num);
    out_pat = PAT_GATHER;
    out_k = (uint8_t)std::max(1, std::min(63, k));
    return;
  }
  if (raw.rfind("gather:", 0) == 0) {
    int k = parse_i32(raw.substr(7));
    out_pat = PAT_GATHER;
    out_k = (uint8_t)std::max(1, std::min(63, k));
    return;
  }
}

inline void parse_header_kv(std::istringstream& iss, TraceHeader& hdr) {
  if (hdr.schema_ver == 0) hdr.schema_ver = 1;
  std::string kv;
  while (iss >> kv) {
    if (kv.rfind("schema_ver=", 0) == 0) hdr.schema_ver = (uint32_t)std::max(1, parse_i32(kv.substr(11)));
    else if (kv.rfind("arch=", 0) == 0) hdr.arch = kv.substr(5);
    else if (kv.rfind("name=", 0) == 0) hdr.name = kv.substr(5);
    else if (kv.rfind("grid=", 0) == 0) hdr.grid = (uint32_t)std::max(0, parse_i32(kv.substr(5)));
    else if (kv.rfind("block=", 0) == 0) hdr.block = (uint32_t)std::max(0, parse_i32(kv.substr(6)));
    else if (kv.rfind("waves_per_wg=", 0) == 0) {
      int w = std::max(0, parse_i32(kv.substr(13)));
      if (hdr.block == 0 && w > 0) hdr.block = (uint32_t)(w * 64);
    } else if (kv.rfind("gpus=", 0) == 0) hdr.gpus = (uint32_t)std::max(0, parse_i32(kv.substr(5)));
    else if (kv.rfind("k_tile_scale=", 0) == 0) hdr.k_tile_scale = std::max(0.0, std::strtod(kv.substr(13).c_str(), nullptr));
  }
}

inline MemDomain parse_mem_domain(const std::string& s) {
  if (s == "local") return DOM_LOCAL;
  if (s == "xgmi") return DOM_XGMI;
  if (s == "rdma") return DOM_RDMA;
  if (s == "host") return DOM_HOST;
  if (s == "sharp") return DOM_SHARP;
  return DOM_AUTO;
}

inline void apply_region_and_domain(Inst& ins, int& peer, bool explicit_vc,
                                    const std::vector<AddrRegion>& regions, int gpu_shift) {
  const uint64_t va_mask = (gpu_shift >= 64) ? ~0ull : ((1ull << gpu_shift) - 1ull);
  const uint64_t local_va = ins.addr & va_mask;
  if (ins.domain() == DOM_AUTO && !regions.empty()) {
    for (const auto& reg : regions) {
      if (local_va >= reg.base && local_va < reg.base + reg.size) {
        if (reg.domain != DOM_AUTO) ins.set_domain((MemDomain)reg.domain);
        if (peer < 0 && reg.gpu >= 0) peer = (int)reg.gpu;
        break;
      }
    }
  }
  if (ins.domain() == DOM_RDMA && !explicit_vc) {
    ins.set_vc_class(1u);
  }
}

// Add `off` to the intra-GPU VA of `a` without carrying into the `gpu << gpu_shift` home-GPU field,
// so template / loop offsets never corrupt the peer GPU of a remote LD/ST/ATOMIC.
inline uint64_t fold_remote_addr(uint64_t a, uint64_t off, int gpu_shift) {
  const uint64_t va_mask = (1ull << gpu_shift) - 1ull;
  return (a & ~va_mask) | ((a + off) & va_mask);
}

// Apply an explicit `peer=<gpu>` to a VMEM instruction: the address keeps its local VA and the
// home-GPU field is set to `peer`, which is what `is_remote()` / `remote` counters key on.
inline void apply_peer_inst(Inst& ins, int peer, int gpu_shift) {
  if (peer < 0) return;
  if (ins.op != OP_LD && ins.op != OP_ST && ins.op != OP_CP_ASYNC && ins.op != OP_ATOMIC &&
      ins.op != OP_SDMA && ins.op != OP_SDMA_BCST && ins.op != OP_SDMA_ATOMIC) return;
  const uint64_t va_mask = (1ull << gpu_shift) - 1ull;
  if ((ins.addr & ~va_mask) != 0ull) return;  // instruction already targets an explicit peer
  ins.addr = ((uint64_t)(uint32_t)peer << gpu_shift) | (ins.addr & va_mask);
}

inline uint8_t parse_wait_op(const std::string& s) {
  if (s == "eq") return WAIT_EQ;
  if (s == "le") return WAIT_LE;
  if (s == "ne") return WAIT_NE;
  return WAIT_GE;
}

inline uint8_t parse_atomic_op(const std::string& s) {
  if (s == "min") return ATOMIC_MIN;
  if (s == "max") return ATOMIC_MAX;
  if (s == "cas") return ATOMIC_CAS;
  if (s == "swap") return ATOMIC_SWAP;
  if (s == "inc") return ATOMIC_INC;
  if (s == "dec") return ATOMIC_DEC;
  if (s == "and") return ATOMIC_AND;
  if (s == "or") return ATOMIC_OR;
  if (s == "xor") return ATOMIC_XOR;
  return ATOMIC_ADD;
}

inline uint8_t parse_atomic_dtype(const std::string& s) {
  if (s == "i64") return ADT_I64;
  if (s == "f32") return ADT_F32;
  if (s == "f64") return ADT_F64;
  if (s == "f16x2") return ADT_F16X2;
  if (s == "bf16x2") return ADT_BF16X2;
  return ADT_I32;
}

// ------------------------------------------------------------------ .htrb compact binary codec (v1 & v2)
struct HtrbMmapRegion {
  void* addr = nullptr;
  size_t len = 0;
  HtrbMmapRegion() = default;
  HtrbMmapRegion(const HtrbMmapRegion&) = delete;
  HtrbMmapRegion& operator=(const HtrbMmapRegion&) = delete;
  HtrbMmapRegion(HtrbMmapRegion&& o) noexcept : addr(o.addr), len(o.len) { o.addr = nullptr; o.len = 0; }
  HtrbMmapRegion& operator=(HtrbMmapRegion&& o) noexcept {
    if (this != &o) { reset(); addr = o.addr; len = o.len; o.addr = nullptr; o.len = 0; }
    return *this;
  }
  void reset() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    if (addr && len > 0) ::munmap(addr, len);
#endif
    addr = nullptr;
    len = 0;
  }
  ~HtrbMmapRegion() { reset(); }
};

struct HtrbV2Header {
  char magic[4];            // {'H', 'T', 'R', 'B'}
  uint16_t version;         // 2
  uint16_t flags;           // bit 0: has TraceHeader metadata
  uint32_t inst_size;       // sizeof(Inst)
  uint32_t ext_size;        // sizeof(InstExt)
  uint32_t n_phases;        // phase string table count
  uint32_t n_tmpls;         // WaveTemplate count
  uint32_t n_wgs;           // Workgroup count
  uint32_t reserved;        // 0
  uint64_t inst_sec_off;    // 64B-aligned offset to contiguous Inst[] pool
  uint64_t ext_sec_off;     // 64B-aligned offset to contiguous InstExt[] pool
  uint64_t meta_sec_off;    // 64B-aligned offset to metadata section
  uint64_t file_bytes;      // total file size in bytes
};
static_assert(sizeof(HtrbV2Header) == 64, "HtrbV2Header must be exactly 64 bytes");

inline constexpr size_t kHtrbMmapMinBytes = 4096;
inline constexpr uint64_t htrb_align64(uint64_t n) { return (n + 63ull) & ~63ull; }

inline bool save_htrb_trace_v1(const std::string& path, const std::vector<Workgroup>& grid,
                               const TraceHeader* hdr = nullptr) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "failed to open .htrb for writing: %s\n", path.c_str());
    return false;
  }
  auto wr_raw = [&](const void* p, size_t n) {
    if (n > 0) ofs.write(reinterpret_cast<const char*>(p), (std::streamsize)n);
  };
  auto wr_u8  = [&](uint8_t v)  { wr_raw(&v, 1); };
  auto wr_u16 = [&](uint16_t v) { wr_raw(&v, 2); };
  auto wr_u32 = [&](uint32_t v) { wr_raw(&v, 4); };
  auto wr_i32 = [&](int32_t v)  { wr_raw(&v, 4); };
  auto wr_f64 = [&](double v)   { wr_raw(&v, 8); };
  auto wr_str = [&](const std::string& s) {
    uint32_t n = (uint32_t)s.size();
    wr_u32(n);
    if (n > 0) wr_raw(s.data(), n);
  };
  auto wr_addr_table_map = [&](const std::unordered_map<uint32_t, std::vector<uint64_t>>& tbl) {
    wr_u32((uint32_t)tbl.size());
    for (const auto& kv : tbl) {
      wr_u32(kv.first);
      wr_u32((uint32_t)kv.second.size());
      if (!kv.second.empty()) wr_raw(kv.second.data(), kv.second.size() * sizeof(uint64_t));
    }
  };

  // Deduplicate shared WaveTemplate pointers and OP_PHASE names.
  std::vector<const WaveTemplate*> tmpls;
  std::unordered_map<const WaveTemplate*, int32_t> tmpl_id;
  std::vector<std::string> phase_names;
  std::unordered_map<uint32_t, uint32_t> phase_to_local;
  auto reg_phase = [&](uint32_t pid) -> uint32_t {
    auto it = phase_to_local.find(pid);
    if (it != phase_to_local.end()) return it->second;
    uint32_t lid = (uint32_t)phase_names.size();
    phase_to_local[pid] = lid;
    phase_names.push_back(phase_name((int)pid));
    return lid;
  };
  auto scan_insts_phases = [&](const std::vector<Inst>& vec) {
    for (const auto& ins : vec)
      if (ins.op == OP_PHASE) reg_phase(ins.aux);
  };
  for (const auto& wg : grid) {
    for (const auto& tp : wg.wave_tmpls) {
      if (tp && tmpl_id.find(tp.get()) == tmpl_id.end()) {
        tmpl_id[tp.get()] = (int32_t)tmpls.size();
        tmpls.push_back(tp.get());
        scan_insts_phases(tp->insts);
      }
    }
    for (const auto& wv : wg.waves) scan_insts_phases(wv);
  }
  auto wr_insts = [&](const std::vector<Inst>& vec) {
    wr_u32((uint32_t)vec.size());
    if (vec.empty()) return;
    bool has_phase = false;
    for (const auto& ins : vec) if (ins.op == OP_PHASE) { has_phase = true; break; }
    if (!has_phase) {
      wr_raw(vec.data(), vec.size() * sizeof(Inst));
    } else {
      std::vector<Inst> tmp = vec;
      for (auto& ins : tmp) if (ins.op == OP_PHASE) ins.aux = reg_phase(ins.aux);
      wr_raw(tmp.data(), tmp.size() * sizeof(Inst));
    }
  };

  // Magic + version + flags
  static constexpr char kMagic[4] = {'H', 'T', 'R', 'B'};
  wr_raw(kMagic, 4);
  wr_u16(1u);
  const uint16_t flags = (hdr && hdr->schema_ver > 0) ? 1u : 0u;
  wr_u16(flags);
  if (flags & 1u) {
    wr_u32(hdr->schema_ver);
    wr_u32(hdr->grid);
    wr_u32(hdr->block);
    wr_u32(hdr->gpus);
    wr_f64(hdr->k_tile_scale);
    wr_str(hdr->arch);
    wr_str(hdr->name);
    wr_u32((uint32_t)hdr->regions.size());
    if (!hdr->regions.empty()) wr_raw(hdr->regions.data(), hdr->regions.size() * sizeof(AddrRegion));
  }

  // Phase string table
  wr_u32((uint32_t)phase_names.size());
  for (const auto& pn : phase_names) wr_str(pn);

  // Templates table
  wr_u32((uint32_t)tmpls.size());
  for (const WaveTemplate* tp : tmpls) {
    wr_insts(tp->insts);
    wr_u32((uint32_t)tp->exts.size());
    if (!tp->exts.empty()) wr_raw(tp->exts.data(), tp->exts.size() * sizeof(InstExt));
    wr_u32((uint32_t)tp->addr_grps.size());
    if (!tp->addr_grps.empty()) wr_raw(tp->addr_grps.data(), tp->addr_grps.size());
    wr_addr_table_map(tp->addr_tables);
  }

  // Workgroups
  wr_u32((uint32_t)grid.size());
  for (const auto& wg : grid) {
    wr_i32(wg.target_gpu);
    wr_i32(wg.target_xcd);
    wr_i32(wg.vgprs_per_wave);
    wr_i32(wg.sgprs_per_wave);
    wr_i32(wg.lds_bytes);
    wr_i32(wg.granularity_coarse);
    wr_f64(wg.io_scale);
    const uint32_t nw = (uint32_t)wg.num_waves();
    wr_u32(nw);
    for (uint32_t k = 0; k < nw; ++k) {
      const bool is_tmpl = (k < wg.wave_tmpls.size() && wg.wave_tmpls[k] != nullptr);
      wr_u8(is_tmpl ? 1u : 0u);
      if (is_tmpl) {
        wr_i32(tmpl_id[wg.wave_tmpls[k].get()]);
        WaveBinding wb = wg.wave_binding(k);
        wr_raw(&wb, sizeof(WaveBinding));
      } else {
        wr_insts(wg.waves[k]);
        const std::vector<InstExt> empty_ext;
        const auto& ext = (k < wg.wave_exts.size()) ? wg.wave_exts[k] : empty_ext;
        wr_u32((uint32_t)ext.size());
        if (!ext.empty()) wr_raw(ext.data(), ext.size() * sizeof(InstExt));
      }
      const std::vector<uint64_t> empty_va;
      const auto& vas = (k < wg.wave_addrs.size()) ? wg.wave_addrs[k] : empty_va;
      wr_u32((uint32_t)vas.size());
      if (!vas.empty()) wr_raw(vas.data(), vas.size() * sizeof(uint64_t));
      const std::unordered_map<uint32_t, std::vector<uint64_t>> empty_tbl;
      const auto& tbl = (k < wg.wave_addr_tables.size()) ? wg.wave_addr_tables[k] : empty_tbl;
      wr_addr_table_map(tbl);
    }
  }
  ofs.flush();
  return ofs.good();
}

inline bool save_htrb_trace_v2(const std::string& path, const std::vector<Workgroup>& grid,
                               const TraceHeader* hdr = nullptr) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "failed to open .htrb v2 for writing: %s\n", path.c_str());
    return false;
  }
  std::vector<uint8_t> meta;
  auto ap_raw = [&](const void* p, size_t n) {
    if (n == 0) return;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    meta.insert(meta.end(), b, b + n);
  };
  auto ap_u8  = [&](uint8_t v)  { ap_raw(&v, 1); };
  auto ap_u32 = [&](uint32_t v) { ap_raw(&v, 4); };
  auto ap_i32 = [&](int32_t v)  { ap_raw(&v, 4); };
  auto ap_u64 = [&](uint64_t v) { ap_raw(&v, 8); };
  auto ap_f64 = [&](double v)   { ap_raw(&v, 8); };
  auto ap_str = [&](const std::string& s) {
    const uint32_t n = (uint32_t)s.size();
    ap_u32(n);
    if (n > 0) ap_raw(s.data(), n);
  };
  auto ap_addr_table_map = [&](const std::unordered_map<uint32_t, std::vector<uint64_t>>& tbl) {
    ap_u32((uint32_t)tbl.size());
    for (const auto& kv : tbl) {
      ap_u32(kv.first);
      ap_u32((uint32_t)kv.second.size());
      if (!kv.second.empty()) ap_raw(kv.second.data(), kv.second.size() * sizeof(uint64_t));
    }
  };

  // Deduplicate shared WaveTemplate pointers and OP_PHASE names.
  std::vector<const WaveTemplate*> tmpls;
  std::unordered_map<const WaveTemplate*, int32_t> tmpl_id;
  std::vector<std::string> phase_names;
  std::unordered_map<uint32_t, uint32_t> phase_to_local;
  auto reg_phase = [&](uint32_t pid) -> uint32_t {
    auto it = phase_to_local.find(pid);
    if (it != phase_to_local.end()) return it->second;
    const uint32_t lid = (uint32_t)phase_names.size();
    phase_to_local[pid] = lid;
    phase_names.push_back(phase_name((int)pid));
    return lid;
  };
  auto scan_insts_phases = [&](const std::vector<Inst>& vec) {
    for (const auto& ins : vec)
      if (ins.op == OP_PHASE) reg_phase(ins.aux);
  };
  for (const auto& wg : grid) {
    for (const auto& tp : wg.wave_tmpls) {
      if (tp && tmpl_id.find(tp.get()) == tmpl_id.end()) {
        tmpl_id[tp.get()] = (int32_t)tmpls.size();
        tmpls.push_back(tp.get());
        scan_insts_phases(tp->insts);
      }
    }
    for (const auto& wv : wg.waves) scan_insts_phases(wv);
  }

  // Pack all Inst / InstExt slices contiguously into 64B-aligned pools.
  std::vector<Inst> inst_pool;
  std::vector<InstExt> ext_pool;
  auto push_insts = [&](const std::vector<Inst>& vec) -> std::pair<uint64_t, uint32_t> {
    const uint64_t off = (uint64_t)inst_pool.size();
    if (!vec.empty()) {
      inst_pool.insert(inst_pool.end(), vec.begin(), vec.end());
      for (size_t i = 0; i < vec.size(); ++i) {
        Inst& dst = inst_pool[(size_t)off + i];
        if (dst.op == OP_PHASE) dst.aux = reg_phase(dst.aux);
      }
    }
    return {off, (uint32_t)vec.size()};
  };
  auto push_exts = [&](const std::vector<InstExt>& vec) -> std::pair<uint64_t, uint32_t> {
    const uint64_t off = (uint64_t)ext_pool.size();
    if (!vec.empty()) ext_pool.insert(ext_pool.end(), vec.begin(), vec.end());
    return {off, (uint32_t)vec.size()};
  };

  // Reserve pool counts header at start of meta (filled after packing).
  ap_u64(0);
  ap_u64(0);

  const uint16_t flags = (hdr && hdr->schema_ver > 0) ? 1u : 0u;
  if (flags & 1u) {
    ap_u32(hdr->schema_ver);
    ap_u32(hdr->grid);
    ap_u32(hdr->block);
    ap_u32(hdr->gpus);
    ap_f64(hdr->k_tile_scale);
    ap_str(hdr->arch);
    ap_str(hdr->name);
    ap_u32((uint32_t)hdr->regions.size());
    if (!hdr->regions.empty()) ap_raw(hdr->regions.data(), hdr->regions.size() * sizeof(AddrRegion));
  }

  // Phase string table
  for (const auto& pn : phase_names) ap_str(pn);

  // Templates descriptors referencing inst_pool / ext_pool
  for (const WaveTemplate* tp : tmpls) {
    const auto ir = push_insts(tp->insts);
    const auto er = push_exts(tp->exts);
    ap_u64(ir.first);
    ap_u32(ir.second);
    ap_u64(er.first);
    ap_u32(er.second);
    ap_u32((uint32_t)tp->addr_grps.size());
    if (!tp->addr_grps.empty()) ap_raw(tp->addr_grps.data(), tp->addr_grps.size());
    ap_addr_table_map(tp->addr_tables);
  }

  // Workgroups
  const std::vector<InstExt> empty_ext;
  const std::vector<uint64_t> empty_va;
  const std::unordered_map<uint32_t, std::vector<uint64_t>> empty_tbl;
  for (const auto& wg : grid) {
    ap_i32(wg.target_gpu);
    ap_i32(wg.target_xcd);
    ap_i32(wg.vgprs_per_wave);
    ap_i32(wg.sgprs_per_wave);
    ap_i32(wg.lds_bytes);
    ap_i32(wg.granularity_coarse);
    ap_f64(wg.io_scale);
    const uint32_t nw = (uint32_t)wg.num_waves();
    ap_u32(nw);
    for (uint32_t k = 0; k < nw; ++k) {
      const bool is_tmpl = (k < wg.wave_tmpls.size() && wg.wave_tmpls[k] != nullptr);
      ap_u8(is_tmpl ? 1u : 0u);
      if (is_tmpl) {
        ap_i32(tmpl_id[wg.wave_tmpls[k].get()]);
        WaveBinding wb = wg.wave_binding(k);
        ap_raw(&wb, sizeof(WaveBinding));
      } else {
        const auto ir = push_insts(wg.waves[k]);
        const auto& ext = (k < wg.wave_exts.size()) ? wg.wave_exts[k] : empty_ext;
        const auto er = push_exts(ext);
        ap_u64(ir.first);
        ap_u32(ir.second);
        ap_u64(er.first);
        ap_u32(er.second);
      }
      const auto& vas = (k < wg.wave_addrs.size()) ? wg.wave_addrs[k] : empty_va;
      ap_u32((uint32_t)vas.size());
      if (!vas.empty()) ap_raw(vas.data(), vas.size() * sizeof(uint64_t));
      const auto& tbl = (k < wg.wave_addr_tables.size()) ? wg.wave_addr_tables[k] : empty_tbl;
      ap_addr_table_map(tbl);
    }
  }

  const uint64_t inst_count = (uint64_t)inst_pool.size();
  const uint64_t ext_count = (uint64_t)ext_pool.size();
  std::memcpy(meta.data(), &inst_count, 8);
  std::memcpy(meta.data() + 8, &ext_count, 8);

  const uint64_t inst_bytes = inst_count * (uint64_t)sizeof(Inst);
  const uint64_t ext_bytes = ext_count * (uint64_t)sizeof(InstExt);
  const uint64_t inst_sec_off = htrb_align64(sizeof(HtrbV2Header));
  const uint64_t ext_sec_off = htrb_align64(inst_sec_off + inst_bytes);
  const uint64_t meta_sec_off = htrb_align64(ext_sec_off + ext_bytes);
  const uint64_t file_bytes = meta_sec_off + (uint64_t)meta.size();

  HtrbV2Header h{};
  h.magic[0] = 'H'; h.magic[1] = 'T'; h.magic[2] = 'R'; h.magic[3] = 'B';
  h.version = 2u;
  h.flags = flags;
  h.inst_size = (uint32_t)sizeof(Inst);
  h.ext_size = (uint32_t)sizeof(InstExt);
  h.n_phases = (uint32_t)phase_names.size();
  h.n_tmpls = (uint32_t)tmpls.size();
  h.n_wgs = (uint32_t)grid.size();
  h.reserved = 0u;
  h.inst_sec_off = inst_sec_off;
  h.ext_sec_off = ext_sec_off;
  h.meta_sec_off = meta_sec_off;
  h.file_bytes = file_bytes;

  static const uint8_t kZeroPad[64] = {};
  ofs.write(reinterpret_cast<const char*>(&h), (std::streamsize)sizeof(h));
  if (inst_bytes > 0) ofs.write(reinterpret_cast<const char*>(inst_pool.data()), (std::streamsize)inst_bytes);
  if (ext_sec_off > inst_sec_off + inst_bytes)
    ofs.write(reinterpret_cast<const char*>(kZeroPad), (std::streamsize)(ext_sec_off - (inst_sec_off + inst_bytes)));
  if (ext_bytes > 0) ofs.write(reinterpret_cast<const char*>(ext_pool.data()), (std::streamsize)ext_bytes);
  if (meta_sec_off > ext_sec_off + ext_bytes)
    ofs.write(reinterpret_cast<const char*>(kZeroPad), (std::streamsize)(meta_sec_off - (ext_sec_off + ext_bytes)));
  if (!meta.empty()) ofs.write(reinterpret_cast<const char*>(meta.data()), (std::streamsize)meta.size());
  ofs.flush();
  return ofs.good();
}

inline bool save_htrb_trace(const std::string& path, const std::vector<Workgroup>& grid,
                            const TraceHeader* hdr = nullptr) {
  const char* ev = std::getenv("HSIM_HTRB_VER");
  if (ev && std::strcmp(ev, "1") == 0) return save_htrb_trace_v1(path, grid, hdr);
  return save_htrb_trace_v2(path, grid, hdr);
}

inline bool parse_htrb_v2_buffer(const uint8_t* base, size_t file_sz, const std::string& path,
                                 std::vector<Workgroup>& grid, TraceHeader* out_header) {
  if (file_sz < sizeof(HtrbV2Header)) {
    std::fprintf(stderr, "truncated .htrb v2 header in %s\n", path.c_str());
    return false;
  }
  HtrbV2Header h{};
  std::memcpy(&h, base, sizeof(HtrbV2Header));
  if (std::memcmp(h.magic, "HTRB", 4) != 0 || h.version != 2u ||
      h.inst_size != (uint32_t)sizeof(Inst) || h.ext_size != (uint32_t)sizeof(InstExt) ||
      (h.inst_sec_off & 63ull) != 0 || (h.ext_sec_off & 63ull) != 0 || (h.meta_sec_off & 63ull) != 0 ||
      h.inst_sec_off < sizeof(HtrbV2Header) || h.ext_sec_off < h.inst_sec_off ||
      h.meta_sec_off < h.ext_sec_off || h.meta_sec_off > file_sz || h.file_bytes > file_sz) {
    std::fprintf(stderr, "invalid .htrb v2 header/alignment in %s\n", path.c_str());
    return false;
  }

  size_t pos = (size_t)h.meta_sec_off;
  const size_t limit = (size_t)h.file_bytes;
  auto rd_raw = [&](void* dst, size_t n) -> bool {
    if (n > limit - pos) return false;
    if (n > 0) std::memcpy(dst, base + pos, n);
    pos += n;
    return true;
  };
  auto rd_u8  = [&](uint8_t& v)  { return rd_raw(&v, 1); };
  auto rd_u32 = [&](uint32_t& v) { return rd_raw(&v, 4); };
  auto rd_i32 = [&](int32_t& v)  { return rd_raw(&v, 4); };
  auto rd_u64 = [&](uint64_t& v) { return rd_raw(&v, 8); };
  auto rd_f64 = [&](double& v)   { return rd_raw(&v, 8); };
  auto rd_str = [&](std::string& s) -> bool {
    uint32_t n = 0;
    if (!rd_u32(n) || n > limit - pos) return false;
    s.assign(reinterpret_cast<const char*>(base + pos), n);
    pos += n;
    return true;
  };
  auto rd_addr_table_map = [&](std::unordered_map<uint32_t, std::vector<uint64_t>>& tbl) -> bool {
    uint32_t nt = 0;
    if (!rd_u32(nt)) return false;
    tbl.clear();
    for (uint32_t i = 0; i < nt; ++i) {
      uint32_t pc = 0, nv = 0;
      if (!rd_u32(pc) || !rd_u32(nv)) return false;
      const size_t bytes = (size_t)nv * sizeof(uint64_t);
      if (bytes > limit - pos) return false;
      std::vector<uint64_t> v(nv);
      if (nv > 0) std::memcpy(v.data(), base + pos, bytes);
      pos += bytes;
      tbl[pc] = std::move(v);
    }
    return true;
  };

  uint64_t inst_count = 0, ext_count = 0;
  if (!rd_u64(inst_count) || !rd_u64(ext_count)) return false;
  if (inst_count * (uint64_t)sizeof(Inst) > (h.ext_sec_off - h.inst_sec_off) ||
      ext_count * (uint64_t)sizeof(InstExt) > (h.meta_sec_off - h.ext_sec_off)) {
    std::fprintf(stderr, "invalid .htrb v2 section bounds in %s\n", path.c_str());
    return false;
  }
  const Inst* inst_pool = reinterpret_cast<const Inst*>(base + h.inst_sec_off);
  const InstExt* ext_pool = reinterpret_cast<const InstExt*>(base + h.ext_sec_off);

  TraceHeader hdr;
  if (h.flags & 1u) {
    uint32_t nr = 0;
    if (!rd_u32(hdr.schema_ver) || !rd_u32(hdr.grid) || !rd_u32(hdr.block) || !rd_u32(hdr.gpus) ||
        !rd_f64(hdr.k_tile_scale) || !rd_str(hdr.arch) || !rd_str(hdr.name) || !rd_u32(nr)) return false;
    const size_t rbytes = (size_t)nr * sizeof(AddrRegion);
    if (rbytes > limit - pos) return false;
    hdr.regions.resize(nr);
    if (nr > 0) std::memcpy(hdr.regions.data(), base + pos, rbytes);
    pos += rbytes;
  }
  if (out_header) *out_header = hdr;

  std::vector<uint32_t> phase_map(h.n_phases, 0u);
  for (uint32_t i = 0; i < h.n_phases; ++i) {
    std::string pn;
    if (!rd_str(pn)) return false;
    phase_map[i] = intern_phase(pn);
  }
  auto load_insts_slice = [&](uint64_t off, uint32_t cnt, std::vector<Inst>& out) -> bool {
    if (off > inst_count || (uint64_t)cnt > inst_count - off) return false;
    if (cnt == 0) { out.clear(); return true; }
    out.resize(cnt);
    std::memcpy(out.data(), inst_pool + off, (size_t)cnt * sizeof(Inst));
    if (!phase_map.empty()) {
      for (auto& ins : out) {
        if (ins.op == OP_PHASE && ins.aux < phase_map.size()) ins.aux = phase_map[ins.aux];
      }
    }
    return true;
  };
  auto load_exts_slice = [&](uint64_t off, uint32_t cnt, std::vector<InstExt>& out) -> bool {
    if (off > ext_count || (uint64_t)cnt > ext_count - off) return false;
    if (cnt == 0) { out.clear(); return true; }
    out.resize(cnt);
    std::memcpy(out.data(), ext_pool + off, (size_t)cnt * sizeof(InstExt));
    return true;
  };

  std::vector<std::shared_ptr<WaveTemplate>> tmpls(h.n_tmpls);
  for (uint32_t i = 0; i < h.n_tmpls; ++i) {
    auto wt = std::make_shared<WaveTemplate>();
    uint64_t ioff = 0, eoff = 0;
    uint32_t ni = 0, ne = 0, ng = 0;
    if (!rd_u64(ioff) || !rd_u32(ni) || !rd_u64(eoff) || !rd_u32(ne) || !rd_u32(ng)) return false;
    if (!load_insts_slice(ioff, ni, wt->insts) || !load_exts_slice(eoff, ne, wt->exts)) return false;
    if (ng > limit - pos) return false;
    wt->addr_grps.resize(ng);
    if (ng > 0) std::memcpy(wt->addr_grps.data(), base + pos, ng);
    pos += ng;
    if (!rd_addr_table_map(wt->addr_tables)) return false;
    tmpls[i] = std::move(wt);
  }

  grid.clear();
  grid.reserve(h.n_wgs);
  for (uint32_t wi = 0; wi < h.n_wgs; ++wi) {
    Workgroup wg;
    uint32_t nw = 0;
    if (!rd_i32(wg.target_gpu) || !rd_i32(wg.target_xcd) || !rd_i32(wg.vgprs_per_wave) ||
        !rd_i32(wg.sgprs_per_wave) || !rd_i32(wg.lds_bytes) || !rd_i32(wg.granularity_coarse) ||
        !rd_f64(wg.io_scale) || !rd_u32(nw)) return false;
    wg.waves.resize(nw);
    wg.wave_exts.resize(nw);
    wg.wave_addrs.resize(nw);
    wg.wave_addr_tables.resize(nw);
    bool any_tmpl = false;
    for (uint32_t k = 0; k < nw; ++k) {
      uint8_t is_tmpl = 0;
      if (!rd_u8(is_tmpl)) return false;
      if (is_tmpl) {
        if (!any_tmpl) { wg.wave_tmpls.resize(nw); wg.wave_bindings.resize(nw); any_tmpl = true; }
        int32_t tid = -1;
        if (!rd_i32(tid) || tid < 0 || (uint32_t)tid >= h.n_tmpls) return false;
        wg.wave_tmpls[k] = tmpls[(uint32_t)tid];
        if (!rd_raw(&wg.wave_bindings[k], sizeof(WaveBinding))) return false;
      } else {
        uint64_t ioff = 0, eoff = 0;
        uint32_t ni = 0, ne = 0;
        if (!rd_u64(ioff) || !rd_u32(ni) || !rd_u64(eoff) || !rd_u32(ne)) return false;
        if (!load_insts_slice(ioff, ni, wg.waves[k]) || !load_exts_slice(eoff, ne, wg.wave_exts[k])) return false;
      }
      uint32_t nva = 0;
      if (!rd_u32(nva)) return false;
      const size_t vbytes = (size_t)nva * sizeof(uint64_t);
      if (vbytes > limit - pos) return false;
      wg.wave_addrs[k].resize(nva);
      if (nva > 0) std::memcpy(wg.wave_addrs[k].data(), base + pos, vbytes);
      pos += vbytes;
      if (!rd_addr_table_map(wg.wave_addr_tables[k])) return false;
    }
    grid.push_back(std::move(wg));
  }
  return !grid.empty();
}

inline bool load_htrb_trace_v2(const std::string& path, std::vector<Workgroup>& grid,
                               TraceHeader* out_header = nullptr,
                               std::shared_ptr<HtrbMmapRegion>* out_mmap = nullptr) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0 || st.st_size < (off_t)sizeof(HtrbV2Header)) {
    std::fprintf(stderr, "failed to stat .htrb v2 trace: %s\n", path.c_str());
    return false;
  }
  const size_t fsz = (size_t)st.st_size;
#if defined(__unix__) || defined(__APPLE__)
  const char* no_mmap_env = std::getenv("HSIM_HTRB_NO_MMAP");
  const bool use_mmap = (fsz >= kHtrbMmapMinBytes) && !(no_mmap_env && std::strcmp(no_mmap_env, "1") == 0);
  if (use_mmap) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
      void* p = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (p != MAP_FAILED) {
        auto reg = std::make_shared<HtrbMmapRegion>();
        reg->addr = p;
        reg->len = fsz;
        const bool ok = parse_htrb_v2_buffer(reinterpret_cast<const uint8_t*>(p), fsz, path, grid, out_header);
        if (ok && out_mmap) *out_mmap = std::move(reg);
        return ok;
      }
    }
  }
#endif
  // Safe fallback to single read() for small files or non-POSIX platforms.
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "failed to open .htrb v2 trace: %s\n", path.c_str());
    return false;
  }
  std::vector<uint8_t> buf(fsz);
  ifs.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)fsz);
  if ((size_t)ifs.gcount() != fsz) {
    std::fprintf(stderr, "short read on .htrb v2 trace: %s\n", path.c_str());
    return false;
  }
  return parse_htrb_v2_buffer(buf.data(), fsz, path, grid, out_header);
}

inline bool load_htrb_trace(const std::string& path, std::vector<Workgroup>& grid,
                            TraceHeader* out_header = nullptr,
                            std::shared_ptr<HtrbMmapRegion>* out_mmap = nullptr) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "failed to open .htrb trace: %s\n", path.c_str());
    return false;
  }
  grid.clear();
  auto rd_raw = [&](void* p, size_t n) -> bool {
    if (n == 0) return true;
    ifs.read(reinterpret_cast<char*>(p), (std::streamsize)n);
    return ifs.good();
  };
  auto rd_u8  = [&](uint8_t& v)  { return rd_raw(&v, 1); };
  auto rd_u16 = [&](uint16_t& v) { return rd_raw(&v, 2); };
  auto rd_u32 = [&](uint32_t& v) { return rd_raw(&v, 4); };
  auto rd_i32 = [&](int32_t& v)  { return rd_raw(&v, 4); };
  auto rd_f64 = [&](double& v)   { return rd_raw(&v, 8); };
  auto rd_str = [&](std::string& s) -> bool {
    uint32_t n = 0;
    if (!rd_u32(n)) return false;
    s.resize(n);
    return n == 0 || rd_raw(&s[0], n);
  };
  auto rd_addr_table_map = [&](std::unordered_map<uint32_t, std::vector<uint64_t>>& tbl) -> bool {
    uint32_t nt = 0;
    if (!rd_u32(nt)) return false;
    tbl.clear();
    for (uint32_t i = 0; i < nt; ++i) {
      uint32_t pc = 0, nv = 0;
      if (!rd_u32(pc) || !rd_u32(nv)) return false;
      std::vector<uint64_t> v(nv);
      if (nv > 0 && !rd_raw(v.data(), (size_t)nv * sizeof(uint64_t))) return false;
      tbl[pc] = std::move(v);
    }
    return true;
  };

  char magic[4] = {};
  uint16_t ver = 0, flags = 0;
  if (!rd_raw(magic, 4) || std::memcmp(magic, "HTRB", 4) != 0 || !rd_u16(ver) || !rd_u16(flags)) {
    std::fprintf(stderr, "invalid .htrb header in %s\n", path.c_str());
    return false;
  }
  if (ver == 2u) {
    ifs.close();
    return load_htrb_trace_v2(path, grid, out_header, out_mmap);
  }
  if (ver != 1u) {
    std::fprintf(stderr, "unsupported .htrb version %u in %s\n", (unsigned)ver, path.c_str());
    return false;
  }
  TraceHeader hdr;
  if (flags & 1u) {
    uint32_t nr = 0;
    if (!rd_u32(hdr.schema_ver) || !rd_u32(hdr.grid) || !rd_u32(hdr.block) || !rd_u32(hdr.gpus) ||
        !rd_f64(hdr.k_tile_scale) || !rd_str(hdr.arch) || !rd_str(hdr.name) || !rd_u32(nr)) return false;
    hdr.regions.resize(nr);
    if (nr > 0 && !rd_raw(hdr.regions.data(), (size_t)nr * sizeof(AddrRegion))) return false;
  }
  if (out_header) *out_header = hdr;

  uint32_t n_phases = 0;
  if (!rd_u32(n_phases)) return false;
  std::vector<uint32_t> phase_map(n_phases, 0u);
  for (uint32_t i = 0; i < n_phases; ++i) {
    std::string pn;
    if (!rd_str(pn)) return false;
    phase_map[i] = intern_phase(pn);
  }
  auto remap_phases = [&](std::vector<Inst>& vec) {
    for (auto& ins : vec) {
      if (ins.op == OP_PHASE && ins.aux < phase_map.size()) ins.aux = phase_map[ins.aux];
    }
  };

  uint32_t n_tmpls = 0;
  if (!rd_u32(n_tmpls)) return false;
  std::vector<std::shared_ptr<WaveTemplate>> tmpls(n_tmpls);
  for (uint32_t i = 0; i < n_tmpls; ++i) {
    auto wt = std::make_shared<WaveTemplate>();
    uint32_t ni = 0, ne = 0, ng = 0;
    if (!rd_u32(ni)) return false;
    wt->insts.resize(ni);
    if (ni > 0 && !rd_raw(wt->insts.data(), (size_t)ni * sizeof(Inst))) return false;
    remap_phases(wt->insts);
    if (!rd_u32(ne)) return false;
    wt->exts.resize(ne);
    if (ne > 0 && !rd_raw(wt->exts.data(), (size_t)ne * sizeof(InstExt))) return false;
    if (!rd_u32(ng)) return false;
    wt->addr_grps.resize(ng);
    if (ng > 0 && !rd_raw(wt->addr_grps.data(), ng)) return false;
    if (!rd_addr_table_map(wt->addr_tables)) return false;
    tmpls[i] = std::move(wt);
  }

  uint32_t n_wgs = 0;
  if (!rd_u32(n_wgs)) return false;
  grid.reserve(n_wgs);
  for (uint32_t wi = 0; wi < n_wgs; ++wi) {
    Workgroup wg;
    uint32_t nw = 0;
    if (!rd_i32(wg.target_gpu) || !rd_i32(wg.target_xcd) || !rd_i32(wg.vgprs_per_wave) ||
        !rd_i32(wg.sgprs_per_wave) || !rd_i32(wg.lds_bytes) || !rd_i32(wg.granularity_coarse) ||
        !rd_f64(wg.io_scale) || !rd_u32(nw)) return false;
    wg.waves.resize(nw);
    wg.wave_exts.resize(nw);
    wg.wave_addrs.resize(nw);
    wg.wave_addr_tables.resize(nw);
    bool any_tmpl = false;
    for (uint32_t k = 0; k < nw; ++k) {
      uint8_t is_tmpl = 0;
      if (!rd_u8(is_tmpl)) return false;
      if (is_tmpl) {
        if (!any_tmpl) { wg.wave_tmpls.resize(nw); wg.wave_bindings.resize(nw); any_tmpl = true; }
        int32_t tid = -1;
        if (!rd_i32(tid) || tid < 0 || (uint32_t)tid >= n_tmpls) return false;
        wg.wave_tmpls[k] = tmpls[(uint32_t)tid];
        if (!rd_raw(&wg.wave_bindings[k], sizeof(WaveBinding))) return false;
      } else {
        uint32_t ni = 0, ne = 0;
        if (!rd_u32(ni)) return false;
        wg.waves[k].resize(ni);
        if (ni > 0 && !rd_raw(wg.waves[k].data(), (size_t)ni * sizeof(Inst))) return false;
        remap_phases(wg.waves[k]);
        if (!rd_u32(ne)) return false;
        wg.wave_exts[k].resize(ne);
        if (ne > 0 && !rd_raw(wg.wave_exts[k].data(), (size_t)ne * sizeof(InstExt))) return false;
      }
      uint32_t nva = 0;
      if (!rd_u32(nva)) return false;
      wg.wave_addrs[k].resize(nva);
      if (nva > 0 && !rd_raw(wg.wave_addrs[k].data(), (size_t)nva * sizeof(uint64_t))) return false;
      if (!rd_addr_table_map(wg.wave_addr_tables[k])) return false;
    }
    grid.push_back(std::move(wg));
  }
  return !grid.empty();
}

inline bool file_is_htrb(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;
  char magic[4] = {};
  ifs.read(magic, 4);
  return ifs.gcount() == 4 && std::memcmp(magic, "HTRB", 4) == 0;
}

inline bool load_htr_trace_uncached(const std::string& path, std::vector<Workgroup>& grid, int gpu_shift = 40,
                                    TraceHeader* out_header = nullptr,
                                    std::shared_ptr<HtrbMmapRegion>* out_mmap = nullptr) {
  if (file_is_htrb(path)) return load_htrb_trace(path, grid, out_header, out_mmap);
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "failed to open trace: %s\n", path.c_str());
    return false;
  }
  grid.clear();

  struct PendingFixup { size_t inst_idx = 0; std::string label; BranchMode mode = BR_PROB; uint8_t field = 0; };
  struct LoopFrame { size_t start_pc = 0; int count = 0; uint64_t stride = 0; bool skipping = false; };
  // field: 0 = aux (branch_aux), 1 = claim_lbl0, 2 = claim_lbl1, 3 = claim_lbl2
  auto patch_fixup = [](Inst& ins, std::vector<InstExt>& exts, const PendingFixup& fx, uint32_t tgt) {
    if (fx.field >= 1 && fx.field <= 3) {
      if (ins.ext_idx < 0) { ins.ext_idx = (int32_t)exts.size(); exts.emplace_back(); }
      InstExt& ex = exts[(size_t)ins.ext_idx];
      if (fx.field == 1) ex.claim_lbl0 = tgt;
      else if (fx.field == 2) ex.claim_lbl1 = tgt;
      else ex.claim_lbl2 = tgt;
    } else {
      ins.aux = branch_aux(tgt, fx.mode);
    }
  };
  bool in_wg = false, in_wave = false, in_template = false;
  std::string cur_template_name;
  Workgroup cur_wg;
  std::vector<Inst> cur_wave;
  std::vector<InstExt> cur_wave_exts;
  std::vector<uint8_t> cur_wave_grps;
  std::vector<uint64_t> cur_wave_addrs;
  std::unordered_map<uint32_t, std::vector<uint64_t>> cur_wave_addr_tables;
  std::vector<AddrRegion> regions;
  TraceHeader hdr;
  std::vector<LoopFrame> loop_stack;
  std::unordered_map<std::string, size_t> labels;
  std::vector<PendingFixup> fixups;
  std::unordered_map<std::string, std::shared_ptr<WaveTemplate>> templates;

  auto is_skipping = [&]() { return !loop_stack.empty() && loop_stack.back().skipping; };
  auto attach_ext = [&](Inst& ins, const InstExt& ext) {
    ins.ext_idx = (int32_t)cur_wave_exts.size();
    cur_wave_exts.push_back(ext);
  };
  auto emit = [&](const Inst& inst, uint8_t grp = 255) {
    if (is_skipping()) return;
    cur_wave.push_back(inst);
    if (in_template) cur_wave_grps.push_back(grp);
  };

  std::string line;
  int lineno = 0;
  while (std::getline(ifs, line)) {
    ++lineno;
    auto hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    std::istringstream iss(line);
    std::string tok;
    if (!(iss >> tok)) continue;

    if (tok == "HEADER") {
      parse_header_kv(iss, hdr);
      continue;
    } else if (tok == "REGION") {
      // REGION <base> <size> [domain=<local|xgmi|rdma|host|sharp>] [gpu=<g>]
      AddrRegion reg;
      std::string a1, a2, kv;
      if (iss >> a1) reg.base = parse_u64(a1);
      if (iss >> a2) reg.size = parse_u64(a2);
      while (iss >> kv) {
        if (kv.rfind("domain=", 0) == 0) reg.domain = (uint8_t)parse_mem_domain(kv.substr(7));
        else if (kv.rfind("gpu=", 0) == 0) reg.gpu = (int16_t)parse_i32(kv.substr(4));
      }
      if (reg.size > 0) regions.push_back(reg);
      continue;
    } else if (tok == "TEMPLATE") {
      if (!(iss >> cur_template_name)) {
        std::fprintf(stderr, "%s:%d: TEMPLATE missing name\n", path.c_str(), lineno);
        return false;
      }
      in_template = true;
      cur_wave.clear();
      cur_wave_exts.clear();
      cur_wave_grps.clear();
      cur_wave_addrs.clear();
      cur_wave_addr_tables.clear();
      loop_stack.clear();
      labels.clear();
      fixups.clear();
    } else if (tok == "ENDTEMPLATE") {
      if (in_template) {
        if (cur_wave.empty() || cur_wave.back().op != OP_EXIT) {
          Inst ex; ex.op = OP_EXIT; cur_wave.push_back(ex); cur_wave_grps.push_back(255);
        }
        for (const auto& fx : fixups) {
          auto it = labels.find(fx.label);
          if (it == labels.end()) {
            std::fprintf(stderr, "%s:%d: undefined CFG label '%s'\n", path.c_str(), lineno, fx.label.c_str());
            return false;
          }
          patch_fixup(cur_wave[fx.inst_idx], cur_wave_exts, fx, (uint32_t)it->second);
        }
        auto wt = std::make_shared<WaveTemplate>();
        wt->insts = std::move(cur_wave);
        wt->exts = std::move(cur_wave_exts);
        wt->addr_grps = std::move(cur_wave_grps);
        wt->addr_tables = std::move(cur_wave_addr_tables);
        templates[cur_template_name] = std::move(wt);
      }
      in_template = false;
      cur_template_name.clear();
    } else if (tok == "WAVE_FROM") {
      std::string tname;
      if (!(iss >> tname)) {
        std::fprintf(stderr, "%s:%d: WAVE_FROM missing template name\n", path.c_str(), lineno);
        return false;
      }
      auto it = templates.find(tname);
      if (it == templates.end()) {
        std::fprintf(stderr, "%s:%d: unknown TEMPLATE '%s'\n", path.c_str(), lineno, tname.c_str());
        return false;
      }
      uint64_t offs[WaveBinding::kMaxGrps] = {0, 0, 0, 0, 0, 0, 0, 0};
      int16_t grp_peers[WaveBinding::kMaxGrps] = {-1, -1, -1, -1, -1, -1, -1, -1};
      uint16_t grp_scale_x16[WaveBinding::kMaxGrps] = {16, 16, 16, 16, 16, 16, 16, 16};
      uint64_t flag_off = 0;
      int wave_peer = -1;
      auto split_csv = [](const std::string& raw) {
        std::vector<std::string> out;
        std::stringstream ss(raw);
        std::string item;
        while (std::getline(ss, item, ',')) {
          if (!item.empty()) out.push_back(item);
        }
        return out;
      };
      auto to_scale_x16 = [](const std::string& raw) -> uint16_t {
        double v = std::strtod(raw.c_str(), nullptr);
        if (v <= 0.0) return 16u;
        long long q = std::llround(v * 16.0);
        if (q < 1) q = 1;
        if (q > 65535) q = 65535;
        return (uint16_t)q;
      };
      std::string kv;
      while (iss >> kv) {
        if (kv.rfind("offs=", 0) == 0) {
          auto items = split_csv(kv.substr(5));
          for (size_t j = 0; j < items.size() && j < (size_t)WaveBinding::kMaxGrps; ++j)
            offs[j] = parse_u64(items[j]);
        } else if (kv.rfind("peers=", 0) == 0) {
          auto items = split_csv(kv.substr(6));
          for (size_t j = 0; j < items.size() && j < (size_t)WaveBinding::kMaxGrps; ++j)
            grp_peers[j] = (int16_t)parse_i32(items[j]);
        } else if (kv.rfind("scales=", 0) == 0) {
          auto items = split_csv(kv.substr(7));
          for (size_t j = 0; j < items.size() && j < (size_t)WaveBinding::kMaxGrps; ++j)
            grp_scale_x16[j] = to_scale_x16(items[j]);
        } else if (kv.rfind("off", 0) == 0 && kv.size() > 4 && kv[3] >= '0' && kv[3] <= '7' && kv[4] == '=') {
          offs[kv[3] - '0'] = parse_u64(kv.substr(5));
        } else if (kv.rfind("peer", 0) == 0 && kv.size() > 5 && kv[4] >= '0' && kv[4] <= '7' && kv[5] == '=') {
          grp_peers[kv[4] - '0'] = (int16_t)parse_i32(kv.substr(6));
        } else if (kv.rfind("scale", 0) == 0 && kv.size() > 6 && kv[5] >= '0' && kv[5] <= '7' && kv[6] == '=') {
          grp_scale_x16[kv[5] - '0'] = to_scale_x16(kv.substr(7));
        } else if (kv.rfind("flag_off=", 0) == 0) {
          flag_off = parse_u64(kv.substr(9));
        } else if (kv.rfind("peer=", 0) == 0) {
          wave_peer = parse_i32(kv.substr(5));
        }
      }
      if (in_wg) {
        WaveBinding wb;
        bool any_grp = false;
        for (int j = 0; j < WaveBinding::kMaxGrps; ++j) {
          wb.offs[j] = offs[j];
          wb.grp_peers[j] = grp_peers[j];
          wb.grp_scale_x16[j] = grp_scale_x16[j];
          if (offs[j] != 0 || grp_peers[j] >= 0 || grp_scale_x16[j] != 16u) any_grp = true;
        }
        wb.flag_off = flag_off;
        wb.peer = (int16_t)wave_peer;
        wb.active = any_grp || (flag_off != 0) || (wave_peer >= 0);
        // Keep waves / wave_tmpls indices aligned if a WG mixes WAVE and WAVE_FROM
        while (cur_wg.wave_tmpls.size() < cur_wg.waves.size()) {
          cur_wg.wave_tmpls.push_back(nullptr);
          cur_wg.wave_bindings.push_back(WaveBinding{});
        }
        cur_wg.wave_tmpls.push_back(it->second);
        cur_wg.wave_bindings.push_back(wb);
        cur_wg.waves.emplace_back();
        cur_wg.wave_exts.emplace_back();
        cur_wg.wave_addrs.emplace_back();
        cur_wg.wave_addr_tables.emplace_back();
      }
    } else if (tok == "WG") {
      if (in_wg) {
        std::fprintf(stderr, "WARN: %s:%d: nested/unclosed WG before new WG\n", path.c_str(), lineno);
        if (!cur_wg.empty_waves()) grid.push_back(std::move(cur_wg));
      }
      in_wg = true; cur_wg = Workgroup();
      std::string kv;
      while (iss >> kv) {
        if (kv.rfind("gpu=", 0) == 0) cur_wg.target_gpu = parse_i32(kv.substr(4));
        else if (kv.rfind("xcd=", 0) == 0) cur_wg.target_xcd = parse_i32(kv.substr(4));
        else if (kv.rfind("vgprs=", 0) == 0) cur_wg.vgprs_per_wave = parse_i32(kv.substr(6));
        else if (kv.rfind("sgprs=", 0) == 0) cur_wg.sgprs_per_wave = parse_i32(kv.substr(6));
        else if (kv.rfind("lds=", 0) == 0) cur_wg.lds_bytes = parse_i32(kv.substr(4));
        else if (kv.rfind("granularity=", 0) == 0) cur_wg.granularity_coarse = (kv.substr(12) == "coarse") ? 1 : 0;
        else if (kv.rfind("io_scale=", 0) == 0) cur_wg.io_scale = std::max(1.0, std::strtod(kv.substr(9).c_str(), nullptr));
      }
    } else if (tok == "ENDWG") {
      if (in_wg && !cur_wg.empty_waves()) grid.push_back(std::move(cur_wg));
      in_wg = false;
    } else if (tok == "WAVE") {
      in_wave = true; cur_wave.clear(); cur_wave_exts.clear(); cur_wave_addrs.clear(); cur_wave_addr_tables.clear();
      loop_stack.clear(); labels.clear(); fixups.clear();
    } else if (tok == "ENDWAVE") {
      if (in_wave) {
        if (cur_wave.empty() || cur_wave.back().op != OP_EXIT) {
          Inst ex; ex.op = OP_EXIT; cur_wave.push_back(ex);
        }
        // Resolve symbolic CFG branch labels to exact instruction PCs
        for (const auto& fx : fixups) {
          auto it = labels.find(fx.label);
          if (it == labels.end()) {
            std::fprintf(stderr, "%s:%d: undefined CFG label '%s'\n", path.c_str(), lineno, fx.label.c_str());
            return false;
          }
          patch_fixup(cur_wave[fx.inst_idx], cur_wave_exts, fx, (uint32_t)it->second);
        }
        if (in_wg) {
          if (!cur_wg.wave_tmpls.empty()) {
            cur_wg.wave_tmpls.push_back(nullptr);
            cur_wg.wave_bindings.push_back(WaveBinding{});
          }
          cur_wg.waves.push_back(std::move(cur_wave));
          cur_wg.wave_exts.push_back(std::move(cur_wave_exts));
          cur_wg.wave_addrs.push_back(std::move(cur_wave_addrs));
          cur_wg.wave_addr_tables.push_back(std::move(cur_wave_addr_tables));
        }
      }
      in_wave = false;
    } else if (tok == "LOOP") {
      // Lower LOOP <count> [stride] ... ENDLOOP directly to OP_CBRANCH(BR_LOOP) at ENDLOOP.
      int cnt = 1;
      uint64_t stride = 0;
      std::string sc, ss;
      if (iss >> sc) cnt = std::max(0, parse_i32(sc));
      if (iss >> ss) stride = parse_u64(ss);
      loop_stack.push_back(LoopFrame{cur_wave.size(), cnt, stride, is_skipping() || cnt <= 0});
    } else if (tok == "ENDLOOP") {
      if (!loop_stack.empty()) {
        LoopFrame lf = loop_stack.back();
        loop_stack.pop_back();
        if (!lf.skipping && lf.count > 1 && cur_wave.size() > lf.start_pc) {
          Inst br;
          br.op = OP_CBRANCH;
          br.aux = branch_aux((uint32_t)lf.start_pc, BR_LOOP);
          br.nlines = (uint16_t)std::min(65535, lf.count);
          br.addr = lf.stride;
          emit(br);
        }
      }
    } else if (in_wave || in_template) {
      if (is_skipping()) continue;
      Inst ins;
      std::string a1, a2, a3, a4, a5;
      if (tok == "LABEL") {
        if (iss >> a1) {
          if (!a1.empty() && a1.back() == ':') a1.pop_back();
          labels[a1] = cur_wave.size();
        }
      } else if (tok == "BR") {
        if (!(iss >> a1)) { std::fprintf(stderr, "%s:%d: BR missing target label\n", path.c_str(), lineno); return false; }
        ins.op = OP_BRANCH; ins.aux = branch_aux(0, BR_PROB);
        std::string extra;
        while (iss >> extra) apply_cycle_attr(ins, extra);
        fixups.push_back(PendingFixup{cur_wave.size(), a1, BR_PROB});
        emit(ins);
      } else if (tok == "CBR") {
        if (!(iss >> a1)) {
          std::fprintf(stderr, "%s:%d: CBR missing target label\n", path.c_str(), lineno);
          return false;
        }
        ins.op = OP_CBRANCH;
        BranchMode mode = BR_PROB;
        ins.nlines = 5000;  // default 50%
        ins.addr = 0;
        InstExt ext;
        bool need_ext = false;
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("prob=", 0) == 0) {
            mode = BR_PROB;
            double p = std::atof(extra.substr(5).c_str());
            if (p < 0.0) p = 0.0;
            uint32_t bps = (p <= 1.0) ? (uint32_t)(p * 10000.0 + 0.5) : (uint32_t)p;
            if (bps > 10000u) bps = 10000u;
            ins.nlines = (uint16_t)bps;
          } else if (extra.rfind("loop=", 0) == 0) {
            mode = BR_LOOP;
            int trip = std::max(0, parse_i32(extra.substr(5)));
            if (trip > 65535) trip = 65535;
            ins.nlines = (uint16_t)trip;
          } else if (extra.rfind("stride=", 0) == 0) {
            ins.addr = parse_u64(extra.substr(7));
          } else if (extra.rfind("mask=", 0) == 0) {
            mode = BR_MASK;
            ins.addr = parse_u64(extra.substr(5));
          } else if (extra.rfind("wait=", 0) == 0) {
            mode = BR_EVENT;
            ins.addr = parse_u64(extra.substr(5));
            need_ext = true;
          } else if (extra.rfind("until=", 0) == 0) {
            ext.wait_val = parse_u64(extra.substr(6)); need_ext = true;
          } else if (extra.rfind("op=", 0) == 0) {
            ext.wait_op = parse_wait_op(extra.substr(3)); need_ext = true;
          } else if (extra.rfind("poll=", 0) == 0) {
            ext.wait_poll = (uint16_t)std::max(0, parse_i32(extra.substr(5))); need_ext = true;
          } else if (extra.rfind("timeout=", 0) == 0) {
            ext.wait_timeout = (uint32_t)std::max(0, parse_i32(extra.substr(8))); need_ext = true;
          } else if (extra.rfind("src0=", 0) == 0) {
            ins.src0 = (int16_t)parse_i32(extra.substr(5));
          } else {
            apply_cycle_attr(ins, extra);
          }
        }
        if (need_ext) attach_ext(ins, ext);
        ins.aux = branch_aux(0, mode);
        fixups.push_back(PendingFixup{cur_wave.size(), a1, mode});
        emit(ins);
      } else if (tok == "ADDRTABLE") {
        // ADDRTABLE pc=<hex> [peer=<gpu>] <addr0> <addr1> ...
        uint32_t tbl_pc = 0;
        int tbl_peer = -1;
        std::vector<uint64_t> tbl_addrs;
        std::string a_tok;
        while (iss >> a_tok) {
          if (a_tok.rfind("pc=", 0) == 0) { tbl_pc = (uint32_t)parse_u64(a_tok.substr(3)); continue; }
          if (a_tok.rfind("peer=", 0) == 0) { tbl_peer = parse_i32(a_tok.substr(5)); continue; }
          uint64_t a = parse_u64(a_tok);
          if (tbl_peer >= 0) {
            const uint64_t va_mask = (gpu_shift >= 64) ? ~0ull : ((1ull << gpu_shift) - 1ull);
            a = ((uint64_t)(uint32_t)tbl_peer << gpu_shift) | (a & va_mask);
          }
          tbl_addrs.push_back(a);
        }
        if (!tbl_addrs.empty()) cur_wave_addr_tables[tbl_pc] = std::move(tbl_addrs);
      } else if (tok == "ADDRSTREAM") {
        std::string a_tok;
        int stream_peer = -1;
        while (iss >> a_tok) {
          if (a_tok.rfind("peer=", 0) == 0) { stream_peer = parse_i32(a_tok.substr(5)); continue; }
          uint64_t a = parse_u64(a_tok);
          if (stream_peer >= 0) {
            const uint64_t va_mask = (1ull << gpu_shift) - 1ull;
            a = ((uint64_t)(uint32_t)stream_peer << gpu_shift) | (a & va_mask);
          }
          cur_wave_addrs.push_back(a);
        }
      } else if (tok == "ALU" || tok == "SALU" || tok == "SFU" || tok == "SMEM") {
        ins.op = (tok == "ALU") ? OP_ALU : (tok == "SALU") ? OP_SALU : (tok == "SFU") ? OP_SFU : OP_SMEM;
        int reg_idx = 0;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (tok == "ALU" && extra == "half") { ins.aux = ALU_HALF; continue; }
          if (tok == "ALU" && extra == "quarter") { ins.aux = ALU_QUARTER; continue; }
          if (tok == "ALU" && extra == "pk_f32") { ins.aux = ALU_PK_F32; ins.dst_w = 2; ins.src0_w = 2; ins.src1_w = 2; continue; }
          if (reg_idx == 0) { ins.dst = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 1) { ins.src0 = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 2) { ins.src1 = (int16_t)parse_i32(extra); ++reg_idx; }
        }
        emit(ins);
      } else if (tok == "MFMA") {
        ins.op = OP_MMA;
        if (iss >> a1) ins.aux = (uint32_t)parse_i32(a1);
        int reg_idx = 0;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (reg_idx == 0) { ins.dst = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 1) { ins.src0 = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 2) { ins.src1 = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 3) { ins.src2 = (int16_t)parse_i32(extra); ++reg_idx; }
        }
        if (ins.src2 < 0 && ins.dst >= 0) ins.src2 = ins.dst;  // MFMA accumulator default
        if (ins.dst_w == 1) {
          const uint8_t dw = mfma_dst_regs((int)ins.aux);
          const uint8_t sw = mfma_src_regs((int)ins.aux);
          ins.dst_w = dw;
          if (ins.src0_w == 1) ins.src0_w = sw;
          if (ins.src1_w == 1) ins.src1_w = sw;
          if (ins.src2_w == 1) ins.src2_w = dw;
        }
        emit(ins);
      } else if (tok == "LD" || tok == "ATOMIC") {
        ins.op = (tok == "LD") ? OP_LD : OP_ATOMIC;
        uint32_t stride = 1; uint8_t flags = MEM_NONE; uint8_t grp = 0; int peer = -1;
        MemPattern pat = PAT_COALESCED; uint8_t gk = 0;
        bool explicit_vc = false;
        InstExt ext;
        bool need_ext = (tok == "ATOMIC");
        if (iss >> a1) ins.addr = parse_u64(a1);
        if (iss >> a2) ins.nlines = (uint16_t)parse_i32(a2);
        int reg_idx = 0;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          else if (extra.rfind("grp=", 0) == 0) { grp = (uint8_t)std::max(0, std::min(WaveBinding::kMaxGrps - 1, parse_i32(extra.substr(4)))); continue; }
          else if (extra.rfind("peer=", 0) == 0) { peer = parse_i32(extra.substr(5)); continue; }
          else if (extra.rfind("domain=", 0) == 0) { ins.set_domain(parse_mem_domain(extra.substr(7))); continue; }
          else if (extra.rfind("pattern=", 0) == 0) { parse_mem_pattern(extra.substr(8), pat, gk); continue; }
          else if (extra.rfind("op=", 0) == 0) { ext.atomic_op = parse_atomic_op(extra.substr(3)); need_ext = true; continue; }
          else if (extra.rfind("dtype=", 0) == 0) { ext.atomic_dtype = parse_atomic_dtype(extra.substr(6)); need_ext = true; continue; }
          else if (extra.rfind("scope=", 0) == 0) {
            ext.atomic_scope = (extra.substr(6) == "system") ? ASCOPE_SYSTEM : ASCOPE_DEVICE;
            need_ext = true;
            continue;
          }
          else if (extra.rfind("signal=", 0) == 0) { ext.has_explicit_signal = 1; ext.sdma_signal_val = parse_u64(extra.substr(7)); need_ext = true; continue; }
          else if (extra.rfind("vc=", 0) == 0) { ins.set_vc_class((extra.substr(3) == "bulk") ? 1u : 0u); explicit_vc = true; continue; }
          else if (extra == "glc") { flags |= MEM_SC0; continue; }
          else if (extra == "slc") { flags |= MEM_NT; continue; }
          else if (extra == "dlc") { continue; }
          else if (is_mem_modifier(extra)) apply_mem_modifier(extra, stride, flags);
          else if (reg_idx == 0) { ins.dst = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 1) { ins.src0 = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 2) { ins.src1 = (int16_t)parse_i32(extra); ++reg_idx; }
        }
        if (ins.op == OP_ATOMIC && ext.atomic_scope == ASCOPE_SYSTEM) flags |= MEM_SC1;
        if (need_ext) attach_ext(ins, ext);
        ins.aux = mem_aux(stride, flags, (uint8_t)pat, gk);
        apply_region_and_domain(ins, peer, explicit_vc, regions, gpu_shift);
        apply_peer_inst(ins, peer, gpu_shift);
        emit(ins, grp);
      } else if (tok == "ST") {
        ins.op = OP_ST;
        uint32_t stride = 1; uint8_t flags = MEM_NONE; uint8_t grp = 0; int peer = -1;
        MemPattern pat = PAT_COALESCED; uint8_t gk = 0;
        bool explicit_vc = false;
        InstExt ext;
        bool need_ext = false;
        if (iss >> a1) ins.addr = parse_u64(a1);
        if (iss >> a2) ins.nlines = (uint16_t)parse_i32(a2);
        int reg_idx = 0;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          else if (extra.rfind("grp=", 0) == 0) { grp = (uint8_t)std::max(0, std::min(WaveBinding::kMaxGrps - 1, parse_i32(extra.substr(4)))); continue; }
          else if (extra.rfind("peer=", 0) == 0) { peer = parse_i32(extra.substr(5)); continue; }
          else if (extra.rfind("domain=", 0) == 0) { ins.set_domain(parse_mem_domain(extra.substr(7))); continue; }
          else if (extra.rfind("pattern=", 0) == 0) { parse_mem_pattern(extra.substr(8), pat, gk); continue; }
          else if (extra.rfind("signal=", 0) == 0) { ext.has_explicit_signal = 1; ext.sdma_signal_val = parse_u64(extra.substr(7)); need_ext = true; continue; }
          else if (extra.rfind("vc=", 0) == 0) { ins.set_vc_class((extra.substr(3) == "bulk") ? 1u : 0u); explicit_vc = true; continue; }
          else if (extra == "glc") { flags |= MEM_SC0; continue; }
          else if (extra == "slc") { flags |= MEM_NT; continue; }
          else if (extra == "dlc") { continue; }
          else if (is_mem_modifier(extra)) apply_mem_modifier(extra, stride, flags);
          else if (reg_idx == 0) { ins.src0 = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 1) { ins.src1 = (int16_t)parse_i32(extra); ++reg_idx; }
        }
        if (need_ext) attach_ext(ins, ext);
        ins.aux = mem_aux(stride, flags, (uint8_t)pat, gk);
        apply_region_and_domain(ins, peer, explicit_vc, regions, gpu_shift);
        apply_peer_inst(ins, peer, gpu_shift);
        emit(ins, grp);
      } else if (tok == "ASYNC") {
        ins.op = OP_CP_ASYNC;
        uint32_t stride = 1; uint8_t flags = MEM_NONE; uint8_t grp = 0; int peer = -1;
        MemPattern pat = PAT_COALESCED; uint8_t gk = 0;
        bool explicit_vc = false;
        InstExt ext;
        bool need_ext = false;
        if (iss >> a1) ins.addr = parse_u64(a1);
        if (iss >> a2) ins.nlines = (uint16_t)parse_i32(a2);
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          else if (extra.rfind("grp=", 0) == 0) { grp = (uint8_t)std::max(0, std::min(WaveBinding::kMaxGrps - 1, parse_i32(extra.substr(4)))); continue; }
          else if (extra.rfind("peer=", 0) == 0) { peer = parse_i32(extra.substr(5)); continue; }
          else if (extra.rfind("domain=", 0) == 0) { ins.set_domain(parse_mem_domain(extra.substr(7))); continue; }
          else if (extra.rfind("pattern=", 0) == 0) { parse_mem_pattern(extra.substr(8), pat, gk); continue; }
          else if (extra.rfind("signal=", 0) == 0) { ext.has_explicit_signal = 1; ext.sdma_signal_val = parse_u64(extra.substr(7)); need_ext = true; continue; }
          else if (extra.rfind("vc=", 0) == 0) { ins.set_vc_class((extra.substr(3) == "bulk") ? 1u : 0u); explicit_vc = true; continue; }
          else if (extra == "glc") { flags |= MEM_SC0; continue; }
          else if (extra == "slc") { flags |= MEM_NT; continue; }
          else if (extra == "dlc") { continue; }
          else if (is_mem_modifier(extra)) apply_mem_modifier(extra, stride, flags);
        }
        if (need_ext) attach_ext(ins, ext);
        ins.aux = mem_aux(stride, flags, (uint8_t)pat, gk);
        apply_region_and_domain(ins, peer, explicit_vc, regions, gpu_shift);
        apply_peer_inst(ins, peer, gpu_shift);
        emit(ins, grp);
      } else if (tok == "LDS" || tok == "LDS_ATOMIC") {
        ins.op = (tok == "LDS_ATOMIC") ? OP_LDS_ATOMIC : OP_LDS;
        uint32_t stride = 1;
        LdsWidth lw = LDS_B32;
        MemPattern pat = PAT_COALESCED; uint8_t gk = 0;
        if (iss >> a1) stride = (uint32_t)parse_i32(a1);
        int reg_idx = 0;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (extra.rfind("pattern=", 0) == 0) { parse_mem_pattern(extra.substr(8), pat, gk); continue; }
          if (extra == "b32" || extra == "b64" || extra == "r128" || extra == "w128") { lw = parse_lds_width(extra); continue; }
          if (reg_idx == 0) { ins.dst = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 1) { ins.src0 = (int16_t)parse_i32(extra); ++reg_idx; }
          else if (reg_idx == 2) { ins.src1 = (int16_t)parse_i32(extra); ++reg_idx; }
        }
        ins.aux = lds_aux(stride, lw, (uint8_t)pat, gk);
        emit(ins);
      } else if (tok == "SDMA") {
        // SDMA <src_addr> <dst_addr> <nbytes> [peer=<gpu>] [grp=0..7] [domain=<...>] [signal=<addr>[:<value>]]
        // Offload copy engine put: models local HBM/L2 reads from <src_addr> + engine/fabric transfer to <dst_addr>.
        ins.op = OP_SDMA;
        ins.set_vc_class(1u);  // SDMA defaults to VC_BULK
        InstExt ext;
        bool need_ext = false, explicit_vc = false;
        uint8_t grp = 255;
        if (iss >> a1) { ext.sdma_src = parse_u64(a1); if (ext.sdma_src != 0) need_ext = true; }
        if (iss >> a2) ins.addr = parse_u64(a2);
        if (iss >> a3) ins.aux = (uint32_t)parse_u64(a3);
        int peer = -1;
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("peer=", 0) == 0) peer = parse_i32(extra.substr(5));
          else if (extra.rfind("grp=", 0) == 0) grp = (uint8_t)std::max(0, std::min(WaveBinding::kMaxGrps - 1, parse_i32(extra.substr(4))));
          else if (extra.rfind("domain=", 0) == 0) ins.set_domain(parse_mem_domain(extra.substr(7)));
          else if (extra.rfind("vc=", 0) == 0) { ins.set_vc_class((extra.substr(3) == "lat") ? 0u : 1u); explicit_vc = true; }
          else if (extra.rfind("signal=", 0) == 0) {
            const std::string v = extra.substr(7);
            const size_t colon = v.find(':');
            if (colon == std::string::npos) {
              ext.sdma_signal_addr = parse_u64(v);
              ext.sdma_signal_val = 1;
            } else {
              ext.sdma_signal_addr = parse_u64(v.substr(0, colon));
              ext.sdma_signal_val = parse_u64(v.substr(colon + 1));
            }
            need_ext = true;
          }
        }
        if (need_ext) attach_ext(ins, ext);
        apply_region_and_domain(ins, peer, explicit_vc, regions, gpu_shift);
        apply_peer_inst(ins, peer, gpu_shift);
        emit(ins, grp);
      } else if (tok == "SDMA_BCST") {
        // SDMA_BCST <src> <dst1> <dst2> <bytes> [peer=<r1>] [peer2=<r2>] [grp=0..7] [domain=<...>] [vc=lat|bulk] [signal=<addr>[:<val>]]
        ins.op = OP_SDMA_BCST;
        ins.set_vc_class(1u);
        InstExt ext;
        bool explicit_vc = false;
        uint8_t grp = 255;
        if (iss >> a1) ext.sdma_src = parse_u64(a1);
        if (iss >> a2) ins.addr = parse_u64(a2);
        if (iss >> a3) ext.dst_addr2 = parse_u64(a3);
        if (iss >> a4) ins.aux = (uint32_t)parse_u64(a4);
        int peer = -1, peer2 = -1;
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("peer=", 0) == 0) peer = parse_i32(extra.substr(5));
          else if (extra.rfind("peer2=", 0) == 0) peer2 = parse_i32(extra.substr(6));
          else if (extra.rfind("grp=", 0) == 0) grp = (uint8_t)std::max(0, std::min(WaveBinding::kMaxGrps - 1, parse_i32(extra.substr(4))));
          else if (extra.rfind("domain=", 0) == 0) ins.set_domain(parse_mem_domain(extra.substr(7)));
          else if (extra.rfind("vc=", 0) == 0) { ins.set_vc_class((extra.substr(3) == "lat") ? 0u : 1u); explicit_vc = true; }
          else if (extra.rfind("signal=", 0) == 0) {
            const std::string v = extra.substr(7);
            const size_t colon = v.find(':');
            if (colon == std::string::npos) {
              ext.sdma_signal_addr = parse_u64(v);
              ext.sdma_signal_val = 1;
            } else {
              ext.sdma_signal_addr = parse_u64(v.substr(0, colon));
              ext.sdma_signal_val = parse_u64(v.substr(colon + 1));
            }
            ext.has_explicit_signal = 1;
          }
        }
        apply_region_and_domain(ins, peer, explicit_vc, regions, gpu_shift);
        apply_peer_inst(ins, peer, gpu_shift);
        if (peer2 >= 0) {
          ext.peer_gpu2 = (int16_t)peer2;
          const uint64_t mask = (gpu_shift >= 64) ? ~0ull : ((1ull << gpu_shift) - 1ull);
          ext.dst_addr2 = ((uint64_t)peer2 << gpu_shift) | (ext.dst_addr2 & mask);
        }
        attach_ext(ins, ext);
        emit(ins, grp);
      } else if (tok == "SDMA_ATOMIC") {
        // SDMA_ATOMIC <dst_addr> [peer=<r>] [grp=0..7] [domain=<...>] [signal=<val>] [vc=lat|bulk]
        ins.op = OP_SDMA_ATOMIC;
        ins.set_vc_class(0u);  // atomic signals default to latency-sensitive VC
        InstExt ext;
        ext.has_explicit_signal = 1;
        ext.sdma_signal_val = 1;
        bool explicit_vc = false;
        uint8_t grp = 255;
        if (iss >> a1) ins.addr = parse_u64(a1);
        int peer = -1;
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("peer=", 0) == 0) peer = parse_i32(extra.substr(5));
          else if (extra.rfind("grp=", 0) == 0) grp = (uint8_t)std::max(0, std::min(WaveBinding::kMaxGrps - 1, parse_i32(extra.substr(4))));
          else if (extra.rfind("domain=", 0) == 0) ins.set_domain(parse_mem_domain(extra.substr(7)));
          else if (extra.rfind("vc=", 0) == 0) { ins.set_vc_class((extra.substr(3) == "bulk") ? 1u : 0u); explicit_vc = true; }
          else if (extra.rfind("signal=", 0) == 0) ext.sdma_signal_val = parse_u64(extra.substr(7));
        }
        attach_ext(ins, ext);
        apply_region_and_domain(ins, peer, explicit_vc, regions, gpu_shift);
        apply_peer_inst(ins, peer, gpu_shift);
        emit(ins, grp);
      } else if (tok == "SDMA_QUIET") {
        ins.op = OP_SDMA_QUIET;
        emit(ins);
      } else if (tok == "SDMA_POLL") {
        // Lower SDMA_POLL directly to OP_CBRANCH(BR_EVENT) targeting self-PC (event-driven block until satisfied).
        ins.op = OP_CBRANCH;
        ins.aux = branch_aux((uint32_t)cur_wave.size(), BR_EVENT);
        InstExt ext;
        if (iss >> a1) ins.addr = parse_u64(a1);
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("until=", 0) == 0) ext.wait_val = parse_u64(extra.substr(6));
          else if (extra.rfind("op=", 0) == 0) ext.wait_op = parse_wait_op(extra.substr(3));
          else if (extra.rfind("timeout=", 0) == 0) ext.wait_timeout = (uint32_t)std::max(0, parse_i32(extra.substr(8)));
        }
        attach_ext(ins, ext);
        emit(ins);
      } else if (tok == "FENCE") {
        ins.op = OP_FENCE;
        FenceScope sc = FENCE_AGENT;
        FenceSem sm = FENCE_ACQ_REL;
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("scope=", 0) == 0) {
            const std::string v = extra.substr(6);
            if (v == "wg" || v == "workgroup") sc = FENCE_WG;
            else if (v == "system" || v == "sys") sc = FENCE_SYSTEM;
            else sc = FENCE_AGENT;
          } else if (extra.rfind("sem=", 0) == 0) {
            const std::string v = extra.substr(4);
            if (v == "acq" || v == "acquire") sm = FENCE_ACQ;
            else if (v == "rel" || v == "release") sm = FENCE_REL;
            else sm = FENCE_ACQ_REL;
          } else {
            apply_cycle_attr(ins, extra);
          }
        }
        ins.aux = fence_aux(sc, sm);
        emit(ins);
      } else if (tok == "CLAIM_TICKET") {
        ins.op = OP_CLAIM_TICKET;
        InstExt ext;
        ext.atomic_op = ATOMIC_INC;
        ext.atomic_dtype = ADT_I32;
        ext.atomic_scope = ASCOPE_SYSTEM;
        if (iss >> a1) ins.addr = parse_u64(a1);
        int peer = -1;
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("owner=", 0) == 0) fixups.push_back(PendingFixup{cur_wave.size(), extra.substr(6), BR_PROB, 1});
          else if (extra.rfind("producer=", 0) == 0) fixups.push_back(PendingFixup{cur_wave.size(), extra.substr(9), BR_PROB, 2});
          else if (extra.rfind("consumer=", 0) == 0) fixups.push_back(PendingFixup{cur_wave.size(), extra.substr(9), BR_PROB, 3});
          else if (extra.rfind("producers=", 0) == 0) ext.claim_limit = (uint32_t)std::max(0, parse_i32(extra.substr(10)));
          else if (extra.rfind("peer=", 0) == 0) peer = parse_i32(extra.substr(5));
        }
        attach_ext(ins, ext);
        ins.aux = mem_aux(1, MEM_SC1);
        apply_peer_inst(ins, peer, gpu_shift);
        emit(ins);
      } else if (tok == "CLAIM_TILE") {
        ins.op = OP_CLAIM_TILE;
        InstExt ext;
        ext.atomic_op = ATOMIC_INC;
        ext.atomic_dtype = ADT_I32;
        ext.atomic_scope = ASCOPE_SYSTEM;
        if (iss >> a1) ins.addr = parse_u64(a1);
        int peer = -1;
        uint32_t xcd_stripe = 0;
        std::string extra;
        while (iss >> extra) {
          if (extra.rfind("done=", 0) == 0) fixups.push_back(PendingFixup{cur_wave.size(), extra.substr(5), BR_PROB, 1});
          else if (extra.rfind("tiles=", 0) == 0) ext.claim_limit = (uint32_t)std::max(0, parse_i32(extra.substr(6)));
          else if (extra.rfind("stride=", 0) == 0) ext.claim_stride = (uint32_t)parse_u64(extra.substr(7));
          else if (extra.rfind("xcd_stripe=", 0) == 0) xcd_stripe = (uint32_t)(parse_i32(extra.substr(11)) != 0 ? 1 : 0);
          else if (extra.rfind("peer=", 0) == 0) peer = parse_i32(extra.substr(5));
        }
        attach_ext(ins, ext);
        ins.aux = mem_aux(1, MEM_SC1) | (xcd_stripe << 16);
        apply_peer_inst(ins, peer, gpu_shift);
        emit(ins);
      } else if (tok == "WAITCNT") {
        ins.op = OP_WAITCNT;
        int vm = -1, lg = -1, vs = -1, pos = 0;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (pos == 0) vm = parse_i32(extra);
          else if (pos == 1) lg = parse_i32(extra);
          else if (pos == 2) vs = parse_i32(extra);
          ++pos;
        }
        ins.aux = waitcnt_aux(vm < 0 ? WAIT_NONE : (uint32_t)vm,
                              lg < 0 ? WAIT_NONE : (uint32_t)lg,
                              vs < 0 ? WAIT_NONE : (uint32_t)vs);
        emit(ins);
      } else if (tok == "DEPCTR") {
        ins.op = OP_WAITCNT;
        int dep = 0; bool got_dep = false;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (!got_dep) { dep = parse_i32(extra); got_dep = true; }
        }
        ins.aux = waitcnt_aux(WAIT_NONE, WAIT_NONE, WAIT_NONE, dep < 0 ? WAIT_NONE : (uint32_t)dep);
        emit(ins);
      } else if (tok == "CPWAIT") {
        // Lower CPWAIT <n> directly to OP_WAITCNT(vm=<n>, lgkm=none, vs=none).
        ins.op = OP_WAITCNT;
        int vm = 0;
        bool got_arg = false;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (!got_arg) { vm = std::max(0, parse_i32(extra)); got_arg = true; }
        }
        ins.aux = waitcnt_aux((uint32_t)vm, WAIT_NONE, WAIT_NONE);
        emit(ins);
      } else if (tok == "SETPRIO") {
        ins.op = OP_SETPRIO;
        bool got_arg = false;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (!got_arg) { ins.aux = (uint32_t)(parse_i32(extra) & 3); got_arg = true; }
        }
        emit(ins);
      } else if (tok == "BARRIER") {
        ins.op = OP_BARRIER;
        std::string extra;
        while (iss >> extra) apply_cycle_attr(ins, extra);
        emit(ins);
      } else if (tok == "NOP") {
        ins.op = OP_NOP; ins.aux = 1u;
        bool got_arg = false;
        std::string extra;
        while (iss >> extra) {
          if (apply_cycle_attr(ins, extra)) continue;
          if (!got_arg) { ins.aux = (uint32_t)std::max(1, parse_i32(extra)); got_arg = true; }
        }
        emit(ins);
      } else if (tok == "PHASE") {
        std::string pname;
        if (iss >> pname) {
          ins.op = OP_PHASE;
          ins.aux = intern_phase(pname);
          ins.inst_bytes = 0;
          emit(ins);
        }
      } else if (tok == "EXIT") {
        ins.op = OP_EXIT;
        std::string extra;
        while (iss >> extra) apply_cycle_attr(ins, extra);
        emit(ins);
      } else {
        std::fprintf(stderr, "%s:%d: unknown op '%s'\n", path.c_str(), lineno, tok.c_str());
        return false;
      }
    } else {
      std::fprintf(stderr, "WARN: %s:%d: ignoring stray token '%s' outside WG/WAVE\n", path.c_str(), lineno, tok.c_str());
    }
  }
  if (in_wave) {
    std::fprintf(stderr, "WARN: %s: unclosed WAVE at EOF\n", path.c_str());
  }
  if (in_wg) {
    std::fprintf(stderr, "WARN: %s: unclosed WG at EOF\n", path.c_str());
    if (!cur_wg.empty_waves()) grid.push_back(std::move(cur_wg));
  }
  hdr.regions = regions;
  if (out_header) *out_header = hdr;
  return !grid.empty();
}

// P1-1: in-process parse cache keyed by (path, size, mtime, gpu_shift). Returns a copy of the parsed
// grid so callers keep full ownership; the cached copy is never mutated. Capped to avoid growth when
// a manifest references many distinct traces.
inline bool load_htr_trace(const std::string& path, std::vector<Workgroup>& grid, int gpu_shift = 40,
                           TraceHeader* out_header = nullptr) {
  struct CachedTrace {
    std::vector<Workgroup> grid;
    TraceHeader hdr;
    std::shared_ptr<HtrbMmapRegion> mmap_region;
  };
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return load_htr_trace_uncached(path, grid, gpu_shift, out_header);
  using Key = std::tuple<std::string, long long, long long, int>;
  static std::mutex mu;
  static std::map<Key, CachedTrace> cache;
  const Key key(path, (long long)st.st_size, (long long)st.st_mtime, gpu_shift);
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      grid = it->second.grid;
      if (out_header) *out_header = it->second.hdr;
      return !grid.empty();
    }
  }
  std::vector<Workgroup> parsed;
  TraceHeader hdr;
  std::shared_ptr<HtrbMmapRegion> mmap_reg;
  if (!load_htr_trace_uncached(path, parsed, gpu_shift, &hdr, &mmap_reg)) { grid.clear(); return false; }
  {
    std::lock_guard<std::mutex> lk(mu);
    if (cache.size() >= 32) cache.erase(cache.begin());
    cache[key] = CachedTrace{parsed, hdr, std::move(mmap_reg)};
  }
  grid = std::move(parsed);
  if (out_header) *out_header = hdr;
  return !grid.empty();
}

// P1 multi-kernel orchestration loader: detects top-level `KERNEL` directive and parses
// `HEADER / REGION / TEMPLATE / STREAM / KERNEL ... [ENDKERNEL] / EVENT_RECORD / EVENT_WAIT`
// into a vector of KernelDispatch ready for `Sim::run_lockstep()`.
// Returns false if the file is a normal single-kernel `.htr` or binary `.htrb`.
inline bool load_htr_program(const std::string& path, std::vector<KernelDispatch>& out_kernels,
                             TraceHeader* out_header = nullptr, int gpu_shift = 40) {
  if (file_is_htrb(path)) return false;
  std::ifstream probe(path);
  if (!probe.is_open()) return false;
  bool has_kernel = false;
  std::string pline;
  while (std::getline(probe, pline)) {
    auto hash = pline.find('#');
    if (hash != std::string::npos) pline.resize(hash);
    std::istringstream pss(pline);
    std::string tok;
    if ((pss >> tok) && tok == "KERNEL") { has_kernel = true; break; }
  }
  if (!has_kernel) return false;

  std::string base_dir;
  const size_t sl = path.find_last_of("/\\");
  if (sl != std::string::npos) base_dir = path.substr(0, sl + 1);
  auto resolve_path = [&](const std::string& p) -> std::string {
    if (p.empty() || p[0] == '/' || base_dir.empty()) return p;
    std::ifstream chk(p);
    if (chk.is_open()) return p;
    return base_dir + p;
  };

  std::ifstream ifs(path);
  if (!ifs.is_open()) return false;
  out_kernels.clear();

  TraceHeader hdr;
  std::vector<AddrRegion> regions;
  std::string cur_stream = "default";
  std::unordered_map<std::string, std::vector<std::string>> pending_waits;
  std::unordered_map<std::string, int> last_kernel_on_stream;
  std::vector<std::string> preamble_lines;  // HEADER/REGION/TEMPLATE shared across inline KERNEL blocks
  bool in_preamble_tmpl = false;
  bool in_kernel_block = false;
  KernelDispatch cur_kd;
  std::vector<std::string> cur_kernel_lines;

  auto flush_inline_kernel = [&]() -> bool {
    if (!in_kernel_block) return true;
    in_kernel_block = false;
    // Materialize preamble + kernel block into a temp file via unique string path? Avoid disk churn:
    // write to a uniquely named temporary file in /tmp and parse with load_htr_trace_uncached.
    static std::atomic<uint64_t> tmp_seq{0};
    const std::string tmp_path = "/tmp/hsim_prog_k_" + std::to_string((unsigned long long)getpid()) +
                                 "_" + std::to_string((unsigned long long)tmp_seq.fetch_add(1)) + ".htr";
    {
      std::ofstream ofs(tmp_path);
      if (!ofs.is_open()) return false;
      for (const auto& l : preamble_lines) ofs << l << "\n";
      for (const auto& l : cur_kernel_lines) ofs << l << "\n";
    }
    const bool ok = load_htr_trace_uncached(tmp_path, cur_kd.grid, gpu_shift);
    std::remove(tmp_path.c_str());
    cur_kernel_lines.clear();
    if (!ok) {
      std::fprintf(stderr, "ERROR: failed to parse inline KERNEL '%s' in %s\n", cur_kd.name.c_str(), path.c_str());
      return false;
    }
    const int kidx = (int)out_kernels.size();
    last_kernel_on_stream[cur_kd.stream] = kidx;
    out_kernels.push_back(std::move(cur_kd));
    return true;
  };

  std::string raw;
  while (std::getline(ifs, raw)) {
    std::string line = raw;
    auto hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    std::istringstream iss(line);
    std::string tok;
    if (!(iss >> tok)) continue;

    if (in_kernel_block) {
      if (tok == "ENDKERNEL") {
        if (!flush_inline_kernel()) return false;
      } else {
        cur_kernel_lines.push_back(raw);
      }
      continue;
    }

    if (in_preamble_tmpl) {
      preamble_lines.push_back(raw);
      if (tok == "ENDTEMPLATE") in_preamble_tmpl = false;
      continue;
    }

    if (tok == "HEADER") {
      parse_header_kv(iss, hdr);
      preamble_lines.push_back(raw);
    } else if (tok == "REGION") {
      AddrRegion reg;
      std::string a1, a2, kv;
      if (iss >> a1) reg.base = parse_u64(a1);
      if (iss >> a2) reg.size = parse_u64(a2);
      while (iss >> kv) {
        if (kv.rfind("domain=", 0) == 0) reg.domain = (uint8_t)parse_mem_domain(kv.substr(7));
        else if (kv.rfind("gpu=", 0) == 0) reg.gpu = (int16_t)parse_i32(kv.substr(4));
      }
      if (reg.size > 0) regions.push_back(reg);
      preamble_lines.push_back(raw);
    } else if (tok == "TEMPLATE") {
      in_preamble_tmpl = true;
      preamble_lines.push_back(raw);
    } else if (tok == "STREAM") {
      if (iss >> cur_stream) { /* switch current default stream */ }
    } else if (tok == "EVENT_WAIT") {
      std::string ev, kv, st = cur_stream;
      if (iss >> ev) {
        while (iss >> kv) {
          if (kv.rfind("stream=", 0) == 0) st = kv.substr(7);
        }
        pending_waits[st].push_back(ev);
      }
    } else if (tok == "EVENT_RECORD") {
      std::string ev, kv, st = cur_stream;
      if (iss >> ev) {
        while (iss >> kv) {
          if (kv.rfind("stream=", 0) == 0) st = kv.substr(7);
        }
        auto it = last_kernel_on_stream.find(st);
        if (it != last_kernel_on_stream.end()) {
          out_kernels[(size_t)it->second].record_events.push_back(ev);
        }
      }
    } else if (tok == "KERNEL") {
      KernelDispatch kd;
      kd.stream = cur_stream;
      if (!(iss >> kd.name)) kd.name = "kernel_" + std::to_string(out_kernels.size());
      std::string trace_ref, kv;
      while (iss >> kv) {
        if (kv.rfind("stream=", 0) == 0) kd.stream = kv.substr(7);
        else if (kv.rfind("role=", 0) == 0) kd.role = kv.substr(5);
        else if (kv.rfind("trace=", 0) == 0) trace_ref = kv.substr(6);
        else if (kv.rfind("launch_cyc=", 0) == 0) kd.launch_cyc = parse_i32(kv.substr(11));
        else if (kv.rfind("start_delay=", 0) == 0) kd.start_delay_cyc = (uint32_t)std::max(0, parse_i32(kv.substr(12)));
        else if (kv.rfind("flush_l1=", 0) == 0) kd.flush_l1 = (parse_i32(kv.substr(9)) != 0);
        else if (kv.rfind("flush_l2=", 0) == 0) kd.flush_l2 = (parse_i32(kv.substr(9)) != 0);
        else if (kv.rfind("wait=", 0) == 0) kd.wait_events.push_back(kv.substr(5));
        else if (kv.rfind("record=", 0) == 0) kd.record_events.push_back(kv.substr(7));
      }
      auto wit = pending_waits.find(kd.stream);
      if (wit != pending_waits.end() && !wit->second.empty()) {
        for (const auto& ev : wit->second) kd.wait_events.push_back(ev);
        wit->second.clear();
      }
      if (!trace_ref.empty()) {
        const std::string tpath = resolve_path(trace_ref);
        if (!load_htr_trace(tpath, kd.grid, gpu_shift)) {
          std::fprintf(stderr, "ERROR: failed to load trace '%s' for KERNEL '%s'\n", tpath.c_str(), kd.name.c_str());
          return false;
        }
        const int kidx = (int)out_kernels.size();
        last_kernel_on_stream[kd.stream] = kidx;
        out_kernels.push_back(std::move(kd));
      } else {
        cur_kd = std::move(kd);
        cur_kernel_lines.clear();
        in_kernel_block = true;
      }
    }
  }
  if (in_kernel_block && !flush_inline_kernel()) return false;
  hdr.regions = regions;
  if (out_header) *out_header = hdr;
  return !out_kernels.empty();
}

// Load external dynamic address trace (--addr-trace <csv>) into Workgroup::wave_addrs.
// Supports:
//   (1) Per-access dynamic VA trace CSV: header with `addr`/`address`/`vaddr` (optional `cta`/`block`, `wave`/`warp`)
//   (2) Native AMD rocprofv3 `memory_allocation_trace.csv` (Kind,Operation,Agent_Id,Allocation_Size,Address,...)
inline bool load_dynamic_addr_trace(const std::string& path, std::vector<Workgroup>& grid, int gpu_shift = 40) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "failed to open dynamic address trace: %s\n", path.c_str());
    return false;
  }
  if (grid.empty()) return false;
  for (auto& wg : grid) {
    if (wg.wave_addrs.size() < wg.num_waves()) wg.wave_addrs.resize(wg.num_waves());
  }

  auto split_csv = [](const std::string& s) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_q = false;
    for (char ch : s) {
      if (ch == '"') { in_q = !in_q; continue; }
      if (ch == ',' && !in_q) { cols.push_back(cur); cur.clear(); }
      else if (ch != '\r' && ch != '\n') cur.push_back(ch);
    }
    cols.push_back(cur);
    return cols;
  };
  auto trim = [](std::string s) {
    size_t a = s.find_first_not_of(" \t\"'");
    size_t b = s.find_last_not_of(" \t\"'\r\n");
    return (a == std::string::npos) ? std::string() : s.substr(a, b - a + 1);
  };
  auto lower = [](std::string s) {
    for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    return s;
  };

  std::string line;
  bool found_header = false;
  while (std::getline(ifs, line)) {
    std::string t = trim(line);
    if (!t.empty() && t[0] != '#') { found_header = true; break; }
  }
  if (!found_header) return false;

  auto hdr = split_csv(line);
  int col_addr = -1, col_cta = -1, col_wave = -1, col_op = -1, col_size = -1, col_agent = -1;
  bool has_header = false;
  for (int i = 0; i < (int)hdr.size(); ++i) {
    std::string h = lower(trim(hdr[i]));
    if (h == "addr" || h == "address" || h == "vaddr") { col_addr = i; has_header = true; }
    else if (h == "cta" || h == "wg" || h == "block" || h == "block_id") { col_cta = i; has_header = true; }
    else if (h == "wave" || h == "wave_id" || h == "warp") { col_wave = i; has_header = true; }
    else if (h == "operation" || h == "op") { col_op = i; has_header = true; }
    else if (h == "allocation_size" || h == "size") { col_size = i; has_header = true; }
    else if (h == "agent_id" || h == "gpu") { col_agent = i; has_header = true; }
  }

  // Case A: Native rocprofv3 memory_allocation_trace.csv -> rebase VMEM SRD addresses onto real GPU allocations
  if (has_header && col_addr >= 0 && col_size >= 0 && col_op >= 0) {
    struct AllocRegion { uint64_t base; uint64_t size; int gpu; };
    std::vector<AllocRegion> allocs;
    // Remap distinct ROCm Agent_Id values (e.g. Agent 4..11 when Agents 0..3 are CPU NUMA nodes)
    // to dense 0-based GPU indices {0, 1, ...} so GPU 0 allocations remain local.
    std::unordered_map<int, int> agent_to_gpu;
    while (std::getline(ifs, line)) {
      std::string t = trim(line);
      if (t.empty() || t[0] == '#') continue;
      auto cols = split_csv(line);
      if ((int)cols.size() <= std::max({col_addr, col_size, col_op})) continue;
      std::string op_s = lower(trim(cols[col_op]));
      if (op_s.find("free") != std::string::npos || op_s.find("release") != std::string::npos) continue;
      uint64_t base = parse_u64(trim(cols[col_addr]));
      uint64_t sz = parse_u64(trim(cols[col_size]));
      if (base == 0 || sz == 0) continue;
      int raw_agent = 0;
      if (col_agent >= 0 && col_agent < (int)cols.size()) {
        std::string ag = trim(cols[col_agent]);
        size_t pos = ag.find_last_of(' ');
        if (pos != std::string::npos) raw_agent = parse_i32(ag.substr(pos + 1));
        else raw_agent = parse_i32(ag);
      }
      auto it = agent_to_gpu.find(raw_agent);
      int gpu = (it != agent_to_gpu.end()) ? it->second : (agent_to_gpu[raw_agent] = (int)agent_to_gpu.size());
      allocs.push_back(AllocRegion{base, sz, gpu});
    }
    if (allocs.empty()) return false;
    const uint64_t va_mask = (1ull << gpu_shift) - 1ull;
    size_t rebased = 0, wrapped_collisions = 0;
    std::unordered_set<const WaveTemplate*> rebased_tmpls;
    auto rebase_vec = [&](std::vector<Inst>& vec) {
      for (auto& ins : vec) {
        if (ins.op == OP_LD || ins.op == OP_ST || ins.op == OP_CP_ASYNC || ins.op == OP_ATOMIC) {
          uint64_t local_va = ins.addr & va_mask;
          size_t srd_idx = (size_t)((local_va >> 26) & 0xFu) % allocs.size();
          const AllocRegion& reg = allocs[srd_idx];
          uint64_t raw_off = (local_va & 0x03FFFFFFull);
          uint64_t bound = std::max<uint64_t>(reg.size, 128ull);
          if (raw_off >= bound) ++wrapped_collisions;
          uint64_t off = raw_off % bound;
          uint64_t gpu_bits = (ins.addr >> gpu_shift) ? (ins.addr & ~va_mask)
                                                      : (((uint64_t)(reg.gpu & 7)) << gpu_shift);
          ins.addr = gpu_bits | ((reg.base + off) & va_mask);
          ++rebased;
        }
      }
    };
    for (size_t c = 0; c < grid.size(); ++c) {
      const size_t nw_c = grid[c].num_waves();
      for (size_t w = 0; w < nw_c; ++w) {
        if (w < grid[c].wave_tmpls.size() && grid[c].wave_tmpls[w]) {
          const WaveTemplate* tp = grid[c].wave_tmpls[w].get();
          if (rebased_tmpls.insert(tp).second) {
            rebase_vec(const_cast<WaveTemplate*>(tp)->insts);
          }
        } else if (w < grid[c].waves.size()) {
          rebase_vec(grid[c].waves[w]);
        }
      }
    }
    std::fprintf(stderr,
                 "[WARN] rocprofv3 memory_allocation_trace rebasing uses heuristic SRD-slot mapping "
                 "((va>>26)&0xF %% %zu regions; distribution-level approximation, wrapped_offsets=%zu/%zu)\n",
                 allocs.size(), wrapped_collisions, rebased);
    std::printf("Injected rocprofv3 memory_allocation_trace (%zu regions -> %zu VMEM ops rebased, heuristic SRD map, wrapped=%zu)\n",
                allocs.size(), rebased, wrapped_collisions);
    return true;
  }

  // Case B: Per-access dynamic VA trace stream (cta, wave, addr[, ...])
  if (col_cta < 0 || col_wave < 0) {
    std::fprintf(stderr,
                 "[WARN] Dynamic address trace %s is missing %s column(s); "
                 "assigning addresses round-robin across grid (distribution-level approximation)\n",
                 path.c_str(),
                 (col_cta < 0 && col_wave < 0) ? "cta/wave" : (col_cta < 0 ? "cta" : "wave"));
  }
  size_t total_loaded = 0;
  auto process_row = [&](const std::vector<std::string>& cols) {
    if (cols.empty()) return;
    int ai = (col_addr >= 0) ? col_addr : 0;
    if (ai >= (int)cols.size()) return;
    std::string as = trim(cols[ai]);
    if (as.empty()) return;
    uint64_t addr = parse_u64(as);
    size_t cta = (col_cta >= 0 && col_cta < (int)cols.size())
                     ? ((size_t)std::max(0, parse_i32(trim(cols[col_cta]))) % grid.size())
                     : (total_loaded % grid.size());
    size_t nw = std::max<size_t>(1, grid[cta].num_waves());
    size_t wave = (col_wave >= 0 && col_wave < (int)cols.size())
                      ? ((size_t)std::max(0, parse_i32(trim(cols[col_wave]))) % nw)
                      : ((total_loaded / grid.size()) % nw);
    grid[cta].wave_addrs[wave].push_back(addr);
    ++total_loaded;
  };

  if (!has_header) process_row(hdr);
  while (std::getline(ifs, line)) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#') continue;
    process_row(split_csv(line));
  }
  std::printf("Loaded %zu dynamic VMEM addresses from %s\n", total_loaded, path.c_str());
  return total_loaded > 0;
}

}  // namespace hsim
