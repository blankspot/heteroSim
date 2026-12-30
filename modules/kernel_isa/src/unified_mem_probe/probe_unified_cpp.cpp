/*
 * Unified Call-Stack C++ Probe: Real MoRI (libmori_shmem + libmori_ops) & Real RCCL (librccl.so)
 * Runs inside the container under LD_PRELOAD=libfake_hip.so + HSIM_FAKE_KFD_SYSFS (zero GPU).
 */
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <string>
#include <vector>

#include "mori/application/bootstrap/base_bootstrap.hpp"
#include "mori/ops/dispatch_combine/dispatch_combine.hpp"
#include "mori/ops/dispatch_combine/launch.hpp"
#include "mori/shmem/shmem_api.hpp"

static void push_scope(const char* name) {
  static auto fn = reinterpret_cast<void (*)(const char*)>(dlsym(RTLD_DEFAULT, "fake_hip_push_scope"));
  if (fn) fn(name);
}
static void pop_scope(void) {
  static auto fn = reinterpret_cast<void (*)(void)>(dlsym(RTLD_DEFAULT, "fake_hip_pop_scope"));
  if (fn) fn();
}
static void flush_log(void) {
  static auto fn = reinterpret_cast<void (*)(void)>(dlsym(RTLD_DEFAULT, "fake_hip_flush_log"));
  if (fn) fn();
}
static int region_count(void) {
  static auto fn = reinterpret_cast<int (*)(void)>(dlsym(RTLD_DEFAULT, "fake_hip_get_region_count"));
  return fn ? fn() : -1;
}

class FakeSingleNodeBootstrap : public mori::application::BootstrapNetwork {
 public:
  FakeSingleNodeBootstrap(int rank, int ws) {
    this->localRank = rank;
    this->worldSize = ws;
  }
  void Initialize() override {}
  void Finalize() override {}
  void Allgather(void* sendbuf, void* recvbuf, size_t sendcount) override {
    if (!sendbuf || !recvbuf || sendcount == 0) return;
    uint8_t* dst = static_cast<uint8_t*>(recvbuf);
    for (int r = 0; r < worldSize; ++r) {
      std::memcpy(dst + static_cast<size_t>(r) * sendcount, sendbuf, sendcount);
    }
  }
  void AllToAll(void* sendbuf, void* recvbuf, size_t sendcount) override {
    if (!sendbuf || !recvbuf || sendcount == 0) return;
    std::memcpy(recvbuf, sendbuf, sendcount * static_cast<size_t>(worldSize));
  }
  void Barrier() override {}
};

static void probe_mori_and_flydsl_shmem(int world_size, int max_tokens, int batch_tokens, const std::string& hsaco_dir) {
  std::printf("[unified_cpp] Probing real libmori_shmem + libmori_ops (ws=%d, max_tok=%d)\n",
              world_size, max_tokens);
  std::fflush(stdout);

  push_scope("mori_shmem_init");
  (void)hipSetDevice(0);
  int r0 = region_count();
  try {
    auto* boot = new FakeSingleNodeBootstrap(0, world_size);
    int rc = mori::shmem::ShmemInit(boot);
    std::printf("[unified_cpp] ShmemInit rc=%d (regions=%d)\n", rc, region_count() - r0);
    std::fflush(stdout);
    pop_scope();

    push_scope("mori_ep");
    int r1 = region_count();
    mori::moe::EpDispatchCombineConfig cfg;
    cfg.rank = 0;
    cfg.worldSize = world_size;
    cfg.hiddenDim = 7168;
    cfg.scaleDim = 56;
    cfg.scaleTypeSize = 4;
    cfg.maxTokenTypeSize = 2;
    cfg.maxNumInpTokenPerRank = max_tokens;
    cfg.numExpertPerRank = 32;
    cfg.numExpertPerToken = 8;
    cfg.maxTotalRecvTokens = 0;
    cfg.warpNumPerBlock = 16;
    cfg.blockNum = 80;
    cfg.useExternalInpBuffer = true;
    cfg.kernelType = mori::moe::KernelType::IntraNode;
    cfg.gpuPerNode = world_size;
    cfg.rdmaBlockNum = 0;
    cfg.numQpPerPe = 2;
    cfg.quantType = mori::moe::QuantType::None;
    cfg.enableSdma = false;

    mori::moe::EpDispatchCombineHandle handle(cfg);
    std::printf("[unified_cpp] EpDispatchCombineHandle constructed (regions=%d)\n", region_count() - r1);
    std::fflush(stdout);

    mori::moe::KernelRegistry::Instance().LoadFromDirectory(
        hsaco_dir.empty() ? "/tmp/fake_hsaco_dir" : hsaco_dir);

    push_scope("mori_ep_caller_tensors");
    void *d_inp_fp8 = nullptr, *d_inp_bf16 = nullptr, *d_weights = nullptr, *d_scales = nullptr, *d_indices = nullptr;
    (void)hipMalloc(&d_inp_fp8, static_cast<size_t>(batch_tokens) * 7168 * 1);
    (void)hipMalloc(&d_inp_bf16, static_cast<size_t>(batch_tokens) * 7168 * 2);
    (void)hipMalloc(&d_weights, static_cast<size_t>(batch_tokens) * 8 * sizeof(float));
    (void)hipMalloc(&d_scales, static_cast<size_t>(batch_tokens) * 56 * sizeof(float));
    (void)hipMalloc(&d_indices, static_cast<size_t>(batch_tokens) * 8 * sizeof(int32_t));
    pop_scope();

    try {
      mori::moe::LaunchDispatch(handle, d_inp_fp8, d_weights, d_scales, d_indices,
                                batch_tokens, HIP_R_8F_E4M3_FNUZ, 80, 0, 16, 0, 7168);
      std::printf("[unified_cpp] LaunchDispatch(FP8) OK\n");
    } catch (const std::exception& e) {
      std::printf("[unified_cpp] LaunchDispatch(FP8) err: %s\n", e.what());
    }

    try {
      mori::moe::LaunchCombine(handle, d_inp_bf16, d_weights, d_indices,
                               batch_tokens, HIP_R_16BF, 80, 0, 16, 1, 0, 7168);
      std::printf("[unified_cpp] LaunchCombine(BF16) OK\n");
    } catch (const std::exception& e) {
      std::printf("[unified_cpp] LaunchCombine(BF16) err: %s\n", e.what());
    }
    pop_scope();

    /* Also exercise FlyDSL's real symmetric tensor allocations on top of mori::shmem::ShmemMalloc
     * (matching flydsl_dispatch_combine_intranode_op.py lines 681-708!) */
    push_scope("flydsl_ep_shmem");
    int rf0 = region_count();
    void* f_disp_tok = mori::shmem::ShmemMalloc(static_cast<size_t>(max_tokens) * world_size * 7168 * 2);
    void* f_comb_tok = mori::shmem::ShmemMalloc(static_cast<size_t>(max_tokens) * world_size * 7168 * 2);
    void* f_bar = mori::shmem::ShmemMalloc(static_cast<size_t>(world_size) * sizeof(int64_t));
    void* f_local_bar = nullptr;
    (void)hipMalloc(&f_local_bar, 64);
    std::printf("[unified_cpp] FlyDSL ShmemMalloc symm buffers: disp=%p comb=%p bar=%p (new_regions=%d)\n",
                f_disp_tok, f_comb_tok, f_bar, region_count() - rf0);
    pop_scope();

    flush_log();
  } catch (const std::exception& e) {
    std::printf("[unified_cpp] MoRI EXCEPTION: %s\n", e.what());
    pop_scope();
  }
}

static void probe_rccl(int world_size) {
  std::printf("[unified_cpp] Probing real librccl.so with virtual KFD sysfs (ws=%d)...\n", world_size);
  std::fflush(stdout);
  push_scope("rccl");
  int r0 = region_count();

  void* lib = dlopen("/opt/rocm/lib/librccl.so", RTLD_NOW);
  if (!lib) {
    std::printf("[unified_cpp] dlopen(librccl.so) failed: %s\n", dlerror());
    pop_scope();
    return;
  }

  typedef int ncclResult_t;
  typedef void* ncclComm_t;
  typedef ncclResult_t (*fn_ncclCommInitAll)(ncclComm_t*, int, const int*);
  typedef ncclResult_t (*fn_ncclAllReduce)(const void*, void*, size_t, int, int, ncclComm_t, hipStream_t);
  typedef ncclResult_t (*fn_ncclAllGather)(const void*, void*, size_t, int, ncclComm_t, hipStream_t);
  typedef const char* (*fn_ncclGetErrorString)(ncclResult_t);

  auto pInitAll = reinterpret_cast<fn_ncclCommInitAll>(dlsym(lib, "ncclCommInitAll"));
  auto pAllReduce = reinterpret_cast<fn_ncclAllReduce>(dlsym(lib, "ncclAllReduce"));
  auto pAllGather = reinterpret_cast<fn_ncclAllGather>(dlsym(lib, "ncclAllGather"));
  auto pErrStr = reinterpret_cast<fn_ncclGetErrorString>(dlsym(lib, "ncclGetErrorString"));

  int ndev = world_size > 2 ? 2 : world_size;
  std::vector<int> devs(ndev);
  std::vector<ncclComm_t> comms(ndev, nullptr);
  for (int i = 0; i < ndev; ++i) devs[i] = i;

  setenv("NCCL_DEBUG", "WARN", 0);
  setenv("NCCL_IB_DISABLE", "1", 1);
  setenv("NCCL_NET", "Socket", 1);
  setenv("NCCL_SHM_DISABLE", "1", 1);

  ncclResult_t rc = pInitAll(comms.data(), ndev, devs.data());
  std::printf("[unified_cpp] ncclCommInitAll(ndev=%d) rc=%d (%s), regions=%d\n",
              ndev, rc, pErrStr ? pErrStr(rc) : "?", region_count() - r0);
  std::fflush(stdout);
  if (rc == 0 && comms[0]) {
    void *sendbuf = nullptr, *recvbuf = nullptr;
    (void)hipSetDevice(0);
    (void)hipMalloc(&sendbuf, 4 * 1024 * 1024);
    (void)hipMalloc(&recvbuf, 4 * 1024 * 1024);
    if (pAllReduce) {
      ncclResult_t ar = pAllReduce(sendbuf, recvbuf, 2 * 1024 * 1024, 9 /* bf16 */, 0 /* sum */, comms[0], 0);
      std::printf("[unified_cpp] ncclAllReduce rc=%d (%s)\n", ar, pErrStr ? pErrStr(ar) : "?");
    }
    if (pAllGather) {
      ncclResult_t ag = pAllGather(sendbuf, recvbuf, 1 * 1024 * 1024, 9 /* bf16 */, comms[0], 0);
      std::printf("[unified_cpp] ncclAllGather rc=%d (%s)\n", ag, pErrStr ? pErrStr(ag) : "?");
    }
  }
  pop_scope();
  flush_log();
}

int main(int argc, char** argv) {
  int ws = 8, max_tok = 1024, batch_tok = 256, run_rccl = 1;
  std::string hsaco_dir;
  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    if (a == "--world-size" && i + 1 < argc) ws = std::atoi(argv[++i]);
    else if (a == "--max-tokens" && i + 1 < argc) max_tok = std::atoi(argv[++i]);
    else if (a == "--batch-tokens" && i + 1 < argc) batch_tok = std::atoi(argv[++i]);
    else if (a == "--hsaco" && i + 1 < argc) hsaco_dir = argv[++i];
    else if (a == "--skip-rccl") run_rccl = 0;
  }
  probe_mori_and_flydsl_shmem(ws, max_tok, batch_tok, hsaco_dir);
  if (run_rccl) probe_rccl(ws);
  return 0;
}
