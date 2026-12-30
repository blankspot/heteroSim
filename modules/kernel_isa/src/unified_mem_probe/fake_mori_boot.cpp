/*
 * Minimal MoRI Shmem Single-Node Loopback Bootstrap for Python Unified Probe
 * Allows `mori_shmem_create_tensor` + `FlyDSLDispatchCombineIntraNodeOp` to run
 * natively inside the CPU-only ROCm container under LD_PRELOAD=libfake_hip.so.
 */
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <cstring>

#include "mori/application/bootstrap/base_bootstrap.hpp"
#include "mori/shmem/shmem_api.hpp"

namespace {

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

}  // namespace

extern "C" int fake_mori_shmem_init(int world_size) {
  (void)hipSetDevice(0);
  auto* boot = new FakeSingleNodeBootstrap(0, world_size > 0 ? world_size : 8);
  return mori::shmem::ShmemInit(boot);
}
