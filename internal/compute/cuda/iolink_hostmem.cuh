// MIT-compatible adaptation of HostMemoryLink batch primitives from
// MiniMax-AI/MFlashKV@839b4521682330b5d88a4cdbbef593831fce250f
// (include/mflashkv/batch.hpp:15-40, src/cuda/batch_kernels.cu:30-158, src/cuda/local.cuh:32-40).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
namespace trantor {
namespace compute {
namespace iolink {

static constexpr size_t kPageBytes = 4096;

enum IoCode : uint32_t {
  IoCodeSuccess = 0,
  IoCodeNotCompleted = 1,
  IoCodeTransportError = 2,
};

struct alignas(64) IoStatus {
  uint32_t code;
  uint8_t reserved[60];
};

static_assert(sizeof(IoStatus) == 64, "IoStatus must be 64 bytes");
static_assert(alignof(IoStatus) == 64, "IoStatus must be 64-byte aligned");

struct IoRequest {
  uint64_t block_id;
  void *address;
  uint32_t lkey;
  uint32_t flags;
};

struct RequestView {
  IoRequest *items;
  uint32_t *count;
  uint32_t capacity;
};

__device__ __forceinline__ bool pre_hopper_fence_required() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  return false;
#else
  // Pre-Hopper architectures (e.g. SM80/SM86) require explicit system fence
  // before host-visible status completion.
  return true;
#endif
}

__device__ __forceinline__ void copy_page(void *dst, const void *src, uint32_t lane_id, uint32_t warp_size) {
  const uintptr_t bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  if ((bits & 0xFu) == 0) {
    uint4 *d4 = reinterpret_cast<uint4 *>(dst);
    const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
    constexpr uint32_t n_vec = static_cast<uint32_t>(kPageBytes / sizeof(uint4));
    for (uint32_t idx = lane_id; idx < n_vec; idx += warp_size) {
      d4[idx] = s4[idx];
    }
    return;
  }
  uint8_t *d1 = reinterpret_cast<uint8_t *>(dst);
  const uint8_t *s1 = reinterpret_cast<const uint8_t *>(src);
  for (uint32_t idx = lane_id; idx < static_cast<uint32_t>(kPageBytes); idx += warp_size) {
    d1[idx] = s1[idx];
  }
}

__device__ __forceinline__ void process_request_view_warp(
    const RequestView &view,
    void * const *block_ptrs,
    uint64_t block_count,
    IoStatus *statuses,
    bool is_write,
    uint32_t lane_id,
    uint32_t warp_size) {
  if (view.count == nullptr || view.items == nullptr || statuses == nullptr) {
    return;
  }
  const uint32_t n = *view.count;
  if (n > view.capacity) {
    for (uint32_t i = lane_id; i < view.capacity; i += warp_size) {
      statuses[i].code = IoCodeNotCompleted;
    }
    return;
  }

  bool valid = true;
  for (uint32_t i = 0; i < n; ++i) {
    if (view.items[i].block_id >= block_count || view.items[i].address == nullptr) {
      valid = false;
      break;
    }
  }
  if (!valid) {
    for (uint32_t i = lane_id; i < n; i += warp_size) {
      statuses[i].code = IoCodeNotCompleted;
    }
    return;
  }

  for (uint32_t i = 0; i < n; ++i) {
    void *blk = block_ptrs[view.items[i].block_id];
    void *host_ptr = view.items[i].address;
    if (is_write) {
      copy_page(host_ptr, blk, lane_id, warp_size);
    } else {
      copy_page(blk, host_ptr, lane_id, warp_size);
    }
  }

  if (is_write) {
    __threadfence_system();
  } else if (pre_hopper_fence_required()) {
    __threadfence_system();
  }
  __syncwarp();

  if (lane_id == 0) {
    for (uint32_t i = 0; i < n; ++i) {
      statuses[i].code = IoCodeSuccess;
    }
  }
}

}  // namespace iolink
}  // namespace compute
}  // namespace trantor
#endif
