#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDACC__)
#include <cuda_fp8.h>
#endif

#define QWEN4_FP8_MIN_SM_ARCH 89
#define QWEN4_FP8_BLOCK_N 128
#define QWEN4_FP8_BLOCK_K 128
#define QWEN4_FP8_MMA_M 16
#define QWEN4_FP8_MMA_N 8
#define QWEN4_FP8_MMA_K 32
#define QWEN4_FP8_TILE_M 64
#define QWEN4_FP8_TILE_N 64
#define QWEN4_FP8_TILE_K 32
#define QWEN4_FP8_ALIGN_N 16
#define QWEN4_FP8_ALIGN_K 32

typedef uint8_t qwen4_fp8_e4m3_t;

struct Qwen4FP8PrefillDesc {
  int m;
  int n;
  int k;
  int block_n;
  int block_k;
  int scale_stride_k;
  int per_tensor;
  const qwen4_fp8_e4m3_t *act_fp8;
  const float *act_scale;
  const qwen4_fp8_e4m3_t *weight_fp8;
  const float *weight_scale_inv;
  float *out_f32;
};

#if defined(__CUDACC__)

static __device__ __forceinline__ qwen4_fp8_e4m3_t qwen4_fp8_encode_e4m3(float v) {
  __nv_fp8_e4m3 q(v);
  return static_cast<qwen4_fp8_e4m3_t>(q.__x);
}

static __device__ __forceinline__ uint32_t qwen4_fp8_pack4(
    const qwen4_fp8_e4m3_t *base, int row, int col, int rows, int cols) {
  if (row < 0 || row >= rows || col < 0 || col >= cols) {
    return 0u;
  }
  const qwen4_fp8_e4m3_t *p = base + static_cast<size_t>(row) * static_cast<size_t>(cols) + col;
  uint32_t b0 = static_cast<uint32_t>(p[0]);
  uint32_t b1 = (col + 1 < cols) ? static_cast<uint32_t>(p[1]) : 0u;
  uint32_t b2 = (col + 2 < cols) ? static_cast<uint32_t>(p[2]) : 0u;
  uint32_t b3 = (col + 3 < cols) ? static_cast<uint32_t>(p[3]) : 0u;
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ void qwen4_fp8_mma_m16n8k32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)d;
  (void)a;
  (void)b;
  __trap();
#endif
}

static __global__ void qwen4_fp8_prefill_gemm_kernel(Qwen4FP8PrefillDesc desc) {
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane_id = static_cast<int>(threadIdx.x & 31);
  const int group_id = lane_id >> 2;
  const int tid_in_group = lane_id & 3;

  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;

  const int m_base = static_cast<int>(blockIdx.y) * QWEN4_FP8_TILE_M + m_warp * QWEN4_FP8_MMA_M;
  const int n_base = static_cast<int>(blockIdx.x) * QWEN4_FP8_TILE_N + n_warp * (4 * QWEN4_FP8_MMA_N);

  float acc[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      acc[ni][r] = 0.0f;
    }
  }

  for (int k_block = 0; k_block < desc.k; k_block += QWEN4_FP8_BLOCK_K) {
    float blk[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        blk[ni][r] = 0.0f;
      }
    }

    const int k_end = (k_block + QWEN4_FP8_BLOCK_K < desc.k) ? (k_block + QWEN4_FP8_BLOCK_K) : desc.k;
    for (int k0 = k_block; k0 < k_end; k0 += QWEN4_FP8_MMA_K) {
      const int row0 = m_base + group_id;
      const int row1 = m_base + group_id + 8;
      const int k_lo = k0 + tid_in_group * 4;
      const int k_hi = k_lo + 16;

      uint32_t a[4];
      a[0] = qwen4_fp8_pack4(desc.act_fp8, row0, k_lo, desc.m, desc.k);
      a[1] = qwen4_fp8_pack4(desc.act_fp8, row1, k_lo, desc.m, desc.k);
      a[2] = qwen4_fp8_pack4(desc.act_fp8, row0, k_hi, desc.m, desc.k);
      a[3] = qwen4_fp8_pack4(desc.act_fp8, row1, k_hi, desc.m, desc.k);

#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int w_row = n_base + ni * QWEN4_FP8_MMA_N + group_id;
        uint32_t b[2];
        b[0] = qwen4_fp8_pack4(desc.weight_fp8, w_row, k_lo, desc.n, desc.k);
        b[1] = qwen4_fp8_pack4(desc.weight_fp8, w_row, k_hi, desc.n, desc.k);
        qwen4_fp8_mma_m16n8k32(blk[ni], a, b);
      }
    }

    float w_scale = 1.0f;
    if (desc.weight_scale_inv != nullptr) {
      if (desc.per_tensor != 0) {
        w_scale = desc.weight_scale_inv[0];
      } else {
        const int nb = n_base / QWEN4_FP8_BLOCK_N;
        const int kb = k_block / QWEN4_FP8_BLOCK_K;
        w_scale = desc.weight_scale_inv[nb * desc.scale_stride_k + kb];
      }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[ni][r] += blk[ni][r] * w_scale;
      }
    }
  }

  const float a_scale = (desc.act_scale != nullptr) ? desc.act_scale[0] : 1.0f;
  const int r0 = m_base + group_id;
  const int r1 = m_base + group_id + 8;

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int c0 = n_base + ni * QWEN4_FP8_MMA_N + tid_in_group * 2;
    const int c1 = c0 + 1;
    if (r0 < desc.m) {
      if (c0 < desc.n) {
        desc.out_f32[static_cast<size_t>(r0) * static_cast<size_t>(desc.n) + c0] = acc[ni][0] * a_scale;
      }
      if (c1 < desc.n) {
        desc.out_f32[static_cast<size_t>(r0) * static_cast<size_t>(desc.n) + c1] = acc[ni][1] * a_scale;
      }
    }
    if (r1 < desc.m) {
      if (c0 < desc.n) {
        desc.out_f32[static_cast<size_t>(r1) * static_cast<size_t>(desc.n) + c0] = acc[ni][2] * a_scale;
      }
      if (c1 < desc.n) {
        desc.out_f32[static_cast<size_t>(r1) * static_cast<size_t>(desc.n) + c1] = acc[ni][3] * a_scale;
      }
    }
  }
}

static inline cudaError_t qwen4_fp8_prefill_launch(
    const Qwen4FP8PrefillDesc *desc, cudaStream_t stream) {
  if (desc == nullptr || desc->act_fp8 == nullptr || desc->weight_fp8 == nullptr ||
      desc->weight_scale_inv == nullptr || desc->out_f32 == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (desc->m <= 0 || desc->n <= 0 || desc->k <= 0) {
    return cudaErrorInvalidValue;
  }
  if ((desc->n % QWEN4_FP8_ALIGN_N) != 0 || (desc->k % QWEN4_FP8_ALIGN_K) != 0) {
    return cudaErrorInvalidValue;
  }
  if (desc->per_tensor == 0) {
    if (desc->block_n != QWEN4_FP8_BLOCK_N || desc->block_k != QWEN4_FP8_BLOCK_K) {
      return cudaErrorInvalidValue;
    }
    if ((desc->n % QWEN4_FP8_BLOCK_N) != 0 || (desc->k % QWEN4_FP8_BLOCK_K) != 0) {
      return cudaErrorInvalidValue;
    }
    const int min_stride_k = (desc->k + QWEN4_FP8_BLOCK_K - 1) / QWEN4_FP8_BLOCK_K;
    if (desc->scale_stride_k < min_stride_k) {
      return cudaErrorInvalidValue;
    }
  }

  int device = 0;
  cudaError_t dev_err = cudaGetDevice(&device);
  if (dev_err != cudaSuccess) {
    return dev_err;
  }
  int major = 0;
  int minor = 0;
  cudaError_t attr_err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  if (attr_err != cudaSuccess) {
    return attr_err;
  }
  attr_err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
  if (attr_err != cudaSuccess) {
    return attr_err;
  }
  if (major * 10 + minor < QWEN4_FP8_MIN_SM_ARCH) {
    return cudaErrorNotSupported;
  }

  const dim3 grid(
      static_cast<unsigned int>((desc->n + QWEN4_FP8_TILE_N - 1) / QWEN4_FP8_TILE_N),
      static_cast<unsigned int>((desc->m + QWEN4_FP8_TILE_M - 1) / QWEN4_FP8_TILE_M),
      1u);
  const dim3 block(256u, 1u, 1u);
  qwen4_fp8_prefill_gemm_kernel<<<grid, block, 0, stream>>>(*desc);
  return cudaGetLastError();
}

#endif
