// Native CUDA KV storage: F32 shadow, F16/BF16 attended planes. No host round trip.
#include "../cuda_kv_precision.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
__device__ float kv_load(const void *p, size_t i, int dtype) {
  if (dtype == 1) return __half2float(((const __half *)p)[i]);
  if (dtype == 2) return __uint_as_float(((unsigned)((const unsigned short *)p)[i]) << 16);
  return ((const float *)p)[i];
}
__device__ __forceinline__ void kv_store_elem(void *dst, size_t idx, float x, int dtype) {
  if (dtype == 1) {
    ((__half *)dst)[idx] = __float2half_rn(x);
  } else if (dtype == 2) {
    unsigned bits = __float_as_uint(x);
    unsigned short b = ((bits & 0x7fffffffU) > 0x7f800000U)
        ? (unsigned short)((bits >> 16) | 0x40U)
        : (unsigned short)((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    ((unsigned short *)dst)[idx] = b;
  } else {
    ((float *)dst)[idx] = x;
  }
}
__global__ void k_kv_store_typed(void *dst, const float *src, int offset, int n, int dtype) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  kv_store_elem(dst, (size_t)offset + i, src[i], dtype);
}
__global__ void k_kv_load_typed(float *dst, const void *src, int n, int dtype) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = kv_load(src, i, dtype);
}
extern "C" int fcuda_kv_store_typed(void *dst, const float *src, int offset, int n, int dtype) {
  if (!dst || !src || offset < 0 || n <= 0 || dtype < 0 || dtype > 2 || (size_t)offset+(size_t)n > 2147483647ULL) return (int)cudaErrorInvalidValue;
  FCUDA_TS("k_kv_store_typed", ((size_t)n+255)/256, k_kv_store_typed<<<((size_t)n+255)/256,256,0,g_stream>>>(dst,src,offset,n,dtype));
  return (int)cudaGetLastError();
}
extern "C" int fcuda_kv_load_typed(float *dst, const void *src, int n, int dtype) {
  if (!dst || !src || n <= 0 || dtype < 0 || dtype > 2) return (int)cudaErrorInvalidValue;
  FCUDA_TS("k_kv_load_typed", ((size_t)n+255)/256, k_kv_load_typed<<<((size_t)n+255)/256,256,0,g_stream>>>(dst,src,n,dtype));
  return (int)cudaGetLastError();
}
// Clone submission failure closes shared admission before Go can unwind.
// Keep the direct copy status even if optional timestamp profiling issues a
// diagnostic event afterward. No additional fence; timestamp begin may already drain.
static int kv_clone_copy_status(int status) {
  if (status != 0 && g_cuda_cleanup_status == 0) g_cuda_cleanup_status = status;
  return status;
}
extern "C" int fcuda_kv_clone_d2d_checked(void *dst, const void *src, size_t bytes) {
  if (v41_candidates_stream_uncertain())
    return kv_clone_copy_status(g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady);
  cudaError_t status = cudaSuccess;
  FCUDA_TS("d2d_copy", dim3(0, 0), status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream));
  return kv_clone_copy_status((int)status);
}

// Snapshot-only completion handling. A failed copy/launch is not a drain
// certificate: close shared admission before Go can unwind or recycle scratch.
// All callers hold cudaMu; preserve the first error without a retry or fence.
static int kv_snapshot_status(int status) {
  if (status != 0 && g_cuda_cleanup_status == 0) g_cuda_cleanup_status = status;
  return status;
}
extern "C" void fcuda_kv_snapshot_failed(int status) {
  (void)kv_snapshot_status(status ? status : -75707);
}
// Preserve the gather API's coarse status (4 for a launch error), not a second
// CUDA last-error query. The shared latch closes default-build cleanup too.
extern "C" int fcuda_paged_kv_snapshot_gather_checked(float *dst, const float *cache,
    const int *table, int tokens, int heads, int head_size, int block_size, int key_layout) {
  if (v41_candidates_stream_uncertain())
    return kv_snapshot_status(g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady);
  return kv_snapshot_status(fcuda_paged_kv_gather_f32(dst, cache, table, tokens, heads, head_size, block_size, key_layout));
}
extern "C" int fcuda_kv_snapshot_load_checked(float *dst, const void *src, int n, int dtype) {
  if (v41_candidates_stream_uncertain())
    return kv_snapshot_status(g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady);
  return kv_snapshot_status(fcuda_kv_load_typed(dst, src, n, dtype));
}
extern "C" int fcuda_kv_snapshot_d2h_checked(void *dst, const void *src, size_t bytes) {
  if (v41_candidates_stream_uncertain())
    return kv_snapshot_status(g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady);
  return kv_snapshot_status(fcuda_d2h_checked(dst, src, bytes));
}
__global__ void k_kv_attention_typed(
    const float *Q, const void *K, const void *V, float *Out,
    int tokens, int prefix, int nH, int nKV, int hd, float scale, int dtype) {
  int flat = blockIdx.x;
  int h = flat % nH, token = flat / nH;
  if (h >= nH || token >= tokens) return;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int kvh = h / (nH / nKV), width = nKV * hd;
  int nPos = prefix + token + 1;
  const float *qh = Q + (size_t)token * nH * hd + (size_t)h * hd;
  extern __shared__ float smem[];
  float *qs = smem;
  float *red = smem + hd;
  for (int d = tid; d < hd; d += FLASH_THREADS) qs[d] = qh[d];
  __syncthreads();
  float m = 0.f, l = 0.f;
  float acc[FLASH_ACC_MAX];
#pragma unroll
  for (int k = 0; k < FLASH_ACC_MAX; k++) acc[k] = 0.f;
  constexpr int kWarps = FLASH_THREADS / 32;
  for (int j = 0; j < nPos; j++) {
    size_t row = (size_t)j * width + (size_t)kvh * hd;
    float partial = 0.f;
    for (int d = tid; d < hd; d += FLASH_THREADS) partial += qs[d] * kv_load(K, row+d, dtype);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, s);
    float *rbuf = red + (j & 1) * kWarps;
    if (lane == 0) rbuf[warp] = partial;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; w++) total += rbuf[w];
    float score = total * scale;
    if (j == 0) {
      m = score;
      l = 1.f;
      int k = 0;
      for (int d = tid; d < hd; d += FLASH_THREADS, k++) acc[k] = kv_load(V, row+d, dtype);
      continue;
    }
    float nextM = fmaxf(m, score);
    float correction = expf(m - nextM), probability = expf(score - nextM);
    l = l * correction + probability;
    int k = 0;
    for (int d = tid; d < hd; d += FLASH_THREADS, k++) {
      acc[k] = acc[k] * correction + probability * kv_load(V, row+d, dtype);
    }
    m = nextM;
  }
  float invL = l > 0.f ? 1.f / l : 0.f;
  int k = 0;
  for (int d = tid; d < hd; d += FLASH_THREADS, k++) {
    Out[(size_t)token * nH * hd + (size_t)h * hd + d] = acc[k] * invL;
  }
}

constexpr int kKVDecodeTile = 16;
constexpr int kKVDecodeMaxWarps = 8;
constexpr int kKVDecodeMaxSplits = 32;
constexpr int kKVBatchMaxLanes = 64;

struct Qwen35BatchKVAppendArgs {
  int startPos[kKVBatchMaxLanes];
  float *kRawDst[kKVBatchMaxLanes];
  void *kDst[kKVBatchMaxLanes];
  void *vDst[kKVBatchMaxLanes];
};

struct Qwen35BatchKVAttnArgs {
  const void *kPtr[kKVBatchMaxLanes];
  const void *vPtr[kKVBatchMaxLanes];
  int nPos[kKVBatchMaxLanes];
};

static float *g_kv_decode_split_part = nullptr;
static size_t g_kv_decode_split_part_cap = 0;
constexpr size_t kKVDecodePartMinFloats = 262144;

static bool kv_decode_reserve_part(size_t need) {
  if (g_cuda_cleanup_status != 0 || v41_candidates_stream_uncertain()) return false;
  if (need <= g_kv_decode_split_part_cap) return true;
  if (g_capture_open) return false;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(g_stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
    return false;
  }
  size_t cap = need < kKVDecodePartMinFloats ? kKVDecodePartMinFloats : need;
  if (g_kv_decode_split_part_cap > 0 && cap < g_kv_decode_split_part_cap * 2) {
    cap = g_kv_decode_split_part_cap * 2;
  }
  if (cap > (size_t)-1 / sizeof(float)) return false;
  if (g_kv_decode_split_part) {
    float *retiring = g_kv_decode_split_part;
    cudaError_t retired = cudaFree(retiring);
    if (retired != cudaSuccess) {
      if (g_cuda_cleanup_status == 0) g_cuda_cleanup_status = (int)retired;
      return false;
    }
    g_kv_decode_split_part = nullptr;
    g_kv_decode_split_part_cap = 0;
    if (!trantor_alloc_untrack(retiring)) {
      if (g_cuda_cleanup_status == 0) g_cuda_cleanup_status = (int)cudaErrorInvalidValue;
      return false;
    }
  }
  float *p = nullptr;
  cudaError_t e = fcuda_alloc_status(cudaMalloc(&p, cap * sizeof(float)));
  if (e != cudaSuccess || !p) {
    if (p) {
      g_kv_decode_split_part = p;
      g_kv_decode_split_part_cap = 0;
      if (g_cuda_cleanup_status == 0) g_cuda_cleanup_status = (int)(e != cudaSuccess ? e : cudaErrorInvalidValue);
    }
    return false;
  }
  g_kv_decode_split_part = p;
  try {
    trantor_alloc_track(p, TRANTOR_ALLOC_ATTENTION_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL,
                    TRANTOR_ALLOC_SITE("kv-decode-splitkv"), cap * sizeof(float));
  } catch (...) {
    if (g_cuda_cleanup_status == 0) g_cuda_cleanup_status = (int)cudaErrorMemoryAllocation;
    return false;
  }
  g_kv_decode_split_part_cap = cap;
  return true;
}

__global__ void k_kv_attention_decode_split_typed(
    const float *__restrict__ Q, Qwen35BatchKVAttnArgs args, float *__restrict__ Out,
    float *__restrict__ Part, int lanes, int nH, int nKV, int hd, float scale,
    int dtype, int nsplits) {
  const int laneIdx = (int)blockIdx.z;
  if (laneIdx >= lanes) return;
  const int gqa = nH / nKV;
  const int gqaGroups = (gqa + kKVDecodeMaxWarps - 1) / kKVDecodeMaxWarps;
  const int kvh = (int)blockIdx.x / gqaGroups;
  const int g0 = ((int)blockIdx.x % gqaGroups) * kKVDecodeMaxWarps;
  if (kvh >= nKV) return;
  const int split = (int)blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sibling = g0 + warp;
  const bool active = sibling < gqa;
  const int h = kvh * gqa + sibling;
  const int halfHd = hd >> 1;
  const int width = nKV * hd;
  const int nPos = args.nPos[laneIdx];
  const void *K = args.kPtr[laneIdx];
  const void *V = args.vPtr[laneIdx];

  float q0[4], q1[4], acc0[4], acc1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int p = lane + i * 32;
    if (active && p < halfHd) {
      const float *qh = Q + ((size_t)laneIdx * nH + h) * hd;
      q0[i] = qh[2 * p];
      q1[i] = qh[2 * p + 1];
    } else {
      q0[i] = 0.f;
      q1[i] = 0.f;
    }
    acc0[i] = 0.f;
    acc1[i] = 0.f;
  }

  extern __shared__ uint4 kv_smem_u4[];
  uint16_t *ks_u16 = reinterpret_cast<uint16_t *>(kv_smem_u4);
  uint16_t *vs_u16 = ks_u16 + kKVDecodeTile * hd;
  const uint32_t *ks_u32 = reinterpret_cast<const uint32_t *>(ks_u16);
  const uint32_t *vs_u32 = reinterpret_cast<const uint32_t *>(vs_u16);

  const int chunk = (nPos + nsplits - 1) / nsplits;
  const int keyBegin = split * chunk;
  int keyEnd = keyBegin + chunk;
  if (keyEnd > nPos) keyEnd = nPos;
  const bool vec16 = ((((uintptr_t)K | (uintptr_t)V) & 15u) == 0u) && ((hd & 7) == 0);
  const int hd8 = hd >> 3;
  const int width8 = width >> 3;

  float m = -INFINITY, l = 0.f;
  for (int t0 = keyBegin; t0 < keyEnd; t0 += kKVDecodeTile) {
    const int tn = (keyEnd - t0 < kKVDecodeTile) ? (keyEnd - t0) : kKVDecodeTile;
    const uint16_t *kBase = static_cast<const uint16_t *>(K) + (size_t)t0 * width + (size_t)kvh * hd;
    const uint16_t *vBase = static_cast<const uint16_t *>(V) + (size_t)t0 * width + (size_t)kvh * hd;
    if (vec16) {
      uint4 *ks_u4 = kv_smem_u4;
      uint4 *vs_u4 = reinterpret_cast<uint4 *>(vs_u16);
      const uint4 *kBase4 = reinterpret_cast<const uint4 *>(kBase);
      const uint4 *vBase4 = reinterpret_cast<const uint4 *>(vBase);
      const int total8 = tn * hd8;
      for (int idx = threadIdx.x; idx < total8; idx += blockDim.x) {
        int r = idx / hd8, c = idx - r * hd8;
        ks_u4[idx] = kBase4[(size_t)r * width8 + c];
        vs_u4[idx] = vBase4[(size_t)r * width8 + c];
      }
    } else {
      const int total16 = tn * hd;
      for (int idx = threadIdx.x; idx < total16; idx += blockDim.x) {
        int r = idx / hd, c = idx - r * hd;
        ks_u16[idx] = kBase[(size_t)r * width + c];
        vs_u16[idx] = vBase[(size_t)r * width + c];
      }
    }
    __syncthreads();
    if (active) {
      for (int r = 0; r < tn; ++r) {
        float score = 0.f;
        const uint32_t *kr = ks_u32 + r * halfHd;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int p = lane + i * 32;
          if (p < halfHd) {
            uint32_t kw = kr[p];
            float k0, k1;
            if (dtype == 1) {
              float2 kf = __half22float2(*reinterpret_cast<const __half2 *>(&kw));
              k0 = kf.x;
              k1 = kf.y;
            } else {
              k0 = __uint_as_float((kw & 0xffffu) << 16);
              k1 = __uint_as_float(kw & 0xffff0000u);
            }
            score = fmaf(q0[i], k0, score);
            score = fmaf(q1[i], k1, score);
          }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) score += __shfl_xor_sync(0xffffffffu, score, s);
        score *= scale;
        const uint32_t *vr = vs_u32 + r * halfHd;
        if (l == 0.f) {
          m = score;
          l = 1.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            int p = lane + i * 32;
            if (p < halfHd) {
              uint32_t vw = vr[p];
              if (dtype == 1) {
                float2 vf = __half22float2(*reinterpret_cast<const __half2 *>(&vw));
                acc0[i] = vf.x;
                acc1[i] = vf.y;
              } else {
                acc0[i] = __uint_as_float((vw & 0xffffu) << 16);
                acc1[i] = __uint_as_float(vw & 0xffff0000u);
              }
            }
          }
          continue;
        }
        const float nextM = fmaxf(m, score);
        const float corr = expf(m - nextM);
        const float prob = expf(score - nextM);
        l = l * corr + prob;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int p = lane + i * 32;
          if (p < halfHd) {
            uint32_t vw = vr[p];
            float v0, v1;
            if (dtype == 1) {
              float2 vf = __half22float2(*reinterpret_cast<const __half2 *>(&vw));
              v0 = vf.x;
              v1 = vf.y;
            } else {
              v0 = __uint_as_float((vw & 0xffffu) << 16);
              v1 = __uint_as_float(vw & 0xffff0000u);
            }
            acc0[i] = fmaf(prob, v0, acc0[i] * corr);
            acc1[i] = fmaf(prob, v1, acc1[i] * corr);
          }
        }
        m = nextM;
      }
    }
    __syncthreads();
  }

  if (!active) return;
  const size_t rowSlot = (size_t)laneIdx * nH + (size_t)h;
  if (nsplits == 1) {
    const float invL = l > 0.f ? 1.f / l : 0.f;
    float *outRow = Out + rowSlot * hd;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int p = lane + i * 32;
      if (p < halfHd) {
        outRow[2 * p] = acc0[i] * invL;
        outRow[2 * p + 1] = acc1[i] * invL;
      }
    }
    return;
  }
  const size_t slot = rowSlot * (size_t)nsplits + (size_t)split;
  float *partRow = Part + slot * hd;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int p = lane + i * 32;
    if (p < halfHd) {
      partRow[2 * p] = acc0[i];
      partRow[2 * p + 1] = acc1[i];
    }
  }
  if (lane == 0) {
    float *ml = Part + (size_t)lanes * nH * nsplits * hd + slot * 2;
    ml[0] = m;
    ml[1] = l;
  }
}

__global__ void k_kv_attention_decode_merge(
    const float *__restrict__ Part, float *__restrict__ Out,
    int totalRows, int hd, int nsplits) {
  const int row = (int)blockIdx.x;
  if (row >= totalRows) return;
  const int tid = threadIdx.x;
  const float *pRow = Part + (size_t)row * nsplits * hd;
  const float *ml = Part + (size_t)totalRows * nsplits * hd + (size_t)row * nsplits * 2;
  float mT = -INFINITY, lT = 0.f;
  float accT[2] = {0.f, 0.f};
  for (int s = 0; s < nsplits; ++s) {
    float mS = ml[s * 2 + 0];
    float lS = ml[s * 2 + 1];
    if (!(lS > 0.f)) continue;
    if (lT == 0.f) {
      mT = mS;
      lT = lS;
      for (int k = 0, d = tid; d < hd; d += 128, ++k) accT[k] = pRow[(size_t)s * hd + d];
    } else {
      float nextM = fmaxf(mT, mS);
      float cT = expf(mT - nextM);
      float cS = expf(mS - nextM);
      lT = lT * cT + lS * cS;
      for (int k = 0, d = tid; d < hd; d += 128, ++k) {
        accT[k] = accT[k] * cT + pRow[(size_t)s * hd + d] * cS;
      }
      mT = nextM;
    }
  }
  const float invL = lT > 0.f ? 1.f / lT : 0.f;
  for (int k = 0, d = tid; d < hd; d += 128, ++k) {
    Out[(size_t)row * hd + d] = accT[k] * invL;
  }
}

__global__ void k_qwen35_batch_rope_kv_append_typed(
    float *Q, const float *K, const float *V,
    Qwen35BatchKVAppendArgs args, int lanes, int nH, int nKV, int hd,
    int rotaryDim, double theta, int dtype) {
  const int l = (int)blockIdx.y;
  const int headSlot = (int)blockIdx.x;
  if (l >= lanes || headSlot >= nH + 2 * nKV) return;
  const int tid = threadIdx.x;
  const int pos = args.startPos[l];
  const int half = rotaryDim >> 1;
  if (headSlot < nH) {
    float *qh = Q + ((size_t)l * nH + headSlot) * hd;
    for (int j = tid; j < half; j += blockDim.x) {
      double freq = pow(theta, -(2.0 * j) / rotaryDim);
      double angle = (double)pos * freq;
      float cs = (float)cos(angle), sn = (float)sin(angle);
      float a = qh[j], b = qh[j + half];
      qh[j] = a * cs - b * sn;
      qh[j + half] = b * cs + a * sn;
    }
    return;
  }
  const int width = nKV * hd;
  if (headSlot < nH + nKV) {
    const int kvh = headSlot - nH;
    const float *kh = K + ((size_t)l * nKV + kvh) * hd;
    const size_t dstBase = (size_t)pos * width + (size_t)kvh * hd;
    float *kRawDst = args.kRawDst[l];
    void *kDst = args.kDst[l];
    for (int j = tid; j < half; j += blockDim.x) {
      float a = kh[j], b = kh[j + half];
      kRawDst[dstBase + j] = a;
      kRawDst[dstBase + j + half] = b;
      double freq = pow(theta, -(2.0 * j) / rotaryDim);
      double angle = (double)pos * freq;
      float cs = (float)cos(angle), sn = (float)sin(angle);
      kv_store_elem(kDst, dstBase + j, a * cs - b * sn, dtype);
      kv_store_elem(kDst, dstBase + j + half, b * cs + a * sn, dtype);
    }
    for (int d = rotaryDim + tid; d < hd; d += blockDim.x) {
      float v = kh[d];
      kRawDst[dstBase + d] = v;
      kv_store_elem(kDst, dstBase + d, v, dtype);
    }
    return;
  }
  const int kvh = headSlot - nH - nKV;
  const float *vh = V + ((size_t)l * nKV + kvh) * hd;
  const size_t dstBase = (size_t)pos * width + (size_t)kvh * hd;
  void *vDst = args.vDst[l];
  for (int d = tid; d < hd; d += blockDim.x) {
    kv_store_elem(vDst, dstBase + d, vh[d], dtype);
  }
}

static int kv_decode_split_launch(
    const float *q, const Qwen35BatchKVAttnArgs &args, float *out,
    int lanes, int maxPos, int heads, int kvheads, int hd, float scale, int dtype) {
  const int gqa = heads / kvheads;
  const int gqaGroups = (gqa + kKVDecodeMaxWarps - 1) / kKVDecodeMaxWarps;
  const int kvGroups = kvheads * gqaGroups;
  const int warps = gqa < kKVDecodeMaxWarps ? gqa : kKVDecodeMaxWarps;
  const int totalKVBlocks = lanes * kvGroups;
  int nsplits = (128 + totalKVBlocks - 1) / totalKVBlocks;
  int maxByLen = (maxPos + 63) / 64;
  if (nsplits > maxByLen) nsplits = maxByLen;
  if (nsplits > kKVDecodeMaxSplits) nsplits = kKVDecodeMaxSplits;
  if (nsplits < 1) nsplits = 1;
  float *part = nullptr;
  if (nsplits > 1) {
    const size_t need = (size_t)lanes * (size_t)heads * (size_t)nsplits * (size_t)(hd + 2);
    if (!kv_decode_reserve_part(need)) return -2;
    part = g_kv_decode_split_part;
  }
  const dim3 grid((unsigned)kvGroups, (unsigned)nsplits, (unsigned)lanes);
  const size_t smem = (size_t)2 * kKVDecodeTile * (size_t)hd * sizeof(uint16_t);
  FCUDA_TS("k_kv_attention_decode_split_typed", grid,
           k_kv_attention_decode_split_typed<<<grid, warps * 32, smem, g_stream>>>(
               q, args, out, part, lanes, heads, kvheads, hd, scale, dtype, nsplits));
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  if (nsplits > 1) {
    const int totalRows = lanes * heads;
    FCUDA_TS("k_kv_attention_decode_merge", totalRows,
             k_kv_attention_decode_merge<<<totalRows, 128, 0, g_stream>>>(
                 part, out, totalRows, hd, nsplits));
    err = cudaGetLastError();
  }
  return (int)err;
}

extern "C" int fcuda_qwen35_batch_rope_kv_append_typed(
    float *q, const float *k, const float *v,
    const int *startPos, float *const *kRawDst, void *const *kDst, void *const *vDst,
    int lanes, int heads, int kvheads, int hd, int rotaryDim, double theta, int dtype) {
  if (!q || !k || !v || !startPos || !kRawDst || !kDst || !vDst ||
      lanes < 1 || lanes > kKVBatchMaxLanes || heads <= 0 || kvheads <= 0 ||
      hd <= 0 || rotaryDim <= 0 || rotaryDim > hd || (rotaryDim & 1) != 0 ||
      !(theta > 0.0) || dtype < 0 || dtype > 2) {
    return (int)cudaErrorInvalidValue;
  }
  Qwen35BatchKVAppendArgs args = {};
  for (int l = 0; l < lanes; ++l) {
    if (startPos[l] < 0 || !kRawDst[l] || !kDst[l] || !vDst[l]) return (int)cudaErrorInvalidValue;
    args.startPos[l] = startPos[l];
    args.kRawDst[l] = kRawDst[l];
    args.kDst[l] = kDst[l];
    args.vDst[l] = vDst[l];
  }
  const dim3 grid((unsigned)(heads + 2 * kvheads), (unsigned)lanes);
  FCUDA_TS("k_qwen35_batch_rope_kv_append_typed", grid,
           k_qwen35_batch_rope_kv_append_typed<<<grid, 128, 0, g_stream>>>(
               q, k, v, args, lanes, heads, kvheads, hd, rotaryDim, theta, dtype));
  return (int)cudaGetLastError();
}

extern "C" int fcuda_kv_attention_batch_typed(
    const float *q, void *const *kPtr, void *const *vPtr, const int *nPos,
    float *out, int lanes, int heads, int kvheads, int hd, float scale, int dtype) {
  if (!q || !kPtr || !vPtr || !nPos || !out ||
      lanes < 1 || lanes > kKVBatchMaxLanes || heads <= 0 || kvheads <= 0 ||
      heads % kvheads != 0 || hd <= 0 || hd > 256 || (hd & 1) != 0 ||
      (dtype != 1 && dtype != 2) || heads > 65535) {
    return -2;
  }
  Qwen35BatchKVAttnArgs args = {};
  int maxPos = 0;
  for (int l = 0; l < lanes; ++l) {
    if (!kPtr[l] || !vPtr[l] || nPos[l] <= 0) return (int)cudaErrorInvalidValue;
    args.kPtr[l] = kPtr[l];
    args.vPtr[l] = vPtr[l];
    args.nPos[l] = nPos[l];
    if (nPos[l] > maxPos) maxPos = nPos[l];
  }
  return kv_decode_split_launch(q, args, out, lanes, maxPos, heads, kvheads, hd, scale, dtype);
}

// Four query warps share each widened K/V tile. The final partial query group
// must still participate in both block barriers: inactive warps help load KV,
// but never read a query or publish an output. Each warp's causal limit is
// independent, including when a prefix ends inside a shared tile.
__global__ void k_kv_attention_prompt4_typed(
    const float *Q, const void *K, const void *V, float *Out,
    int tokens, int prefix, int nH, int nKV, int hd, float scale, int dtype) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int first = (int)blockIdx.x * 4;
  const int token = first + warp, h = (int)blockIdx.y;
  const bool active = token < tokens;
  const int kvh = h / (nH / nKV), width = nKV * hd;
  const int end = prefix + (tokens - first < 4 ? tokens : first + 4);
  const int limit = active ? prefix + token + 1 : 0;
  float q[8], acc[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const int col = lane + d * 32;
    q[d] = active && col < hd ? Q[((size_t)token*nH+h)*hd+col] : 0.f;
    acc[d] = 0.f;
  }
  extern __shared__ float tile[];
  float *keys = tile, *values = tile + 8*hd;
  float m = 0.f, l = 0.f;
  for (int begin = 0; begin < end;) {
    const int rows = end - begin < 8 ? end - begin : 8;
    for (int i = threadIdx.x; i < rows*hd; i += 128) {
      const size_t src = (size_t)(begin+i/hd)*width+(size_t)kvh*hd+i%hd;
      keys[i] = kv_load(K, src, dtype);
      values[i] = kv_load(V, src, dtype);
    }
    __syncthreads();
    if (active) {
      for (int row = 0; row < rows && begin+row < limit; ++row) {
        float score = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int col = lane + d*32;
          if (col < hd) score += q[d]*keys[row*hd+col];
        }
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
          score += __shfl_down_sync(0xffffffffU, score, stride);
        score = __shfl_sync(0xffffffffU, score, 0)*scale;
        const float nextM = l == 0.f ? score : fmaxf(m, score);
        const float correction = l == 0.f ? 0.f : expf(m-nextM);
        const float probability = expf(score-nextM);
        l = l*correction+probability;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int col = lane + d*32;
          if (col < hd) acc[d] = acc[d]*correction+probability*values[row*hd+col];
        }
        m = nextM;
      }
    }
    __syncthreads();
    begin += rows;
  }
  if (active) {
    const float invL = l > 0.f ? 1.f/l : 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int col = lane + d*32;
      if (col < hd) Out[((size_t)token*nH+h)*hd+col] = acc[d]*invL;
    }
  }
}

#if defined(TRANTOR_CUDA_KV16_PREFILL_GQA4_QUALIFICATION)
// Native adaptation of the existing prompt4 tile above: four query rows AND up
// to four sibling query heads share each widened KV tile. A block never spans
// KV heads. Non-four GQA ratios (Qwen GQA6: groups 4+2) and query tails leave
// entire warps inactive, but every thread still loads and reaches both barriers.
// No allocation/stream/precision change; promotion needs physical qualification.
__global__ void k_kv_attention_prompt4_gqa4_typed(
    const float *Q, const void *K, const void *V, float *Out,
    int tokens, int prefix, int nH, int nKV, int hd, float scale, int dtype) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int first = (int)blockIdx.x * 4, token = first + (warp >> 2);
  const int gqa = nH / nKV, groups = (gqa + 3) / 4;
  const int kvh = (int)blockIdx.y / groups;
  const int sibling = ((int)blockIdx.y % groups) * 4 + (warp & 3);
  const int h = kvh * gqa + sibling, width = nKV * hd;
  const bool active = token < tokens && sibling < gqa;
  const int end = prefix + (tokens - first < 4 ? tokens : first + 4);
  const int limit = active ? prefix + token + 1 : 0;
  float q[8], acc[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const int col = lane + d * 32;
    q[d] = active && col < hd ? Q[((size_t)token*nH+h)*hd+col] : 0.f;
    acc[d] = 0.f;
  }
  extern __shared__ float tile[];
  float *keys = tile, *values = tile + 8*hd;
  float m = 0.f, l = 0.f;
  for (int begin = 0; begin < end;) {
    const int rows = end - begin < 8 ? end - begin : 8;
    for (int i = threadIdx.x; i < rows*hd; i += 512) {
      const size_t src = (size_t)(begin+i/hd)*width+(size_t)kvh*hd+i%hd;
      keys[i] = kv_load(K, src, dtype);
      values[i] = kv_load(V, src, dtype);
    }
    __syncthreads();
    if (active) {
      for (int row = 0; row < rows && begin+row < limit; ++row) {
        float score = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int col = lane + d*32;
          if (col < hd) score += q[d]*keys[row*hd+col];
        }
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
          score += __shfl_down_sync(0xffffffffU, score, stride);
        score = __shfl_sync(0xffffffffU, score, 0)*scale;
        const float nextM = l == 0.f ? score : fmaxf(m, score);
        const float correction = l == 0.f ? 0.f : expf(m-nextM);
        const float probability = expf(score-nextM);
        l = l*correction+probability;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int col = lane + d*32;
          if (col < hd) acc[d] = acc[d]*correction+probability*values[row*hd+col];
        }
        m = nextM;
      }
    }
    __syncthreads();
    begin += rows;
  }
  if (active) {
    const float invL = l > 0.f ? 1.f/l : 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int col = lane + d*32;
      if (col < hd) Out[((size_t)token*nH+h)*hd+col] = acc[d]*invL;
    }
  }
}
#endif

extern "C" int fcuda_kv_attention_typed(const float *q, const void *k, const void *v, float *out, int tokens, int prefix, int heads, int kvheads, int hd, float scale, int dtype) {
  if (!q || !k || !v || !out || tokens <= 0 || (prefix < 0 && !(prefix == -1 && tokens == 1)) || heads <= 0 || kvheads <= 0 || heads % kvheads || hd <= 0 || hd > FLASH_THREADS*FLASH_ACC_MAX || dtype < 0 || dtype > 2 || (size_t)tokens*(size_t)heads > 2147483647ULL || (long long)prefix+tokens > 2147483647LL || (size_t)kvheads*(size_t)hd > 2147483647ULL) return (int)cudaErrorInvalidValue;
  // The different dot reduction needs physical qualification before promotion.
  // Decode, F32 and larger heads retain their current implementation. Read the
  // opt-in on the host; CUDA graph replay retains the kernel chosen at capture.
  const char *prefill = getenv("TRANTOR_CUDA_KV16_PREFILL");
  if (prefill && strcmp(prefill, "tile4") == 0 && dtype != 0 && tokens >= 4 && hd <= 256 && heads <= 65535) {
    const dim3 grid((unsigned)((tokens+3ULL)/4), (unsigned)heads);
    FCUDA_TS("k_kv_attention_prompt4_typed", grid, k_kv_attention_prompt4_typed<<<grid,128,(size_t)16*hd*sizeof(float),g_stream>>>(q,k,v,out,tokens,prefix,heads,kvheads,hd,scale,dtype));
    return (int)cudaGetLastError();
  }
#if defined(TRANTOR_CUDA_KV16_PREFILL_GQA4_QUALIFICATION)
  // Bound grid.y independently: partial sibling groups stay within one KV head.
  // Compute in size_t before narrowing; the old explicit tile4 branch above wins.
  const size_t head_groups = ((size_t)(heads / kvheads) + 3) / 4;
  const size_t kv_groups = (size_t)kvheads * head_groups;
  if (dtype != 0 && tokens >= 4 && heads / kvheads >= 4 && hd <= 256 && kv_groups <= 65535) {
    const dim3 grid((unsigned)((tokens+3ULL)/4), (unsigned)kv_groups);
    FCUDA_TS("k_kv_attention_prompt4_gqa4_typed", grid, k_kv_attention_prompt4_gqa4_typed<<<grid,512,(size_t)16*hd*sizeof(float),g_stream>>>(q,k,v,out,tokens,prefix,heads,kvheads,hd,scale,dtype));
    return (int)cudaGetLastError();
  }
#endif
  if (tokens == 1 && (dtype == 1 || dtype == 2) && prefix >= 64 && hd <= 256 && (hd & 1) == 0 && heads <= 65535) {
    Qwen35BatchKVAttnArgs args = {};
    args.kPtr[0] = k;
    args.vPtr[0] = v;
    args.nPos[0] = prefix + 1;
    const int rc = kv_decode_split_launch(q, args, out, 1, prefix + 1, heads, kvheads, hd, scale, dtype);
    if (rc != -2) return rc;
  }
  FCUDA_TS("k_kv_attention_typed", tokens*heads, k_kv_attention_typed<<<tokens*heads,FLASH_THREADS,((size_t)hd+FLASH_THREADS)*sizeof(float),g_stream>>>(q,k,v,out,tokens,prefix,heads,kvheads,hd,scale,dtype));
  return (int)cudaGetLastError();
}

// Snapshot release reuses every generic per-pointer refusal without changing
// generic Free. The source contract compares this exact prefix to fcuda_free;
// adding or changing a peer guard requires updating both, in the same order.
static bool kv_snapshot_release_refused(void *d) {
#ifdef TRANTOR_CUDA_V41_CHECKED_STREAM
  if (v41_candidates_stream_uncertain()) return true;
#endif
  if (v41c_pending_contains(d)) return true;
  if (!d) return true;
  if (g_cuda_cleanup_status != 0) return true;
  if (g_v41_router_uncertain) return true;
  if (g_v41_mmid_uncertain) return true;
#ifdef TRANTOR_CUDA_V41_BF16_PUBLISH
  // Publication drains prior stream work too; its three operands cannot name
  // every allocation still in use after an unsuccessful drain.
  if (g_v41_bf16_uncertain) return true;
#endif
#ifdef TRANTOR_CUDA_V41_COMPRESSOR
  // A failed drain can cover earlier no-emit ring stores, not just the last
  // call's pointers. Keep every allocation out of reuse while it is uncertain.
  if (g_v41_compressor_uncertain) return true;
#endif
#ifdef TRANTOR_CUDA_V41_ROUTED_SWIGLU
  for (const void *held : g_v41_routed_swiglu_quarantine)
    if (d == held) return true;
#endif
#ifdef TRANTOR_CUDA_V41_ENGRAM_GATE
  for (const void *held : g_v41_engram_quarantine)
    if (d == held) return true;
#endif
#ifdef TRANTOR_CUDA_V41_SHARED_ATTENTION
  for (const void *held : g_v41_sa_quarantine)
    if (d == held) return true;
#endif
#ifdef TRANTOR_CUDA_V41_COMPRESSOR_POOL
  for (const void *held : g_v41_pool_quarantine)
    if (d == held) return true;
#endif
#ifdef TRANTOR_CUDA_DEEPGEMM_WKV
  for (const void *held : g_deepgemm_wkv_quarantine) {
    if (d == held) return true;
  }
#endif
#ifdef TRANTOR_CUDA_FLASHMLA_PREFILL
  for (const void *held : g_flashmla_quarantine) {
    if (d == held) return true;
  }
#endif
#ifdef TRANTOR_CUDA_V41_MHC
  for (const void *held : g_v41_mhc_quarantine) {
    if (d == held) return true;
  }
#endif
#ifdef TRANTOR_CUDA_V41_INDEXER
  for (const void *held : g_v41_indexer_quarantine) {
    if (d == held) return true;
  }
#endif
#ifdef TRANTOR_CUDA_V41_BF16_PUBLISH
  for (const void *held : g_v41_bf16_quarantine) {
    if (d == held) return true;
  }
#endif
#ifdef TRANTOR_CUDA_V41_TAIL_ROPE
  for (const void *held : g_v41_rope_quarantine) {
    if (d == held) return true;
  }
#endif
  return false;
}

// Malformed receipts and cleanup errors must close admission even without a Go
// fault latch. Keep the original native error; never retry or add a fence.
extern "C" int fcuda_kv_snapshot_release_failed(int status) {
  if (status == 0) status = (int)cudaErrorInvalidValue;
  (void)kv_snapshot_status(status);
  return g_cuda_cleanup_status;
}

// Exact private conversion ownership, not an arbitrary scratch view. RETIRED
// means physical release OR transfer to a native pool; a cleanup error can be
// returned after transfer, including eviction failure of a different pointer.
extern "C" int fcuda_kv_snapshot_release_checked(void *expected, size_t bytes, int *disposition) {
  if (disposition) *disposition = FCUDA_KV_SNAPSHOT_RETAINED;
  if (g_cuda_cleanup_status != 0) return g_cuda_cleanup_status;
  if (!disposition || !expected || !bytes || g_capture_open)
    return fcuda_kv_snapshot_release_failed((int)cudaErrorInvalidValue);
  if (v41_candidates_stream_uncertain() || kv_snapshot_release_refused(expected))
    return fcuda_kv_snapshot_release_failed((int)cudaErrorNotReady);
  auto ordinary = g_live.find(expected);
  auto managed = g_managed_live.find(expected);
  auto panel = g_panel_live.find(expected);
  const int matches = (ordinary != g_live.end()) +
                      (managed != g_managed_live.end()) +
                      (panel != g_panel_live.end());
  if (matches != 1 ||
      (ordinary != g_live.end() && ordinary->second != bytes) ||
      (managed != g_managed_live.end() && managed->second != bytes) ||
      (panel != g_panel_live.end() && (panel->second != bytes || g_panel_live_bytes < bytes)))
    return fcuda_kv_snapshot_release_failed((int)cudaErrorInvalidValue);
  {
    trantor_alloc_tags_guard guard;
    auto found = g_alloc_tags.find(expected);
    if (found == g_alloc_tags.end())
      return fcuda_kv_snapshot_release_failed((int)cudaErrorInvalidValue);
    const trantor_alloc_tag &tag = found->second;
    const int sites = g_alloc_site_n.load(std::memory_order_relaxed);
    const int cls = panel != g_panel_live.end() ? TRANTOR_ALLOC_PREFILL_SCRATCH : TRANTOR_ALLOC_ACTIVATIONS_SCRATCH;
    const int kind = managed != g_managed_live.end() ? TRANTOR_ALLOC_MANAGED : TRANTOR_ALLOC_DEVICE_LOCAL;
    // Overflow site zero cannot prove private snapshot provenance. Fail closed;
    // do not substitute class/extent for the exact interned allocation site.
    if (tag.bytes != bytes || tag.cls != cls || tag.kind != kind ||
        tag.site <= TRANTOR_ALLOC_SITE_OVERFLOW || tag.site >= sites || tag.site >= TRANTOR_ALLOC_SITE_CAP ||
        strcmp(g_alloc_sites[tag.site].name, "kv-snapshot-conversion") != 0)
      return fcuda_kv_snapshot_release_failed((int)cudaErrorInvalidValue);
  }
  // The private scratch provenance excludes a weight-cache owner. Do not call
  // the generic cache hook, which discards cudaGetDevice status.
  if (managed != g_managed_live.end()) {
#if defined(TRANTOR_CUDA_V41_TAIL_ROPE) && defined(TRANTOR_CUDA_V41_TAIL_ROPE_TEST)
    ++g_v41_rope_test_free_attempts;
#endif
    const cudaError_t status = cudaFree(expected);
    if (status != cudaSuccess) return fcuda_kv_snapshot_release_failed((int)status);
    trantor_alloc_untrack(expected);
    g_managed_live.erase(managed);
  } else if (panel != g_panel_live.end()) {
    trantor_alloc_retag(expected, TRANTOR_ALLOC_IDLE_POOL, TRANTOR_ALLOC_SITE("panel-pool"));
    g_panel_pool[bytes].push_back(expected);
    g_panel_live_bytes -= bytes;
    g_panel_cached_bytes += bytes;
    g_panel_live.erase(panel);
  } else {
    g_live.erase(ordinary);
    fcuda_pool_put(expected, bytes);
  }
  *disposition = FCUDA_KV_SNAPSHOT_RETIRED;
  if (g_cuda_cleanup_status != 0) return g_cuda_cleanup_status;
  return v41_candidates_stream_uncertain()
      ? fcuda_kv_snapshot_release_failed((int)cudaErrorNotReady) : 0;
}


// BEGIN checked detached paged-sequence owner (#13881).
// Exact sites distinguish pool arenas/table from arbitrary KV views or weights.
static bool kv_paged_owner_site(const char *s) {
  if (!s) return false;
  if (!strcmp(s, "kv-paged-block-table") || !strcmp(s, "qwen35-paged-table") ||
      !strcmp(s, "qwen35-paged-key-arena") || !strcmp(s, "qwen35-paged-raw-arena") ||
      !strcmp(s, "qwen35-paged-value-arena") || !strcmp(s, "qwen35-paged-gather")) return true;
  const char *prefixes[] = {"kv-paged-key-arena layer ", "kv-paged-pre-rope-key-arena layer ", "kv-paged-value-arena layer "};
  for (const char *prefix : prefixes) {
    const size_t n = strlen(prefix);
    if (strncmp(s, prefix, n)) continue;
    const char *digit = s + n;
    if (!*digit) return false;
    for (; *digit; ++digit) if (*digit < '0' || *digit > '9') return false;
    return true;
  }
  return false;
}
// Inspection does not transfer ownership. Every CUDA error is returned and
// latched; no diagnostic-only cache hook may consume it first.
extern "C" int fcuda_paged_kv_owner_checked(const void *expected, size_t bytes) {
  if (g_cuda_cleanup_status) return g_cuda_cleanup_status;
  if (!expected || !bytes || g_capture_open || v41_candidates_stream_uncertain() ||
      kv_snapshot_release_refused(const_cast<void *>(expected))) return (int)cudaErrorInvalidValue;
  auto live = g_live.find(const_cast<void *>(expected));
  if (live == g_live.end() || live->second != bytes ||
      g_managed_live.count(const_cast<void *>(expected)) || g_panel_live.count(const_cast<void *>(expected)))
    return (int)cudaErrorInvalidValue;
  {
    trantor_alloc_tags_guard guard;
    auto found = g_alloc_tags.find(const_cast<void *>(expected));
    const int sites = g_alloc_site_n.load(std::memory_order_relaxed);
    if (found == g_alloc_tags.end()) return (int)cudaErrorInvalidValue;
    const trantor_alloc_tag &tag = found->second;
    if (tag.bytes != bytes || tag.cls != TRANTOR_ALLOC_KV_CACHE || tag.kind != TRANTOR_ALLOC_DEVICE_LOCAL ||
        tag.site <= TRANTOR_ALLOC_SITE_OVERFLOW || tag.site >= sites || tag.site >= TRANTOR_ALLOC_SITE_CAP ||
        !kv_paged_owner_site(g_alloc_sites[tag.site].name)) return (int)cudaErrorInvalidValue;
  }
  int device = -1;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return kv_snapshot_status((int)status);
  if (device != 0) return (int)cudaErrorInvalidDevice;
  cudaStreamCaptureStatus capture;
  status = cudaStreamIsCapturing(g_stream, &capture);
  if (status != cudaSuccess) return kv_snapshot_status((int)status);
  if (capture != cudaStreamCaptureStatusNone) return (int)cudaErrorInvalidValue;
  return g_cuda_cleanup_status;
}
// Caller holds cudaMu, has completed all prior uses and detached this exact
// base from EVERY pool/table consumer. RETIRED means relinquished/nonretryable,
// not successful pool acceptance or physical free if bookkeeping throws.
// The Go operation retains the exact base. Pool eviction may concern another base.
extern "C" int fcuda_paged_kv_release_checked(void *expected, size_t bytes, int *disposition) {
  if (disposition) *disposition = FCUDA_PAGED_KV_RETAINED;
  if (!disposition) return kv_snapshot_status((int)cudaErrorInvalidValue);
  const int checked = fcuda_paged_kv_owner_checked(expected, bytes);
  if (checked) return kv_snapshot_status(checked);
  auto live = g_live.find(expected);
  g_live.erase(live);
  *disposition = FCUDA_PAGED_KV_RETIRED; // never retry, even if pool bookkeeping fails
  try {
    fcuda_pool_put(expected, bytes);
  } catch (...) {
    // The Go operation retains its exact pointer/receipt. Do not attempt a
    // second free or silently reopen the allocator after a partial handoff.
    return kv_snapshot_status((int)cudaErrorMemoryAllocation);
  }
  if (g_cuda_cleanup_status) return g_cuda_cleanup_status;
  if (v41_candidates_stream_uncertain()) return kv_snapshot_status((int)cudaErrorNotReady);
  return 0;
}
// END checked detached paged-sequence owner (#13881).
