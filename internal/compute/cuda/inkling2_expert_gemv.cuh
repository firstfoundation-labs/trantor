// inkling2_expert_gemv.cuh: bandwidth-shaped NVFP4 expert GEMV for the resident
// inkling2_loop decode. Included by inkling2_loop.cuh after k_ink2_expert_nvfp4,
// whose arithmetic it keeps bit for bit: lane l still owns 16-value blocks
// l, l+32, ... of every row, each block is the same 16-step fmaf chain scaled
// once, and the lane sums meet in the same shuffle tree. Only the schedule moves:
//   - the grid is sized to about 4 blocks per SM and every warp walks rows with a
//     grid stride, so the old 576-block grid's second, nearly empty wave is gone;
//   - a row's KB packed words and scale bytes are all issued before its math, the
//     next row's loads are issued before the current row's reduction, and the
//     first row's loads overlap the activation staging;
//   - the staged activation is swizzled per 16-value block so the float4 reads of
//     32 lanes (block stride 64 B) hit distinct shared-memory bank groups.
// TRANTOR_INKLING2_NVFP4_GEMV=0 keeps the reference kernel.

#ifndef INK2_NV2_WARPS
#define INK2_NV2_WARPS 8
#endif
#ifndef INK2_NV2_ROWS
#define INK2_NV2_ROWS 1
#endif
#define INK2_NV2_MAX_KB 8
#ifndef INK2_NV2_BLOCKS_PER_SM
#define INK2_NV2_BLOCKS_PER_SM 4
#endif
// A verify chunk routes T*k slots through one launch; past INK2_WIDE_SLOTS slots a
// sparser grid (fewer, longer blocks per SM) is the faster schedule.
#define INK2_WIDE_SLOTS 16
#ifndef INK2_NV2_BLOCKS_PER_SM_WIDE
#define INK2_NV2_BLOCKS_PER_SM_WIDE 2
#endif

#define INK2_PAIR_MAX_K 64
struct Ink2ExpertPair {
  int eid;
  int slot0;
  int slot1;
};

__global__ void __launch_bounds__(32) k_ink2_expert_pair_plan(const int *ids, int k, Ink2ExpertPair *plan) {
  ink2_pdl_enter();
  if (threadIdx.x != 0) return;
  uint64_t used = 0u;
  int nu = 0;
  for (int i = 0; i < k; ++i) {
    if (used & (1ull << i)) continue;
    const int e = ids[i];
    int partner = -1;
    for (int j = i + 1; j < k; ++j) {
      if (!(used & (1ull << j)) && ids[j] == e) {
        partner = j;
        used |= (1ull << j);
        break;
      }
    }
    used |= (1ull << i);
    plan[nu].eid = e;
    plan[nu].slot0 = i;
    plan[nu].slot1 = partner;
    ++nu;
  }
  for (int u = nu; u < k; ++u) {
    plan[u].eid = -1;
    plan[u].slot0 = -1;
    plan[u].slot1 = -1;
  }
}

static int g_ink2_pair_mode = -1;
static Ink2ExpertPair *g_ink2_pair_plan = nullptr;

static bool ink2_pair_enabled(void) {
  if (g_ink2_pair_mode < 0) {
    const char *v = getenv("TRANTOR_INKLING2_EXPERT_PAIR");
    g_ink2_pair_mode = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_pair_mode == 1;
}

static Ink2ExpertPair *ink2_ensure_pair_plan(const int *ids, int k) {
  if (!ink2_pair_enabled() || k <= 8 || k > INK2_PAIR_MAX_K) return nullptr;
  if (!g_ink2_pair_plan) {
    if (g_capture_open) return nullptr;
    if (fcuda_alloc_status(cudaMalloc(&g_ink2_pair_plan, (size_t)INK2_PAIR_MAX_K * sizeof(Ink2ExpertPair))) != cudaSuccess) {
      g_ink2_pair_plan = nullptr;
      return nullptr;
    }
  }
  FCUDA_TS("k_ink2_expert_pair_plan", 1, k_ink2_expert_pair_plan<<<1, 32, 0, g_stream>>>(ids, k, g_ink2_pair_plan));
  return g_ink2_pair_plan;
}

// Physical float4 slot of activation float4 j (0..3) of 16-value block b.
static __device__ __forceinline__ int ink2_nv2_slot(int b, int j) { return b * 4 + ((j + (b >> 1)) & 3); }

template <int KB, int R, bool SLAB = false>
__global__ void __launch_bounds__(INK2_NV2_WARPS * 32)
    k_ink2_expert_nvfp4_v2(const uint8_t *__restrict__ Packed, const uint8_t *__restrict__ Scales,
                           const int *ids, const float *X, int xStride, float *Y, int rows, int in,
                           const float *escale, int situW, double beta, double lb) {
  ink2_pdl_enter();
  extern __shared__ float4 xs4[];
  __shared__ float lut[16];
  const int slot = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int nb = in >> 4;
  const size_t prow = (size_t)(in >> 1);
  const size_t ebase = (size_t)ids[slot] * rows;
  int o0 = (blockIdx.x * INK2_NV2_WARPS + (threadIdx.x >> 5)) * R;
  const int ostride = gridDim.x * INK2_NV2_WARPS * R;

  uint2 pk[KB][R];
  uint32_t sb[KB][R];
  auto load = [&](int base) {
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int b = lane + 32 * k;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int localRow = base + r;
        const bool ok = b < nb && localRow < rows;
        if (SLAB) {
          const size_t slabIdx = ((size_t)ids[slot] * (size_t)(rows >> 7) + (size_t)(localRow >> 7)) * (size_t)(nb >> 3) + (size_t)(b >> 3);
          pk[k][r] = ok ? __ldcs((const uint2 *)(Packed + slabIdx * (128u * 64u) + (size_t)(localRow & 127) * 64u + (size_t)(b & 7) * 8u)) : make_uint2(0u, 0u);
          sb[k][r] = ok ? (uint32_t)__ldcs(Scales + slabIdx * (128u * 8u) + (size_t)(localRow & 127) * 8u + (size_t)(b & 7)) : 0u;
        } else {
          const size_t row = ebase + (size_t)localRow;
          pk[k][r] = ok ? __ldcs((const uint2 *)(Packed + row * prow + (size_t)b * 8)) : make_uint2(0u, 0u);
          sb[k][r] = ok ? (uint32_t)__ldcs(Scales + row * (size_t)nb + b) : 0u;
        }
      }
    }
  };
  if (o0 < rows) load(o0);

  const float *x = X + (size_t)slot * xStride;
  float *xsf = (float *)xs4;
  for (int i = threadIdx.x; i < in; i += blockDim.x) {
    const int b = i >> 4;
    xsf[ink2_nv2_slot(b, (i >> 2) & 3) * 4 + (i & 3)] = nv4_bf16_rne(ink2_stage(x, i, situW, beta, lb));
  }
  if (threadIdx.x < 16) lut[threadIdx.x] = nv4_e2m1(threadIdx.x);
  __syncthreads();

  const float es = escale ? escale[ids[slot]] : 0.f;
  while (o0 < rows) {
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.f;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int b = lane + 32 * k;
      if (b < nb) {
        float xb[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 v = xs4[ink2_nv2_slot(b, j)];
          xb[4 * j] = v.x;
          xb[4 * j + 1] = v.y;
          xb[4 * j + 2] = v.z;
          xb[4 * j + 3] = v.w;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float part = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t word = j < 4 ? pk[k][r].x : pk[k][r].y;
            const uint32_t byte = (word >> (8 * (j & 3))) & 0xffu;
            part = fmaf(lut[byte & 0x0fu], xb[2 * j], part);
            part = fmaf(lut[byte >> 4], xb[2 * j + 1], part);
          }
          sum[r] = fmaf(part, nv4_e4m3fn(sb[k][r]), sum[r]);
        }
      }
    }
    const int cur = o0;
    o0 += ostride;
    if (o0 < rows) load(o0);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v = sum[r];
      for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
      const int o = cur + r;
      if (lane == 0 && o < rows) Y[(size_t)slot * rows + o] = escale ? __fmul_rn(v, es) : v;
    }
  }
}

// Blocks per routed slot so the whole k-slot grid is about one resident wave.
static int ink2_nv2_blocks_per_slot(int rows, int k) {
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 84;
  }
  const int groups = (rows + INK2_NV2_ROWS - 1) / INK2_NV2_ROWS;
  const int needed = (groups + INK2_NV2_WARPS - 1) / INK2_NV2_WARPS;
  const int perSM = k > INK2_WIDE_SLOTS ? INK2_NV2_BLOCKS_PER_SM_WIDE : INK2_NV2_BLOCKS_PER_SM;
  // a wide grid rounds down: a block past sms * perSM waits for a second wave
  int g = k > INK2_WIDE_SLOTS ? (sms * perSM) / k : (sms * perSM + k - 1) / k;
  if (g > needed) g = needed;
  return g < 1 ? 1 : g;
}

static int g_ink2_nv2_mode = -1;

static bool ink2_nv2_enabled(void) {
  if (g_ink2_nv2_mode < 0) {
    const char *v = getenv("TRANTOR_INKLING2_NVFP4_GEMV");
    g_ink2_nv2_mode = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_nv2_mode == 1;
}

// Test hook: 1 selects the v2 kernel, 0 the reference; returns the previous mode.
extern "C" int fcuda_ink2_nvfp4_gemv_select(int mode) {
  const int prev = ink2_nv2_enabled() ? 1 : 0;
  g_ink2_nv2_mode = mode ? 1 : 0;
  return prev;
}

template <int KB, int R, bool SLAB = false>
__global__ void __launch_bounds__(INK2_NV2_WARPS * 32)
    k_ink2_expert_nvfp4_v2_paired(const uint8_t *__restrict__ Packed, const uint8_t *__restrict__ Scales,
                                  const Ink2ExpertPair *plan, const float *X, int xStride, float *Y, int rows, int in,
                                  const float *escale, int situW, double beta, double lb) {
  ink2_pdl_enter();
  const Ink2ExpertPair pr = plan[blockIdx.y];
  if (pr.eid < 0) return;
  extern __shared__ float4 xs4[];
  __shared__ float lut[16];
  const int slot0 = pr.slot0, slot1 = pr.slot1;
  const int lane = threadIdx.x & 31;
  const int nb = in >> 4;
  const size_t prow = (size_t)(in >> 1);
  const size_t ebase = (size_t)pr.eid * rows;
  int o0 = (blockIdx.x * INK2_NV2_WARPS + (threadIdx.x >> 5)) * R;
  const int ostride = gridDim.x * INK2_NV2_WARPS * R;

  uint2 pk[KB][R];
  uint32_t sb[KB][R];
  auto load = [&](int base) {
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int b = lane + 32 * k;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int localRow = base + r;
        const bool ok = b < nb && localRow < rows;
        if (SLAB) {
          const size_t slabIdx = ((size_t)pr.eid * (size_t)(rows >> 7) + (size_t)(localRow >> 7)) * (size_t)(nb >> 3) + (size_t)(b >> 3);
          pk[k][r] = ok ? __ldcs((const uint2 *)(Packed + slabIdx * (128u * 64u) + (size_t)(localRow & 127) * 64u + (size_t)(b & 7) * 8u)) : make_uint2(0u, 0u);
          sb[k][r] = ok ? (uint32_t)__ldcs(Scales + slabIdx * (128u * 8u) + (size_t)(localRow & 127) * 8u + (size_t)(b & 7)) : 0u;
        } else {
          const size_t row = ebase + (size_t)localRow;
          pk[k][r] = ok ? __ldcs((const uint2 *)(Packed + row * prow + (size_t)b * 8)) : make_uint2(0u, 0u);
          sb[k][r] = ok ? (uint32_t)__ldcs(Scales + row * (size_t)nb + b) : 0u;
        }
      }
    }
  };
  if (o0 < rows) load(o0);

  const float *x0 = X + (size_t)slot0 * xStride;
  float *xsf0 = (float *)xs4;
  for (int i = threadIdx.x; i < in; i += blockDim.x) {
    const int b = i >> 4;
    xsf0[ink2_nv2_slot(b, (i >> 2) & 3) * 4 + (i & 3)] = nv4_bf16_rne(ink2_stage(x0, i, situW, beta, lb));
  }
  float4 *xs4_1 = xs4 + (in >> 2);
  if (slot1 >= 0) {
    const float *x1 = X + (size_t)slot1 * xStride;
    float *xsf1 = (float *)xs4_1;
    for (int i = threadIdx.x; i < in; i += blockDim.x) {
      const int b = i >> 4;
      xsf1[ink2_nv2_slot(b, (i >> 2) & 3) * 4 + (i & 3)] = nv4_bf16_rne(ink2_stage(x1, i, situW, beta, lb));
    }
  }
  if (threadIdx.x < 16) lut[threadIdx.x] = nv4_e2m1(threadIdx.x);
  __syncthreads();

  const float es = escale ? escale[pr.eid] : 0.f;
  if (slot1 < 0) {
    while (o0 < rows) {
      float sum[R];
#pragma unroll
      for (int r = 0; r < R; ++r) sum[r] = 0.f;
#pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int b = lane + 32 * k;
        if (b < nb) {
          float xb[16];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float4 v = xs4[ink2_nv2_slot(b, j)];
            xb[4 * j] = v.x; xb[4 * j + 1] = v.y; xb[4 * j + 2] = v.z; xb[4 * j + 3] = v.w;
          }
#pragma unroll
          for (int r = 0; r < R; ++r) {
            float part = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const uint32_t word = j < 4 ? pk[k][r].x : pk[k][r].y;
              const uint32_t byte = (word >> (8 * (j & 3))) & 0xffu;
              part = fmaf(lut[byte & 0x0fu], xb[2 * j], part);
              part = fmaf(lut[byte >> 4], xb[2 * j + 1], part);
            }
            sum[r] = fmaf(part, nv4_e4m3fn(sb[k][r]), sum[r]);
          }
        }
      }
      const int cur = o0;
      o0 += ostride;
      if (o0 < rows) load(o0);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float v = sum[r];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
        const int o = cur + r;
        if (lane == 0 && o < rows) Y[(size_t)slot0 * rows + o] = escale ? __fmul_rn(v, es) : v;
      }
    }
    return;
  }

  while (o0 < rows) {
    float sum0[R], sum1[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum0[r] = sum1[r] = 0.f;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int b = lane + 32 * k;
      if (b < nb) {
        float xb0[16], xb1[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int sl = ink2_nv2_slot(b, j);
          const float4 v0 = xs4[sl], v1 = xs4_1[sl];
          xb0[4 * j] = v0.x; xb0[4 * j + 1] = v0.y; xb0[4 * j + 2] = v0.z; xb0[4 * j + 3] = v0.w;
          xb1[4 * j] = v1.x; xb1[4 * j + 1] = v1.y; xb1[4 * j + 2] = v1.z; xb1[4 * j + 3] = v1.w;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float part0 = 0.f, part1 = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t word = j < 4 ? pk[k][r].x : pk[k][r].y;
            const uint32_t byte = (word >> (8 * (j & 3))) & 0xffu;
            const float wlo = lut[byte & 0x0fu], whi = lut[byte >> 4];
            part0 = fmaf(wlo, xb0[2 * j], part0);
            part0 = fmaf(whi, xb0[2 * j + 1], part0);
            part1 = fmaf(wlo, xb1[2 * j], part1);
            part1 = fmaf(whi, xb1[2 * j + 1], part1);
          }
          const float sc = nv4_e4m3fn(sb[k][r]);
          sum0[r] = fmaf(part0, sc, sum0[r]);
          sum1[r] = fmaf(part1, sc, sum1[r]);
        }
      }
    }
    const int cur = o0;
    o0 += ostride;
    if (o0 < rows) load(o0);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v0 = sum0[r], v1 = sum1[r];
      for (int d = 16; d > 0; d >>= 1) {
        v0 += __shfl_down_sync(0xffffffff, v0, d);
        v1 += __shfl_down_sync(0xffffffff, v1, d);
      }
      const int o = cur + r;
      if (lane == 0 && o < rows) {
        Y[(size_t)slot0 * rows + o] = escale ? __fmul_rn(v0, es) : v0;
        Y[(size_t)slot1 * rows + o] = escale ? __fmul_rn(v1, es) : v1;
      }
    }
  }
}

// Launches the v2 kernel; returns false (nothing launched) when the shape needs the
// reference kernel.
static bool ink2_expert_nvfp4_v2(const uint8_t *W, const uint8_t *scales, const int *ids, const float *X,
                                 int xStride, float *Y, int k, int rows, int in, const float *escale, int situW,
                                 double beta, double lb) {
  const int kb = ((in >> 4) + 31) / 32;
  if (!ink2_nv2_enabled() || kb < 1 || kb > INK2_NV2_MAX_KB) return false;
  const bool slab = (rows % 128 == 0 && in % 128 == 0 && ink2p_nvfp4_is_slab(W));
  if (!slab && fcuda_hotreload_try_routed_expert_gemv(W, scales, ids, X, xStride, Y, k, rows, in, escale, situW, beta, lb)) {
    return true;
  }
  const dim3 grid(ink2_nv2_blocks_per_slot(rows, k), k);
  const size_t smem = (size_t)in * sizeof(float);
  if (smem * 2 <= 48 * 1024) {
    if (const Ink2ExpertPair *plan = ink2_ensure_pair_plan(ids, k)) {
#define INK2_NV2P_CASE(KB)                                                                                                  \
  case KB:                                                                                                                  \
    if (slab) {                                                                                                             \
      FCUDA_TS("k_ink2_expert_nvfp4_v2_paired", grid,                                                                       \
               (k_ink2_expert_nvfp4_v2_paired<KB, INK2_NV2_ROWS, true><<<grid, INK2_NV2_WARPS * 32, smem * 2, g_stream>>>(  \
                   W, scales, plan, X, xStride, Y, rows, in, escale, situW, beta, lb)));                                    \
    } else {                                                                                                                \
      FCUDA_TS("k_ink2_expert_nvfp4_v2_paired", grid,                                                                       \
               (k_ink2_expert_nvfp4_v2_paired<KB, INK2_NV2_ROWS, false><<<grid, INK2_NV2_WARPS * 32, smem * 2, g_stream>>>( \
                   W, scales, plan, X, xStride, Y, rows, in, escale, situW, beta, lb)));                                    \
    }                                                                                                                       \
    break;
      switch (kb) {
        INK2_NV2P_CASE(1) INK2_NV2P_CASE(2) INK2_NV2P_CASE(3) INK2_NV2P_CASE(4)
        INK2_NV2P_CASE(5) INK2_NV2P_CASE(6) INK2_NV2P_CASE(7) INK2_NV2P_CASE(8)
      }
#undef INK2_NV2P_CASE
      return true;
    }
  }
#define INK2_NV2_CASE(KB)                                                                                     \
  case KB:                                                                                                    \
    if (slab) {                                                                                               \
      FCUDA_TS("k_ink2_expert_nvfp4_v2", grid,                                                                \
               (k_ink2_expert_nvfp4_v2<KB, INK2_NV2_ROWS, true><<<grid, INK2_NV2_WARPS * 32, smem, g_stream>>>( \
                   W, scales, ids, X, xStride, Y, rows, in, escale, situW, beta, lb)));                       \
    } else {                                                                                                  \
      FCUDA_TS("k_ink2_expert_nvfp4_v2", grid,                                                                \
               (k_ink2_expert_nvfp4_v2<KB, INK2_NV2_ROWS, false><<<grid, INK2_NV2_WARPS * 32, smem, g_stream>>>( \
                   W, scales, ids, X, xStride, Y, rows, in, escale, situW, beta, lb)));                       \
    }                                                                                                         \
    break;
  switch (kb) {
    INK2_NV2_CASE(1)
    INK2_NV2_CASE(2)
    INK2_NV2_CASE(3)
    INK2_NV2_CASE(4)
    INK2_NV2_CASE(5)
    INK2_NV2_CASE(6)
    INK2_NV2_CASE(7)
    INK2_NV2_CASE(8)
  }
#undef INK2_NV2_CASE
  return true;
}

// IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S: k_ink2_expert_iq's per-lane term (lane l covers
// values 8l..8l+7 of each 256-value super-block, sum = fmaf(db, dot8, sum) in block
// order, same shuffle tree), so outputs are bit-identical. The reference is bound by
// converting every grid byte from a 64-bit integer (I2F.U64); here each byte converts
// exactly through 32 bits, the grid and sign tables live in shared memory, R rows
// advance together per super-block and the grid is about 6 blocks per SM.
// TRANTOR_INKLING2_IQ_GEMV=0 keeps the reference kernel.
#ifndef INK2_IQ3_ROWS
#define INK2_IQ3_ROWS 2
#endif
#ifndef INK2_IQ3_BLOCKS_PER_SM
#define INK2_IQ3_BLOCKS_PER_SM 6
#endif
#ifndef INK2_IQ3_BLOCKS_PER_SM_WIDE
#define INK2_IQ3_BLOCKS_PER_SM_WIDE 4
#endif

// Blocks per SM of the v3 IQ grids for k routed slots.
static int ink2_iq3_blocks_per_sm(int k) {
  return k > INK2_WIDE_SLOTS ? INK2_IQ3_BLOCKS_PER_SM_WIDE : INK2_IQ3_BLOCKS_PER_SM;
}

// Blocks per routed slot of the v3 IQ grids; a wide grid rounds down so no block waits
// for a second wave.
static int ink2_iq3_blocks_per_slot(int sms, int k) {
  const int total = sms * ink2_iq3_blocks_per_sm(k);
  return k > INK2_WIDE_SLOTS ? total / k : (total + k - 1) / k;
}

template <int FMT> struct Ink2IQShape {
  static constexpr int SB = FMT == INK2_IQ2XS ? 74 : FMT == INK2_IQ2S ? 82 : FMT == INK2_IQ3XXS ? 98 : FMT == INK2_IQ2XXS ? 66 : 110;
  static constexpr int GRID_BYTES = FMT == INK2_IQ2XS ? 512 * 8 : FMT == INK2_IQ2S ? 1024 * 8 : FMT == INK2_IQ3XXS ? 256 * 4
                                  : FMT == INK2_IQ2XXS ? 256 * 8 : 512 * 4;
};

template <int FMT>
static __device__ __forceinline__ const void *ink2_iq_grid_src(void) {
  if (FMT == INK2_IQ2XS) return fcuda_iq2xs_grid;
  if (FMT == INK2_IQ2S) return fcuda_iq2s_grid;
  if (FMT == INK2_IQ3XXS) return fcuda_iq3xxs_grid;
  if (FMT == INK2_IQ2XXS) return fcuda_iq2xxs_grid;
  return fcuda_iq3s_grid;
}

// fcuda_iq_dot8 with the grid byte converted through 32 bits: (float) of a 64-bit
// integer compiles to I2F.U64, the binding cost of the reference IQ kernels. Each
// byte is 0..255, so the magic-number conversion is exact and every fmaf operand,
// hence the result, is unchanged.
static __device__ __forceinline__ float ink2_iq_dot8(unsigned int lo, unsigned int hi, unsigned char signs,
                                                     const float *xs) {
  const float4 a = *(const float4 *)xs;
  const float4 b = *(const float4 *)(xs + 4);
  const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float part = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned int byte = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xffu;
    float v = __uint_as_float(0x4b000000u | byte) - 8388608.0f;
    v = (signs & (1u << j)) ? -v : v;
    part = fmaf(v, xv[j], part);
  }
  return part;
}

template <int FMT>
static __device__ __forceinline__ void ink2_iq_term_tab(const unsigned char *blk, int lane, const float *xs,
                                                        const void *gridTab, const unsigned char *ksigns, float &db,
                                                        float &dot) {
  static_assert(FMT == INK2_IQ2XS || FMT == INK2_IQ2S || FMT == INK2_IQ3XXS || FMT == INK2_IQ3S || FMT == INK2_IQ2XXS,
                "ink2_iq_term_tab has no decode for this format");
  const int ib32 = lane >> 2, l = lane & 3;
  const float d = __half2float(*(const __half *)blk);
  if (FMT == INK2_IQ2XXS) {
    // k_ink2_expert_iq<INK2_IQ2XXS>'s term (llama.cpp dequantize_block_iq2_xxs, MIT).
    const unsigned short *qs = (const unsigned short *)(blk + 2);
    const unsigned int aux1 = (unsigned int)qs[4 * ib32 + 2] | ((unsigned int)qs[4 * ib32 + 3] << 16);
    db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    const uint2 g = ((const uint2 *)gridTab)[blk[2 + 8 * ib32 + l]];
    dot = ink2_iq_dot8(g.x, g.y, ksigns[(aux1 >> (7 * l)) & 127], xs);
  } else if (FMT == INK2_IQ2XS) {
    const unsigned short qv = ((const unsigned short *)(blk + 2))[4 * ib32 + l];
    const unsigned char sc = blk[66 + ib32];
    db = d * (0.5f + (float)(l < 2 ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
    const uint2 g = ((const uint2 *)gridTab)[qv & 511];
    dot = ink2_iq_dot8(g.x, g.y, ksigns[qv >> 9], xs);
  } else if (FMT == INK2_IQ2S) {
    const unsigned int idx = blk[2 + 4 * ib32 + l] | (((unsigned int)blk[66 + ib32] << (8 - 2 * l)) & 0x300);
    const unsigned char sign = blk[34 + 4 * ib32 + l];
    const unsigned char sc = blk[74 + ib32];
    db = d * (0.5f + (float)(l < 2 ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
    const uint2 g = ((const uint2 *)gridTab)[idx];
    dot = ink2_iq_dot8(g.x, g.y, sign, xs);
  } else if (FMT == INK2_IQ3XXS) {
    const unsigned int aux32 = fcuda_iq_u32_at(blk + 66 + 4 * ib32);
    db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const unsigned char signs = ksigns[(aux32 >> (7 * l)) & 127];
    const unsigned int *g = (const unsigned int *)gridTab;
    dot = ink2_iq_dot8(g[blk[2 + 8 * ib32 + 2 * l]], g[blk[2 + 8 * ib32 + 2 * l + 1]], signs, xs);
  } else {
    const unsigned int high = blk[66 + ib32];
    const unsigned int idx1 = blk[2 + 8 * ib32 + 2 * l] | ((high << (8 - 2 * l)) & 0x100);
    const unsigned int idx2 = blk[2 + 8 * ib32 + 2 * l + 1] | ((high << (7 - 2 * l)) & 0x100);
    const unsigned char sign = blk[74 + 4 * ib32 + l];
    const unsigned int nibble = (blk[106 + ib32 / 2] >> (4 * (ib32 & 1))) & 0x0f;
    db = d * (float)(1 + 2 * (int)nibble);
    const unsigned int *g = (const unsigned int *)gridTab;
    dot = ink2_iq_dot8(g[idx1], g[idx2], sign, xs);
  }
}

template <int FMT, int R>
__global__ void __launch_bounds__(256)
    k_ink2_expert_iq_v3(const unsigned char *__restrict__ W, const unsigned char *const *Wptrs, const int *ids,
                        const float *X, int xStride, float *Y, int rows, int in, const float *escale, int situW,
                        double beta, double lb) {
  ink2_pdl_enter();
  extern __shared__ __align__(16) unsigned char ink2_iq3_sm[];
  constexpr int SB = Ink2IQShape<FMT>::SB, GBYTES = Ink2IQShape<FMT>::GRID_BYTES;
  float *xsh = (float *)ink2_iq3_sm;
  unsigned int *gsh = (unsigned int *)(ink2_iq3_sm + (size_t)in * 4);
  unsigned char *ssh = (unsigned char *)gsh + GBYTES;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slot = blockIdx.y;
  const float *xg = X + (size_t)slot * xStride;
  for (int i = threadIdx.x; i < in; i += blockDim.x) xsh[i] = ink2_stage(xg, i, situW, beta, lb);
  const unsigned int *gsrc = (const unsigned int *)ink2_iq_grid_src<FMT>();
  for (int i = threadIdx.x; i < GBYTES / 4; i += blockDim.x) gsh[i] = gsrc[i];
  if (threadIdx.x < 128) ssh[threadIdx.x] = fcuda_ksigns_iq2xs[threadIdx.x];
  __syncthreads();
  const int nsb = in / 256;
  const size_t rowBytes = (size_t)nsb * SB;
  const int eid = ids[slot];
  const unsigned char *eptr = Wptrs ? Wptrs[eid] : (W + (size_t)eid * rows * rowBytes);
  const float es = escale ? escale[eid] : 0.f;
  const float *xl = xsh + lane * 8;
  for (int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R; o0 < rows; o0 += gridDim.x * (blockDim.x >> 5) * R) {
    const unsigned char *wrow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wrow[r] = eptr + (size_t)min(o0 + r, rows - 1) * rowBytes;
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
      float db[R], dot[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        ink2_iq_term_tab<FMT>(wrow[r] + (size_t)sb * SB, lane, xl + (size_t)sb * 256, gsh, ssh, db[r], dot[r]);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) sum[r] = fmaf(db[r], dot[r], sum[r]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v = sum[r];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
      const int o = o0 + r;
      if (lane == 0 && o < rows) Y[(size_t)slot * rows + o] = escale ? __fmul_rn(v, es) : v;
    }
  }
}

static int g_ink2_iq3_mode = -1;

static bool ink2_iq3_enabled(void) {
  if (g_ink2_iq3_mode < 0) {
    const char *v = getenv("TRANTOR_INKLING2_IQ_GEMV");
    g_ink2_iq3_mode = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_iq3_mode == 1;
}

// Test hook: 1 selects the v3 IQ kernels, 0 the reference; returns the previous mode.
extern "C" int fcuda_ink2_iq_gemv_select(int mode) {
  const int prev = ink2_iq3_enabled() ? 1 : 0;
  g_ink2_iq3_mode = mode ? 1 : 0;
  return prev;
}

// Launches the v3 IQ kernel for fmt; returns false (nothing launched) for a format,
// shape or mode that keeps the reference kernel.
template <int FMT, int R>
__global__ void __launch_bounds__(256)
    k_ink2_expert_iq_v3_paired(const unsigned char *__restrict__ W, const unsigned char *const *Wptrs,
                               const Ink2ExpertPair *plan, const float *X, int xStride, float *Y, int rows, int in,
                               const float *escale, int situW, double beta, double lb) {
  ink2_pdl_enter();
  const Ink2ExpertPair pr = plan[blockIdx.y];
  if (pr.eid < 0) return;
  extern __shared__ __align__(16) unsigned char ink2_iq3_sm[];
  constexpr int SB = Ink2IQShape<FMT>::SB, GBYTES = Ink2IQShape<FMT>::GRID_BYTES;
  float *xsh0 = (float *)ink2_iq3_sm;
  float *xsh1 = xsh0 + in;
  unsigned int *gsh = (unsigned int *)(ink2_iq3_sm + (size_t)2 * in * 4);
  unsigned char *ssh = (unsigned char *)gsh + GBYTES;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slot0 = pr.slot0, slot1 = pr.slot1;
  const float *xg0 = X + (size_t)slot0 * xStride;
  for (int i = threadIdx.x; i < in; i += blockDim.x) xsh0[i] = ink2_stage(xg0, i, situW, beta, lb);
  if (slot1 >= 0) {
    const float *xg1 = X + (size_t)slot1 * xStride;
    for (int i = threadIdx.x; i < in; i += blockDim.x) xsh1[i] = ink2_stage(xg1, i, situW, beta, lb);
  }
  const unsigned int *gsrc = (const unsigned int *)ink2_iq_grid_src<FMT>();
  for (int i = threadIdx.x; i < GBYTES / 4; i += blockDim.x) gsh[i] = gsrc[i];
  if (threadIdx.x < 128) ssh[threadIdx.x] = fcuda_ksigns_iq2xs[threadIdx.x];
  __syncthreads();
  const int nsb = in / 256;
  const size_t rowBytes = (size_t)nsb * SB;
  const unsigned char *eptr = Wptrs ? Wptrs[pr.eid] : (W + (size_t)pr.eid * rows * rowBytes);
  const float es = escale ? escale[pr.eid] : 0.f;
  const float *xl0 = xsh0 + lane * 8;
  const float *xl1 = xsh1 + lane * 8;
  for (int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R; o0 < rows; o0 += gridDim.x * (blockDim.x >> 5) * R) {
    const unsigned char *wrow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wrow[r] = eptr + (size_t)min(o0 + r, rows - 1) * rowBytes;
    float sum0[R], sum1[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum0[r] = sum1[r] = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
      float db0[R], dot0[R], db1[R], dot1[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const unsigned char *blk = wrow[r] + (size_t)sb * SB;
        ink2_iq_term_tab<FMT>(blk, lane, xl0 + (size_t)sb * 256, gsh, ssh, db0[r], dot0[r]);
        if (slot1 >= 0) ink2_iq_term_tab<FMT>(blk, lane, xl1 + (size_t)sb * 256, gsh, ssh, db1[r], dot1[r]);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        sum0[r] = fmaf(db0[r], dot0[r], sum0[r]);
        if (slot1 >= 0) sum1[r] = fmaf(db1[r], dot1[r], sum1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v0 = sum0[r];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) v0 += __shfl_down_sync(0xffffffff, v0, delta);
      const int o = o0 + r;
      if (lane == 0 && o < rows) Y[(size_t)slot0 * rows + o] = escale ? __fmul_rn(v0, es) : v0;
      if (slot1 >= 0) {
        float v1 = sum1[r];
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) v1 += __shfl_down_sync(0xffffffff, v1, delta);
        if (lane == 0 && o < rows) Y[(size_t)slot1 * rows + o] = escale ? __fmul_rn(v1, es) : v1;
      }
    }
  }
}

// Promoted from proven sm_120 Slot 18 (inkling2_iq_expert_gemv):
// - Zero-barrier, zero-SMEM fast path for nsb == 1 && situW == 0
// - Computed ksigns via __popc + branchless XOR sign flip
// - Warp-shared __ldcs + __shfl_sync broadcast for d and sc
// - Overlapped sb=0 load with SMEM staging and software-pipelined 4-rows/warp loop
static __device__ __forceinline__ unsigned int ink2_iq_ksigns(unsigned int sidx) {
  return sidx | ((__popc(sidx) & 1u) << 7);
}

static __device__ __forceinline__ float ink2_iq_flip_sign(float x, unsigned int bit) {
  return __uint_as_float(__float_as_uint(x) ^ (bit << 31));
}

static __device__ __forceinline__ float ink2_iq_dot8_vec(uint2 g, unsigned int signs, float4 xa, float4 xb) {
  float part = 0.0f;
  part = fmaf(__uint_as_float(0x4b000000u | (g.x & 0xffu)) - 8388608.0f, ink2_iq_flip_sign(xa.x, signs & 1u), part);
  part = fmaf(__uint_as_float(0x4b000000u | ((g.x >> 8) & 0xffu)) - 8388608.0f, ink2_iq_flip_sign(xa.y, (signs >> 1) & 1u), part);
  part = fmaf(__uint_as_float(0x4b000000u | ((g.x >> 16) & 0xffu)) - 8388608.0f, ink2_iq_flip_sign(xa.z, (signs >> 2) & 1u), part);
  part = fmaf(__uint_as_float(0x4b000000u | (g.x >> 24)) - 8388608.0f, ink2_iq_flip_sign(xa.w, (signs >> 3) & 1u), part);
  part = fmaf(__uint_as_float(0x4b000000u | (g.y & 0xffu)) - 8388608.0f, ink2_iq_flip_sign(xb.x, (signs >> 4) & 1u), part);
  part = fmaf(__uint_as_float(0x4b000000u | ((g.y >> 8) & 0xffu)) - 8388608.0f, ink2_iq_flip_sign(xb.y, (signs >> 5) & 1u), part);
  part = fmaf(__uint_as_float(0x4b000000u | ((g.y >> 16) & 0xffu)) - 8388608.0f, ink2_iq_flip_sign(xb.z, (signs >> 6) & 1u), part);
  part = fmaf(__uint_as_float(0x4b000000u | (g.y >> 24)) - 8388608.0f, ink2_iq_flip_sign(xb.w, (signs >> 7) & 1u), part);
  return part;
}

static __device__ __forceinline__ unsigned short ink2_iq_load_u16_safe(const unsigned char *p, bool aligned2) {
  if (aligned2) return __ldcs((const unsigned short *)p);
  return (unsigned short)((unsigned int)p[0] | ((unsigned int)p[1] << 8));
}

struct Ink2IQ2XSRawSB {
  unsigned int d_in;
  unsigned int sc_in;
  unsigned short qv;
};

static __device__ __forceinline__ Ink2IQ2XSRawSB ink2_iq2xs_issue_sb(
    const unsigned char *__restrict__ blk, int lane, bool aligned2) {
  Ink2IQ2XSRawSB r;
  r.d_in = (lane == 0) ? (unsigned int)ink2_iq_load_u16_safe(blk, aligned2) : 0u;
  r.sc_in = (lane < 8) ? (unsigned int)__ldcs(blk + 66 + lane) : 0u;
  r.qv = ink2_iq_load_u16_safe(blk + 2 + (lane << 1), aligned2);
  return r;
}

static __device__ __forceinline__ float ink2_iq2xs_eval_sb(
    const Ink2IQ2XSRawSB &p, int ib32, int hi_nib,
    const uint2 *__restrict__ gtab, float4 xa, float4 xb, float sum) {
  const unsigned short d_bits = (unsigned short)__shfl_sync(0xffffffffu, p.d_in, 0);
  const unsigned int sc = __shfl_sync(0xffffffffu, p.sc_in, ib32);
  const float d = __half2float(__ushort_as_half(d_bits));
  const float db = d * (0.5f + (float)(hi_nib ? (sc >> 4) : (sc & 0x0fu))) * 0.25f;
  return fmaf(db, ink2_iq_dot8_vec(gtab[p.qv & 511u], ink2_iq_ksigns(p.qv >> 9), xa, xb), sum);
}

__global__ void __launch_bounds__(256)
    k_ink2_expert_iq2xs_fast(const unsigned char *__restrict__ W, const unsigned char *const *Wptrs, const int *ids,
                             const float *X, int xStride, float *Y, int rows, int in, const float *escale, int situW,
                             double beta, double lb) {
  ink2_pdl_enter();
  const int bdim = (int)blockDim.x;
  const int warps = bdim >= 32 ? (bdim >> 5) : 1;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int slot = (int)blockIdx.y;
  const int nsb = in >> 8;
  const int ib32 = lane >> 2;
  const int hi_nib = (lane & 2) != 0;
  const size_t rowBytes = (size_t)nsb * 74u;
  const float *xg = X + (size_t)slot * (size_t)xStride;
  const int eid = ids[slot];
  const unsigned char *eptr = Wptrs ? Wptrs[eid] : (W + (size_t)eid * (size_t)rows * rowBytes);
  const bool aligned2 = (((uintptr_t)eptr & 1u) == 0u);

  // Zero-barrier, zero-SMEM fast path for nsb == 1 && situW == 0.
  if (nsb == 1 && situW == 0) {
    const int o = (int)blockIdx.x * warps + warp;
    if (o >= rows || warp >= warps) return;
    const unsigned char *blk = eptr + (size_t)o * 74u;
    const Ink2IQ2XSRawSB p = ink2_iq2xs_issue_sb(blk, lane, aligned2);
    const float *xp = xg + (lane << 3);
    float4 xa, xb;
    if ((((uintptr_t)xp) & 15u) == 0u) {
      xa = __ldg((const float4 *)xp);
      xb = __ldg((const float4 *)(xp + 4));
    } else {
      xa = make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
      xb = make_float4(__ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7));
    }
    const unsigned short d_bits = (unsigned short)__shfl_sync(0xffffffffu, p.d_in, 0);
    const unsigned int sc = __shfl_sync(0xffffffffu, p.sc_in, ib32);
    const float d = __half2float(__ushort_as_half(d_bits));
    const float db = d * (0.5f + (float)(hi_nib ? (sc >> 4) : (sc & 0x0fu))) * 0.25f;
    const uint2 g = __ldg(((const uint2 *)fcuda_iq2xs_grid) + (p.qv & 511u));
    float sum = db * ink2_iq_dot8_vec(g, ink2_iq_ksigns(p.qv >> 9), xa, xb);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, delta);
    }
    if (lane == 0) {
      const float es = escale ? escale[eid] : 0.0f;
      Y[(size_t)slot * (size_t)rows + (size_t)o] = escale ? __fmul_rn(sum, es) : sum;
    }
    return;
  }

  // Multi-superblock path: up to 4 rows/warp, overlapping sb=0 loads with SMEM staging.
  const int rpw = (rows >= (warps << 2)) ? 4 : ((rows >= (warps << 1)) ? 2 : 1);
  const int block_row0 = (int)blockIdx.x * warps * rpw;
  if (block_row0 >= rows) return;

  const int o0 = block_row0 + warp * rpw;
  const bool w_ok = (warp < warps) && (o0 < rows);
  const int rcnt = w_ok ? (((rows - o0) < rpw) ? (rows - o0) : rpw) : 0;

  const unsigned char *wptr[4];
  Ink2IQ2XSRawSB cur[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    wptr[r] = (r < rcnt) ? (eptr + (size_t)(o0 + r) * rowBytes) : eptr;
    if (nsb > 0 && r < rcnt) {
      cur[r] = ink2_iq2xs_issue_sb(wptr[r], lane, aligned2);
    }
  }

  extern __shared__ __align__(16) unsigned char ink2_iq2xs_sm[];
  float *xsh = (float *)ink2_iq2xs_sm;
  uint2 *gsh = (uint2 *)(ink2_iq2xs_sm + (size_t)in * sizeof(float));

  for (int i = tid; i < in; i += bdim) {
    xsh[i] = ink2_stage(xg, i, situW, beta, lb);
  }
  const uint2 *gsrc = (const uint2 *)fcuda_iq2xs_grid;
  for (int i = tid; i < 512; i += bdim) {
    gsh[i] = __ldg(gsrc + i);
  }
  __syncthreads();

  if (!w_ok) return;

  const float *xl = xsh + (lane << 3);
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int sb = 0; sb < nsb; ++sb) {
    Ink2IQ2XSRawSB nxt[4];
    if (sb + 1 < nsb) {
      const size_t noff = (size_t)(sb + 1) * 74u;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r < rcnt) nxt[r] = ink2_iq2xs_issue_sb(wptr[r] + noff, lane, aligned2);
      }
    }

    const float *xs = xl + (size_t)sb * 256u;
    const float4 xa = *(const float4 *)xs;
    const float4 xb = *(const float4 *)(xs + 4);

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rcnt) {
        sum[r] = ink2_iq2xs_eval_sb(cur[r], ib32, hi_nib, gsh, xa, xb, sum[r]);
      }
    }

    if (sb + 1 < nsb) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r < rcnt) cur[r] = nxt[r];
      }
    }
  }

  const float es = escale ? escale[eid] : 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (r < rcnt) {
      float v = sum[r];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, delta);
      }
      if (lane == 0) {
        Y[(size_t)slot * (size_t)rows + (size_t)(o0 + r)] = escale ? __fmul_rn(v, es) : v;
      }
    }
  }
}

static bool ink2_expert_iq_v3(int fmt, const uint8_t *W, const unsigned char *const *Wptrs, const int *ids,
                              const float *X, int xStride, float *Y, int k, int rows, int in, const float *escale,
                              int situW, double beta, double lb) {
  if ((in & 255) != 0 || in <= 0) return false;
  if (!Wptrs && fcuda_hotreload_try_inkling2_iq_expert_gemv(fmt, W, ids, X, xStride, Y, k, rows, in, escale, situW, beta, lb)) {
    return true;
  }
  if (!ink2_iq3_enabled()) return false;
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 84;
  }
  const int needed = ((rows + INK2_IQ3_ROWS - 1) / INK2_IQ3_ROWS + 7) / 8;
  int g = ink2_iq3_blocks_per_slot(sms, k);
  if (g > needed) g = needed;
  const dim3 grid(g < 1 ? 1 : g, k);
  if (fmt == INK2_IQ2XS) {
    const size_t smem2 = (size_t)2 * in * 4 + Ink2IQShape<INK2_IQ2XS>::GRID_BYTES + 128;
    if (smem2 <= 48 * 1024) {
      if (const Ink2ExpertPair *plan = ink2_ensure_pair_plan(ids, k)) {
        FCUDA_TS("k_ink2_expert_iq_v3_paired", grid,
                 k_ink2_expert_iq_v3_paired<INK2_IQ2XS, INK2_IQ3_ROWS><<<grid, 256, smem2, g_stream>>>(
                     W, Wptrs, plan, X, xStride, Y, rows, in, escale, situW, beta, lb));
        return true;
      }
    }
    if (in == 256 && situW == 0) {
      const unsigned int gx = (unsigned int)((rows + 7) / 8);
      const dim3 fgrid(gx < 1u ? 1u : gx, (unsigned int)k);
      FCUDA_TS("k_ink2_expert_iq2xs_fast", fgrid,
               k_ink2_expert_iq2xs_fast<<<fgrid, 256, 0, g_stream>>>(
                   W, Wptrs, ids, X, xStride, Y, rows, in, escale, situW, beta, lb));
      return true;
    }
    const size_t fsmem = (size_t)in * sizeof(float) + 512u * sizeof(uint2);
    if (fsmem <= 48 * 1024) {
      const int rpw = (rows >= 32) ? 4 : ((rows >= 16) ? 2 : 1);
      const unsigned int gx = (unsigned int)((rows + 8 * rpw - 1) / (8 * rpw));
      const dim3 fgrid(gx < 1u ? 1u : gx, (unsigned int)k);
      FCUDA_TS("k_ink2_expert_iq2xs_fast", fgrid,
               k_ink2_expert_iq2xs_fast<<<fgrid, 256, fsmem, g_stream>>>(
                   W, Wptrs, ids, X, xStride, Y, rows, in, escale, situW, beta, lb));
      return true;
    }
  }
#define INK2_IQ3_CASE(F)                                                                                          \
  case F: {                                                                                                       \
    const size_t smem2 = (size_t)2 * in * 4 + Ink2IQShape<F>::GRID_BYTES + 128;                                   \
    if (smem2 <= 48 * 1024) {                                                                                     \
      if (const Ink2ExpertPair *plan = ink2_ensure_pair_plan(ids, k)) {                                           \
        FCUDA_TS("k_ink2_expert_iq_v3_paired", grid,                                                              \
                 k_ink2_expert_iq_v3_paired<F, INK2_IQ3_ROWS><<<grid, 256, smem2, g_stream>>>(                    \
                     W, Wptrs, plan, X, xStride, Y, rows, in, escale, situW, beta, lb));                          \
        return true;                                                                                              \
      }                                                                                                           \
    }                                                                                                             \
    const size_t smem = (size_t)in * 4 + Ink2IQShape<F>::GRID_BYTES + 128;                                        \
    if (smem > 48 * 1024) return false;                                                                           \
    FCUDA_TS("k_ink2_expert_iq_v3", grid,                                                                         \
             k_ink2_expert_iq_v3<F, INK2_IQ3_ROWS><<<grid, 256, smem, g_stream>>>(                                \
                 W, Wptrs, ids, X, xStride, Y, rows, in, escale, situW, beta, lb));                               \
    return true;                                                                                                  \
  }
  switch (fmt) {
    INK2_IQ3_CASE(INK2_IQ2XS)
    INK2_IQ3_CASE(INK2_IQ2S)
    INK2_IQ3_CASE(INK2_IQ3XXS)
    INK2_IQ3_CASE(INK2_IQ3S)
    INK2_IQ3_CASE(INK2_IQ2XXS)
  }
#undef INK2_IQ3_CASE
  return false;
}

// IQ4_NL: k_ink2_expert_iq's per-lane term and block order (bit-identical), with the
// codebook staged once as floats instead of an int->float conversion per weight, the
// 4 code bytes read as two 16-bit words, R rows advancing together per super-block
// and the IQ grid sizing above. Shares TRANTOR_INKLING2_IQ_GEMV with the IQ2/IQ3 kernels.
template <int R>
__global__ void __launch_bounds__(256)
    k_ink2_expert_iq4nl_v3(const unsigned char *__restrict__ W, const int *ids, const float *X, int xStride,
                           float *Y, int rows, int in, const float *escale, int situW, double beta, double lb) {
  ink2_pdl_enter();
  extern __shared__ __align__(16) float ink2_kq_sm[];
  __shared__ float kv[16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slot = blockIdx.y;
  const float *xg = X + (size_t)slot * xStride;
  for (int i = threadIdx.x; i < in; i += blockDim.x) ink2_kq_sm[i] = ink2_stage(xg, i, situW, beta, lb);
  if (threadIdx.x < 16) kv[threadIdx.x] = (float)fcuda_kvalues_iq4nl[threadIdx.x];
  __syncthreads();
  const int nsb = in / 256;
  const size_t rowBytes = (size_t)nsb * 144;
  const size_t ebase = (size_t)ids[slot] * rows;
  const float es = escale ? escale[ids[slot]] : 0.f;
  const int ib = lane >> 2, il = lane & 3;
  for (int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R; o0 < rows; o0 += gridDim.x * (blockDim.x >> 5) * R) {
    const unsigned char *wrow[R];
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      wrow[r] = W + (ebase + (size_t)min(o0 + r, rows - 1)) * rowBytes;
      sum[r] = 0.f;
    }
    for (int sb = 0; sb < nsb; ++sb) {
      const float *xs = ink2_kq_sm + (size_t)sb * 256 + 32 * ib + 4 * il;
      const float4 lo = *(const float4 *)xs;
      const float4 hi = *(const float4 *)(xs + 16);
      const float xl[4] = {lo.x, lo.y, lo.z, lo.w};
      const float xh[4] = {hi.x, hi.y, hi.z, hi.w};
      float d[R], part[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const unsigned char *b = wrow[r] + (size_t)sb * 144 + 18 * ib;
        const unsigned short *q2 = (const unsigned short *)(b + 2 + 4 * il);
        const unsigned int q = (unsigned int)q2[0] | ((unsigned int)q2[1] << 16);
        d[r] = __half2float(*(const __half *)b);
        part[r] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const unsigned int byte = (q >> (8 * j)) & 0xffu;
          part[r] = fmaf(kv[byte & 0xf], xl[j], part[r]);
          part[r] = fmaf(kv[byte >> 4], xh[j], part[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) sum[r] = fmaf(d[r], part[r], sum[r]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v = sum[r];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
      const int o = o0 + r;
      if (lane == 0 && o < rows) Y[(size_t)slot * rows + o] = escale ? __fmul_rn(v, es) : v;
    }
  }
}

// Launches the IQ4_NL v3 kernel; returns false (nothing launched) for a shape or mode
// that keeps the reference kernel.
static bool ink2_expert_iq4nl_v3(const uint8_t *W, const int *ids, const float *X, int xStride, float *Y, int k,
                                 int rows, int in, const float *escale, int situW, double beta, double lb) {
  if (!ink2_iq3_enabled() || (in & 255) != 0 || in <= 0 || (size_t)in * 4 > 48 * 1024) return false;
  int sms = 0, dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 84;
  const int needed = ((rows + INK2_IQ3_ROWS - 1) / INK2_IQ3_ROWS + 7) / 8;
  int g = ink2_iq3_blocks_per_slot(sms, k);
  if (g > needed) g = needed;
  const dim3 grid(g < 1 ? 1 : g, k);
  FCUDA_TS("k_ink2_expert_iq4nl_v3", grid, k_ink2_expert_iq4nl_v3<INK2_IQ3_ROWS><<<grid, 256, (size_t)in * 4, g_stream>>>(
                                               W, ids, X, xStride, Y, rows, in, escale, situW, beta, lb));
  return true;
}

// Q4_K / Q5_K / Q6_K bandwidth-shaped multi-row expert GEMV (plus paired verify
// deduplication for k > 8). Keeps k_ink2_expert_iq's FP32 activation arithmetic
// (< 1e-6 diff, exact greedy parity) while:
//   - sizing the grid to ~6 blocks/SM (4 wide) with a grid-stride row loop so x
//     is staged once per block instead of once per 32 rows;
//   - advancing R rows simultaneously per super-block so shared-memory x loads
//     and Q4_K/Q5_K x-block sums are shared across all R rows;
//   - factoring d*dot - m*xsum and unpacking scales with 16-bit loads;
//   - deduplicating repeated expert IDs across verify tokens (k > 8) via
//     ink2_ensure_pair_plan so each unique expert's weights are streamed once
//     for up to two slots.
// TRANTOR_INKLING2_KQUANT_GEMV=0 keeps the reference k_ink2_expert_iq kernel.
#ifndef INK2_KQ2_ROWS
#define INK2_KQ2_ROWS 2
#endif

static int g_ink2_kq2_mode = -1;

static bool ink2_kq2_enabled(void) {
  if (g_ink2_kq2_mode < 0) {
    const char *v = getenv("TRANTOR_INKLING2_KQUANT_GEMV");
    g_ink2_kq2_mode = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_kq2_mode == 1;
}

static __device__ __forceinline__ uint32_t ink2_kq_load_u32(const unsigned char *p) {
  if ((((uintptr_t)p & 3u) == 0u)) return __ldcs(reinterpret_cast<const uint32_t *>(p));
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static __device__ __forceinline__ uint32_t ink2_kq_load_u32_b2(const unsigned char *p) {
  if ((((uintptr_t)p & 1u) == 0u)) {
    return (uint32_t)__ldcs(reinterpret_cast<const uint16_t *>(p)) |
           ((uint32_t)__ldcs(reinterpret_cast<const uint16_t *>(p + 2)) << 16);
  }
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static __device__ __forceinline__ void ink2_kq_scales_k4(const unsigned char *scales, int j,
                                                         unsigned char &sc0, unsigned char &mn0,
                                                         unsigned char &sc1, unsigned char &mn1) {
  if ((((uintptr_t)scales & 1u) == 0u)) {
    const uint16_t *sc16 = reinterpret_cast<const uint16_t *>(scales);
    uint16_t aux0, aux1;
    if (j < 2) {
      aux0 = __ldcs(sc16 + j) & 0x3f3fu;
      aux1 = __ldcs(sc16 + j + 2) & 0x3f3fu;
    } else {
      const uint16_t hi = __ldcs(sc16 + j + 2);
      aux0 = ((hi >> 0) & 0x0f0fu) | ((__ldcs(sc16 + j - 2) & 0xc0c0u) >> 2);
      aux1 = ((hi >> 4) & 0x0f0fu) | ((__ldcs(sc16 + j) & 0xc0c0u) >> 2);
    }
    sc0 = (unsigned char)(aux0 & 0xffu);
    sc1 = (unsigned char)(aux0 >> 8);
    mn0 = (unsigned char)(aux1 & 0xffu);
    mn1 = (unsigned char)(aux1 >> 8);
  } else {
    getScaleMinK4_dev(2 * j, scales, &sc0, &mn0);
    getScaleMinK4_dev(2 * j + 1, scales, &sc1, &mn1);
  }
}

template <int FMT, int R>
static __device__ __forceinline__ void ink2_kq_step_1(const unsigned char *const wrow[R], int sb, int lane,
                                                      const float *xsh, float sum[R]) {
  static_assert(FMT == INK2_Q4K || FMT == INK2_Q5K || FMT == INK2_Q6K, "unsupported kquant format");
  if (FMT == INK2_Q4K) {
    const int j = lane >> 3, l0 = (lane & 7) * 4;
    const float *xb = xsh + (size_t)sb * 256 + 64 * j + l0;
    const float4 lo = *(const float4 *)xb;
    const float4 hi = *(const float4 *)(xb + 32);
    const float xl[4] = {lo.x, lo.y, lo.z, lo.w};
    const float xh[4] = {hi.x, hi.y, hi.z, hi.w};
    const float xsum_lo = (xl[0] + xl[1]) + (xl[2] + xl[3]);
    const float xsum_hi = (xh[0] + xh[1]) + (xh[2] + xh[3]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const unsigned char *blk = wrow[r] + (size_t)sb * 144;
      const float d = __half2float(*(const __half *)blk);
      const float dm = __half2float(*(const __half *)(blk + 2));
      unsigned char sc0, mn0, sc1, mn1;
      ink2_kq_scales_k4(blk + 4, j, sc0, mn0, sc1, mn1);
      const uint32_t qw = ink2_kq_load_u32(blk + 16 + 32 * j + l0);
      float dot_lo = 0.f, dot_hi = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t qb = (qw >> (8 * t)) & 0xffu;
        dot_lo = fmaf((float)(qb & 0x0fu), xl[t], dot_lo);
        dot_hi = fmaf((float)(qb >> 4), xh[t], dot_hi);
      }
      sum[r] = fmaf(d * (float)sc0, dot_lo, fmaf(-(dm * (float)mn0), xsum_lo, sum[r]));
      sum[r] = fmaf(d * (float)sc1, dot_hi, fmaf(-(dm * (float)mn1), xsum_hi, sum[r]));
    }
  } else if (FMT == INK2_Q5K) {
    const int j = lane >> 3, l0 = (lane & 7) * 4;
    const unsigned char u1 = (unsigned char)(1u << (2 * j));
    const unsigned char u2 = (unsigned char)(1u << (2 * j + 1));
    const float *xb = xsh + (size_t)sb * 256 + 64 * j + l0;
    const float4 lo = *(const float4 *)xb;
    const float4 hi = *(const float4 *)(xb + 32);
    const float xl[4] = {lo.x, lo.y, lo.z, lo.w};
    const float xh[4] = {hi.x, hi.y, hi.z, hi.w};
    const float xsum_lo = (xl[0] + xl[1]) + (xl[2] + xl[3]);
    const float xsum_hi = (xh[0] + xh[1]) + (xh[2] + xh[3]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const unsigned char *blk = wrow[r] + (size_t)sb * 176;
      const float d = __half2float(*(const __half *)blk);
      const float dm = __half2float(*(const __half *)(blk + 2));
      unsigned char sc0, mn0, sc1, mn1;
      ink2_kq_scales_k4(blk + 4, j, sc0, mn0, sc1, mn1);
      const uint32_t qhw = ink2_kq_load_u32(blk + 16 + l0);
      const uint32_t qlw = ink2_kq_load_u32(blk + 48 + 32 * j + l0);
      float dot_lo = 0.f, dot_hi = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t qlb = (qlw >> (8 * t)) & 0xffu;
        const uint32_t qhb = (qhw >> (8 * t)) & 0xffu;
        const int qlo = (int)(qlb & 0x0fu) + ((qhb & u1) ? 16 : 0);
        const int qhi = (int)(qlb >> 4) + ((qhb & u2) ? 16 : 0);
        dot_lo = fmaf((float)qlo, xl[t], dot_lo);
        dot_hi = fmaf((float)qhi, xh[t], dot_hi);
      }
      sum[r] = fmaf(d * (float)sc0, dot_lo, fmaf(-(dm * (float)mn0), xsum_lo, sum[r]));
      sum[r] = fmaf(d * (float)sc1, dot_hi, fmaf(-(dm * (float)mn1), xsum_hi, sum[r]));
    }
  } else {
    const int h = lane >> 4, p = (lane >> 3) & 1, il = lane & 7, l0 = 4 * il, is = il >> 2;
    const int sh0 = 2 * p, sh1 = 4 + 2 * p;
    const float *xb = xsh + (size_t)sb * 256 + 128 * h + 32 * p + l0;
    const float4 lo = *(const float4 *)xb;
    const float4 hi = *(const float4 *)(xb + 64);
    const float xl[4] = {lo.x, lo.y, lo.z, lo.w};
    const float xh[4] = {hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const unsigned char *blk = wrow[r] + (size_t)sb * 210;
      const uint32_t qlw = ink2_kq_load_u32_b2(blk + 64 * h + 32 * p + l0);
      const uint32_t qhw = ink2_kq_load_u32_b2(blk + 128 + 32 * h + l0);
      const signed char *sc = (const signed char *)(blk + 192 + 8 * h);
      const float d = __half2float(*(const __half *)(blk + 208));
      const float s0 = d * (float)sc[is + 2 * p];
      const float s1 = d * (float)sc[is + 4 + 2 * p];
      float p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t qlb = (qlw >> (8 * t)) & 0xffu;
        const uint32_t qhb = (qhw >> (8 * t)) & 0xffu;
        const int qlo = (int)((qlb & 0x0fu) | (((qhb >> sh0) & 3u) << 4)) - 32;
        const int qhi = (int)((qlb >> 4) | (((qhb >> sh1) & 3u) << 4)) - 32;
        p0 = fmaf((float)qlo, xl[t], p0);
        p1 = fmaf((float)qhi, xh[t], p1);
      }
      sum[r] = fmaf(s0, p0, sum[r]);
      sum[r] = fmaf(s1, p1, sum[r]);
    }
  }
}

template <int FMT, int R>
static __device__ __forceinline__ void ink2_kq_step_2(const unsigned char *const wrow[R], int sb, int lane,
                                                      const float *xsh0, const float *xsh1,
                                                      float sum0[R], float sum1[R]) {
  static_assert(FMT == INK2_Q4K || FMT == INK2_Q5K || FMT == INK2_Q6K, "unsupported kquant format");
  if (FMT == INK2_Q4K) {
    const int j = lane >> 3, l0 = (lane & 7) * 4;
    const size_t xoff = (size_t)sb * 256 + 64 * j + l0;
    const float4 lo0 = *(const float4 *)(xsh0 + xoff), hi0 = *(const float4 *)(xsh0 + xoff + 32);
    const float4 lo1 = *(const float4 *)(xsh1 + xoff), hi1 = *(const float4 *)(xsh1 + xoff + 32);
    const float xl0[4] = {lo0.x, lo0.y, lo0.z, lo0.w}, xh0[4] = {hi0.x, hi0.y, hi0.z, hi0.w};
    const float xl1[4] = {lo1.x, lo1.y, lo1.z, lo1.w}, xh1[4] = {hi1.x, hi1.y, hi1.z, hi1.w};
    const float xsum_lo0 = (xl0[0] + xl0[1]) + (xl0[2] + xl0[3]);
    const float xsum_hi0 = (xh0[0] + xh0[1]) + (xh0[2] + xh0[3]);
    const float xsum_lo1 = (xl1[0] + xl1[1]) + (xl1[2] + xl1[3]);
    const float xsum_hi1 = (xh1[0] + xh1[1]) + (xh1[2] + xh1[3]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const unsigned char *blk = wrow[r] + (size_t)sb * 144;
      const float d = __half2float(*(const __half *)blk);
      const float dm = __half2float(*(const __half *)(blk + 2));
      unsigned char sc0, mn0, sc1, mn1;
      ink2_kq_scales_k4(blk + 4, j, sc0, mn0, sc1, mn1);
      const float d1 = d * (float)sc0, m1 = dm * (float)mn0;
      const float d2 = d * (float)sc1, m2 = dm * (float)mn1;
      const uint32_t qw = ink2_kq_load_u32(blk + 16 + 32 * j + l0);
      float dot_lo0 = 0.f, dot_hi0 = 0.f, dot_lo1 = 0.f, dot_hi1 = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t qb = (qw >> (8 * t)) & 0xffu;
        const float qlo = (float)(qb & 0x0fu);
        const float qhi = (float)(qb >> 4);
        dot_lo0 = fmaf(qlo, xl0[t], dot_lo0);
        dot_hi0 = fmaf(qhi, xh0[t], dot_hi0);
        dot_lo1 = fmaf(qlo, xl1[t], dot_lo1);
        dot_hi1 = fmaf(qhi, xh1[t], dot_hi1);
      }
      sum0[r] = fmaf(d1, dot_lo0, fmaf(-m1, xsum_lo0, sum0[r]));
      sum0[r] = fmaf(d2, dot_hi0, fmaf(-m2, xsum_hi0, sum0[r]));
      sum1[r] = fmaf(d1, dot_lo1, fmaf(-m1, xsum_lo1, sum1[r]));
      sum1[r] = fmaf(d2, dot_hi1, fmaf(-m2, xsum_hi1, sum1[r]));
    }
  } else if (FMT == INK2_Q5K) {
    const int j = lane >> 3, l0 = (lane & 7) * 4;
    const unsigned char u1 = (unsigned char)(1u << (2 * j));
    const unsigned char u2 = (unsigned char)(1u << (2 * j + 1));
    const size_t xoff = (size_t)sb * 256 + 64 * j + l0;
    const float4 lo0 = *(const float4 *)(xsh0 + xoff), hi0 = *(const float4 *)(xsh0 + xoff + 32);
    const float4 lo1 = *(const float4 *)(xsh1 + xoff), hi1 = *(const float4 *)(xsh1 + xoff + 32);
    const float xl0[4] = {lo0.x, lo0.y, lo0.z, lo0.w}, xh0[4] = {hi0.x, hi0.y, hi0.z, hi0.w};
    const float xl1[4] = {lo1.x, lo1.y, lo1.z, lo1.w}, xh1[4] = {hi1.x, hi1.y, hi1.z, hi1.w};
    const float xsum_lo0 = (xl0[0] + xl0[1]) + (xl0[2] + xl0[3]);
    const float xsum_hi0 = (xh0[0] + xh0[1]) + (xh0[2] + xh0[3]);
    const float xsum_lo1 = (xl1[0] + xl1[1]) + (xl1[2] + xl1[3]);
    const float xsum_hi1 = (xh1[0] + xh1[1]) + (xh1[2] + xh1[3]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const unsigned char *blk = wrow[r] + (size_t)sb * 176;
      const float d = __half2float(*(const __half *)blk);
      const float dm = __half2float(*(const __half *)(blk + 2));
      unsigned char sc0, mn0, sc1, mn1;
      ink2_kq_scales_k4(blk + 4, j, sc0, mn0, sc1, mn1);
      const float d1 = d * (float)sc0, m1 = dm * (float)mn0;
      const float d2 = d * (float)sc1, m2 = dm * (float)mn1;
      const uint32_t qhw = ink2_kq_load_u32(blk + 16 + l0);
      const uint32_t qlw = ink2_kq_load_u32(blk + 48 + 32 * j + l0);
      float dot_lo0 = 0.f, dot_hi0 = 0.f, dot_lo1 = 0.f, dot_hi1 = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t qlb = (qlw >> (8 * t)) & 0xffu;
        const uint32_t qhb = (qhw >> (8 * t)) & 0xffu;
        const float qlo = (float)((int)(qlb & 0x0fu) + ((qhb & u1) ? 16 : 0));
        const float qhi = (float)((int)(qlb >> 4) + ((qhb & u2) ? 16 : 0));
        dot_lo0 = fmaf(qlo, xl0[t], dot_lo0);
        dot_hi0 = fmaf(qhi, xh0[t], dot_hi0);
        dot_lo1 = fmaf(qlo, xl1[t], dot_lo1);
        dot_hi1 = fmaf(qhi, xh1[t], dot_hi1);
      }
      sum0[r] = fmaf(d1, dot_lo0, fmaf(-m1, xsum_lo0, sum0[r]));
      sum0[r] = fmaf(d2, dot_hi0, fmaf(-m2, xsum_hi0, sum0[r]));
      sum1[r] = fmaf(d1, dot_lo1, fmaf(-m1, xsum_lo1, sum1[r]));
      sum1[r] = fmaf(d2, dot_hi1, fmaf(-m2, xsum_hi1, sum1[r]));
    }
  } else {
    const int h = lane >> 4, p = (lane >> 3) & 1, il = lane & 7, l0 = 4 * il, is = il >> 2;
    const int sh0 = 2 * p, sh1 = 4 + 2 * p;
    const size_t xoff = (size_t)sb * 256 + 128 * h + 32 * p + l0;
    const float4 lo0 = *(const float4 *)(xsh0 + xoff), hi0 = *(const float4 *)(xsh0 + xoff + 64);
    const float4 lo1 = *(const float4 *)(xsh1 + xoff), hi1 = *(const float4 *)(xsh1 + xoff + 64);
    const float xl0[4] = {lo0.x, lo0.y, lo0.z, lo0.w}, xh0[4] = {hi0.x, hi0.y, hi0.z, hi0.w};
    const float xl1[4] = {lo1.x, lo1.y, lo1.z, lo1.w}, xh1[4] = {hi1.x, hi1.y, hi1.z, hi1.w};
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const unsigned char *blk = wrow[r] + (size_t)sb * 210;
      const uint32_t qlw = ink2_kq_load_u32_b2(blk + 64 * h + 32 * p + l0);
      const uint32_t qhw = ink2_kq_load_u32_b2(blk + 128 + 32 * h + l0);
      const signed char *sc = (const signed char *)(blk + 192 + 8 * h);
      const float d = __half2float(*(const __half *)(blk + 208));
      const float s0 = d * (float)sc[is + 2 * p];
      const float s1 = d * (float)sc[is + 4 + 2 * p];
      float p00 = 0.f, p10 = 0.f, p01 = 0.f, p11 = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t qlb = (qlw >> (8 * t)) & 0xffu;
        const uint32_t qhb = (qhw >> (8 * t)) & 0xffu;
        const float qlo = (float)((int)((qlb & 0x0fu) | (((qhb >> sh0) & 3u) << 4)) - 32);
        const float qhi = (float)((int)((qlb >> 4) | (((qhb >> sh1) & 3u) << 4)) - 32);
        p00 = fmaf(qlo, xl0[t], p00);
        p10 = fmaf(qhi, xh0[t], p10);
        p01 = fmaf(qlo, xl1[t], p01);
        p11 = fmaf(qhi, xh1[t], p11);
      }
      sum0[r] = fmaf(s0, p00, sum0[r]);
      sum0[r] = fmaf(s1, p10, sum0[r]);
      sum1[r] = fmaf(s0, p01, sum1[r]);
      sum1[r] = fmaf(s1, p11, sum1[r]);
    }
  }
}

template <int FMT, int R>
__global__ void __launch_bounds__(256)
    k_ink2_expert_kquant_v2(const unsigned char *__restrict__ W, const unsigned char *const *Wptrs,
                            const int *ids, const float *X, int xStride, float *Y, int rows, int in,
                            const float *escale, int situW, double beta, double lb) {
  ink2_pdl_enter();
  extern __shared__ __align__(16) float ink2_kq2_sm[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slot = blockIdx.y;
  const float *xg = X + (size_t)slot * xStride;
  for (int i = threadIdx.x; i < in; i += blockDim.x) ink2_kq2_sm[i] = ink2_stage(xg, i, situW, beta, lb);
  __syncthreads();
  const int nsb = in / 256;
  constexpr int SB = Ink2ExpertSB<FMT>::SB;
  const size_t rowBytes = (size_t)nsb * SB;
  const int eid = ids[slot];
  const unsigned char *eptr = Wptrs ? Wptrs[eid] : (W + (size_t)eid * rows * rowBytes);
  const float es = escale ? escale[eid] : 0.f;
  for (int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R; o0 < rows; o0 += gridDim.x * (blockDim.x >> 5) * R) {
    const unsigned char *wrow[R];
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      wrow[r] = eptr + (size_t)min(o0 + r, rows - 1) * rowBytes;
      sum[r] = 0.f;
    }
    for (int sb = 0; sb < nsb; ++sb) ink2_kq_step_1<FMT, R>(wrow, sb, lane, ink2_kq2_sm, sum);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v = sum[r];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
      const int o = o0 + r;
      if (lane == 0 && o < rows) Y[(size_t)slot * rows + o] = escale ? __fmul_rn(v, es) : v;
    }
  }
}

template <int FMT, int R>
__global__ void __launch_bounds__(256)
    k_ink2_expert_kquant_v2_paired(const unsigned char *__restrict__ W, const unsigned char *const *Wptrs,
                                   const Ink2ExpertPair *plan, const float *X, int xStride, float *Y,
                                   int rows, int in, const float *escale, int situW, double beta, double lb) {
  ink2_pdl_enter();
  const Ink2ExpertPair pr = plan[blockIdx.y];
  if (pr.eid < 0) return;
  extern __shared__ __align__(16) float ink2_kq2p_sm[];
  float *xsh0 = ink2_kq2p_sm;
  float *xsh1 = ink2_kq2p_sm + in;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slot0 = pr.slot0, slot1 = pr.slot1;
  const float *xg0 = X + (size_t)slot0 * xStride;
  for (int i = threadIdx.x; i < in; i += blockDim.x) xsh0[i] = ink2_stage(xg0, i, situW, beta, lb);
  if (slot1 >= 0) {
    const float *xg1 = X + (size_t)slot1 * xStride;
    for (int i = threadIdx.x; i < in; i += blockDim.x) xsh1[i] = ink2_stage(xg1, i, situW, beta, lb);
  }
  __syncthreads();
  const int nsb = in / 256;
  constexpr int SB = Ink2ExpertSB<FMT>::SB;
  const size_t rowBytes = (size_t)nsb * SB;
  const unsigned char *eptr = Wptrs ? Wptrs[pr.eid] : (W + (size_t)pr.eid * rows * rowBytes);
  const float es = escale ? escale[pr.eid] : 0.f;
  if (slot1 < 0) {
    for (int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R; o0 < rows; o0 += gridDim.x * (blockDim.x >> 5) * R) {
      const unsigned char *wrow[R];
      float sum[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        wrow[r] = eptr + (size_t)min(o0 + r, rows - 1) * rowBytes;
        sum[r] = 0.f;
      }
      for (int sb = 0; sb < nsb; ++sb) ink2_kq_step_1<FMT, R>(wrow, sb, lane, xsh0, sum);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float v = sum[r];
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
        const int o = o0 + r;
        if (lane == 0 && o < rows) Y[(size_t)slot0 * rows + o] = escale ? __fmul_rn(v, es) : v;
      }
    }
    return;
  }
  for (int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R; o0 < rows; o0 += gridDim.x * (blockDim.x >> 5) * R) {
    const unsigned char *wrow[R];
    float sum0[R], sum1[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      wrow[r] = eptr + (size_t)min(o0 + r, rows - 1) * rowBytes;
      sum0[r] = 0.f;
      sum1[r] = 0.f;
    }
    for (int sb = 0; sb < nsb; ++sb) ink2_kq_step_2<FMT, R>(wrow, sb, lane, xsh0, xsh1, sum0, sum1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v0 = sum0[r], v1 = sum1[r];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        v0 += __shfl_down_sync(0xffffffff, v0, delta);
        v1 += __shfl_down_sync(0xffffffff, v1, delta);
      }
      const int o = o0 + r;
      if (lane == 0 && o < rows) {
        Y[(size_t)slot0 * rows + o] = escale ? __fmul_rn(v0, es) : v0;
        Y[(size_t)slot1 * rows + o] = escale ? __fmul_rn(v1, es) : v1;
      }
    }
  }
}

static bool ink2_expert_kquant_v2(int fmt, const uint8_t *W, const uint8_t *const *Wptrs, const int *ids,
                                  const float *X, int xStride, float *Y, int k, int rows, int in,
                                  const float *escale, int situW, double beta, double lb) {
  if (!ink2_kq2_enabled() || (in & 255) != 0 || in <= 0 || (size_t)in * 4 > 48 * 1024) return false;
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 84;
  }
  const int needed = ((rows + INK2_KQ2_ROWS - 1) / INK2_KQ2_ROWS + 7) / 8;
  int g = ink2_iq3_blocks_per_slot(sms, k);
  if (g > needed) g = needed;
  const dim3 grid(g < 1 ? 1 : g, k);
#define INK2_KQ2_CASE(F)                                                                                             \
  case F: {                                                                                                          \
    const size_t smem2 = (size_t)2 * in * 4;                                                                         \
    if (smem2 <= 48 * 1024) {                                                                                        \
      if (const Ink2ExpertPair *plan = ink2_ensure_pair_plan(ids, k)) {                                              \
        FCUDA_TS("k_ink2_expert_kquant_gemv_v2_paired", grid,                                                        \
                 k_ink2_expert_kquant_v2_paired<F, INK2_KQ2_ROWS><<<grid, 256, smem2, g_stream>>>(                   \
                     W, Wptrs, plan, X, xStride, Y, rows, in, escale, situW, beta, lb));                             \
        return true;                                                                                                 \
      }                                                                                                              \
    }                                                                                                                \
    FCUDA_TS("k_ink2_expert_kquant_gemv_v2", grid,                                                                   \
             k_ink2_expert_kquant_v2<F, INK2_KQ2_ROWS><<<grid, 256, (size_t)in * 4, g_stream>>>(                     \
                 W, Wptrs, ids, X, xStride, Y, rows, in, escale, situW, beta, lb));                                  \
    return true;                                                                                                     \
  }
  switch (fmt) {
    INK2_KQ2_CASE(INK2_Q4K)
    INK2_KQ2_CASE(INK2_Q5K)
    INK2_KQ2_CASE(INK2_Q6K)
  }
#undef INK2_KQ2_CASE
  return false;
}
