// gdn_decode_fused.cuh: promoted zero-transpose coalesced float4 register-state
// GDN post-conv decode recurrence (from proven sm_120 Slot 8 PTX kernel).
//
// Algorithm:
// - 8 warps x 32 lanes x float4: warp owns 16 contiguous k-rows, lane owns 4
//   contiguous v-cols of the canonical [head, key=128, value=128] state.
// - Total SMEM = 5.01 KiB (no state transpose, 100% coalesced 128-bit LDG/STG).
// - Overlaps all 16 float4 state loads with token-0 QK-norm + gate staging.
// - Portable standard CUDA C++ across sm_80, sm_89, and sm_120 (and capture-legal).

namespace trantor_gdn_fused {

constexpr int kDim = 128;
constexpr int kThreads = 256;

static __device__ __forceinline__ float silu_fast(float x) {
  return (x < -80.0f) ? 0.0f : (x * __frcp_rn(1.0f + __expf(-x)));
}

static __device__ __forceinline__ float softplus_fast(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

static __device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, off);
  }
  return x;
}

static __device__ __forceinline__ void stage_qk_gate(
    const float* __restrict__ mixed,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* sQ, float* sK, float* sMeta,
    int t, int key_head, int value_head, int nK, int nV, int convDim, int lane) {
  const size_t base = static_cast<size_t>(t) * static_cast<size_t>(convDim);
  const float* q_ptr = mixed + base + static_cast<size_t>(key_head) * 128u;
  const float* k_ptr = mixed + base + static_cast<size_t>(nK + key_head) * 128u;
  const float4 qv = __ldg(reinterpret_cast<const float4*>(q_ptr) + lane);
  const float4 kv = __ldg(reinterpret_cast<const float4*>(k_ptr) + lane);
  float qs = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
  float ks = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
  qs = warp_sum(qs);
  ks = warp_sum(ks);
  // Match builtin k_qwen35_gdn_qk_norm: qinv * (1 / sqrt(128)) and kinv.
  const float q_scale = rsqrtf(qs + 1.0e-6f) * 0.08838834764831845f;
  const float k_scale = rsqrtf(ks + 1.0e-6f);
  reinterpret_cast<float4*>(sQ)[lane] =
      make_float4(qv.x * q_scale, qv.y * q_scale, qv.z * q_scale, qv.w * q_scale);
  reinterpret_cast<float4*>(sK)[lane] =
      make_float4(kv.x * k_scale, kv.y * k_scale, kv.z * k_scale, kv.w * k_scale);
  if (lane == 0) {
    const size_t gate = static_cast<size_t>(t) * static_cast<size_t>(nV) + static_cast<size_t>(value_head);
    const float aa = __expf(__ldg(a_log + value_head));
    const float dt = softplus_fast(__ldg(a + gate) + __ldg(dt_bias + value_head));
    sMeta[0] = __expf(-aa * dt);
    sMeta[1] = __frcp_rn(1.0f + __expf(-__ldg(b + gate)));
  }
}

__global__ __launch_bounds__(kThreads) void k_gdn_decode_fused_regstate(
    const float* __restrict__ mixed,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    const float* __restrict__ z,
    const float* __restrict__ norm,
    float* __restrict__ core,
    int tokens,
    int nK,
    int nV,
    int convDim,
    float eps) {
  const int value_head = static_cast<int>(blockIdx.x);
  if (value_head >= nV || tokens <= 0 || nK <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int key_head = value_head / (nV / nK);

  __shared__ __align__(16) float sQ[128];
  __shared__ __align__(16) float sK[128];
  __shared__ float sMeta[2];
  __shared__ __align__(16) float4 sRed[8][32];

  float4* head_state4 = reinterpret_cast<float4*>(
      state + static_cast<size_t>(value_head) * 16384u);
  const int k0 = warp << 4;

  // Overlap all 16 coalesced float4 state loads with token-0 QK-norm + gate staging.
  float4 h[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    h[r] = head_state4[(static_cast<size_t>(k0 + r) << 5) + static_cast<size_t>(lane)];
  }
  if (warp == 0) {
    stage_qk_gate(mixed, a, b, a_log, dt_bias, sQ, sK, sMeta,
                  0, key_head, value_head, nK, nV, convDim, lane);
  }
  __syncthreads();

  const float4* norm4 = reinterpret_cast<const float4*>(norm);

  for (int t = 0; t < tokens; ++t) {
    if (t > 0) {
      if (warp == 0) {
        stage_qk_gate(mixed, a, b, a_log, dt_bias, sQ, sK, sMeta,
                      t, key_head, value_head, nK, nV, convDim, lane);
      }
      __syncthreads();
    }

    const float decay = sMeta[0];
    const float beta = sMeta[1];

    float4 hk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kr = sK[k0 + r];
      h[r].x *= decay;
      h[r].y *= decay;
      h[r].z *= decay;
      h[r].w *= decay;
      hk.x = fmaf(h[r].x, kr, hk.x);
      hk.y = fmaf(h[r].y, kr, hk.y);
      hk.z = fmaf(h[r].z, kr, hk.z);
      hk.w = fmaf(h[r].w, kr, hk.w);
    }
    sRed[warp][lane] = hk;
    __syncthreads();

    const bool last_tok = (t + 1 == tokens);
    float4 tot_hk = sRed[0][lane];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float4 p = sRed[w][lane];
      tot_hk.x += p.x;
      tot_hk.y += p.y;
      tot_hk.z += p.z;
      tot_hk.w += p.w;
    }

    const float4* v4_ptr = reinterpret_cast<const float4*>(
        mixed + static_cast<size_t>(t) * static_cast<size_t>(convDim) +
        static_cast<size_t>(2 * nK + value_head) * 128u);
    const float4 vin = __ldg(v4_ptr + lane);
    const float4 delta = make_float4(
        (vin.x - tot_hk.x) * beta,
        (vin.y - tot_hk.y) * beta,
        (vin.z - tot_hk.z) * beta,
        (vin.w - tot_hk.w) * beta);

    float4 hq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kr = sK[k0 + r];
      const float qr = sQ[k0 + r];
      h[r].x = fmaf(kr, delta.x, h[r].x);
      h[r].y = fmaf(kr, delta.y, h[r].y);
      h[r].z = fmaf(kr, delta.z, h[r].z);
      h[r].w = fmaf(kr, delta.w, h[r].w);
      if (last_tok) {
        head_state4[(static_cast<size_t>(k0 + r) << 5) + static_cast<size_t>(lane)] = h[r];
      }
      hq.x = fmaf(h[r].x, qr, hq.x);
      hq.y = fmaf(h[r].y, qr, hq.y);
      hq.z = fmaf(h[r].z, qr, hq.z);
      hq.w = fmaf(h[r].w, qr, hq.w);
    }

    // Separate barrier before reusing sRed so all warps finished reading tot_hk.
    __syncthreads();
    sRed[warp][lane] = hq;
    __syncthreads();

    if (warp == 0) {
      float4 ro = sRed[0][lane];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float4 p = sRed[w][lane];
        ro.x += p.x;
        ro.y += p.y;
        ro.z += p.z;
        ro.w += p.w;
      }
      float ss = fmaf(ro.x, ro.x, fmaf(ro.y, ro.y, fmaf(ro.z, ro.z, ro.w * ro.w)));
      ss = warp_sum(ss);
      const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
      const size_t out_off =
          (static_cast<size_t>(t) * static_cast<size_t>(nV) + static_cast<size_t>(value_head)) * 32u +
          static_cast<size_t>(lane);
      const float4 nw = __ldg(norm4 + lane);
      const float4 zv = __ldg(reinterpret_cast<const float4*>(z) + out_off);
      reinterpret_cast<float4*>(core)[out_off] = make_float4(
          nw.x * (ro.x * inv) * silu_fast(zv.x),
          nw.y * (ro.y * inv) * silu_fast(zv.y),
          nw.z * (ro.z * inv) * silu_fast(zv.z),
          nw.w * (ro.w * inv) * silu_fast(zv.w));
    }
    if (!last_tok) __syncthreads();
  }
}

static bool eligible(int tokens, int nK, int nV, int kHd, int vHd, int convDim,
                     const float* mixed, const float* state,
                     const float* z, const float* norm, const float* core) {
  if (tokens < 1 || nK <= 0 || nV <= 0 || (nV % nK) != 0 ||
      kHd != kDim || vHd != kDim || (convDim & 3) != 0) {
    return false;
  }
  const uintptr_t ptrs = reinterpret_cast<uintptr_t>(mixed) |
                         reinterpret_cast<uintptr_t>(state) |
                         reinterpret_cast<uintptr_t>(z) |
                         reinterpret_cast<uintptr_t>(norm) |
                         reinterpret_cast<uintptr_t>(core);
  return (ptrs & 15u) == 0u;
}

static int dispatch(const float* mixed, const float* a, const float* b,
                    const float* a_log, const float* dt_bias, float* state,
                    const float* z, const float* norm, float* core,
                    int tokens, int nK, int nV, int convDim, float eps) {
  int status = 0;
  FCUDA_TS("k_gdn_decode_fused_regstate", nV,
      k_gdn_decode_fused_regstate<<<nV, kThreads, 0, g_stream>>>(
          mixed, a, b, a_log, dt_bias, state, z, norm, core,
          tokens, nK, nV, convDim, eps);
      status = qwen35_gdn_launch_status(5));
  return status;
}

constexpr int kMaxLanes = 64;

struct IndependentLaneStates {
  float* recurrent[kMaxLanes];
};

__global__ __launch_bounds__(kThreads) void k_gdn_decode_fused_lanes(
    const float* __restrict__ mixed,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    IndependentLaneStates states,
    const float* __restrict__ z,
    const float* __restrict__ norm,
    float* __restrict__ core,
    int lanes,
    int nK,
    int nV,
    int convDim,
    float eps) {
  const int value_head = static_cast<int>(blockIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  if (value_head >= nV || l >= lanes || nK <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int key_head = value_head / (nV / nK);

  __shared__ __align__(16) float sQ[128];
  __shared__ __align__(16) float sK[128];
  __shared__ float sMeta[2];
  __shared__ __align__(16) float4 sRed[8][32];

  float* state = states.recurrent[l];
  float4* head_state4 = reinterpret_cast<float4*>(
      state + static_cast<size_t>(value_head) * 16384u);
  const int k0 = warp << 4;

  // Overlap all 16 coalesced float4 state loads with QK-norm + gate staging.
  float4 h[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    h[r] = head_state4[(static_cast<size_t>(k0 + r) << 5) + static_cast<size_t>(lane)];
  }
  if (warp == 0) {
    stage_qk_gate(mixed, a, b, a_log, dt_bias, sQ, sK, sMeta,
                  l, key_head, value_head, nK, nV, convDim, lane);
  }
  __syncthreads();

  const float decay = sMeta[0];
  const float beta = sMeta[1];

  float4 hk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float kr = sK[k0 + r];
    h[r].x *= decay;
    h[r].y *= decay;
    h[r].z *= decay;
    h[r].w *= decay;
    hk.x = fmaf(h[r].x, kr, hk.x);
    hk.y = fmaf(h[r].y, kr, hk.y);
    hk.z = fmaf(h[r].z, kr, hk.z);
    hk.w = fmaf(h[r].w, kr, hk.w);
  }
  sRed[warp][lane] = hk;
  __syncthreads();

  float4 tot_hk = sRed[0][lane];
#pragma unroll
  for (int w = 1; w < 8; ++w) {
    const float4 p = sRed[w][lane];
    tot_hk.x += p.x;
    tot_hk.y += p.y;
    tot_hk.z += p.z;
    tot_hk.w += p.w;
  }

  const float4* v4_ptr = reinterpret_cast<const float4*>(
      mixed + static_cast<size_t>(l) * static_cast<size_t>(convDim) +
      static_cast<size_t>(2 * nK + value_head) * 128u);
  const float4 vin = __ldg(v4_ptr + lane);
  const float4 delta = make_float4(
      (vin.x - tot_hk.x) * beta,
      (vin.y - tot_hk.y) * beta,
      (vin.z - tot_hk.z) * beta,
      (vin.w - tot_hk.w) * beta);

  float4 hq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float kr = sK[k0 + r];
    const float qr = sQ[k0 + r];
    h[r].x = fmaf(kr, delta.x, h[r].x);
    h[r].y = fmaf(kr, delta.y, h[r].y);
    h[r].z = fmaf(kr, delta.z, h[r].z);
    h[r].w = fmaf(kr, delta.w, h[r].w);
    head_state4[(static_cast<size_t>(k0 + r) << 5) + static_cast<size_t>(lane)] = h[r];
    hq.x = fmaf(h[r].x, qr, hq.x);
    hq.y = fmaf(h[r].y, qr, hq.y);
    hq.z = fmaf(h[r].z, qr, hq.z);
    hq.w = fmaf(h[r].w, qr, hq.w);
  }

  __syncthreads();
  sRed[warp][lane] = hq;
  __syncthreads();

  if (warp == 0) {
    float4 ro = sRed[0][lane];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float4 p = sRed[w][lane];
      ro.x += p.x;
      ro.y += p.y;
      ro.z += p.z;
      ro.w += p.w;
    }
    float ss = fmaf(ro.x, ro.x, fmaf(ro.y, ro.y, fmaf(ro.z, ro.z, ro.w * ro.w)));
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const size_t out_off =
        (static_cast<size_t>(l) * static_cast<size_t>(nV) + static_cast<size_t>(value_head)) * 32u +
        static_cast<size_t>(lane);
    const float4 nw = __ldg(reinterpret_cast<const float4*>(norm) + lane);
    const float4 zv = __ldg(reinterpret_cast<const float4*>(z) + out_off);
    reinterpret_cast<float4*>(core)[out_off] = make_float4(
        nw.x * (ro.x * inv) * silu_fast(zv.x),
        nw.y * (ro.y * inv) * silu_fast(zv.y),
        nw.z * (ro.z * inv) * silu_fast(zv.z),
        nw.w * (ro.w * inv) * silu_fast(zv.w));
  }
}

static bool eligible_lanes(int lanes, int nK, int nV, int kHd, int vHd, int convDim,
                           const float* mixed, const IndependentLaneStates& states,
                           const float* z, const float* norm, const float* core) {
  if (lanes < 1 || lanes > kMaxLanes || nK <= 0 || nV <= 0 || (nV % nK) != 0 ||
      kHd != kDim || vHd != kDim || (convDim & 3) != 0) {
    return false;
  }
  uintptr_t ptrs = reinterpret_cast<uintptr_t>(mixed) |
                   reinterpret_cast<uintptr_t>(z) |
                   reinterpret_cast<uintptr_t>(norm) |
                   reinterpret_cast<uintptr_t>(core);
  for (int l = 0; l < lanes; ++l) {
    ptrs |= reinterpret_cast<uintptr_t>(states.recurrent[l]);
  }
  return (ptrs & 15u) == 0u;
}

static int dispatch_lanes(const float* mixed, const float* a, const float* b,
                          const float* a_log, const float* dt_bias,
                          const IndependentLaneStates& states,
                          const float* z, const float* norm, float* core,
                          int lanes, int nK, int nV, int convDim, float eps) {
  int status = 0;
  const dim3 grid(static_cast<unsigned>(nV), static_cast<unsigned>(lanes));
  FCUDA_TS("k_gdn_decode_fused_lanes", grid,
      k_gdn_decode_fused_lanes<<<grid, kThreads, 0, g_stream>>>(
          mixed, a, b, a_log, dt_bias, states, z, norm, core,
          lanes, nK, nV, convDim, eps);
      status = qwen35_gdn_launch_status(5));
  return status;
}

}  // namespace trantor_gdn_fused
