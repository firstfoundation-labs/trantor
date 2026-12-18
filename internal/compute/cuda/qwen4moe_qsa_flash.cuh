#ifndef TRANTOR_CUDA_QWEN4MOE_QSA_FLASH_CUH
#define TRANTOR_CUDA_QWEN4MOE_QSA_FLASH_CUH

#ifndef TRANTOR_CUDA_DEVICE_SCOPE_HOST_TEST

#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float qwen4_pf_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_pf_silu(float x) {
  return x * qwen4_pf_sigmoid(x);
}

template <typename T>
static int qwen4_pf_realloc_dev_buf(T **ptr, size_t bytes, int site_id) {
  if (*ptr) {
    trantor_alloc_untrack(*ptr);
    cudaFree(*ptr);
    *ptr = nullptr;
  }
  if (fcuda_alloc_status(cudaMalloc((void **)ptr, bytes)) != cudaSuccess || !(*ptr)) {
    *ptr = nullptr;
    return FCUDA_SCRATCH_ALLOC_FAILED;
  }
  trantor_alloc_track(*ptr, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, site_id, bytes);
  return 0;
}

template <typename T>
static int qwen4_pf_ensure_dev_buf(T **ptr, size_t *cap, size_t need_bytes, int site_id) {
  if (*ptr && need_bytes <= *cap) return 0;
  *cap = 0;
  int rc = qwen4_pf_realloc_dev_buf(ptr, need_bytes, site_id);
  if (rc != 0) return rc;
  *cap = need_bytes;
  return 0;
}

static bool qwen4_pf_device_supports_sm80() {
  static int cached = -1;
  if (cached >= 0) return cached != 0;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    cached = 0;
    return false;
  }
  cached = (major >= 8) ? 1 : 0;
  return cached != 0;
}

__device__ __forceinline__ uint32_t qwen4_pf_f32_to_tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r & 0xFFFFE000u;
#else
  return __float_as_uint(x) & 0xFFFFE000u;
#endif
}

__device__ __forceinline__ void qwen4_pf_f32_split_tf32(float x, uint32_t &hi, uint32_t &lo) {
  hi = qwen4_pf_f32_to_tf32(x);
  lo = qwen4_pf_f32_to_tf32(x - __uint_as_float(hi));
}

__device__ __forceinline__ void qwen4_pf_mma_m16n8k8_tf32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void qwen4_pf_mma_m16n8k8_f32_emul(
    float &d0, float &d1, float &d2, float &d3,
    float fa0, float fa1, float fa2, float fa3,
    float fb0, float fb1) {
  uint32_t a0h, a0l, a1h, a1l, a2h, a2l, a3h, a3l, b0h, b0l, b1h, b1l;
  qwen4_pf_f32_split_tf32(fa0, a0h, a0l);
  qwen4_pf_f32_split_tf32(fa1, a1h, a1l);
  qwen4_pf_f32_split_tf32(fa2, a2h, a2l);
  qwen4_pf_f32_split_tf32(fa3, a3h, a3l);
  qwen4_pf_f32_split_tf32(fb0, b0h, b0l);
  qwen4_pf_f32_split_tf32(fb1, b1h, b1l);
  qwen4_pf_mma_m16n8k8_tf32(d0, d1, d2, d3, a0h, a1h, a2h, a3h, b0h, b1h);
  qwen4_pf_mma_m16n8k8_tf32(d0, d1, d2, d3, a0h, a1h, a2h, a3h, b0l, b1l);
  qwen4_pf_mma_m16n8k8_tf32(d0, d1, d2, d3, a0l, a1l, a2l, a3l, b0h, b1h);
}

__device__ __forceinline__ void qwen4_pf_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void qwen4_pf_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int KV_MODE>
__device__ __forceinline__ uint32_t qwen4_pf_pack2_kv16(uint16_t lo, uint16_t hi) {
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

template <int KV_MODE>
__device__ __forceinline__ uint32_t qwen4_pf_f32x2_to_kv16x2(float f0, float f1) {
  return qwen4_pf_pack2_kv16<KV_MODE>(qwen4_f32_to_kv16<KV_MODE>(f0), qwen4_f32_to_kv16<KV_MODE>(f1));
}

__device__ __forceinline__ void qwen4_pf_mma_m16n8k32_s8(
    int &d0, int &d1, int &d2, int &d3,
    int a0, int a1, int a2, int a3,
    int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void qwen4_pf_q4k_unpack_sc_m(
    const trantor_q4k_mmvq::block_q4_K *b, int sb, float &d_sc, float &d_m) {
  const uint8_t *sc = b->scales;
  uint8_t s, m;
  if (sb < 4) {
    s = sc[sb] & 63;
    m = sc[sb + 4] & 63;
  } else {
    s = (sc[sb + 4] & 0x0F) | ((sc[sb - 4] >> 6) << 4);
    m = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4);
  }
  const float2 dm = __half22float2(b->dm);
  d_sc = dm.x * (float)s;
  d_m = dm.y * (float)m;
}

__device__ __forceinline__ void qwen4_pf_q4k_unpack_all8(
    const trantor_q4k_mmvq::block_q4_K *b, float sc_out[8], float m_out[8]) {
  uint4 hdr;
  if (((uintptr_t)b & 15u) == 0u) {
    hdr = __ldg(reinterpret_cast<const uint4 *>(b));
  } else {
    const uint32_t *hp = reinterpret_cast<const uint32_t *>(b);
    hdr = make_uint4(hp[0], hp[1], hp[2], hp[3]);
  }
  const half2 dmh = *reinterpret_cast<const half2 *>(&hdr.x);
  const float2 dm = __half22float2(dmh);
  const uint8_t *sc = reinterpret_cast<const uint8_t *>(&hdr.y);
#pragma unroll
  for (int sb = 0; sb < 4; ++sb) {
    sc_out[sb] = dm.x * (float)(sc[sb] & 63);
    m_out[sb] = dm.y * (float)(sc[sb + 4] & 63);
  }
#pragma unroll
  for (int sb = 4; sb < 8; ++sb) {
    sc_out[sb] = dm.x * (float)((sc[sb + 4] & 0x0F) | ((sc[sb - 4] >> 6) << 4));
    m_out[sb] = dm.y * (float)((sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4));
  }
}

__device__ __forceinline__ uint4 qwen4_pf_q4k_load_hdr(const trantor_q4k_mmvq::block_q4_K *b) {
  if (((uintptr_t)b & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4 *>(b));
  }
  const uint32_t *hp = reinterpret_cast<const uint32_t *>(b);
  return make_uint4(hp[0], hp[1], hp[2], hp[3]);
}

__device__ __forceinline__ void qwen4_pf_q4k_unpack_sb_hdr(
    const uint4 &hdr, int sb, float &d_sc, float &d_m) {
  const half2 dmh = *reinterpret_cast<const half2 *>(&hdr.x);
  const float2 dm = __half22float2(dmh);
  const uint8_t *sc = reinterpret_cast<const uint8_t *>(&hdr.y);
  uint8_t s, m;
  if (sb < 4) {
    s = sc[sb] & 63;
    m = sc[sb + 4] & 63;
  } else {
    s = (sc[sb + 4] & 0x0F) | ((sc[sb - 4] >> 6) << 4);
    m = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4);
  }
  d_sc = dm.x * (float)s;
  d_m = dm.y * (float)m;
}

__device__ __forceinline__ void qwen4_pf_load_q8_32bytes(const int *q8i, int4 &v0, int4 &v1) {
  if (((uintptr_t)q8i & 15u) == 0u) {
    const int4 *p4 = reinterpret_cast<const int4 *>(q8i);
    v0 = __ldg(p4);
    v1 = __ldg(p4 + 1);
  } else {
    v0 = make_int4(__ldg(&q8i[0]), __ldg(&q8i[1]), __ldg(&q8i[2]), __ldg(&q8i[3]));
    v1 = make_int4(__ldg(&q8i[4]), __ldg(&q8i[5]), __ldg(&q8i[6]), __ldg(&q8i[7]));
  }
}

struct fcuda_qwen4moe_pf_graph_reset_reg {
  fcuda_qwen4moe_pf_graph_reset_reg() { fcuda_hr_register_graph_reset(fcuda_qwen4moe_graph_reset); }
};
static fcuda_qwen4moe_pf_graph_reset_reg g_qwen4moe_pf_graph_reset_reg;

static constexpr int kQwen4PfQSAMaxSplits = 32;
static constexpr int kQwen4PfMoEGroupTileT = 64;
static constexpr int kQwen4PfGDNChunkT = 16;
static constexpr int kQwen4PfGDNChunkC = 8;
static constexpr int kQwen4PfGDNMaxKDim = 128;

static float *g_qwen4_pf_qsa_split_m = nullptr;
static float *g_qwen4_pf_qsa_split_l = nullptr;
static float *g_qwen4_pf_qsa_split_o = nullptr;
static size_t g_qwen4_pf_qsa_split_cap_heads = 0;
static size_t g_qwen4_pf_qsa_split_cap_hdim = 0;

static float *g_qwen4_pf_qsa_sp_qrot = nullptr;
static float *g_qwen4_pf_qsa_sp_scores = nullptr;
static int *g_qwen4_pf_qsa_sp_blk_list = nullptr;
static int *g_qwen4_pf_qsa_sp_blk_cnt = nullptr;
static size_t g_qwen4_pf_qsa_sp_qrot_cap = 0;
static size_t g_qwen4_pf_qsa_sp_scores_cap = 0;
static size_t g_qwen4_pf_qsa_sp_blk_cap = 0;
static size_t g_qwen4_pf_qsa_sp_cnt_cap = 0;

static int qwen4_pf_ensure_qsa_sparse_scratch(int P, int q_tiles, int idx_n_heads, int idx_hdim, int n_pools_all, int max_blocks) {
  const size_t qrot_b = (size_t)P * (size_t)idx_n_heads * (size_t)idx_hdim * sizeof(float);
  const size_t sc_b = (size_t)q_tiles * (size_t)n_pools_all * sizeof(float);
  const size_t bl_b = (size_t)q_tiles * (size_t)max_blocks * sizeof(int);
  const size_t bc_b = (size_t)q_tiles * sizeof(int);
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_qsa_sp_qrot, &g_qwen4_pf_qsa_sp_qrot_cap, qrot_b, TRANTOR_ALLOC_SITE("qwen4-qsa-sp-qrot"))) return rc;
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_qsa_sp_scores, &g_qwen4_pf_qsa_sp_scores_cap, sc_b, TRANTOR_ALLOC_SITE("qwen4-qsa-sp-scores"))) return rc;
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_qsa_sp_blk_list, &g_qwen4_pf_qsa_sp_blk_cap, bl_b, TRANTOR_ALLOC_SITE("qwen4-qsa-sp-blks"))) return rc;
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_qsa_sp_blk_cnt, &g_qwen4_pf_qsa_sp_cnt_cap, bc_b, TRANTOR_ALLOC_SITE("qwen4-qsa-sp-cnt"))) return rc;
  return 0;
}

extern "C" int fcuda_qwen4moe_qsa_ensure_flash_scratch(int n_heads, int head_dim, int max_panel, int max_pos) {
  if (n_heads <= 0 || head_dim <= 0) return -1;
  if (head_dim == 256) {
    (void)qwen4_qsa_dec_ensure_split_scratch(1, n_heads);
  }
  if (!g_qwen4_pf_qsa_split_m || !g_qwen4_pf_qsa_split_l || !g_qwen4_pf_qsa_split_o ||
      (size_t)n_heads > g_qwen4_pf_qsa_split_cap_heads || (size_t)head_dim > g_qwen4_pf_qsa_split_cap_hdim) {
    const size_t nh = (size_t)n_heads > g_qwen4_pf_qsa_split_cap_heads ? (size_t)n_heads : g_qwen4_pf_qsa_split_cap_heads;
    const size_t hd = (size_t)head_dim > g_qwen4_pf_qsa_split_cap_hdim ? (size_t)head_dim : g_qwen4_pf_qsa_split_cap_hdim;
    const size_t ml_bytes = nh * (size_t)kQwen4PfQSAMaxSplits * sizeof(float);
    const size_t o_bytes = nh * (size_t)kQwen4PfQSAMaxSplits * hd * sizeof(float);
    g_qwen4_pf_qsa_split_cap_heads = 0;
    g_qwen4_pf_qsa_split_cap_hdim = 0;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_qsa_split_m, ml_bytes, TRANTOR_ALLOC_SITE("qwen4-qsa-split-m"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_qsa_split_l, ml_bytes, TRANTOR_ALLOC_SITE("qwen4-qsa-split-l"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_qsa_split_o, o_bytes, TRANTOR_ALLOC_SITE("qwen4-qsa-split-o"))) return rc;
    g_qwen4_pf_qsa_split_cap_heads = nh;
    g_qwen4_pf_qsa_split_cap_hdim = hd;
  }
  const char *sp_env = getenv("TRANTOR_QWEN4_QSA_SPARSE");
  const bool sp_force_on = (sp_env && sp_env[0] == '1' && sp_env[1] == '\0');
  const bool sp_force_off = (sp_env && sp_env[0] == '0' && sp_env[1] == '\0');
  if (!sp_force_off && (sp_force_on || max_pos > 2048) && max_panel > 0 && max_pos > 0) {
    const int q_tiles = (max_panel + 15) / 16;
    const int max_blocks = (max_pos + 31) / 32;
    const int n_pools_all = (max_pos + 3) / 4;
    if (int rc = qwen4_pf_ensure_qsa_sparse_scratch(max_panel, q_tiles, 4, 128, n_pools_all > 0 ? n_pools_all : 1, max_blocks > 0 ? max_blocks : 1)) {
      return rc;
    }
  }
  return 0;
}

__global__ void k_qwen4moe_qsa_prep_batch_f32_flash(
    const float *__restrict__ q_raw, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    float *__restrict__ q_buf, float *__restrict__ gate_buf, float *__restrict__ k_cache, float *__restrict__ v_cache,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int cur_pos0, float eps, int gain1p, int output_gate) {
  const int b = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (t >= P) return;
  const int tid = (int)threadIdx.x;
  const int pos = pos0 + t;
  const int cur_pos = cur_pos0 + t;
  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  if (b < n_heads) {
    const size_t q_stride = (size_t)n_heads * (output_gate ? 2 * head_dim : head_dim);
    const float *src = q_raw + (size_t)t * q_stride + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    const size_t o_off = ((size_t)t * n_heads + b) * head_dim;
    const float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && gate_buf && tid < head_dim) {
      gate_buf[o_off + tid] = src[head_dim + tid];
    }
    sred[tid] = v * v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
      if (tid < off) sred[tid] += sred[tid + off];
      __syncthreads();
    }
    const float inv = rsqrtf(sred[0] / (float)head_dim + eps);
    if (tid < head_dim) {
      float g = 1.0f;
      if (q_norm_w) g = gain1p ? (1.0f + q_norm_w[tid]) : q_norm_w[tid];
      sh[tid] = v * inv * g;
    }
    __syncthreads();
    if (tid < half) {
      const double freq = 1.0 / pow(theta, (double)(2 * tid) / (double)rotary_dim);
      const double ang = (double)pos * freq;
      const double c = cos(ang);
      const double s = sin(ang);
      const double x0 = (double)sh[tid];
      const double x1 = (double)sh[tid + half];
      sh[tid] = (float)(x0 * c - x1 * s);
      sh[tid + half] = (float)(x1 * c + x0 * s);
    }
    __syncthreads();
    if (tid < head_dim) q_buf[o_off + tid] = sh[tid];
    return;
  }
  const int kvh = b - n_heads;
  if (kvh >= n_kv_heads) return;
  const int kv_dim = n_kv_heads * head_dim;
  const float *ks = k_in + (size_t)t * kv_dim + (size_t)kvh * head_dim;
  const float *vs = v_in + (size_t)t * kv_dim + (size_t)kvh * head_dim;
  if (tid < head_dim) {
    v_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = vs[tid];
  }
  const float v = (tid < head_dim) ? ks[tid] : 0.0f;
  sred[tid] = v * v;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) sred[tid] += sred[tid + off];
    __syncthreads();
  }
  const float inv = rsqrtf(sred[0] / (float)head_dim + eps);
  if (tid < head_dim) {
    float g = 1.0f;
    if (k_norm_w) g = gain1p ? (1.0f + k_norm_w[tid]) : k_norm_w[tid];
    sh[tid] = v * inv * g;
  }
  __syncthreads();
  if (tid < half) {
    const double freq = 1.0 / pow(theta, (double)(2 * tid) / (double)rotary_dim);
    const double ang = (double)pos * freq;
    const double c = cos(ang);
    const double s = sin(ang);
    const double x0 = (double)sh[tid];
    const double x1 = (double)sh[tid + half];
    sh[tid] = (float)(x0 * c - x1 * s);
    sh[tid + half] = (float)(x1 * c + x0 * s);
  }
  __syncthreads();
  if (tid < head_dim) {
    k_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = sh[tid];
  }
}

__global__ void __launch_bounds__(128) k_qwen4moe_qsa_flash_prefill_mma_hd256_f32(
    const float *__restrict__ q_buf, const float *__restrict__ gate_buf,
    const float *__restrict__ k_cache, const float *__restrict__ v_cache,
    const int *__restrict__ tile_blk_list, const int *__restrict__ tile_blk_cnt, int max_blocks,
    float *__restrict__ attn_out,
    int P, int n_heads, int n_kv_heads, int cur_pos0, int output_gate) {
  constexpr int BQ = 16;
  constexpr int BKV = 32;
  const int h = (int)blockIdx.x;
  const int qt = (int)blockIdx.y;
  const int q_base = qt * BQ;
  if (h >= n_heads || q_base >= P) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int sub = lane & 3;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;
  const int q_end_tile = (q_base + BQ < P) ? (q_base + BQ) : P;
  const int max_kv = cur_pos0 + q_end_tile;

  const int warp_d = warp * 64;
  uint32_t q_tf32[8][4];
#pragma unroll
  for (int kd = 0; kd < 8; ++kd) {
    const int d0 = warp_d + kd * 8 + sub;
    const int d1 = d0 + 4;
    const int r0 = q_base + grp;
    const int r1 = q_base + grp + 8;
    if (r0 < P) {
      const float *qp0 = q_buf + ((size_t)r0 * n_heads + h) * 256;
      q_tf32[kd][0] = qwen4_pf_f32_to_tf32(qp0[d0]);
      q_tf32[kd][2] = qwen4_pf_f32_to_tf32(qp0[d1]);
    } else {
      q_tf32[kd][0] = 0u;
      q_tf32[kd][2] = 0u;
    }
    if (r1 < P) {
      const float *qp1 = q_buf + ((size_t)r1 * n_heads + h) * 256;
      q_tf32[kd][1] = qwen4_pf_f32_to_tf32(qp1[d0]);
      q_tf32[kd][3] = qwen4_pf_f32_to_tf32(qp1[d1]);
    } else {
      q_tf32[kd][1] = 0u;
      q_tf32[kd][3] = 0u;
    }
  }

  float o_acc[8][4];
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
#pragma unroll
    for (int f = 0; f < 4; ++f) o_acc[nd][f] = 0.0f;
  }

  __shared__ float sKV[BKV][257];
  __shared__ float sS[4][BQ][BKV];
  __shared__ float sP[BQ][BKV + 1];
  __shared__ float s_m[BQ];
  __shared__ float s_l[BQ];
  __shared__ float s_corr[BQ];

  if (tid < BQ) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_corr[tid] = 1.0f;
  }
  __syncthreads();

  const int dense_blocks = (max_kv + BKV - 1) / BKV;
  const int n_active = tile_blk_cnt ? tile_blk_cnt[qt] : dense_blocks;
  const int *blk_list = tile_blk_list ? (tile_blk_list + (size_t)qt * max_blocks) : nullptr;
  for (int bi = 0; bi < n_active; ++bi) {
    const int kv_base = (blk_list ? blk_list[bi] : bi) * BKV;
    if (kv_base >= max_kv) continue;
    const int kv_len = (kv_base + BKV <= max_kv) ? BKV : (max_kv - kv_base);

    for (int idx = tid; idx < BKV * 64; idx += 128) {
      const int row = idx >> 6;
      const int col4 = (idx & 63) << 2;
      if (row < kv_len) {
        const size_t src_off = (size_t)(kv_base + row) * kv_dim + (size_t)kvh * 256 + col4;
        const float4 kf = *(const float4 *)(k_cache + src_off);
        sKV[row][col4 + 0] = kf.x;
        sKV[row][col4 + 1] = kf.y;
        sKV[row][col4 + 2] = kf.z;
        sKV[row][col4 + 3] = kf.w;
      } else {
        sKV[row][col4 + 0] = 0.0f;
        sKV[row][col4 + 1] = 0.0f;
        sKV[row][col4 + 2] = 0.0f;
        sKV[row][col4 + 3] = 0.0f;
      }
    }
    __syncthreads();

    for (int nt = 0; nt < 4; ++nt) {
      float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
      const int kv_col_base = nt * 8;
      const int kv_row = kv_col_base + grp;
#pragma unroll
      for (int kd = 0; kd < 8; ++kd) {
        const int d0 = warp_d + kd * 8 + sub;
        const int d1 = d0 + 4;
        const uint32_t b0 = qwen4_pf_f32_to_tf32(sKV[kv_row][d0]);
        const uint32_t b1 = qwen4_pf_f32_to_tf32(sKV[kv_row][d1]);
        qwen4_pf_mma_m16n8k8_tf32(
            sd0, sd1, sd2, sd3,
            q_tf32[kd][0], q_tf32[kd][1], q_tf32[kd][2], q_tf32[kd][3],
            b0, b1);
      }
      const int c0 = kv_col_base + sub * 2;
      sS[warp][grp][c0] = sd0;
      sS[warp][grp][c0 + 1] = sd1;
      sS[warp][grp + 8][c0] = sd2;
      sS[warp][grp + 8][c0 + 1] = sd3;
    }
    __syncthreads();

    if (tid < BQ * 8) {
      const int r = tid >> 3;
      const int g4 = tid & 7;
      const int q_cur = cur_pos0 + q_base + r;
      const bool row_valid = (q_base + r) < P;
      for (int j = 0; j < 4; ++j) {
        const int c = g4 * 4 + j;
        const int kv_pos = kv_base + c;
        if (row_valid && c < kv_len && kv_pos <= q_cur) {
          sS[0][r][c] = (sS[0][r][c] + sS[1][r][c] + sS[2][r][c] + sS[3][r][c]) * scale;
        } else {
          sS[0][r][c] = -1e30f;
        }
      }
    }
    __syncthreads();

    const int r = warp * 4 + (lane >> 3);
    const int col8 = lane & 7;
    if (r < BQ) {
      if (q_base + r < P) {
        const unsigned sub8_mask = 0xffu << ((lane >> 3) * 8);
        float m_local = -1e30f;
        for (int c = col8; c < kv_len; c += 8) {
          m_local = fmaxf(m_local, sS[0][r][c]);
        }
        m_local = fmaxf(m_local, __shfl_xor_sync(sub8_mask, m_local, 4));
        m_local = fmaxf(m_local, __shfl_xor_sync(sub8_mask, m_local, 2));
        m_local = fmaxf(m_local, __shfl_xor_sync(sub8_mask, m_local, 1));
        const float m_old = s_m[r];
        const float m_new = fmaxf(m_old, m_local);
        const float corr = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        float l_local = 0.0f;
        for (int c = col8; c < kv_len; c += 8) {
          const float w = (sS[0][r][c] > -1e29f) ? expf(sS[0][r][c] - m_new) : 0.0f;
          sP[r][c] = w;
          l_local += w;
        }
        for (int c = kv_len + col8; c < BKV; c += 8) {
          sP[r][c] = 0.0f;
        }
        l_local += __shfl_xor_sync(sub8_mask, l_local, 4);
        l_local += __shfl_xor_sync(sub8_mask, l_local, 2);
        l_local += __shfl_xor_sync(sub8_mask, l_local, 1);
        if (col8 == 0) {
          s_m[r] = m_new;
          s_l[r] = s_l[r] * corr + l_local;
          s_corr[r] = corr;
        }
      } else if (col8 == 0) {
        s_corr[r] = 1.0f;
        for (int c = 0; c < BKV; ++c) sP[r][c] = 0.0f;
      }
    }

    for (int idx = tid; idx < BKV * 64; idx += 128) {
      const int row = idx >> 6;
      const int col4 = (idx & 63) << 2;
      if (row < kv_len) {
        const size_t src_off = (size_t)(kv_base + row) * kv_dim + (size_t)kvh * 256 + col4;
        const float4 vf = *(const float4 *)(v_cache + src_off);
        sKV[row][col4 + 0] = vf.x;
        sKV[row][col4 + 1] = vf.y;
        sKV[row][col4 + 2] = vf.z;
        sKV[row][col4 + 3] = vf.w;
      } else {
        sKV[row][col4 + 0] = 0.0f;
        sKV[row][col4 + 1] = 0.0f;
        sKV[row][col4 + 2] = 0.0f;
        sKV[row][col4 + 3] = 0.0f;
      }
    }
    __syncthreads();

    const float corr0 = s_corr[grp];
    const float corr1 = s_corr[grp + 8];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o_acc[nd][0] *= corr0;
      o_acc[nd][1] *= corr0;
      o_acc[nd][2] *= corr1;
      o_acc[nd][3] *= corr1;
    }

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int k0 = kt * 8 + sub;
      const int k1 = k0 + 4;
      const uint32_t a0 = qwen4_pf_f32_to_tf32(sP[grp][k0]);
      const uint32_t a1 = qwen4_pf_f32_to_tf32(sP[grp + 8][k0]);
      const uint32_t a2 = qwen4_pf_f32_to_tf32(sP[grp][k1]);
      const uint32_t a3 = qwen4_pf_f32_to_tf32(sP[grp + 8][k1]);
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int d_col = warp_d + nd * 8 + grp;
        const uint32_t b0 = qwen4_pf_f32_to_tf32(sKV[k0][d_col]);
        const uint32_t b1 = qwen4_pf_f32_to_tf32(sKV[k1][d_col]);
        qwen4_pf_mma_m16n8k8_tf32(
            o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
            a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (s_l[grp] > 0.0f) ? (1.0f / s_l[grp]) : 0.0f;
  const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (1.0f / s_l[grp + 8]) : 0.0f;
  const int r0 = q_base + grp;
  const int r1 = q_base + grp + 8;
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    const int d0 = warp_d + nd * 8 + sub * 2;
    if (r0 < P) {
      const size_t o_off0 = ((size_t)r0 * n_heads + h) * 256 + d0;
      float v0 = o_acc[nd][0] * inv_l0;
      float v1 = o_acc[nd][1] * inv_l0;
      if (output_gate && gate_buf) {
        v0 *= qwen4_pf_sigmoid(gate_buf[o_off0]);
        v1 *= qwen4_pf_sigmoid(gate_buf[o_off0 + 1]);
      }
      attn_out[o_off0] = v0;
      attn_out[o_off0 + 1] = v1;
    }
    if (r1 < P) {
      const size_t o_off1 = ((size_t)r1 * n_heads + h) * 256 + d0;
      float v2 = o_acc[nd][2] * inv_l1;
      float v3 = o_acc[nd][3] * inv_l1;
      if (output_gate && gate_buf) {
        v2 *= qwen4_pf_sigmoid(gate_buf[o_off1]);
        v3 *= qwen4_pf_sigmoid(gate_buf[o_off1 + 1]);
      }
      attn_out[o_off1] = v2;
      attn_out[o_off1 + 1] = v3;
    }
  }
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_prep_batch_half_flash(
    const float *__restrict__ q_raw, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    float *__restrict__ q_buf, float *__restrict__ gate_buf, uint16_t *__restrict__ k_cache, uint16_t *__restrict__ v_cache,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int cur_pos0, float eps, int gain1p, int output_gate) {
  const int b = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (t >= P) return;
  const int tid = (int)threadIdx.x;
  const int pos = pos0 + t;
  const int cur_pos = cur_pos0 + t;
  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  if (b < n_heads) {
    const size_t q_stride = (size_t)n_heads * (output_gate ? 2 * head_dim : head_dim);
    const float *src = q_raw + (size_t)t * q_stride + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    const size_t o_off = ((size_t)t * n_heads + b) * head_dim;
    const float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && gate_buf && tid < head_dim) {
      gate_buf[o_off + tid] = src[head_dim + tid];
    }
    sred[tid] = v * v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
      if (tid < off) sred[tid] += sred[tid + off];
      __syncthreads();
    }
    const float inv = rsqrtf(sred[0] / (float)head_dim + eps);
    if (tid < head_dim) {
      float g = 1.0f;
      if (q_norm_w) g = gain1p ? (1.0f + q_norm_w[tid]) : q_norm_w[tid];
      sh[tid] = v * inv * g;
    }
    __syncthreads();
    if (tid < half) {
      const double freq = 1.0 / pow(theta, (double)(2 * tid) / (double)rotary_dim);
      const double ang = (double)pos * freq;
      const double c = cos(ang);
      const double s = sin(ang);
      const double x0 = (double)sh[tid];
      const double x1 = (double)sh[tid + half];
      sh[tid] = (float)(x0 * c - x1 * s);
      sh[tid + half] = (float)(x1 * c + x0 * s);
    }
    __syncthreads();
    if (tid < head_dim) q_buf[o_off + tid] = sh[tid];
    return;
  }
  const int kvh = b - n_heads;
  if (kvh >= n_kv_heads) return;
  const int kv_dim = n_kv_heads * head_dim;
  const float *ks = k_in + (size_t)t * kv_dim + (size_t)kvh * head_dim;
  const float *vs = v_in + (size_t)t * kv_dim + (size_t)kvh * head_dim;
  if (tid < head_dim) {
    v_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = qwen4_f32_to_kv16<KV_MODE>(vs[tid]);
  }
  const float v = (tid < head_dim) ? ks[tid] : 0.0f;
  sred[tid] = v * v;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) sred[tid] += sred[tid + off];
    __syncthreads();
  }
  const float inv = rsqrtf(sred[0] / (float)head_dim + eps);
  if (tid < head_dim) {
    float g = 1.0f;
    if (k_norm_w) g = gain1p ? (1.0f + k_norm_w[tid]) : k_norm_w[tid];
    sh[tid] = v * inv * g;
  }
  __syncthreads();
  if (tid < half) {
    const double freq = 1.0 / pow(theta, (double)(2 * tid) / (double)rotary_dim);
    const double ang = (double)pos * freq;
    const double c = cos(ang);
    const double s = sin(ang);
    const double x0 = (double)sh[tid];
    const double x1 = (double)sh[tid + half];
    sh[tid] = (float)(x0 * c - x1 * s);
    sh[tid + half] = (float)(x1 * c + x0 * s);
  }
  __syncthreads();
  if (tid < head_dim) {
    k_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = qwen4_f32_to_kv16<KV_MODE>(sh[tid]);
  }
}

template <int KV_MODE>
__global__ void __launch_bounds__(128) k_qwen4moe_qsa_flash_prefill_mma_hd256_half(
    const float *__restrict__ q_buf, const float *__restrict__ gate_buf,
    const uint16_t *__restrict__ k_cache, const uint16_t *__restrict__ v_cache,
    const int *__restrict__ tile_blk_list, const int *__restrict__ tile_blk_cnt, int max_blocks,
    float *__restrict__ attn_out,
    int P, int n_heads, int n_kv_heads, int cur_pos0, int output_gate) {
  constexpr int BQ = 16;
  constexpr int BKV = 32;
  const int h = (int)blockIdx.x;
  const int qt = (int)blockIdx.y;
  const int q_base = qt * BQ;
  if (h >= n_heads || q_base >= P) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int sub = lane & 3;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;
  const int q_end_tile = (q_base + BQ < P) ? (q_base + BQ) : P;
  const int max_kv = cur_pos0 + q_end_tile;

  const int warp_d = warp * 64;
  uint32_t q_frag[4][4];
#pragma unroll
  for (int kd = 0; kd < 4; ++kd) {
    const int d0 = warp_d + kd * 16 + sub * 2;
    const int d1 = d0 + 8;
    const int r0 = q_base + grp;
    const int r1 = q_base + grp + 8;
    if (r0 < P) {
      const float *qp0 = q_buf + ((size_t)r0 * n_heads + h) * 256;
      q_frag[kd][0] = qwen4_pf_f32x2_to_kv16x2<KV_MODE>(qp0[d0], qp0[d0 + 1]);
      q_frag[kd][2] = qwen4_pf_f32x2_to_kv16x2<KV_MODE>(qp0[d1], qp0[d1 + 1]);
    } else {
      q_frag[kd][0] = 0u;
      q_frag[kd][2] = 0u;
    }
    if (r1 < P) {
      const float *qp1 = q_buf + ((size_t)r1 * n_heads + h) * 256;
      q_frag[kd][1] = qwen4_pf_f32x2_to_kv16x2<KV_MODE>(qp1[d0], qp1[d0 + 1]);
      q_frag[kd][3] = qwen4_pf_f32x2_to_kv16x2<KV_MODE>(qp1[d1], qp1[d1 + 1]);
    } else {
      q_frag[kd][1] = 0u;
      q_frag[kd][3] = 0u;
    }
  }

  float o_acc[8][4];
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
#pragma unroll
    for (int f = 0; f < 4; ++f) o_acc[nd][f] = 0.0f;
  }

  __shared__ uint16_t sKV[BKV][256 + 8];
  __shared__ float sS[4][BQ][BKV];
  __shared__ uint16_t sP[BQ][BKV + 2];
  __shared__ float s_m[BQ];
  __shared__ float s_l[BQ];
  __shared__ float s_corr[BQ];

  if (tid < BQ) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_corr[tid] = 1.0f;
  }
  __syncthreads();

  const int dense_blocks = (max_kv + BKV - 1) / BKV;
  const int n_active = tile_blk_cnt ? tile_blk_cnt[qt] : dense_blocks;
  const int *blk_list = tile_blk_list ? (tile_blk_list + (size_t)qt * max_blocks) : nullptr;
  for (int bi = 0; bi < n_active; ++bi) {
    const int kv_base = (blk_list ? blk_list[bi] : bi) * BKV;
    if (kv_base >= max_kv) continue;
    const int kv_len = (kv_base + BKV <= max_kv) ? BKV : (max_kv - kv_base);

    for (int idx = tid; idx < BKV * 32; idx += 128) {
      const int row = idx >> 5;
      const int col8 = (idx & 31) << 3;
      uint4 *dst4 = reinterpret_cast<uint4 *>(&sKV[row][col8]);
      if (row < kv_len) {
        const size_t src_off = (size_t)(kv_base + row) * kv_dim + (size_t)kvh * 256 + col8;
        *dst4 = *reinterpret_cast<const uint4 *>(k_cache + src_off);
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    for (int nt = 0; nt < 4; ++nt) {
      float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
      const int kv_col_base = nt * 8;
      const int kv_row = kv_col_base + grp;
#pragma unroll
      for (int kd = 0; kd < 4; ++kd) {
        const int d0 = warp_d + kd * 16 + sub * 2;
        const int d1 = d0 + 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sKV[kv_row][d0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sKV[kv_row][d1]);
        if constexpr (KV_MODE == 1) {
          qwen4_pf_mma_m16n8k16_f16(
              sd0, sd1, sd2, sd3,
              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3], b0, b1);
        } else {
          qwen4_pf_mma_m16n8k16_bf16(
              sd0, sd1, sd2, sd3,
              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3], b0, b1);
        }
      }
      const int c0 = kv_col_base + sub * 2;
      sS[warp][grp][c0] = sd0;
      sS[warp][grp][c0 + 1] = sd1;
      sS[warp][grp + 8][c0] = sd2;
      sS[warp][grp + 8][c0 + 1] = sd3;
    }
    __syncthreads();

    if (tid < BQ * 8) {
      const int r = tid >> 3;
      const int g4 = tid & 7;
      const int q_cur = cur_pos0 + q_base + r;
      const bool row_valid = (q_base + r) < P;
      for (int j = 0; j < 4; ++j) {
        const int c = g4 * 4 + j;
        const int kv_pos = kv_base + c;
        if (row_valid && c < kv_len && kv_pos <= q_cur) {
          sS[0][r][c] = (sS[0][r][c] + sS[1][r][c] + sS[2][r][c] + sS[3][r][c]) * scale;
        } else {
          sS[0][r][c] = -1e30f;
        }
      }
    }
    __syncthreads();

    const int r = warp * 4 + (lane >> 3);
    const int col8 = lane & 7;
    if (r < BQ) {
      if (q_base + r < P) {
        const unsigned sub8_mask = 0xffu << ((lane >> 3) * 8);
        float m_local = -1e30f;
        for (int c = col8; c < kv_len; c += 8) {
          m_local = fmaxf(m_local, sS[0][r][c]);
        }
        m_local = fmaxf(m_local, __shfl_xor_sync(sub8_mask, m_local, 4));
        m_local = fmaxf(m_local, __shfl_xor_sync(sub8_mask, m_local, 2));
        m_local = fmaxf(m_local, __shfl_xor_sync(sub8_mask, m_local, 1));
        const float m_old = s_m[r];
        const float m_new = fmaxf(m_old, m_local);
        const float corr = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        float l_local = 0.0f;
        for (int c = col8; c < kv_len; c += 8) {
          const float w = (sS[0][r][c] > -1e29f) ? expf(sS[0][r][c] - m_new) : 0.0f;
          sP[r][c] = qwen4_f32_to_kv16<KV_MODE>(w);
          l_local += w;
        }
        for (int c = kv_len + col8; c < BKV; c += 8) {
          sP[r][c] = 0u;
        }
        l_local += __shfl_xor_sync(sub8_mask, l_local, 4);
        l_local += __shfl_xor_sync(sub8_mask, l_local, 2);
        l_local += __shfl_xor_sync(sub8_mask, l_local, 1);
        if (col8 == 0) {
          s_m[r] = m_new;
          s_l[r] = s_l[r] * corr + l_local;
          s_corr[r] = corr;
        }
      } else if (col8 == 0) {
        s_corr[r] = 1.0f;
        for (int c = 0; c < BKV; ++c) sP[r][c] = 0u;
      }
    }

    for (int idx = tid; idx < BKV * 32; idx += 128) {
      const int row = idx >> 5;
      const int col8 = (idx & 31) << 3;
      uint4 *dst4 = reinterpret_cast<uint4 *>(&sKV[row][col8]);
      if (row < kv_len) {
        const size_t src_off = (size_t)(kv_base + row) * kv_dim + (size_t)kvh * 256 + col8;
        *dst4 = *reinterpret_cast<const uint4 *>(v_cache + src_off);
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const float corr0 = s_corr[grp];
    const float corr1 = s_corr[grp + 8];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o_acc[nd][0] *= corr0;
      o_acc[nd][1] *= corr0;
      o_acc[nd][2] *= corr1;
      o_acc[nd][3] *= corr1;
    }

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int k0 = kt * 16 + sub * 2;
      const int k1 = k0 + 8;
      const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sP[grp][k0]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sP[grp + 8][k0]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sP[grp][k1]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sP[grp + 8][k1]);
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int d_col = warp_d + nd * 8 + grp;
        const uint32_t b0 = qwen4_pf_pack2_kv16<KV_MODE>(sKV[k0][d_col], sKV[k0 + 1][d_col]);
        const uint32_t b1 = qwen4_pf_pack2_kv16<KV_MODE>(sKV[k1][d_col], sKV[k1 + 1][d_col]);
        if constexpr (KV_MODE == 1) {
          qwen4_pf_mma_m16n8k16_f16(
              o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
              a0, a1, a2, a3, b0, b1);
        } else {
          qwen4_pf_mma_m16n8k16_bf16(
              o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
              a0, a1, a2, a3, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (s_l[grp] > 0.0f) ? (1.0f / s_l[grp]) : 0.0f;
  const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (1.0f / s_l[grp + 8]) : 0.0f;
  const int r0 = q_base + grp;
  const int r1 = q_base + grp + 8;
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    const int d0 = warp_d + nd * 8 + sub * 2;
    if (r0 < P) {
      const size_t o_off0 = ((size_t)r0 * n_heads + h) * 256 + d0;
      float v0 = o_acc[nd][0] * inv_l0;
      float v1 = o_acc[nd][1] * inv_l0;
      if (output_gate && gate_buf) {
        v0 *= qwen4_pf_sigmoid(gate_buf[o_off0]);
        v1 *= qwen4_pf_sigmoid(gate_buf[o_off0 + 1]);
      }
      attn_out[o_off0] = v0;
      attn_out[o_off0 + 1] = v1;
    }
    if (r1 < P) {
      const size_t o_off1 = ((size_t)r1 * n_heads + h) * 256 + d0;
      float v2 = o_acc[nd][2] * inv_l1;
      float v3 = o_acc[nd][3] * inv_l1;
      if (output_gate && gate_buf) {
        v2 *= qwen4_pf_sigmoid(gate_buf[o_off1]);
        v3 *= qwen4_pf_sigmoid(gate_buf[o_off1 + 1]);
      }
      attn_out[o_off1] = v2;
      attn_out[o_off1 + 1] = v3;
    }
  }
}

__global__ void k_qwen4moe_qsa_indexer_split_qk_f32(
    const float *__restrict__ qk_batch, float *__restrict__ q_out, float *__restrict__ k_out,
    int P, int q_dim, int k_dim) {
  const int stride = q_dim + k_dim;
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int total = P * stride;
  if (idx >= total) return;
  const int t = idx / stride;
  const int c = idx - t * stride;
  if (c < q_dim) {
    q_out[(size_t)t * q_dim + c] = qk_batch[idx];
  } else {
    k_out[(size_t)t * k_dim + (c - q_dim)] = qk_batch[idx];
  }
}

extern "C" int fcuda_qwen4moe_qsa_indexer_split_qk_f32(
    const float *qk_batch, float *q_out, float *k_out, int P, int q_dim, int k_dim) {
  if (!qk_batch || !q_out || !k_out || P <= 0 || q_dim <= 0 || k_dim <= 0) return -1;
  const int total = P * (q_dim + k_dim);
  k_qwen4moe_qsa_indexer_split_qk_f32<<<(total + 255) / 256, 256, 0, g_stream>>>(qk_batch, q_out, k_out, P, q_dim, k_dim);
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_qsa_indexer_prep_q_batch_f32(
    const float *__restrict__ idx_q_in, const float *__restrict__ q_norm_w, float *__restrict__ idx_q_rot,
    int P, int idx_n_heads, int idx_hdim, int rotary_dim, double theta, int pos0, float eps, int gain1p) {
  const int h = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (h >= idx_n_heads || t >= P) return;
  const int tid = (int)threadIdx.x;
  const size_t off = ((size_t)t * idx_n_heads + h) * idx_hdim;
  const float *src = idx_q_in + off;
  float *dst = idx_q_rot + off;
  __shared__ float sh[256];
  __shared__ float sred[256];
  const float v = (tid < idx_hdim) ? src[tid] : 0.0f;
  sred[tid] = v * v;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (tid < o) sred[tid] += sred[tid + o];
    __syncthreads();
  }
  const float inv = rsqrtf(sred[0] / (float)idx_hdim + eps);
  if (tid < idx_hdim) {
    float gw = 1.0f;
    if (q_norm_w) gw = gain1p ? (1.0f + q_norm_w[tid]) : q_norm_w[tid];
    sh[tid] = v * inv * gw;
  }
  __syncthreads();
  const int half_rot = rotary_dim / 2;
  if (tid < half_rot) {
    const double freq = 1.0 / pow(theta, (double)(2 * tid) / (double)rotary_dim);
    const double ang = (double)(pos0 + t) * freq;
    const double c = cos(ang);
    const double s = sin(ang);
    const double x0 = (double)sh[tid];
    const double x1 = (double)sh[tid + half_rot];
    sh[tid] = (float)(x0 * c - x1 * s);
    sh[tid + half_rot] = (float)(x1 * c + x0 * s);
  }
  __syncthreads();
  if (tid < idx_hdim) dst[tid] = sh[tid];
}

__global__ void k_qwen4moe_qsa_indexer_pool_range_f32(
    const float *__restrict__ raw_idx_k, const float *__restrict__ k_norm_w,
    float *__restrict__ pool_k,
    int g_start, int g_count, int ratio, int idx_hdim, int rotary_dim,
    double theta, float eps, int gain1p) {
  const int g = g_start + (int)blockIdx.x;
  if ((int)blockIdx.x >= g_count) return;
  const int tid = (int)threadIdx.x;
  __shared__ float sh[256];
  __shared__ float sred[256];
  float acc = 0.0f;
  if (tid < idx_hdim) {
    const float inv_r = 1.0f / (float)ratio;
    const int base = g * ratio;
    for (int t = 0; t < ratio; ++t) {
      acc += raw_idx_k[(size_t)(base + t) * idx_hdim + tid] * inv_r;
    }
  }
  sred[tid] = acc * acc;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) sred[tid] += sred[tid + off];
    __syncthreads();
  }
  const float inv = rsqrtf(sred[0] / (float)idx_hdim + eps);
  if (tid < idx_hdim) {
    float gw = 1.0f;
    if (k_norm_w) gw = gain1p ? (1.0f + k_norm_w[tid]) : k_norm_w[tid];
    sh[tid] = acc * inv * gw;
  }
  __syncthreads();
  const int half_rot = rotary_dim / 2;
  if (tid < half_rot) {
    const double freq = 1.0 / pow(theta, (double)(2 * tid) / (double)rotary_dim);
    const double ang = (double)(g * ratio) * freq;
    const double c = cos(ang);
    const double s = sin(ang);
    const double x0 = (double)sh[tid];
    const double x1 = (double)sh[tid + half_rot];
    sh[tid] = (float)(x0 * c - x1 * s);
    sh[tid + half_rot] = (float)(x1 * c + x0 * s);
  }
  __syncthreads();
  if (tid < idx_hdim) {
    pool_k[(size_t)g * idx_hdim + tid] = sh[tid];
  }
}

extern "C" int fcuda_qwen4moe_qsa_indexer_prefill_f32(
    const float *idx_k_batch, const float *k_norm_w,
    float *raw_idx_k_cache, float *pool_k_cache,
    int P, int cur_pos0, int ratio, int idx_hdim, int rotary_dim,
    double theta, float eps, int gain1p) {
  if (!idx_k_batch || !raw_idx_k_cache || !pool_k_cache || P <= 0 || cur_pos0 < 0 || ratio <= 0 || idx_hdim <= 0 || idx_hdim > 256) return -1;
  cudaError_t ce = cudaMemcpyAsync(raw_idx_k_cache + (size_t)cur_pos0 * idx_hdim, idx_k_batch,
                                   (size_t)P * (size_t)idx_hdim * sizeof(float), cudaMemcpyDeviceToDevice, g_stream);
  if (ce != cudaSuccess) return (int)ce;
  const int g_before = cur_pos0 / ratio;
  const int g_after = (cur_pos0 + P) / ratio;
  const int g_count = g_after - g_before;
  if (g_count <= 0) return 0;
  int threads = 32;
  while (threads < idx_hdim && threads < 256) threads <<= 1;
  k_qwen4moe_qsa_indexer_pool_range_f32<<<g_count, threads, 0, g_stream>>>(
      raw_idx_k_cache, k_norm_w, pool_k_cache, g_before, g_count, ratio, idx_hdim, rotary_dim, theta, eps, gain1p);
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_qsa_indexer_tile_select_f32(
    const float *__restrict__ idx_q_rot, const float *__restrict__ pool_k,
    float *__restrict__ tile_scores_all, int *__restrict__ tile_blk_list, int *__restrict__ tile_blk_cnt,
    int P, int cur_pos0, int idx_n_heads, int idx_hdim, int ratio, int budget, int n_pools_stride, int max_blocks) {
  const int qt = (int)blockIdx.x;
  const int q_base = qt * 16;
  if (q_base >= P) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_end = (q_base + 16 < P) ? (q_base + 16) : P;
  const int q_cnt = q_end - q_base;
  const int max_kv = cur_pos0 + q_end;
  const int n_pools_tile = max_kv / ratio;
  const int tail_start = n_pools_tile * ratio;
  const int tail_cnt = max_kv - tail_start;
  int rem_budget = budget - tail_cnt;
  if (rem_budget < ratio) rem_budget = ratio;
  int top_groups = rem_budget / ratio;
  if (top_groups < 1) top_groups = 1;
  const int n_blocks = (max_kv + 31) / 32;
  int *blk_out = tile_blk_list + (size_t)qt * max_blocks;

  if (n_pools_tile <= top_groups || n_pools_tile == 0) {
    for (int b = tid; b < n_blocks; b += 256) blk_out[b] = b;
    if (tid == 0) tile_blk_cnt[qt] = n_blocks;
    return;
  }

  float *scores = tile_scores_all + (size_t)qt * n_pools_stride;
  const float scale = rsqrtf((float)idx_hdim);
  const int q_stride = idx_n_heads * idx_hdim;
  const int q_total = q_cnt * q_stride;
  __shared__ float s_q[8192];
  const bool use_sq = (q_total <= 8192);
  if (use_sq) {
    const float *q_src = idx_q_rot + (size_t)q_base * q_stride;
    for (int i = tid; i < q_total; i += 256) s_q[i] = q_src[i];
    __syncthreads();
  }
  float local_hi = -1e30f;
  float local_lo = 1e30f;
  for (int g = tid; g < n_pools_tile; g += 256) {
    const float *kr = pool_k + (size_t)g * idx_hdim;
    float best = 0.0f;
    for (int r = 0; r < q_cnt; ++r) {
      float total = 0.0f;
      const float *qbase = use_sq ? (s_q + (size_t)r * q_stride) : (idx_q_rot + (size_t)(q_base + r) * q_stride);
      for (int h = 0; h < idx_n_heads; ++h) {
        const float *qr = qbase + (size_t)h * idx_hdim;
        float dot = 0.0f;
        for (int d = 0; d < idx_hdim; ++d) dot += qr[d] * kr[d];
        const float s = dot * scale;
        if (s > 0.0f) total += s;
      }
      if (r == 0 || total > best) best = total;
    }
    scores[g] = best;
    if (best > local_hi) local_hi = best;
    if (best < local_lo) local_lo = best;
  }

  __shared__ float s_hi[256];
  __shared__ float s_lo[256];
  s_hi[tid] = local_hi;
  s_lo[tid] = local_lo;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) {
      s_hi[tid] = fmaxf(s_hi[tid], s_hi[tid + off]);
      s_lo[tid] = fminf(s_lo[tid], s_lo[tid + off]);
    }
    __syncthreads();
  }
  const float hi = s_hi[0];
  const float lo = s_lo[0];

  __shared__ float s_thresh;
  __shared__ float s_ref_lo;
  __shared__ float s_ref_hi;
  __shared__ int s_ref_need;
  if (hi <= lo) {
    if (tid == 0) s_thresh = hi;
  } else {
    __shared__ int s_hist[256];
    s_hist[tid] = 0;
    __syncthreads();
    const float inv_span = 255.0f / (hi - lo);
    for (int g = tid; g < n_pools_tile; g += 256) {
      int bin = (int)((scores[g] - lo) * inv_span);
      if (bin < 0) bin = 0;
      if (bin > 255) bin = 255;
      atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int cum = 0;
      int thr_bin = 0;
      for (int b = 255; b >= 0; --b) {
        if (cum + s_hist[b] >= top_groups) {
          thr_bin = b;
          break;
        }
        cum += s_hist[b];
      }
      const float step = (hi - lo) / 255.0f;
      s_ref_lo = lo + (float)thr_bin * step;
      s_ref_hi = (thr_bin == 255) ? hi : (lo + (float)(thr_bin + 1) * step);
      s_ref_need = top_groups - cum;
      if (s_ref_need < 1) s_ref_need = 1;
      s_thresh = s_ref_lo;
    }
    __syncthreads();
    if (s_ref_hi > s_ref_lo) {
      s_hist[tid] = 0;
      __syncthreads();
      const float rlo = s_ref_lo;
      const float rhi = s_ref_hi;
      const float rinv = 255.0f / (rhi - rlo);
      for (int g = tid; g < n_pools_tile; g += 256) {
        const float sc = scores[g];
        if (sc >= rlo && sc <= rhi) {
          int bin = (int)((sc - rlo) * rinv);
          if (bin < 0) bin = 0;
          if (bin > 255) bin = 255;
          atomicAdd(&s_hist[bin], 1);
        }
      }
      __syncthreads();
      if (tid == 0) {
        int cum = 0;
        int thr_bin = 0;
        for (int b = 255; b >= 0; --b) {
          cum += s_hist[b];
          if (cum >= s_ref_need) {
            thr_bin = b;
            break;
          }
        }
        s_thresh = rlo + ((float)thr_bin / rinv);
      }
    }
  }
  __syncthreads();

  const float thresh = s_thresh;
  const int local_start = (cur_pos0 + q_base > 128) ? (cur_pos0 + q_base - 128) : 0;
  __shared__ int s_warp_cnt[8];
  __shared__ int s_carry;
  if (tid == 0) s_carry = 0;
  __syncthreads();

  for (int base = 0; base < n_blocks; base += 256) {
    const int b = base + tid;
    int keep = 0;
    if (b < n_blocks) {
      const int tok0 = b * 32;
      const int tok1 = (tok0 + 32 < max_kv) ? (tok0 + 32) : max_kv;
      if (b == 0 || tok1 > tail_start || tok1 > local_start) {
        keep = 1;
      } else {
        const int g0 = tok0 / ratio;
        const int g1 = (tok1 + ratio - 1) / ratio;
        for (int g = g0; g < g1 && g < n_pools_tile; ++g) {
          if (scores[g] >= thresh) {
            keep = 1;
            break;
          }
        }
      }
    }
    const unsigned mask = __ballot_sync(0xffffffff, keep != 0);
    const int lane_off = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    if (warp == 0) {
      int wc = (lane < 8) ? s_warp_cnt[lane] : 0;
      for (int off = 1; off < 8; off <<= 1) {
        const int ow = __shfl_up_sync(0xffffffff, wc, off);
        if (lane >= off) wc += ow;
      }
      if (lane < 8) s_warp_cnt[lane] = wc;
    }
    __syncthreads();
    const int warp_base = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
    if (keep) {
      blk_out[s_carry + warp_base + lane_off] = b;
    }
    __syncthreads();
    if (tid == 0) s_carry += s_warp_cnt[7];
    __syncthreads();
  }
  if (tid == 0) tile_blk_cnt[qt] = s_carry;
}

extern "C" int fcuda_qwen4moe_qsa_prefill_flash_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf_batch, float *gate_buf_batch, float *k_cache, float *v_cache, float *attn_out,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int cur_pos0, int max_pos, float eps, int gain1p, int output_gate) {
  if (!q_raw || !k_in || !v_in || !q_buf_batch || !k_cache || !v_cache || !attn_out) return -1;
  const int kv_mode = (head_dim >> 16) & 3;
  head_dim = head_dim & 0xFFFF;
  if (P <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || cur_pos0 < 0 || cur_pos0 + P > max_pos) return -1;
  if (head_dim != 256 || !qwen4_pf_device_supports_sm80()) {
    return fcuda_qwen4moe_qsa_prefill_f32(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf_batch, gate_buf_batch, k_cache, v_cache, attn_out,
        P, n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos0, (kv_mode << 16), 0, cur_pos0, max_pos, eps, gain1p, output_gate);
  }
  int threads = 32;
  while (threads < head_dim && threads < 256) threads <<= 1;
  const int q_tiles = (P + 15) / 16;
  if (kv_mode == 1) {
    uint16_t *kc16 = (uint16_t *)k_cache;
    uint16_t *vc16 = (uint16_t *)v_cache;
    k_qwen4moe_qsa_prep_batch_half_flash<1><<<dim3(n_heads + n_kv_heads, P), threads, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf_batch, gate_buf_batch, kc16, vc16,
        P, n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos0, cur_pos0, eps, gain1p, output_gate);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    k_qwen4moe_qsa_flash_prefill_mma_hd256_half<1><<<dim3(n_heads, q_tiles), 128, 0, g_stream>>>(
        q_buf_batch, gate_buf_batch, kc16, vc16, nullptr, nullptr, 0,
        attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
    return (int)cudaGetLastError();
  }
  if (kv_mode == 2) {
    uint16_t *kc16 = (uint16_t *)k_cache;
    uint16_t *vc16 = (uint16_t *)v_cache;
    k_qwen4moe_qsa_prep_batch_half_flash<2><<<dim3(n_heads + n_kv_heads, P), threads, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf_batch, gate_buf_batch, kc16, vc16,
        P, n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos0, cur_pos0, eps, gain1p, output_gate);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    k_qwen4moe_qsa_flash_prefill_mma_hd256_half<2><<<dim3(n_heads, q_tiles), 128, 0, g_stream>>>(
        q_buf_batch, gate_buf_batch, kc16, vc16, nullptr, nullptr, 0,
        attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
    return (int)cudaGetLastError();
  }
  k_qwen4moe_qsa_prep_batch_f32_flash<<<dim3(n_heads + n_kv_heads, P), threads, 0, g_stream>>>(
      q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf_batch, gate_buf_batch, k_cache, v_cache,
      P, n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos0, cur_pos0, eps, gain1p, output_gate);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (fcuda_hotreload_try_qwen4_qsa_flash_prefill(
          q_buf_batch, gate_buf_batch, k_cache, v_cache, nullptr, nullptr, 0,
          attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate)) {
    return (int)cudaGetLastError();
  }
  k_qwen4moe_qsa_flash_prefill_mma_hd256_f32<<<dim3(n_heads, q_tiles), 128, 0, g_stream>>>(
      q_buf_batch, gate_buf_batch, k_cache, v_cache, nullptr, nullptr, 0,
      attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_qsa_prefill_sparse_mma_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf_batch, float *gate_buf_batch, float *k_cache, float *v_cache, float *attn_out,
    const float *idx_q_batch, const float *idx_q_norm_w, const float *pool_k_cache,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int cur_pos0, int max_pos, float eps, int gain1p, int output_gate,
    int idx_n_heads, int idx_hdim, int idx_rotary_dim, double idx_theta, int ratio, int budget) {
  if (!q_raw || !k_in || !v_in || !q_buf_batch || !k_cache || !v_cache || !attn_out) return -1;
  const int kv_mode = (head_dim >> 16) & 3;
  head_dim = head_dim & 0xFFFF;
  if (P <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256 || !qwen4_pf_device_supports_sm80() || cur_pos0 < 0 || cur_pos0 + P > max_pos) {
    return -2;
  }
  int threads = 32;
  while (threads < head_dim && threads < 256) threads <<= 1;
  if (kv_mode == 1) {
    k_qwen4moe_qsa_prep_batch_half_flash<1><<<dim3(n_heads + n_kv_heads, P), threads, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf_batch, gate_buf_batch, (uint16_t *)k_cache, (uint16_t *)v_cache,
        P, n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos0, cur_pos0, eps, gain1p, output_gate);
  } else if (kv_mode == 2) {
    k_qwen4moe_qsa_prep_batch_half_flash<2><<<dim3(n_heads + n_kv_heads, P), threads, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf_batch, gate_buf_batch, (uint16_t *)k_cache, (uint16_t *)v_cache,
        P, n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos0, cur_pos0, eps, gain1p, output_gate);
  } else {
    k_qwen4moe_qsa_prep_batch_f32_flash<<<dim3(n_heads + n_kv_heads, P), threads, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf_batch, gate_buf_batch, k_cache, v_cache,
        P, n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos0, cur_pos0, eps, gain1p, output_gate);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  const int q_tiles = (P + 15) / 16;
  const int *blk_list = nullptr;
  const int *blk_cnt = nullptr;
  int max_blocks = 0;
  if (idx_q_batch && pool_k_cache && budget > 0 && ratio > 0 && cur_pos0 + P > budget && idx_n_heads > 0 && idx_hdim > 0 && idx_hdim <= 256) {
    const int max_kv_all = cur_pos0 + P;
    const int n_pools_all = max_kv_all / ratio;
    max_blocks = (max_kv_all + 31) / 32;
    int rc = qwen4_pf_ensure_qsa_sparse_scratch(P, q_tiles, idx_n_heads, idx_hdim, n_pools_all > 0 ? n_pools_all : 1, max_blocks);
    if (rc != 0) return rc;
    int ithreads = 32;
    while (ithreads < idx_hdim && ithreads < 256) ithreads <<= 1;
    k_qwen4moe_qsa_indexer_prep_q_batch_f32<<<dim3(idx_n_heads, P), ithreads, 0, g_stream>>>(
        idx_q_batch, idx_q_norm_w, g_qwen4_pf_qsa_sp_qrot,
        P, idx_n_heads, idx_hdim, idx_rotary_dim, idx_theta, pos0, eps, gain1p);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    k_qwen4moe_qsa_indexer_tile_select_f32<<<q_tiles, 256, 0, g_stream>>>(
        g_qwen4_pf_qsa_sp_qrot, pool_k_cache, g_qwen4_pf_qsa_sp_scores, g_qwen4_pf_qsa_sp_blk_list, g_qwen4_pf_qsa_sp_blk_cnt,
        P, cur_pos0, idx_n_heads, idx_hdim, ratio, budget, n_pools_all > 0 ? n_pools_all : 1, max_blocks);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    blk_list = g_qwen4_pf_qsa_sp_blk_list;
    blk_cnt = g_qwen4_pf_qsa_sp_blk_cnt;
  }

  if (kv_mode == 1) {
    k_qwen4moe_qsa_flash_prefill_mma_hd256_half<1><<<dim3(n_heads, q_tiles), 128, 0, g_stream>>>(
        q_buf_batch, gate_buf_batch, (const uint16_t *)k_cache, (const uint16_t *)v_cache,
        blk_list, blk_cnt, max_blocks,
        attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
    return (int)cudaGetLastError();
  }
  if (kv_mode == 2) {
    k_qwen4moe_qsa_flash_prefill_mma_hd256_half<2><<<dim3(n_heads, q_tiles), 128, 0, g_stream>>>(
        q_buf_batch, gate_buf_batch, (const uint16_t *)k_cache, (const uint16_t *)v_cache,
        blk_list, blk_cnt, max_blocks,
        attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
    return (int)cudaGetLastError();
  }
  if (fcuda_hotreload_try_qwen4_qsa_flash_prefill(
          q_buf_batch, gate_buf_batch, k_cache, v_cache, blk_list, blk_cnt, max_blocks,
          attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate)) {
    return (int)cudaGetLastError();
  }
  k_qwen4moe_qsa_flash_prefill_mma_hd256_f32<<<dim3(n_heads, q_tiles), 128, 0, g_stream>>>(
      q_buf_batch, gate_buf_batch, k_cache, v_cache,
      blk_list, blk_cnt, max_blocks,
      attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
  return (int)cudaGetLastError();
}

static float *g_qwen4_pf_gdn_conv = nullptr;
static size_t g_qwen4_pf_gdn_conv_cap = 0;
static float *g_qwen4_pf_gdn_q = nullptr;
static float *g_qwen4_pf_gdn_k = nullptr;
static size_t g_qwen4_pf_gdn_qk_cap = 0;
static float *g_qwen4_pf_gdn_beta = nullptr;
static float *g_qwen4_pf_gdn_logd = nullptr;
static size_t g_qwen4_pf_gdn_bd_cap = 0;
static float *g_qwen4_pf_gdn_wy_W = nullptr;
static float *g_qwen4_pf_gdn_wy_QK = nullptr;
static float *g_qwen4_pf_gdn_wy_ktail = nullptr;
static float *g_qwen4_pf_gdn_wy_U = nullptr;
static float *g_qwen4_pf_gdn_wy_gpref = nullptr;
static size_t g_qwen4_pf_gdn_wy_wk_cap = 0;
static size_t g_qwen4_pf_gdn_wy_qk_cap = 0;
static size_t g_qwen4_pf_gdn_wy_u_cap = 0;
static size_t g_qwen4_pf_gdn_wy_gp_cap = 0;

static int qwen4_pf_ensure_gdn_wy_scratch(int num_chunks, int n_v_heads, int v_dim) {
  const size_t wk_bytes = (size_t)num_chunks * (size_t)n_v_heads * 64 * 128 * sizeof(float);
  const size_t qk_bytes = (size_t)num_chunks * (size_t)n_v_heads * 64 * 64 * sizeof(float);
  const size_t u_bytes = (size_t)num_chunks * (size_t)n_v_heads * 64 * (size_t)v_dim * sizeof(float);
  const size_t gp_bytes = (size_t)num_chunks * (size_t)n_v_heads * 64 * sizeof(float);
  if (!g_qwen4_pf_gdn_wy_W || !g_qwen4_pf_gdn_wy_ktail || wk_bytes > g_qwen4_pf_gdn_wy_wk_cap) {
    g_qwen4_pf_gdn_wy_wk_cap = 0;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_gdn_wy_W, wk_bytes, TRANTOR_ALLOC_SITE("qwen4-gdn-wy-w"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_gdn_wy_ktail, wk_bytes, TRANTOR_ALLOC_SITE("qwen4-gdn-wy-ktail"))) return rc;
    g_qwen4_pf_gdn_wy_wk_cap = wk_bytes;
  }
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_gdn_wy_QK, &g_qwen4_pf_gdn_wy_qk_cap, qk_bytes, TRANTOR_ALLOC_SITE("qwen4-gdn-wy-qk"))) return rc;
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_gdn_wy_U, &g_qwen4_pf_gdn_wy_u_cap, u_bytes, TRANTOR_ALLOC_SITE("qwen4-gdn-wy-u"))) return rc;
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_gdn_wy_gpref, &g_qwen4_pf_gdn_wy_gp_cap, gp_bytes, TRANTOR_ALLOC_SITE("qwen4-gdn-wy-gp"))) return rc;
  return 0;
}

static int qwen4_pf_ensure_gdn_prefill_scratch(int P, int conv_dim, int k_total, int n_v_heads) {
  const size_t need_conv = (size_t)P * (size_t)conv_dim * sizeof(float);
  const size_t need_qk = (size_t)P * (size_t)k_total * sizeof(float);
  const size_t need_bd = (size_t)P * (size_t)n_v_heads * sizeof(float);
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_gdn_conv, &g_qwen4_pf_gdn_conv_cap, need_conv, TRANTOR_ALLOC_SITE("qwen4-gdn-p-conv"))) return rc;
  if (!g_qwen4_pf_gdn_q || !g_qwen4_pf_gdn_k || need_qk > g_qwen4_pf_gdn_qk_cap) {
    g_qwen4_pf_gdn_qk_cap = 0;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_gdn_q, need_qk, TRANTOR_ALLOC_SITE("qwen4-gdn-p-q"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_gdn_k, need_qk, TRANTOR_ALLOC_SITE("qwen4-gdn-p-k"))) return rc;
    g_qwen4_pf_gdn_qk_cap = need_qk;
  }
  if (!g_qwen4_pf_gdn_beta || !g_qwen4_pf_gdn_logd || need_bd > g_qwen4_pf_gdn_bd_cap) {
    g_qwen4_pf_gdn_bd_cap = 0;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_gdn_beta, need_bd, TRANTOR_ALLOC_SITE("qwen4-gdn-p-beta"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_gdn_logd, need_bd, TRANTOR_ALLOC_SITE("qwen4-gdn-p-logd"))) return rc;
    g_qwen4_pf_gdn_bd_cap = need_bd;
  }
  return 0;
}

__global__ void k_qwen4moe_gdn_conv_panel_f32(
    const float *__restrict__ qkvz, const float *__restrict__ conv_w,
    const float *__restrict__ conv_ring, float *__restrict__ conv_out,
    int P, int conv_dim, int qkvz_stride, int conv_k, int ring_len) {
  const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int t = (int)blockIdx.y;
  if (c >= conv_dim || t >= P) return;
  const float *cw = conv_w + (size_t)c * conv_k;
  const int hist_needed = conv_k - 1;
  float acc = 0.0f;
  for (int j = 0; j < conv_k; ++j) {
    const int src_t = t - (hist_needed - j);
    float val = 0.0f;
    if (src_t >= 0) {
      val = qkvz[(size_t)src_t * qkvz_stride + c];
    } else {
      const int hp = ring_len + src_t;
      if (hp >= 0 && hp < ring_len) {
        val = conv_ring[(size_t)hp * conv_dim + c];
      }
    }
    acc += cw[j] * val;
  }
  conv_out[(size_t)t * conv_dim + c] = qwen4_pf_silu(acc);
}

__global__ void k_qwen4moe_gdn_conv_ring_update_f32(
    const float *__restrict__ qkvz, float *__restrict__ conv_ring,
    int P, int conv_dim, int qkvz_stride, int conv_k, int ring_len) {
  const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (c >= conv_dim) return;
  const int hist_needed = conv_k - 1;
  if (hist_needed <= 0) return;
  int new_len = ring_len + P;
  if (new_len > hist_needed) new_len = hist_needed;
  float tmp[8];
  for (int slot = 0; slot < new_len; ++slot) {
    const int src_t = P - new_len + slot;
    if (src_t >= 0) {
      tmp[slot] = qkvz[(size_t)src_t * qkvz_stride + c];
    } else {
      tmp[slot] = conv_ring[(size_t)(ring_len + src_t) * conv_dim + c];
    }
  }
  for (int slot = 0; slot < new_len; ++slot) {
    conv_ring[(size_t)slot * conv_dim + c] = tmp[slot];
  }
}

__global__ void k_qwen4moe_gdn_qknorm_panel_f32(
    const float *__restrict__ conv_out, float *__restrict__ q_norm, float *__restrict__ k_norm,
    int P, int conv_dim, int n_k_heads, int k_dim, float eps) {
  const int kh = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (kh >= n_k_heads || t >= P) return;
  const int d = (int)threadIdx.x;
  const int k_total = n_k_heads * k_dim;
  const float *q_src = conv_out + (size_t)t * conv_dim + (size_t)kh * k_dim;
  const float *k_src = conv_out + (size_t)t * conv_dim + (size_t)k_total + (size_t)kh * k_dim;
  __shared__ float sred[256];
  const float qv = (d < k_dim) ? q_src[d] : 0.0f;
  const float kv = (d < k_dim) ? k_src[d] : 0.0f;
  sred[d] = qv * qv;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (d < off) sred[d] += sred[d + off];
    __syncthreads();
  }
  const float q_inv = rsqrtf(sred[0] + eps) * rsqrtf((float)k_dim);
  if (d < k_dim) q_norm[((size_t)t * n_k_heads + kh) * k_dim + d] = qv * q_inv;
  __syncthreads();
  sred[d] = kv * kv;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (d < off) sred[d] += sred[d + off];
    __syncthreads();
  }
  const float k_inv = rsqrtf(sred[0] + eps);
  if (d < k_dim) k_norm[((size_t)t * n_k_heads + kh) * k_dim + d] = kv * k_inv;
}

__global__ void k_qwen4moe_gdn_gate_panel_f32(
    const float *__restrict__ ba, const float *__restrict__ a_log, const float *__restrict__ dt_bias,
    float *__restrict__ beta_out, float *__restrict__ log_decay_out,
    int P, int n_v_heads) {
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int total = P * n_v_heads;
  if (idx >= total) return;
  const int t = idx / n_v_heads;
  const int h = idx - t * n_v_heads;
  const float *bt = ba + (size_t)t * (2 * n_v_heads);
  beta_out[idx] = qwen4_pf_sigmoid(bt[h]);
  const float aa = expf(a_log[h]);
  const float ax = bt[n_v_heads + h] + dt_bias[h];
  const float dt = (ax > 20.0f) ? ax : log1pf(expf(ax));
  log_decay_out[idx] = -aa * dt;
}

__global__ void __launch_bounds__(128) k_qwen4moe_gdn_wy_prep_mma_f32(
    const float *__restrict__ conv_out, const float *__restrict__ q_norm, const float *__restrict__ k_norm,
    const float *__restrict__ beta, const float *__restrict__ log_decay,
    float *__restrict__ wy_W, float *__restrict__ wy_QK, float *__restrict__ wy_ktail,
    float *__restrict__ wy_U, float *__restrict__ wy_gpref,
    int P, int conv_dim, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int tiled_v_heads) {
  constexpr int T = 64;
  constexpr int K_PAD = 128;
  constexpr int HALF_K = 64;
  const int chunk = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int num_chunks = (int)gridDim.x;
  if (chunk >= num_chunks || h >= n_v_heads) return;
  const int base = chunk * T;
  const int count = (P - base < T) ? (P - base) : T;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int k_total = n_k_heads * k_dim;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int sub = lane & 3;
  const int ch_idx = chunk * n_v_heads + h;

  __shared__ float sM[T][T + 1];
  __shared__ float sA[T][HALF_K + 1];
  __shared__ float s_gpref[T];
  __shared__ float s_beta[T];

  if (tid == 0) {
    float gsum = 0.0f;
    for (int t = 0; t < T; ++t) {
      if (t < count) {
        const size_t bd_idx = (size_t)(base + t) * n_v_heads + h;
        gsum += log_decay[bd_idx];
        s_gpref[t] = gsum;
        s_beta[t] = beta[bd_idx];
      } else {
        s_gpref[t] = gsum;
        s_beta[t] = 0.0f;
      }
      wy_gpref[(size_t)ch_idx * T + t] = s_gpref[t];
    }
  }
  __syncthreads();

  const int row0 = warp * 16 + grp;
  const int row1 = row0 + 8;

  float kk_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    kk_acc[nt][0] = 0.0f; kk_acc[nt][1] = 0.0f; kk_acc[nt][2] = 0.0f; kk_acc[nt][3] = 0.0f;
  }
  for (int kbase = 0; kbase < k_dim; kbase += HALF_K) {
    for (int x = tid; x < T * HALF_K; x += 128) {
      const int t = x / HALF_K;
      const int i = x - t * HALF_K;
      const int ki = kbase + i;
      sA[t][i] = (t < count && ki < k_dim) ? k_norm[((size_t)(base + t) * n_k_heads + kh) * k_dim + ki] : 0.0f;
    }
    __syncthreads();
    for (int nt = 0; nt < 8; ++nt) {
      const int bc = nt * 8 + grp;
      for (int kd = 0; kd < 8; ++kd) {
        const int k0 = kd * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            kk_acc[nt][0], kk_acc[nt][1], kk_acc[nt][2], kk_acc[nt][3],
            sA[row0][k0], sA[row1][k0], sA[row0][k1], sA[row1][k1],
            sA[bc][k0], sA[bc][k1]);
      }
    }
    __syncthreads();
  }
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = nt * 8 + sub * 2;
    const int c1 = c0 + 1;
    sM[row0][c0] = (c0 < row0 && row0 < count) ? (s_beta[row0] * expf(s_gpref[row0] - s_gpref[c0]) * kk_acc[nt][0]) : 0.0f;
    sM[row0][c1] = (c1 < row0 && row0 < count) ? (s_beta[row0] * expf(s_gpref[row0] - s_gpref[c1]) * kk_acc[nt][1]) : 0.0f;
    sM[row1][c0] = (c0 < row1 && row1 < count) ? (s_beta[row1] * expf(s_gpref[row1] - s_gpref[c0]) * kk_acc[nt][2]) : 0.0f;
    sM[row1][c1] = (c1 < row1 && row1 < count) ? (s_beta[row1] * expf(s_gpref[row1] - s_gpref[c1]) * kk_acc[nt][3]) : 0.0f;
  }
  __syncthreads();

  {
    const int b16 = warp * 16;
    if (lane < 16) sM[b16 + lane][b16 + lane] = 1.0f;
    __syncwarp();
    for (int i = 1; i < 16; ++i) {
      const float l_i_lane = (lane < i) ? sM[b16 + i][b16 + lane] : 0.0f;
      float sum = -l_i_lane;
      for (int m = 1; m < i; ++m) {
        const float l_im = __shfl_sync(0xffffffff, l_i_lane, m);
        if (lane < m) sum -= l_im * sM[b16 + m][b16 + lane];
      }
      if (lane < i) sM[b16 + i][b16 + lane] = sum;
      __syncwarp();
    }
    __syncthreads();

    const int pair = warp >> 1;
    const int hc = warp & 1;
    const int rb = pair * 32 + 16;
    const int cb = pair * 32;
    {
      const int d_col = cb + hc * 8 + grp;
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (int kt = 0; kt < 2; ++kt) {
        const int k0 = kt * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            t0, t1, t2, t3,
            sM[rb + grp][cb + k0], sM[rb + grp + 8][cb + k0],
            sM[rb + grp][cb + k1], sM[rb + grp + 8][cb + k1],
            sM[cb + k0][d_col], sM[cb + k1][d_col]);
      }
      const int c0 = hc * 8 + sub * 2;
      sA[pair * 16 + grp][c0] = t0;
      sA[pair * 16 + grp][c0 + 1] = t1;
      sA[pair * 16 + grp + 8][c0] = t2;
      sA[pair * 16 + grp + 8][c0 + 1] = t3;
    }
    __syncthreads();
    {
      const int d_col = hc * 8 + grp;
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
      for (int kt = 0; kt < 2; ++kt) {
        const int k0 = kt * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            b0, b1, b2, b3,
            sM[rb + grp][rb + k0], sM[rb + grp + 8][rb + k0],
            sM[rb + grp][rb + k1], sM[rb + grp + 8][rb + k1],
            sA[pair * 16 + k0][d_col], sA[pair * 16 + k1][d_col]);
      }
      const int c0 = cb + hc * 8 + sub * 2;
      sM[rb + grp][c0] = -b0;
      sM[rb + grp][c0 + 1] = -b1;
      sM[rb + grp + 8][c0] = -b2;
      sM[rb + grp + 8][c0 + 1] = -b3;
    }
    __syncthreads();

    const int wm = warp >> 1;
    const int wn = warp & 1;
    for (int nt = 0; nt < 2; ++nt) {
      const int col_base = wn * 16 + nt * 8;
      const int d_col = col_base + grp;
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (int kt = 0; kt < 4; ++kt) {
        const int k0 = kt * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            t0, t1, t2, t3,
            sM[32 + wm * 16 + grp][k0], sM[32 + wm * 16 + grp + 8][k0],
            sM[32 + wm * 16 + grp][k1], sM[32 + wm * 16 + grp + 8][k1],
            sM[k0][d_col], sM[k1][d_col]);
      }
      const int c0 = col_base + sub * 2;
      sA[wm * 16 + grp][c0] = t0;
      sA[wm * 16 + grp][c0 + 1] = t1;
      sA[wm * 16 + grp + 8][c0] = t2;
      sA[wm * 16 + grp + 8][c0 + 1] = t3;
    }
    __syncthreads();
    for (int nt = 0; nt < 2; ++nt) {
      const int col_base = wn * 16 + nt * 8;
      const int d_col = col_base + grp;
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
      for (int kt = 0; kt < 4; ++kt) {
        const int k0 = kt * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            b0, b1, b2, b3,
            sM[32 + wm * 16 + grp][32 + k0], sM[32 + wm * 16 + grp + 8][32 + k0],
            sM[32 + wm * 16 + grp][32 + k1], sM[32 + wm * 16 + grp + 8][32 + k1],
            sA[k0][d_col], sA[k1][d_col]);
      }
      const int c0 = col_base + sub * 2;
      sM[32 + wm * 16 + grp][c0] = -b0;
      sM[32 + wm * 16 + grp][c0 + 1] = -b1;
      sM[32 + wm * 16 + grp + 8][c0] = -b2;
      sM[32 + wm * 16 + grp + 8][c0 + 1] = -b3;
    }
    __syncthreads();
  }

  const float g_end = s_gpref[count - 1];
  float *w_dst = wy_W + (size_t)ch_idx * T * K_PAD;
  float *kt_dst = wy_ktail + (size_t)ch_idx * T * K_PAD;
  for (int kbase = 0; kbase < K_PAD; kbase += HALF_K) {
    for (int x = tid; x < T * HALF_K; x += 128) {
      const int t = x / HALF_K;
      const int i = x - t * HALF_K;
      const int ki = kbase + i;
      const float kv = (t < count && ki < k_dim) ? k_norm[((size_t)(base + t) * n_k_heads + kh) * k_dim + ki] : 0.0f;
      kt_dst[(size_t)t * K_PAD + ki] = (t < count && ki < k_dim) ? (kv * expf(g_end - s_gpref[t])) : 0.0f;
      sA[t][i] = (t < count && ki < k_dim) ? (kv * s_beta[t] * expf(s_gpref[t])) : 0.0f;
    }
    __syncthreads();
    for (int nt = 0; nt < 8; ++nt) {
      float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
      const int d_base = nt * 8;
      const int d_col = d_base + grp;
      for (int kt = 0; kt < 8; ++kt) {
        const int k0 = kt * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            sd0, sd1, sd2, sd3,
            sM[row0][k0], sM[row1][k0], sM[row0][k1], sM[row1][k1],
            sA[k0][d_col], sA[k1][d_col]);
      }
      const int c0 = kbase + d_base + sub * 2;
      w_dst[(size_t)row0 * K_PAD + c0] = (row0 < count) ? sd0 : 0.0f;
      w_dst[(size_t)row0 * K_PAD + c0 + 1] = (row0 < count) ? sd1 : 0.0f;
      w_dst[(size_t)row1 * K_PAD + c0] = (row1 < count) ? sd2 : 0.0f;
      w_dst[(size_t)row1 * K_PAD + c0 + 1] = (row1 < count) ? sd3 : 0.0f;
    }
    __syncthreads();
  }

  float *u_dst = wy_U + (size_t)ch_idx * T * v_dim;
  for (int v0 = 0; v0 < v_dim; v0 += HALF_K) {
    for (int x = tid; x < T * HALF_K; x += 128) {
      const int t = x / HALF_K;
      const int d = x - t * HALF_K;
      const int vd = v0 + d;
      sA[t][d] = (t < count && vd < v_dim)
          ? (s_beta[t] * conv_out[(size_t)(base + t) * conv_dim + 2 * k_total + (size_t)h * v_dim + vd])
          : 0.0f;
    }
    __syncthreads();
    for (int nt = 0; nt < 8; ++nt) {
      const int d_base = nt * 8;
      if (v0 + d_base >= v_dim) break;
      float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
      const int d_col = d_base + grp;
      for (int kt = 0; kt < 8; ++kt) {
        const int k0 = kt * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            sd0, sd1, sd2, sd3,
            sM[row0][k0], sM[row1][k0], sM[row0][k1], sM[row1][k1],
            sA[k0][d_col], sA[k1][d_col]);
      }
      const int c0 = v0 + d_base + sub * 2;
      if (c0 < v_dim) {
        u_dst[(size_t)row0 * v_dim + c0] = (row0 < count) ? sd0 : 0.0f;
        u_dst[(size_t)row1 * v_dim + c0] = (row1 < count) ? sd2 : 0.0f;
      }
      if (c0 + 1 < v_dim) {
        u_dst[(size_t)row0 * v_dim + c0 + 1] = (row0 < count) ? sd1 : 0.0f;
        u_dst[(size_t)row1 * v_dim + c0 + 1] = (row1 < count) ? sd3 : 0.0f;
      }
    }
    __syncthreads();
  }

  float qk_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    qk_acc[nt][0] = 0.0f; qk_acc[nt][1] = 0.0f; qk_acc[nt][2] = 0.0f; qk_acc[nt][3] = 0.0f;
  }
  for (int kbase = 0; kbase < k_dim; kbase += HALF_K) {
    for (int x = tid; x < T * HALF_K; x += 128) {
      const int t = x / HALF_K;
      const int i = x - t * HALF_K;
      const int ki = kbase + i;
      if (t < count && ki < k_dim) {
        const size_t src = ((size_t)(base + t) * n_k_heads + kh) * k_dim + ki;
        sA[t][i] = q_norm[src];
        sM[t][i] = k_norm[src];
      } else {
        sA[t][i] = 0.0f;
        sM[t][i] = 0.0f;
      }
    }
    __syncthreads();
    for (int nt = 0; nt < 8; ++nt) {
      const int bc = nt * 8 + grp;
      for (int kd = 0; kd < 8; ++kd) {
        const int k0 = kd * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            qk_acc[nt][0], qk_acc[nt][1], qk_acc[nt][2], qk_acc[nt][3],
            sA[row0][k0], sA[row1][k0], sA[row0][k1], sA[row1][k1],
            sM[bc][k0], sM[bc][k1]);
      }
    }
    __syncthreads();
  }

  float *qk_dst = wy_QK + (size_t)ch_idx * T * T;
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = nt * 8 + sub * 2;
    const int c1 = c0 + 1;
    qk_dst[(size_t)row0 * T + c0] = (c0 <= row0 && row0 < count) ? (expf(s_gpref[row0] - s_gpref[c0]) * qk_acc[nt][0]) : 0.0f;
    qk_dst[(size_t)row0 * T + c1] = (c1 <= row0 && row0 < count) ? (expf(s_gpref[row0] - s_gpref[c1]) * qk_acc[nt][1]) : 0.0f;
    qk_dst[(size_t)row1 * T + c0] = (c0 <= row1 && row1 < count) ? (expf(s_gpref[row1] - s_gpref[c0]) * qk_acc[nt][2]) : 0.0f;
    qk_dst[(size_t)row1 * T + c1] = (c1 <= row1 && row1 < count) ? (expf(s_gpref[row1] - s_gpref[c1]) * qk_acc[nt][3]) : 0.0f;
  }
}

__global__ void __launch_bounds__(128) k_qwen4moe_gdn_chunk_scan_mma_f32(
    const float *__restrict__ q_norm,
    const float *__restrict__ wy_W, const float *__restrict__ wy_QK, const float *__restrict__ wy_ktail,
    const float *__restrict__ wy_U, const float *__restrict__ wy_gpref,
    float *__restrict__ rec_state, float *__restrict__ readout,
    int P, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int tiled_v_heads) {
  constexpr int T = 64;
  constexpr int K_PAD = 128;
  constexpr int HALF_K = 64;
  constexpr int VT = 16;
  const int col_blocks = (v_dim + VT - 1) / VT;
  const int h = (int)blockIdx.x / col_blocks;
  if (h >= n_v_heads) return;
  const int d0 = ((int)blockIdx.x % col_blocks) * VT;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int sub = lane & 3;
  const int num_chunks = (P + T - 1) / T;

  __shared__ float sS[K_PAD][VT + 1];
  __shared__ float sU[T][VT + 1];
  __shared__ float sA[T][HALF_K + 1];
  __shared__ float s_gpref[T];

  for (int x = tid; x < K_PAD * VT; x += 128) {
    const int i = x / VT;
    const int d = x - i * VT;
    sS[i][d] = (i < k_dim && d0 + d < v_dim) ? rec_state[((size_t)h * k_dim + i) * v_dim + d0 + d] : 0.0f;
  }
  __syncthreads();

  const int row0 = warp * 16 + grp;
  const int row1 = row0 + 8;

  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    const int base = chunk * T;
    const int count = (P - base < T) ? (P - base) : T;
    const int ch_idx = chunk * n_v_heads + h;

    if (tid < T) {
      s_gpref[tid] = wy_gpref[(size_t)ch_idx * T + tid];
    }

    float ws_acc[2][4];
    ws_acc[0][0] = 0.0f; ws_acc[0][1] = 0.0f; ws_acc[0][2] = 0.0f; ws_acc[0][3] = 0.0f;
    ws_acc[1][0] = 0.0f; ws_acc[1][1] = 0.0f; ws_acc[1][2] = 0.0f; ws_acc[1][3] = 0.0f;
    const float *w_src = wy_W + (size_t)ch_idx * T * K_PAD;
    for (int kbase = 0; kbase < k_dim; kbase += HALF_K) {
      for (int x = tid; x < T * HALF_K; x += 128) {
        const int t = x / HALF_K;
        const int i = x - t * HALF_K;
        sA[t][i] = w_src[(size_t)t * K_PAD + kbase + i];
      }
      __syncthreads();
      for (int nt = 0; nt < 2; ++nt) {
        const int d_col = nt * 8 + grp;
        for (int kd = 0; kd < 8; ++kd) {
          const int k0 = kd * 8 + sub;
          const int k1 = k0 + 4;
          qwen4_pf_mma_m16n8k8_f32_emul(
              ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3],
              sA[row0][k0], sA[row1][k0], sA[row0][k1], sA[row1][k1],
              sS[kbase + k0][d_col], sS[kbase + k1][d_col]);
        }
      }
      __syncthreads();
    }

    const float *u_src = wy_U + (size_t)ch_idx * T * v_dim;
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + sub * 2;
      const int c1 = c0 + 1;
      const float u00 = (row0 < count && d0 + c0 < v_dim) ? u_src[(size_t)row0 * v_dim + d0 + c0] : 0.0f;
      const float u01 = (row0 < count && d0 + c1 < v_dim) ? u_src[(size_t)row0 * v_dim + d0 + c1] : 0.0f;
      const float u10 = (row1 < count && d0 + c0 < v_dim) ? u_src[(size_t)row1 * v_dim + d0 + c0] : 0.0f;
      const float u11 = (row1 < count && d0 + c1 < v_dim) ? u_src[(size_t)row1 * v_dim + d0 + c1] : 0.0f;
      sU[row0][c0] = (row0 < count) ? (u00 - ws_acc[nt][0]) : 0.0f;
      sU[row0][c1] = (row0 < count) ? (u01 - ws_acc[nt][1]) : 0.0f;
      sU[row1][c0] = (row1 < count) ? (u10 - ws_acc[nt][2]) : 0.0f;
      sU[row1][c1] = (row1 < count) ? (u11 - ws_acc[nt][3]) : 0.0f;
    }

    float o_acc[2][4];
    o_acc[0][0] = 0.0f; o_acc[0][1] = 0.0f; o_acc[0][2] = 0.0f; o_acc[0][3] = 0.0f;
    o_acc[1][0] = 0.0f; o_acc[1][1] = 0.0f; o_acc[1][2] = 0.0f; o_acc[1][3] = 0.0f;
    for (int kbase = 0; kbase < k_dim; kbase += HALF_K) {
      for (int x = tid; x < T * HALF_K; x += 128) {
        const int t = x / HALF_K;
        const int i = x - t * HALF_K;
        const int ki = kbase + i;
        sA[t][i] = (t < count && ki < k_dim) ? q_norm[((size_t)(base + t) * n_k_heads + kh) * k_dim + ki] : 0.0f;
      }
      __syncthreads();
      for (int nt = 0; nt < 2; ++nt) {
        const int d_col = nt * 8 + grp;
        for (int kd = 0; kd < 8; ++kd) {
          const int k0 = kd * 8 + sub;
          const int k1 = k0 + 4;
          qwen4_pf_mma_m16n8k8_f32_emul(
              o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
              sA[row0][k0], sA[row1][k0], sA[row0][k1], sA[row1][k1],
              sS[kbase + k0][d_col], sS[kbase + k1][d_col]);
        }
      }
      __syncthreads();
    }

    const float g0 = expf(s_gpref[row0]);
    const float g1 = expf(s_gpref[row1]);
    for (int nt = 0; nt < 2; ++nt) {
      o_acc[nt][0] *= g0;
      o_acc[nt][1] *= g0;
      o_acc[nt][2] *= g1;
      o_acc[nt][3] *= g1;
    }

    const float *qk_src = wy_QK + (size_t)ch_idx * T * T;
    for (int x = tid; x < T * T; x += 128) {
      const int r = x / T;
      const int c = x - r * T;
      sA[r][c] = qk_src[x];
    }
    __syncthreads();

    for (int nt = 0; nt < 2; ++nt) {
      const int d_base = nt * 8;
      const int d_col = d_base + grp;
      for (int kt = 0; kt < 8; ++kt) {
        const int k0 = kt * 8 + sub;
        const int k1 = k0 + 4;
        qwen4_pf_mma_m16n8k8_f32_emul(
            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
            sA[row0][k0], sA[row1][k0], sA[row0][k1], sA[row1][k1],
            sU[k0][d_col], sU[k1][d_col]);
      }
      const int c0 = d0 + d_base + sub * 2;
      if (row0 < count) {
        if (c0 < v_dim) readout[((size_t)(base + row0) * n_v_heads + h) * v_dim + c0] = o_acc[nt][0];
        if (c0 + 1 < v_dim) readout[((size_t)(base + row0) * n_v_heads + h) * v_dim + c0 + 1] = o_acc[nt][1];
      }
      if (row1 < count) {
        if (c0 < v_dim) readout[((size_t)(base + row1) * n_v_heads + h) * v_dim + c0] = o_acc[nt][2];
        if (c0 + 1 < v_dim) readout[((size_t)(base + row1) * n_v_heads + h) * v_dim + c0 + 1] = o_acc[nt][3];
      }
    }
    __syncthreads();

    const float gamma_chunk = expf(s_gpref[count - 1]);
    const float *kt_src = wy_ktail + (size_t)ch_idx * T * K_PAD;
    for (int kbase = 0; kbase < k_dim; kbase += HALF_K) {
      for (int x = tid; x < T * HALF_K; x += 128) {
        const int t = x / HALF_K;
        const int i = x - t * HALF_K;
        sA[t][i] = kt_src[(size_t)t * K_PAD + kbase + i];
      }
      __syncthreads();
      const int i0 = warp * 16 + grp;
      const int i1 = i0 + 8;
      for (int nt = 0; nt < 2; ++nt) {
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        const int d_base = nt * 8;
        const int d_col = d_base + grp;
        for (int kt = 0; kt < 8; ++kt) {
          const int t0 = kt * 8 + sub;
          const int t1 = t0 + 4;
          qwen4_pf_mma_m16n8k8_f32_emul(
              sd0, sd1, sd2, sd3,
              sA[t0][i0], sA[t0][i1], sA[t1][i0], sA[t1][i1],
              sU[t0][d_col], sU[t1][d_col]);
        }
        const int c0 = d_base + sub * 2;
        sS[kbase + i0][c0] = gamma_chunk * sS[kbase + i0][c0] + sd0;
        sS[kbase + i0][c0 + 1] = gamma_chunk * sS[kbase + i0][c0 + 1] + sd1;
        sS[kbase + i1][c0] = gamma_chunk * sS[kbase + i1][c0] + sd2;
        sS[kbase + i1][c0 + 1] = gamma_chunk * sS[kbase + i1][c0 + 1] + sd3;
      }
      __syncthreads();
    }
  }

  for (int x = tid; x < K_PAD * VT; x += 128) {
    const int i = x / VT;
    const int d = x - i * VT;
    if (i < k_dim && d0 + d < v_dim) {
      rec_state[((size_t)h * k_dim + i) * v_dim + d0 + d] = sS[i][d];
    }
  }
}

__global__ void k_qwen4moe_gdn_recurrent_chunked_f32(
    const float *__restrict__ conv_out, const float *__restrict__ q_norm, const float *__restrict__ k_norm,
    const float *__restrict__ beta, const float *__restrict__ log_decay,
    float *__restrict__ rec_state, float *__restrict__ readout,
    int P, int conv_dim, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int tiled_v_heads) {
  constexpr int T = kQwen4PfGDNChunkT;
  constexpr int C = kQwen4PfGDNChunkC;
  constexpr int K = kQwen4PfGDNMaxKDim;
  const int col_blocks = (v_dim + C - 1) / C;
  const int h = (int)blockIdx.x / col_blocks;
  if (h >= n_v_heads) return;
  const int d0 = ((int)blockIdx.x % col_blocks) * C;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int k_total = n_k_heads * k_dim;
  const int tid = (int)threadIdx.x;

  __shared__ float s[K * C];
  __shared__ float q[T * K];
  __shared__ float k[T * K];
  __shared__ float kk[T * T];
  __shared__ float qk[T * T];
  __shared__ float ks[T * C];
  __shared__ float qs[T * C];
  __shared__ float u[T * C];
  __shared__ float cumulative[T];
  __shared__ float tail[T];
  __shared__ float gates[T];

  for (int x = tid; x < k_dim * C; x += blockDim.x) {
    const int d = d0 + x % C;
    s[x] = (d < v_dim) ? rec_state[((size_t)h * k_dim + (x / C)) * v_dim + d] : 0.0f;
  }
  __syncthreads();

  for (int base = 0; base < P; base += T) {
    const int count = (P - base < T) ? (P - base) : T;
    for (int x = tid; x < count * k_dim; x += blockDim.x) {
      const int t = x / k_dim;
      const int i = x - t * k_dim;
      const size_t src = ((size_t)(base + t) * n_k_heads + kh) * k_dim + i;
      q[t * K + i] = q_norm[src];
      k[t * K + i] = k_norm[src];
    }
    if (tid < count) {
      float lc = 0.0f;
      float lt = 0.0f;
      for (int j = 0; j <= tid; ++j) lc += log_decay[(size_t)(base + j) * n_v_heads + h];
      for (int j = tid + 1; j < count; ++j) lt += log_decay[(size_t)(base + j) * n_v_heads + h];
      cumulative[tid] = expf(lc);
      tail[tid] = expf(lt);
      gates[tid] = beta[(size_t)(base + tid) * n_v_heads + h];
    }
    __syncthreads();

    for (int x = tid; x < count * count; x += blockDim.x) {
      const int t = x / count;
      const int j = x - t * count;
      if (j > t) continue;
      float kd = 0.0f;
      float qd = 0.0f;
      for (int i = 0; i < k_dim; ++i) {
        kd += k[t * K + i] * k[j * K + i];
        qd += q[t * K + i] * k[j * K + i];
      }
      float l_att = 0.0f;
      for (int i = j + 1; i <= t; ++i) l_att += log_decay[(size_t)(base + i) * n_v_heads + h];
      const float att = expf(l_att);
      kk[t * T + j] = kd * att;
      qk[t * T + j] = qd * att;
    }
    for (int x = tid; x < count * C; x += blockDim.x) {
      const int t = x / C;
      const int d = x - t * C;
      float kd = 0.0f;
      float qd = 0.0f;
      for (int i = 0; i < k_dim; ++i) {
        kd += k[t * K + i] * s[i * C + d];
        qd += q[t * K + i] * s[i * C + d];
      }
      ks[x] = cumulative[t] * kd;
      qs[x] = cumulative[t] * qd;
    }
    __syncthreads();

    if (tid < C) {
      const int d = d0 + tid;
      for (int t = 0; t < count; ++t) {
        float pred = ks[t * C + tid];
        for (int j = 0; j < t; ++j) pred += kk[t * T + j] * u[j * C + tid];
        const float v = (d < v_dim) ? conv_out[(size_t)(base + t) * conv_dim + 2 * k_total + (size_t)h * v_dim + d] : 0.0f;
        u[t * C + tid] = gates[t] * (v - pred);
      }
    }
    __syncthreads();

    for (int x = tid; x < count * C; x += blockDim.x) {
      const int t = x / C;
      const int d = x - t * C;
      float out = qs[x];
      for (int j = 0; j <= t; ++j) out += qk[t * T + j] * u[j * C + d];
      if (d0 + d < v_dim) {
        readout[((size_t)(base + t) * n_v_heads + h) * v_dim + d0 + d] = out;
      }
    }
    for (int x = tid; x < k_dim * C; x += blockDim.x) {
      const int i = x / C;
      const int d = x - i * C;
      float next = cumulative[count - 1] * s[x];
      for (int j = 0; j < count; ++j) next += tail[j] * k[j * K + i] * u[j * C + d];
      s[x] = next;
    }
    __syncthreads();
  }

  for (int x = tid; x < k_dim * C; x += blockDim.x) {
    const int d = d0 + x % C;
    if (d < v_dim) {
      rec_state[((size_t)h * k_dim + (x / C)) * v_dim + d] = s[x];
    }
  }
}

__global__ void k_qwen4moe_gdn_out_norm_sigmoid_panel_f32(
    const float *__restrict__ qkvz, const float *__restrict__ norm_w, float *__restrict__ core,
    int P, int conv_dim, int qkvz_stride, int n_v_heads, int v_dim, float eps) {
  const int t = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  if (t >= P || h >= n_v_heads) return;
  const int d = (int)threadIdx.x;
  __shared__ float sred[256];
  const size_t base = ((size_t)t * n_v_heads + h) * v_dim;
  const float r = (d < v_dim) ? core[base + d] : 0.0f;
  sred[d] = r * r;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (d < off) sred[d] += sred[d + off];
    __syncthreads();
  }
  if (d < v_dim) {
    const float inv = rsqrtf(sred[0] / (float)v_dim + eps);
    const float zv = qkvz[(size_t)t * qkvz_stride + conv_dim + (size_t)h * v_dim + d];
    core[base + d] = norm_w[d] * (r * inv) * qwen4_pf_sigmoid(zv);
  }
}

extern "C" int fcuda_qwen4moe_gdn_prefill_chunked_f32(
    const float *qkvz, const float *ba, const float *conv_w,
    const float *a_log, const float *dt_bias, const float *norm_w,
    float *conv_ring, float *conv_out_unused, float *rec_state, float *core_out,
    int P, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads) {
  (void)conv_out_unused;
  if (!qkvz || !ba || !conv_w || !a_log || !dt_bias || !norm_w || !conv_ring || !rec_state || !core_out) return -1;
  if (P <= 0 || n_k_heads <= 0 || n_v_heads <= 0 || k_dim <= 0 || v_dim <= 0 || k_dim > kQwen4PfGDNMaxKDim || v_dim > 256 || conv_k <= 0 || conv_k > 9) {
    return fcuda_qwen4moe_gdn_prefill_f32(
        qkvz, ba, conv_w, a_log, dt_bias, norm_w, conv_ring, conv_out_unused, rec_state, core_out,
        P, n_k_heads, n_v_heads, k_dim, v_dim, conv_k, ring_len, eps, tiled_v_heads);
  }
  const int k_total = n_k_heads * k_dim;
  const int v_total = n_v_heads * v_dim;
  const int conv_dim = 2 * k_total + v_total;
  const int qkvz_stride = conv_dim + v_total;
  int rc = qwen4_pf_ensure_gdn_prefill_scratch(P, conv_dim, k_total, n_v_heads);
  if (rc != 0) return rc;

  const int conv_blocks = (conv_dim + 255) / 256;
  k_qwen4moe_gdn_conv_panel_f32<<<dim3(conv_blocks, P), 256, 0, g_stream>>>(
      qkvz, conv_w, conv_ring, g_qwen4_pf_gdn_conv, P, conv_dim, qkvz_stride, conv_k, ring_len);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  k_qwen4moe_gdn_conv_ring_update_f32<<<conv_blocks, 256, 0, g_stream>>>(
      qkvz, conv_ring, P, conv_dim, qkvz_stride, conv_k, ring_len);
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  int k_threads = 32;
  while (k_threads < k_dim && k_threads < 256) k_threads <<= 1;
  k_qwen4moe_gdn_qknorm_panel_f32<<<dim3(n_k_heads, P), k_threads, 0, g_stream>>>(
      g_qwen4_pf_gdn_conv, g_qwen4_pf_gdn_q, g_qwen4_pf_gdn_k, P, conv_dim, n_k_heads, k_dim, eps);
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  const int bd_blocks = (P * n_v_heads + 255) / 256;
  k_qwen4moe_gdn_gate_panel_f32<<<bd_blocks, 256, 0, g_stream>>>(
      ba, a_log, dt_bias, g_qwen4_pf_gdn_beta, g_qwen4_pf_gdn_logd, P, n_v_heads);
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (qwen4_pf_device_supports_sm80() && k_dim <= 128 && v_dim <= 256) {
    const int num_chunks = (P + 63) / 64;
    rc = qwen4_pf_ensure_gdn_wy_scratch(num_chunks, n_v_heads, v_dim);
    if (rc != 0) return rc;
    k_qwen4moe_gdn_wy_prep_mma_f32<<<dim3(num_chunks, n_v_heads), 128, 0, g_stream>>>(
        g_qwen4_pf_gdn_conv, g_qwen4_pf_gdn_q, g_qwen4_pf_gdn_k, g_qwen4_pf_gdn_beta, g_qwen4_pf_gdn_logd,
        g_qwen4_pf_gdn_wy_W, g_qwen4_pf_gdn_wy_QK, g_qwen4_pf_gdn_wy_ktail, g_qwen4_pf_gdn_wy_U, g_qwen4_pf_gdn_wy_gpref,
        P, conv_dim, n_k_heads, n_v_heads, k_dim, v_dim, tiled_v_heads);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (!fcuda_hotreload_try_qwen4_gdn_prefill(
            g_qwen4_pf_gdn_q, g_qwen4_pf_gdn_wy_W, g_qwen4_pf_gdn_wy_QK, g_qwen4_pf_gdn_wy_ktail,
            g_qwen4_pf_gdn_wy_U, g_qwen4_pf_gdn_wy_gpref, rec_state, core_out,
            P, n_k_heads, n_v_heads, k_dim, v_dim, tiled_v_heads)) {
      const int col_blocks = (v_dim + 15) / 16;
      k_qwen4moe_gdn_chunk_scan_mma_f32<<<n_v_heads * col_blocks, 128, 0, g_stream>>>(
          g_qwen4_pf_gdn_q, g_qwen4_pf_gdn_wy_W, g_qwen4_pf_gdn_wy_QK, g_qwen4_pf_gdn_wy_ktail,
          g_qwen4_pf_gdn_wy_U, g_qwen4_pf_gdn_wy_gpref,
          rec_state, core_out, P, n_k_heads, n_v_heads, k_dim, v_dim, tiled_v_heads);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
  } else {
    const int col_blocks = (v_dim + kQwen4PfGDNChunkC - 1) / kQwen4PfGDNChunkC;
    k_qwen4moe_gdn_recurrent_chunked_f32<<<n_v_heads * col_blocks, 128, 0, g_stream>>>(
        g_qwen4_pf_gdn_conv, g_qwen4_pf_gdn_q, g_qwen4_pf_gdn_k, g_qwen4_pf_gdn_beta, g_qwen4_pf_gdn_logd,
        rec_state, core_out, P, conv_dim, n_k_heads, n_v_heads, k_dim, v_dim, tiled_v_heads);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
  }

  int v_threads = 32;
  while (v_threads < v_dim && v_threads < 256) v_threads <<= 1;
  k_qwen4moe_gdn_out_norm_sigmoid_panel_f32<<<dim3(P, n_v_heads), v_threads, 0, g_stream>>>(
      qkvz, norm_w, core_out, P, conv_dim, qkvz_stride, n_v_heads, v_dim, eps);
  return (int)cudaGetLastError();
}

struct qwen4_pf_moep_scratch {
  int *pair_eids = nullptr;
  float *pair_weights = nullptr;
  int *exp_counts = nullptr;
  int *exp_offsets = nullptr;
  int *exp_cursor = nullptr;
  int *sorted_tok = nullptr;
  float *sorted_w = nullptr;
  int *tok_slot = nullptr;
  int *tile_eid = nullptr;
  int *tile_start = nullptr;
  int *tile_len = nullptr;
  int *num_tiles = nullptr;
  trantor_q4k_mmvq::block_q8_1 *x_q8 = nullptr;
  float *sorted_mid = nullptr;
  trantor_q4k_mmvq::block_q8_1 *mid_q8 = nullptr;
  float *sorted_down = nullptr;
  uint8_t *stage_gate = nullptr;
  uint8_t *stage_up = nullptr;
  const uint8_t **lru_g_ptrs = nullptr;
  const uint8_t **lru_u_ptrs = nullptr;
  const uint8_t **lru_d_ptrs = nullptr;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP
  FakQwen4PrefillMoEMeta *d_hr_meta = nullptr;
#endif
  size_t cap_pairs = 0;
  size_t cap_experts = 0;
  size_t cap_tiles = 0;
  size_t cap_xq8_bytes = 0;
  size_t cap_mid_bytes = 0;
  size_t cap_midq8_bytes = 0;
  size_t cap_down_bytes = 0;
  size_t cap_stage_gate = 0;
  size_t cap_stage_up = 0;
};

static qwen4_pf_moep_scratch g_qwen4_pf_moep;

static int qwen4_pf_ensure_moe_scratch(
    int P, int num_experts, int top_k, int inter, int hidden,
    bool need_sorted_mid = true, bool need_sorted_down = true) {
  using namespace trantor_q4k_mmvq;
  const size_t pairs = (size_t)P * (size_t)top_k;
  const size_t tile_t = (P <= 1024) ? 16u : (size_t)kQwen4PfMoEGroupTileT;
  const size_t max_tiles = (size_t)num_experts + (pairs + tile_t - 1) / tile_t;
  const size_t xq8_bytes = (size_t)P * (size_t)(hidden / QK8_1) * sizeof(block_q8_1);
  const size_t mid_bytes = pairs * (size_t)inter * sizeof(float);
  const size_t midq8_bytes = pairs * (size_t)(inter / QK8_1) * sizeof(block_q8_1);
  const size_t down_bytes = pairs * (size_t)hidden * sizeof(float);
  bool meta_dirty = false;

  if (!g_qwen4_pf_moep.pair_eids || !g_qwen4_pf_moep.pair_weights || !g_qwen4_pf_moep.sorted_tok ||
      !g_qwen4_pf_moep.sorted_w || !g_qwen4_pf_moep.tok_slot || pairs > g_qwen4_pf_moep.cap_pairs) {
    g_qwen4_pf_moep.cap_pairs = 0;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.pair_eids, pairs * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-eids"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.pair_weights, pairs * sizeof(float), TRANTOR_ALLOC_SITE("qwen4-moep-pw"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.sorted_tok, pairs * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-stok"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.sorted_w, pairs * sizeof(float), TRANTOR_ALLOC_SITE("qwen4-moep-sw"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.tok_slot, pairs * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-tslot"))) return rc;
    g_qwen4_pf_moep.cap_pairs = pairs;
    meta_dirty = true;
  }
  if (!g_qwen4_pf_moep.exp_counts || !g_qwen4_pf_moep.exp_offsets || !g_qwen4_pf_moep.exp_cursor ||
      !g_qwen4_pf_moep.lru_g_ptrs || !g_qwen4_pf_moep.lru_u_ptrs || !g_qwen4_pf_moep.lru_d_ptrs ||
      (size_t)num_experts > g_qwen4_pf_moep.cap_experts) {
    g_qwen4_pf_moep.cap_experts = 0;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.exp_counts, (size_t)num_experts * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-cnt"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.exp_offsets, ((size_t)num_experts + 1) * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-off"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.exp_cursor, (size_t)num_experts * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-cur"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.lru_g_ptrs, (size_t)num_experts * sizeof(const uint8_t *), TRANTOR_ALLOC_SITE("qwen4-moep-lgp"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.lru_u_ptrs, (size_t)num_experts * sizeof(const uint8_t *), TRANTOR_ALLOC_SITE("qwen4-moep-lup"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.lru_d_ptrs, (size_t)num_experts * sizeof(const uint8_t *), TRANTOR_ALLOC_SITE("qwen4-moep-ldp"))) return rc;
    g_qwen4_pf_moep.cap_experts = (size_t)num_experts;
  }
  if (!g_qwen4_pf_moep.tile_eid || !g_qwen4_pf_moep.tile_start || !g_qwen4_pf_moep.tile_len ||
      !g_qwen4_pf_moep.num_tiles || max_tiles > g_qwen4_pf_moep.cap_tiles) {
    g_qwen4_pf_moep.cap_tiles = 0;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.tile_eid, max_tiles * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-teid"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.tile_start, max_tiles * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-tstart"))) return rc;
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.tile_len, max_tiles * sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-tlen"))) return rc;
    if (!g_qwen4_pf_moep.num_tiles) {
      if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.num_tiles, sizeof(int), TRANTOR_ALLOC_SITE("qwen4-moep-ntiles"))) return rc;
    }
    g_qwen4_pf_moep.cap_tiles = max_tiles;
    meta_dirty = true;
  }
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_moep.x_q8, &g_qwen4_pf_moep.cap_xq8_bytes, xq8_bytes, TRANTOR_ALLOC_SITE("qwen4-moep-xq8"))) return rc;
  if (need_sorted_mid) {
    if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_moep.sorted_mid, &g_qwen4_pf_moep.cap_mid_bytes, mid_bytes, TRANTOR_ALLOC_SITE("qwen4-moep-mid"))) return rc;
  }
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_moep.mid_q8, &g_qwen4_pf_moep.cap_midq8_bytes, midq8_bytes, TRANTOR_ALLOC_SITE("qwen4-moep-midq8"))) return rc;
  if (need_sorted_down) {
    if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_moep.sorted_down, &g_qwen4_pf_moep.cap_down_bytes, down_bytes, TRANTOR_ALLOC_SITE("qwen4-moep-sdown"))) return rc;
  }
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP
  if (!g_qwen4_pf_moep.d_hr_meta) {
    if (int rc = qwen4_pf_realloc_dev_buf(&g_qwen4_pf_moep.d_hr_meta, sizeof(FakQwen4PrefillMoEMeta), TRANTOR_ALLOC_SITE("qwen4-moep-hrmeta"))) return rc;
    meta_dirty = true;
  }
  if (meta_dirty) {
    FakQwen4PrefillMoEMeta h_meta{};
    h_meta.tile_eid = g_qwen4_pf_moep.tile_eid;
    h_meta.tile_start = g_qwen4_pf_moep.tile_start;
    h_meta.tile_len = g_qwen4_pf_moep.tile_len;
    h_meta.num_tiles = g_qwen4_pf_moep.num_tiles;
    h_meta.sorted_tok = g_qwen4_pf_moep.sorted_tok;
    h_meta.tok_slot = g_qwen4_pf_moep.tok_slot;
    h_meta.pair_weights = g_qwen4_pf_moep.pair_weights;
    cudaError_t me = cudaMemcpyAsync(g_qwen4_pf_moep.d_hr_meta, &h_meta, sizeof(h_meta), cudaMemcpyHostToDevice, g_stream);
    if (me != cudaSuccess) return (int)me;
  }
#else
  (void)meta_dirty;
#endif
  return 0;
}

static int qwen4_pf_ensure_moe_stage_slab(size_t gate_or_down_bytes, size_t up_bytes) {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
  const bool need_g = !g_qwen4_pf_moep.stage_gate || gate_or_down_bytes > g_qwen4_pf_moep.cap_stage_gate;
  const bool need_u = !g_qwen4_pf_moep.stage_up || up_bytes > g_qwen4_pf_moep.cap_stage_up;
  const size_t need = (need_g ? gate_or_down_bytes : 0) + (need_u ? up_bytes : 0);
  if (need > 0 && free_b < need + (256ULL << 20)) return -1;
  if (need_g) {
    if (qwen4_pf_ensure_dev_buf(&g_qwen4_pf_moep.stage_gate, &g_qwen4_pf_moep.cap_stage_gate, gate_or_down_bytes, TRANTOR_ALLOC_SITE("qwen4-moep-sgate")) != 0) return -1;
  }
  if (need_u) {
    if (qwen4_pf_ensure_dev_buf(&g_qwen4_pf_moep.stage_up, &g_qwen4_pf_moep.cap_stage_up, up_bytes, TRANTOR_ALLOC_SITE("qwen4-moep-sup")) != 0) {
      if (g_qwen4_pf_moep.stage_gate) {
        trantor_alloc_untrack(g_qwen4_pf_moep.stage_gate);
        cudaFree(g_qwen4_pf_moep.stage_gate);
        g_qwen4_pf_moep.stage_gate = nullptr;
        g_qwen4_pf_moep.cap_stage_gate = 0;
      }
      return -1;
    }
  }
  return 0;
}

__global__ void k_qwen4moe_prefill_route_topk_batch_f32(
    const float *__restrict__ logits, int *__restrict__ out_ids, float *__restrict__ out_weights,
    int P, int num_experts, int top_k, int norm_topk) {
  const int t = (int)blockIdx.x;
  if (t >= P) return;
  __shared__ float s_probs[512];
  __shared__ float s_warp_p[8];
  __shared__ int s_warp_id[8];
  __shared__ float s_bcast;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float *lt = logits + (size_t)t * num_experts;
  float local_max = -3.402823466e+38f;
  for (int i = tid; i < num_experts; i += 256) {
    const float v = lt[i];
    if (v > local_max) local_max = v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
  }
  if (lane == 0) s_warp_p[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_warp_p[lane] : -3.402823466e+38f;
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (lane == 0) s_bcast = v;
  }
  __syncthreads();
  const float max_v = s_bcast;
  float local_sum = 0.0f;
  for (int i = tid; i < num_experts; i += 256) {
    const float e = expf(lt[i] - max_v);
    s_probs[i] = e;
    local_sum += e;
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
  }
  if (lane == 0) s_warp_p[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? s_warp_p[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
    if (lane == 0) s_bcast = (s > 0.0f) ? (1.0f / s) : 0.0f;
  }
  __syncthreads();
  const float inv_sum = s_bcast;
  for (int i = tid; i < num_experts; i += 256) {
    s_probs[i] *= inv_sum;
  }
  __syncthreads();
  int *dst_id = out_ids + (size_t)t * top_k;
  float *dst_w = out_weights + (size_t)t * top_k;
  float wsum = 0.0f;
  for (int sel = 0; sel < top_k; ++sel) {
    int best_id = num_experts;
    float best_p = -1.0f;
    for (int i = tid; i < num_experts; i += 256) {
      const float p = s_probs[i];
      if (p > best_p || (p == best_p && i < best_id)) {
        best_p = p;
        best_id = i;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float op = __shfl_xor_sync(0xffffffff, best_p, off);
      const int oid = __shfl_xor_sync(0xffffffff, best_id, off);
      if (op > best_p || (op == best_p && oid < best_id)) {
        best_p = op;
        best_id = oid;
      }
    }
    if (lane == 0) {
      s_warp_p[warp] = best_p;
      s_warp_id[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
      float wp = -1.0f;
      int wid = num_experts;
      for (int w = 0; w < 8; ++w) {
        if (s_warp_p[w] > wp || (s_warp_p[w] == wp && s_warp_id[w] < wid)) {
          wp = s_warp_p[w];
          wid = s_warp_id[w];
        }
      }
      dst_id[sel] = wid;
      dst_w[sel] = wp;
      wsum += wp;
      if (wid >= 0 && wid < num_experts) s_probs[wid] = -2.0f;
    }
    __syncthreads();
  }
  if (tid == 0 && norm_topk && wsum > 0.0f) {
    const float inv_w = 1.0f / wsum;
    for (int sel = 0; sel < top_k; ++sel) {
      dst_w[sel] *= inv_w;
    }
  }
}

extern "C" int fcuda_qwen4moe_route_topk_dev_batch_f32(
    const float *d_logits, int *d_out_ids, float *d_out_w,
    int P, int num_experts, int top_k, int norm_topk) {
  if (!d_logits || !d_out_ids || !d_out_w || P <= 0 || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > num_experts) return -1;
  k_qwen4moe_prefill_route_topk_batch_f32<<<P, 256, 0, g_stream>>>(
      d_logits, d_out_ids, d_out_w, P, num_experts, top_k, norm_topk);
  return (int)cudaGetLastError();
}

template <int TileT = kQwen4PfMoEGroupTileT>
__global__ void k_qwen4moe_moe_group_sort_tiles(
    const int *__restrict__ pair_eids, const float *__restrict__ pair_weights,
    int *__restrict__ exp_counts, int *__restrict__ exp_offsets, int *__restrict__ exp_cursor,
    int *__restrict__ sorted_tok, float *__restrict__ sorted_w, int *__restrict__ tok_slot,
    int *__restrict__ tile_eid, int *__restrict__ tile_start, int *__restrict__ tile_len,
    int *__restrict__ num_tiles,
    int P, int num_experts, int top_k) {
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_pairs = P * top_k;
  for (int e = tid; e < num_experts; e += 256) exp_counts[e] = 0;
  __syncthreads();
  for (int i = tid; i < total_pairs; i += 256) atomicAdd(&exp_counts[pair_eids[i]], 1);
  __syncthreads();

  __shared__ int s_warp_c[8];
  __shared__ int s_warp_t[8];
  __shared__ int s_carry_c;
  __shared__ int s_carry_t;
  if (tid == 0) {
    s_carry_c = 0;
    s_carry_t = 0;
  }
  __syncthreads();

  for (int base = 0; base < num_experts; base += 256) {
    const int e = base + tid;
    const int c = (e < num_experts) ? exp_counts[e] : 0;
    const int nt = (c + TileT - 1) / TileT;
    int inc_c = c;
    int inc_t = nt;
    for (int off = 1; off < 32; off <<= 1) {
      const int oc = __shfl_up_sync(0xffffffff, inc_c, off);
      const int ot = __shfl_up_sync(0xffffffff, inc_t, off);
      if (lane >= off) {
        inc_c += oc;
        inc_t += ot;
      }
    }
    if (lane == 31) {
      s_warp_c[warp] = inc_c;
      s_warp_t[warp] = inc_t;
    }
    __syncthreads();
    if (warp == 0) {
      int wc = (lane < 8) ? s_warp_c[lane] : 0;
      int wt = (lane < 8) ? s_warp_t[lane] : 0;
      for (int off = 1; off < 8; off <<= 1) {
        const int oc = __shfl_up_sync(0xffffffff, wc, off);
        const int ot = __shfl_up_sync(0xffffffff, wt, off);
        if (lane >= off) {
          wc += oc;
          wt += ot;
        }
      }
      if (lane < 8) {
        s_warp_c[lane] = wc;
        s_warp_t[lane] = wt;
      }
    }
    __syncthreads();
    const int warp_excl_c = (warp > 0) ? s_warp_c[warp - 1] : 0;
    const int warp_excl_t = (warp > 0) ? s_warp_t[warp - 1] : 0;
    const int excl_c = s_carry_c + warp_excl_c + inc_c - c;
    const int excl_t = s_carry_t + warp_excl_t + inc_t - nt;
    if (e < num_experts) {
      exp_offsets[e] = excl_c;
      exp_cursor[e] = excl_c;
      for (int k = 0; k < nt; ++k) {
        const int off = k * TileT;
        const int len = (c - off < TileT) ? (c - off) : TileT;
        tile_eid[excl_t + k] = e;
        tile_start[excl_t + k] = excl_c + off;
        tile_len[excl_t + k] = len;
      }
    }
    __syncthreads();
    if (tid == 0) {
      s_carry_c += s_warp_c[7];
      s_carry_t += s_warp_t[7];
    }
    __syncthreads();
  }
  if (tid == 0) {
    exp_offsets[num_experts] = s_carry_c;
    num_tiles[0] = s_carry_t;
  }
  __syncthreads();
  for (int i = tid; i < total_pairs; i += 256) {
    const int eid = pair_eids[i];
    const int dst = atomicAdd(&exp_cursor[eid], 1);
    sorted_tok[dst] = i / top_k;
    sorted_w[dst] = pair_weights[i];
    tok_slot[i] = dst;
  }
}

template <bool PtrTable>
__launch_bounds__(128)
__global__ void k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_f32(
    const uint8_t *__restrict__ gate_slab, const uint8_t *__restrict__ up_slab,
    size_t gate_stride, size_t up_stride,
    const void *const *__restrict__ gate_ptrs, const void *const *__restrict__ up_ptrs,
    const int *__restrict__ tile_eid, const int *__restrict__ tile_start, const int *__restrict__ tile_len,
    const int *__restrict__ num_tiles, const int *__restrict__ sorted_tok,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ x_q8,
    float *__restrict__ sorted_mid,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  const int tile_idx = (int)blockIdx.y;
  if (tile_idx >= num_tiles[0]) return;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;

  const int eid = tile_eid[tile_idx];
  const int t_start = tile_start[tile_idx];
  const int t_len = tile_len[tile_idx];

  __shared__ int s_tok[kQwen4PfMoEGroupTileT];
  if ((int)threadIdx.x < t_len) {
    s_tok[threadIdx.x] = sorted_tok[t_start + threadIdx.x];
  }
  __syncthreads();
  if (row >= inter) return;

  const block_q4_K *vg = PtrTable
      ? (const block_q4_K *)gate_ptrs[eid]
      : (const block_q4_K *)(gate_slab + (size_t)eid * gate_stride);
  const block_q4_K *vu = PtrTable
      ? (const block_q4_K *)up_ptrs[eid]
      : (const block_q4_K *)(up_slab + (size_t)eid * up_stride);
  const int blocks_per_row = in_dim / QK_K;
  const int q8_per_row = in_dim / QK8_1;
  const int sub_lane = lane & 15;
  const int bq8_offset = QR4_K * (sub_lane / 4);
  const int q4_lane = sub_lane & 3;
  const int j = bq8_offset / 2;

  float tg[kQwen4PfMoEGroupTileT];
  float tu[kQwen4PfMoEGroupTileT];
#pragma unroll
  for (int t = 0; t < kQwen4PfMoEGroupTileT; ++t) {
    tg[t] = 0.0f;
    tu[t] = 0.0f;
  }

  for (int kbx = lane >> 4; kbx < blocks_per_row; kbx += 2) {
    const int ib = row * blocks_per_row + kbx;
    const block_q4_K *bg = vg + ib;
    const block_q4_K *bu = vu + ib;

    const int *q4g = (const int *)(bg->qs + 16 * bq8_offset + 4 * q4_lane);
    const int vg0 = q4g[0];
    const int vg1 = q4g[4];
    const int vg0_0 = vg0 & 0x0F0F0F0F;
    const int vg1_0 = vg1 & 0x0F0F0F0F;
    const int vg0_1 = (vg0 >> 4) & 0x0F0F0F0F;
    const int vg1_1 = (vg1 >> 4) & 0x0F0F0F0F;

    const uint16_t *gsc16 = (const uint16_t *)bg->scales;
    uint16_t gaux[2];
    if (j < 2) {
      gaux[0] = gsc16[j + 0] & 0x3f3f;
      gaux[1] = gsc16[j + 2] & 0x3f3f;
    } else {
      gaux[0] = ((gsc16[j + 2] >> 0) & 0x0f0f) | ((gsc16[j - 2] & 0xc0c0) >> 2);
      gaux[1] = ((gsc16[j + 2] >> 4) & 0x0f0f) | ((gsc16[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t *gsc = (const uint8_t *)gaux;
    const uint8_t *gm = gsc + 2;
    const float2 gdm = __half22float2(bg->dm);
    const float gd_sc0 = gdm.x * (float)gsc[0];
    const float gd_sc1 = gdm.x * (float)gsc[1];
    const float gd_m0 = gdm.y * (float)gm[0];
    const float gd_m1 = gdm.y * (float)gm[1];

    const int *q4u = (const int *)(bu->qs + 16 * bq8_offset + 4 * q4_lane);
    const int vu0 = q4u[0];
    const int vu1 = q4u[4];
    const int vu0_0 = vu0 & 0x0F0F0F0F;
    const int vu1_0 = vu1 & 0x0F0F0F0F;
    const int vu0_1 = (vu0 >> 4) & 0x0F0F0F0F;
    const int vu1_1 = (vu1 >> 4) & 0x0F0F0F0F;

    const uint16_t *usc16 = (const uint16_t *)bu->scales;
    uint16_t uaux[2];
    if (j < 2) {
      uaux[0] = usc16[j + 0] & 0x3f3f;
      uaux[1] = usc16[j + 2] & 0x3f3f;
    } else {
      uaux[0] = ((usc16[j + 2] >> 0) & 0x0f0f) | ((usc16[j - 2] & 0xc0c0) >> 2);
      uaux[1] = ((usc16[j + 2] >> 4) & 0x0f0f) | ((usc16[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t *usc = (const uint8_t *)uaux;
    const uint8_t *um = usc + 2;
    const float2 udm = __half22float2(bu->dm);
    const float ud_sc0 = udm.x * (float)usc[0];
    const float ud_sc1 = udm.x * (float)usc[1];
    const float ud_m0 = udm.y * (float)um[0];
    const float ud_m1 = udm.y * (float)um[1];

    const int kby = kbx * (QK_K / QK8_1) + bq8_offset;
    for (int t = 0; t < t_len; ++t) {
      const block_q8_1 *bq8_0 = x_q8 + (size_t)s_tok[t] * q8_per_row + kby;
      const block_q8_1 *bq8_1 = bq8_0 + 1;
      const int *q8_0 = (const int *)bq8_0->qs + q4_lane;
      const int *q8_1 = (const int *)bq8_1->qs + q4_lane;
      const int u0 = q8_0[0];
      const int u1 = q8_0[4];
      const int u2 = q8_1[0];
      const int u3 = q8_1[4];
      const float d8_0 = __low2float(bq8_0->ds);
      const float d8_1 = __low2float(bq8_1->ds);
      const int dot2_0 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
      const int dot2_1 = __dp4a(0x01010101, u3, __dp4a(0x01010101, u2, 0));
      const int gdot1_0 = __dp4a(vg1_0, u1, __dp4a(vg0_0, u0, 0));
      const int gdot1_1 = __dp4a(vg1_1, u3, __dp4a(vg0_1, u2, 0));
      const int udot1_0 = __dp4a(vu1_0, u1, __dp4a(vu0_0, u0, 0));
      const int udot1_1 = __dp4a(vu1_1, u3, __dp4a(vu0_1, u2, 0));
      tg[t] += d8_0 * (gd_sc0 * (float)gdot1_0 - gd_m0 * (float)dot2_0)
             + d8_1 * (gd_sc1 * (float)gdot1_1 - gd_m1 * (float)dot2_1);
      tu[t] += d8_0 * (ud_sc0 * (float)udot1_0 - ud_m0 * (float)dot2_0)
             + d8_1 * (ud_sc1 * (float)udot1_1 - ud_m1 * (float)dot2_1);
    }
  }

  for (int t = 0; t < t_len; ++t) {
    const float gv = warp_reduce_sum<32>(tg[t]);
    const float uv = warp_reduce_sum<32>(tu[t]);
    if (lane == 0) {
      sorted_mid[(size_t)(t_start + t) * inter + row] = qwen4_pf_silu(gv) * uv;
    }
  }
}

template <bool PtrTable>
__launch_bounds__(128)
__global__ void k_qwen4moe_moe_grouped_q4k_down_scatter_f32(
    const uint8_t *__restrict__ down_slab, size_t down_stride,
    const void *const *__restrict__ down_ptrs,
    const int *__restrict__ tile_eid, const int *__restrict__ tile_start, const int *__restrict__ tile_len,
    const int *__restrict__ num_tiles,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ mid_q8,
    float *__restrict__ sorted_down,
    int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  const int tile_idx = (int)blockIdx.y;
  if (tile_idx >= num_tiles[0]) return;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;

  const int eid = tile_eid[tile_idx];
  const int t_start = tile_start[tile_idx];
  const int t_len = tile_len[tile_idx];
  if (row >= hidden) return;

  const block_q4_K *vd = PtrTable
      ? (const block_q4_K *)down_ptrs[eid]
      : (const block_q4_K *)(down_slab + (size_t)eid * down_stride);
  const int blocks_per_row = inter / QK_K;
  const int q8_per_row = inter / QK8_1;
  const int sub_lane = lane & 15;
  const int bq8_offset = QR4_K * (sub_lane / 4);
  const int q4_lane = sub_lane & 3;
  const int j = bq8_offset / 2;

  float td[kQwen4PfMoEGroupTileT];
#pragma unroll
  for (int t = 0; t < kQwen4PfMoEGroupTileT; ++t) td[t] = 0.0f;

  for (int kbx = lane >> 4; kbx < blocks_per_row; kbx += 2) {
    const block_q4_K *bd = vd + row * blocks_per_row + kbx;
    const int *q4d = (const int *)(bd->qs + 16 * bq8_offset + 4 * q4_lane);
    const int vd0 = q4d[0];
    const int vd1 = q4d[4];
    const int vd0_0 = vd0 & 0x0F0F0F0F;
    const int vd1_0 = vd1 & 0x0F0F0F0F;
    const int vd0_1 = (vd0 >> 4) & 0x0F0F0F0F;
    const int vd1_1 = (vd1 >> 4) & 0x0F0F0F0F;

    const uint16_t *dsc16 = (const uint16_t *)bd->scales;
    uint16_t daux[2];
    if (j < 2) {
      daux[0] = dsc16[j + 0] & 0x3f3f;
      daux[1] = dsc16[j + 2] & 0x3f3f;
    } else {
      daux[0] = ((dsc16[j + 2] >> 0) & 0x0f0f) | ((dsc16[j - 2] & 0xc0c0) >> 2);
      daux[1] = ((dsc16[j + 2] >> 4) & 0x0f0f) | ((dsc16[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t *dsc = (const uint8_t *)daux;
    const uint8_t *dm = dsc + 2;
    const float2 ddm = __half22float2(bd->dm);
    const float dd_sc0 = ddm.x * (float)dsc[0];
    const float dd_sc1 = ddm.x * (float)dsc[1];
    const float dd_m0 = ddm.y * (float)dm[0];
    const float dd_m1 = ddm.y * (float)dm[1];

    const int kby = kbx * (QK_K / QK8_1) + bq8_offset;
    for (int t = 0; t < t_len; ++t) {
      const block_q8_1 *bq8_0 = mid_q8 + (size_t)(t_start + t) * q8_per_row + kby;
      const block_q8_1 *bq8_1 = bq8_0 + 1;
      const int *q8_0 = (const int *)bq8_0->qs + q4_lane;
      const int *q8_1 = (const int *)bq8_1->qs + q4_lane;
      const int u0 = q8_0[0];
      const int u1 = q8_0[4];
      const int u2 = q8_1[0];
      const int u3 = q8_1[4];
      const float d8_0 = __low2float(bq8_0->ds);
      const float d8_1 = __low2float(bq8_1->ds);
      const int dot1_0 = __dp4a(vd1_0, u1, __dp4a(vd0_0, u0, 0));
      const int dot2_0 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
      const int dot1_1 = __dp4a(vd1_1, u3, __dp4a(vd0_1, u2, 0));
      const int dot2_1 = __dp4a(0x01010101, u3, __dp4a(0x01010101, u2, 0));
      td[t] += d8_0 * (dd_sc0 * (float)dot1_0 - dd_m0 * (float)dot2_0)
             + d8_1 * (dd_sc1 * (float)dot1_1 - dd_m1 * (float)dot2_1);
    }
  }

  for (int t = 0; t < t_len; ++t) {
    const float dv = warp_reduce_sum<32>(td[t]);
    if (lane == 0) {
      sorted_down[(size_t)(t_start + t) * hidden + row] = dv;
    }
  }
}

template <bool PtrTable, int TileT = kQwen4PfMoEGroupTileT>
__launch_bounds__(128)
__global__ void k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_tc_f32(
    const uint8_t *__restrict__ gate_slab, const uint8_t *__restrict__ up_slab,
    size_t gate_stride, size_t up_stride,
    const void *const *__restrict__ gate_ptrs, const void *const *__restrict__ up_ptrs,
    const int *__restrict__ tile_eid, const int *__restrict__ tile_start, const int *__restrict__ tile_len,
    const int *__restrict__ num_tiles, const int *__restrict__ sorted_tok,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ x_q8,
    float *__restrict__ sorted_mid,
    trantor_q4k_mmvq::block_q8_1 *__restrict__ mid_q8,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  const int tile_idx = (int)blockIdx.y;
  if (tile_idx >= num_tiles[0]) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int sub = lane & 3;
  const int warp_row = (int)blockIdx.x * 64 + warp * 16;

  const int eid = tile_eid[tile_idx];
  const int t_start = tile_start[tile_idx];
  const int t_len = tile_len[tile_idx];

  const block_q4_K *vg = PtrTable
      ? (const block_q4_K *)gate_ptrs[eid]
      : (const block_q4_K *)(gate_slab + (size_t)eid * gate_stride);
  const block_q4_K *vu = PtrTable
      ? (const block_q4_K *)up_ptrs[eid]
      : (const block_q4_K *)(up_slab + (size_t)eid * up_stride);

  constexpr int kNTilesMax = TileT / 8;
  __shared__ int s_tok[TileT];
  __shared__ __align__(16) int s_q8[TileT][68];
  __shared__ half2 s_ds[TileT][8];

  if (tid < t_len) s_tok[tid] = sorted_tok[t_start + tid];
  __syncthreads();

  const int blocks_per_row = in_dim / QK_K;
  const int q8_per_row = in_dim / QK8_1;
  const bool row0_ok = (warp_row + grp) < inter;
  const bool row1_ok = (warp_row + grp + 8) < inter;
  const int n_tiles = (t_len + 7) >> 3;
  const int t_pad = n_tiles << 3;

  float acc_g[kNTilesMax][4];
  float acc_u[kNTilesMax][4];
#pragma unroll
  for (int nt = 0; nt < kNTilesMax; ++nt) {
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      acc_g[nt][f] = 0.0f;
      acc_u[nt][f] = 0.0f;
    }
  }

  for (int kbx = 0; kbx < blocks_per_row; ++kbx) {
    for (int idx = tid; idx < t_pad * 8; idx += 128) {
      const int t = idx >> 3;
      const int sb = idx & 7;
      int4 *dst4 = reinterpret_cast<int4 *>(&s_q8[t][sb * 8]);
      if (t < t_len) {
        const block_q8_1 *bq8 = x_q8 + (size_t)s_tok[t] * q8_per_row + kbx * 8 + sb;
        s_ds[t][sb] = bq8->ds;
        int4 v0, v1;
        qwen4_pf_load_q8_32bytes(reinterpret_cast<const int *>(bq8->qs), v0, v1);
        dst4[0] = v0;
        dst4[1] = v1;
      } else {
        s_ds[t][sb] = make_half2(0.0f, 0.0f);
        const int4 z = make_int4(0, 0, 0, 0);
        dst4[0] = z;
        dst4[1] = z;
      }
    }
    __syncthreads();

    if (warp_row < inter) {
      const block_q4_K *bg0 = row0_ok ? (vg + (warp_row + grp) * blocks_per_row + kbx) : vg;
      const block_q4_K *bg1 = row1_ok ? (vg + (warp_row + grp + 8) * blocks_per_row + kbx) : vg;
      const block_q4_K *bu0 = row0_ok ? (vu + (warp_row + grp) * blocks_per_row + kbx) : vu;
      const block_q4_K *bu1 = row1_ok ? (vu + (warp_row + grp + 8) * blocks_per_row + kbx) : vu;

      const uint4 gh0 = qwen4_pf_q4k_load_hdr(bg0);
      const uint4 gh1 = qwen4_pf_q4k_load_hdr(bg1);
      const uint4 uh0 = qwen4_pf_q4k_load_hdr(bu0);
      const uint4 uh1 = qwen4_pf_q4k_load_hdr(bu1);

#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        const int qoff0 = chunk * 32 + sub * 4;
        const int qoff1 = qoff0 + 16;
        const int wg0_0 = __ldcs(reinterpret_cast<const int *>(bg0->qs + qoff0));
        const int wg1_0 = __ldcs(reinterpret_cast<const int *>(bg1->qs + qoff0));
        const int wg0_1 = __ldcs(reinterpret_cast<const int *>(bg0->qs + qoff1));
        const int wg1_1 = __ldcs(reinterpret_cast<const int *>(bg1->qs + qoff1));
        const int wu0_0 = __ldcs(reinterpret_cast<const int *>(bu0->qs + qoff0));
        const int wu1_0 = __ldcs(reinterpret_cast<const int *>(bu1->qs + qoff0));
        const int wu0_1 = __ldcs(reinterpret_cast<const int *>(bu0->qs + qoff1));
        const int wu1_1 = __ldcs(reinterpret_cast<const int *>(bu1->qs + qoff1));

#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int sb = chunk * 2 + hl;
          const int shift = hl * 4;
          const int ag0 = (wg0_0 >> shift) & 0x0F0F0F0F;
          const int ag1 = (wg1_0 >> shift) & 0x0F0F0F0F;
          const int ag2 = (wg0_1 >> shift) & 0x0F0F0F0F;
          const int ag3 = (wg1_1 >> shift) & 0x0F0F0F0F;
          const int au0 = (wu0_0 >> shift) & 0x0F0F0F0F;
          const int au1 = (wu1_0 >> shift) & 0x0F0F0F0F;
          const int au2 = (wu0_1 >> shift) & 0x0F0F0F0F;
          const int au3 = (wu1_1 >> shift) & 0x0F0F0F0F;

          float gsc0, gm0, gsc1, gm1, usc0, um0, usc1, um1;
          qwen4_pf_q4k_unpack_sb_hdr(gh0, sb, gsc0, gm0);
          qwen4_pf_q4k_unpack_sb_hdr(gh1, sb, gsc1, gm1);
          qwen4_pf_q4k_unpack_sb_hdr(uh0, sb, usc0, um0);
          qwen4_pf_q4k_unpack_sb_hdr(uh1, sb, usc1, um1);

          for (int nt = 0; nt < n_tiles; ++nt) {
            const int t_col = nt * 8 + grp;
            const int b0 = s_q8[t_col][sb * 8 + sub];
            const int b1 = s_q8[t_col][sb * 8 + sub + 4];
            int dg0 = 0, dg1 = 0, dg2 = 0, dg3 = 0;
            int du0 = 0, du1 = 0, du2 = 0, du3 = 0;
            qwen4_pf_mma_m16n8k32_s8(dg0, dg1, dg2, dg3, ag0, ag1, ag2, ag3, b0, b1);
            qwen4_pf_mma_m16n8k32_s8(du0, du1, du2, du3, au0, au1, au2, au3, b0, b1);

            const half2 ds0 = s_ds[nt * 8 + sub * 2][sb];
            const half2 ds1 = s_ds[nt * 8 + sub * 2 + 1][sb];
            const float d8_0 = __low2float(ds0);
            const float s8_0 = __high2float(ds0);
            const float d8_1 = __low2float(ds1);
            const float s8_1 = __high2float(ds1);

            acc_g[nt][0] += d8_0 * gsc0 * (float)dg0 - gm0 * s8_0;
            acc_g[nt][1] += d8_1 * gsc0 * (float)dg1 - gm0 * s8_1;
            acc_g[nt][2] += d8_0 * gsc1 * (float)dg2 - gm1 * s8_0;
            acc_g[nt][3] += d8_1 * gsc1 * (float)dg3 - gm1 * s8_1;

            acc_u[nt][0] += d8_0 * usc0 * (float)du0 - um0 * s8_0;
            acc_u[nt][1] += d8_1 * usc0 * (float)du1 - um0 * s8_1;
            acc_u[nt][2] += d8_0 * usc1 * (float)du2 - um1 * s8_0;
            acc_u[nt][3] += d8_1 * usc1 * (float)du3 - um1 * s8_1;
          }
        }
      }
    }
    __syncthreads();
  }

  const int r0 = warp_row + grp;
  const int r1 = warp_row + grp + 8;
  if (mid_q8 != nullptr) {
    float *s_mid = reinterpret_cast<float *>(&s_q8[0][0]);
    const int q8_inter_blocks = inter / QK8_1;
    const int base_q8_blk = (int)blockIdx.x * 2;
    for (int nt = 0; nt < n_tiles; ++nt) {
      __syncthreads();
      const int lc0 = sub * 2;
      const int lc1 = lc0 + 1;
      const int c0 = nt * 8 + lc0;
      const int c1 = c0 + 1;
      const int lr0 = warp * 16 + grp;
      const int lr1 = lr0 + 8;
      s_mid[lc0 * 64 + lr0] = (r0 < inter && c0 < t_len) ? (qwen4_pf_silu(acc_g[nt][0]) * acc_u[nt][0]) : 0.0f;
      s_mid[lc1 * 64 + lr0] = (r0 < inter && c1 < t_len) ? (qwen4_pf_silu(acc_g[nt][1]) * acc_u[nt][1]) : 0.0f;
      s_mid[lc0 * 64 + lr1] = (r1 < inter && c0 < t_len) ? (qwen4_pf_silu(acc_g[nt][2]) * acc_u[nt][2]) : 0.0f;
      s_mid[lc1 * 64 + lr1] = (r1 < inter && c1 < t_len) ? (qwen4_pf_silu(acc_g[nt][3]) * acc_u[nt][3]) : 0.0f;
      __syncthreads();
      for (int bq = warp; bq < 16; bq += 4) {
        const int lc = bq >> 1;
        const int blk_half = bq & 1;
        const int tok_c = nt * 8 + lc;
        const int q8_blk = base_q8_blk + blk_half;
        if (tok_c < t_len && q8_blk < q8_inter_blocks) {
          const float xi = s_mid[lc * 64 + blk_half * 32 + lane];
          const float amax = warp_reduce_max<32>(fabsf(xi));
          const float sum = warp_reduce_sum<32>(xi);
          const float d = amax / 127.0f;
          const int8_t q = (amax == 0.0f) ? (int8_t)0 : (int8_t)roundf(xi / d);
          block_q8_1 *dst = mid_q8 + (size_t)(t_start + tok_c) * q8_inter_blocks + q8_blk;
          dst->qs[lane] = q;
          if (lane == 0) {
            dst->ds = make_half2(__float2half(d), __float2half(sum));
          }
        }
      }
    }
    return;
  }

  if (warp_row >= inter || !sorted_mid) return;
  for (int nt = 0; nt < n_tiles; ++nt) {
    const int c0 = nt * 8 + sub * 2;
    const int c1 = c0 + 1;
    if (r0 < inter) {
      if (c0 < t_len) sorted_mid[(size_t)(t_start + c0) * inter + r0] = qwen4_pf_silu(acc_g[nt][0]) * acc_u[nt][0];
      if (c1 < t_len) sorted_mid[(size_t)(t_start + c1) * inter + r0] = qwen4_pf_silu(acc_g[nt][1]) * acc_u[nt][1];
    }
    if (r1 < inter) {
      if (c0 < t_len) sorted_mid[(size_t)(t_start + c0) * inter + r1] = qwen4_pf_silu(acc_g[nt][2]) * acc_u[nt][2];
      if (c1 < t_len) sorted_mid[(size_t)(t_start + c1) * inter + r1] = qwen4_pf_silu(acc_g[nt][3]) * acc_u[nt][3];
    }
  }
}

template <bool PtrTable, int TileT = kQwen4PfMoEGroupTileT>
__launch_bounds__(128)
__global__ void k_qwen4moe_moe_grouped_q4k_down_scatter_tc_f32(
    const uint8_t *__restrict__ down_slab, size_t down_stride,
    const void *const *__restrict__ down_ptrs,
    const int *__restrict__ tile_eid, const int *__restrict__ tile_start, const int *__restrict__ tile_len,
    const int *__restrict__ num_tiles,
    const int *__restrict__ sorted_tok, const float *__restrict__ sorted_w,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ mid_q8,
    float *__restrict__ sorted_down,
    float *__restrict__ d_moe_out,
    int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  const int tile_idx = (int)blockIdx.y;
  if (tile_idx >= num_tiles[0]) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int sub = lane & 3;
  const int warp_row = (int)blockIdx.x * 64 + warp * 16;

  const int eid = tile_eid[tile_idx];
  const int t_start = tile_start[tile_idx];
  const int t_len = tile_len[tile_idx];

  const block_q4_K *vd = PtrTable
      ? (const block_q4_K *)down_ptrs[eid]
      : (const block_q4_K *)(down_slab + (size_t)eid * down_stride);

  constexpr int kNTilesMax = TileT / 8;
  __shared__ int s_tok[TileT];
  __shared__ float s_w[TileT];
  __shared__ __align__(16) int s_q8[TileT][68];
  __shared__ half2 s_ds[TileT][8];

  if (d_moe_out != nullptr && tid < t_len) {
    s_tok[tid] = sorted_tok[t_start + tid];
    s_w[tid] = sorted_w[t_start + tid];
  }

  const int blocks_per_row = inter / QK_K;
  const int q8_per_row = inter / QK8_1;
  const bool row0_ok = (warp_row + grp) < hidden;
  const bool row1_ok = (warp_row + grp + 8) < hidden;
  const int n_tiles = (t_len + 7) >> 3;
  const int t_pad = n_tiles << 3;

  float acc_d[kNTilesMax][4];
#pragma unroll
  for (int nt = 0; nt < kNTilesMax; ++nt) {
#pragma unroll
    for (int f = 0; f < 4; ++f) acc_d[nt][f] = 0.0f;
  }

  for (int kbx = 0; kbx < blocks_per_row; ++kbx) {
    for (int idx = tid; idx < t_pad * 8; idx += 128) {
      const int t = idx >> 3;
      const int sb = idx & 7;
      int4 *dst4 = reinterpret_cast<int4 *>(&s_q8[t][sb * 8]);
      if (t < t_len) {
        const block_q8_1 *bq8 = mid_q8 + (size_t)(t_start + t) * q8_per_row + kbx * 8 + sb;
        s_ds[t][sb] = bq8->ds;
        int4 v0, v1;
        qwen4_pf_load_q8_32bytes(reinterpret_cast<const int *>(bq8->qs), v0, v1);
        dst4[0] = v0;
        dst4[1] = v1;
      } else {
        s_ds[t][sb] = make_half2(0.0f, 0.0f);
        const int4 z = make_int4(0, 0, 0, 0);
        dst4[0] = z;
        dst4[1] = z;
      }
    }
    __syncthreads();

    if (warp_row < hidden) {
      const block_q4_K *bd0 = row0_ok ? (vd + (warp_row + grp) * blocks_per_row + kbx) : vd;
      const block_q4_K *bd1 = row1_ok ? (vd + (warp_row + grp + 8) * blocks_per_row + kbx) : vd;

      const uint4 dh0 = qwen4_pf_q4k_load_hdr(bd0);
      const uint4 dh1 = qwen4_pf_q4k_load_hdr(bd1);

#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        const int qoff0 = chunk * 32 + sub * 4;
        const int qoff1 = qoff0 + 16;
        const int wd0_0 = __ldcs(reinterpret_cast<const int *>(bd0->qs + qoff0));
        const int wd1_0 = __ldcs(reinterpret_cast<const int *>(bd1->qs + qoff0));
        const int wd0_1 = __ldcs(reinterpret_cast<const int *>(bd0->qs + qoff1));
        const int wd1_1 = __ldcs(reinterpret_cast<const int *>(bd1->qs + qoff1));

#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int sb = chunk * 2 + hl;
          const int shift = hl * 4;
          const int ad0 = (wd0_0 >> shift) & 0x0F0F0F0F;
          const int ad1 = (wd1_0 >> shift) & 0x0F0F0F0F;
          const int ad2 = (wd0_1 >> shift) & 0x0F0F0F0F;
          const int ad3 = (wd1_1 >> shift) & 0x0F0F0F0F;

          float dsc0, dm0, dsc1, dm1;
          qwen4_pf_q4k_unpack_sb_hdr(dh0, sb, dsc0, dm0);
          qwen4_pf_q4k_unpack_sb_hdr(dh1, sb, dsc1, dm1);

          for (int nt = 0; nt < n_tiles; ++nt) {
            const int t_col = nt * 8 + grp;
            const int b0 = s_q8[t_col][sb * 8 + sub];
            const int b1 = s_q8[t_col][sb * 8 + sub + 4];
            int dd0 = 0, dd1 = 0, dd2 = 0, dd3 = 0;
            qwen4_pf_mma_m16n8k32_s8(dd0, dd1, dd2, dd3, ad0, ad1, ad2, ad3, b0, b1);

            const half2 ds0 = s_ds[nt * 8 + sub * 2][sb];
            const half2 ds1 = s_ds[nt * 8 + sub * 2 + 1][sb];
            const float d8_0 = __low2float(ds0);
            const float s8_0 = __high2float(ds0);
            const float d8_1 = __low2float(ds1);
            const float s8_1 = __high2float(ds1);

            acc_d[nt][0] += d8_0 * dsc0 * (float)dd0 - dm0 * s8_0;
            acc_d[nt][1] += d8_1 * dsc0 * (float)dd1 - dm0 * s8_1;
            acc_d[nt][2] += d8_0 * dsc1 * (float)dd2 - dm1 * s8_0;
            acc_d[nt][3] += d8_1 * dsc1 * (float)dd3 - dm1 * s8_1;
          }
        }
      }
    }
    __syncthreads();
  }

  if (warp_row >= hidden) return;
  const int r0 = warp_row + grp;
  const int r1 = warp_row + grp + 8;
  if (d_moe_out != nullptr) {
    for (int nt = 0; nt < n_tiles; ++nt) {
      const int c0 = nt * 8 + sub * 2;
      const int c1 = c0 + 1;
      if (r0 < hidden) {
        if (c0 < t_len) atomicAdd(&d_moe_out[(size_t)s_tok[c0] * hidden + r0], s_w[c0] * acc_d[nt][0]);
        if (c1 < t_len) atomicAdd(&d_moe_out[(size_t)s_tok[c1] * hidden + r0], s_w[c1] * acc_d[nt][1]);
      }
      if (r1 < hidden) {
        if (c0 < t_len) atomicAdd(&d_moe_out[(size_t)s_tok[c0] * hidden + r1], s_w[c0] * acc_d[nt][2]);
        if (c1 < t_len) atomicAdd(&d_moe_out[(size_t)s_tok[c1] * hidden + r1], s_w[c1] * acc_d[nt][3]);
      }
    }
    return;
  }
  if (!sorted_down) return;
  for (int nt = 0; nt < n_tiles; ++nt) {
    const int c0 = nt * 8 + sub * 2;
    const int c1 = c0 + 1;
    if (r0 < hidden) {
      if (c0 < t_len) sorted_down[(size_t)(t_start + c0) * hidden + r0] = acc_d[nt][0];
      if (c1 < t_len) sorted_down[(size_t)(t_start + c1) * hidden + r0] = acc_d[nt][1];
    }
    if (r1 < hidden) {
      if (c0 < t_len) sorted_down[(size_t)(t_start + c0) * hidden + r1] = acc_d[nt][2];
      if (c1 < t_len) sorted_down[(size_t)(t_start + c1) * hidden + r1] = acc_d[nt][3];
    }
  }
}

__global__ void k_qwen4moe_moe_grouped_reduce_f32(
    const float *__restrict__ sorted_down,
    const int *__restrict__ tok_slot,
    const float *__restrict__ pair_weights,
    float *__restrict__ d_moe_out,
    int P, int top_k, int hidden) {
  const int t = (int)blockIdx.y;
  const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (t >= P || d >= hidden) return;
  float acc = 0.0f;
  const int base = t * top_k;
  for (int k = 0; k < top_k; ++k) {
    const int m = tok_slot[base + k];
    acc += pair_weights[base + k] * sorted_down[(size_t)m * hidden + d];
  }
  d_moe_out[(size_t)t * hidden + d] = acc;
}

__global__ void k_qwen4moe_fill_slab_ptrs(
    const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const uint8_t **out_g, const uint8_t **out_u, const uint8_t **out_d,
    int num_experts) {
  for (int e = (int)threadIdx.x; e < num_experts; e += (int)blockDim.x) {
    if (out_g && gate_slab) out_g[e] = gate_slab + (size_t)e * gate_stride;
    if (out_u && up_slab) out_u[e] = up_slab + (size_t)e * up_stride;
    if (out_d && down_slab) out_d[e] = down_slab + (size_t)e * down_stride;
  }
}

static inline int qwen4_pf_try_argpack_moe_gate_up(
    const void *const *g_ptrs, const void *const *u_ptrs,
    int in_dim, int inter, int tile_t, int max_tiles,
    bool &ran_fused_q8) {
  ran_fused_q8 = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP
  if (tile_t <= 16 &&
      fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP) &&
      g_qwen4_pf_moep.d_hr_meta && g_qwen4_pf_moep.sorted_mid) {
    FakSlotArgPack pack{};
    pack.a0 = (uint64_t)(uintptr_t)g_ptrs;
    pack.a1 = (uint64_t)(uintptr_t)u_ptrs;
    pack.a2 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.d_hr_meta;
    pack.a3 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.x_q8;
    pack.a4 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.sorted_mid;
    pack.a5 = (uint64_t)(uint32_t)in_dim | ((uint64_t)(uint32_t)inter << 32);
    pack.a6 = (uint64_t)(uint32_t)tile_t | ((uint64_t)(uint32_t)max_tiles << 32);
    pack.a7 = 0u;
    if (fcuda_hotreload_try_argpack_slot(
            FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP,
            (unsigned int)((inter + 63) / 64), (unsigned int)max_tiles, 1u, 128u, &pack)) {
      return 1;
    }
  }
#else
  (void)g_ptrs; (void)u_ptrs; (void)in_dim; (void)inter; (void)tile_t; (void)max_tiles;
#endif
  return 0;
}

static inline int qwen4_pf_try_argpack_moe_down(
    const void *const *d_ptrs, float *d_moe_out,
    int inter, int hidden, int tile_t, int max_tiles,
    bool &ran_direct_out) {
  ran_direct_out = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN
  if (tile_t <= 16 &&
      fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN) &&
      g_qwen4_pf_moep.d_hr_meta && g_qwen4_pf_moep.sorted_down) {
    FakSlotArgPack pack{};
    pack.a0 = (uint64_t)(uintptr_t)d_ptrs;
    pack.a1 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.d_hr_meta;
    pack.a2 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.mid_q8;
    pack.a3 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.sorted_down;
    pack.a4 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.pair_weights;
    pack.a5 = (uint64_t)(uint32_t)inter | ((uint64_t)(uint32_t)hidden << 32);
    pack.a6 = (uint64_t)(uint32_t)tile_t | ((uint64_t)(uint32_t)max_tiles << 32);
    pack.a7 = 0u;
    if (fcuda_hotreload_try_argpack_slot(
            FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN,
            (unsigned int)((hidden + 63) / 64), (unsigned int)max_tiles, 1u, 128u, &pack)) {
      return 1;
    }
  }
  (void)d_moe_out;
#else
  (void)d_ptrs; (void)d_moe_out; (void)inter; (void)hidden; (void)tile_t; (void)max_tiles;
#endif
  return 0;
}

__launch_bounds__(128)
__global__ void k_qwen4moe_moe_batch_decode_gate_up_f32(
    const uint8_t *__restrict__ gate_slab, const uint8_t *__restrict__ up_slab,
    size_t gate_stride, size_t up_stride,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ x_q8,
    const int *__restrict__ pair_eids,
    float *__restrict__ mid_out,
    int hidden, int inter, int top_k) {
  using namespace trantor_q4k_mmvq;
  const int pair_idx = (int)blockIdx.y;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= inter) return;

  const int tok = pair_idx / top_k;
  const int eid = pair_eids[pair_idx];
  const block_q4_K *vg = (const block_q4_K *)(gate_slab + (size_t)eid * gate_stride);
  const block_q4_K *vu = (const block_q4_K *)(up_slab + (size_t)eid * up_stride);
  const int blocks_per_row = hidden / QK_K;
  const int q8_per_row = hidden / QK8_1;
  const int sub_lane = lane & 15;
  const int bq8_offset = QR4_K * (sub_lane / 4);
  const int q4_lane = sub_lane & 3;
  const int j = bq8_offset / 2;
  const block_q8_1 *x_tok = x_q8 + (size_t)tok * q8_per_row;

  float tg = 0.0f;
  float tu = 0.0f;
  for (int kbx = lane >> 4; kbx < blocks_per_row; kbx += 2) {
    const int ib = row * blocks_per_row + kbx;
    const block_q4_K *bg = vg + ib;
    const block_q4_K *bu = vu + ib;

    const int *q4g = (const int *)(bg->qs + 16 * bq8_offset + 4 * q4_lane);
    const int vg0 = __ldg(&q4g[0]);
    const int vg1 = __ldg(&q4g[4]);
    const int vg0_0 = vg0 & 0x0F0F0F0F;
    const int vg1_0 = vg1 & 0x0F0F0F0F;
    const int vg0_1 = (vg0 >> 4) & 0x0F0F0F0F;
    const int vg1_1 = (vg1 >> 4) & 0x0F0F0F0F;

    const uint16_t *gsc16 = (const uint16_t *)bg->scales;
    uint16_t gaux[2];
    if (j < 2) {
      gaux[0] = gsc16[j + 0] & 0x3f3f;
      gaux[1] = gsc16[j + 2] & 0x3f3f;
    } else {
      gaux[0] = ((gsc16[j + 2] >> 0) & 0x0f0f) | ((gsc16[j - 2] & 0xc0c0) >> 2);
      gaux[1] = ((gsc16[j + 2] >> 4) & 0x0f0f) | ((gsc16[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t *gsc = (const uint8_t *)gaux;
    const uint8_t *gm = gsc + 2;
    const float2 gdm = __half22float2(bg->dm);
    const float gd_sc0 = gdm.x * (float)gsc[0];
    const float gd_sc1 = gdm.x * (float)gsc[1];
    const float gd_m0 = gdm.y * (float)gm[0];
    const float gd_m1 = gdm.y * (float)gm[1];

    const int *q4u = (const int *)(bu->qs + 16 * bq8_offset + 4 * q4_lane);
    const int vu0 = __ldg(&q4u[0]);
    const int vu1 = __ldg(&q4u[4]);
    const int vu0_0 = vu0 & 0x0F0F0F0F;
    const int vu1_0 = vu1 & 0x0F0F0F0F;
    const int vu0_1 = (vu0 >> 4) & 0x0F0F0F0F;
    const int vu1_1 = (vu1 >> 4) & 0x0F0F0F0F;

    const uint16_t *usc16 = (const uint16_t *)bu->scales;
    uint16_t uaux[2];
    if (j < 2) {
      uaux[0] = usc16[j + 0] & 0x3f3f;
      uaux[1] = usc16[j + 2] & 0x3f3f;
    } else {
      uaux[0] = ((usc16[j + 2] >> 0) & 0x0f0f) | ((usc16[j - 2] & 0xc0c0) >> 2);
      uaux[1] = ((usc16[j + 2] >> 4) & 0x0f0f) | ((usc16[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t *usc = (const uint8_t *)uaux;
    const uint8_t *um = usc + 2;
    const float2 udm = __half22float2(bu->dm);
    const float ud_sc0 = udm.x * (float)usc[0];
    const float ud_sc1 = udm.x * (float)usc[1];
    const float ud_m0 = udm.y * (float)um[0];
    const float ud_m1 = udm.y * (float)um[1];

    const int kby = kbx * (QK_K / QK8_1) + bq8_offset;
    const block_q8_1 *bq8_0 = x_tok + kby;
    const block_q8_1 *bq8_1 = bq8_0 + 1;
    const int *q8_0 = (const int *)bq8_0->qs + q4_lane;
    const int *q8_1 = (const int *)bq8_1->qs + q4_lane;
    const int u0 = __ldg(&q8_0[0]);
    const int u1 = __ldg(&q8_0[4]);
    const int u2 = __ldg(&q8_1[0]);
    const int u3 = __ldg(&q8_1[4]);
    const float d8_0 = __low2float(bq8_0->ds);
    const float d8_1 = __low2float(bq8_1->ds);
    const int dot2_0 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
    const int dot2_1 = __dp4a(0x01010101, u3, __dp4a(0x01010101, u2, 0));
    const int gdot1_0 = __dp4a(vg1_0, u1, __dp4a(vg0_0, u0, 0));
    const int gdot1_1 = __dp4a(vg1_1, u3, __dp4a(vg0_1, u2, 0));
    const int udot1_0 = __dp4a(vu1_0, u1, __dp4a(vu0_0, u0, 0));
    const int udot1_1 = __dp4a(vu1_1, u3, __dp4a(vu0_1, u2, 0));
    tg += d8_0 * (gd_sc0 * (float)gdot1_0 - gd_m0 * (float)dot2_0)
        + d8_1 * (gd_sc1 * (float)gdot1_1 - gd_m1 * (float)dot2_1);
    tu += d8_0 * (ud_sc0 * (float)udot1_0 - ud_m0 * (float)dot2_0)
        + d8_1 * (ud_sc1 * (float)udot1_1 - ud_m1 * (float)dot2_1);
  }
  const float gv = warp_reduce_sum<32>(tg);
  const float uv = warp_reduce_sum<32>(tu);
  if (lane == 0) {
    mid_out[(size_t)pair_idx * inter + row] = qwen4_pf_silu(gv) * uv;
  }
}

__launch_bounds__(128)
__global__ void k_qwen4moe_moe_batch_decode_down_f32(
    const uint8_t *__restrict__ down_slab, size_t down_stride,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ mid_q8,
    const int *__restrict__ pair_eids,
    const float *__restrict__ pair_weights,
    float *__restrict__ moe_out,
    int inter, int hidden, int top_k) {
  using namespace trantor_q4k_mmvq;
  const int tok = (int)blockIdx.y;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= hidden) return;

  const int blocks_per_row = inter / QK_K;
  const int q8_per_row = inter / QK8_1;
  const int sub_lane = lane & 15;
  const int bq8_offset = QR4_K * (sub_lane / 4);
  const int q4_lane = sub_lane & 3;
  const int j = bq8_offset / 2;

  float total = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int pair_idx = tok * top_k + k;
    const int eid = pair_eids[pair_idx];
    const float w = pair_weights[pair_idx];
    const block_q4_K *vd = (const block_q4_K *)(down_slab + (size_t)eid * down_stride);
    const block_q8_1 *m_pair = mid_q8 + (size_t)pair_idx * q8_per_row;

    float acc = 0.0f;
    for (int kbx = lane >> 4; kbx < blocks_per_row; kbx += 2) {
      const block_q4_K *bd = vd + (row * blocks_per_row + kbx);
      const int *q4d = (const int *)(bd->qs + 16 * bq8_offset + 4 * q4_lane);
      const int vd0 = __ldg(&q4d[0]);
      const int vd1 = __ldg(&q4d[4]);
      const int vd0_0 = vd0 & 0x0F0F0F0F;
      const int vd1_0 = vd1 & 0x0F0F0F0F;
      const int vd0_1 = (vd0 >> 4) & 0x0F0F0F0F;
      const int vd1_1 = (vd1 >> 4) & 0x0F0F0F0F;

      const uint16_t *dsc16 = (const uint16_t *)bd->scales;
      uint16_t daux[2];
      if (j < 2) {
        daux[0] = dsc16[j + 0] & 0x3f3f;
        daux[1] = dsc16[j + 2] & 0x3f3f;
      } else {
        daux[0] = ((dsc16[j + 2] >> 0) & 0x0f0f) | ((dsc16[j - 2] & 0xc0c0) >> 2);
        daux[1] = ((dsc16[j + 2] >> 4) & 0x0f0f) | ((dsc16[j - 0] & 0xc0c0) >> 2);
      }
      const uint8_t *dsc = (const uint8_t *)daux;
      const uint8_t *dm = dsc + 2;
      const float2 ddm = __half22float2(bd->dm);
      const float dd_sc0 = ddm.x * (float)dsc[0];
      const float dd_sc1 = ddm.x * (float)dsc[1];
      const float dd_m0 = ddm.y * (float)dm[0];
      const float dd_m1 = ddm.y * (float)dm[1];

      const int kby = kbx * (QK_K / QK8_1) + bq8_offset;
      const block_q8_1 *bq8_0 = m_pair + kby;
      const block_q8_1 *bq8_1 = bq8_0 + 1;
      const int *q8_0 = (const int *)bq8_0->qs + q4_lane;
      const int *q8_1 = (const int *)bq8_1->qs + q4_lane;
      const int u0 = __ldg(&q8_0[0]);
      const int u1 = __ldg(&q8_0[4]);
      const int u2 = __ldg(&q8_1[0]);
      const int u3 = __ldg(&q8_1[4]);
      const float d8_0 = __low2float(bq8_0->ds);
      const float d8_1 = __low2float(bq8_1->ds);
      const int dot2_0 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
      const int dot2_1 = __dp4a(0x01010101, u3, __dp4a(0x01010101, u2, 0));
      const int ddot1_0 = __dp4a(vd1_0, u1, __dp4a(vd0_0, u0, 0));
      const int ddot1_1 = __dp4a(vd1_1, u3, __dp4a(vd0_1, u2, 0));
      acc += d8_0 * (dd_sc0 * (float)ddot1_0 - dd_m0 * (float)dot2_0)
           + d8_1 * (dd_sc1 * (float)ddot1_1 - dd_m1 * (float)dot2_1);
    }
    const float dv = warp_reduce_sum<32>(acc);
    if (lane == 0) total += w * dv;
  }
  if (lane == 0) {
    moe_out[(size_t)tok * hidden + row] = total;
  }
}

extern "C" int fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32(
    const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const float *d_gate_logits, const float *d_x, float *d_moe_out,
    int P, int num_experts, int top_k, int norm_topk, int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  if (!gate_slab || !up_slab || !down_slab || !d_gate_logits || !d_x || !d_moe_out) return -1;
  if (P <= 0 || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > num_experts || inter <= 0 || hidden <= 0) return -1;
  if ((inter % QK_K) != 0 || (hidden % QK_K) != 0) return -1;

  const bool sm80 = qwen4_pf_device_supports_sm80();
  bool hr_gu_active = fcuda_hotreload_active(FCUDA_HR_QWEN4_MOE_PREFILL) != 0;
  bool hr_dn_active = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP)) hr_gu_active = true;
#endif
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN)) hr_dn_active = true;
#endif
  const bool use_batch_pair = (P <= 32);
  const bool need_mid = !sm80 || hr_gu_active || use_batch_pair;
  const bool need_down = !use_batch_pair;
  int rc = qwen4_pf_ensure_moe_scratch(P, num_experts, top_k, inter, hidden, need_mid, need_down);
  if (rc != 0) return rc;

  if (use_batch_pair) {
    const int total_pairs = P * top_k;
    k_qwen4moe_prefill_route_topk_batch_f32<<<P, 256, 0, g_stream>>>(
        d_gate_logits, g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights, P, num_experts, top_k, norm_topk);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    quantize_q8_1<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(d_x, g_qwen4_pf_moep.x_q8, hidden);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    bool gu_dispatched = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_BATCH_DECODE_GATE_UP
    if (gate_stride == up_stride &&
        fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_BATCH_DECODE_GATE_UP)) {
      FakSlotArgPack pack{};
      pack.a0 = (uint64_t)(uintptr_t)gate_slab;
      pack.a1 = (uint64_t)(uintptr_t)up_slab;
      pack.a2 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.x_q8;
      pack.a3 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.pair_eids;
      pack.a4 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.sorted_mid;
      pack.a5 = (uint64_t)gate_stride;
      pack.a6 = ((uint64_t)(uint32_t)hidden << 32) | (uint64_t)(uint32_t)inter;
      pack.a7 = ((uint32_t)P << 16) | (uint32_t)top_k;
      if (fcuda_hotreload_try_argpack_slot(
              FCUDA_HR_ARGPACK_QWEN4_MOE_BATCH_DECODE_GATE_UP,
              (unsigned int)((inter + 3) / 4), (unsigned int)total_pairs, 1u, 128u, &pack)) {
        gu_dispatched = true;
      }
    }
#endif
    if (!gu_dispatched) {
      k_qwen4moe_moe_batch_decode_gate_up_f32<<<dim3((inter + 3) / 4, total_pairs), 128, 0, g_stream>>>(
          gate_slab, up_slab, gate_stride, up_stride,
          g_qwen4_pf_moep.x_q8, g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.sorted_mid,
          hidden, inter, top_k);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    quantize_q8_1<<<dim3((inter + 255) / 256, total_pairs), 256, 0, g_stream>>>(
        g_qwen4_pf_moep.sorted_mid, g_qwen4_pf_moep.mid_q8, inter);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    bool dn_dispatched = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_BATCH_DECODE_DOWN
    if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_BATCH_DECODE_DOWN)) {
      FakSlotArgPack pack{};
      pack.a0 = (uint64_t)(uintptr_t)down_slab;
      pack.a1 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.mid_q8;
      pack.a2 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.pair_eids;
      pack.a3 = (uint64_t)(uintptr_t)g_qwen4_pf_moep.pair_weights;
      pack.a4 = (uint64_t)(uintptr_t)d_moe_out;
      pack.a5 = (uint64_t)down_stride;
      pack.a6 = ((uint64_t)(uint32_t)inter << 32) | (uint64_t)(uint32_t)hidden;
      pack.a7 = ((uint32_t)P << 16) | (uint32_t)top_k;
      if (fcuda_hotreload_try_argpack_slot(
              FCUDA_HR_ARGPACK_QWEN4_MOE_BATCH_DECODE_DOWN,
              (unsigned int)((hidden + 3) / 4), (unsigned int)P, 1u, 128u, &pack)) {
        dn_dispatched = true;
      }
    }
#endif
    if (!dn_dispatched) {
      k_qwen4moe_moe_batch_decode_down_f32<<<dim3((hidden + 3) / 4, P), 128, 0, g_stream>>>(
          down_slab, down_stride,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights,
          d_moe_out, inter, hidden, top_k);
    }
    return (int)cudaGetLastError();
  }

  const uint8_t *use_gate = gate_slab;
  const uint8_t *use_up = up_slab;
  const uint8_t *use_down = down_slab;
  bool staged_host = false;
  const size_t g_bytes = (size_t)num_experts * gate_stride;
  const size_t u_bytes = (size_t)num_experts * up_stride;
  const size_t d_bytes = (size_t)num_experts * down_stride;
  const size_t gd_bytes = g_bytes > d_bytes ? g_bytes : d_bytes;
  cudaPointerAttributes attr{};
  if (P >= 64 && cudaPointerGetAttributes(&attr, gate_slab) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
    if (qwen4_pf_ensure_moe_stage_slab(gd_bytes, u_bytes) == 0) {
      if (cudaMemcpyAsync(g_qwen4_pf_moep.stage_gate, gate_slab, g_bytes, cudaMemcpyDefault, g_stream) == cudaSuccess &&
          cudaMemcpyAsync(g_qwen4_pf_moep.stage_up, up_slab, u_bytes, cudaMemcpyDefault, g_stream) == cudaSuccess) {
        use_gate = g_qwen4_pf_moep.stage_gate;
        use_up = g_qwen4_pf_moep.stage_up;
        use_down = g_qwen4_pf_moep.stage_gate;
        staged_host = true;
      }
    }
  }

  const int total_pairs = P * top_k;
  const bool use_small_tile = (P <= 1024) && sm80 && !fcuda_hotreload_active(FCUDA_HR_QWEN4_MOE_PREFILL);
  const int tile_t = use_small_tile ? 16 : kQwen4PfMoEGroupTileT;
  const int max_tiles = num_experts + (total_pairs + tile_t - 1) / tile_t;

  k_qwen4moe_prefill_route_topk_batch_f32<<<P, 256, 0, g_stream>>>(
      d_gate_logits, g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights, P, num_experts, top_k, norm_topk);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (use_small_tile) {
    k_qwen4moe_moe_group_sort_tiles<16><<<1, 256, 0, g_stream>>>(
        g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights,
        g_qwen4_pf_moep.exp_counts, g_qwen4_pf_moep.exp_offsets, g_qwen4_pf_moep.exp_cursor,
        g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w, g_qwen4_pf_moep.tok_slot,
        g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
        g_qwen4_pf_moep.num_tiles, P, num_experts, top_k);
  } else {
    k_qwen4moe_moe_group_sort_tiles<<<1, 256, 0, g_stream>>>(
        g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights,
        g_qwen4_pf_moep.exp_counts, g_qwen4_pf_moep.exp_offsets, g_qwen4_pf_moep.exp_cursor,
        g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w, g_qwen4_pf_moep.tok_slot,
        g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
        g_qwen4_pf_moep.num_tiles, P, num_experts, top_k);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  quantize_q8_1<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(d_x, g_qwen4_pf_moep.x_q8, hidden);
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  bool slab_ptrs_filled = false;
  bool fused_mid_q8 = false;
  bool gu_done = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP)) {
    k_qwen4moe_fill_slab_ptrs<<<1, 256, 0, g_stream>>>(
        use_gate, use_up, use_down, gate_stride, up_stride, down_stride,
        g_qwen4_pf_moep.lru_g_ptrs, g_qwen4_pf_moep.lru_u_ptrs, g_qwen4_pf_moep.lru_d_ptrs, num_experts);
    slab_ptrs_filled = true;
    if (qwen4_pf_try_argpack_moe_gate_up(
            (const void *const *)g_qwen4_pf_moep.lru_g_ptrs,
            (const void *const *)g_qwen4_pf_moep.lru_u_ptrs,
            hidden, inter, tile_t, max_tiles, fused_mid_q8)) {
      gu_done = true;
    }
  }
#endif
  if (!gu_done) {
    if (fcuda_hotreload_try_qwen4_moe_grouped_prefill(
            use_gate, use_up, gate_stride, up_stride,
            g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
            g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok,
            g_qwen4_pf_moep.x_q8, g_qwen4_pf_moep.sorted_mid, hidden, inter, max_tiles)) {
      gu_done = true;
    } else if (use_small_tile) {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_tc_f32<false, 16><<<dim3((inter + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          use_gate, use_up, gate_stride, up_stride, nullptr, nullptr,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8,
          nullptr, g_qwen4_pf_moep.mid_q8, hidden, inter);
      fused_mid_q8 = true;
    } else if (sm80) {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_tc_f32<false><<<dim3((inter + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          use_gate, use_up, gate_stride, up_stride, nullptr, nullptr,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8,
          nullptr, g_qwen4_pf_moep.mid_q8, hidden, inter);
      fused_mid_q8 = true;
    } else {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_f32<false><<<dim3((inter + 3) / 4, max_tiles), 128, 0, g_stream>>>(
          use_gate, use_up, gate_stride, up_stride, nullptr, nullptr,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8, g_qwen4_pf_moep.sorted_mid,
          hidden, inter);
    }
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (!fused_mid_q8) {
    quantize_q8_1<<<dim3((inter + 255) / 256, total_pairs), 256, 0, g_stream>>>(
        g_qwen4_pf_moep.sorted_mid, g_qwen4_pf_moep.mid_q8, inter);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
  }

  if (staged_host) {
    err = cudaMemcpyAsync(g_qwen4_pf_moep.stage_gate, down_slab, d_bytes, cudaMemcpyDefault, g_stream);
    if (err != cudaSuccess) return (int)err;
  }

  bool direct_out = false;
  bool dn_done = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN)) {
    if (!slab_ptrs_filled) {
      k_qwen4moe_fill_slab_ptrs<<<1, 256, 0, g_stream>>>(
          nullptr, nullptr, use_down, 0, 0, down_stride,
          nullptr, nullptr, g_qwen4_pf_moep.lru_d_ptrs, num_experts);
    }
    if (qwen4_pf_try_argpack_moe_down(
            (const void *const *)g_qwen4_pf_moep.lru_d_ptrs, d_moe_out,
            inter, hidden, tile_t, max_tiles, direct_out)) {
      dn_done = true;
    }
  }
#endif
  (void)slab_ptrs_filled;
  if (!dn_done) {
    if (use_small_tile) {
      k_qwen4moe_moe_grouped_q4k_down_scatter_tc_f32<false, 16><<<dim3((hidden + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          use_down, down_stride, nullptr,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, nullptr, inter, hidden);
    } else if (sm80) {
      k_qwen4moe_moe_grouped_q4k_down_scatter_tc_f32<false><<<dim3((hidden + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          use_down, down_stride, nullptr,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, nullptr, inter, hidden);
    } else {
      k_qwen4moe_moe_grouped_q4k_down_scatter_f32<false><<<dim3((hidden + 3) / 4, max_tiles), 128, 0, g_stream>>>(
          use_down, down_stride, nullptr,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, inter, hidden);
    }
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (!direct_out) {
    k_qwen4moe_moe_grouped_reduce_f32<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(
        g_qwen4_pf_moep.sorted_down, g_qwen4_pf_moep.tok_slot, g_qwen4_pf_moep.pair_weights,
        d_moe_out, P, top_k, hidden);
  }
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_moe_q4k_ptrs_prefill_grouped_f32(
    const void *d_gate_ptrs, const void *d_up_ptrs, const void *d_down_ptrs,
    const float *d_gate_logits, const float *d_x, float *d_moe_out,
    int P, int num_experts, int top_k, int norm_topk, int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  if (!d_gate_ptrs || !d_up_ptrs || !d_down_ptrs || !d_gate_logits || !d_x || !d_moe_out) return -1;
  if (P <= 0 || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > num_experts || inter <= 0 || hidden <= 0) return -1;
  if ((inter % QK_K) != 0 || (hidden % QK_K) != 0) return -1;
  const bool sm80 = qwen4_pf_device_supports_sm80();
  bool hr_gu_active = false;
  bool hr_dn_active = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP)) hr_gu_active = true;
#endif
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN)) hr_dn_active = true;
#endif
  int rc = qwen4_pf_ensure_moe_scratch(P, num_experts, top_k, inter, hidden, !sm80 || hr_gu_active, true);
  if (rc != 0) return rc;

  const int total_pairs = P * top_k;
  const bool use_small_tile = (P <= 1024) && sm80;
  const int tile_t = use_small_tile ? 16 : kQwen4PfMoEGroupTileT;
  const int max_tiles = num_experts + (total_pairs + tile_t - 1) / tile_t;

  k_qwen4moe_prefill_route_topk_batch_f32<<<P, 256, 0, g_stream>>>(
      d_gate_logits, g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights, P, num_experts, top_k, norm_topk);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (use_small_tile) {
    k_qwen4moe_moe_group_sort_tiles<16><<<1, 256, 0, g_stream>>>(
        g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights,
        g_qwen4_pf_moep.exp_counts, g_qwen4_pf_moep.exp_offsets, g_qwen4_pf_moep.exp_cursor,
        g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w, g_qwen4_pf_moep.tok_slot,
        g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
        g_qwen4_pf_moep.num_tiles, P, num_experts, top_k);
  } else {
    k_qwen4moe_moe_group_sort_tiles<<<1, 256, 0, g_stream>>>(
        g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights,
        g_qwen4_pf_moep.exp_counts, g_qwen4_pf_moep.exp_offsets, g_qwen4_pf_moep.exp_cursor,
        g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w, g_qwen4_pf_moep.tok_slot,
        g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
        g_qwen4_pf_moep.num_tiles, P, num_experts, top_k);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  quantize_q8_1<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(d_x, g_qwen4_pf_moep.x_q8, hidden);
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  const void *const *g_ptrs = (const void *const *)d_gate_ptrs;
  const void *const *u_ptrs = (const void *const *)d_up_ptrs;
  const void *const *d_ptrs = (const void *const *)d_down_ptrs;

  bool fused_mid_q8 = false;
  if (!qwen4_pf_try_argpack_moe_gate_up(g_ptrs, u_ptrs, hidden, inter, tile_t, max_tiles, fused_mid_q8)) {
    if (use_small_tile) {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_tc_f32<true, 16><<<dim3((inter + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, nullptr, 0, 0, g_ptrs, u_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8,
          nullptr, g_qwen4_pf_moep.mid_q8, hidden, inter);
      fused_mid_q8 = true;
    } else if (sm80) {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_tc_f32<true><<<dim3((inter + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, nullptr, 0, 0, g_ptrs, u_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8,
          nullptr, g_qwen4_pf_moep.mid_q8, hidden, inter);
      fused_mid_q8 = true;
    } else {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_f32<true><<<dim3((inter + 3) / 4, max_tiles), 128, 0, g_stream>>>(
          nullptr, nullptr, 0, 0, g_ptrs, u_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8, g_qwen4_pf_moep.sorted_mid,
          hidden, inter);
    }
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (!fused_mid_q8) {
    quantize_q8_1<<<dim3((inter + 255) / 256, total_pairs), 256, 0, g_stream>>>(
        g_qwen4_pf_moep.sorted_mid, g_qwen4_pf_moep.mid_q8, inter);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
  }

  bool direct_out = false;
  if (!qwen4_pf_try_argpack_moe_down(d_ptrs, d_moe_out, inter, hidden, tile_t, max_tiles, direct_out)) {
    if (use_small_tile) {
      k_qwen4moe_moe_grouped_q4k_down_scatter_tc_f32<true, 16><<<dim3((hidden + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, 0, d_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, nullptr, inter, hidden);
    } else if (sm80) {
      k_qwen4moe_moe_grouped_q4k_down_scatter_tc_f32<true><<<dim3((hidden + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, 0, d_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, nullptr, inter, hidden);
    } else {
      k_qwen4moe_moe_grouped_q4k_down_scatter_f32<true><<<dim3((hidden + 3) / 4, max_tiles), 128, 0, g_stream>>>(
          nullptr, 0, d_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, inter, hidden);
    }
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (!direct_out) {
    k_qwen4moe_moe_grouped_reduce_f32<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(
        g_qwen4_pf_moep.sorted_down, g_qwen4_pf_moep.tok_slot, g_qwen4_pf_moep.pair_weights,
        d_moe_out, P, top_k, hidden);
  }
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_resolve_lru_expert_table(
    int layer,
    const uint8_t *__restrict__ gate_mapped, const uint8_t *__restrict__ up_mapped, const uint8_t *__restrict__ down_mapped,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const uint8_t *__restrict__ d_lru_gate, const uint8_t *__restrict__ d_lru_up, const uint8_t *__restrict__ d_lru_down,
    const int *__restrict__ d_slot_map, int num_experts,
    const int *__restrict__ exp_counts,
    const uint8_t **__restrict__ out_gate_ptrs, const uint8_t **__restrict__ out_up_ptrs, const uint8_t **__restrict__ out_down_ptrs,
    int *__restrict__ miss_layers, int *__restrict__ miss_eids, int *__restrict__ miss_count, int miss_cap,
    uint8_t *__restrict__ d_ref_bits, unsigned long long *__restrict__ d_hit_count) {
  for (int eid = (int)threadIdx.x; eid < num_experts; eid += (int)blockDim.x) {
    const int cnt = exp_counts[eid];
    const int lru_idx = d_slot_map[layer * num_experts + eid];
    if (lru_idx >= 0) {
      out_gate_ptrs[eid] = d_lru_gate + (size_t)lru_idx * gate_stride;
      out_up_ptrs[eid] = d_lru_up + (size_t)lru_idx * up_stride;
      out_down_ptrs[eid] = d_lru_down + (size_t)lru_idx * down_stride;
      if (cnt > 0) {
        d_ref_bits[lru_idx] = 1;
        if (d_hit_count) atomicAdd(d_hit_count, 1ULL);
      }
    } else {
      out_gate_ptrs[eid] = gate_mapped + (size_t)eid * gate_stride;
      out_up_ptrs[eid] = up_mapped + (size_t)eid * up_stride;
      out_down_ptrs[eid] = down_mapped + (size_t)eid * down_stride;
      if (cnt > 0) {
        int pos = atomicAdd(miss_count, 1);
        if (pos < miss_cap) {
          miss_layers[pos] = layer;
          miss_eids[pos] = eid;
        }
      }
    }
  }
}

extern "C" int fcuda_qwen4moe_moe_q4k_mapped_lru_batch_f32(
    int layer,
    const uint8_t *gate_mapped, const uint8_t *up_mapped, const uint8_t *down_mapped,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const float *d_gate_logits, const float *d_x, float *d_moe_out,
    int P, int num_experts, int top_k, int norm_topk, int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  if (!gate_mapped || !up_mapped || !down_mapped || !d_gate_logits || !d_x || !d_moe_out) return -1;
  if (P <= 0 || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > num_experts || inter <= 0 || hidden <= 0) return -1;
  if ((inter % QK_K) != 0 || (hidden % QK_K) != 0) return -1;
  if (!g_q4_lru.ready || layer < 0 || layer >= g_q4_lru.num_layers ||
      !g_q4_lru.is_mapped[layer] || num_experts > g_q4_lru.num_experts ||
      gate_stride != g_q4_lru.gate_stride || up_stride != g_q4_lru.up_stride || down_stride != g_q4_lru.down_stride) {
    return fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32(
        gate_mapped, up_mapped, down_mapped, gate_stride, up_stride, down_stride,
        d_gate_logits, d_x, d_moe_out, P, num_experts, top_k, norm_topk, inter, hidden);
  }
  const bool sm80 = qwen4_pf_device_supports_sm80();
  bool hr_gu_active = false;
  bool hr_dn_active = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_GATE_UP)) hr_gu_active = true;
#endif
#ifdef FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_MOE_PREFILL_PTRS_DOWN)) hr_dn_active = true;
#endif
  int rc = qwen4_pf_ensure_moe_scratch(P, num_experts, top_k, inter, hidden, !sm80 || hr_gu_active, true);
  if (rc != 0) return rc;

  const int total_pairs = P * top_k;
  const bool use_small_tile = (P <= 1024) && sm80;
  const int tile_t = use_small_tile ? 16 : kQwen4PfMoEGroupTileT;
  const int max_tiles = num_experts + (total_pairs + tile_t - 1) / tile_t;

  k_qwen4moe_prefill_route_topk_batch_f32<<<P, 256, 0, g_stream>>>(
      d_gate_logits, g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights, P, num_experts, top_k, norm_topk);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (use_small_tile) {
    k_qwen4moe_moe_group_sort_tiles<16><<<1, 256, 0, g_stream>>>(
        g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights,
        g_qwen4_pf_moep.exp_counts, g_qwen4_pf_moep.exp_offsets, g_qwen4_pf_moep.exp_cursor,
        g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w, g_qwen4_pf_moep.tok_slot,
        g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
        g_qwen4_pf_moep.num_tiles, P, num_experts, top_k);
  } else {
    k_qwen4moe_moe_group_sort_tiles<<<1, 256, 0, g_stream>>>(
        g_qwen4_pf_moep.pair_eids, g_qwen4_pf_moep.pair_weights,
        g_qwen4_pf_moep.exp_counts, g_qwen4_pf_moep.exp_offsets, g_qwen4_pf_moep.exp_cursor,
        g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w, g_qwen4_pf_moep.tok_slot,
        g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
        g_qwen4_pf_moep.num_tiles, P, num_experts, top_k);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  k_qwen4moe_resolve_lru_expert_table<<<1, 256, 0, g_stream>>>(
      layer, gate_mapped, up_mapped, down_mapped, gate_stride, up_stride, down_stride,
      g_q4_lru.d_gate, g_q4_lru.d_up, g_q4_lru.d_down,
      g_q4_lru.d_slot_map, num_experts,
      g_qwen4_pf_moep.exp_counts,
      g_qwen4_pf_moep.lru_g_ptrs, g_qwen4_pf_moep.lru_u_ptrs, g_qwen4_pf_moep.lru_d_ptrs,
      g_q4_lru.d_miss_layers, g_q4_lru.d_miss_eids, g_q4_lru.d_miss_count, Q4_LRU_MISS_CAP,
      g_q4_lru.d_ref_bits, g_q4_lru.stats_on ? g_q4_lru.d_hit_count : nullptr);
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  quantize_q8_1<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(d_x, g_qwen4_pf_moep.x_q8, hidden);
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  const void *const *g_ptrs = (const void *const *)g_qwen4_pf_moep.lru_g_ptrs;
  const void *const *u_ptrs = (const void *const *)g_qwen4_pf_moep.lru_u_ptrs;
  const void *const *d_ptrs = (const void *const *)g_qwen4_pf_moep.lru_d_ptrs;

  bool fused_mid_q8 = false;
  if (!qwen4_pf_try_argpack_moe_gate_up(g_ptrs, u_ptrs, hidden, inter, tile_t, max_tiles, fused_mid_q8)) {
    if (use_small_tile) {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_tc_f32<true, 16><<<dim3((inter + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, nullptr, 0, 0, g_ptrs, u_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8,
          nullptr, g_qwen4_pf_moep.mid_q8, hidden, inter);
      fused_mid_q8 = true;
    } else if (sm80) {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_tc_f32<true><<<dim3((inter + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, nullptr, 0, 0, g_ptrs, u_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8,
          nullptr, g_qwen4_pf_moep.mid_q8, hidden, inter);
      fused_mid_q8 = true;
    } else {
      k_qwen4moe_moe_grouped_q4k_gate_up_swiglu_f32<true><<<dim3((inter + 3) / 4, max_tiles), 128, 0, g_stream>>>(
          nullptr, nullptr, 0, 0, g_ptrs, u_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles, g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.x_q8, g_qwen4_pf_moep.sorted_mid,
          hidden, inter);
    }
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (!fused_mid_q8) {
    quantize_q8_1<<<dim3((inter + 255) / 256, total_pairs), 256, 0, g_stream>>>(
        g_qwen4_pf_moep.sorted_mid, g_qwen4_pf_moep.mid_q8, inter);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
  }

  bool direct_out = false;
  if (!qwen4_pf_try_argpack_moe_down(d_ptrs, d_moe_out, inter, hidden, tile_t, max_tiles, direct_out)) {
    if (use_small_tile) {
      k_qwen4moe_moe_grouped_q4k_down_scatter_tc_f32<true, 16><<<dim3((hidden + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, 0, d_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, nullptr, inter, hidden);
    } else if (sm80) {
      k_qwen4moe_moe_grouped_q4k_down_scatter_tc_f32<true><<<dim3((hidden + 63) / 64, max_tiles), 128, 0, g_stream>>>(
          nullptr, 0, d_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.sorted_tok, g_qwen4_pf_moep.sorted_w,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, nullptr, inter, hidden);
    } else {
      k_qwen4moe_moe_grouped_q4k_down_scatter_f32<true><<<dim3((hidden + 3) / 4, max_tiles), 128, 0, g_stream>>>(
          nullptr, 0, d_ptrs,
          g_qwen4_pf_moep.tile_eid, g_qwen4_pf_moep.tile_start, g_qwen4_pf_moep.tile_len,
          g_qwen4_pf_moep.num_tiles,
          g_qwen4_pf_moep.mid_q8, g_qwen4_pf_moep.sorted_down, inter, hidden);
    }
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  if (!direct_out) {
    k_qwen4moe_moe_grouped_reduce_f32<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(
        g_qwen4_pf_moep.sorted_down, g_qwen4_pf_moep.tok_slot, g_qwen4_pf_moep.pair_weights,
        d_moe_out, P, top_k, hidden);
  }
  return (int)cudaGetLastError();
}

static constexpr int kQwen4PfHostPtrRing = 4;

struct qwen4_pf_layer_stage_state {
  int ready = 0;
  int num_bufs = 0;
  int num_experts = 0;
  int stage_cap = 0;
  size_t gate_stride = 0;
  size_t up_stride = 0;
  size_t down_stride = 0;
  uint8_t *d_gate[2] = {nullptr, nullptr};
  uint8_t *d_up[2] = {nullptr, nullptr};
  uint8_t *d_down[2] = {nullptr, nullptr};
  const uint8_t **d_gate_ptrs[2] = {nullptr, nullptr};
  const uint8_t **d_up_ptrs[2] = {nullptr, nullptr};
  const uint8_t **d_down_ptrs[2] = {nullptr, nullptr};
  const uint8_t **h_gate_ptrs[kQwen4PfHostPtrRing] = {nullptr, nullptr, nullptr, nullptr};
  const uint8_t **h_up_ptrs[kQwen4PfHostPtrRing] = {nullptr, nullptr, nullptr, nullptr};
  const uint8_t **h_down_ptrs[kQwen4PfHostPtrRing] = {nullptr, nullptr, nullptr, nullptr};
  cudaEvent_t hptr_ev[kQwen4PfHostPtrRing] = {nullptr, nullptr, nullptr, nullptr};
  int hptr_ring_pos = 0;
  int is_lru_buf[2] = {0, 0};
  cudaStream_t h2d_stream = nullptr;
  cudaEvent_t pf_ev[2] = {nullptr, nullptr};
  cudaEvent_t comp_ev[2] = {nullptr, nullptr};
  cudaEvent_t lru_sync_ev = nullptr;
};

static qwen4_pf_layer_stage_state g_qwen4_pf_stage;

static int qwen4_pf_compute_max_layer_misses(int num_experts) {
  if (!g_q4_lru.ready || !g_q4_lru.cpu_slot_map || g_q4_lru.num_layers <= 0 || num_experts > g_q4_lru.num_experts) {
    return num_experts;
  }
  int max_misses = 0;
  bool any_mapped = false;
  for (int l = 0; l < g_q4_lru.num_layers; ++l) {
    if (!g_q4_lru.is_mapped[l]) continue;
    any_mapped = true;
    const int *row = g_q4_lru.cpu_slot_map + (size_t)l * (size_t)g_q4_lru.num_experts;
    int misses = 0;
    for (int e = 0; e < num_experts; ++e) {
      if (row[e] < 0) ++misses;
    }
    if (misses > max_misses) max_misses = misses;
  }
  if (!any_mapped) return num_experts;
  int cap = max_misses + 4;
  if (cap < 1) cap = 1;
  if (cap > num_experts) cap = num_experts;
  return cap;
}

extern "C" void fcuda_qwen4moe_layer_prefetch_close(void) {
  for (int b = 0; b < 2; ++b) {
    if (g_qwen4_pf_stage.d_gate[b]) {
      trantor_alloc_untrack(g_qwen4_pf_stage.d_gate[b]);
      cudaFree(g_qwen4_pf_stage.d_gate[b]);
    }
    if (g_qwen4_pf_stage.d_up[b]) {
      trantor_alloc_untrack(g_qwen4_pf_stage.d_up[b]);
      cudaFree(g_qwen4_pf_stage.d_up[b]);
    }
    if (g_qwen4_pf_stage.d_down[b]) {
      trantor_alloc_untrack(g_qwen4_pf_stage.d_down[b]);
      cudaFree(g_qwen4_pf_stage.d_down[b]);
    }
    if (g_qwen4_pf_stage.d_gate_ptrs[b]) {
      trantor_alloc_untrack(g_qwen4_pf_stage.d_gate_ptrs[b]);
      cudaFree(g_qwen4_pf_stage.d_gate_ptrs[b]);
    }
    if (g_qwen4_pf_stage.d_up_ptrs[b]) {
      trantor_alloc_untrack(g_qwen4_pf_stage.d_up_ptrs[b]);
      cudaFree(g_qwen4_pf_stage.d_up_ptrs[b]);
    }
    if (g_qwen4_pf_stage.d_down_ptrs[b]) {
      trantor_alloc_untrack(g_qwen4_pf_stage.d_down_ptrs[b]);
      cudaFree(g_qwen4_pf_stage.d_down_ptrs[b]);
    }
    if (g_qwen4_pf_stage.pf_ev[b]) cudaEventDestroy(g_qwen4_pf_stage.pf_ev[b]);
    if (g_qwen4_pf_stage.comp_ev[b]) cudaEventDestroy(g_qwen4_pf_stage.comp_ev[b]);
  }
  for (int r = 0; r < kQwen4PfHostPtrRing; ++r) {
    if (g_qwen4_pf_stage.h_gate_ptrs[r]) cudaFreeHost(g_qwen4_pf_stage.h_gate_ptrs[r]);
    if (g_qwen4_pf_stage.h_up_ptrs[r]) cudaFreeHost(g_qwen4_pf_stage.h_up_ptrs[r]);
    if (g_qwen4_pf_stage.h_down_ptrs[r]) cudaFreeHost(g_qwen4_pf_stage.h_down_ptrs[r]);
    if (g_qwen4_pf_stage.hptr_ev[r]) cudaEventDestroy(g_qwen4_pf_stage.hptr_ev[r]);
  }
  if (g_qwen4_pf_stage.lru_sync_ev) cudaEventDestroy(g_qwen4_pf_stage.lru_sync_ev);
  if (g_qwen4_pf_stage.h2d_stream) cudaStreamDestroy(g_qwen4_pf_stage.h2d_stream);
  memset(&g_qwen4_pf_stage, 0, sizeof(g_qwen4_pf_stage));
}

extern "C" int fcuda_qwen4moe_layer_prefetch_init(
    int num_experts, size_t gate_stride, size_t up_stride, size_t down_stride) {
  if (num_experts <= 0 || gate_stride == 0 || up_stride == 0 || down_stride == 0) return -1;
  const int want_cap = qwen4_pf_compute_max_layer_misses(num_experts);
  if (g_qwen4_pf_stage.ready && g_qwen4_pf_stage.num_experts == num_experts &&
      g_qwen4_pf_stage.stage_cap >= want_cap &&
      g_qwen4_pf_stage.gate_stride == gate_stride && g_qwen4_pf_stage.up_stride == up_stride &&
      g_qwen4_pf_stage.down_stride == down_stride) {
    return 0;
  }
  fcuda_qwen4moe_layer_prefetch_close();
  const size_t g_bytes = (size_t)want_cap * gate_stride;
  const size_t u_bytes = (size_t)want_cap * up_stride;
  const size_t d_bytes = (size_t)want_cap * down_stride;
  const size_t ptr_bytes = (size_t)num_experts * sizeof(const uint8_t *);
  const size_t one_slab = g_bytes + u_bytes + d_bytes;
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 1;
  int nbufs = 0;
  if (free_b >= 2 * one_slab + (384ULL << 20)) {
    nbufs = 2;
  } else if (free_b >= one_slab + (256ULL << 20)) {
    nbufs = 1;
  } else {
    return 1;
  }
  if (cudaStreamCreateWithFlags(&g_qwen4_pf_stage.h2d_stream, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreateWithFlags(&g_qwen4_pf_stage.lru_sync_ev, cudaEventDisableTiming) != cudaSuccess) {
    fcuda_qwen4moe_layer_prefetch_close();
    return 1;
  }
  for (int b = 0; b < nbufs; ++b) {
    if (fcuda_alloc_status(cudaMalloc(&g_qwen4_pf_stage.d_gate[b], g_bytes)) != cudaSuccess || !g_qwen4_pf_stage.d_gate[b] ||
        fcuda_alloc_status(cudaMalloc(&g_qwen4_pf_stage.d_up[b], u_bytes)) != cudaSuccess || !g_qwen4_pf_stage.d_up[b] ||
        fcuda_alloc_status(cudaMalloc(&g_qwen4_pf_stage.d_down[b], d_bytes)) != cudaSuccess || !g_qwen4_pf_stage.d_down[b] ||
        fcuda_alloc_status(cudaMalloc(&g_qwen4_pf_stage.d_gate_ptrs[b], ptr_bytes)) != cudaSuccess || !g_qwen4_pf_stage.d_gate_ptrs[b] ||
        fcuda_alloc_status(cudaMalloc(&g_qwen4_pf_stage.d_up_ptrs[b], ptr_bytes)) != cudaSuccess || !g_qwen4_pf_stage.d_up_ptrs[b] ||
        fcuda_alloc_status(cudaMalloc(&g_qwen4_pf_stage.d_down_ptrs[b], ptr_bytes)) != cudaSuccess || !g_qwen4_pf_stage.d_down_ptrs[b] ||
        cudaEventCreateWithFlags(&g_qwen4_pf_stage.pf_ev[b], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_qwen4_pf_stage.comp_ev[b], cudaEventDisableTiming) != cudaSuccess) {
      fcuda_qwen4moe_layer_prefetch_close();
      return 1;
    }
    trantor_alloc_track(g_qwen4_pf_stage.d_gate[b], TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-gate"), g_bytes);
    trantor_alloc_track(g_qwen4_pf_stage.d_up[b], TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-up"), u_bytes);
    trantor_alloc_track(g_qwen4_pf_stage.d_down[b], TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-down"), d_bytes);
    trantor_alloc_track(g_qwen4_pf_stage.d_gate_ptrs[b], TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-gptrs"), ptr_bytes);
    trantor_alloc_track(g_qwen4_pf_stage.d_up_ptrs[b], TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-uptrs"), ptr_bytes);
    trantor_alloc_track(g_qwen4_pf_stage.d_down_ptrs[b], TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-dptrs"), ptr_bytes);
    cudaEventRecord(g_qwen4_pf_stage.comp_ev[b], g_stream);
    cudaEventRecord(g_qwen4_pf_stage.pf_ev[b], g_qwen4_pf_stage.h2d_stream);
  }
  for (int r = 0; r < kQwen4PfHostPtrRing; ++r) {
    if (cudaHostAlloc(&g_qwen4_pf_stage.h_gate_ptrs[r], ptr_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_qwen4_pf_stage.h_up_ptrs[r], ptr_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_qwen4_pf_stage.h_down_ptrs[r], ptr_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_qwen4_pf_stage.hptr_ev[r], cudaEventDisableTiming) != cudaSuccess) {
      fcuda_qwen4moe_layer_prefetch_close();
      return 1;
    }
    cudaEventRecord(g_qwen4_pf_stage.hptr_ev[r], g_qwen4_pf_stage.h2d_stream);
  }
  g_qwen4_pf_stage.num_bufs = nbufs;
  g_qwen4_pf_stage.num_experts = num_experts;
  g_qwen4_pf_stage.stage_cap = want_cap;
  g_qwen4_pf_stage.gate_stride = gate_stride;
  g_qwen4_pf_stage.up_stride = up_stride;
  g_qwen4_pf_stage.down_stride = down_stride;
  g_qwen4_pf_stage.hptr_ring_pos = 0;
  g_qwen4_pf_stage.ready = 1;
  return 0;
}

extern "C" int fcuda_qwen4moe_layer_prefetch_begin(
    int buf_idx, const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped) {
  if (!g_qwen4_pf_stage.ready || buf_idx < 0 || !g_mapped || !u_mapped || !d_mapped) return -1;
  if (g_qwen4_pf_stage.stage_cap < g_qwen4_pf_stage.num_experts) return -1;
  const int b = buf_idx % g_qwen4_pf_stage.num_bufs;
  g_qwen4_pf_stage.is_lru_buf[b] = 0;
  const size_t g_bytes = (size_t)g_qwen4_pf_stage.num_experts * g_qwen4_pf_stage.gate_stride;
  const size_t u_bytes = (size_t)g_qwen4_pf_stage.num_experts * g_qwen4_pf_stage.up_stride;
  const size_t d_bytes = (size_t)g_qwen4_pf_stage.num_experts * g_qwen4_pf_stage.down_stride;
  cudaError_t e = cudaStreamWaitEvent(g_qwen4_pf_stage.h2d_stream, g_qwen4_pf_stage.comp_ev[b], 0);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(g_qwen4_pf_stage.d_gate[b], g_mapped, g_bytes, cudaMemcpyDefault, g_qwen4_pf_stage.h2d_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(g_qwen4_pf_stage.d_up[b], u_mapped, u_bytes, cudaMemcpyDefault, g_qwen4_pf_stage.h2d_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(g_qwen4_pf_stage.d_down[b], d_mapped, d_bytes, cudaMemcpyDefault, g_qwen4_pf_stage.h2d_stream);
  if (e != cudaSuccess) return (int)e;
  return (int)cudaEventRecord(g_qwen4_pf_stage.pf_ev[b], g_qwen4_pf_stage.h2d_stream);
}

extern "C" int fcuda_qwen4moe_layer_prefetch_begin_lru(
    int buf_idx, int layer, const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped) {
  if (!g_qwen4_pf_stage.ready || buf_idx < 0 || !g_mapped || !u_mapped || !d_mapped) return -1;
  if (!g_q4_lru.ready || !g_q4_lru.cpu_slot_map || layer < 0 || layer >= g_q4_lru.num_layers ||
      g_qwen4_pf_stage.num_experts > g_q4_lru.num_experts ||
      g_qwen4_pf_stage.gate_stride != g_q4_lru.gate_stride ||
      g_qwen4_pf_stage.up_stride != g_q4_lru.up_stride ||
      g_qwen4_pf_stage.down_stride != g_q4_lru.down_stride) {
    return 1;
  }
  const int b = buf_idx % g_qwen4_pf_stage.num_bufs;
  const int nexp = g_qwen4_pf_stage.num_experts;
  const int cap = g_qwen4_pf_stage.stage_cap;
  const size_t gs = g_qwen4_pf_stage.gate_stride;
  const size_t us = g_qwen4_pf_stage.up_stride;
  const size_t ds = g_qwen4_pf_stage.down_stride;

  cudaError_t e = cudaStreamWaitEvent(g_qwen4_pf_stage.h2d_stream, g_qwen4_pf_stage.comp_ev[b], 0);
  if (e != cudaSuccess) return (int)e;
  if (g_q4_lru.h2d_stream && g_qwen4_pf_stage.lru_sync_ev) {
    e = cudaEventRecord(g_qwen4_pf_stage.lru_sync_ev, g_q4_lru.h2d_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaStreamWaitEvent(g_qwen4_pf_stage.h2d_stream, g_qwen4_pf_stage.lru_sync_ev, 0);
    if (e != cudaSuccess) return (int)e;
  }

  const int r = g_qwen4_pf_stage.hptr_ring_pos;
  g_qwen4_pf_stage.hptr_ring_pos = (r + 1) & (kQwen4PfHostPtrRing - 1);
  if (cudaEventQuery(g_qwen4_pf_stage.hptr_ev[r]) == cudaErrorNotReady) {
    e = cudaEventSynchronize(g_qwen4_pf_stage.hptr_ev[r]);
    if (e != cudaSuccess) return (int)e;
  }
  const uint8_t **hg = g_qwen4_pf_stage.h_gate_ptrs[r];
  const uint8_t **hu = g_qwen4_pf_stage.h_up_ptrs[r];
  const uint8_t **hd = g_qwen4_pf_stage.h_down_ptrs[r];

  const int *slot_row = g_q4_lru.cpu_slot_map + (size_t)layer * (size_t)g_q4_lru.num_experts;
  int miss_dst = 0;
  int eid = 0;
  while (eid < nexp) {
    const int lru_slot = slot_row[eid];
    if (lru_slot >= 0) {
      hg[eid] = g_q4_lru.d_gate + (size_t)lru_slot * gs;
      hu[eid] = g_q4_lru.d_up + (size_t)lru_slot * us;
      hd[eid] = g_q4_lru.d_down + (size_t)lru_slot * ds;
      if (g_q4_lru.h_ref_bits) g_q4_lru.h_ref_bits[lru_slot] = 1;
      ++eid;
      continue;
    }
    if (miss_dst >= cap) {
      hg[eid] = g_mapped + (size_t)eid * gs;
      hu[eid] = u_mapped + (size_t)eid * us;
      hd[eid] = d_mapped + (size_t)eid * ds;
      ++eid;
      continue;
    }
    const int run_start = eid;
    const int dst_start = miss_dst;
    while (eid < nexp && slot_row[eid] < 0 && miss_dst < cap) {
      hg[eid] = g_qwen4_pf_stage.d_gate[b] + (size_t)miss_dst * gs;
      hu[eid] = g_qwen4_pf_stage.d_up[b] + (size_t)miss_dst * us;
      hd[eid] = g_qwen4_pf_stage.d_down[b] + (size_t)miss_dst * ds;
      ++miss_dst;
      ++eid;
    }
    const int run_len = eid - run_start;
    e = cudaMemcpyAsync(
        g_qwen4_pf_stage.d_gate[b] + (size_t)dst_start * gs,
        g_mapped + (size_t)run_start * gs,
        (size_t)run_len * gs, cudaMemcpyDefault, g_qwen4_pf_stage.h2d_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaMemcpyAsync(
        g_qwen4_pf_stage.d_up[b] + (size_t)dst_start * us,
        u_mapped + (size_t)run_start * us,
        (size_t)run_len * us, cudaMemcpyDefault, g_qwen4_pf_stage.h2d_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaMemcpyAsync(
        g_qwen4_pf_stage.d_down[b] + (size_t)dst_start * ds,
        d_mapped + (size_t)run_start * ds,
        (size_t)run_len * ds, cudaMemcpyDefault, g_qwen4_pf_stage.h2d_stream);
    if (e != cudaSuccess) return (int)e;
  }

  const size_t ptr_bytes = (size_t)nexp * sizeof(const uint8_t *);
  e = cudaMemcpyAsync(g_qwen4_pf_stage.d_gate_ptrs[b], hg, ptr_bytes, cudaMemcpyHostToDevice, g_qwen4_pf_stage.h2d_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(g_qwen4_pf_stage.d_up_ptrs[b], hu, ptr_bytes, cudaMemcpyHostToDevice, g_qwen4_pf_stage.h2d_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(g_qwen4_pf_stage.d_down_ptrs[b], hd, ptr_bytes, cudaMemcpyHostToDevice, g_qwen4_pf_stage.h2d_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaEventRecord(g_qwen4_pf_stage.hptr_ev[r], g_qwen4_pf_stage.h2d_stream);
  if (e != cudaSuccess) return (int)e;
  g_qwen4_pf_stage.is_lru_buf[b] = 1;
  return (int)cudaEventRecord(g_qwen4_pf_stage.pf_ev[b], g_qwen4_pf_stage.h2d_stream);
}

extern "C" int fcuda_qwen4moe_layer_prefetch_wait(int buf_idx) {
  if (!g_qwen4_pf_stage.ready || buf_idx < 0) return -1;
  const int b = buf_idx % g_qwen4_pf_stage.num_bufs;
  return (int)cudaStreamWaitEvent(g_stream, g_qwen4_pf_stage.pf_ev[b], 0);
}

extern "C" int fcuda_qwen4moe_layer_prefetch_mark_done(int buf_idx) {
  if (!g_qwen4_pf_stage.ready || buf_idx < 0) return -1;
  const int b = buf_idx % g_qwen4_pf_stage.num_bufs;
  return (int)cudaEventRecord(g_qwen4_pf_stage.comp_ev[b], g_stream);
}

extern "C" int fcuda_qwen4moe_layer_prefetch_slabs(
    int buf_idx, const uint8_t **g_out, const uint8_t **u_out, const uint8_t **d_out) {
  if (!g_qwen4_pf_stage.ready || buf_idx < 0) return -1;
  const int b = buf_idx % g_qwen4_pf_stage.num_bufs;
  if (g_out) *g_out = g_qwen4_pf_stage.d_gate[b];
  if (u_out) *u_out = g_qwen4_pf_stage.d_up[b];
  if (d_out) *d_out = g_qwen4_pf_stage.d_down[b];
  return 0;
}

extern "C" int fcuda_qwen4moe_layer_prefetch_ptrs(
    int buf_idx, const void **g_ptrs_out, const void **u_ptrs_out, const void **d_ptrs_out) {
  if (!g_qwen4_pf_stage.ready || buf_idx < 0) return -1;
  const int b = buf_idx % g_qwen4_pf_stage.num_bufs;
  if (!g_qwen4_pf_stage.is_lru_buf[b]) return 1;
  if (g_ptrs_out) *g_ptrs_out = (const void *)g_qwen4_pf_stage.d_gate_ptrs[b];
  if (u_ptrs_out) *u_ptrs_out = (const void *)g_qwen4_pf_stage.d_up_ptrs[b];
  if (d_ptrs_out) *d_ptrs_out = (const void *)g_qwen4_pf_stage.d_down_ptrs[b];
  return 0;
}

static signed char *g_qwen4_pf_q8_codes = nullptr;
static size_t g_qwen4_pf_q8_codes_cap = 0;
static float *g_qwen4_pf_q8_scales = nullptr;
static size_t g_qwen4_pf_q8_scales_cap = 0;
static int g_qwen4_pf_q8_last_P = 0;
static int g_qwen4_pf_q8_last_in = 0;
static const float *g_qwen4_pf_q8_last_X = nullptr;

static int qwen4_pf_ensure_q8_act_scratch(int P, int in) {
  const size_t code_bytes = (size_t)P * (size_t)in;
  const size_t scale_bytes = (size_t)P * (size_t)(in / 32) * sizeof(float);
  const bool realloced = !g_qwen4_pf_q8_codes || code_bytes > g_qwen4_pf_q8_codes_cap ||
                         !g_qwen4_pf_q8_scales || scale_bytes > g_qwen4_pf_q8_scales_cap;
  if (realloced) {
    g_qwen4_pf_q8_last_P = 0;
    g_qwen4_pf_q8_last_in = 0;
    g_qwen4_pf_q8_last_X = nullptr;
  }
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_q8_codes, &g_qwen4_pf_q8_codes_cap, code_bytes, TRANTOR_ALLOC_SITE("qwen4-pf-q8-codes"))) return rc;
  if (int rc = qwen4_pf_ensure_dev_buf(&g_qwen4_pf_q8_scales, &g_qwen4_pf_q8_scales_cap, scale_bytes, TRANTOR_ALLOC_SITE("qwen4-pf-q8-scales"))) return rc;
  return 0;
}

__global__ void k_qwen4moe_q8_quant_act_fast(
    const float *__restrict__ X, signed char *__restrict__ qX, float *__restrict__ xScale,
    int P, int in) {
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int nblk = in >> 5;
  const int b = (int)blockIdx.x * 8 + warp;
  const int t = (int)blockIdx.y;
  if (t >= P || b >= nblk) return;
  const float *xb = X + (size_t)t * in + (size_t)b * 32;
  const float v = xb[lane];
  float a = fmaxf(0.0f, fabsf(v));
  a = q8_activation_warp_max(a);
  const float d = a / 127.0f;
  if (lane == 0) xScale[(size_t)t * nblk + b] = d;
  const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
  qX[(size_t)t * in + (size_t)b * 32 + lane] = (d > 0.0f) ? q8round_dev(v * inv) : (signed char)0;
}

template <int BM, int BN, int WARPS_M, int WARPS_N>
__launch_bounds__(WARPS_M * WARPS_N * 32)
__global__ void k_qwen4moe_q8_tc_gemm_f32(
    const signed char *__restrict__ W, const float *__restrict__ Wscale,
    const signed char *__restrict__ qX, const float *__restrict__ xScale,
    float *__restrict__ Y, int out, int in, int P) {
  constexpr int BK = 128;
  constexpr int THREADS = WARPS_M * WARPS_N * 32;
  constexpr int WM_ROWS = BM / WARPS_M;
  constexpr int WN_COLS = BN / WARPS_N;
  constexpr int MT = WM_ROWS / 16;
  constexpr int NT = WN_COLS / 8;

  const int block_m = (int)blockIdx.x * BM;
  const int block_n = (int)blockIdx.y * BN;
  if (block_m >= out || block_n >= P) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int sub = lane & 3;
  const int wm = warp / WARPS_N;
  const int wn = warp % WARPS_N;
  const int wm_row = wm * WM_ROWS;
  const int wn_col = wn * WN_COLS;
  const int nblk = in >> 5;

  __shared__ int sW[BM][33];
  __shared__ float sWs[BM][4];
  __shared__ int sX[BN][33];
  __shared__ float sXs[BN][4];

  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      acc[mt][nt][0] = 0.0f;
      acc[mt][nt][1] = 0.0f;
      acc[mt][nt][2] = 0.0f;
      acc[mt][nt][3] = 0.0f;
    }
  }

  for (int k_off = 0; k_off < in; k_off += BK) {
    const int blk_off = k_off >> 5;
#pragma unroll
    for (int idx = tid; idx < BM * 8; idx += THREADS) {
      const int r = idx >> 3;
      const int c4 = idx & 7;
      const int g_row = block_m + r;
      int4 v = make_int4(0, 0, 0, 0);
      if (g_row < out) {
        v = __ldg(reinterpret_cast<const int4 *>(W + (size_t)g_row * in + k_off + c4 * 16));
      }
      sW[r][c4 * 4 + 0] = v.x;
      sW[r][c4 * 4 + 1] = v.y;
      sW[r][c4 * 4 + 2] = v.z;
      sW[r][c4 * 4 + 3] = v.w;
    }
#pragma unroll
    for (int idx = tid; idx < BM * 4; idx += THREADS) {
      const int r = idx >> 2;
      const int kb = idx & 3;
      const int g_row = block_m + r;
      sWs[r][kb] = (g_row < out) ? __ldg(&Wscale[(size_t)g_row * nblk + blk_off + kb]) : 0.0f;
    }
#pragma unroll
    for (int idx = tid; idx < BN * 8; idx += THREADS) {
      const int r = idx >> 3;
      const int c4 = idx & 7;
      const int g_tok = block_n + r;
      int4 v = make_int4(0, 0, 0, 0);
      if (g_tok < P) {
        v = __ldg(reinterpret_cast<const int4 *>(qX + (size_t)g_tok * in + k_off + c4 * 16));
      }
      sX[r][c4 * 4 + 0] = v.x;
      sX[r][c4 * 4 + 1] = v.y;
      sX[r][c4 * 4 + 2] = v.z;
      sX[r][c4 * 4 + 3] = v.w;
    }
#pragma unroll
    for (int idx = tid; idx < BN * 4; idx += THREADS) {
      const int r = idx >> 2;
      const int kb = idx & 3;
      const int g_tok = block_n + r;
      sXs[r][kb] = (g_tok < P) ? __ldg(&xScale[(size_t)g_tok * nblk + blk_off + kb]) : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int k_i0 = kb * 8 + sub;
      const int k_i1 = k_i0 + 4;
      int a0[MT], a1[MT], a2[MT], a3[MT];
      float ws0[MT], ws1[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int mr0 = wm_row + mt * 16 + grp;
        const int mr1 = mr0 + 8;
        a0[mt] = sW[mr0][k_i0];
        a1[mt] = sW[mr1][k_i0];
        a2[mt] = sW[mr0][k_i1];
        a3[mt] = sW[mr1][k_i1];
        ws0[mt] = sWs[mr0][kb];
        ws1[mt] = sWs[mr1][kb];
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int nc = wn_col + nt * 8 + grp;
        const int b0 = sX[nc][k_i0];
        const int b1 = sX[nc][k_i1];
        const float xs0 = sXs[wn_col + nt * 8 + sub * 2][kb];
        const float xs1 = sXs[wn_col + nt * 8 + sub * 2 + 1][kb];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          qwen4_pf_mma_m16n8k32_s8(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
          acc[mt][nt][0] = fmaf((float)d0, ws0[mt] * xs0, acc[mt][nt][0]);
          acc[mt][nt][1] = fmaf((float)d1, ws0[mt] * xs1, acc[mt][nt][1]);
          acc[mt][nt][2] = fmaf((float)d2, ws1[mt] * xs0, acc[mt][nt][2]);
          acc[mt][nt][3] = fmaf((float)d3, ws1[mt] * xs1, acc[mt][nt][3]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int o0 = block_m + wm_row + mt * 16 + grp;
    const int o1 = o0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int t0 = block_n + wn_col + nt * 8 + sub * 2;
      const int t1 = t0 + 1;
      if (o0 < out) {
        if (t0 < P) Y[(size_t)t0 * out + o0] = acc[mt][nt][0];
        if (t1 < P) Y[(size_t)t1 * out + o0] = acc[mt][nt][1];
      }
      if (o1 < out) {
        if (t0 < P) Y[(size_t)t0 * out + o1] = acc[mt][nt][2];
        if (t1 < P) Y[(size_t)t1 * out + o1] = acc[mt][nt][3];
      }
    }
  }
}

extern "C" int fcuda_qwen4moe_q8_matmul_prefill_reuse_f32(
    const int8_t *dCodes, const float *dScales, const float *dX,
    float *dY, int out, int in, int P, int block, int reuse_q8) {
  if (!dCodes || !dScales || !dX || !dY || out <= 0 || in <= 0 || P <= 0 || block <= 0) return -1;
  if (P >= 4 && block == 32 && (in & 127) == 0 && ((uintptr_t)dCodes & 15u) == 0 && qwen4_pf_device_supports_sm80()) {
    int rc = qwen4_pf_ensure_q8_act_scratch(P, in);
    if (rc == 0) {
      const bool can_reuse = reuse_q8 && g_qwen4_pf_q8_last_P == P && g_qwen4_pf_q8_last_in == in && g_qwen4_pf_q8_last_X == dX;
      if (!can_reuse) {
        const int nblk = in >> 5;
        k_qwen4moe_q8_quant_act_fast<<<dim3((nblk + 7) / 8, P), 256, 0, g_stream>>>(
            dX, g_qwen4_pf_q8_codes, g_qwen4_pf_q8_scales, P, in);
        cudaError_t qerr = cudaGetLastError();
        if (qerr != cudaSuccess) return (int)qerr;
        g_qwen4_pf_q8_last_P = P;
        g_qwen4_pf_q8_last_in = in;
        g_qwen4_pf_q8_last_X = dX;
      }
#ifdef FCUDA_HR_ARGPACK_QWEN4_PREFILL_Q8_GEMM
      if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_PREFILL_Q8_GEMM)) {
        FakSlotArgPack pack{};
        pack.a0 = (uint64_t)(uintptr_t)dCodes;
        pack.a1 = (uint64_t)(uintptr_t)dScales;
        pack.a2 = (uint64_t)(uintptr_t)g_qwen4_pf_q8_codes;
        pack.a3 = (uint64_t)(uintptr_t)g_qwen4_pf_q8_scales;
        pack.a4 = (uint64_t)(uintptr_t)dY;
        pack.a5 = (uint64_t)(uint32_t)out | ((uint64_t)(uint32_t)in << 32);
        pack.a6 = (uint64_t)(uint32_t)P;
        pack.a7 = 0u;
        const unsigned int gx = (unsigned int)((out + 127) / 128);
        const unsigned int gy = (unsigned int)((P + 63) / 64);
        if (fcuda_hotreload_try_argpack_slot(FCUDA_HR_ARGPACK_QWEN4_PREFILL_Q8_GEMM, gx, gy, 1u, 256u, &pack)) {
          return (int)cudaGetLastError();
        }
      }
#endif
      if (P >= 48) {
        if (out <= 512) {
          k_qwen4moe_q8_tc_gemm_f32<64, 64, 2, 2><<<dim3((out + 63) / 64, (P + 63) / 64), 128, 0, g_stream>>>(
              (const signed char *)dCodes, dScales, g_qwen4_pf_q8_codes, g_qwen4_pf_q8_scales, dY, out, in, P);
        } else {
          k_qwen4moe_q8_tc_gemm_f32<128, 64, 4, 2><<<dim3((out + 127) / 128, (P + 63) / 64), 256, 0, g_stream>>>(
              (const signed char *)dCodes, dScales, g_qwen4_pf_q8_codes, g_qwen4_pf_q8_scales, dY, out, in, P);
        }
      } else if (P >= 16) {
        if (out <= 512) {
          k_qwen4moe_q8_tc_gemm_f32<64, 32, 2, 2><<<dim3((out + 63) / 64, (P + 31) / 32), 128, 0, g_stream>>>(
              (const signed char *)dCodes, dScales, g_qwen4_pf_q8_codes, g_qwen4_pf_q8_scales, dY, out, in, P);
        } else {
          k_qwen4moe_q8_tc_gemm_f32<128, 32, 4, 2><<<dim3((out + 127) / 128, (P + 31) / 32), 256, 0, g_stream>>>(
              (const signed char *)dCodes, dScales, g_qwen4_pf_q8_codes, g_qwen4_pf_q8_scales, dY, out, in, P);
        }
      } else {
        k_qwen4moe_q8_tc_gemm_f32<64, 16, 4, 1><<<dim3((out + 63) / 64, (P + 15) / 16), 128, 0, g_stream>>>(
            (const signed char *)dCodes, dScales, g_qwen4_pf_q8_codes, g_qwen4_pf_q8_scales, dY, out, in, P);
      }
      return (int)cudaGetLastError();
    }
  }
  g_qwen4_pf_q8_last_P = 0;
  g_qwen4_pf_q8_last_in = 0;
  g_qwen4_pf_q8_last_X = nullptr;
#ifdef TRANTOR_CUDA_Q8_MMQ_PREFILL
  if (P >= 128 && block == 32 && (in % 256) == 0) {
    const int status = fcuda_q8_mmq_matmul(dCodes, dScales, dX, dY, out, in, P, block);
    if (status != FCUDA_Q8_MMQ_REFUSED) return status;
  }
#endif
  if (P >= 2) {
    const int rc = fcuda_q8_matmul_rows_f32(dCodes, dScales, dX, dY, out, in, P, block);
    if (rc != -1) return rc;
  }
  return fcuda_q8_matmul_f32(dCodes, dScales, dX, dY, out, in, P, block);
}

extern "C" int fcuda_qwen4moe_q8_matmul_prefill_f32(
    const int8_t *dCodes, const float *dScales, const float *dX,
    float *dY, int out, int in, int P, int block) {
  return fcuda_qwen4moe_q8_matmul_prefill_reuse_f32(dCodes, dScales, dX, dY, out, in, P, block, 0);
}

__global__ void k_qwen4moe_broadcast_streams_batch_f32(
    const float *__restrict__ embed, float *__restrict__ streams,
    int P, int hc_count, int hidden) {
  const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int t = (int)blockIdx.y;
  if (d >= hidden || t >= P) return;
  const float v = embed[(size_t)t * hidden + d];
  const size_t base = (size_t)t * (size_t)hc_count * (size_t)hidden + d;
  for (int c = 0; c < hc_count; ++c) {
    streams[base + (size_t)c * hidden] = v;
  }
}

extern "C" int fcuda_qwen4moe_broadcast_streams_batch_f32(
    const float *embed, float *streams, int P, int hc_count, int hidden) {
  if (!embed || !streams || P <= 0 || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_broadcast_streams_batch_f32<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(
      embed, streams, P, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_f32_matmul_tc_f32(
    const float *dW, const float *dX, float *dY, int out, int in, int P) {
  if (!dW || !dX || !dY || out <= 0 || in <= 0 || P <= 0) return -1;
  fcuda_matmul_f32(dW, dX, dY, out, in, P);
  return 0;
}

extern "C" int fcuda_qwen4moe_cast_f32_to_f16(const float *src, void *dst, int n) {
  if (!src || !dst || n <= 0) return -1;
  launch_f32_to_f16(src, (__half *)dst, n);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_matmul_f16_act_f32(
    const void *dWhalf, const void *dXhalf, float *dY, int out, int in, int P, int colMajor) {
  if (!dWhalf || !dXhalf || !dY || out <= 0 || in <= 0 || P <= 0) return -1;
  const float alpha = 1.0f, beta = 0.0f;
  const cublasOperation_t opA = colMajor ? CUBLAS_OP_N : CUBLAS_OP_T;
  const int lda = colMajor ? out : in;
  cublasStatus_t st = cublasGemmEx(
      g_blas, opA, CUBLAS_OP_N, out, P, in,
      &alpha, dWhalf, CUDA_R_16F, lda, dXhalf, CUDA_R_16F, in,
      &beta, dY, CUDA_R_32F, out,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? 0 : (int)st;
}

#endif
#endif
