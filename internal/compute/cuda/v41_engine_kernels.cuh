// SPDX-License-Identifier: Apache-2.0
#pragma once

#define TRANTOR_V41_HAS_ATTN_MHC 1

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#ifndef TRANTOR_V41_ENGINE_TYPES_DEFINED
#define TRANTOR_V41_ENGINE_TYPES_DEFINED

enum {
  TRANTOR_V41_DTYPE_F32 = 0,
  TRANTOR_V41_DTYPE_BF16 = 1,
  TRANTOR_V41_DTYPE_F16 = 2,
};

struct trantor_v41_engine_cfg {
  int num_layers;
  int hidden_size;
  int vocab_size;
  int num_heads;
  int head_dim;
  int q_lora_rank;
  int kv_lora_rank;
  int rope_dim;
  int o_groups;
  int o_lora_rank;
  int num_experts;
  int top_k;
  int moe_inter_size;
  int hc_mult;
  int hc_sinkhorn_iters;
  float hc_eps;
  float rms_norm_eps;
  float rope_theta;
  float logit_scale;
  int max_seq_len;
  int max_prefill_tokens;
  int resident_moe_layers;
  int index_heads;
  int index_head_dim;
  int index_top_k;
  int weight_dtype;
  int layer_is_resident[64];
  int layer_window[64];
  int layer_role[64];
  int layer_compress_ratio[64];
  int layer_kv_source[64];
  int layer_has_engram[64];
};

struct trantor_v41_kv_cache {
  float *d_kv[64];
  float *d_idx_k[64];
  float *d_comp_kv[64];
  float *d_comp_scores[64];
  float *d_win_kv[64];
  int comp_pos[64];
  int cur_pos;
};

struct trantor_v41_layer_weights {
  const void *attn_norm;
  const void *ffn_norm;
  const void *q_norm;
  const void *kv_norm;
  const void *attn_sink;
  const void *mhc_mixes;
  const void *mhc_scale;
  const void *mhc_base;
  const void *mhc_ffn_mixes;
  const void *mhc_ffn_scale;
  const void *mhc_ffn_base;
  int mhc_transposed;
  const void *wq_a;
  const void *wq_b;
  const void *wkv;
  const void *wo_a;
  const void *wo_b;
  const void *idx_wq_b;
  const void *idx_wk;
  const void *idx_k_norm;
  const void *idx_weights_proj;
  const void *comp_wkv;
  const void *comp_score_w;
  const void *comp_norm;
  const void *engram_proj;
  const void *engram_norm;
  int is_resident;
};

struct trantor_v41_cuda_engine {
  trantor_v41_engine_cfg cfg;
  cudaStream_t stream_compute;
  cudaStream_t stream_transfer;
  cudaEvent_t ev_compute;
  cudaEvent_t ev_transfer;
  float *d_streams[4];
  float *d_hidden;
  float *d_logits;
  float *d_attn_norm_out;
  float *d_mhc_post_buf;
  float *d_mhc_comb_buf;
  float *d_kv_compressed;
  void *d_scratch;
  size_t scratch_bytes;
  const void *d_embed_tokens;
  const void *d_final_norm;
  const void *d_lm_head;
  trantor_v41_kv_cache kv;
  trantor_v41_layer_weights layers[64];
};

#endif

__device__ __forceinline__ float v41e_round_bf16(float v) {
  unsigned int bits = __float_as_uint(v);
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return __uint_as_float(bits & 0xffff0000u);
}

__device__ __forceinline__ bool v41e_finite(float v) {
  return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float v41e_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

static inline bool cfg_has_engram(const trantor_v41_cuda_engine *eng, int layer_idx) {
  return eng->cfg.layer_has_engram[layer_idx] != 0;
}

__device__ __forceinline__ float v41e_load_weight(const void *ptr, int dtype, long long idx) {
  if (dtype == TRANTOR_V41_DTYPE_BF16) {
    const unsigned short *p = (const unsigned short *)ptr;
    unsigned int bits = ((unsigned int)p[idx]) << 16;
    return __uint_as_float(bits);
  }
  if (dtype == TRANTOR_V41_DTYPE_F16) {
    const __half *p = (const __half *)ptr;
    return __half2float(p[idx]);
  }
  return ((const float *)ptr)[idx];
}

__global__ void k_v41e_embed_gather(
    const void *__restrict__ embed_table,
    const int32_t *__restrict__ token_ids,
    float *__restrict__ s0,
    float *__restrict__ s1,
    float *__restrict__ s2,
    float *__restrict__ s3,
    float *__restrict__ carry_pre,
    int num_tokens,
    int hidden_size,
    int vocab_size,
    int dtype) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_tokens * hidden_size;
  if (idx >= total) return;
  int t = (int)(idx / hidden_size);
  int d = (int)(idx - (long long)t * hidden_size);
  int32_t tok = token_ids[t];
  float val = 0.0f;
  if (tok >= 0 && tok < vocab_size) {
    val = v41e_round_bf16(v41e_load_weight(embed_table, dtype, (long long)tok * hidden_size + d));
  }
  s0[idx] = val;
  s1[idx] = val;
  s2[idx] = val;
  s3[idx] = val;
  if (d == 0 && carry_pre) {
    carry_pre[(long long)t * 4 + 0] = 1.0f;
    carry_pre[(long long)t * 4 + 1] = 0.0f;
    carry_pre[(long long)t * 4 + 2] = 0.0f;
    carry_pre[(long long)t * 4 + 3] = 0.0f;
  }
}

__global__ void k_v41e_broadcast_stream0(
    float *__restrict__ s0,
    float *__restrict__ s1,
    float *__restrict__ s2,
    float *__restrict__ s3,
    float *__restrict__ carry_pre,
    int num_tokens,
    int hidden_size) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_tokens * hidden_size;
  if (idx >= total) return;
  float val = v41e_round_bf16(s0[idx]);
  s0[idx] = val;
  s1[idx] = val;
  s2[idx] = val;
  s3[idx] = val;
  if ((idx % hidden_size) == 0 && carry_pre) {
    int t = (int)(idx / hidden_size);
    carry_pre[(long long)t * 4 + 0] = 1.0f;
    carry_pre[(long long)t * 4 + 1] = 0.0f;
    carry_pre[(long long)t * 4 + 2] = 0.0f;
    carry_pre[(long long)t * 4 + 3] = 0.0f;
  }
}

__global__ void k_v41e_rmsnorm_bf16(
    const float *__restrict__ x,
    const void *__restrict__ w,
    float *__restrict__ y,
    int rows,
    int n,
    float eps,
    int w_dtype,
    int round_in,
    int round_out) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *xr = x + (long long)r * n;
  float *yr = y + (long long)r * n;
  __shared__ float red[256];
  float local = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = xr[i];
    if (round_in) v = v41e_round_bf16(v);
    local += v * v;
  }
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = xr[i];
    if (round_in) v = v41e_round_bf16(v);
    float wi = v41e_load_weight(w, w_dtype, i);
    float out = v * inv * wi;
    if (round_out) out = v41e_round_bf16(out);
    yr[i] = out;
  }
}

__global__ void k_v41e_engram_residual_add(
    float *__restrict__ s0,
    float *__restrict__ s1,
    float *__restrict__ s2,
    float *__restrict__ s3,
    const float *__restrict__ engram_proj,
    const float *__restrict__ engram_norm,
    int num_tokens,
    int hidden_size,
    float eps) {
  int t = blockIdx.x;
  if (t >= num_tokens) return;
  __shared__ float s_dot_sum[256];
  __shared__ float s_norm_x[256];
  __shared__ float s_norm_p[256];
  long long base = (long long)t * hidden_size;
  float lx = 0.0f, lp = 0.0f, ld = 0.0f;
  for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float xv = s0[base + d];
    float pv = engram_proj[base + d];
    lx += xv * xv;
    lp += pv * pv;
  }
  s_norm_x[threadIdx.x] = lx;
  s_norm_p[threadIdx.x] = lp;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      s_norm_x[threadIdx.x] += s_norm_x[threadIdx.x + s];
      s_norm_p[threadIdx.x] += s_norm_p[threadIdx.x + s];
    }
    __syncthreads();
  }
  float inv_x = rsqrtf(s_norm_x[0] / (float)hidden_size + eps);
  float inv_p = rsqrtf(s_norm_p[0] / (float)hidden_size + eps);
  for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float nx = s0[base + d] * inv_x;
    float np = engram_proj[base + d] * inv_p * (engram_norm ? engram_norm[d] : 1.0f);
    ld += nx * np;
  }
  s_dot_sum[threadIdx.x] = ld;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) s_dot_sum[threadIdx.x] += s_dot_sum[threadIdx.x + s];
    __syncthreads();
  }
  float gate = v41e_sigmoid(s_dot_sum[0] / sqrtf((float)hidden_size));
  for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float delta = gate * engram_proj[base + d];
    s0[base + d] = v41e_round_bf16(s0[base + d] + delta);
    s1[base + d] = v41e_round_bf16(s1[base + d] + delta);
    s2[base + d] = v41e_round_bf16(s2[base + d] + delta);
    s3[base + d] = v41e_round_bf16(s3[base + d] + delta);
  }
}

__global__ void k_v41e_mhc_flat_proj(
    const float *__restrict__ s0,
    const float *__restrict__ s1,
    const float *__restrict__ s2,
    const float *__restrict__ s3,
    const void *__restrict__ w_mix,
    float *__restrict__ out_mixes,
    int num_tokens,
    int hidden_size,
    int transposed,
    float eps,
    int w_dtype) {
  int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int flat_width = 4 * hidden_size;
  const float *streams[4] = {
      s0 + (long long)t * hidden_size,
      s1 + (long long)t * hidden_size,
      s2 + (long long)t * hidden_size,
      s3 + (long long)t * hidden_size,
  };
  __shared__ float red[256];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < flat_width; i += blockDim.x) {
    int st = i / hidden_size;
    int d = i - st * hidden_size;
    float v = streams[st][d];
    ss += v * v;
  }
  red[threadIdx.x] = ss;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv_rms = rsqrtf(red[0] / (float)flat_width + eps);
  if (!transposed && w_dtype == 1 && (hidden_size & 7) == 0 &&
      ((((uintptr_t)w_mix) & 15) == 0)) {
    const int n_vec8 = hidden_size >> 3;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int m = warp_id; m < 24; m += 8) {
      const uint4 *wrow = (const uint4 *)((const uint16_t *)w_mix + (long long)m * flat_width);
      float acc = 0.0f;
      for (int st_idx = 0; st_idx < 4; ++st_idx) {
        const float4 *xv = (const float4 *)streams[st_idx];
        const uint4 *wv = wrow + (long long)st_idx * n_vec8;
        for (int c = lane; c < n_vec8; c += 32) {
          uint4 wp = wv[c];
          float4 x0 = xv[2 * c];
          float4 x1 = xv[2 * c + 1];
          acc += x0.x * __uint_as_float((wp.x & 0xffffu) << 16);
          acc += x0.y * __uint_as_float(wp.x & 0xffff0000u);
          acc += x0.z * __uint_as_float((wp.y & 0xffffu) << 16);
          acc += x0.w * __uint_as_float(wp.y & 0xffff0000u);
          acc += x1.x * __uint_as_float((wp.z & 0xffffu) << 16);
          acc += x1.y * __uint_as_float(wp.z & 0xffff0000u);
          acc += x1.z * __uint_as_float((wp.w & 0xffffu) << 16);
          acc += x1.w * __uint_as_float(wp.w & 0xffff0000u);
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) {
        out_mixes[(long long)t * 24 + m] = acc * inv_rms;
      }
    }
    return;
  }
  for (int m = 0; m < 24; ++m) {
    float local = 0.0f;
    for (int i = threadIdx.x; i < flat_width; i += blockDim.x) {
      int st = i / hidden_size;
      int d = i - st * hidden_size;
      float xv = streams[st][d];
      long long widx = transposed ? ((long long)i * 24 + m) : ((long long)m * flat_width + i);
      local += xv * v41e_load_weight(w_mix, w_dtype, widx);
    }
    red[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
      if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      out_mixes[(long long)t * 24 + m] = red[0] * inv_rms;
    }
    __syncthreads();
  }
}

__global__ void k_v41e_mhc_split_sinkhorn(
    const float *__restrict__ mixes,
    const float *__restrict__ scale,
    const float *__restrict__ base,
    float *__restrict__ out_pre,
    float *__restrict__ out_post,
    float *__restrict__ out_comb,
    int num_tokens,
    int iters,
    float hc_eps) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_tokens) return;
  const float *mx = mixes + (long long)t * 24;
  float *pre = out_pre + (long long)t * 4;
  float *post = out_post + (long long)t * 4;
  float *comb = out_comb + (long long)t * 16;

  float s0 = scale[0], s1 = scale[1], s2 = scale[2];
  for (int j = 0; j < 4; ++j) {
    pre[j] = v41e_sigmoid(mx[j] * s0 + base[j]) + hc_eps;
    post[j] = 2.0f * v41e_sigmoid(mx[4 + j] * s1 + base[4 + j]);
  }
  for (int i = 0; i < 16; ++i) {
    comb[i] = mx[8 + i] * s2 + base[8 + i];
  }
  for (int r = 0; r < 4; ++r) {
    int start = r * 4;
    float mv = comb[start];
    for (int c = 1; c < 4; ++c) mv = fmaxf(mv, comb[start + c]);
    float sum = 0.0f;
    for (int c = 0; c < 4; ++c) {
      comb[start + c] = expf(comb[start + c] - mv);
      sum += comb[start + c];
    }
    for (int c = 0; c < 4; ++c) {
      comb[start + c] = comb[start + c] / sum + hc_eps;
    }
  }
  for (int c = 0; c < 4; ++c) {
    float sum = 0.0f;
    for (int r = 0; r < 4; ++r) sum += comb[r * 4 + c];
    for (int r = 0; r < 4; ++r) comb[r * 4 + c] /= (sum + hc_eps);
  }
  for (int it = 1; it < iters; ++it) {
    for (int r = 0; r < 4; ++r) {
      float sum = 0.0f;
      for (int c = 0; c < 4; ++c) sum += comb[r * 4 + c];
      for (int c = 0; c < 4; ++c) comb[r * 4 + c] /= (sum + hc_eps);
    }
    for (int c = 0; c < 4; ++c) {
      float sum = 0.0f;
      for (int r = 0; r < 4; ++r) sum += comb[r * 4 + c];
      for (int r = 0; r < 4; ++r) comb[r * 4 + c] /= (sum + hc_eps);
    }
  }
}

__global__ void k_v41e_mhc_pre_collapse_norm(
    const float *__restrict__ s0,
    const float *__restrict__ s1,
    const float *__restrict__ s2,
    const float *__restrict__ s3,
    const float *__restrict__ pre,
    const void *__restrict__ attn_norm,
    float *__restrict__ out_normed,
    int num_tokens,
    int hidden_size,
    float eps,
    int w_dtype) {
  int t = blockIdx.x;
  if (t >= num_tokens) return;
  long long base = (long long)t * hidden_size;
  float p0 = pre[t * 4 + 0], p1 = pre[t * 4 + 1], p2 = pre[t * 4 + 2], p3 = pre[t * 4 + 3];
  __shared__ float red[256];
  float local = 0.0f;
  for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float c = p0 * s0[base + d] + p1 * s1[base + d] + p2 * s2[base + d] + p3 * s3[base + d];
    c = v41e_round_bf16(c);
    out_normed[base + d] = c;
    local += c * c;
  }
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)hidden_size + eps);
  for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float c = out_normed[base + d];
    float w = v41e_load_weight(attn_norm, w_dtype, d);
    out_normed[base + d] = v41e_round_bf16(c * inv * w);
  }
}

__global__ void k_v41e_mhc_pre_fused(
    const float *__restrict__ s0,
    const float *__restrict__ s1,
    const float *__restrict__ s2,
    const float *__restrict__ s3,
    const void *__restrict__ w_mix,
    const float *__restrict__ scale,
    const float *__restrict__ base_bias,
    const void *__restrict__ attn_norm,
    float *__restrict__ carry_pre,
    float *__restrict__ out_post,
    float *__restrict__ out_comb,
    float *__restrict__ out_normed,
    int num_tokens,
    int hidden_size,
    float rms_eps,
    int sinkhorn_iters,
    float hc_eps,
    int norm_dtype) {
  int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int flat_width = 4 * hidden_size;
  const long long tok_off = (long long)t * hidden_size;
  const float *streams[4] = {
      s0 + tok_off,
      s1 + tok_off,
      s2 + tok_off,
      s3 + tok_off,
  };
  __shared__ float red_flat[256];
  __shared__ float red_coll[256];
  __shared__ float sh_mx[24];
  __shared__ float sh_old_pre[4];

  if (threadIdx.x < 4) {
    sh_old_pre[threadIdx.x] = carry_pre[(long long)t * 4 + threadIdx.x];
  }
  __syncthreads();

  float p0 = sh_old_pre[0], p1 = sh_old_pre[1], p2 = sh_old_pre[2], p3 = sh_old_pre[3];
  float ss_flat = 0.0f;
  float ss_coll = 0.0f;
  for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float v0 = streams[0][d];
    float v1 = streams[1][d];
    float v2 = streams[2][d];
    float v3 = streams[3][d];
    ss_flat += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float c = v41e_round_bf16(p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3);
    out_normed[tok_off + d] = c;
    ss_coll += c * c;
  }
  red_flat[threadIdx.x] = ss_flat;
  red_coll[threadIdx.x] = ss_coll;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      red_flat[threadIdx.x] += red_flat[threadIdx.x + s];
      red_coll[threadIdx.x] += red_coll[threadIdx.x + s];
    }
    __syncthreads();
  }
  float inv_rms = rsqrtf(red_flat[0] / (float)flat_width + rms_eps);
  float inv_coll = rsqrtf(red_coll[0] / (float)hidden_size + rms_eps);

  for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float c = out_normed[tok_off + d];
    float w = v41e_load_weight(attn_norm, norm_dtype, d);
    out_normed[tok_off + d] = v41e_round_bf16(c * inv_coll * w);
  }

  const int n_vec8 = hidden_size >> 3;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (int m = warp_id; m < 24; m += 8) {
    const uint4 *wrow = (const uint4 *)((const uint16_t *)w_mix + (long long)m * flat_width);
    float acc = 0.0f;
    for (int st_idx = 0; st_idx < 4; ++st_idx) {
      const float4 *xv = (const float4 *)streams[st_idx];
      const uint4 *wv = wrow + (long long)st_idx * n_vec8;
      for (int c = lane; c < n_vec8; c += 32) {
        uint4 wp = wv[c];
        float4 x0 = xv[2 * c];
        float4 x1 = xv[2 * c + 1];
        acc += x0.x * __uint_as_float((wp.x & 0xffffu) << 16);
        acc += x0.y * __uint_as_float(wp.x & 0xffff0000u);
        acc += x0.z * __uint_as_float((wp.y & 0xffffu) << 16);
        acc += x0.w * __uint_as_float(wp.y & 0xffff0000u);
        acc += x1.x * __uint_as_float((wp.z & 0xffffu) << 16);
        acc += x1.y * __uint_as_float(wp.z & 0xffff0000u);
        acc += x1.z * __uint_as_float((wp.w & 0xffffu) << 16);
        acc += x1.w * __uint_as_float(wp.w & 0xffff0000u);
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      sh_mx[m] = acc * inv_rms;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float *pre = carry_pre + (long long)t * 4;
    float *post = out_post + (long long)t * 4;
    float *comb = out_comb + (long long)t * 16;
    float s0_sc = scale[0], s1_sc = scale[1], s2_sc = scale[2];
    for (int j = 0; j < 4; ++j) {
      pre[j] = v41e_sigmoid(sh_mx[j] * s0_sc + base_bias[j]) + hc_eps;
      post[j] = 2.0f * v41e_sigmoid(sh_mx[4 + j] * s1_sc + base_bias[4 + j]);
    }
    float cm[16];
    for (int i = 0; i < 16; ++i) {
      cm[i] = sh_mx[8 + i] * s2_sc + base_bias[8 + i];
    }
    for (int r = 0; r < 4; ++r) {
      int start = r * 4;
      float mv = cm[start];
      for (int c = 1; c < 4; ++c) mv = fmaxf(mv, cm[start + c]);
      float sum = 0.0f;
      for (int c = 0; c < 4; ++c) {
        cm[start + c] = expf(cm[start + c] - mv);
        sum += cm[start + c];
      }
      for (int c = 0; c < 4; ++c) {
        cm[start + c] = cm[start + c] / sum + hc_eps;
      }
    }
    for (int c = 0; c < 4; ++c) {
      float sum = 0.0f;
      for (int r = 0; r < 4; ++r) sum += cm[r * 4 + c];
      for (int r = 0; r < 4; ++r) cm[r * 4 + c] /= (sum + hc_eps);
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {
      for (int r = 0; r < 4; ++r) {
        float sum = 0.0f;
        for (int c = 0; c < 4; ++c) sum += cm[r * 4 + c];
        for (int c = 0; c < 4; ++c) cm[r * 4 + c] /= (sum + hc_eps);
      }
      for (int c = 0; c < 4; ++c) {
        float sum = 0.0f;
        for (int r = 0; r < 4; ++r) sum += cm[r * 4 + c];
        for (int r = 0; r < 4; ++r) cm[r * 4 + c] /= (sum + hc_eps);
      }
    }
    for (int i = 0; i < 16; ++i) {
      comb[i] = cm[i];
    }
  }
}

__global__ void k_v41e_mhc_pre_t1_p1(
    const float *__restrict__ s0,
    const float *__restrict__ s1,
    const float *__restrict__ s2,
    const float *__restrict__ s3,
    const void *__restrict__ w_mix,
    const void *__restrict__ attn_norm,
    const float *__restrict__ carry_pre,
    float *__restrict__ tmp_buf,
    float *__restrict__ out_normed,
    int hidden_size,
    float rms_eps,
    int norm_dtype) {
  int b = blockIdx.x;
  __shared__ float red[256];
  if (b < 24) {
    const int flat_width = 4 * hidden_size;
    const int n_vec8 = hidden_size >> 3;
    const uint4 *wrow = (const uint4 *)((const uint16_t *)w_mix + (long long)b * flat_width);
    const float *streams[4] = {s0, s1, s2, s3};
    float acc = 0.0f;
    for (int st_idx = 0; st_idx < 4; ++st_idx) {
      const float4 *xv = (const float4 *)streams[st_idx];
      const uint4 *wv = wrow + (long long)st_idx * n_vec8;
      for (int c = threadIdx.x; c < n_vec8; c += 256) {
        uint4 wp = wv[c];
        float4 x0 = xv[2 * c];
        float4 x1 = xv[2 * c + 1];
        acc += x0.x * __uint_as_float((wp.x & 0xffffu) << 16);
        acc += x0.y * __uint_as_float(wp.x & 0xffff0000u);
        acc += x0.z * __uint_as_float((wp.y & 0xffffu) << 16);
        acc += x0.w * __uint_as_float(wp.y & 0xffff0000u);
        acc += x1.x * __uint_as_float((wp.z & 0xffffu) << 16);
        acc += x1.y * __uint_as_float(wp.z & 0xffff0000u);
        acc += x1.z * __uint_as_float((wp.w & 0xffffu) << 16);
        acc += x1.w * __uint_as_float(wp.w & 0xffff0000u);
      }
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
      __syncthreads();
    }
    if (threadIdx.x == 0) tmp_buf[b] = red[0];
    return;
  }
  __shared__ float red_coll[256];
  __shared__ float sh_old_pre[4];
  if (threadIdx.x < 4) sh_old_pre[threadIdx.x] = carry_pre[threadIdx.x];
  __syncthreads();
  float p0 = sh_old_pre[0], p1 = sh_old_pre[1], p2 = sh_old_pre[2], p3 = sh_old_pre[3];
  float ss_flat = 0.0f, ss_coll = 0.0f;
  for (int d = threadIdx.x; d < hidden_size; d += 256) {
    float v0 = s0[d], v1 = s1[d], v2 = s2[d], v3 = s3[d];
    ss_flat += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float c = v41e_round_bf16(p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3);
    out_normed[d] = c;
    ss_coll += c * c;
  }
  red[threadIdx.x] = ss_flat;
  red_coll[threadIdx.x] = ss_coll;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      red[threadIdx.x] += red[threadIdx.x + s];
      red_coll[threadIdx.x] += red_coll[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    tmp_buf[24] = rsqrtf(red[0] / (float)(4 * hidden_size) + rms_eps);
  }
  float inv_coll = rsqrtf(red_coll[0] / (float)hidden_size + rms_eps);
  for (int d = threadIdx.x; d < hidden_size; d += 256) {
    float c = out_normed[d];
    float w = v41e_load_weight(attn_norm, norm_dtype, d);
    out_normed[d] = v41e_round_bf16(c * inv_coll * w);
  }
}

__global__ void k_v41e_mhc_pre_t1_p2(
    const float *__restrict__ tmp_buf,
    const float *__restrict__ scale,
    const float *__restrict__ base_bias,
    float *__restrict__ carry_pre,
    float *__restrict__ out_post,
    float *__restrict__ out_comb,
    int sinkhorn_iters,
    float hc_eps) {
  if (threadIdx.x != 0) return;
  float inv_rms = tmp_buf[24];
  float s0_sc = scale[0], s1_sc = scale[1], s2_sc = scale[2];
  for (int j = 0; j < 4; ++j) {
    carry_pre[j] = v41e_sigmoid(tmp_buf[j] * inv_rms * s0_sc + base_bias[j]) + hc_eps;
    out_post[j] = 2.0f * v41e_sigmoid(tmp_buf[4 + j] * inv_rms * s1_sc + base_bias[4 + j]);
  }
  float cm[16];
  for (int i = 0; i < 16; ++i) {
    cm[i] = tmp_buf[8 + i] * inv_rms * s2_sc + base_bias[8 + i];
  }
  for (int r = 0; r < 4; ++r) {
    int start = r * 4;
    float mv = cm[start];
    for (int c = 1; c < 4; ++c) mv = fmaxf(mv, cm[start + c]);
    float sum = 0.0f;
    for (int c = 0; c < 4; ++c) {
      cm[start + c] = expf(cm[start + c] - mv);
      sum += cm[start + c];
    }
    for (int c = 0; c < 4; ++c) {
      cm[start + c] = cm[start + c] / sum + hc_eps;
    }
  }
  for (int c = 0; c < 4; ++c) {
    float sum = 0.0f;
    for (int r = 0; r < 4; ++r) sum += cm[r * 4 + c];
    for (int r = 0; r < 4; ++r) cm[r * 4 + c] /= (sum + hc_eps);
  }
  for (int it = 1; it < sinkhorn_iters; ++it) {
    for (int r = 0; r < 4; ++r) {
      float sum = 0.0f;
      for (int c = 0; c < 4; ++c) sum += cm[r * 4 + c];
      for (int c = 0; c < 4; ++c) cm[r * 4 + c] /= (sum + hc_eps);
    }
    for (int c = 0; c < 4; ++c) {
      float sum = 0.0f;
      for (int r = 0; r < 4; ++r) sum += cm[r * 4 + c];
      for (int r = 0; r < 4; ++r) cm[r * 4 + c] /= (sum + hc_eps);
    }
  }
  for (int i = 0; i < 16; ++i) {
    out_comb[i] = cm[i];
  }
}

__global__ void k_v41e_mhc_post_mix(
    float *__restrict__ s0,
    float *__restrict__ s1,
    float *__restrict__ s2,
    float *__restrict__ s3,
    const float *__restrict__ sublayer_out,
    const float *__restrict__ post,
    const float *__restrict__ comb,
    int num_tokens,
    int hidden_size) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_tokens * hidden_size;
  if (idx >= total) return;
  int t = (int)(idx / hidden_size);
  float r0 = s0[idx], r1 = s1[idx], r2 = s2[idx], r3 = s3[idx];
  float x = sublayer_out[idx];
  const float *p = post + (long long)t * 4;
  const float *c = comb + (long long)t * 16;

  float n0 = c[0 * 4 + 0] * r0 + c[1 * 4 + 0] * r1 + c[2 * 4 + 0] * r2 + c[3 * 4 + 0] * r3 + p[0] * x;
  float n1 = c[0 * 4 + 1] * r0 + c[1 * 4 + 1] * r1 + c[2 * 4 + 1] * r2 + c[3 * 4 + 1] * r3 + p[1] * x;
  float n2 = c[0 * 4 + 2] * r0 + c[1 * 4 + 2] * r1 + c[2 * 4 + 2] * r2 + c[3 * 4 + 2] * r3 + p[2] * x;
  float n3 = c[0 * 4 + 3] * r0 + c[1 * 4 + 3] * r1 + c[2 * 4 + 3] * r2 + c[3 * 4 + 3] * r3 + p[3] * x;

  s0[idx] = v41e_round_bf16(n0);
  s1[idx] = v41e_round_bf16(n1);
  s2[idx] = v41e_round_bf16(n2);
  s3[idx] = v41e_round_bf16(n3);
}

__global__ void k_v41e_f32_to_bf16(const float *__restrict__ src, __nv_bfloat16 *__restrict__ dst, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_v41e_linear_bf16_vec8(
    const float *__restrict__ x,
    const uint4 *__restrict__ w,
    float *__restrict__ y,
    int out_dim,
    int in_dim8,
    float scale) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int o = warp_id;
  if (o >= out_dim) return;
  const float4 *x4 = (const float4 *)x;
  const uint4 *wr = w + (long long)o * in_dim8;
  float acc = 0.0f;
  for (int k = lane; k < in_dim8; k += 32) {
    uint4 wv = wr[k];
    float4 x0 = x4[2 * k];
    float4 x1 = x4[2 * k + 1];
    const __nv_bfloat16 *wb = (const __nv_bfloat16 *)&wv;
    acc += x0.x * __bfloat162float(wb[0]) + x0.y * __bfloat162float(wb[1]) +
           x0.z * __bfloat162float(wb[2]) + x0.w * __bfloat162float(wb[3]) +
           x1.x * __bfloat162float(wb[4]) + x1.y * __bfloat162float(wb[5]) +
           x1.z * __bfloat162float(wb[6]) + x1.w * __bfloat162float(wb[7]);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    y[o] = acc * scale;
  }
}

__global__ void k_v41e_linear(
    const float *__restrict__ x,
    const void *__restrict__ w,
    float *__restrict__ y,
    int rows,
    int out_dim,
    int in_dim,
    int w_dtype,
    float scale) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int o = warp_id % out_dim;
  int t = warp_id / out_dim;
  if (t >= rows) return;
  const float *xr = x + (long long)t * in_dim;
  long long w_base = (long long)o * in_dim;
  float acc = 0.0f;
  for (int k = lane; k < in_dim; k += 32) {
    acc += xr[k] * v41e_load_weight(w, w_dtype, w_base + k);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    y[(long long)t * out_dim + o] = acc * scale;
  }
}

__global__ void k_v41e_grouped_wo_a(
    const float *__restrict__ x,
    const void *__restrict__ wo_a,
    const uint8_t *__restrict__ wo_a_scale,
    float wo_a_global,
    float *__restrict__ y,
    int rows,
    int o_groups,
    int group_in_dim,
    int o_lora_rank,
    int w_dtype) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int total_out = o_groups * o_lora_rank;
  int go = warp_id % total_out;
  int t = warp_id / total_out;
  if (t >= rows) return;
  int g = go / o_lora_rank;
  const float *xr = x + (long long)t * (o_groups * group_in_dim) + (long long)g * group_in_dim;
  long long w_base = (long long)go * group_in_dim;
  float acc = 0.0f;
  if (w_dtype == TRANTOR_V41_DTYPE_MXFP4 && wo_a_scale && (group_in_dim & 15) == 0) {
    int kPad = ((group_in_dim + 63) / 64) * 64;
    const uint8_t *wr = (const uint8_t *)wo_a + (long long)go * (kPad >> 1);
    const uint8_t *sr = wo_a_scale + (long long)go * (kPad >> 4);
    int nblk = group_in_dim >> 4;
    for (int b = lane; b < nblk; b += 32) {
      uint32_t c = sr[b];
      uint32_t e = (c >> 3) & 15u, m = c & 7u;
      float sc = (e == 0u) ? ((float)m * 0.001953125f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
      const uint8_t *wb = wr + (b << 3);
      const float *xb = xr + (b << 4);
      float bsum = 0.0f;
      for (int i = 0; i < 8; ++i) {
        uint8_t byte = wb[i];
        uint32_t c0 = byte & 0xfu, c1 = (byte >> 4) & 0xfu;
        uint32_t mag0 = c0 & 7u, mag1 = c1 & 7u;
        float v0 = __uint_as_float((mag0 >> 1) ? ((((mag0 >> 1) + 126u) << 23) | ((mag0 & 1u) << 22)) : ((mag0 & 1u) ? 0x3f000000u : 0u));
        float v1 = __uint_as_float((mag1 >> 1) ? ((((mag1 >> 1) + 126u) << 23) | ((mag1 & 1u) << 22)) : ((mag1 & 1u) ? 0x3f000000u : 0u));
        if (c0 & 8u) v0 = -v0;
        if (c1 & 8u) v1 = -v1;
        bsum += v0 * xb[2 * i] + v1 * xb[2 * i + 1];
      }
      acc += bsum * sc;
    }
    acc *= wo_a_global;
  } else if (w_dtype == 1 && (group_in_dim & 7) == 0 && ((((uintptr_t)wo_a | (uintptr_t)xr) & 15) == 0)) {
    const int n_vec8 = group_in_dim >> 3;
    const float4 *x4 = (const float4 *)xr;
    const uint4 *w4 = (const uint4 *)((const uint16_t *)wo_a + w_base);
    for (int k = lane; k < n_vec8; k += 32) {
      uint4 wv = w4[k];
      float4 x0 = x4[2 * k];
      float4 x1 = x4[2 * k + 1];
      const __nv_bfloat16 *wb = (const __nv_bfloat16 *)&wv;
      acc += x0.x * __bfloat162float(wb[0]) + x0.y * __bfloat162float(wb[1]) +
             x0.z * __bfloat162float(wb[2]) + x0.w * __bfloat162float(wb[3]) +
             x1.x * __bfloat162float(wb[4]) + x1.y * __bfloat162float(wb[5]) +
             x1.z * __bfloat162float(wb[6]) + x1.w * __bfloat162float(wb[7]);
    }
  } else {
    for (int k = lane; k < group_in_dim; k += 32) {
      acc += xr[k] * v41e_load_weight(wo_a, w_dtype, w_base + k);
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    y[(long long)t * total_out + go] = acc;
  }
}

__global__ void k_v41e_tail_rope(
    float *__restrict__ q,
    float *__restrict__ kv,
    int num_tokens,
    int start_pos,
    int num_heads,
    int head_dim,
    int rope_dim,
    float rope_theta,
    int round_bf16,
    int invert_sin,
    const int *d_pos = nullptr,
    int pos_div = 1) {
  if (d_pos && pos_div > 1 && ((*d_pos + 1) % pos_div != 0)) return;
  int t = blockIdx.y;
  int h = blockIdx.x;
  if (t >= num_tokens || h > num_heads) return;
  if (h == num_heads && !kv) return;
  int eff_start = d_pos ? ((pos_div > 1) ? ((*d_pos / pos_div) * pos_div) : *d_pos) : start_pos;
  int half = rope_dim / 2;
  int tail_start = head_dim - rope_dim;
  float *vec = (h < num_heads)
                   ? (q + ((long long)t * num_heads + h) * head_dim)
                   : (kv + (long long)t * head_dim);
  if (round_bf16) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      vec[d] = v41e_round_bf16(vec[d]);
    }
    __syncthreads();
  }
  int pos = eff_start + t;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    float freq = powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
    float ang = (float)pos * freq;
    float c = cosf(ang);
    float s = invert_sin ? -sinf(ang) : sinf(ang);
    int idx0 = tail_start + 2 * i;
    int idx1 = idx0 + 1;
    float x0 = vec[idx0], x1 = vec[idx1];
    float y0 = x0 * c - x1 * s;
    float y1 = x0 * s + x1 * c;
    vec[idx0] = round_bf16 ? v41e_round_bf16(y0) : y0;
    vec[idx1] = round_bf16 ? v41e_round_bf16(y1) : y1;
  }
}

__global__ void k_v41e_kv_cache_store(
    const float *__restrict__ kv_src,
    float *__restrict__ kv_cache,
    int num_tokens,
    int start_pos,
    int head_dim,
    const int *d_pos = nullptr,
    int pos_div = 1) {
  if (d_pos && pos_div > 1 && ((*d_pos + 1) % pos_div != 0)) return;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_tokens * head_dim;
  if (idx >= total) return;
  int t = (int)(idx / head_dim);
  int d = (int)(idx - (long long)t * head_dim);
  int eff_start = d_pos ? (*d_pos / (pos_div > 1 ? pos_div : 1)) : start_pos;
  kv_cache[(long long)(eff_start + t) * head_dim + d] = kv_src[idx];
}

__global__ void k_v41e_kv_win_store(
    const float *__restrict__ kv_src,
    float *__restrict__ win_kv,
    int num_tokens,
    int start_pos,
    int win_cap,
    int head_dim,
    const int *d_pos = nullptr) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_tokens * head_dim;
  if (idx >= total) return;
  int t = (int)(idx / head_dim);
  int d = (int)(idx - (long long)t * head_dim);
  int eff_start = d_pos ? *d_pos : start_pos;
  int slot = (eff_start + t) % win_cap;
  win_kv[(long long)slot * head_dim + d] = kv_src[idx];
}

__global__ void k_v41e_compressor_pool_group(
    const float *__restrict__ kv_ring,
    const float *__restrict__ score_ring,
    const void *__restrict__ comp_norm,
    float *__restrict__ out_kv,
    int ratio,
    int width,
    float eps,
    int w_dtype,
    const int *d_pos = nullptr) {
  if (d_pos && ((*d_pos + 1) % ratio != 0)) return;
  __shared__ float buf[1024];
  __shared__ float red[256];
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    float mv = -INFINITY;
    for (int r = 0; r < ratio; ++r) mv = fmaxf(mv, score_ring[(long long)r * width + d]);
    float den = 0.0f, acc = 0.0f;
    for (int r = 0; r < ratio; ++r) {
      float w = expf(score_ring[(long long)r * width + d] - mv);
      den += w;
      acc += kv_ring[(long long)r * width + d] * w;
    }
    buf[d] = den != 0.0f ? v41e_round_bf16(acc / den) : 0.0f;
  }
  __syncthreads();
  float local = 0.0f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float v = buf[i];
    local += v * v;
  }
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)width + eps);
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float w = comp_norm ? v41e_load_weight(comp_norm, w_dtype, i) : 1.0f;
    out_kv[i] = v41e_round_bf16(buf[i] * inv * w);
  }
}

__global__ void k_v41e_indexer_score(
    const float *__restrict__ idx_q,
    const float *__restrict__ idx_k,
    const float *__restrict__ idx_weights,
    float *__restrict__ out_scores,
    int num_tokens,
    int num_kv_rows,
    int idx_heads,
    int idx_head_dim,
    int compress_ratio,
    int start_pos,
    const int *d_pos = nullptr) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int r = warp_id;
  int t = blockIdx.y;
  int eff_start = d_pos ? *d_pos : start_pos;
  int eff_rows = d_pos ? ((*d_pos + num_tokens) / (compress_ratio > 0 ? compress_ratio : 1)) : num_kv_rows;
  if (t >= num_tokens || r >= eff_rows) return;
  int causal_limit = (eff_start + t + 1) / (compress_ratio > 0 ? compress_ratio : 1);
  if (r >= causal_limit) {
    if (lane == 0) out_scores[(long long)t * eff_rows + r] = -INFINITY;
    return;
  }
  const float *qt = idx_q + (long long)t * idx_heads * idx_head_dim;
  const float *kr = idx_k + (long long)r * idx_head_dim;
  const float *wt = idx_weights + (long long)t * idx_heads;
  float acc = 0.0f;
  if (idx_head_dim <= 128) {
    float k0 = (lane < idx_head_dim) ? kr[lane] : 0.0f;
    float k1 = (lane + 32 < idx_head_dim) ? kr[lane + 32] : 0.0f;
    float k2 = (lane + 64 < idx_head_dim) ? kr[lane + 64] : 0.0f;
    float k3 = (lane + 96 < idx_head_dim) ? kr[lane + 96] : 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
      const float *qh = qt + (long long)h * idx_head_dim;
      float dot = 0.0f;
      if (lane < idx_head_dim) dot += qh[lane] * k0;
      if (lane + 32 < idx_head_dim) dot += qh[lane + 32] * k1;
      if (lane + 64 < idx_head_dim) dot += qh[lane + 64] * k2;
      if (lane + 96 < idx_head_dim) dot += qh[lane + 96] * k3;
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, off);
      }
      if (lane == 0) {
        if (dot > 0.0f) acc = __fadd_rn(acc, __fmul_rn(dot, wt[h]));
      }
    }
  } else {
    for (int h = 0; h < idx_heads; ++h) {
      const float *qh = qt + (long long)h * idx_head_dim;
      float dot = 0.0f;
      for (int d = lane; d < idx_head_dim; d += 32) {
        dot += qh[d] * kr[d];
      }
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, off);
      }
      if (lane == 0) {
        if (dot > 0.0f) acc = __fadd_rn(acc, __fmul_rn(dot, wt[h]));
      }
    }
  }
  if (lane == 0) {
    out_scores[(long long)t * eff_rows + r] = acc;
  }
}

__global__ void k_v41e_indexer_topk(
    const float *__restrict__ scores,
    int *__restrict__ out_rowidx,
    int *__restrict__ out_counts,
    int num_tokens,
    int num_kv_rows,
    int top_k,
    int compress_ratio,
    int start_pos,
    int window,
    const int *d_pos = nullptr) {
  int t = blockIdx.x;
  if (t >= num_tokens) return;
  int eff_start = d_pos ? *d_pos : start_pos;
  int eff_rows = d_pos ? ((*d_pos + num_tokens) / (compress_ratio > 0 ? compress_ratio : 1)) : num_kv_rows;
  int causal_limit = (eff_start + t + 1) / (compress_ratio > 0 ? compress_ratio : 1);
  if (causal_limit > eff_rows) causal_limit = eff_rows;
  if (!scores && window > 0 && causal_limit > window) {
    int win_start = causal_limit - window;
    if (threadIdx.x == 0) out_counts[t] = window;
    int *dst = out_rowidx + (long long)t * top_k;
    for (int i = threadIdx.x; i < window; i += blockDim.x) dst[i] = win_start + i;
    return;
  }
  int cnt = causal_limit < top_k ? causal_limit : top_k;
  if (threadIdx.x == 0) out_counts[t] = cnt;
  int *dst = out_rowidx + (long long)t * top_k;
  if (causal_limit <= top_k) {
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) dst[i] = i;
    return;
  }
  if (threadIdx.x != 0) return;
  const float *st = scores + (long long)t * eff_rows;
  for (int i = 0; i < top_k; ++i) dst[i] = i;
  for (int i = top_k; i < causal_limit; ++i) {
    float v = st[i];
    int min_pos = 0;
    float min_val = st[dst[0]];
    for (int j = 1; j < top_k; ++j) {
      float cv = st[dst[j]];
      if (cv < min_val) {
        min_val = cv;
        min_pos = j;
      }
    }
    if (v > min_val) dst[min_pos] = i;
  }
  for (int i = 0; i < cnt - 1; ++i) {
    for (int j = i + 1; j < cnt; ++j) {
      if (dst[j] < dst[i]) {
        int tmp = dst[i];
        dst[i] = dst[j];
        dst[j] = tmp;
      }
    }
  }
}

__global__ void k_v41e_sparse_mla_attn(
    const float *__restrict__ q,
    const float *__restrict__ kv_bank,
    const int *__restrict__ rowidx,
    const int *__restrict__ counts,
    const float *__restrict__ sink,
    float *__restrict__ out,
    int num_tokens,
    int num_heads,
    int head_dim,
    int max_k,
    float scale,
    const float *__restrict__ win_bank = nullptr,
    int start_pos = 0,
    int win_cap = 0,
    const int *d_pos = nullptr,
    int win_buf_cap = 0) {
  int h = blockIdx.x;
  int t = blockIdx.y;
  if (t >= num_tokens || h >= num_heads) return;
  int cnt = counts ? counts[t] : max_k;
  int eff_start = d_pos ? *d_pos : start_pos;
  int pos = eff_start + t;
  int win_stride = win_buf_cap > 0 ? win_buf_cap : win_cap;
  int win_start = (win_bank && win_cap > 0 && pos + 1 > win_cap) ? (pos + 1 - win_cap) : 0;
  int win_cnt = (win_bank && win_cap > 0) ? (pos + 1 - win_start) : 0;
  const float *qh = q + ((long long)t * num_heads + h) * head_dim;
  float *oh = out + ((long long)t * num_heads + h) * head_dim;
  if (cnt <= 0 && win_cnt <= 0) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) oh[d] = 0.0f;
    return;
  }
  __shared__ float s_max;
  __shared__ float s_den;
  __shared__ float s_red[32];
  __shared__ float s_v_acc[4 * 512];
  extern __shared__ float smem[];
  float *s_scores = smem;
  float *s_win = smem + (max_k > 0 ? max_k : 1);
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int num_warps = blockDim.x >> 5;
  const bool vec4_ok = ((head_dim & 3) == 0) && ((((uintptr_t)qh | (uintptr_t)kv_bank) & 15) == 0);
  const int hd4 = head_dim >> 2;
  const float4 *qh4 = (const float4 *)qh;
  for (int r = warp_id; r < cnt; r += num_warps) {
    int br = rowidx ? rowidx[(long long)t * max_k + r] : r;
    const float *kvr = kv_bank + (long long)br * head_dim;
    float dot = 0.0f;
    if (vec4_ok) {
      const float4 *kvr4 = (const float4 *)kvr;
      for (int d = lane; d < hd4; d += 32) {
        float4 qv = qh4[d], kvv = kvr4[d];
        dot += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
      }
    } else {
      for (int d = lane; d < head_dim; d += 32) {
        dot += qh[d] * kvr[d];
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xffffffffu, dot, off);
    }
    if (lane == 0) {
      s_scores[r] = dot * scale;
    }
  }
  for (int w = warp_id; w < win_cnt; w += num_warps) {
    int slot = (win_start + w) % win_stride;
    const float *kvr = win_bank + (long long)slot * head_dim;
    float dot = 0.0f;
    if (vec4_ok && ((((uintptr_t)win_bank) & 15) == 0)) {
      const float4 *kvr4 = (const float4 *)kvr;
      for (int d = lane; d < hd4; d += 32) {
        float4 qv = qh4[d], kvv = kvr4[d];
        dot += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
      }
    } else {
      for (int d = lane; d < head_dim; d += 32) {
        dot += qh[d] * kvr[d];
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xffffffffu, dot, off);
    }
    if (lane == 0) {
      s_win[w] = dot * scale;
    }
  }
  __syncthreads();
  float local_max = -INFINITY;
  for (int r = threadIdx.x; r < cnt; r += blockDim.x) {
    if (s_scores[r] > local_max) local_max = s_scores[r];
  }
  for (int w = threadIdx.x; w < win_cnt; w += blockDim.x) {
    if (s_win[w] > local_max) local_max = s_win[w];
  }
  if (threadIdx.x == 0 && sink && sink[h] > local_max) local_max = sink[h];
  for (int off = 16; off > 0; off >>= 1) {
    float other = __shfl_down_sync(0xffffffffu, local_max, off);
    if (other > local_max) local_max = other;
  }
  if (lane == 0) s_red[warp_id] = local_max;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_red[lane] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1) {
      float other = __shfl_down_sync(0xffffffffu, v, off);
      if (other > v) v = other;
    }
    if (lane == 0) s_max = v;
  }
  __syncthreads();
  float mv = s_max;
  float local_den = 0.0f;
  for (int r = threadIdx.x; r < cnt; r += blockDim.x) {
    float wt = expf(s_scores[r] - mv);
    s_scores[r] = wt;
    local_den += wt;
  }
  for (int w = threadIdx.x; w < win_cnt; w += blockDim.x) {
    float wt = expf(s_win[w] - mv);
    s_win[w] = wt;
    local_den += wt;
  }
  if (threadIdx.x == 0 && sink) {
    local_den += expf(sink[h] - mv);
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_den += __shfl_down_sync(0xffffffffu, local_den, off);
  }
  if (lane == 0) s_red[warp_id] = local_den;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) s_den = v;
  }
  __syncthreads();
  float inv_den = 1.0f / s_den;
  if (head_dim <= 512 && num_warps == 4) {
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (int r = warp_id; r < cnt; r += 4) {
      float wt = s_scores[r] * inv_den;
      int br = rowidx ? rowidx[(long long)t * max_k + r] : r;
      const float *kvr = kv_bank + (long long)br * head_dim;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) acc[i] += wt * kvr[d];
      }
    }
    for (int w = warp_id; w < win_cnt; w += 4) {
      float wt = s_win[w] * inv_den;
      int slot = (win_start + w) % win_stride;
      const float *kvr = win_bank + (long long)slot * head_dim;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) acc[i] += wt * kvr[d];
      }
    }
    float *warp_dst = s_v_acc + warp_id * 512;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      int d = lane + i * 32;
      if (d < head_dim) warp_dst[d] = acc[i];
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      oh[d] = s_v_acc[d] + s_v_acc[512 + d] + s_v_acc[1024 + d] + s_v_acc[1536 + d];
    }
  } else {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      float acc = 0.0f;
      for (int r = 0; r < cnt; ++r) {
        int br = rowidx ? rowidx[(long long)t * max_k + r] : r;
        acc += (s_scores[r] * inv_den) * kv_bank[(long long)br * head_dim + d];
      }
      for (int w = 0; w < win_cnt; ++w) {
        int slot = (win_start + w) % win_stride;
        acc += (s_win[w] * inv_den) * win_bank[(long long)slot * head_dim + d];
      }
      oh[d] = acc;
    }
  }
}

static __nv_bfloat16 *g_v41e_x_bf16 = nullptr;
static size_t g_v41e_x_bf16_cap = 0;

static inline cudaError_t v41e_launch_linear(
    cudaStream_t stream,
    const float *x,
    const void *w,
    float *y,
    int rows,
    int out_dim,
    int in_dim,
    int w_dtype,
    float scale) {
  if (!x || !w || !y || rows <= 0 || out_dim <= 0 || in_dim <= 0) return cudaSuccess;
  if (w_dtype == TRANTOR_V41_DTYPE_BF16 && rows > 1 && g_blas != nullptr) {
    size_t need = (size_t)rows * (size_t)in_dim;
    if (need > g_v41e_x_bf16_cap) {
      if (g_v41e_x_bf16) cudaFree(g_v41e_x_bf16);
      g_v41e_x_bf16 = nullptr;
      g_v41e_x_bf16_cap = 0;
      if (fcuda_alloc_status(cudaMalloc(&g_v41e_x_bf16, need * sizeof(__nv_bfloat16))) == cudaSuccess) {
        g_v41e_x_bf16_cap = need;
      }
    }
    if (g_v41e_x_bf16 && need <= g_v41e_x_bf16_cap) {
      long long n = (long long)need;
      k_v41e_f32_to_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(x, g_v41e_x_bf16, n);
      float zero = 0.0f;
      cublasSetStream(g_blas, stream);
      cublasStatus_t st = cublasGemmEx(
          g_blas, CUBLAS_OP_T, CUBLAS_OP_N,
          out_dim, rows, in_dim,
          &scale,
          w, CUDA_R_16BF, in_dim,
          g_v41e_x_bf16, CUDA_R_16BF, in_dim,
          &zero,
          y, CUDA_R_32F, out_dim,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      if (st == CUBLAS_STATUS_SUCCESS) {
        return cudaGetLastError();
      }
    }
  }
  if (w_dtype == TRANTOR_V41_DTYPE_BF16 && rows == 1 && (in_dim & 7) == 0 &&
      (((uintptr_t)w & 15) == 0) && (((uintptr_t)x & 15) == 0)) {
    int warps_per_block = 8;
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    k_v41e_linear_bf16_vec8<<<blocks, warps_per_block * 32, 0, stream>>>(
        x, (const uint4 *)w, y, out_dim, in_dim >> 3, scale);
    return cudaGetLastError();
  }
  int total_warps = rows * out_dim;
  int warps_per_block = 8;
  int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
  k_v41e_linear<<<blocks, warps_per_block * 32, 0, stream>>>(x, w, y, rows, out_dim, in_dim, w_dtype, scale);
  return cudaGetLastError();
}

static uint8_t *g_v41e_fp4_q = nullptr;
static uint8_t *g_v41e_fp4_qs = nullptr;
static float *g_v41e_fp4_rs = nullptr;
static size_t g_v41e_fp4_q_cap = 0;
static size_t g_v41e_fp4_qs_cap = 0;
static size_t g_v41e_fp4_rs_cap = 0;

static __device__ __forceinline__ float v41e_ue4m3_val(uint32_t c) {
  uint32_t e = (c >> 3) & 15u, m = c & 7u;
  if (e == 0u) return (float)m * 0.001953125f;
  return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

static __device__ __forceinline__ float v41e_e2m1_val(uint32_t c) {
  uint32_t mag = c & 7u;
  uint32_t e = (mag >> 1) & 3u, m = mag & 1u;
  float v = __uint_as_float(e ? (((e + 126u) << 23) | (m << 22)) : (m ? 0x3f000000u : 0u));
  return (c & 8u) ? -v : v;
}

__global__ void k_v41e_linear_nvfp4_vec(
    const float *__restrict__ x,
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_global,
    float *__restrict__ y,
    int out_dim,
    int in_dim,
    int k_pad) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= out_dim) return;
  const uint8_t *wr = w_packed + (long long)warp_id * (k_pad >> 1);
  const uint8_t *sr = w_scales + (long long)warp_id * (k_pad >> 4);
  int nblk = in_dim >> 4;
  float acc = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    float sc = v41e_ue4m3_val(sr[b]);
    uint2 pk = *reinterpret_cast<const uint2 *>(wr + (b << 3));
    const float4 *xv = reinterpret_cast<const float4 *>(x + (b << 4));
    float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    uint32_t p0 = pk.x, p1 = pk.y;
    float bsum = 0.0f;
    bsum += v41e_e2m1_val(p0 & 0xfu) * x0.x;
    bsum += v41e_e2m1_val((p0 >> 4) & 0xfu) * x0.y;
    bsum += v41e_e2m1_val((p0 >> 8) & 0xfu) * x0.z;
    bsum += v41e_e2m1_val((p0 >> 12) & 0xfu) * x0.w;
    bsum += v41e_e2m1_val((p0 >> 16) & 0xfu) * x1.x;
    bsum += v41e_e2m1_val((p0 >> 20) & 0xfu) * x1.y;
    bsum += v41e_e2m1_val((p0 >> 24) & 0xfu) * x1.z;
    bsum += v41e_e2m1_val((p0 >> 28) & 0xfu) * x1.w;
    bsum += v41e_e2m1_val(p1 & 0xfu) * x2.x;
    bsum += v41e_e2m1_val((p1 >> 4) & 0xfu) * x2.y;
    bsum += v41e_e2m1_val((p1 >> 8) & 0xfu) * x2.z;
    bsum += v41e_e2m1_val((p1 >> 12) & 0xfu) * x2.w;
    bsum += v41e_e2m1_val((p1 >> 16) & 0xfu) * x3.x;
    bsum += v41e_e2m1_val((p1 >> 20) & 0xfu) * x3.y;
    bsum += v41e_e2m1_val((p1 >> 24) & 0xfu) * x3.z;
    bsum += v41e_e2m1_val((p1 >> 28) & 0xfu) * x3.w;
    acc += bsum * sc;
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) y[warp_id] = acc * w_global;
}

__global__ void k_v41e_linear_nvfp4_rows(
    const float *__restrict__ x,
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_global,
    float *__restrict__ y,
    int rows,
    int out_dim,
    int in_dim,
    int k_pad) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int t = warp_id / out_dim;
  int o = warp_id % out_dim;
  if (t >= rows) return;
  const float *xr = x + (long long)t * in_dim;
  const uint8_t *wr = w_packed + (long long)o * (k_pad >> 1);
  const uint8_t *sr = w_scales + (long long)o * (k_pad >> 4);
  int nblk = in_dim >> 4;
  float acc = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    float sc = v41e_ue4m3_val(sr[b]);
    const uint8_t *wb = wr + (b << 3);
    const float *xb = xr + (b << 4);
    float bsum = 0.0f;
    for (int i = 0; i < 8; ++i) {
      uint8_t byte = wb[i];
      bsum += v41e_e2m1_val(byte & 0xfu) * xb[2 * i] + v41e_e2m1_val((byte >> 4) & 0xfu) * xb[2 * i + 1];
    }
    acc += bsum * sc;
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) y[(long long)t * out_dim + o] = acc * w_global;
}

static inline cudaError_t v41e_launch_linear_t(
    cudaStream_t stream,
    const float *x,
    const trantor_v41_tensor_dev &w,
    float *y,
    int rows,
    int out_dim,
    int in_dim,
    int fallback_dtype,
    float scale) {
  if (!x || !w.data || !y || rows <= 0 || out_dim <= 0 || in_dim <= 0) return cudaSuccess;
  if (w.dtype == TRANTOR_V41_DTYPE_MXFP4 && w.scale && (in_dim % 16) == 0) {
    int kPad = ((in_dim + 63) / 64) * 64;
    if (rows == 1 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)w.data & 7) == 0)) {
      int warps_per_block = 8;
      int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
      k_v41e_linear_nvfp4_vec<<<blocks, warps_per_block * 32, 0, stream>>>(
          x, (const uint8_t *)w.data, (const uint8_t *)w.scale, w.global_scale * scale, y, out_dim, in_dim, kPad);
      return cudaGetLastError();
    }
    if (rows >= 16 && fcuda_v41_fp4_native_probe() == 1) {
    size_t need_q = (size_t)rows * (size_t)(kPad / 2);
    size_t need_qs = (size_t)rows * (size_t)(kPad / 16);
    size_t need_rs = (size_t)rows * sizeof(float);
    if (need_q > g_v41e_fp4_q_cap) {
      if (g_v41e_fp4_q) cudaFree(g_v41e_fp4_q);
      g_v41e_fp4_q = nullptr; g_v41e_fp4_q_cap = 0;
      if (fcuda_alloc_status(cudaMalloc(&g_v41e_fp4_q, need_q)) == cudaSuccess) g_v41e_fp4_q_cap = need_q;
    }
    if (need_qs > g_v41e_fp4_qs_cap) {
      if (g_v41e_fp4_qs) cudaFree(g_v41e_fp4_qs);
      g_v41e_fp4_qs = nullptr; g_v41e_fp4_qs_cap = 0;
      if (fcuda_alloc_status(cudaMalloc(&g_v41e_fp4_qs, need_qs)) == cudaSuccess) g_v41e_fp4_qs_cap = need_qs;
    }
    if (need_rs > g_v41e_fp4_rs_cap) {
      if (g_v41e_fp4_rs) cudaFree(g_v41e_fp4_rs);
      g_v41e_fp4_rs = nullptr; g_v41e_fp4_rs_cap = 0;
      if (fcuda_alloc_status(cudaMalloc(&g_v41e_fp4_rs, need_rs)) == cudaSuccess) g_v41e_fp4_rs_cap = need_rs;
    }
    if (g_v41e_fp4_q && g_v41e_fp4_qs && g_v41e_fp4_rs) {
      cudaStream_t prev = g_stream;
      g_stream = stream;
      int rc = fcuda_v41_fp4_gemm(
          (const uint8_t *)w.data, (const uint8_t *)w.scale, w.global_scale * scale,
          x, y, g_v41e_fp4_q, g_v41e_fp4_qs, g_v41e_fp4_rs, rows, out_dim, in_dim);
      g_stream = prev;
      if (rc == 0) return cudaGetLastError();
    }
    }
    int total_warps = rows * out_dim;
    int warps_per_block = 8;
    int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    k_v41e_linear_nvfp4_rows<<<blocks, warps_per_block * 32, 0, stream>>>(
        x, (const uint8_t *)w.data, (const uint8_t *)w.scale, w.global_scale * scale, y, rows, out_dim, in_dim, kPad);
    return cudaGetLastError();
  }
  return v41e_launch_linear(stream, x, w.data, y, rows, out_dim, in_dim, w.data ? w.dtype : fallback_dtype, scale);
}

extern "C" int trantor_v41_eng_embed_tokens(
    trantor_v41_cuda_engine *eng,
    const int32_t *d_token_ids,
    int num_tokens) {
  if (!eng || !d_token_ids || num_tokens <= 0) return -1;
  int H = eng->cfg.hidden_size;
  long long total = (long long)num_tokens * H;
  int threads = 256;
  int blocks = (int)((total + threads - 1) / threads);
  if (!eng->embed_w.data) {
    k_v41e_broadcast_stream0<<<blocks, threads, 0, eng->stream_compute>>>(
        eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
        eng->d_mhc_carry_pre, num_tokens, H);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
  }
  int dtype = eng->embed_w.dtype;
  k_v41e_embed_gather<<<blocks, threads, 0, eng->stream_compute>>>(
      eng->embed_w.data, d_token_ids,
      eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
      eng->d_mhc_carry_pre, num_tokens, H, eng->cfg.vocab_size, dtype);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int trantor_v41_eng_mhc_pre(
    trantor_v41_cuda_engine *eng,
    int layer_idx,
    int num_tokens) {
  if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || num_tokens <= 0) return -1;
  const trantor_v41_layer_weights &lw = eng->layers[layer_idx];
  const int H = eng->cfg.hidden_size;
  cudaStream_t st = eng->stream_compute;

  int mix_dtype = lw.mhc_mixes.data ? lw.mhc_mixes.dtype : eng->cfg.weight_dtype;
  int norm_dtype = lw.attn_norm.data ? lw.attn_norm.dtype : eng->cfg.weight_dtype;
  if (!lw.mhc_transposed && mix_dtype == 1 && (H & 7) == 0 && ((((uintptr_t)lw.mhc_mixes.data) & 15) == 0)) {
    if (num_tokens == 1) {
      float *d_tmp = (float *)eng->d_scratch;
      if (!trantor_v41_hr_try_mhc || trantor_v41_hr_try_mhc(
              (void *)st, eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
              lw.mhc_mixes.data, lw.attn_norm.data, eng->d_mhc_carry_pre, d_tmp,
              eng->d_attn_norm_out, H, eng->cfg.rms_norm_eps, norm_dtype) <= 0) {
        k_v41e_mhc_pre_t1_p1<<<25, 256, 0, st>>>(
            eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
            lw.mhc_mixes.data, lw.attn_norm.data, eng->d_mhc_carry_pre, d_tmp,
            eng->d_attn_norm_out, H, eng->cfg.rms_norm_eps, norm_dtype);
      }
      k_v41e_mhc_pre_t1_p2<<<1, 32, 0, st>>>(
          d_tmp, (const float *)lw.mhc_scale.data, (const float *)lw.mhc_base.data,
          eng->d_mhc_carry_pre, eng->d_mhc_post_buf, eng->d_mhc_comb_buf,
          eng->cfg.hc_sinkhorn_iters, eng->cfg.hc_eps);
      return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }
    k_v41e_mhc_pre_fused<<<num_tokens, 256, 0, st>>>(
        eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
        lw.mhc_mixes.data, (const float *)lw.mhc_scale.data, (const float *)lw.mhc_base.data,
        lw.attn_norm.data, eng->d_mhc_carry_pre, eng->d_mhc_post_buf, eng->d_mhc_comb_buf,
        eng->d_attn_norm_out, num_tokens, H, eng->cfg.rms_norm_eps,
        eng->cfg.hc_sinkhorn_iters, eng->cfg.hc_eps, norm_dtype);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
  }

  float *d_mixes = (float *)eng->d_scratch;
  float *d_pre = d_mixes + (long long)num_tokens * 24;

  k_v41e_mhc_flat_proj<<<num_tokens, 256, 0, st>>>(
      eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
      lw.mhc_mixes.data, d_mixes, num_tokens, H, lw.mhc_transposed, eng->cfg.rms_norm_eps,
      mix_dtype);

  int split_blocks = (num_tokens + 63) / 64;
  k_v41e_mhc_split_sinkhorn<<<split_blocks, 64, 0, st>>>(
      d_mixes, (const float *)lw.mhc_scale.data, (const float *)lw.mhc_base.data,
      d_pre, eng->d_mhc_post_buf, eng->d_mhc_comb_buf,
      num_tokens, eng->cfg.hc_sinkhorn_iters, eng->cfg.hc_eps);

  k_v41e_mhc_pre_collapse_norm<<<num_tokens, 256, 0, st>>>(
      eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
      eng->d_mhc_carry_pre, lw.attn_norm.data, eng->d_attn_norm_out,
      num_tokens, H, eng->cfg.rms_norm_eps,
      norm_dtype);

  cudaMemcpyAsync(eng->d_mhc_carry_pre, d_pre, (size_t)num_tokens * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st);

  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

static inline int v41e_find_idx_src(const trantor_v41_cuda_engine *eng, int layer_idx) {
  if (eng->layers[layer_idx].idx_wk.data) return layer_idx;
  int src = eng->cfg.layer_kv_source[layer_idx];
  if (src >= 0 && eng->layers[src].idx_wk.data) return src;
  for (int l = layer_idx - 1; l >= 0; --l) {
    if (eng->layers[l].idx_wk.data) return l;
  }
  return src >= 0 ? src : layer_idx;
}

static int v41e_attn_layer_impl(
    trantor_v41_cuda_engine *eng,
    int layer_idx,
    int num_tokens,
    int start_pos,
    const int *d_pos) {
  if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || num_tokens <= 0) return -1;
  const trantor_v41_engine_cfg &cfg = eng->cfg;
  const trantor_v41_layer_weights &lw = eng->layers[layer_idx];
  cudaStream_t st = eng->stream_compute;
  const int H = cfg.hidden_size;
  const int nH = cfg.num_heads;
  const int hd = cfg.head_dim;
  const int q_rank = cfg.q_lora_rank;
  const int kv_rank = cfg.kv_lora_rank;
  auto td = [&](const trantor_v41_tensor_dev &t) -> int { return t.data ? t.dtype : cfg.weight_dtype; };

  float *d_q_lat = (float *)eng->d_scratch;
  float *d_q = d_q_lat + (long long)num_tokens * q_rank;
  float *d_kv = d_q + (long long)num_tokens * nH * hd;
  float *d_attn_heads = d_kv + (long long)num_tokens * kv_rank;
  float *d_wo_lat = d_attn_heads + (long long)num_tokens * nH * hd;
  float *d_idx_q = d_wo_lat + (long long)num_tokens * cfg.o_groups * cfg.o_lora_rank;
  float *d_idx_w = d_idx_q + (long long)num_tokens * cfg.index_heads * cfg.index_head_dim;
  float *d_idx_scores = d_idx_w + (long long)num_tokens * cfg.index_heads;
  int *d_rowidx = (int *)(d_idx_scores + (long long)num_tokens * cfg.max_seq_len);
  int *d_counts = d_rowidx + (long long)num_tokens * cfg.index_top_k;

  v41e_launch_linear_t(st, eng->d_attn_norm_out, lw.wq_a, d_q_lat, num_tokens, q_rank, H, cfg.weight_dtype, 1.0f);
  if (lw.q_norm.data) {
    k_v41e_rmsnorm_bf16<<<num_tokens, 256, 0, st>>>(d_q_lat, lw.q_norm.data, d_q_lat, num_tokens, q_rank, cfg.rms_norm_eps, td(lw.q_norm), 1, 1);
  }
  v41e_launch_linear_t(st, d_q_lat, lw.wq_b, d_q, num_tokens, nH * hd, q_rank, cfg.weight_dtype, 1.0f);

  if (lw.wkv.data) {
    v41e_launch_linear_t(st, eng->d_attn_norm_out, lw.wkv, d_kv, num_tokens, kv_rank, H, cfg.weight_dtype, 1.0f);
    if (lw.kv_norm.data) {
      k_v41e_rmsnorm_bf16<<<num_tokens, 256, 0, st>>>(d_kv, lw.kv_norm.data, d_kv, num_tokens, kv_rank, cfg.rms_norm_eps, td(lw.kv_norm), 1, 1);
    }
  }

  float layer_theta = (cfg.layer_compress_ratio[layer_idx] > 0 && cfg.compress_rope_theta > 0.0f)
                          ? cfg.compress_rope_theta
                          : cfg.rope_theta;
  int src_layer = cfg.layer_kv_source[layer_idx] >= 0 ? cfg.layer_kv_source[layer_idx] : layer_idx;
  float *kv_bank = eng->kv.d_kv[src_layer];
  int total_kv = start_pos + num_tokens;
  int raw_ratio = cfg.layer_compress_ratio[src_layer];
  int is_compressed = (raw_ratio > 0 || cfg.layer_kv_source[layer_idx] >= 0) ? 1 : 0;
  int ratio = raw_ratio > 0 ? raw_ratio : 1;
  int idx_hd = cfg.index_head_dim > 0 ? cfg.index_head_dim : 128;

  if (d_pos) {
    float *d_comp_tmp = (float *)(d_counts + cfg.index_top_k);
    float *d_score_tmp = d_comp_tmp + hd;
    float *d_idx_k_tmp = d_score_tmp + hd;
    if (!is_compressed) {
      if (cfg.layer_kv_source[layer_idx] < 0 && lw.idx_wk.data && eng->kv.d_idx_k[layer_idx]) {
        v41e_launch_linear(st, d_kv, lw.idx_wk.data, d_idx_k_tmp, 1, idx_hd, kv_rank, td(lw.idx_wk), 1.0f);
        if (lw.idx_k_norm.data) {
          k_v41e_rmsnorm_bf16<<<1, 128, 0, st>>>(
              d_idx_k_tmp, lw.idx_k_norm.data, d_idx_k_tmp, 1, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
        }
        k_v41e_tail_rope<<<1, 64, 0, st>>>(
            d_idx_k_tmp, nullptr, 1, 0, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0, d_pos, 1);
        k_v41e_kv_cache_store<<<(idx_hd + 255) / 256, 256, 0, st>>>(
            d_idx_k_tmp, eng->kv.d_idx_k[layer_idx], 1, 0, idx_hd, d_pos, 1);
      }
    } else if (cfg.layer_kv_source[layer_idx] < 0 && raw_ratio == 1 && kv_bank) {
      const trantor_v41_tensor_dev &cw = lw.comp_wkv.data ? lw.comp_wkv : lw.wkv;
      if (cw.data) {
        v41e_launch_linear_t(st, eng->d_attn_norm_out, cw, d_comp_tmp, 1, hd, H, cfg.weight_dtype, 1.0f);
        if (lw.comp_norm.data) {
          k_v41e_rmsnorm_bf16<<<1, 256, 0, st>>>(
              d_comp_tmp, lw.comp_norm.data, d_comp_tmp, 1, hd, cfg.rms_norm_eps, td(lw.comp_norm), 1, 1);
        }
      }
      if (lw.idx_wk.data && eng->kv.d_idx_k[layer_idx]) {
        v41e_launch_linear(st, d_comp_tmp, lw.idx_wk.data, d_idx_k_tmp, 1, idx_hd, hd, td(lw.idx_wk), 1.0f);
        if (lw.idx_k_norm.data) {
          k_v41e_rmsnorm_bf16<<<1, 128, 0, st>>>(
              d_idx_k_tmp, lw.idx_k_norm.data, d_idx_k_tmp, 1, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
        }
        k_v41e_tail_rope<<<1, 64, 0, st>>>(
            d_idx_k_tmp, nullptr, 1, 0, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0, d_pos, 1);
        k_v41e_kv_cache_store<<<(idx_hd + 255) / 256, 256, 0, st>>>(
            d_idx_k_tmp, eng->kv.d_idx_k[layer_idx], 1, 0, idx_hd, d_pos, 1);
      }
      k_v41e_tail_rope<<<1, 64, 0, st>>>(
          d_comp_tmp, nullptr, 1, 0, 1, hd, cfg.rope_dim, layer_theta, 1, 0, d_pos, 1);
      k_v41e_kv_cache_store<<<(hd + 255) / 256, 256, 0, st>>>(
          d_comp_tmp, kv_bank, 1, 0, hd, d_pos, 1);
    } else if (cfg.layer_kv_source[layer_idx] < 0 && eng->kv.d_comp_kv[layer_idx] && eng->kv.d_comp_scores[layer_idx] && kv_bank) {
      const trantor_v41_tensor_dev &cw = lw.comp_wkv.data ? lw.comp_wkv : lw.wkv;
      if (cw.data) {
        v41e_launch_linear_t(st, eng->d_attn_norm_out, cw, d_comp_tmp, 1, hd, H, cfg.weight_dtype, 1.0f);
        k_v41e_kv_win_store<<<(hd + 255) / 256, 256, 0, st>>>(
            d_comp_tmp, eng->kv.d_comp_kv[layer_idx], 1, 0, ratio, hd, d_pos);
      }
      if (lw.comp_score_w.data) {
        v41e_launch_linear(st, eng->d_attn_norm_out, lw.comp_score_w.data, d_score_tmp, 1, hd, H, td(lw.comp_score_w), 1.0f);
        k_v41e_kv_win_store<<<(hd + 255) / 256, 256, 0, st>>>(
            d_score_tmp, eng->kv.d_comp_scores[layer_idx], 1, 0, ratio, hd, d_pos);
      }
      k_v41e_compressor_pool_group<<<1, 256, 0, st>>>(
          eng->kv.d_comp_kv[layer_idx], eng->kv.d_comp_scores[layer_idx], lw.comp_norm.data,
          d_comp_tmp, ratio, hd, cfg.rms_norm_eps, td(lw.comp_norm), d_pos);
      if (lw.idx_wk.data && eng->kv.d_idx_k[layer_idx]) {
        v41e_launch_linear(st, d_comp_tmp, lw.idx_wk.data, d_idx_k_tmp, 1, idx_hd, kv_rank, td(lw.idx_wk), 1.0f);
        if (lw.idx_k_norm.data) {
          k_v41e_rmsnorm_bf16<<<1, 128, 0, st>>>(
              d_idx_k_tmp, lw.idx_k_norm.data, d_idx_k_tmp, 1, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
        }
        k_v41e_tail_rope<<<1, 64, 0, st>>>(
            d_idx_k_tmp, nullptr, 1, 0, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0, d_pos, ratio);
        k_v41e_kv_cache_store<<<(idx_hd + 255) / 256, 256, 0, st>>>(
            d_idx_k_tmp, eng->kv.d_idx_k[layer_idx], 1, 0, idx_hd, d_pos, ratio);
      }
      k_v41e_tail_rope<<<1, 64, 0, st>>>(
          d_comp_tmp, nullptr, 1, 0, 1, hd, cfg.rope_dim, layer_theta, 1, 0, d_pos, ratio);
      k_v41e_kv_cache_store<<<(hd + 255) / 256, 256, 0, st>>>(
          d_comp_tmp, kv_bank, 1, 0, hd, d_pos, ratio);
    }
  } else if (!is_compressed) {
    if (cfg.layer_kv_source[layer_idx] < 0 && lw.idx_wk.data && eng->kv.d_idx_k[layer_idx]) {
      float *d_idx_k_new = eng->kv.d_idx_k[layer_idx] + (long long)start_pos * idx_hd;
      v41e_launch_linear(st, d_kv, lw.idx_wk.data, d_idx_k_new, num_tokens, idx_hd, kv_rank, td(lw.idx_wk), 1.0f);
      if (lw.idx_k_norm.data) {
        k_v41e_rmsnorm_bf16<<<num_tokens, 128, 0, st>>>(
            d_idx_k_new, lw.idx_k_norm.data, d_idx_k_new, num_tokens, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
      }
      k_v41e_tail_rope<<<dim3(1, num_tokens), 64, 0, st>>>(
          d_idx_k_new, nullptr, num_tokens, start_pos, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0);
    }
  } else if (cfg.layer_kv_source[layer_idx] < 0 && raw_ratio == 1 && kv_bank) {
    const trantor_v41_tensor_dev &cw = lw.comp_wkv.data ? lw.comp_wkv : lw.wkv;
    float *d_grp_kv = kv_bank + (long long)start_pos * hd;
    if (cw.data) {
      v41e_launch_linear_t(st, eng->d_attn_norm_out, cw, d_grp_kv, num_tokens, hd, H, cfg.weight_dtype, 1.0f);
      if (lw.comp_norm.data) {
        k_v41e_rmsnorm_bf16<<<num_tokens, 256, 0, st>>>(
            d_grp_kv, lw.comp_norm.data, d_grp_kv, num_tokens, hd, cfg.rms_norm_eps, td(lw.comp_norm), 1, 1);
      }
    }
    if (lw.idx_wk.data && eng->kv.d_idx_k[layer_idx]) {
      float *d_idx_k_new = eng->kv.d_idx_k[layer_idx] + (long long)start_pos * idx_hd;
      v41e_launch_linear(st, d_grp_kv, lw.idx_wk.data, d_idx_k_new, num_tokens, idx_hd, hd, td(lw.idx_wk), 1.0f);
      if (lw.idx_k_norm.data) {
        k_v41e_rmsnorm_bf16<<<num_tokens, 128, 0, st>>>(
            d_idx_k_new, lw.idx_k_norm.data, d_idx_k_new, num_tokens, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
      }
      k_v41e_tail_rope<<<dim3(1, num_tokens), 64, 0, st>>>(
          d_idx_k_new, nullptr, num_tokens, start_pos, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0);
    }
    k_v41e_tail_rope<<<dim3(1, num_tokens), 64, 0, st>>>(
        d_grp_kv, nullptr, num_tokens, start_pos, 1, hd, cfg.rope_dim, layer_theta, 1, 0);
  } else if (cfg.layer_kv_source[layer_idx] < 0 && eng->kv.d_comp_kv[layer_idx] && eng->kv.d_comp_scores[layer_idx] && kv_bank) {
    const trantor_v41_tensor_dev &cw = lw.comp_wkv.data ? lw.comp_wkv : lw.wkv;
    for (int t = 0; t < num_tokens; ++t) {
      int pos = start_pos + t;
      int slot = pos % ratio;
      if (cw.data) {
        v41e_launch_linear_t(st, eng->d_attn_norm_out + (long long)t * H, cw,
                             eng->kv.d_comp_kv[layer_idx] + (long long)slot * hd, 1, hd, H, cfg.weight_dtype, 1.0f);
        if (eng->spec_snap_recording && t < 16 && eng->d_spec_comp_kv_hist[layer_idx]) {
          cudaMemcpyAsync(eng->d_spec_comp_kv_hist[layer_idx] + (size_t)t * hd,
                          eng->kv.d_comp_kv[layer_idx] + (long long)slot * hd,
                          (size_t)hd * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
      }
      if (lw.comp_score_w.data) {
        v41e_launch_linear(st, eng->d_attn_norm_out + (long long)t * H, lw.comp_score_w.data,
                           eng->kv.d_comp_scores[layer_idx] + (long long)slot * hd, 1, hd, H, td(lw.comp_score_w), 1.0f);
        if (eng->spec_snap_recording && t < 16 && eng->d_spec_comp_sc_hist[layer_idx]) {
          cudaMemcpyAsync(eng->d_spec_comp_sc_hist[layer_idx] + (size_t)t * hd,
                          eng->kv.d_comp_scores[layer_idx] + (long long)slot * hd,
                          (size_t)hd * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
      }
      if (slot == ratio - 1) {
        int group_idx = pos / ratio;
        float *d_grp_kv = kv_bank + (long long)group_idx * hd;
        k_v41e_compressor_pool_group<<<1, 256, 0, st>>>(
            eng->kv.d_comp_kv[layer_idx], eng->kv.d_comp_scores[layer_idx], lw.comp_norm.data,
            d_grp_kv, ratio, hd, cfg.rms_norm_eps, td(lw.comp_norm));
        if (lw.idx_wk.data && eng->kv.d_idx_k[layer_idx]) {
          float *d_grp_ik = eng->kv.d_idx_k[layer_idx] + (long long)group_idx * idx_hd;
          v41e_launch_linear(st, d_grp_kv, lw.idx_wk.data, d_grp_ik, 1, idx_hd, kv_rank, td(lw.idx_wk), 1.0f);
          if (lw.idx_k_norm.data) {
            k_v41e_rmsnorm_bf16<<<1, 128, 0, st>>>(
                d_grp_ik, lw.idx_k_norm.data, d_grp_ik, 1, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
          }
          k_v41e_tail_rope<<<1, 64, 0, st>>>(
              d_grp_ik, nullptr, 1, group_idx * ratio, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0);
        }
        k_v41e_tail_rope<<<1, 64, 0, st>>>(
            d_grp_kv, nullptr, 1, group_idx * ratio, 1, hd, cfg.rope_dim, layer_theta, 1, 0);
      }
    }
  }

  dim3 rope_grid(nH + 1, num_tokens);
  k_v41e_tail_rope<<<rope_grid, 64, 0, st>>>(d_q, d_kv, num_tokens, start_pos, nH, hd, cfg.rope_dim, layer_theta, 1, 0, d_pos, 1);

  if (cfg.layer_kv_source[layer_idx] < 0 && !is_compressed && kv_bank) {
    int store_blocks = (num_tokens * hd + 255) / 256;
    k_v41e_kv_cache_store<<<store_blocks, 256, 0, st>>>(d_kv, kv_bank, num_tokens, start_pos, hd, d_pos, 1);
  }
  int win_cap = (cfg.layer_window[layer_idx] > 0 && cfg.layer_window[layer_idx] <= 128) ? cfg.layer_window[layer_idx] : 128;
  bool defer_win_store = (!d_pos && start_pos == 0 && num_tokens > win_cap && is_compressed && lw.wkv.data && eng->kv.d_win_kv[layer_idx]);
  if (!defer_win_store && lw.wkv.data && eng->kv.d_win_kv[layer_idx]) {
    int store_blocks = (num_tokens * hd + 255) / 256;
    k_v41e_kv_win_store<<<store_blocks, 256, 0, st>>>(d_kv, eng->kv.d_win_kv[layer_idx], num_tokens, start_pos, win_cap, hd, d_pos);
  }

  int idx_src = v41e_find_idx_src(eng, layer_idx);
  int topk = cfg.index_top_k > 0 ? cfg.index_top_k : total_kv;
  int *attn_rowidx = d_rowidx;
  int *attn_counts = d_counts;
  if (lw.idx_wq_b.data && lw.idx_weights_proj.data && eng->kv.d_idx_k[idx_src] && cfg.index_heads > 0) {
    v41e_launch_linear(st, d_q_lat, lw.idx_wq_b.data, d_idx_q, num_tokens, cfg.index_heads * idx_hd, q_rank, td(lw.idx_wq_b), 1.0f);
    k_v41e_tail_rope<<<dim3(cfg.index_heads, num_tokens), 64, 0, st>>>(
        d_idx_q, nullptr, num_tokens, start_pos, cfg.index_heads, idx_hd, cfg.rope_dim, layer_theta, 1, 0, d_pos, 1);
    float idx_w_scale = 1.0f / sqrtf((float)idx_hd * (float)cfg.index_heads);
    v41e_launch_linear(st, eng->d_attn_norm_out, lw.idx_weights_proj.data, d_idx_w, num_tokens, cfg.index_heads, H, td(lw.idx_weights_proj), idx_w_scale);
    int num_kv_rows = d_pos ? (cfg.max_seq_len / ratio) : (total_kv / ratio);
    if (num_kv_rows > 0) {
      dim3 idx_grid((num_kv_rows + 7) / 8, num_tokens);
      k_v41e_indexer_score<<<idx_grid, 256, 0, st>>>(
          d_idx_q, eng->kv.d_idx_k[idx_src], d_idx_w, d_idx_scores,
          num_tokens, num_kv_rows, cfg.index_heads, cfg.index_head_dim, ratio, start_pos, d_pos);
    }
    if (eng->d_shared_rowidx && eng->d_shared_counts) {
      attn_rowidx = eng->d_shared_rowidx;
      attn_counts = eng->d_shared_counts;
    }
    k_v41e_indexer_topk<<<num_tokens, 256, 0, st>>>(
        d_idx_scores, attn_rowidx, attn_counts, num_tokens, num_kv_rows, topk, ratio, start_pos, 0, d_pos);
  } else if (cfg.layer_kv_source[layer_idx] >= 0 && eng->d_shared_rowidx && eng->d_shared_counts &&
             idx_src < layer_idx && eng->layers[idx_src].idx_wq_b.data && eng->layers[idx_src].idx_weights_proj.data && cfg.index_heads > 0) {
    attn_rowidx = eng->d_shared_rowidx;
    attn_counts = eng->d_shared_counts;
  } else {
    int win = is_compressed ? 0 : cfg.layer_window[layer_idx];
    int kv_rows = total_kv / ratio;
    int max_rows = cfg.max_seq_len / ratio;
    int eff_k = d_pos ? (win > 0 ? win : max_rows) : ((win > 0 && win < kv_rows) ? win : kv_rows);
    if (eff_k < 1) eff_k = 1;
    k_v41e_indexer_topk<<<num_tokens, 256, 0, st>>>(
        nullptr, d_rowidx, d_counts, num_tokens, kv_rows, eff_k, ratio, start_pos, win, d_pos);
    topk = eff_k;
  }

  const float *win_bank = defer_win_store
                              ? d_kv
                              : ((lw.wkv.data && eng->kv.d_win_kv[layer_idx] && is_compressed)
                                     ? eng->kv.d_win_kv[layer_idx]
                                     : nullptr);
  int win_buf_cap = defer_win_store ? num_tokens : win_cap;
  dim3 attn_grid(nH, num_tokens);
  size_t attn_smem = (size_t)((topk > 0 ? topk : 1) + (win_bank ? win_cap : 0)) * sizeof(float);
  float attn_scale = 1.0f / sqrtf((float)hd);
  if (defer_win_store || !trantor_v41_hr_try_attn || trantor_v41_hr_try_attn(
          (void *)st, d_q, kv_bank ? kv_bank : d_kv, attn_rowidx, attn_counts,
          (const float *)lw.attn_sink.data, d_attn_heads,
          num_tokens, nH, hd, topk, attn_scale, win_bank, start_pos, win_bank ? win_cap : 0, d_pos,
          (unsigned int)attn_smem) <= 0) {
    k_v41e_sparse_mla_attn<<<attn_grid, 128, attn_smem, st>>>(
        d_q, kv_bank ? kv_bank : d_kv, attn_rowidx, attn_counts,
        (const float *)lw.attn_sink.data, d_attn_heads,
        num_tokens, nH, hd, topk, attn_scale, win_bank, start_pos, win_bank ? win_cap : 0, d_pos, win_buf_cap);
  }
  if (defer_win_store) {
    int tail_start = num_tokens - win_cap;
    int store_blocks = (win_cap * hd + 255) / 256;
    k_v41e_kv_win_store<<<store_blocks, 256, 0, st>>>(
        d_kv + (long long)tail_start * hd, eng->kv.d_win_kv[layer_idx], win_cap, tail_start, win_cap, hd, nullptr);
  }
  k_v41e_tail_rope<<<dim3(nH, num_tokens), 64, 0, st>>>(
      d_attn_heads, nullptr, num_tokens, start_pos, nH, hd, cfg.rope_dim, layer_theta, 1, 1, d_pos, 1);

  int group_in = (nH / cfg.o_groups) * hd;
  int total_wo_lat = cfg.o_groups * cfg.o_lora_rank;
  int woa_warps = num_tokens * total_wo_lat;
  k_v41e_grouped_wo_a<<<(woa_warps + 7) / 8, 256, 0, st>>>(
      d_attn_heads, lw.wo_a.data, (const uint8_t *)lw.wo_a.scale, lw.wo_a.global_scale, d_wo_lat, num_tokens, cfg.o_groups, group_in, cfg.o_lora_rank, td(lw.wo_a));
  v41e_launch_linear_t(st, d_wo_lat, lw.wo_b, eng->d_hidden, num_tokens, H, total_wo_lat, cfg.weight_dtype, 1.0f);

  long long total_h = (long long)num_tokens * H;
  k_v41e_mhc_post_mix<<<(int)((total_h + 255) / 256), 256, 0, st>>>(
      eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
      eng->d_hidden, eng->d_mhc_post_buf, eng->d_mhc_comb_buf, num_tokens, H);

  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int trantor_v41_eng_attn_layer(
    trantor_v41_cuda_engine *eng,
    int layer_idx,
    int num_tokens,
    int start_pos) {
  return v41e_attn_layer_impl(eng, layer_idx, num_tokens, start_pos, nullptr);
}

extern "C" int trantor_v41_eng_attn_layer_dpos(
    trantor_v41_cuda_engine *eng,
    int layer_idx,
    int num_tokens,
    int start_pos,
    const int *d_pos) {
  return v41e_attn_layer_impl(eng, layer_idx, num_tokens, start_pos, d_pos);
}

__global__ void k_v41e_tail_rope_batch(
    float *__restrict__ q,
    float *__restrict__ kv,
    const int *__restrict__ positions,
    int num_heads,
    int head_dim,
    int kv_stride,
    int rope_dim,
    float rope_theta,
    int round_bf16,
    int invert_sin) {
  int b = blockIdx.y;
  int h = blockIdx.x;
  if (h > num_heads || (h == num_heads && !kv)) return;
  int pos = positions[b];
  int half = rope_dim / 2;
  int tail_start = head_dim - rope_dim;
  float *vec = (h < num_heads)
                   ? (q + ((long long)b * num_heads + h) * head_dim)
                   : (kv + (long long)b * kv_stride);
  if (round_bf16) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      vec[d] = v41e_round_bf16(vec[d]);
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    float freq = powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
    float ang = (float)pos * freq;
    float c = cosf(ang);
    float s = invert_sin ? -sinf(ang) : sinf(ang);
    int idx0 = tail_start + 2 * i;
    int idx1 = idx0 + 1;
    float x0 = vec[idx0], x1 = vec[idx1];
    float y0 = x0 * c - x1 * s;
    float y1 = x0 * s + x1 * c;
    vec[idx0] = round_bf16 ? v41e_round_bf16(y0) : y0;
    vec[idx1] = round_bf16 ? v41e_round_bf16(y1) : y1;
  }
}

__global__ void k_v41e_kv_cache_store_batch(
    const float *__restrict__ kv_src,
    int kv_stride,
    float *const *__restrict__ kv_caches,
    const int *__restrict__ positions,
    int head_dim) {
  int b = blockIdx.y;
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= head_dim) return;
  float *dst = kv_caches[b];
  if (!dst) return;
  dst[(long long)positions[b] * head_dim + d] = kv_src[(long long)b * kv_stride + d];
}

__global__ void k_v41e_kv_win_store_batch(
    const float *__restrict__ kv_src,
    int kv_stride,
    float *const *__restrict__ win_kvs,
    const int *__restrict__ positions,
    int win_cap,
    int head_dim) {
  int b = blockIdx.y;
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= head_dim) return;
  float *dst = win_kvs[b];
  if (!dst) return;
  int slot = positions[b] % win_cap;
  dst[(long long)slot * head_dim + d] = kv_src[(long long)b * kv_stride + d];
}

__global__ void k_v41e_indexer_score_batch(
    const float *__restrict__ idx_q,
    const float *const *__restrict__ idx_ks,
    const float *__restrict__ idx_weights,
    float *__restrict__ out_scores,
    int score_stride,
    int idx_heads,
    int idx_head_dim,
    int compress_ratio,
    const int *__restrict__ positions) {
  int b = blockIdx.y;
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  int causal_limit = (positions[b] + 1) / (compress_ratio > 0 ? compress_ratio : 1);
  if (r >= score_stride) return;
  if (r >= causal_limit) {
    out_scores[(long long)b * score_stride + r] = -INFINITY;
    return;
  }
  const float *idx_k = idx_ks[b];
  if (!idx_k) return;
  const float *qt = idx_q + (long long)b * idx_heads * idx_head_dim;
  const float *kr = idx_k + (long long)r * idx_head_dim;
  const float *wt = idx_weights + (long long)b * idx_heads;
  float acc = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const float *qh = qt + (long long)h * idx_head_dim;
    float dot = 0.0f;
    for (int d = 0; d < idx_head_dim; ++d) {
      dot = __fadd_rn(dot, __fmul_rn(qh[d], kr[d]));
    }
    if (dot < 0.0f) dot = 0.0f;
    acc = __fadd_rn(acc, __fmul_rn(dot, wt[h]));
  }
  out_scores[(long long)b * score_stride + r] = acc;
}

__global__ void k_v41e_indexer_topk_batch(
    const float *__restrict__ scores,
    int score_stride,
    int *__restrict__ out_rowidx,
    int *__restrict__ out_counts,
    int top_k,
    int compress_ratio,
    const int *__restrict__ positions,
    int window) {
  int b = blockIdx.x;
  if (threadIdx.x != 0) return;
  int causal_limit = (positions[b] + 1) / (compress_ratio > 0 ? compress_ratio : 1);
  if (!scores && window > 0 && causal_limit > window) {
    int win_start = causal_limit - window;
    out_counts[b] = window;
    int *dst = out_rowidx + (long long)b * top_k;
    for (int i = 0; i < window; ++i) dst[i] = win_start + i;
    return;
  }
  int cnt = causal_limit < top_k ? causal_limit : top_k;
  out_counts[b] = cnt;
  int *dst = out_rowidx + (long long)b * top_k;
  if (causal_limit <= top_k) {
    for (int i = 0; i < cnt; ++i) dst[i] = i;
    return;
  }
  const float *st = scores + (long long)b * score_stride;
  for (int i = 0; i < top_k; ++i) dst[i] = i;
  for (int i = top_k; i < causal_limit; ++i) {
    float v = st[i];
    int min_pos = 0;
    float min_val = st[dst[0]];
    for (int j = 1; j < top_k; ++j) {
      float cv = st[dst[j]];
      if (cv < min_val) {
        min_val = cv;
        min_pos = j;
      }
    }
    if (v > min_val) dst[min_pos] = i;
  }
  for (int i = 0; i < cnt - 1; ++i) {
    for (int j = i + 1; j < cnt; ++j) {
      if (dst[j] < dst[i]) {
        int tmp = dst[i];
        dst[i] = dst[j];
        dst[j] = tmp;
      }
    }
  }
}

__global__ void k_v41e_sparse_mla_attn_batch(
    const float *__restrict__ q,
    float *const *__restrict__ kv_banks,
    const float *__restrict__ kv_fallback,
    int kv_stride,
    const int *__restrict__ rowidx,
    const int *__restrict__ counts,
    const float *__restrict__ sink,
    float *__restrict__ out,
    int num_heads,
    int head_dim,
    int max_k,
    float scale,
    float *const *__restrict__ win_banks,
    const int *__restrict__ positions,
    int win_cap) {
  int h = blockIdx.x;
  int b = blockIdx.y;
  if (h >= num_heads) return;
  const float *kv_bank = kv_banks ? kv_banks[b] : nullptr;
  if (!kv_bank) kv_bank = kv_fallback + (long long)b * kv_stride;
  const float *win_bank = win_banks ? win_banks[b] : nullptr;
  int cnt = counts[b];
  int pos = positions[b];
  int win_start = (win_bank && win_cap > 0 && pos + 1 > win_cap) ? (pos + 1 - win_cap) : 0;
  int win_cnt = (win_bank && win_cap > 0) ? (pos + 1 - win_start) : 0;
  const float *qh = q + ((long long)b * num_heads + h) * head_dim;
  float *oh = out + ((long long)b * num_heads + h) * head_dim;
  if (cnt <= 0 && win_cnt <= 0) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) oh[d] = 0.0f;
    return;
  }
  __shared__ float s_max;
  __shared__ float s_den;
  __shared__ float s_red[32];
  __shared__ float s_v_acc[4 * 512];
  extern __shared__ float smem[];
  float *s_scores = smem;
  float *s_win = smem + (max_k > 0 ? max_k : 1);
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int num_warps = blockDim.x >> 5;
  for (int r = warp_id; r < cnt; r += num_warps) {
    int br = rowidx[(long long)b * max_k + r];
    const float *kvr = kv_bank + (long long)br * head_dim;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) dot += qh[d] * kvr[d];
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) s_scores[r] = dot * scale;
  }
  for (int w = warp_id; w < win_cnt; w += num_warps) {
    int slot = (win_start + w) % win_cap;
    const float *kvr = win_bank + (long long)slot * head_dim;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) dot += qh[d] * kvr[d];
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) s_win[w] = dot * scale;
  }
  __syncthreads();
  float local_max = -INFINITY;
  for (int r = threadIdx.x; r < cnt; r += blockDim.x) {
    if (s_scores[r] > local_max) local_max = s_scores[r];
  }
  for (int w = threadIdx.x; w < win_cnt; w += blockDim.x) {
    if (s_win[w] > local_max) local_max = s_win[w];
  }
  if (threadIdx.x == 0 && sink && sink[h] > local_max) local_max = sink[h];
  for (int off = 16; off > 0; off >>= 1) {
    float other = __shfl_down_sync(0xffffffffu, local_max, off);
    if (other > local_max) local_max = other;
  }
  if (lane == 0) s_red[warp_id] = local_max;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_red[lane] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1) {
      float other = __shfl_down_sync(0xffffffffu, v, off);
      if (other > v) v = other;
    }
    if (lane == 0) s_max = v;
  }
  __syncthreads();
  float mv = s_max;
  float local_den = 0.0f;
  for (int r = threadIdx.x; r < cnt; r += blockDim.x) {
    float wt = expf(s_scores[r] - mv);
    s_scores[r] = wt;
    local_den += wt;
  }
  for (int w = threadIdx.x; w < win_cnt; w += blockDim.x) {
    float wt = expf(s_win[w] - mv);
    s_win[w] = wt;
    local_den += wt;
  }
  if (threadIdx.x == 0 && sink) local_den += expf(sink[h] - mv);
  for (int off = 16; off > 0; off >>= 1) local_den += __shfl_down_sync(0xffffffffu, local_den, off);
  if (lane == 0) s_red[warp_id] = local_den;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) s_den = v;
  }
  __syncthreads();
  float inv_den = 1.0f / s_den;
  if (head_dim <= 512 && num_warps == 4) {
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (int r = warp_id; r < cnt; r += 4) {
      float wt = s_scores[r] * inv_den;
      int br = rowidx[(long long)b * max_k + r];
      const float *kvr = kv_bank + (long long)br * head_dim;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) acc[i] += wt * kvr[d];
      }
    }
    for (int w = warp_id; w < win_cnt; w += 4) {
      float wt = s_win[w] * inv_den;
      int slot = (win_start + w) % win_cap;
      const float *kvr = win_bank + (long long)slot * head_dim;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) acc[i] += wt * kvr[d];
      }
    }
    float *warp_dst = s_v_acc + warp_id * 512;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      int d = lane + i * 32;
      if (d < head_dim) warp_dst[d] = acc[i];
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      oh[d] = s_v_acc[d] + s_v_acc[512 + d] + s_v_acc[1024 + d] + s_v_acc[1536 + d];
    }
  } else {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      float acc = 0.0f;
      for (int r = 0; r < cnt; ++r) {
        int br = rowidx[(long long)b * max_k + r];
        acc += (s_scores[r] * inv_den) * kv_bank[(long long)br * head_dim + d];
      }
      for (int w = 0; w < win_cnt; ++w) {
        int slot = (win_start + w) % win_cap;
        acc += (s_win[w] * inv_den) * win_bank[(long long)slot * head_dim + d];
      }
      oh[d] = acc;
    }
  }
}

extern "C" int trantor_v41_eng_attn_layer_batch(
    trantor_v41_cuda_engine *eng,
    int layer_idx,
    int B,
    trantor_v41_kv_cache *const *slot_kvs,
    const int *positions) {
  if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || B <= 0 || !slot_kvs || !positions) return -1;
  const trantor_v41_engine_cfg &cfg = eng->cfg;
  const trantor_v41_layer_weights &lw = eng->layers[layer_idx];
  cudaStream_t st = eng->stream_compute;
  const int H = cfg.hidden_size;
  const int nH = cfg.num_heads;
  const int hd = cfg.head_dim;
  const int q_rank = cfg.q_lora_rank;
  const int kv_rank = cfg.kv_lora_rank;
  auto td = [&](const trantor_v41_tensor_dev &t) -> int { return t.data ? t.dtype : cfg.weight_dtype; };

  float *d_q_lat = (float *)eng->d_scratch;
  float *d_q = d_q_lat + (long long)B * q_rank;
  float *d_kv = d_q + (long long)B * nH * hd;
  float *d_attn_heads = d_kv + (long long)B * kv_rank;
  float *d_wo_lat = d_attn_heads + (long long)B * nH * hd;
  float *d_idx_q = d_wo_lat + (long long)B * cfg.o_groups * cfg.o_lora_rank;
  float *d_idx_w = d_idx_q + (long long)B * cfg.index_heads * cfg.index_head_dim;
  float *d_idx_scores = d_idx_w + (long long)B * cfg.index_heads;
  int *d_rowidx = (int *)(d_idx_scores + (long long)B * cfg.max_seq_len);
  int *d_counts = d_rowidx + (long long)B * (cfg.index_top_k > 0 ? cfg.index_top_k : cfg.max_seq_len);
  int *d_batch_pos = d_counts + B;
  float **d_kv_banks = (float **)(d_batch_pos + 16);
  float **d_idx_ks = d_kv_banks + 16;
  float **d_win_kvs = d_idx_ks + 16;

  v41e_launch_linear_t(st, eng->d_attn_norm_out, lw.wq_a, d_q_lat, B, q_rank, H, cfg.weight_dtype, 1.0f);
  if (lw.q_norm.data) {
    k_v41e_rmsnorm_bf16<<<B, 256, 0, st>>>(d_q_lat, lw.q_norm.data, d_q_lat, B, q_rank, cfg.rms_norm_eps, td(lw.q_norm), 1, 1);
  }
  v41e_launch_linear_t(st, d_q_lat, lw.wq_b, d_q, B, nH * hd, q_rank, cfg.weight_dtype, 1.0f);

  if (lw.wkv.data) {
    v41e_launch_linear_t(st, eng->d_attn_norm_out, lw.wkv, d_kv, B, kv_rank, H, cfg.weight_dtype, 1.0f);
    if (lw.kv_norm.data) {
      k_v41e_rmsnorm_bf16<<<B, 256, 0, st>>>(d_kv, lw.kv_norm.data, d_kv, B, kv_rank, cfg.rms_norm_eps, td(lw.kv_norm), 1, 1);
    }
  }

  float layer_theta = (cfg.layer_compress_ratio[layer_idx] > 0 && cfg.compress_rope_theta > 0.0f)
                          ? cfg.compress_rope_theta
                          : cfg.rope_theta;
  int src_layer = cfg.layer_kv_source[layer_idx] >= 0 ? cfg.layer_kv_source[layer_idx] : layer_idx;
  int raw_ratio = cfg.layer_compress_ratio[src_layer];
  int is_compressed = (raw_ratio > 0 || cfg.layer_kv_source[layer_idx] >= 0) ? 1 : 0;
  int ratio = raw_ratio > 0 ? raw_ratio : 1;
  int idx_hd = cfg.index_head_dim > 0 ? cfg.index_head_dim : 128;
  int idx_src = v41e_find_idx_src(eng, layer_idx);

  if (lw.idx_wq_b.data && lw.idx_weights_proj.data && cfg.index_heads > 0) {
    float idx_w_scale = 1.0f / sqrtf((float)idx_hd * (float)cfg.index_heads);
    v41e_launch_linear(st, d_q_lat, lw.idx_wq_b.data, d_idx_q, B, cfg.index_heads * idx_hd, q_rank, td(lw.idx_wq_b), 1.0f);
    v41e_launch_linear(st, eng->d_attn_norm_out, lw.idx_weights_proj.data, d_idx_w, B, cfg.index_heads, H, td(lw.idx_weights_proj), idx_w_scale);
  }

  float *h_kv_banks[16];
  float *h_idx_ks[16];
  float *h_win_kvs[16];
  int max_total_kv = 0;
  int has_win = (lw.wkv.data && is_compressed) ? 1 : 0;

  for (int b = 0; b < B; ++b) {
    trantor_v41_kv_cache *kv = slot_kvs[b];
    int start_pos = positions[b];
    int total_kv = start_pos + 1;
    if (total_kv > max_total_kv) max_total_kv = total_kv;
    float *kvb = d_kv + (long long)b * kv_rank;
    float *kv_bank = kv->d_kv[src_layer];
    h_kv_banks[b] = kv_bank;
    h_idx_ks[b] = kv->d_idx_k[idx_src];
    h_win_kvs[b] = has_win ? kv->d_win_kv[layer_idx] : nullptr;

    if (!is_compressed) {
      if (cfg.layer_kv_source[layer_idx] < 0 && lw.idx_wk.data && kv->d_idx_k[layer_idx]) {
        float *d_idx_k_new = kv->d_idx_k[layer_idx] + (long long)start_pos * idx_hd;
        v41e_launch_linear(st, kvb, lw.idx_wk.data, d_idx_k_new, 1, idx_hd, kv_rank, td(lw.idx_wk), 1.0f);
        if (lw.idx_k_norm.data) {
          k_v41e_rmsnorm_bf16<<<1, 128, 0, st>>>(d_idx_k_new, lw.idx_k_norm.data, d_idx_k_new, 1, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
        }
        k_v41e_tail_rope<<<1, 64, 0, st>>>(d_idx_k_new, nullptr, 1, start_pos, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0);
      }
    } else if (cfg.layer_kv_source[layer_idx] < 0 && raw_ratio == 1 && kv_bank) {
      const trantor_v41_tensor_dev &cw = lw.comp_wkv.data ? lw.comp_wkv : lw.wkv;
      float *d_grp_kv = kv_bank + (long long)start_pos * hd;
      if (cw.data) {
        v41e_launch_linear_t(st, eng->d_attn_norm_out + (long long)b * H, cw, d_grp_kv, 1, hd, H, cfg.weight_dtype, 1.0f);
        if (lw.comp_norm.data) {
          k_v41e_rmsnorm_bf16<<<1, 256, 0, st>>>(d_grp_kv, lw.comp_norm.data, d_grp_kv, 1, hd, cfg.rms_norm_eps, td(lw.comp_norm), 1, 1);
        }
      }
      if (lw.idx_wk.data && kv->d_idx_k[layer_idx]) {
        float *d_idx_k_new = kv->d_idx_k[layer_idx] + (long long)start_pos * idx_hd;
        v41e_launch_linear(st, d_grp_kv, lw.idx_wk.data, d_idx_k_new, 1, idx_hd, hd, td(lw.idx_wk), 1.0f);
        if (lw.idx_k_norm.data) {
          k_v41e_rmsnorm_bf16<<<1, 128, 0, st>>>(d_idx_k_new, lw.idx_k_norm.data, d_idx_k_new, 1, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
        }
        k_v41e_tail_rope<<<1, 64, 0, st>>>(d_idx_k_new, nullptr, 1, start_pos, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0);
      }
      k_v41e_tail_rope<<<1, 64, 0, st>>>(d_grp_kv, nullptr, 1, start_pos, 1, hd, cfg.rope_dim, layer_theta, 1, 0);
    } else if (cfg.layer_kv_source[layer_idx] < 0 && kv->d_comp_kv[layer_idx] && kv->d_comp_scores[layer_idx] && kv_bank) {
      const trantor_v41_tensor_dev &cw = lw.comp_wkv.data ? lw.comp_wkv : lw.wkv;
      int slot = start_pos % ratio;
      if (cw.data) {
        v41e_launch_linear_t(st, eng->d_attn_norm_out + (long long)b * H, cw,
                             kv->d_comp_kv[layer_idx] + (long long)slot * hd, 1, hd, H, cfg.weight_dtype, 1.0f);
      }
      if (lw.comp_score_w.data) {
        v41e_launch_linear(st, eng->d_attn_norm_out + (long long)b * H, lw.comp_score_w.data,
                           kv->d_comp_scores[layer_idx] + (long long)slot * hd, 1, hd, H, td(lw.comp_score_w), 1.0f);
      }
      if (slot == ratio - 1) {
        int group_idx = start_pos / ratio;
        float *d_grp_kv = kv_bank + (long long)group_idx * hd;
        k_v41e_compressor_pool_group<<<1, 256, 0, st>>>(
            kv->d_comp_kv[layer_idx], kv->d_comp_scores[layer_idx], lw.comp_norm.data,
            d_grp_kv, ratio, hd, cfg.rms_norm_eps, td(lw.comp_norm));
        if (lw.idx_wk.data && kv->d_idx_k[layer_idx]) {
          float *d_grp_ik = kv->d_idx_k[layer_idx] + (long long)group_idx * idx_hd;
          v41e_launch_linear(st, d_grp_kv, lw.idx_wk.data, d_grp_ik, 1, idx_hd, kv_rank, td(lw.idx_wk), 1.0f);
          if (lw.idx_k_norm.data) {
            k_v41e_rmsnorm_bf16<<<1, 128, 0, st>>>(d_grp_ik, lw.idx_k_norm.data, d_grp_ik, 1, idx_hd, cfg.rms_norm_eps, td(lw.idx_k_norm), 1, 1);
          }
          k_v41e_tail_rope<<<1, 64, 0, st>>>(d_grp_ik, nullptr, 1, group_idx * ratio, 1, idx_hd, cfg.rope_dim, layer_theta, 1, 0);
        }
        k_v41e_tail_rope<<<1, 64, 0, st>>>(d_grp_kv, nullptr, 1, group_idx * ratio, 1, hd, cfg.rope_dim, layer_theta, 1, 0);
      }
    }

  }

  cudaMemcpyAsync(d_batch_pos, positions, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(d_kv_banks, h_kv_banks, (size_t)B * sizeof(float *), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(d_idx_ks, h_idx_ks, (size_t)B * sizeof(float *), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(d_win_kvs, h_win_kvs, (size_t)B * sizeof(float *), cudaMemcpyHostToDevice, st);

  k_v41e_tail_rope_batch<<<dim3(nH + 1, B), 64, 0, st>>>(d_q, d_kv, d_batch_pos, nH, hd, kv_rank, cfg.rope_dim, layer_theta, 1, 0);
  if (cfg.layer_kv_source[layer_idx] < 0 && !is_compressed) {
    k_v41e_kv_cache_store_batch<<<dim3((hd + 255) / 256, B), 256, 0, st>>>(d_kv, kv_rank, d_kv_banks, d_batch_pos, hd);
  }
  int win_cap = (cfg.layer_window[layer_idx] > 0 && cfg.layer_window[layer_idx] <= 128) ? cfg.layer_window[layer_idx] : 128;
  if (lw.wkv.data) {
    float *h_win_dsts[16];
    for (int b = 0; b < B; ++b) h_win_dsts[b] = slot_kvs[b]->d_win_kv[layer_idx];
    cudaMemcpyAsync(d_win_kvs, h_win_dsts, (size_t)B * sizeof(float *), cudaMemcpyHostToDevice, st);
    k_v41e_kv_win_store_batch<<<dim3((hd + 255) / 256, B), 256, 0, st>>>(d_kv, kv_rank, d_win_kvs, d_batch_pos, win_cap, hd);
    if (!has_win) {
      cudaMemcpyAsync(d_win_kvs, h_win_kvs, (size_t)B * sizeof(float *), cudaMemcpyHostToDevice, st);
    }
  }

  int topk = cfg.index_top_k > 0 ? cfg.index_top_k : max_total_kv;
  int *attn_rowidx = d_rowidx;
  int *attn_counts = d_counts;
  if (lw.idx_wq_b.data && lw.idx_weights_proj.data && slot_kvs[0]->d_idx_k[idx_src] && cfg.index_heads > 0) {
    k_v41e_tail_rope_batch<<<dim3(cfg.index_heads, B), 64, 0, st>>>(d_idx_q, nullptr, d_batch_pos, cfg.index_heads, idx_hd, 0, cfg.rope_dim, layer_theta, 1, 0);
    int max_kv_rows = max_total_kv / ratio;
    if (max_kv_rows > 0) {
      k_v41e_indexer_score_batch<<<dim3((max_kv_rows + 63) / 64, B), 64, 0, st>>>(
          d_idx_q, d_idx_ks, d_idx_w, d_idx_scores, max_kv_rows, cfg.index_heads, cfg.index_head_dim, ratio, d_batch_pos);
    }
    if (eng->d_shared_rowidx && eng->d_shared_counts) {
      attn_rowidx = eng->d_shared_rowidx;
      attn_counts = eng->d_shared_counts;
    }
    k_v41e_indexer_topk_batch<<<B, 1, 0, st>>>(d_idx_scores, max_kv_rows, attn_rowidx, attn_counts, topk, ratio, d_batch_pos, 0);
  } else if (cfg.layer_kv_source[layer_idx] >= 0 && eng->d_shared_rowidx && eng->d_shared_counts &&
             idx_src < layer_idx && eng->layers[idx_src].idx_wq_b.data && eng->layers[idx_src].idx_weights_proj.data && cfg.index_heads > 0) {
    attn_rowidx = eng->d_shared_rowidx;
    attn_counts = eng->d_shared_counts;
  } else {
    int win = is_compressed ? 0 : cfg.layer_window[layer_idx];
    int max_kv_rows = max_total_kv / ratio;
    int eff_k = (win > 0 && win < max_kv_rows) ? win : max_kv_rows;
    if (eff_k < 1) eff_k = 1;
    k_v41e_indexer_topk_batch<<<B, 1, 0, st>>>(nullptr, 0, d_rowidx, d_counts, eff_k, ratio, d_batch_pos, win);
    topk = eff_k;
  }

  size_t attn_smem = (size_t)((topk > 0 ? topk : 1) + (has_win ? win_cap : 0)) * sizeof(float);
  float attn_scale = 1.0f / sqrtf((float)hd);
  k_v41e_sparse_mla_attn_batch<<<dim3(nH, B), 128, attn_smem, st>>>(
      d_q, d_kv_banks, d_kv, kv_rank, attn_rowidx, attn_counts,
      (const float *)lw.attn_sink.data, d_attn_heads,
      nH, hd, topk, attn_scale, has_win ? d_win_kvs : nullptr, d_batch_pos, has_win ? win_cap : 0);
  k_v41e_tail_rope_batch<<<dim3(nH, B), 64, 0, st>>>(d_attn_heads, nullptr, d_batch_pos, nH, hd, 0, cfg.rope_dim, layer_theta, 1, 1);

  int group_in = (nH / cfg.o_groups) * hd;
  int total_wo_lat = cfg.o_groups * cfg.o_lora_rank;
  int woa_warps = B * total_wo_lat;
  k_v41e_grouped_wo_a<<<(woa_warps + 7) / 8, 256, 0, st>>>(
      d_attn_heads, lw.wo_a.data, (const uint8_t *)lw.wo_a.scale, lw.wo_a.global_scale, d_wo_lat, B, cfg.o_groups, group_in, cfg.o_lora_rank, td(lw.wo_a));
  v41e_launch_linear_t(st, d_wo_lat, lw.wo_b, eng->d_hidden, B, H, total_wo_lat, cfg.weight_dtype, 1.0f);

  long long total_h = (long long)B * H;
  k_v41e_mhc_post_mix<<<(int)((total_h + 255) / 256), 256, 0, st>>>(
      eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
      eng->d_hidden, eng->d_mhc_post_buf, eng->d_mhc_comb_buf, B, H);

  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int trantor_v41_eng_final_tail_batch(
    trantor_v41_cuda_engine *eng,
    int B,
    float *out_logits_dev) {
  if (!eng || B <= 0 || !out_logits_dev) return -1;
  const int H = eng->cfg.hidden_size;
  const int V = eng->cfg.vocab_size;
  cudaStream_t st = eng->stream_compute;

  k_v41e_mhc_pre_collapse_norm<<<B, 256, 0, st>>>(
      eng->d_streams[0], eng->d_streams[1],
      eng->d_streams[2], eng->d_streams[3],
      eng->d_mhc_carry_pre,
      eng->final_norm_w.data, eng->d_hidden,
      B, H, eng->cfg.rms_norm_eps,
      eng->final_norm_w.data ? eng->final_norm_w.dtype : eng->cfg.weight_dtype);

  float scale = eng->cfg.logit_scale != 0.0f ? eng->cfg.logit_scale : 1.0f;
  v41e_launch_linear_t(st, eng->d_hidden, eng->head_w, out_logits_dev, B, V, H, eng->cfg.weight_dtype, scale);

  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int trantor_v41_eng_final_tail(
    trantor_v41_cuda_engine *eng,
    int num_tokens,
    float *out_logits_dev) {
  if (!eng || num_tokens <= 0) return -1;
  if (!out_logits_dev) return 0;
  const int H = eng->cfg.hidden_size;
  const int V = eng->cfg.vocab_size;
  cudaStream_t st = eng->stream_compute;

  long long last_off = (long long)(num_tokens - 1) * H;
  k_v41e_mhc_pre_collapse_norm<<<1, 256, 0, st>>>(
      eng->d_streams[0] + last_off, eng->d_streams[1] + last_off,
      eng->d_streams[2] + last_off, eng->d_streams[3] + last_off,
      eng->d_mhc_carry_pre + (long long)(num_tokens - 1) * 4,
      eng->final_norm_w.data, eng->d_hidden,
      1, H, eng->cfg.rms_norm_eps,
      eng->final_norm_w.data ? eng->final_norm_w.dtype : eng->cfg.weight_dtype);

  float scale = eng->cfg.logit_scale != 0.0f ? eng->cfg.logit_scale : 1.0f;
  v41e_launch_linear_t(st, eng->d_hidden, eng->head_w, out_logits_dev, 1, V, H, eng->cfg.weight_dtype, scale);

  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

__global__ void k_v41e_engram_gate_add(
    float *__restrict__ s0,
    float *__restrict__ s1,
    float *__restrict__ s2,
    float *__restrict__ s3,
    const float *__restrict__ proj,
    const float *__restrict__ coef,
    int num_tokens,
    int H,
    int hc,
    float eps) {
  int s = blockIdx.x;
  int t = blockIdx.y;
  if (t >= num_tokens || s >= hc || s >= 4) return;
  float *streams[4] = {s0, s1, s2, s3};
  float *hs = streams[s] + (long long)t * H;
  const float *key = proj + (long long)t * (hc + 1) * H + (long long)s * H;
  const float *val = proj + (long long)t * (hc + 1) * H + (long long)hc * H;
  const float *cs = coef + (long long)s * H;
  float h2 = 0.0f, k2 = 0.0f, dot_sum = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float hi = hs[i];
    float ki = v41e_round_bf16(key[i]);
    h2 += hi * hi;
    k2 += ki * ki;
    dot_sum += (hi * cs[i]) * ki;
  }
  for (int off = 16; off > 0; off >>= 1) {
    h2 += __shfl_down_sync(0xffffffffu, h2, off);
    k2 += __shfl_down_sync(0xffffffffu, k2, off);
    dot_sum += __shfl_down_sync(0xffffffffu, dot_sum, off);
  }
  __shared__ float s_h2[32];
  __shared__ float s_k2[32];
  __shared__ float s_dot[32];
  __shared__ float s_gate;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int num_warps = blockDim.x >> 5;
  if (lane == 0) {
    s_h2[warp_id] = h2;
    s_k2[warp_id] = k2;
    s_dot[warp_id] = dot_sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    float vh = (lane < num_warps) ? s_h2[lane] : 0.0f;
    float vk = (lane < num_warps) ? s_k2[lane] : 0.0f;
    float vd = (lane < num_warps) ? s_dot[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      vh += __shfl_down_sync(0xffffffffu, vh, off);
      vk += __shfl_down_sync(0xffffffffu, vk, off);
      vd += __shfl_down_sync(0xffffffffu, vd, off);
    }
    if (lane == 0) {
      float dot = vd * rsqrtf(vh / (float)H + eps) * rsqrtf(vk / (float)H + eps) * rsqrtf((float)H);
      float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
      float sd = dot < 0.0f ? -mag : (dot > 0.0f ? mag : 0.0f);
      s_gate = 1.0f / (1.0f + expf(-sd));
    }
  }
  __syncthreads();
  float g = s_gate;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float vi = v41e_round_bf16(val[i]);
    hs[i] = v41e_round_bf16(hs[i] + g * vi);
  }
}

extern "C" int trantor_v41_eng_engram_gpu(
    trantor_v41_cuda_engine *eng,
    int layer_idx,
    int num_tokens,
    const float *h_row_vec) {
  if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || num_tokens <= 0 || !h_row_vec) return -1;
  const trantor_v41_layer_weights &lw = eng->layers[layer_idx];
  if (!lw.engram_proj.data || !lw.engram_norm.data) return -2;
  int H = eng->cfg.hidden_size;
  int hc = eng->cfg.hc_mult > 0 ? eng->cfg.hc_mult : 4;
  int in_dim = lw.engram_proj.cols;
  int out_dim = (hc + 1) * H;
  if (in_dim <= 0 || lw.engram_proj.rows != out_dim) return -3;
  float *d_row = (float *)eng->d_scratch;
  float *d_proj = d_row + (long long)num_tokens * in_dim;
  cudaStream_t st = eng->stream_compute;
  if (cudaMemcpyAsync(d_row, h_row_vec, (size_t)num_tokens * (size_t)in_dim * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
    return -4;
  }
  if (v41e_launch_linear_t(st, d_row, lw.engram_proj, d_proj, num_tokens, out_dim, in_dim, eng->cfg.weight_dtype, 1.0f) != cudaSuccess) {
    return -5;
  }
  k_v41e_engram_gate_add<<<dim3(hc, num_tokens), 256, 0, st>>>(
      eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
      d_proj, (const float *)lw.engram_norm.data, num_tokens, H, hc, eng->cfg.rms_norm_eps);
  return cudaGetLastError() == cudaSuccess ? 0 : -6;
}
