#ifndef TRANTOR_CUDA_QWEN4MOE_OPS_CUH
#define TRANTOR_CUDA_QWEN4MOE_OPS_CUH

#ifndef TRANTOR_CUDA_DEVICE_SCOPE_HOST_TEST

__device__ __forceinline__ float qwen4moe_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4moe_silu(float x) {
  return x * qwen4moe_sigmoid(x);
}

__launch_bounds__(256, 6)
__global__ void k_qwen4moe_grouped_rmsnorm_f32(
    const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y,
    int hc_count, int hidden, float eps, int gain1p,
    void *q_scratch = nullptr) {
  const int c = (int)blockIdx.x;
  if (c >= hc_count) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float *xr = x + (size_t)c * hidden;
  const float *wr = w ? w + (size_t)c * hidden : nullptr;
  float *yr = y + (size_t)c * hidden;
  __shared__ float s_warp[8];

  if (hidden == 2048 && !q_scratch) {
    const float4 *xr4 = (const float4 *)xr;
    const float4 x0 = __ldg(&xr4[tid]);
    const float4 x1 = __ldg(&xr4[tid + 256]);
    float local_ss = fmaf(x0.x, x0.x, 0.0f);
    local_ss = fmaf(x0.y, x0.y, local_ss);
    local_ss = fmaf(x0.z, x0.z, local_ss);
    local_ss = fmaf(x0.w, x0.w, local_ss);
    local_ss = fmaf(x1.x, x1.x, local_ss);
    local_ss = fmaf(x1.y, x1.y, local_ss);
    local_ss = fmaf(x1.z, x1.z, local_ss);
    local_ss = fmaf(x1.w, x1.w, local_ss);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_ss += __shfl_xor_sync(0xffffffffu, local_ss, off);
    if (lane == 0) s_warp[warp] = local_ss;
    __syncthreads();
    const float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] +
                      s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
    const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    const float4 *wr4 = wr ? (const float4 *)wr : nullptr;
    float4 *yr4 = (float4 *)yr;
    if (wr4) {
      const float4 w0 = __ldg(&wr4[tid]);
      const float4 w1 = __ldg(&wr4[tid + 256]);
      if (gain1p) {
        yr4[tid] = make_float4(x0.x * inv * (1.0f + w0.x), x0.y * inv * (1.0f + w0.y),
                               x0.z * inv * (1.0f + w0.z), x0.w * inv * (1.0f + w0.w));
        yr4[tid + 256] = make_float4(x1.x * inv * (1.0f + w1.x), x1.y * inv * (1.0f + w1.y),
                                     x1.z * inv * (1.0f + w1.z), x1.w * inv * (1.0f + w1.w));
      } else {
        yr4[tid] = make_float4(x0.x * inv * w0.x, x0.y * inv * w0.y,
                               x0.z * inv * w0.z, x0.w * inv * w0.w);
        yr4[tid + 256] = make_float4(x1.x * inv * w1.x, x1.y * inv * w1.y,
                                     x1.z * inv * w1.z, x1.w * inv * w1.w);
      }
    } else {
      yr4[tid] = make_float4(x0.x * inv, x0.y * inv, x0.z * inv, x0.w * inv);
      yr4[tid + 256] = make_float4(x1.x * inv, x1.y * inv, x1.z * inv, x1.w * inv);
    }
    return;
  }

  float local_ss = 0.0f;
  if ((hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    const float4 *xr4 = (const float4 *)xr;
    for (int i = tid; i < h4; i += blockDim.x) {
      const float4 v = __ldg(&xr4[i]);
      local_ss = fmaf(v.x, v.x, local_ss);
      local_ss = fmaf(v.y, v.y, local_ss);
      local_ss = fmaf(v.z, v.z, local_ss);
      local_ss = fmaf(v.w, v.w, local_ss);
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      const float v = __ldg(&xr[i]);
      local_ss = fmaf(v, v, local_ss);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_ss += __shfl_xor_sync(0xffffffffu, local_ss, off);
  if (lane == 0) s_warp[warp] = local_ss;
  __syncthreads();
  const float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] +
                    s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
  const float inv = rsqrtf(tot / (float)hidden + eps);
  signed char *qcodes = q_scratch ? (signed char *)q_scratch : nullptr;
  float *qscales = q_scratch ? (float *)(qcodes + (size_t)hc_count * hidden) : nullptr;
  if (!qcodes && (hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    const float4 *xr4 = (const float4 *)xr;
    const float4 *wr4 = wr ? (const float4 *)wr : nullptr;
    float4 *yr4 = (float4 *)yr;
    for (int i = tid; i < h4; i += blockDim.x) {
      const float4 v = __ldg(&xr4[i]);
      if (wr4) {
        const float4 g = __ldg(&wr4[i]);
        yr4[i] = make_float4(
            v.x * inv * (gain1p ? (1.0f + g.x) : g.x),
            v.y * inv * (gain1p ? (1.0f + g.y) : g.y),
            v.z * inv * (gain1p ? (1.0f + g.z) : g.z),
            v.w * inv * (gain1p ? (1.0f + g.w) : g.w));
      } else {
        yr4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
      }
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      float g = 1.0f;
      if (wr) g = gain1p ? (1.0f + __ldg(&wr[i])) : __ldg(&wr[i]);
      float out_v = __ldg(&xr[i]) * inv * g;
      yr[i] = out_v;
      if (qcodes) {
        float a = q8_activation_warp_max(fabsf(out_v));
        float d = a / 127.0f;
        int blk = (c * hidden + i) >> 5;
        if (lane == 0) qscales[blk] = d;
        float qinv = d > 0.0f ? 1.0f / d : 0.0f;
        qcodes[(size_t)c * hidden + i] = d > 0.0f ? q8round_dev(out_v * qinv) : (signed char)0;
      }
    }
  }
}

__global__ void k_qwen4moe_mhc_collapse_f32(
    const float *normed, const float *up_out, float *collapsed,
    int hc_count, int hidden, void *q_scratch = nullptr) {
  const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (d >= hidden) return;
  float acc = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    const size_t idx = (size_t)c * hidden + d;
    acc += qwen4moe_sigmoid(up_out[idx]) * normed[idx];
  }
  float out_v = acc / (float)hc_count;
  collapsed[d] = out_v;
  if (q_scratch) {
    signed char *qcodes = (signed char *)q_scratch;
    float *qscales = (float *)(qcodes + hidden);
    float a = q8_activation_warp_max(fabsf(out_v));
    float sc = a / 127.0f;
    if ((d & 31) == 0) qscales[d >> 5] = sc;
    float qinv = sc > 0.0f ? 1.0f / sc : 0.0f;
    qcodes[d] = sc > 0.0f ? q8round_dev(out_v * qinv) : (signed char)0;
  }
}

__global__ void k_qwen4moe_mhc_inject_f32(
    float *streams, const float *inject_raw, const float *block_out,
    int hc_count, int hidden) {
  const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (d >= hidden) return;
  const float inv_hc = 1.0f / (float)hc_count;
  const float y = block_out[d];
  for (int c = 0; c < hc_count; ++c) {
    const float beta = 2.0f * qwen4moe_sigmoid(inject_raw[c] * inv_hc);
    streams[(size_t)c * hidden + d] += beta * y;
  }
}

__launch_bounds__(256, 6)
__global__ void k_qwen4moe_ple_gate_f32(
    const float *__restrict__ k_norm, const float *__restrict__ q_norm, const float *__restrict__ v_proj,
    float *__restrict__ gv, int hc_count, int hidden) {
  const int c = (int)blockIdx.x;
  if (c >= hc_count) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float *kr = k_norm + (size_t)c * hidden;
  const float *qr = q_norm + (size_t)c * hidden;
  float *gvr = gv + (size_t)c * hidden;
  float local_dot = 0.0f;
  if ((hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    const float4 *kr4 = (const float4 *)kr;
    const float4 *qr4 = (const float4 *)qr;
    for (int i = tid; i < h4; i += blockDim.x) {
      const float4 k = __ldg(&kr4[i]);
      const float4 q = __ldg(&qr4[i]);
      local_dot = fmaf(k.x, q.x, local_dot);
      local_dot = fmaf(k.y, q.y, local_dot);
      local_dot = fmaf(k.z, q.z, local_dot);
      local_dot = fmaf(k.w, q.w, local_dot);
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      local_dot = fmaf(__ldg(&kr[i]), __ldg(&qr[i]), local_dot);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_dot += __shfl_xor_sync(0xffffffffu, local_dot, off);
  __shared__ float s_warp[8];
  if (lane == 0) s_warp[warp] = local_dot;
  __syncthreads();
  const float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] +
                    s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
  const float g = tot * rsqrtf((float)hidden);
  const float sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
  const float mag = fmaxf(fabsf(g), 1e-6f);
  const float gate = qwen4moe_sigmoid(sign * sqrtf(mag));
  if ((hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    const float4 *vp4 = (const float4 *)v_proj;
    float4 *gvr4 = (float4 *)gvr;
    for (int i = tid; i < h4; i += blockDim.x) {
      const float4 v = __ldg(&vp4[i]);
      gvr4[i] = make_float4(gate * v.x, gate * v.y, gate * v.z, gate * v.w);
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      gvr[i] = gate * __ldg(&v_proj[i]);
    }
  }
}

__launch_bounds__(256, 6)
__global__ void k_qwen4moe_ple_gate_batch_f32(
    const float *__restrict__ k_norm, const float *__restrict__ q_norm, const float *__restrict__ v_proj,
    float *__restrict__ gv, int P, int hc_count, int hidden) {
  const int c = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (c >= hc_count || t >= P) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row_off = ((size_t)t * hc_count + c) * hidden;
  const float *kr = k_norm + row_off;
  const float *qr = q_norm + row_off;
  const float *vp = v_proj + (size_t)t * hidden;
  float *gvr = gv + row_off;
  float local_dot = 0.0f;
  if ((hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    const float4 *kr4 = (const float4 *)kr;
    const float4 *qr4 = (const float4 *)qr;
    for (int i = tid; i < h4; i += blockDim.x) {
      const float4 k = __ldg(&kr4[i]);
      const float4 q = __ldg(&qr4[i]);
      local_dot = fmaf(k.x, q.x, local_dot);
      local_dot = fmaf(k.y, q.y, local_dot);
      local_dot = fmaf(k.z, q.z, local_dot);
      local_dot = fmaf(k.w, q.w, local_dot);
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      local_dot = fmaf(__ldg(&kr[i]), __ldg(&qr[i]), local_dot);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_dot += __shfl_xor_sync(0xffffffffu, local_dot, off);
  __shared__ float s_warp[8];
  if (lane == 0) s_warp[warp] = local_dot;
  __syncthreads();
  const float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] +
                    s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
  const float g = tot * rsqrtf((float)hidden);
  const float sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
  const float mag = fmaxf(fabsf(g), 1e-6f);
  const float gate = qwen4moe_sigmoid(sign * sqrtf(mag));
  if ((hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    const float4 *vp4 = (const float4 *)vp;
    float4 *gvr4 = (float4 *)gvr;
    for (int i = tid; i < h4; i += blockDim.x) {
      const float4 v = __ldg(&vp4[i]);
      gvr4[i] = make_float4(gate * v.x, gate * v.y, gate * v.z, gate * v.w);
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      gvr[i] = gate * __ldg(&vp[i]);
    }
  }
}


static struct {
  bool capturing;
  bool ready;
  cudaGraphExec_t exec;
  int *d_step_params;
  int *h_step_params;
  int *h_out_idx;
} g_q4_graph = {};

__global__ void k_qwen4moe_ple_dilated_conv_add_f32(
    float *streams, const float *gv, const float *conv_in,
    const float *conv_w, float *conv_ring,
    int hc_dim, int conv_k, int dilation, int ple_pos,
    const int *d_step_params = nullptr) {
  const int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (ch >= hc_dim) return;
  if (d_step_params) ple_pos = d_step_params[4];
  const float *cw = conv_w + (size_t)ch * conv_k;
  float acc = 0.0f;
  const int ring_cap = (conv_k - 1) * dilation;
  if (ring_cap > 0) {
    for (int k = 0; k < conv_k - 1; ++k) {
      const int lag = (conv_k - 1 - k) * dilation;
      if (ple_pos >= lag) {
        const int slot = (ple_pos - lag) % ring_cap;
        acc += cw[k] * conv_ring[(size_t)slot * hc_dim + ch];
      }
    }
    conv_ring[(size_t)(ple_pos % ring_cap) * hc_dim + ch] = conv_in[ch];
  }
  acc += cw[conv_k - 1] * conv_in[ch];
  streams[ch] += gv[ch] + qwen4moe_silu(acc);
}

__global__ void k_qwen4moe_ple_dilated_conv_add_batch_f32(
    float *streams, const float *gv, const float *conv_in,
    const float *conv_w, float *conv_ring,
    int P, int hc_dim, int conv_k, int dilation, int ple_pos0) {
  const int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (ch >= hc_dim) return;
  const float *cw = conv_w + (size_t)ch * conv_k;
  const int ring_cap = (conv_k - 1) * dilation;
  for (int t = 0; t < P; ++t) {
    const int ple_pos = ple_pos0 + t;
    const size_t off = (size_t)t * hc_dim + ch;
    const float cin = conv_in[off];
    float acc = 0.0f;
    if (ring_cap > 0) {
      for (int k = 0; k < conv_k - 1; ++k) {
        const int lag = (conv_k - 1 - k) * dilation;
        if (ple_pos >= lag) {
          const int slot = (ple_pos - lag) % ring_cap;
          acc += cw[k] * conv_ring[(size_t)slot * hc_dim + ch];
        }
      }
      conv_ring[(size_t)(ple_pos % ring_cap) * hc_dim + ch] = cin;
    }
    acc += cw[conv_k - 1] * cin;
    streams[off] += gv[off] + qwen4moe_silu(acc);
  }
}

__global__ void k_qwen4moe_interleaved_mrope_f32(
    float *heads, int n_heads, int head_dim, int rotary_dim,
    double theta, int pos_t, int pos_h, int pos_w,
    int sec_h, int sec_w) {
  const int half = rotary_dim / 2;
  const int h = (int)blockIdx.x;
  const int j = (int)threadIdx.x;
  if (h >= n_heads || j >= half) return;
  const double inv = 1.0 / pow(theta, (double)(2 * j) / (double)rotary_dim);
  int pos = pos_t;
  if (j % 3 == 1 && (j / 3) < sec_h) {
    pos = pos_h;
  } else if (j % 3 == 2 && (j / 3) < sec_w) {
    pos = pos_w;
  }
  const double angle = (double)pos * inv;
  const double c = cos(angle);
  const double s = sin(angle);
  float *row = heads + (size_t)h * head_dim;
  const double x0 = (double)row[j];
  const double x1 = (double)row[j + half];
  row[j] = (float)(x0 * c - x1 * s);
  row[j + half] = (float)(x1 * c + x0 * s);
}

__global__ void k_qwen4moe_qsa_indexer_score_f32(
    const float *idx_q, const float *pool_k, float *scores,
    int n_heads, int n_pools, int head_dim, float scale) {
  const int g = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (g >= n_pools) return;
  const float *kr = pool_k + (size_t)g * head_dim;
  float total = 0.0f;
  for (int h = 0; h < n_heads; ++h) {
    const float *qr = idx_q + (size_t)h * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot += qr[d] * kr[d];
    }
    const float s = dot * scale;
    if (s > 0.0f) total += s;
  }
  scores[g] = total;
}

extern "C" int fcuda_qwen4moe_grouped_rmsnorm_f32(
    const float *x, const float *w, float *y,
    int hc_count, int hidden, float eps, int gain1p) {
  if (!x || !y || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_grouped_rmsnorm_f32<<<hc_count, 256, 0, g_stream>>>(x, w, y, hc_count, hidden, eps, gain1p);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_mhc_collapse_f32(
    const float *normed, const float *up_out, float *collapsed,
    int hc_count, int hidden) {
  if (!normed || !up_out || !collapsed || hc_count <= 0 || hidden <= 0) return -1;
  const int blocks = (hidden + 255) / 256;
  k_qwen4moe_mhc_collapse_f32<<<blocks, 256, 0, g_stream>>>(normed, up_out, collapsed, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_mhc_inject_f32(
    float *streams, const float *inject_raw, const float *block_out,
    int hc_count, int hidden) {
  if (!streams || !inject_raw || !block_out || hc_count <= 0 || hidden <= 0) return -1;
  const int blocks = (hidden + 255) / 256;
  k_qwen4moe_mhc_inject_f32<<<blocks, 256, 0, g_stream>>>(streams, inject_raw, block_out, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_ple_gate_f32(
    const float *k_norm, const float *q_norm, const float *v_proj,
    float *gv, int hc_count, int hidden) {
  if (!k_norm || !q_norm || !v_proj || !gv || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_ple_gate_f32<<<hc_count, 256, 0, g_stream>>>(k_norm, q_norm, v_proj, gv, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_ple_gate_batch_f32(
    const float *k_norm, const float *q_norm, const float *v_proj,
    float *gv, int P, int hc_count, int hidden) {
  if (!k_norm || !q_norm || !v_proj || !gv || P <= 0 || hc_count <= 0 || hidden <= 0) return -1;
  dim3 grid((unsigned int)hc_count, (unsigned int)P);
  k_qwen4moe_ple_gate_batch_f32<<<grid, 256, 0, g_stream>>>(k_norm, q_norm, v_proj, gv, P, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_ple_dilated_conv_add_f32(
    float *streams, const float *gv, const float *conv_in,
    const float *conv_w, float *conv_ring,
    int hc_dim, int conv_k, int dilation, int ring_len) {
  if (!streams || !gv || !conv_in || !conv_w || hc_dim <= 0 || conv_k <= 0 || dilation <= 0) return -1;
  const int blocks = (hc_dim + 255) / 256;
  k_qwen4moe_ple_dilated_conv_add_f32<<<blocks, 256, 0, g_stream>>>(
      streams, gv, conv_in, conv_w, conv_ring, hc_dim, conv_k, dilation, ring_len,
      g_q4_graph.capturing ? g_q4_graph.d_step_params : nullptr);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_ple_dilated_conv_add_batch_f32(
    float *streams, const float *gv, const float *conv_in,
    const float *conv_w, float *conv_ring,
    int P, int hc_dim, int conv_k, int dilation, int ring_len) {
  if (!streams || !gv || !conv_in || !conv_w || P <= 0 || hc_dim <= 0 || conv_k <= 0 || dilation <= 0) return -1;
  const int blocks = (hc_dim + 255) / 256;
  k_qwen4moe_ple_dilated_conv_add_batch_f32<<<blocks, 256, 0, g_stream>>>(
      streams, gv, conv_in, conv_w, conv_ring, P, hc_dim, conv_k, dilation, ring_len);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_interleaved_mrope_f32(
    float *heads, int n_heads, int head_dim, int rotary_dim,
    double theta, int pos_t, int pos_h, int pos_w,
    int sec_h, int sec_w) {
  if (!heads || n_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1)) return -1;
  const int half = rotary_dim / 2;
  int threads = 32;
  while (threads < half && threads < 1024) threads <<= 1;
  if (half > threads) return -1;
  k_qwen4moe_interleaved_mrope_f32<<<n_heads, threads, 0, g_stream>>>(
      heads, n_heads, head_dim, rotary_dim, theta, pos_t, pos_h, pos_w, sec_h, sec_w);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_qsa_indexer_score_f32(
    const float *idx_q, const float *pool_k, float *scores,
    int n_heads, int n_pools, int head_dim, float scale) {
  if (!idx_q || !pool_k || !scores || n_heads <= 0 || n_pools <= 0 || head_dim <= 0) return -1;
  const int blocks = (n_pools + 255) / 256;
  k_qwen4moe_qsa_indexer_score_f32<<<blocks, 256, 0, g_stream>>>(
      idx_q, pool_k, scores, n_heads, n_pools, head_dim, scale);
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_silu_scale_slice_f32(const float *src, float *dst, int n, float scale) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (i >= n) return;
  dst[i] = qwen4moe_silu(src[i] * scale);
}

__global__ void k_qwen4moe_axpy_f32(float *dst, const float *src, float alpha, int n, int zero_first) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (i >= n) return;
  if (zero_first) {
    dst[i] = alpha * src[i];
  } else {
    dst[i] += alpha * src[i];
  }
}

__global__ void k_qwen4moe_shared_gate_add_f32(
    float *moe_out, const float *sh_out, const float *sh_gate_inp, const float *x, int hidden) {
  const int tid = (int)threadIdx.x;
  float local_dot = 0.0f;
  if (sh_gate_inp && x) {
    for (int i = tid; i < hidden; i += blockDim.x) {
      local_dot += sh_gate_inp[i] * x[i];
    }
  }
  __shared__ float smem[256];
  smem[tid] = local_dot;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) smem[tid] += smem[tid + off];
    __syncthreads();
  }
  const float scale = (sh_gate_inp && x) ? qwen4moe_sigmoid(smem[0]) : 1.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    moe_out[i] += scale * sh_out[i];
  }
}

__global__ void k_qwen4moe_gdn_conv_f32(
    const float *mixed, const float *conv_w, float *conv_ring, float *conv_out,
    int conv_dim, int conv_k, int ring_len) {
  const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (c >= conv_dim) return;
  const float *cw = conv_w + (size_t)c * conv_k;
  const int hist_needed = conv_k - 1;
  float acc = 0.0f;
  for (int j = 0; j < hist_needed; ++j) {
    const int hist_pos = ring_len - hist_needed + j;
    if (hist_pos >= 0 && hist_pos < ring_len) {
      acc += cw[j] * conv_ring[(size_t)hist_pos * conv_dim + c];
    }
  }
  const float cur = mixed[c];
  acc += cw[conv_k - 1] * cur;
  conv_out[c] = qwen4moe_silu(acc);
  if (hist_needed > 0) {
    if (ring_len < hist_needed) {
      conv_ring[(size_t)ring_len * conv_dim + c] = cur;
    } else {
      for (int j = 0; j < hist_needed - 1; ++j) {
        conv_ring[(size_t)j * conv_dim + c] = conv_ring[(size_t)(j + 1) * conv_dim + c];
      }
      conv_ring[(size_t)(hist_needed - 1) * conv_dim + c] = cur;
    }
  }
}

__global__ void k_qwen4moe_gdn_delta_f32(
    const float *conv_out, const float *z_in, const float *ba,
    const float *a_log, const float *dt_bias, const float *norm_w,
    float *rec_state, float *core_out,
    int n_k_heads, int n_v_heads, int k_dim, int v_dim, float eps, int tiled_v_heads) {
  const int h = (int)blockIdx.x;
  if (h >= n_v_heads) return;
  const int d = (int)threadIdx.x;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int total_k = n_k_heads * k_dim;
  const float *q_src = conv_out + (size_t)kh * k_dim;
  const float *k_src = conv_out + (size_t)total_k + (size_t)kh * k_dim;
  const float *v_src = conv_out + (size_t)(2 * total_k) + (size_t)h * v_dim;
  const float *z_src = z_in + (size_t)h * v_dim;

  __shared__ float sq[256];
  __shared__ float sk[256];
  __shared__ float sred[256];

  float qv = (d < k_dim) ? q_src[d] : 0.0f;
  float kv = (d < k_dim) ? k_src[d] : 0.0f;
  sred[d] = qv * qv;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (d < off) sred[d] += sred[d + off];
    __syncthreads();
  }
  const float q_inv = rsqrtf(sred[0] + eps) * rsqrtf((float)k_dim);
  if (d < k_dim) sq[d] = qv * q_inv;
  __syncthreads();

  sred[d] = kv * kv;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (d < off) sred[d] += sred[d + off];
    __syncthreads();
  }
  const float k_inv = rsqrtf(sred[0] + eps);
  if (d < k_dim) sk[d] = kv * k_inv;
  __syncthreads();

  const float beta = qwen4moe_sigmoid(ba[h]);
  const float aa = expf(a_log[h]);
  const float ax = ba[n_v_heads + h] + dt_bias[h];
  const float dt = (ax > 20.0f) ? ax : log1pf(expf(ax));
  const float decay = expf(-aa * dt);

  float out_d = 0.0f;
  if (d < v_dim) {
    float *S = rec_state + (size_t)h * (size_t)k_dim * (size_t)v_dim;
    float readout = 0.0f;
    if (k_dim <= 128) {
      float s_reg[128];
      float kvmem = 0.0f;
      for (int i = 0; i < k_dim; ++i) {
        const float sd = S[(size_t)i * v_dim + d] * decay;
        s_reg[i] = sd;
        kvmem += sd * sk[i];
      }
      const float delta = (v_src[d] - kvmem) * beta;
      for (int i = 0; i < k_dim; ++i) {
        const float sn = s_reg[i] + sk[i] * delta;
        S[(size_t)i * v_dim + d] = sn;
        readout += sn * sq[i];
      }
    } else {
      float kvmem = 0.0f;
      for (int i = 0; i < k_dim; ++i) {
        const size_t idx = (size_t)i * v_dim + d;
        const float sd = S[idx] * decay;
        S[idx] = sd;
        kvmem += sd * sk[i];
      }
      const float delta = (v_src[d] - kvmem) * beta;
      for (int i = 0; i < k_dim; ++i) {
        const size_t idx = (size_t)i * v_dim + d;
        const float sn = S[idx] + sk[i] * delta;
        S[idx] = sn;
        readout += sn * sq[i];
      }
    }
    out_d = readout;
  }
  sred[d] = (d < v_dim) ? (out_d * out_d) : 0.0f;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (d < off) sred[d] += sred[d + off];
    __syncthreads();
  }
  if (d < v_dim) {
    const float inv = rsqrtf(sred[0] / (float)v_dim + eps);
    core_out[(size_t)h * v_dim + d] = norm_w[d] * (out_d * inv) * qwen4moe_sigmoid(z_src[d]);
  }
}

__global__ void k_qwen4moe_qsa_prep_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf, float *gate_buf, float *k_cache, float *v_cache,
    int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos_t, int pos_h, int pos_w, int sec_h, int sec_w,
    int cur_pos, float eps, int gain1p, int output_gate,
    const int *d_step_params = nullptr) {
  if (d_step_params) {
    cur_pos = d_step_params[0];
    pos_t = d_step_params[1];
    pos_h = d_step_params[2];
    pos_w = d_step_params[3];
  }
  const int b = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  if (b < n_heads) {
    const float *src = q_raw + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && tid < head_dim) {
      gate_buf[(size_t)b * head_dim + tid] = src[head_dim + tid];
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
      int pos = pos_t;
      if (tid % 3 == 1 && (tid / 3) < sec_h) pos = pos_h;
      else if (tid % 3 == 2 && (tid / 3) < sec_w) pos = pos_w;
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
      q_buf[(size_t)b * head_dim + tid] = sh[tid];
    }
    return;
  }
  const int kvh = b - n_heads;
  if (kvh >= n_kv_heads) return;
  const int kv_dim = n_kv_heads * head_dim;
  const float *ks = k_in + (size_t)kvh * head_dim;
  const float *vs = v_in + (size_t)kvh * head_dim;
  if (tid < head_dim) {
    v_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = vs[tid];
  }
  float v = (tid < head_dim) ? ks[tid] : 0.0f;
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
    int pos = pos_t;
    if (tid % 3 == 1 && (tid / 3) < sec_h) pos = pos_h;
    else if (tid % 3 == 2 && (tid / 3) < sec_w) pos = pos_w;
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

__global__ void k_qwen4moe_qsa_attend_f32(
    const float *q_buf, const float *gate_buf, const float *k_cache, const float *v_cache,
    float *attn_out, int n_heads, int n_kv_heads, int head_dim, int cur_pos, int output_gate,
    const int *d_step_params = nullptr) {
  if (d_step_params) cur_pos = d_step_params[0];
  const int h = (int)blockIdx.x;
  if (h >= n_heads) return;
  const int d = (int)threadIdx.x;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * head_dim;
  const float scale = rsqrtf((float)head_dim);
  const float qd = (d < head_dim) ? q_buf[(size_t)h * head_dim + d] : 0.0f;

  __shared__ float sred[256];
  float max_s = -1e30f;
  float denom = 0.0f;
  float acc = 0.0f;

  for (int t = 0; t <= cur_pos; ++t) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * head_dim;
    const float kd = (d < head_dim) ? k_cache[kv_off + d] : 0.0f;
    sred[d] = qd * kd;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
      if (d < off) sred[d] += sred[d + off];
      __syncthreads();
    }
    const float s = sred[0] * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
    if (d < head_dim) {
      acc = acc * corr + w * v_cache[kv_off + d];
    }
    max_s = new_max;
    __syncthreads();
  }
  if (d < head_dim) {
    float out_v = acc / denom;
    if (output_gate && gate_buf) {
      out_v *= qwen4moe_sigmoid(gate_buf[(size_t)h * head_dim + d]);
    }
    attn_out[(size_t)h * head_dim + d] = out_v;
  }
}

extern "C" int fcuda_qwen4moe_silu_scale_slice_f32(const float *src, float *dst, int n, float scale) {
  if (!src || !dst || n <= 0) return -1;
  const int blocks = (n + 255) / 256;
  k_qwen4moe_silu_scale_slice_f32<<<blocks, 256, 0, g_stream>>>(src, dst, n, scale);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_mhc_inject_offset_f32(
    float *streams, const float *down_inject, int inject_off, const float *block_out,
    int hc_count, int hidden) {
  if (!streams || !down_inject || !block_out || hc_count <= 0 || hidden <= 0 || inject_off < 0) return -1;
  const int blocks = (hidden + 255) / 256;
  k_qwen4moe_mhc_inject_f32<<<blocks, 256, 0, g_stream>>>(streams, down_inject + inject_off, block_out, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_axpy_f32(float *dst, const float *src, float alpha, int n, int zero_first) {
  if (!dst || !src || n <= 0) return -1;
  const int blocks = (n + 255) / 256;
  k_qwen4moe_axpy_f32<<<blocks, 256, 0, g_stream>>>(dst, src, alpha, n, zero_first);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_shared_gate_add_f32(
    float *moe_out, const float *sh_out, const float *sh_gate_inp, const float *x, int hidden) {
  if (!moe_out || !sh_out || hidden <= 0) return -1;
  k_qwen4moe_shared_gate_add_f32<<<1, 256, 0, g_stream>>>(moe_out, sh_out, sh_gate_inp, x, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_gdn_step_f32(
    const float *qkvz, const float *ba, const float *conv_w,
    const float *a_log, const float *dt_bias, const float *norm_w,
    float *conv_ring, float *conv_out, float *rec_state, float *core_out,
    int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads) {
  if (!qkvz || !ba || !conv_w || !a_log || !dt_bias || !norm_w || !conv_ring || !conv_out || !rec_state || !core_out) return -1;
  if (n_k_heads <= 0 || n_v_heads <= 0 || k_dim <= 0 || v_dim <= 0 || k_dim > 256 || v_dim > 256 || conv_k <= 0) return -1;
  const int conv_dim = 2 * n_k_heads * k_dim + n_v_heads * v_dim;
  const int conv_blocks = (conv_dim + 255) / 256;
  k_qwen4moe_gdn_conv_f32<<<conv_blocks, 256, 0, g_stream>>>(qkvz, conv_w, conv_ring, conv_out, conv_dim, conv_k, ring_len);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  int threads = 32;
  const int max_d = (k_dim > v_dim) ? k_dim : v_dim;
  while (threads < max_d && threads < 256) threads <<= 1;
  k_qwen4moe_gdn_delta_f32<<<n_v_heads, threads, 0, g_stream>>>(
      conv_out, qkvz + conv_dim, ba, a_log, dt_bias, norm_w, rec_state, core_out,
      n_k_heads, n_v_heads, k_dim, v_dim, eps, tiled_v_heads);
  return (int)cudaGetLastError();
}


__global__ void k_qwen4moe_qsa_attend_fast256_f32(
    const float *__restrict__ q_buf, const float *__restrict__ gate_buf,
    const float *__restrict__ k_cache, const float *__restrict__ v_cache,
    float *__restrict__ attn_out, int n_heads, int n_kv_heads, int cur_pos, int output_gate,
    const int *d_step_params = nullptr) {
  if (d_step_params) cur_pos = d_step_params[0];
  const int h = (int)blockIdx.x;
  if (h >= n_heads) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;

  const float *qh = q_buf + (size_t)h * 256;
  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q_reg[j] = qh[lane + j * 32];
  }

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int t = warp; t <= cur_pos; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256;
    const float *kp = k_cache + kv_off;
    const float *vp = v_cache + kv_off;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dot += q_reg[j] * kp[lane + j * 32];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffff, dot, off);
    }
    const float s = dot * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = acc[j] * corr + w * vp[lane + j * 32];
    }
    max_s = new_max;
  }

  __shared__ float s_max[8];
  __shared__ float s_den[8];
  __shared__ float s_acc[8][256];
  if (lane == 0) {
    s_max[warp] = max_s;
    s_den[warp] = denom;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s_acc[warp][lane + j * 32] = acc[j];
  }
  __syncthreads();

  float g_max = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
  }
  float g_den = 0.0f;
  float g_acc = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) {
      float c = expf(s_max[w] - g_max);
      g_den += s_den[w] * c;
      g_acc += s_acc[w][tid] * c;
    }
  }
  float out_v = g_acc / g_den;
  if (output_gate && gate_buf) {
    out_v *= qwen4moe_sigmoid(gate_buf[(size_t)h * 256 + tid]);
  }
  attn_out[(size_t)h * 256 + tid] = out_v;
}

template <int KV_MODE>
static __device__ __forceinline__ uint16_t qwen4_f32_to_kv16(float v) {
  if constexpr (KV_MODE == 1) {
    return __half_as_ushort(__float2half_rn(v));
  } else {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
  }
}

template <int KV_MODE>
static __device__ __forceinline__ float qwen4_kv16_to_f32(uint16_t h) {
  if constexpr (KV_MODE == 1) {
    return __half2float(__ushort_as_half(h));
  } else {
    return __uint_as_float((uint32_t)h << 16);
  }
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_prep_half(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf, float *gate_buf, uint16_t *k_cache, uint16_t *v_cache,
    int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos_t, int pos_h, int pos_w, int sec_h, int sec_w,
    int cur_pos, float eps, int gain1p, int output_gate,
    const int *d_step_params = nullptr) {
  if (d_step_params) {
    cur_pos = d_step_params[0];
    pos_t = d_step_params[1];
    pos_h = d_step_params[2];
    pos_w = d_step_params[3];
  }
  const int b = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  if (b < n_heads) {
    const float *src = q_raw + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && tid < head_dim) {
      gate_buf[(size_t)b * head_dim + tid] = src[head_dim + tid];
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
      int pos = pos_t;
      if (tid % 3 == 1 && (tid / 3) < sec_h) pos = pos_h;
      else if (tid % 3 == 2 && (tid / 3) < sec_w) pos = pos_w;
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
      q_buf[(size_t)b * head_dim + tid] = sh[tid];
    }
    return;
  }
  const int kvh = b - n_heads;
  if (kvh >= n_kv_heads) return;
  const int kv_dim = n_kv_heads * head_dim;
  const float *ks = k_in + (size_t)kvh * head_dim;
  const float *vs = v_in + (size_t)kvh * head_dim;
  if (tid < head_dim) {
    v_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = qwen4_f32_to_kv16<KV_MODE>(vs[tid]);
  }
  float v = (tid < head_dim) ? ks[tid] : 0.0f;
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
    int pos = pos_t;
    if (tid % 3 == 1 && (tid / 3) < sec_h) pos = pos_h;
    else if (tid % 3 == 2 && (tid / 3) < sec_w) pos = pos_w;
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
__global__ void k_qwen4moe_qsa_attend_half(
    const float *q_buf, const float *gate_buf, const uint16_t *k_cache, const uint16_t *v_cache,
    float *attn_out, int n_heads, int n_kv_heads, int head_dim, int cur_pos, int output_gate,
    const int *d_step_params = nullptr) {
  if (d_step_params) cur_pos = d_step_params[0];
  const int h = (int)blockIdx.x;
  if (h >= n_heads) return;
  const int d = (int)threadIdx.x;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * head_dim;
  const float scale = rsqrtf((float)head_dim);
  const float qd = (d < head_dim) ? q_buf[(size_t)h * head_dim + d] : 0.0f;

  __shared__ float sred[256];
  float max_s = -1e30f;
  float denom = 0.0f;
  float acc = 0.0f;

  for (int t = 0; t <= cur_pos; ++t) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * head_dim;
    const float kd = (d < head_dim) ? qwen4_kv16_to_f32<KV_MODE>(k_cache[kv_off + d]) : 0.0f;
    sred[d] = qd * kd;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
      if (d < off) sred[d] += sred[d + off];
      __syncthreads();
    }
    const float s = sred[0] * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
    if (d < head_dim) {
      acc = acc * corr + w * qwen4_kv16_to_f32<KV_MODE>(v_cache[kv_off + d]);
    }
    max_s = new_max;
    __syncthreads();
  }
  if (d < head_dim) {
    float out_v = acc / denom;
    if (output_gate && gate_buf) {
      out_v *= qwen4moe_sigmoid(gate_buf[(size_t)h * head_dim + d]);
    }
    attn_out[(size_t)h * head_dim + d] = out_v;
  }
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_attend_fast256_half(
    const float *__restrict__ q_buf, const float *__restrict__ gate_buf,
    const uint16_t *__restrict__ k_cache, const uint16_t *__restrict__ v_cache,
    float *__restrict__ attn_out, int n_heads, int n_kv_heads, int cur_pos, int output_gate,
    const int *d_step_params = nullptr) {
  if (d_step_params) cur_pos = d_step_params[0];
  const int h = (int)blockIdx.x;
  if (h >= n_heads) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;

  const float *qh = q_buf + (size_t)h * 256;
  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = qh[lane + j * 32];

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int t = warp; t <= cur_pos; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256;
    const uint16_t *kp = k_cache + kv_off;
    const uint16_t *vp = v_cache + kv_off;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dot += q_reg[j] * qwen4_kv16_to_f32<KV_MODE>(__ldg(&kp[lane + j * 32]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffff, dot, off);
    }
    const float s = dot * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = acc[j] * corr + w * qwen4_kv16_to_f32<KV_MODE>(__ldg(&vp[lane + j * 32]));
    }
    max_s = new_max;
  }

  __shared__ float s_max[8];
  __shared__ float s_den[8];
  __shared__ float s_acc[8][256];
  if (lane == 0) {
    s_max[warp] = max_s;
    s_den[warp] = denom;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s_acc[warp][lane + j * 32] = acc[j];
  }
  __syncthreads();

  float g_max = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
  }
  float g_den = 0.0f;
  float g_acc = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) {
      float c = expf(s_max[w] - g_max);
      g_den += s_den[w] * c;
      g_acc += s_acc[w][tid] * c;
    }
  }
  float out_v = g_acc / g_den;
  if (output_gate && gate_buf) {
    out_v *= qwen4moe_sigmoid(gate_buf[(size_t)h * 256 + tid]);
  }
  attn_out[(size_t)h * 256 + tid] = out_v;
}

static constexpr int kQwen4QSADecMaxSplits = 64;
static constexpr int kQwen4QSADecPtrRing = 64;
static float *g_qwen4_qsa_dec_split_ml = nullptr;
static float *g_qwen4_qsa_dec_split_o = nullptr;
static size_t g_qwen4_qsa_dec_split_cap_bh = 0;
static const void **g_qwen4_qsa_dec_k_ptrs = nullptr;
static const void **g_qwen4_qsa_dec_v_ptrs = nullptr;
static int *g_qwen4_qsa_dec_cur_pos = nullptr;
static int g_qwen4_qsa_dec_ptr_idx = 0;

static int qwen4_qsa_dec_ensure_split_scratch(int batch, int n_heads) {
  if (batch <= 0 || n_heads <= 0) return -1;
  const size_t need_bh = (size_t)batch * (size_t)n_heads;
  if (g_qwen4_qsa_dec_split_ml && g_qwen4_qsa_dec_split_o &&
      g_qwen4_qsa_dec_k_ptrs && g_qwen4_qsa_dec_v_ptrs && g_qwen4_qsa_dec_cur_pos &&
      need_bh <= g_qwen4_qsa_dec_split_cap_bh) {
    return 0;
  }
  if (g_q4_graph.capturing) return -2;
  const size_t alloc_bh = need_bh > 64 ? need_bh : 64;
  const size_t ml_bytes = alloc_bh * (size_t)kQwen4QSADecMaxSplits * 2 * sizeof(float);
  const size_t o_bytes = alloc_bh * (size_t)kQwen4QSADecMaxSplits * 256 * sizeof(float);
  if (g_qwen4_qsa_dec_split_ml) {
    trantor_alloc_untrack(g_qwen4_qsa_dec_split_ml);
    cudaFree(g_qwen4_qsa_dec_split_ml);
    g_qwen4_qsa_dec_split_ml = nullptr;
  }
  if (g_qwen4_qsa_dec_split_o) {
    trantor_alloc_untrack(g_qwen4_qsa_dec_split_o);
    cudaFree(g_qwen4_qsa_dec_split_o);
    g_qwen4_qsa_dec_split_o = nullptr;
  }
  g_qwen4_qsa_dec_split_cap_bh = 0;
  if (fcuda_alloc_status(cudaMalloc((void **)&g_qwen4_qsa_dec_split_ml, ml_bytes)) != cudaSuccess || !g_qwen4_qsa_dec_split_ml) {
    return FCUDA_SCRATCH_ALLOC_FAILED;
  }
  trantor_alloc_track(g_qwen4_qsa_dec_split_ml, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-qsa-dec-split-ml"), ml_bytes);
  if (fcuda_alloc_status(cudaMalloc((void **)&g_qwen4_qsa_dec_split_o, o_bytes)) != cudaSuccess || !g_qwen4_qsa_dec_split_o) {
    return FCUDA_SCRATCH_ALLOC_FAILED;
  }
  trantor_alloc_track(g_qwen4_qsa_dec_split_o, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-qsa-dec-split-o"), o_bytes);
  if (!g_qwen4_qsa_dec_k_ptrs) {
    const size_t ptr_bytes = (size_t)kQwen4QSADecPtrRing * sizeof(const void *);
    if (fcuda_alloc_status(cudaMalloc((void **)&g_qwen4_qsa_dec_k_ptrs, ptr_bytes)) != cudaSuccess || !g_qwen4_qsa_dec_k_ptrs) {
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_qwen4_qsa_dec_k_ptrs, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-qsa-dec-kptrs"), ptr_bytes);
  }
  if (!g_qwen4_qsa_dec_v_ptrs) {
    const size_t ptr_bytes = (size_t)kQwen4QSADecPtrRing * sizeof(const void *);
    if (fcuda_alloc_status(cudaMalloc((void **)&g_qwen4_qsa_dec_v_ptrs, ptr_bytes)) != cudaSuccess || !g_qwen4_qsa_dec_v_ptrs) {
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_qwen4_qsa_dec_v_ptrs, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-qsa-dec-vptrs"), ptr_bytes);
  }
  if (!g_qwen4_qsa_dec_cur_pos) {
    const size_t cp_bytes = (size_t)kQwen4QSADecPtrRing * sizeof(int);
    if (fcuda_alloc_status(cudaMalloc((void **)&g_qwen4_qsa_dec_cur_pos, cp_bytes)) != cudaSuccess || !g_qwen4_qsa_dec_cur_pos) {
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_qwen4_qsa_dec_cur_pos, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-qsa-dec-curpos"), cp_bytes);
  }
  g_qwen4_qsa_dec_split_cap_bh = alloc_bh;
  return 0;
}

static inline int qwen4_qsa_dec_num_splits(int n_heads, int cur_pos) {
  if (cur_pos < 1024 || n_heads <= 0) return 1;
  const int n_kv = cur_pos + 1;
  const int max_by_kv = n_kv / 256;
  if (max_by_kv < 2) return 1;
  int target = (256 + n_heads - 1) / n_heads;
  if (n_kv >= 8192) {
    const int high_target = (512 + n_heads - 1) / n_heads;
    if (high_target > target) target = high_target;
  }
  if (n_kv >= 32768) {
    const int ultra_target = (1024 + n_heads - 1) / n_heads;
    if (ultra_target > target) target = ultra_target;
  }
  int s = target < max_by_kv ? target : max_by_kv;
  if (s > kQwen4QSADecMaxSplits) s = kQwen4QSADecMaxSplits;
  if (s < 2) s = 1;
  return s;
}

__global__ void k_qwen4moe_qsa_splitk_merge(
    const float *__restrict__ split_m_l, const float *__restrict__ split_o,
    const float *__restrict__ gate_buf, float *__restrict__ attn_out,
    int n_heads, int num_splits, int output_gate) {
  const int h = (int)blockIdx.x;
  const int b = (int)blockIdx.y;
  if (h >= n_heads) return;
  const int tid = (int)threadIdx.x;
  const size_t bh = (size_t)b * n_heads + h;
  __shared__ float s_m[kQwen4QSADecMaxSplits];
  __shared__ float s_l[kQwen4QSADecMaxSplits];
  if (tid < num_splits) {
    const size_t ml_off = (bh * (size_t)num_splits + tid) * 2;
    s_m[tid] = split_m_l[ml_off];
    s_l[tid] = split_m_l[ml_off + 1];
  }
  __syncthreads();

  float g_max = -1e30f;
  for (int s = 0; s < num_splits; ++s) {
    if (s_l[s] > 0.0f) g_max = fmaxf(g_max, s_m[s]);
  }
  float g_den = 0.0f;
  float g_acc = 0.0f;
  const size_t o_base = bh * (size_t)num_splits * 256 + tid;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = s_l[s];
    if (ls > 0.0f) {
      const float c = expf(s_m[s] - g_max);
      g_den += ls * c;
      g_acc += split_o[o_base + (size_t)s * 256] * c;
    }
  }
  float out_v = (g_den > 0.0f) ? (g_acc / g_den) : 0.0f;
  if (output_gate && gate_buf) {
    out_v *= qwen4moe_sigmoid(gate_buf[bh * 256 + tid]);
  }
  attn_out[bh * 256 + tid] = out_v;
}

__global__ void k_qwen4moe_qsa_attend_fast256_split_f32(
    const float *__restrict__ q_buf, const float *__restrict__ k_cache, const float *__restrict__ v_cache,
    float *__restrict__ split_m_l, float *__restrict__ split_o,
    int n_heads, int n_kv_heads, int cur_pos, int num_splits,
    const int *d_step_params = nullptr) {
  if (d_step_params) cur_pos = d_step_params[0];
  const int h = (int)blockIdx.x;
  const int sp = (int)blockIdx.z;
  if (h >= n_heads || sp >= num_splits) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_kv = cur_pos + 1;
  const int chunk = (total_kv + num_splits - 1) / num_splits;
  const int t_start = sp * chunk;
  const int t_end = (t_start + chunk < total_kv) ? (t_start + chunk) : total_kv;
  const size_t split_idx = (size_t)h * num_splits + sp;
  if (t_start >= t_end) {
    if (tid == 0) {
      split_m_l[split_idx * 2] = -1e30f;
      split_m_l[split_idx * 2 + 1] = 0.0f;
    }
    split_o[split_idx * 256 + tid] = 0.0f;
    return;
  }
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;

  const float *qh = q_buf + (size_t)h * 256;
  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = qh[lane + j * 32];

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int t = t_start + warp; t < t_end; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256;
    const float *kp = k_cache + kv_off;
    const float *vp = v_cache + kv_off;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot += q_reg[j] * __ldg(&kp[lane + j * 32]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
    const float s = dot * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = acc[j] * corr + w * __ldg(&vp[lane + j * 32]);
    max_s = new_max;
  }

  __shared__ float s_max[8];
  __shared__ float s_den[8];
  __shared__ float s_acc[8][256];
  if (lane == 0) {
    s_max[warp] = max_s;
    s_den[warp] = denom;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) s_acc[warp][lane + j * 32] = acc[j];
  __syncthreads();

  float g_max = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
  }
  float g_den = 0.0f;
  float g_acc = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) {
      const float c = expf(s_max[w] - g_max);
      g_den += s_den[w] * c;
      g_acc += s_acc[w][tid] * c;
    }
  }
  if (tid == 0) {
    split_m_l[split_idx * 2] = g_max;
    split_m_l[split_idx * 2 + 1] = g_den;
  }
  split_o[split_idx * 256 + tid] = g_acc;
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_attend_fast256_split_half(
    const float *__restrict__ q_buf, const uint16_t *__restrict__ k_cache, const uint16_t *__restrict__ v_cache,
    float *__restrict__ split_m_l, float *__restrict__ split_o,
    int n_heads, int n_kv_heads, int cur_pos, int num_splits,
    const int *d_step_params = nullptr) {
  if (d_step_params) cur_pos = d_step_params[0];
  const int h = (int)blockIdx.x;
  const int sp = (int)blockIdx.z;
  if (h >= n_heads || sp >= num_splits) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_kv = cur_pos + 1;
  const int chunk = (total_kv + num_splits - 1) / num_splits;
  const int t_start = sp * chunk;
  const int t_end = (t_start + chunk < total_kv) ? (t_start + chunk) : total_kv;
  const size_t split_idx = (size_t)h * num_splits + sp;
  if (t_start >= t_end) {
    if (tid == 0) {
      split_m_l[split_idx * 2] = -1e30f;
      split_m_l[split_idx * 2 + 1] = 0.0f;
    }
    split_o[split_idx * 256 + tid] = 0.0f;
    return;
  }
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;

  const float *qh = q_buf + (size_t)h * 256;
  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = qh[lane + j * 32];

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int t = t_start + warp; t < t_end; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256;
    const uint16_t *kp = k_cache + kv_off;
    const uint16_t *vp = v_cache + kv_off;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dot += q_reg[j] * qwen4_kv16_to_f32<KV_MODE>(__ldg(&kp[lane + j * 32]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
    const float s = dot * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = acc[j] * corr + w * qwen4_kv16_to_f32<KV_MODE>(__ldg(&vp[lane + j * 32]));
    }
    max_s = new_max;
  }

  __shared__ float s_max[8];
  __shared__ float s_den[8];
  __shared__ float s_acc[8][256];
  if (lane == 0) {
    s_max[warp] = max_s;
    s_den[warp] = denom;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) s_acc[warp][lane + j * 32] = acc[j];
  __syncthreads();

  float g_max = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
  }
  float g_den = 0.0f;
  float g_acc = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) {
      const float c = expf(s_max[w] - g_max);
      g_den += s_den[w] * c;
      g_acc += s_acc[w][tid] * c;
    }
  }
  if (tid == 0) {
    split_m_l[split_idx * 2] = g_max;
    split_m_l[split_idx * 2 + 1] = g_den;
  }
  split_o[split_idx * 256 + tid] = g_acc;
}

static const void *g_qwen4_qsa_dec_h_k_ptrs[kQwen4QSADecPtrRing] = {};
static const void *g_qwen4_qsa_dec_h_v_ptrs[kQwen4QSADecPtrRing] = {};

static inline int qwen4_qsa_dec_try_slot13_single(
    const float *q_buf, const float *gate_buf, const void *k_cache, const void *v_cache,
    int n_heads, int n_kv_heads, int kv_mode, int cur_pos, int num_splits, const int *sp) {
#ifdef FCUDA_HR_ARGPACK_QWEN4_QSA_DECODE_ATTEND
  if (!fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_QSA_DECODE_ATTEND)) return 0;
  if (!g_qwen4_qsa_dec_k_ptrs || !g_qwen4_qsa_dec_v_ptrs || !g_qwen4_qsa_dec_cur_pos) return 0;
  const int ridx = (g_qwen4_qsa_dec_ptr_idx++) & (kQwen4QSADecPtrRing - 1);
  g_qwen4_qsa_dec_h_k_ptrs[ridx] = k_cache;
  g_qwen4_qsa_dec_h_v_ptrs[ridx] = v_cache;
  if (cudaMemcpyAsync(g_qwen4_qsa_dec_k_ptrs + ridx, &g_qwen4_qsa_dec_h_k_ptrs[ridx], sizeof(const void *), cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return 0;
  if (cudaMemcpyAsync(g_qwen4_qsa_dec_v_ptrs + ridx, &g_qwen4_qsa_dec_h_v_ptrs[ridx], sizeof(const void *), cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return 0;
  const int *cp_dev = sp;
  if (!cp_dev) {
    if (cudaMemcpyAsync(g_qwen4_qsa_dec_cur_pos + ridx, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return 0;
    cp_dev = g_qwen4_qsa_dec_cur_pos + ridx;
  }
  FakSlotArgPack pack{};
  pack.a0 = (uint64_t)(uintptr_t)q_buf;
  pack.a1 = (uint64_t)(uintptr_t)gate_buf;
  pack.a2 = (uint64_t)(uintptr_t)(g_qwen4_qsa_dec_k_ptrs + ridx);
  pack.a3 = (uint64_t)(uintptr_t)(g_qwen4_qsa_dec_v_ptrs + ridx);
  pack.a4 = (uint64_t)(uintptr_t)cp_dev;
  pack.a5 = (uint64_t)(uintptr_t)g_qwen4_qsa_dec_split_ml;
  pack.a6 = (uint64_t)(uintptr_t)g_qwen4_qsa_dec_split_o;
  pack.a7 = ((uint32_t)(1u & 0xFFu) << 24) |
            ((uint32_t)(n_heads & 0xFF) << 16) |
            ((uint32_t)(n_kv_heads & 0x3F) << 10) |
            ((uint32_t)(kv_mode & 0x3) << 8) |
            (uint32_t)(num_splits & 0xFF);
  return fcuda_hotreload_try_argpack_slot(
      FCUDA_HR_ARGPACK_QWEN4_QSA_DECODE_ATTEND,
      (unsigned int)n_heads, 1u, (unsigned int)num_splits, 256u, &pack);
#else
  (void)q_buf; (void)gate_buf; (void)k_cache; (void)v_cache;
  (void)n_heads; (void)n_kv_heads; (void)kv_mode; (void)cur_pos; (void)num_splits; (void)sp;
  return 0;
#endif
}

extern "C" int fcuda_qwen4moe_qsa_step_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf, float *gate_buf, float *k_cache, float *v_cache, float *attn_out,
    int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos_t, int pos_h, int pos_w, int sec_h, int sec_w,
    int cur_pos, int max_pos, float eps, int gain1p, int output_gate) {
  if (!q_raw || !k_in || !v_in || !q_buf || !k_cache || !v_cache || !attn_out) return -1;
  if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || cur_pos < 0 || cur_pos >= max_pos) return -1;
  int threads = 32;
  while (threads < head_dim && threads < 256) threads <<= 1;
  const int *sp = g_q4_graph.capturing ? g_q4_graph.d_step_params : nullptr;
  const int kv_mode = (sec_h >> 16) & 3;
  const int real_sec_h = sec_h & 0xFFFF;
  if (head_dim == 256 && max_pos >= 1024 && !g_q4_graph.capturing) {
    (void)qwen4_qsa_dec_ensure_split_scratch(1, n_heads);
  }
  const int num_splits = (head_dim == 256 && g_qwen4_qsa_dec_split_ml && g_qwen4_qsa_dec_split_o &&
                          (size_t)n_heads <= g_qwen4_qsa_dec_split_cap_bh)
                             ? qwen4_qsa_dec_num_splits(n_heads, cur_pos)
                             : 1;
  if (kv_mode == 1) {
    uint16_t *kc16 = (uint16_t *)k_cache;
    uint16_t *vc16 = (uint16_t *)v_cache;
    k_qwen4moe_qsa_prep_half<1><<<n_heads + n_kv_heads, threads, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf, gate_buf, kc16, vc16,
        n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos_t, pos_h, pos_w, real_sec_h, sec_w,
        cur_pos, eps, gain1p, output_gate, sp);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (head_dim == 256 && num_splits > 1) {
      if (!qwen4_qsa_dec_try_slot13_single(q_buf, gate_buf, kc16, vc16, n_heads, n_kv_heads, 1, cur_pos, num_splits, sp)) {
        k_qwen4moe_qsa_attend_fast256_split_half<1><<<dim3(n_heads, 1, num_splits), 256, 0, g_stream>>>(
            q_buf, kc16, vc16, g_qwen4_qsa_dec_split_ml, g_qwen4_qsa_dec_split_o,
            n_heads, n_kv_heads, cur_pos, num_splits, sp);
      }
      err = cudaGetLastError();
      if (err != cudaSuccess) return (int)err;
      k_qwen4moe_qsa_splitk_merge<<<dim3(n_heads, 1), 256, 0, g_stream>>>(
          g_qwen4_qsa_dec_split_ml, g_qwen4_qsa_dec_split_o, gate_buf, attn_out, n_heads, num_splits, output_gate);
    } else if (head_dim == 256) {
      k_qwen4moe_qsa_attend_fast256_half<1><<<n_heads, 256, 0, g_stream>>>(
          q_buf, gate_buf, kc16, vc16, attn_out, n_heads, n_kv_heads, cur_pos, output_gate, sp);
    } else {
      k_qwen4moe_qsa_attend_half<1><<<n_heads, threads, 0, g_stream>>>(
          q_buf, gate_buf, kc16, vc16, attn_out, n_heads, n_kv_heads, head_dim, cur_pos, output_gate, sp);
    }
    return (int)cudaGetLastError();
  }
  if (kv_mode == 2) {
    uint16_t *kc16 = (uint16_t *)k_cache;
    uint16_t *vc16 = (uint16_t *)v_cache;
    k_qwen4moe_qsa_prep_half<2><<<n_heads + n_kv_heads, threads, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf, gate_buf, kc16, vc16,
        n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos_t, pos_h, pos_w, real_sec_h, sec_w,
        cur_pos, eps, gain1p, output_gate, sp);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (head_dim == 256 && num_splits > 1) {
      if (!qwen4_qsa_dec_try_slot13_single(q_buf, gate_buf, kc16, vc16, n_heads, n_kv_heads, 2, cur_pos, num_splits, sp)) {
        k_qwen4moe_qsa_attend_fast256_split_half<2><<<dim3(n_heads, 1, num_splits), 256, 0, g_stream>>>(
            q_buf, kc16, vc16, g_qwen4_qsa_dec_split_ml, g_qwen4_qsa_dec_split_o,
            n_heads, n_kv_heads, cur_pos, num_splits, sp);
      }
      err = cudaGetLastError();
      if (err != cudaSuccess) return (int)err;
      k_qwen4moe_qsa_splitk_merge<<<dim3(n_heads, 1), 256, 0, g_stream>>>(
          g_qwen4_qsa_dec_split_ml, g_qwen4_qsa_dec_split_o, gate_buf, attn_out, n_heads, num_splits, output_gate);
    } else if (head_dim == 256) {
      k_qwen4moe_qsa_attend_fast256_half<2><<<n_heads, 256, 0, g_stream>>>(
          q_buf, gate_buf, kc16, vc16, attn_out, n_heads, n_kv_heads, cur_pos, output_gate, sp);
    } else {
      k_qwen4moe_qsa_attend_half<2><<<n_heads, threads, 0, g_stream>>>(
          q_buf, gate_buf, kc16, vc16, attn_out, n_heads, n_kv_heads, head_dim, cur_pos, output_gate, sp);
    }
    return (int)cudaGetLastError();
  }
  k_qwen4moe_qsa_prep_f32<<<n_heads + n_kv_heads, threads, 0, g_stream>>>(
      q_raw, k_in, v_in, q_norm_w, k_norm_w, q_buf, gate_buf, k_cache, v_cache,
      n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos_t, pos_h, pos_w, real_sec_h, sec_w,
      cur_pos, eps, gain1p, output_gate, sp);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  if (head_dim == 256 && num_splits > 1) {
    if (!qwen4_qsa_dec_try_slot13_single(q_buf, gate_buf, k_cache, v_cache, n_heads, n_kv_heads, 0, cur_pos, num_splits, sp)) {
      k_qwen4moe_qsa_attend_fast256_split_f32<<<dim3(n_heads, 1, num_splits), 256, 0, g_stream>>>(
          q_buf, k_cache, v_cache, g_qwen4_qsa_dec_split_ml, g_qwen4_qsa_dec_split_o,
          n_heads, n_kv_heads, cur_pos, num_splits, sp);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    k_qwen4moe_qsa_splitk_merge<<<dim3(n_heads, 1), 256, 0, g_stream>>>(
        g_qwen4_qsa_dec_split_ml, g_qwen4_qsa_dec_split_o, gate_buf, attn_out, n_heads, num_splits, output_gate);
  } else if (head_dim == 256) {
    k_qwen4moe_qsa_attend_fast256_f32<<<n_heads, 256, 0, g_stream>>>(
        q_buf, gate_buf, k_cache, v_cache, attn_out,
        n_heads, n_kv_heads, cur_pos, output_gate, sp);
  } else {
    k_qwen4moe_qsa_attend_f32<<<n_heads, threads, 0, g_stream>>>(
        q_buf, gate_buf, k_cache, v_cache, attn_out,
        n_heads, n_kv_heads, head_dim, cur_pos, output_gate, sp);
  }
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_weighted_reduce_f32(
    const float *parts, const float *weights, float *out, int k, int hidden) {
  const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (d >= hidden) return;
  float acc = 0.0f;
  for (int i = 0; i < k; ++i) {
    acc += weights[i] * parts[(size_t)i * hidden + d];
  }
  out[d] = acc;
}

static const uint8_t **g_qwen4moe_step_ptrs = nullptr;

static __device__ __forceinline__ float qwen4_lru_vec_dot_q4k_q8_1_128b(
    const trantor_q4k_mmvq::block_q4_K *__restrict__ bq4,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_base,
    int t8) {
  const uint4 hdr = __ldcs((const uint4 *)bq4);
  const uint4 wq = __ldcs((const uint4 *)bq4->qs + t8);
  const int c = t8 >> 1;
  const int half = t8 & 1;
  const uint32_t s_y = hdr.y;
  const uint32_t s_z = hdr.z;
  const uint32_t s_w = hdr.w;
  uint32_t sc_pair, m_pair;
  if (c == 0) {
    sc_pair = s_y & 0x3f3fu;
    m_pair = s_z & 0x3f3fu;
  } else if (c == 1) {
    sc_pair = (s_y >> 16) & 0x3f3fu;
    m_pair = (s_z >> 16) & 0x3f3fu;
  } else if (c == 2) {
    sc_pair = (s_w & 0x0f0fu) | ((s_y & 0xc0c0u) >> 2);
    m_pair = ((s_w >> 4) & 0x0f0fu) | ((s_z & 0xc0c0u) >> 2);
  } else {
    sc_pair = ((s_w >> 16) & 0x0f0fu) | (((s_y >> 16) & 0xc0c0u) >> 2);
    m_pair = ((s_w >> 20) & 0x0f0fu) | (((s_z >> 16) & 0xc0c0u) >> 2);
  }
  const int sc0 = (int)(sc_pair & 0xffu);
  const int sc1 = (int)((sc_pair >> 8) & 0xffu);
  const int m0 = (int)(m_pair & 0xffu);
  const int m1 = (int)((m_pair >> 8) & 0xffu);
  const int bq8_offset = 2 * c;
  const trantor_q4k_mmvq::block_q8_1 *bq8_0 = bq8_base + bq8_offset;
  const trantor_q4k_mmvq::block_q8_1 *bq8_1 = bq8_0 + 1;
  const int *q8_0 = (const int *)(bq8_0->qs + 16 * half);
  const int *q8_1 = (const int *)(bq8_1->qs + 16 * half);
  const int u0_0 = __ldg(&q8_0[0]);
  const int u0_1 = __ldg(&q8_0[1]);
  const int u0_2 = __ldg(&q8_0[2]);
  const int u0_3 = __ldg(&q8_0[3]);
  const int u1_0 = __ldg(&q8_1[0]);
  const int u1_1 = __ldg(&q8_1[1]);
  const int u1_2 = __ldg(&q8_1[2]);
  const int u1_3 = __ldg(&q8_1[3]);
  const int v0_0 = (int)(wq.x & 0x0F0F0F0Fu);
  const int v0_1 = (int)(wq.y & 0x0F0F0F0Fu);
  const int v0_2 = (int)(wq.z & 0x0F0F0F0Fu);
  const int v0_3 = (int)(wq.w & 0x0F0F0F0Fu);
  const int v1_0 = (int)((wq.x >> 4) & 0x0F0F0F0Fu);
  const int v1_1 = (int)((wq.y >> 4) & 0x0F0F0F0Fu);
  const int v1_2 = (int)((wq.z >> 4) & 0x0F0F0F0Fu);
  const int v1_3 = (int)((wq.w >> 4) & 0x0F0F0F0Fu);
  const int dot1_0 = __dp4a(v0_0, u0_0, __dp4a(v0_1, u0_1, __dp4a(v0_2, u0_2, __dp4a(v0_3, u0_3, 0))));
  const int dot2_0 = __dp4a(0x01010101, u0_0, __dp4a(0x01010101, u0_1, __dp4a(0x01010101, u0_2, __dp4a(0x01010101, u0_3, 0))));
  const int dot1_1 = __dp4a(v1_0, u1_0, __dp4a(v1_1, u1_1, __dp4a(v1_2, u1_2, __dp4a(v1_3, u1_3, 0))));
  const int dot2_1 = __dp4a(0x01010101, u1_0, __dp4a(0x01010101, u1_1, __dp4a(0x01010101, u1_2, __dp4a(0x01010101, u1_3, 0))));
  const float d8_0 = __low2float(__ldg(&bq8_0->ds));
  const float d8_1 = __low2float(__ldg(&bq8_1->ds));
  const half2 dm = *(const half2 *)&hdr.x;
  const float2 dm4f = __half22float2(dm);
  const float sumf_d = d8_0 * (float)(dot1_0 * sc0) + d8_1 * (float)(dot1_1 * sc1);
  const float sumf_m = d8_0 * (float)(dot2_0 * m0) + d8_1 * (float)(dot2_1 * m1);
  return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

static __device__ __forceinline__ float qwen4_lru_eval_q4k_preloaded(
    uint4 hdr, uint4 wq, int c,
    int u0_0, int u0_1, int u0_2, int u0_3,
    int u1_0, int u1_1, int u1_2, int u1_3,
    float d8_0, float d8_1, int dot2_0, int dot2_1) {
  const uint32_t s_y = hdr.y;
  const uint32_t s_z = hdr.z;
  const uint32_t s_w = hdr.w;
  uint32_t sc_pair, m_pair;
  if (c == 0) {
    sc_pair = s_y & 0x3f3fu;
    m_pair = s_z & 0x3f3fu;
  } else if (c == 1) {
    sc_pair = (s_y >> 16) & 0x3f3fu;
    m_pair = (s_z >> 16) & 0x3f3fu;
  } else if (c == 2) {
    sc_pair = (s_w & 0x0f0fu) | ((s_y & 0xc0c0u) >> 2);
    m_pair = ((s_w >> 4) & 0x0f0fu) | ((s_z & 0xc0c0u) >> 2);
  } else {
    sc_pair = ((s_w >> 16) & 0x0f0fu) | (((s_y >> 16) & 0xc0c0u) >> 2);
    m_pair = ((s_w >> 20) & 0x0f0fu) | (((s_z >> 16) & 0xc0c0u) >> 2);
  }
  const int sc0 = (int)(sc_pair & 0xffu);
  const int sc1 = (int)((sc_pair >> 8) & 0xffu);
  const int m0 = (int)(m_pair & 0xffu);
  const int m1 = (int)((m_pair >> 8) & 0xffu);
  const int dot1_0 = __dp4a((int)(wq.x & 0x0F0F0F0Fu), u0_0,
                     __dp4a((int)(wq.y & 0x0F0F0F0Fu), u0_1,
                     __dp4a((int)(wq.z & 0x0F0F0F0Fu), u0_2,
                     __dp4a((int)(wq.w & 0x0F0F0F0Fu), u0_3, 0))));
  const int dot1_1 = __dp4a((int)((wq.x >> 4) & 0x0F0F0F0Fu), u1_0,
                     __dp4a((int)((wq.y >> 4) & 0x0F0F0F0Fu), u1_1,
                     __dp4a((int)((wq.z >> 4) & 0x0F0F0F0Fu), u1_2,
                     __dp4a((int)((wq.w >> 4) & 0x0F0F0F0Fu), u1_3, 0))));
  const half2 dm = *(const half2 *)&hdr.x;
  const float2 dm4f = __half22float2(dm);
  const float sumf_d = d8_0 * (float)(dot1_0 * sc0) + d8_1 * (float)(dot1_1 * sc1);
  const float sumf_m = d8_0 * (float)(dot2_0 * m0) + d8_1 * (float)(dot2_1 * m1);
  return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

static __device__ __forceinline__ void qwen4_lru_vec_dot_q4k_pair_q8_1_128b(
    const trantor_q4k_mmvq::block_q4_K *__restrict__ wg,
    const trantor_q4k_mmvq::block_q4_K *__restrict__ wu,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_base,
    int t8, float &tg, float &tu) {
  const uint4 hdr_g = __ldcs((const uint4 *)wg);
  const uint4 wq_g = __ldcs((const uint4 *)wg->qs + t8);
  const uint4 hdr_u = __ldcs((const uint4 *)wu);
  const uint4 wq_u = __ldcs((const uint4 *)wu->qs + t8);
  const int c = t8 >> 1;
  const int half = t8 & 1;

  const trantor_q4k_mmvq::block_q8_1 *bq8_0 = bq8_base + 2 * c;
  const trantor_q4k_mmvq::block_q8_1 *bq8_1 = bq8_0 + 1;
  const int *q8_0 = (const int *)(bq8_0->qs + 16 * half);
  const int *q8_1 = (const int *)(bq8_1->qs + 16 * half);
  const int u0_0 = __ldg(&q8_0[0]);
  const int u0_1 = __ldg(&q8_0[1]);
  const int u0_2 = __ldg(&q8_0[2]);
  const int u0_3 = __ldg(&q8_0[3]);
  const int u1_0 = __ldg(&q8_1[0]);
  const int u1_1 = __ldg(&q8_1[1]);
  const int u1_2 = __ldg(&q8_1[2]);
  const int u1_3 = __ldg(&q8_1[3]);
  const int dot2_0 = __dp4a(0x01010101, u0_0, __dp4a(0x01010101, u0_1, __dp4a(0x01010101, u0_2, __dp4a(0x01010101, u0_3, 0))));
  const int dot2_1 = __dp4a(0x01010101, u1_0, __dp4a(0x01010101, u1_1, __dp4a(0x01010101, u1_2, __dp4a(0x01010101, u1_3, 0))));
  const float d8_0 = __low2float(__ldg(&bq8_0->ds));
  const float d8_1 = __low2float(__ldg(&bq8_1->ds));

  tg += qwen4_lru_eval_q4k_preloaded(hdr_g, wq_g, c, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, d8_0, d8_1, dot2_0, dot2_1);
  tu += qwen4_lru_eval_q4k_preloaded(hdr_u, wq_u, c, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, d8_0, d8_1, dot2_0, dot2_1);
}

__launch_bounds__(128, 6)
__global__ void k_qwen4moe_ptrs_q4k_gate_up_swiglu_128b_f32(
    const uint8_t *const *__restrict__ gate_ptrs,
    const uint8_t *const *__restrict__ up_ptrs,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ out_mid,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  const int slot = (int)blockIdx.y;
  if (row >= inter) return;
  const int blocks_per_row = in_dim / QK_K;
  const block_q4_K *wg_row = (const block_q4_K *)gate_ptrs[slot] + (size_t)row * blocks_per_row;
  const block_q4_K *wu_row = (const block_q4_K *)up_ptrs[slot] + (size_t)row * blocks_per_row;
  const int t8 = lane & 7;
  const int sb0 = lane >> 3;
  float tg = 0.0f;
  float tu = 0.0f;
  for (int kbx = sb0; kbx < blocks_per_row; kbx += 4) {
    qwen4_lru_vec_dot_q4k_pair_q8_1_128b(wg_row + kbx, wu_row + kbx, y + kbx * (QK_K / QK8_1), t8, tg, tu);
  }
  tg = warp_reduce_sum<32>(tg);
  tu = warp_reduce_sum<32>(tu);
  if (lane == 0) {
    out_mid[(size_t)slot * inter + row] = qwen4moe_silu(tg) * tu;
  }
}

__launch_bounds__(256, 4)
__global__ void k_qwen4moe_ptrs_q4k_gate_up_swiglu_q8_128b_f32(
    const uint8_t *const *__restrict__ gate_ptrs,
    const uint8_t *const *__restrict__ up_ptrs,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    trantor_q4k_mmvq::block_q8_1 *__restrict__ out_q8,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int blk_idx = (int)blockIdx.x;
  const int slot = (int)blockIdx.y;
  const int row_base = blk_idx * 32;
  const int blocks_per_row = in_dim / QK_K;
  const int t8 = lane & 7;
  const int sb0 = lane >> 3;
  const block_q4_K *wg_base = (const block_q4_K *)gate_ptrs[slot];
  const block_q4_K *wu_base = (const block_q4_K *)up_ptrs[slot];
  __shared__ float s_mid[32];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int local_r = warp + r * 8;
    const int row = row_base + local_r;
    if (row < inter) {
      const block_q4_K *wg_row = wg_base + (size_t)row * blocks_per_row;
      const block_q4_K *wu_row = wu_base + (size_t)row * blocks_per_row;
      float tg = 0.0f;
      float tu = 0.0f;
      for (int kbx = sb0; kbx < blocks_per_row; kbx += 4) {
        qwen4_lru_vec_dot_q4k_pair_q8_1_128b(wg_row + kbx, wu_row + kbx, y + kbx * (QK_K / QK8_1), t8, tg, tu);
      }
      tg = warp_reduce_sum<32>(tg);
      tu = warp_reduce_sum<32>(tu);
      if (lane == 0) s_mid[local_r] = qwen4moe_silu(tg) * tu;
    } else if (lane == 0) {
      s_mid[local_r] = 0.0f;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const float xi = s_mid[lane];
    float amax = warp_reduce_max<32>(fabsf(xi));
    float sum = warp_reduce_sum<32>(xi);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)roundf(xi / d);
    const size_t ib = (size_t)slot * (size_t)(inter / QK8_1) + (size_t)blk_idx;
    out_q8[ib].qs[lane] = q;
    if (lane == 0) out_q8[ib].ds = make_half2(d, sum);
  }
}

__launch_bounds__(128, 6)
__global__ void k_qwen4moe_ptrs_q4k_down_reduce_128b_f32(
    const uint8_t *const *__restrict__ down_ptrs,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y_all,
    const float *__restrict__ weights,
    float *__restrict__ out,
    int k, int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= hidden) return;
  const int blocks_per_row = inter / QK_K;
  const int y_stride = inter / QK8_1;
  const int t8 = lane & 7;

  if (blocks_per_row == 2 && (k & 1) == 0) {
    const int half_warp = lane >> 4;
    const int sb = (lane >> 3) & 1;
    float acc = 0.0f;
    for (int slot = half_warp; slot < k; slot += 2) {
      const block_q4_K *wd_row = (const block_q4_K *)down_ptrs[slot] + (size_t)row * 2;
      const block_q8_1 *yb = y_all + (size_t)slot * y_stride + sb * (QK_K / QK8_1);
      float td = qwen4_lru_vec_dot_q4k_q8_1_128b(wd_row + sb, yb, t8);
      td = warp_reduce_sum<16>(td);
      if ((lane & 15) == 0) {
        acc = fmaf(__ldg(&weights[slot]), td, acc);
      }
    }
    const float other = __shfl_xor_sync(0xffffffff, acc, 16);
    if (lane == 0) {
      out[row] = acc + other;
    }
    return;
  }

  const int sb0 = lane >> 3;
  float acc = 0.0f;
  for (int slot = 0; slot < k; ++slot) {
    const block_q4_K *wd_row = (const block_q4_K *)down_ptrs[slot] + (size_t)row * blocks_per_row;
    const block_q8_1 *y_slot = y_all + (size_t)slot * y_stride;
    float td = 0.0f;
    for (int kbx = sb0; kbx < blocks_per_row; kbx += 4) {
      td += qwen4_lru_vec_dot_q4k_q8_1_128b(wd_row + kbx, y_slot + kbx * (QK_K / QK8_1), t8);
    }
    td = warp_reduce_sum<32>(td);
    if (lane == 0) {
      acc = fmaf(__ldg(&weights[slot]), td, acc);
    }
  }
  if (lane == 0) {
    out[row] = acc;
  }
}

__launch_bounds__(128, 4)
__global__ void k_qwen4moe_ptrs_q4k_gate_up_swiglu_f32(
    const uint8_t *const *__restrict__ gate_ptrs,
    const uint8_t *const *__restrict__ up_ptrs,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ out_mid,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  constexpr int nwarps = 4;
  constexpr int qi = dot_q4::qi;
  constexpr int vdr = dot_q4::vdr;
  constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

  const int row = (int)blockIdx.x;
  const int slot = (int)blockIdx.y;
  if (row >= inter) return;
  const void *vg = gate_ptrs[slot];
  const void *vu = up_ptrs[slot];

  const int tid = warp_size * (int)threadIdx.y + (int)threadIdx.x;
  const int blocks_per_row = in_dim / QK_K;
  float tg = 0.0f;
  float tu = 0.0f;
  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
    const int ib = row * blocks_per_row + kbx;
    tg += dot_q4::run(vg, &y[kby], ib, kqs);
    tu += dot_q4::run(vu, &y[kby], ib, kqs);
  }
  __shared__ float sg[nwarps - 1][warp_size];
  __shared__ float su[nwarps - 1][warp_size];
  if (threadIdx.y > 0) {
    sg[threadIdx.y - 1][threadIdx.x] = tg;
    su[threadIdx.y - 1][threadIdx.x] = tu;
  }
  __syncthreads();
  if (threadIdx.y > 0) return;
#pragma unroll
  for (int l = 0; l < nwarps - 1; ++l) {
    tg += sg[l][threadIdx.x];
    tu += su[l][threadIdx.x];
  }
  tg = warp_reduce_sum<warp_size>(tg);
  tu = warp_reduce_sum<warp_size>(tu);
  if (threadIdx.x == 0) {
    out_mid[(size_t)slot * inter + row] = qwen4moe_silu(tg) * tu;
  }
}


__launch_bounds__(128, 4)
__global__ void k_qwen4moe_ptrs_q4k_down_reduce_1warp_f32(
    const uint8_t *const *__restrict__ down_ptrs,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y_all,
    const float *__restrict__ weights,
    float *__restrict__ out,
    int k, int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  constexpr int qi = dot_q4::qi;
  constexpr int vdr = dot_q4::vdr;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const int row = (int)blockIdx.x * 4 + (int)threadIdx.y;
  if (row >= hidden) return;
  const int lane = (int)threadIdx.x;
  const int blocks_per_row = inter / QK_K;
  const int y_stride = inter / QK8_1;

  float acc = 0.0f;
  for (int slot = 0; slot < k; ++slot) {
    const void *vd = down_ptrs[slot];
    const block_q8_1 *y = y_all + (size_t)slot * y_stride;
    float td = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const int kqs = vdr * (lane % (qi / vdr));
      td += dot_q4::run(vd, &y[kby], row * blocks_per_row + kbx, kqs);
    }
    td = warp_reduce_sum<warp_size>(td);
    if (lane == 0) {
      acc += weights[slot] * td;
    }
  }
  if (lane == 0) {
    out[row] = acc;
  }
}

__launch_bounds__(128, 1)
__global__ void k_qwen4moe_ptrs_q4k_down_f32(
    const uint8_t *const *__restrict__ down_ptrs,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y_all,
    float *__restrict__ out_down,
    int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  constexpr int nwarps = 4;
  constexpr int qi = dot_q4::qi;
  constexpr int vdr = dot_q4::vdr;
  constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

  const int row = (int)blockIdx.x;
  const int slot = (int)blockIdx.y;
  if (row >= hidden) return;
  const void *vd = down_ptrs[slot];
  const block_q8_1 *y = y_all + (size_t)slot * (inter / QK8_1);

  const int tid = warp_size * (int)threadIdx.y + (int)threadIdx.x;
  const int blocks_per_row = inter / QK_K;
  float td = 0.0f;
  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
    td += dot_q4::run(vd, &y[kby], row * blocks_per_row + kbx, kqs);
  }
  __shared__ float sd[nwarps - 1][warp_size];
  if (threadIdx.y > 0) {
    sd[threadIdx.y - 1][threadIdx.x] = td;
  }
  __syncthreads();
  if (threadIdx.y > 0) return;
#pragma unroll
  for (int l = 0; l < nwarps - 1; ++l) {
    td += sd[l][threadIdx.x];
  }
  td = warp_reduce_sum<warp_size>(td);
  if (threadIdx.x == 0) {
    out_down[(size_t)slot * hidden + row] = td;
  }
}

extern "C" int fcuda_qwen4moe_moe_q4k_step_f32(
    const uint8_t *const *gate_ptrs, const uint8_t *const *up_ptrs, const uint8_t *const *down_ptrs,
    const float *weights, int k, const float *x, float *out,
    float *scratch_g, float *scratch_u, float *scratch_m, float *scratch_d,
    float *d_weights, int inter, int hidden) {
  if (!gate_ptrs || !up_ptrs || !down_ptrs || !weights || !x || !out || !scratch_g || !scratch_u || !scratch_m || !scratch_d || !d_weights) return -1;
  if (k <= 0 || k > 64 || inter <= 0 || hidden <= 0) return -1;

  const bool can_mmvq = (g_q4k_decode_arm == 1) && (hidden % trantor_q4k_mmvq::QK_K == 0) && (inter % trantor_q4k_mmvq::QK_K == 0);
  if (can_mmvq) {
    using namespace trantor_q4k_mmvq;
    const size_t need_x = (size_t)(hidden / QK8_1) * sizeof(block_q8_1);
    const size_t need_m = (size_t)k * (size_t)(inter / QK8_1) * sizeof(block_q8_1);
    const size_t need = need_x > need_m ? need_x : need_m;
    if (need > g_q4k_mmvq_y_cap) {
      if (g_q4k_mmvq_y) {
        trantor_alloc_untrack(g_q4k_mmvq_y);
        cudaFree(g_q4k_mmvq_y);
      }
      g_q4k_mmvq_y = nullptr;
      g_q4k_mmvq_y_cap = 0;
      if (fcuda_alloc_status(cudaMalloc(&g_q4k_mmvq_y, need)) != cudaSuccess || !g_q4k_mmvq_y) {
        g_q4k_mmvq_y = nullptr;
        return FCUDA_SCRATCH_ALLOC_FAILED;
      }
      trantor_alloc_track(g_q4k_mmvq_y, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL,
                      TRANTOR_ALLOC_SITE("q4k-mmvq-q8_1-activations"), need);
      g_q4k_mmvq_y_cap = need;
    }
    if (!g_qwen4moe_step_ptrs) {
      if (fcuda_alloc_status(cudaMalloc(&g_qwen4moe_step_ptrs, 192 * sizeof(uint8_t *))) != cudaSuccess || !g_qwen4moe_step_ptrs) {
        g_qwen4moe_step_ptrs = nullptr;
        return FCUDA_SCRATCH_ALLOC_FAILED;
      }
      trantor_alloc_track(g_qwen4moe_step_ptrs, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL,
                      TRANTOR_ALLOC_SITE("qwen4moe-step-ptrs"), 192 * sizeof(uint8_t *));
    }
    const uint8_t *h_ptrs[192];
    for (int i = 0; i < k; ++i) {
      h_ptrs[i] = gate_ptrs[i];
      h_ptrs[64 + i] = up_ptrs[i];
      h_ptrs[128 + i] = down_ptrs[i];
    }
    cudaError_t ce = cudaMemcpyAsync(g_qwen4moe_step_ptrs, h_ptrs, (size_t)k * sizeof(uint8_t *), cudaMemcpyHostToDevice, g_stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(g_qwen4moe_step_ptrs + 64, h_ptrs + 64, (size_t)k * sizeof(uint8_t *), cudaMemcpyHostToDevice, g_stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(g_qwen4moe_step_ptrs + 128, h_ptrs + 128, (size_t)k * sizeof(uint8_t *), cudaMemcpyHostToDevice, g_stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(d_weights, weights, (size_t)k * sizeof(float), cudaMemcpyHostToDevice, g_stream);
    if (ce != cudaSuccess) return (int)ce;

    quantize_q8_1<<<dim3((hidden + 255) / 256, 1), 256, 0, g_stream>>>(x, g_q4k_mmvq_y, hidden);
    k_qwen4moe_ptrs_q4k_gate_up_swiglu_f32<<<dim3(inter, k), dim3(warp_size, 4), 0, g_stream>>>(
        g_qwen4moe_step_ptrs, g_qwen4moe_step_ptrs + 64, g_q4k_mmvq_y, scratch_m, hidden, inter);
    quantize_q8_1<<<dim3((inter + 255) / 256, k), 256, 0, g_stream>>>(scratch_m, g_q4k_mmvq_y, inter);
    k_qwen4moe_ptrs_q4k_down_f32<<<dim3(hidden, k), dim3(warp_size, 4), 0, g_stream>>>(
        g_qwen4moe_step_ptrs + 128, g_q4k_mmvq_y, scratch_d, inter, hidden);
    k_qwen4moe_weighted_reduce_f32<<<(hidden + 255) / 256, 256, 0, g_stream>>>(scratch_d, d_weights, out, k, hidden);
    return (int)cudaGetLastError();
  }

  for (int i = 0; i < k; ++i) {
    int rc = fcuda_q4k_matmul_f32(gate_ptrs[i], x, scratch_g + (size_t)i * inter, inter, hidden, 1);
    if (rc != 0) return rc;
    rc = fcuda_q4k_matmul_f32(up_ptrs[i], x, scratch_u + (size_t)i * inter, inter, hidden, 1);
    if (rc != 0) return rc;
  }
  fcuda_swiglu_f32(scratch_g, scratch_u, scratch_m, k * inter);
  for (int i = 0; i < k; ++i) {
    int rc = fcuda_q4k_matmul_f32(down_ptrs[i], scratch_m + (size_t)i * inter, scratch_d + (size_t)i * hidden, hidden, inter, 1);
    if (rc != 0) return rc;
  }
  cudaError_t ce = cudaMemcpyAsync(d_weights, weights, (size_t)k * sizeof(float), cudaMemcpyHostToDevice, g_stream);
  if (ce != cudaSuccess) return (int)ce;
  const int rblocks = (hidden + 255) / 256;
  k_qwen4moe_weighted_reduce_f32<<<rblocks, 256, 0, g_stream>>>(scratch_d, d_weights, out, k, hidden);
  return (int)cudaGetLastError();
}

static cudaStream_t g_qwen4_h2d_stream = nullptr;
static cudaEvent_t g_qwen4_h2d_ev[2] = {nullptr, nullptr};
static cudaEvent_t g_qwen4_comp_ev = nullptr;
static uint8_t *g_qwen4_pinned[2] = {nullptr, nullptr};
static size_t g_qwen4_pinned_cap[2] = {0, 0};
static int g_qwen4_bank = 0;
static int g_qwen4_pending_bank = -1;

static int qwen4_ensure_h2d_runtime(int bank, size_t need_bytes) {
  if (!g_qwen4_h2d_stream) {
    cudaError_t e = cudaStreamCreateWithFlags(&g_qwen4_h2d_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return (int)e;
    for (int i = 0; i < 2; ++i) {
      e = cudaEventCreateWithFlags(&g_qwen4_h2d_ev[i], cudaEventDisableTiming);
      if (e != cudaSuccess) return (int)e;
    }
    e = cudaEventCreateWithFlags(&g_qwen4_comp_ev, cudaEventDisableTiming);
    if (e != cudaSuccess) return (int)e;
  }
  if (need_bytes > g_qwen4_pinned_cap[bank]) {
    cudaEventSynchronize(g_qwen4_h2d_ev[bank]);
    if (g_qwen4_pinned[bank]) {
      cudaFreeHost(g_qwen4_pinned[bank]);
      g_qwen4_pinned[bank] = nullptr;
      g_qwen4_pinned_cap[bank] = 0;
    }
    size_t alloc_sz = need_bytes < (24u << 20) ? (24u << 20) : need_bytes;
    cudaError_t e = cudaHostAlloc((void **)&g_qwen4_pinned[bank], alloc_sz, cudaHostAllocDefault);
    if (e != cudaSuccess) return (int)e;
    g_qwen4_pinned_cap[bank] = alloc_sz;
  }
  return 0;
}

extern "C" int fcuda_qwen4moe_stage_experts_async(
    void *const *dst_ptrs, const void *const *src_ptrs, const size_t *sizes, int count) {
  if (!dst_ptrs || !src_ptrs || !sizes || count <= 0) return 0;
  size_t total = 0;
  for (int i = 0; i < count; ++i) total += sizes[i];
  const int bank = g_qwen4_bank;
  g_qwen4_bank ^= 1;
  int rc = qwen4_ensure_h2d_runtime(bank, total);
  if (rc != 0) return rc;

  cudaError_t e = cudaEventSynchronize(g_qwen4_h2d_ev[bank]);
  if (e != cudaSuccess) return (int)e;
  e = cudaEventRecord(g_qwen4_comp_ev, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamWaitEvent(g_qwen4_h2d_stream, g_qwen4_comp_ev, 0);
  if (e != cudaSuccess) return (int)e;

  size_t off = 0;
  uint8_t *base = g_qwen4_pinned[bank];
  for (int i = 0; i < count; ++i) {
    if (sizes[i] == 0) continue;
    memcpy(base + off, src_ptrs[i], sizes[i]);
    e = cudaMemcpyAsync(dst_ptrs[i], base + off, sizes[i], cudaMemcpyHostToDevice, g_qwen4_h2d_stream);
    if (e != cudaSuccess) return (int)e;
    off += sizes[i];
  }
  e = cudaEventRecord(g_qwen4_h2d_ev[bank], g_qwen4_h2d_stream);
  if (e != cudaSuccess) return (int)e;
  g_qwen4_pending_bank = bank;
  return 0;
}

extern "C" int fcuda_qwen4moe_wait_stage(void) {
  if (g_qwen4_pending_bank < 0) return 0;
  const int bank = g_qwen4_pending_bank;
  g_qwen4_pending_bank = -1;
  return (int)cudaStreamWaitEvent(g_stream, g_qwen4_h2d_ev[bank], 0);
}

__global__ void k_qwen4moe_grouped_rmsnorm_batch_f32(
    const float *x, const float *w, float *y,
    int P, int hc_count, int hidden, float eps, int gain1p) {
  const int c = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (c >= hc_count || t >= P) return;
  const int tid = (int)threadIdx.x;
  const size_t row_off = ((size_t)t * hc_count + c) * hidden;
  const float *xr = x + row_off;
  const float *wr = w ? w + (size_t)c * hidden : nullptr;
  float *yr = y + row_off;
  float local_ss = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = xr[i];
    local_ss += v * v;
  }
  __shared__ float smem[256];
  smem[tid] = local_ss;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) smem[tid] += smem[tid + off];
    __syncthreads();
  }
  const float inv = rsqrtf(smem[0] / (float)hidden + eps);
  for (int i = tid; i < hidden; i += blockDim.x) {
    float g = 1.0f;
    if (wr) g = gain1p ? (1.0f + wr[i]) : wr[i];
    yr[i] = xr[i] * inv * g;
  }
}

__global__ void k_qwen4moe_mhc_collapse_batch_f32(
    const float *normed, const float *up_out, float *collapsed,
    int P, int hc_count, int hidden) {
  const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int t = (int)blockIdx.y;
  if (d >= hidden || t >= P) return;
  const size_t base_t = (size_t)t * hc_count * hidden;
  float acc = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    const size_t idx = base_t + (size_t)c * hidden + d;
    acc += qwen4moe_sigmoid(up_out[idx]) * normed[idx];
  }
  collapsed[(size_t)t * hidden + d] = acc / (float)hc_count;
}

__global__ void k_qwen4moe_silu_scale_slice_batch_f32(
    const float *src, float *dst, int P, int src_stride, int dst_n, float scale) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int t = (int)blockIdx.y;
  if (i >= dst_n || t >= P) return;
  dst[(size_t)t * dst_n + i] = qwen4moe_silu(src[(size_t)t * src_stride + i] * scale);
}

__global__ void k_qwen4moe_mhc_inject_offset_batch_f32(
    float *streams, const float *down_inject, int P, int di_stride, int inject_off,
    const float *block_out, int hc_count, int hidden) {
  const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int t = (int)blockIdx.y;
  if (d >= hidden || t >= P) return;
  const float inv_hc = 1.0f / (float)hc_count;
  const float y = block_out[(size_t)t * hidden + d];
  const float *inj = down_inject + (size_t)t * di_stride + inject_off;
  float *st = streams + (size_t)t * hc_count * hidden;
  for (int c = 0; c < hc_count; ++c) {
    const float beta = 2.0f * qwen4moe_sigmoid(inj[c] * inv_hc);
    st[(size_t)c * hidden + d] += beta * y;
  }
}

__global__ void k_qwen4moe_shared_gate_add_batch_f32(
    float *moe_out, const float *sh_out, const float *sh_gate_inp, const float *x, int P, int hidden) {
  const int t = (int)blockIdx.x;
  if (t >= P) return;
  const int tid = (int)threadIdx.x;
  const float *xt = x ? x + (size_t)t * hidden : nullptr;
  const float *st = sh_out + (size_t)t * hidden;
  float *mt = moe_out + (size_t)t * hidden;
  float local_dot = 0.0f;
  if (sh_gate_inp && xt) {
    for (int i = tid; i < hidden; i += blockDim.x) {
      local_dot += sh_gate_inp[i] * xt[i];
    }
  }
  __shared__ float smem[256];
  smem[tid] = local_dot;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) smem[tid] += smem[tid + off];
    __syncthreads();
  }
  const float scale = (sh_gate_inp && xt) ? qwen4moe_sigmoid(smem[0]) : 1.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    mt[i] += scale * st[i];
  }
}

__global__ void k_qwen4moe_gather_rows_f32(
    const float *src, float *dst, const int *row_ids, int k, int width) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int r = (int)blockIdx.y;
  if (i >= width || r >= k) return;
  const int src_row = row_ids[r];
  dst[(size_t)r * width + i] = src[(size_t)src_row * width + i];
}

__global__ void k_qwen4moe_scatter_add_weighted_f32(
    float *dst, const float *src, const int *row_ids, const float *weights, int k, int width) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (i >= width) return;
  for (int r = 0; r < k; ++r) {
    const int dst_row = row_ids[r];
    dst[(size_t)dst_row * width + i] += weights[r] * src[(size_t)r * width + i];
  }
}

extern "C" int fcuda_qwen4moe_grouped_rmsnorm_batch_f32(
    const float *x, const float *w, float *y,
    int P, int hc_count, int hidden, float eps, int gain1p) {
  if (!x || !y || P <= 0 || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_grouped_rmsnorm_batch_f32<<<dim3(hc_count, P), 256, 0, g_stream>>>(x, w, y, P, hc_count, hidden, eps, gain1p);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_mhc_collapse_batch_f32(
    const float *normed, const float *up_out, float *collapsed,
    int P, int hc_count, int hidden) {
  if (!normed || !up_out || !collapsed || P <= 0 || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_mhc_collapse_batch_f32<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(normed, up_out, collapsed, P, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_silu_scale_slice_batch_f32(
    const float *src, float *dst, int P, int src_stride, int dst_n, float scale) {
  if (!src || !dst || P <= 0 || src_stride <= 0 || dst_n <= 0) return -1;
  k_qwen4moe_silu_scale_slice_batch_f32<<<dim3((dst_n + 255) / 256, P), 256, 0, g_stream>>>(src, dst, P, src_stride, dst_n, scale);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_mhc_inject_offset_batch_f32(
    float *streams, const float *down_inject, int P, int di_stride, int inject_off,
    const float *block_out, int hc_count, int hidden) {
  if (!streams || !down_inject || !block_out || P <= 0 || di_stride <= 0 || inject_off < 0 || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_mhc_inject_offset_batch_f32<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(
      streams, down_inject, P, di_stride, inject_off, block_out, hc_count, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_shared_gate_add_batch_f32(
    float *moe_out, const float *sh_out, const float *sh_gate_inp, const float *x, int P, int hidden) {
  if (!moe_out || !sh_out || P <= 0 || hidden <= 0) return -1;
  k_qwen4moe_shared_gate_add_batch_f32<<<P, 256, 0, g_stream>>>(moe_out, sh_out, sh_gate_inp, x, P, hidden);
  return (int)cudaGetLastError();
}


__global__ void k_qwen4moe_gdn_conv_prefill_batch_f32(
    const float *__restrict__ qkvz, const float *__restrict__ conv_w,
    float *__restrict__ conv_ring, float *__restrict__ conv_out_all,
    int P, int qkvz_stride, int conv_dim, int conv_k, int ring_len0) {
  const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (c >= conv_dim) return;
  const float *cw = conv_w + (size_t)c * conv_k;
  const int hist_needed = conv_k - 1;
  float h[8];
  int rl = ring_len0;
  for (int j = 0; j < hist_needed && j < 8; ++j) {
    h[j] = (j < rl) ? conv_ring[(size_t)j * conv_dim + c] : 0.0f;
  }
  for (int t = 0; t < P; ++t) {
    const float cur = qkvz[(size_t)t * qkvz_stride + c];
    float acc = 0.0f;
    if (hist_needed > 0) {
      const int start = hist_needed - rl;
      for (int j = 0; j < rl; ++j) {
        acc += cw[start + j] * h[j];
      }
    }
    acc += cw[conv_k - 1] * cur;
    conv_out_all[(size_t)t * conv_dim + c] = qwen4moe_silu(acc);
    if (hist_needed > 0) {
      if (rl < hist_needed) {
        h[rl] = cur;
        rl++;
      } else {
        for (int j = 0; j < hist_needed - 1; ++j) h[j] = h[j + 1];
        h[hist_needed - 1] = cur;
      }
    }
  }
  for (int j = 0; j < hist_needed && j < rl; ++j) {
    conv_ring[(size_t)j * conv_dim + c] = h[j];
  }
}

__global__ void k_qwen4moe_gdn_delta_prefill_reg128_f32(
    const float *__restrict__ conv_out_all, const float *__restrict__ qkvz,
    const float *__restrict__ ba, const float *__restrict__ a_log,
    const float *__restrict__ dt_bias, const float *__restrict__ norm_w,
    float *__restrict__ rec_state, float *__restrict__ core_out,
    int P, int conv_dim, int qkvz_stride, int ba_stride,
    int n_k_heads, int n_v_heads, float eps, int tiled_v_heads) {
  const int h = (int)blockIdx.x;
  if (h >= n_v_heads) return;
  const int d = (int)threadIdx.x;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int total_k = n_k_heads * 128;
  const int v_total = n_v_heads * 128;

  const float aa = expf(a_log[h]);
  const float dtb = dt_bias[h];
  const float nw = norm_w[d];

  float *S = rec_state + (size_t)h * 16384;
  float s_reg[128];
  for (int i = 0; i < 128; ++i) {
    s_reg[i] = S[(size_t)i * 128 + d];
  }

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float sred[128];

  for (int t = 0; t < P; ++t) {
    const float *cout = conv_out_all + (size_t)t * conv_dim;
    const float *q_src = cout + (size_t)kh * 128;
    const float *k_src = cout + (size_t)total_k + (size_t)kh * 128;
    const float *v_src = cout + (size_t)(2 * total_k) + (size_t)h * 128;
    const float *z_src = qkvz + (size_t)t * qkvz_stride + conv_dim + (size_t)h * 128;
    const float *bt = ba + (size_t)t * ba_stride;

    float qv = q_src[d];
    float kv = k_src[d];
    sred[d] = qv * qv;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (d < off) sred[d] += sred[d + off];
      __syncthreads();
    }
    sq[d] = qv * (rsqrtf(sred[0] + eps) * rsqrtf(128.0f));
    __syncthreads();

    sred[d] = kv * kv;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (d < off) sred[d] += sred[d + off];
      __syncthreads();
    }
    sk[d] = kv * rsqrtf(sred[0] + eps);
    __syncthreads();

    const float beta = qwen4moe_sigmoid(bt[h]);
    const float ax = bt[n_v_heads + h] + dtb;
    const float dt = (ax > 20.0f) ? ax : log1pf(expf(ax));
    const float decay = expf(-aa * dt);

    float kvmem = 0.0f;
    for (int i = 0; i < 128; ++i) {
      float sd = s_reg[i] * decay;
      s_reg[i] = sd;
      kvmem += sd * sk[i];
    }
    const float delta = (v_src[d] - kvmem) * beta;
    float readout = 0.0f;
    for (int i = 0; i < 128; ++i) {
      float sn = s_reg[i] + sk[i] * delta;
      s_reg[i] = sn;
      readout += sn * sq[i];
    }

    sred[d] = readout * readout;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (d < off) sred[d] += sred[d + off];
      __syncthreads();
    }
    const float inv = rsqrtf(sred[0] / 128.0f + eps);
    core_out[(size_t)t * v_total + (size_t)h * 128 + d] = nw * (readout * inv) * qwen4moe_sigmoid(z_src[d]);
    __syncthreads();
  }

  for (int i = 0; i < 128; ++i) {
    S[(size_t)i * 128 + d] = s_reg[i];
  }
}

__global__ void k_qwen4moe_qsa_prep_batch_f32(
    const float *__restrict__ q_raw_all, const float *__restrict__ k_in_all, const float *__restrict__ v_in_all,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    float *__restrict__ q_buf_all, float *__restrict__ gate_buf_all,
    float *__restrict__ k_cache, float *__restrict__ v_cache,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int sec_h, int sec_w, int cur_pos0,
    float eps, int gain1p, int output_gate) {
  const int b = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (t >= P) return;
  const int tid = (int)threadIdx.x;
  const int pos = pos0 + t;
  const int cur_pos = cur_pos0 + t;
  const size_t q_stride = (size_t)n_heads * (output_gate ? 2 * head_dim : head_dim);
  const size_t kv_stride = (size_t)n_kv_heads * head_dim;
  const size_t o_stride = (size_t)n_heads * head_dim;
  const float *q_raw = q_raw_all + (size_t)t * q_stride;
  const float *k_in = k_in_all + (size_t)t * kv_stride;
  const float *v_in = v_in_all + (size_t)t * kv_stride;
  float *q_buf = q_buf_all + (size_t)t * o_stride;
  float *gate_buf = gate_buf_all ? (gate_buf_all + (size_t)t * o_stride) : nullptr;

  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  if (b < n_heads) {
    const float *src = q_raw + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && gate_buf && tid < head_dim) {
      gate_buf[(size_t)b * head_dim + tid] = src[head_dim + tid];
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
      const double sn = sin(ang);
      const double x0 = (double)sh[tid];
      const double x1 = (double)sh[tid + half];
      sh[tid] = (float)(x0 * c - x1 * sn);
      sh[tid + half] = (float)(x1 * c + x0 * sn);
    }
    __syncthreads();
    if (tid < head_dim) q_buf[(size_t)b * head_dim + tid] = sh[tid];
  } else {
    const int kvh = b - n_heads;
    if (kvh >= n_kv_heads) return;
    const float *ksrc = k_in + (size_t)kvh * head_dim;
    const float *vsrc = v_in + (size_t)kvh * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    if (tid < head_dim) {
      v_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = vsrc[tid];
    }
    float v = (tid < head_dim) ? ksrc[tid] : 0.0f;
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
      const double sn = sin(ang);
      const double x0 = (double)sh[tid];
      const double x1 = (double)sh[tid + half];
      sh[tid] = (float)(x0 * c - x1 * sn);
      sh[tid + half] = (float)(x1 * c + x0 * sn);
    }
    __syncthreads();
    if (tid < head_dim) {
      k_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = sh[tid];
    }
  }
}

__global__ void k_qwen4moe_qsa_attend_batch256_f32(
    const float *__restrict__ q_buf_all, const float *__restrict__ gate_buf_all,
    const float *__restrict__ k_cache, const float *__restrict__ v_cache,
    float *__restrict__ attn_out_all, int P, int n_heads, int n_kv_heads, int cur_pos0, int output_gate) {
  const int h = (int)blockIdx.x;
  const int tok = (int)blockIdx.y;
  if (h >= n_heads || tok >= P) return;
  const int cur_pos = cur_pos0 + tok;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const size_t o_stride = (size_t)n_heads * 256;
  const float scale = 0.0625f;

  const float *qh = q_buf_all + (size_t)tok * o_stride + (size_t)h * 256;
  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = qh[lane + j * 32];

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int t = warp; t <= cur_pos; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256;
    const float *kp = k_cache + kv_off;
    const float *vp = v_cache + kv_off;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot += q_reg[j] * kp[lane + j * 32];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
    const float s = dot * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = acc[j] * corr + w * vp[lane + j * 32];
    max_s = new_max;
  }

  __shared__ float s_max[8];
  __shared__ float s_den[8];
  __shared__ float s_acc[8][256];
  if (lane == 0) {
    s_max[warp] = max_s;
    s_den[warp] = denom;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) s_acc[warp][lane + j * 32] = acc[j];
  __syncthreads();

  float g_max = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) if (s_den[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
  float g_den = 0.0f;
  float g_acc = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) {
      float c = expf(s_max[w] - g_max);
      g_den += s_den[w] * c;
      g_acc += s_acc[w][tid] * c;
    }
  }
  float out_v = g_acc / g_den;
  if (output_gate && gate_buf_all) {
    out_v *= qwen4moe_sigmoid(gate_buf_all[(size_t)tok * o_stride + (size_t)h * 256 + tid]);
  }
  attn_out_all[(size_t)tok * o_stride + (size_t)h * 256 + tid] = out_v;
}

static float *g_q4_gdn_pf_conv = nullptr;
static size_t g_q4_gdn_pf_conv_cap = 0;
static float *g_q4_qsa_pf_q = nullptr;
static float *g_q4_qsa_pf_g = nullptr;
static size_t g_q4_qsa_pf_cap = 0;
static int *g_q4_pf_pin_ids = nullptr;
static float *g_q4_pf_pin_w = nullptr;
static int g_q4_pf_pin_cap = 0;
static int g_q4_pf_pin_off = 0;

extern "C" int fcuda_qwen4moe_gdn_prefill_f32(
    const float *qkvz, const float *ba, const float *conv_w,
    const float *a_log, const float *dt_bias, const float *norm_w,
    float *conv_ring, float *conv_out, float *rec_state, float *core_out,
    int P, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads) {
  if (!qkvz || !ba || !conv_w || !a_log || !dt_bias || !norm_w || !conv_ring || !conv_out || !rec_state || !core_out) return -1;
  if (P <= 0 || n_k_heads <= 0 || n_v_heads <= 0 || k_dim <= 0 || v_dim <= 0 || k_dim > 256 || v_dim > 256 || conv_k <= 0) return -1;
  const int v_total = n_v_heads * v_dim;
  const int conv_dim = 2 * n_k_heads * k_dim + v_total;
  const int qkvz_stride = conv_dim + v_total;
  const int ba_stride = 2 * n_v_heads;
  const int conv_blocks = (conv_dim + 255) / 256;
  int threads = 32;
  const int max_d = (k_dim > v_dim) ? k_dim : v_dim;
  while (threads < max_d && threads < 256) threads <<= 1;
  if (k_dim == 128 && v_dim == 128 && conv_k <= 8) {
    size_t need_c = (size_t)P * (size_t)conv_dim;
    if (!g_q4_gdn_pf_conv || need_c > g_q4_gdn_pf_conv_cap) {
      if (g_q4_gdn_pf_conv) {
        trantor_alloc_untrack(g_q4_gdn_pf_conv);
        cudaFree(g_q4_gdn_pf_conv);
      }
      g_q4_gdn_pf_conv = nullptr;
      g_q4_gdn_pf_conv_cap = 0;
      if (fcuda_alloc_status(cudaMalloc(&g_q4_gdn_pf_conv, need_c * sizeof(float))) == cudaSuccess && g_q4_gdn_pf_conv) {
        trantor_alloc_track(g_q4_gdn_pf_conv, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-gdn-pf-conv"), need_c * sizeof(float));
        g_q4_gdn_pf_conv_cap = need_c;
      } else {
        g_q4_gdn_pf_conv = nullptr;
      }
    }
    if (g_q4_gdn_pf_conv && g_q4_gdn_pf_conv_cap >= need_c) {
      k_qwen4moe_gdn_conv_prefill_batch_f32<<<conv_blocks, 256, 0, g_stream>>>(
          qkvz, conv_w, conv_ring, g_q4_gdn_pf_conv, P, qkvz_stride, conv_dim, conv_k, ring_len);
      k_qwen4moe_gdn_delta_prefill_reg128_f32<<<n_v_heads, 128, 0, g_stream>>>(
          g_q4_gdn_pf_conv, qkvz, ba, a_log, dt_bias, norm_w, rec_state, core_out,
          P, conv_dim, qkvz_stride, ba_stride, n_k_heads, n_v_heads, eps, tiled_v_heads);
      return (int)cudaGetLastError();
    }
  }
  int rl = ring_len;
  for (int t = 0; t < P; ++t) {
    const float *qt = qkvz + (size_t)t * qkvz_stride;
    const float *bt = ba + (size_t)t * ba_stride;
    float *ct = core_out + (size_t)t * v_total;
    k_qwen4moe_gdn_conv_f32<<<conv_blocks, 256, 0, g_stream>>>(qt, conv_w, conv_ring, conv_out, conv_dim, conv_k, rl);
    k_qwen4moe_gdn_delta_f32<<<n_v_heads, threads, 0, g_stream>>>(
        conv_out, qt + conv_dim, bt, a_log, dt_bias, norm_w, rec_state, ct,
        n_k_heads, n_v_heads, k_dim, v_dim, eps, tiled_v_heads);
    if (conv_k > 1 && rl < conv_k - 1) rl++;
  }
  return (int)cudaGetLastError();
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_prep_batch_half(
    const float *__restrict__ q_raw_all, const float *__restrict__ k_in_all, const float *__restrict__ v_in_all,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    float *__restrict__ q_buf_all, float *__restrict__ gate_buf_all,
    uint16_t *__restrict__ k_cache, uint16_t *__restrict__ v_cache,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int sec_h, int sec_w, int cur_pos0,
    float eps, int gain1p, int output_gate) {
  const int b = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (t >= P) return;
  const int tid = (int)threadIdx.x;
  const int pos = pos0 + t;
  const int cur_pos = cur_pos0 + t;
  const size_t q_stride = (size_t)n_heads * (output_gate ? 2 * head_dim : head_dim);
  const size_t kv_stride = (size_t)n_kv_heads * head_dim;
  const size_t o_stride = (size_t)n_heads * head_dim;
  const float *q_raw = q_raw_all + (size_t)t * q_stride;
  const float *k_in = k_in_all + (size_t)t * kv_stride;
  const float *v_in = v_in_all + (size_t)t * kv_stride;
  float *q_buf = q_buf_all + (size_t)t * o_stride;
  float *gate_buf = gate_buf_all ? (gate_buf_all + (size_t)t * o_stride) : nullptr;

  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  if (b < n_heads) {
    const float *src = q_raw + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && gate_buf && tid < head_dim) {
      gate_buf[(size_t)b * head_dim + tid] = src[head_dim + tid];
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
      const double sn = sin(ang);
      const double x0 = (double)sh[tid];
      const double x1 = (double)sh[tid + half];
      sh[tid] = (float)(x0 * c - x1 * sn);
      sh[tid + half] = (float)(x1 * c + x0 * sn);
    }
    __syncthreads();
    if (tid < head_dim) q_buf[(size_t)b * head_dim + tid] = sh[tid];
  } else {
    const int kvh = b - n_heads;
    if (kvh >= n_kv_heads) return;
    const float *ksrc = k_in + (size_t)kvh * head_dim;
    const float *vsrc = v_in + (size_t)kvh * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    if (tid < head_dim) {
      v_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = qwen4_f32_to_kv16<KV_MODE>(vsrc[tid]);
    }
    float v = (tid < head_dim) ? ksrc[tid] : 0.0f;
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
      const double sn = sin(ang);
      const double x0 = (double)sh[tid];
      const double x1 = (double)sh[tid + half];
      sh[tid] = (float)(x0 * c - x1 * sn);
      sh[tid + half] = (float)(x1 * c + x0 * sn);
    }
    __syncthreads();
    if (tid < head_dim) {
      k_cache[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = qwen4_f32_to_kv16<KV_MODE>(sh[tid]);
    }
  }
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_attend_batch256_half(
    const float *__restrict__ q_buf_all, const float *__restrict__ gate_buf_all,
    const uint16_t *__restrict__ k_cache, const uint16_t *__restrict__ v_cache,
    float *__restrict__ attn_out_all, int P, int n_heads, int n_kv_heads, int cur_pos0, int output_gate) {
  const int h = (int)blockIdx.x;
  const int tok = (int)blockIdx.y;
  if (h >= n_heads || tok >= P) return;
  const int cur_pos = cur_pos0 + tok;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const size_t o_stride = (size_t)n_heads * 256;
  const float scale = 0.0625f;

  const float *qh = q_buf_all + (size_t)tok * o_stride + (size_t)h * 256;
  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = qh[lane + j * 32];

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int t = warp; t <= cur_pos; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256;
    const uint16_t *kp = k_cache + kv_off;
    const uint16_t *vp = v_cache + kv_off;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot += q_reg[j] * qwen4_kv16_to_f32<KV_MODE>(__ldg(&kp[lane + j * 32]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
    const float s = dot * scale;
    const float new_max = fmaxf(max_s, s);
    const float corr = expf(max_s - new_max);
    const float w = expf(s - new_max);
    denom = denom * corr + w;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = acc[j] * corr + w * qwen4_kv16_to_f32<KV_MODE>(__ldg(&vp[lane + j * 32]));
    max_s = new_max;
  }

  __shared__ float s_max[8];
  __shared__ float s_den[8];
  __shared__ float s_acc[8][256];
  if (lane == 0) {
    s_max[warp] = max_s;
    s_den[warp] = denom;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) s_acc[warp][lane + j * 32] = acc[j];
  __syncthreads();

  float g_max = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) if (s_den[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
  float g_den = 0.0f;
  float g_acc = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_den[w] > 0.0f) {
      float c = expf(s_max[w] - g_max);
      g_den += s_den[w] * c;
      g_acc += s_acc[w][tid] * c;
    }
  }
  float out_v = g_acc / g_den;
  if (output_gate && gate_buf_all) {
    out_v *= qwen4moe_sigmoid(gate_buf_all[(size_t)tok * o_stride + (size_t)h * 256 + tid]);
  }
  attn_out_all[(size_t)tok * o_stride + (size_t)h * 256 + tid] = out_v;
}

extern "C" int fcuda_qwen4moe_qsa_prefill_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf, float *gate_buf, float *k_cache, float *v_cache, float *attn_out,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int sec_h, int sec_w,
    int cur_pos0, int max_pos, float eps, int gain1p, int output_gate) {
  if (!q_raw || !k_in || !v_in || !q_buf || !k_cache || !v_cache || !attn_out) return -1;
  if (P <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || cur_pos0 < 0 || cur_pos0 + P > max_pos) return -1;
  int threads = 32;
  while (threads < head_dim && threads < 256) threads <<= 1;
  const size_t q_stride = (size_t)n_heads * (output_gate ? 2 * head_dim : head_dim);
  const size_t kv_stride = (size_t)n_kv_heads * head_dim;
  const size_t o_stride = (size_t)n_heads * head_dim;
  const int kv_mode = (sec_h >> 16) & 3;
  const int real_sec_h = sec_h & 0xFFFF;
  if (head_dim == 256) {
    size_t need_q = (size_t)P * o_stride;
    if (!g_q4_qsa_pf_q || !g_q4_qsa_pf_g || need_q > g_q4_qsa_pf_cap) {
      if (g_q4_qsa_pf_q) {
        trantor_alloc_untrack(g_q4_qsa_pf_q);
        cudaFree(g_q4_qsa_pf_q);
      }
      if (g_q4_qsa_pf_g) {
        trantor_alloc_untrack(g_q4_qsa_pf_g);
        cudaFree(g_q4_qsa_pf_g);
      }
      g_q4_qsa_pf_q = nullptr;
      g_q4_qsa_pf_g = nullptr;
      g_q4_qsa_pf_cap = 0;
      if (fcuda_alloc_status(cudaMalloc(&g_q4_qsa_pf_q, need_q * sizeof(float))) == cudaSuccess && g_q4_qsa_pf_q &&
          fcuda_alloc_status(cudaMalloc(&g_q4_qsa_pf_g, need_q * sizeof(float))) == cudaSuccess && g_q4_qsa_pf_g) {
        trantor_alloc_track(g_q4_qsa_pf_q, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-qsa-pf-q"), need_q * sizeof(float));
        trantor_alloc_track(g_q4_qsa_pf_g, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-qsa-pf-g"), need_q * sizeof(float));
        g_q4_qsa_pf_cap = need_q;
      } else {
        if (g_q4_qsa_pf_q) { cudaFree(g_q4_qsa_pf_q); g_q4_qsa_pf_q = nullptr; }
        if (g_q4_qsa_pf_g) { cudaFree(g_q4_qsa_pf_g); g_q4_qsa_pf_g = nullptr; }
      }
    }
    if (g_q4_qsa_pf_q && g_q4_qsa_pf_g && g_q4_qsa_pf_cap >= need_q) {
      if (kv_mode == 1) {
        uint16_t *kc16 = (uint16_t *)k_cache;
        uint16_t *vc16 = (uint16_t *)v_cache;
        k_qwen4moe_qsa_prep_batch_half<1><<<dim3(n_heads + n_kv_heads, P), 256, 0, g_stream>>>(
            q_raw, k_in, v_in, q_norm_w, k_norm_w, g_q4_qsa_pf_q, g_q4_qsa_pf_g,
            kc16, vc16, P, n_heads, n_kv_heads, head_dim, rotary_dim,
            theta, pos0, real_sec_h, sec_w, cur_pos0, eps, gain1p, output_gate);
        k_qwen4moe_qsa_attend_batch256_half<1><<<dim3(n_heads, P), 256, 0, g_stream>>>(
            g_q4_qsa_pf_q, output_gate ? g_q4_qsa_pf_g : nullptr,
            kc16, vc16, attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
        return (int)cudaGetLastError();
      }
      if (kv_mode == 2) {
        uint16_t *kc16 = (uint16_t *)k_cache;
        uint16_t *vc16 = (uint16_t *)v_cache;
        k_qwen4moe_qsa_prep_batch_half<2><<<dim3(n_heads + n_kv_heads, P), 256, 0, g_stream>>>(
            q_raw, k_in, v_in, q_norm_w, k_norm_w, g_q4_qsa_pf_q, g_q4_qsa_pf_g,
            kc16, vc16, P, n_heads, n_kv_heads, head_dim, rotary_dim,
            theta, pos0, real_sec_h, sec_w, cur_pos0, eps, gain1p, output_gate);
        k_qwen4moe_qsa_attend_batch256_half<2><<<dim3(n_heads, P), 256, 0, g_stream>>>(
            g_q4_qsa_pf_q, output_gate ? g_q4_qsa_pf_g : nullptr,
            kc16, vc16, attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
        return (int)cudaGetLastError();
      }
      k_qwen4moe_qsa_prep_batch_f32<<<dim3(n_heads + n_kv_heads, P), 256, 0, g_stream>>>(
          q_raw, k_in, v_in, q_norm_w, k_norm_w, g_q4_qsa_pf_q, g_q4_qsa_pf_g,
          k_cache, v_cache, P, n_heads, n_kv_heads, head_dim, rotary_dim,
          theta, pos0, real_sec_h, sec_w, cur_pos0, eps, gain1p, output_gate);
      k_qwen4moe_qsa_attend_batch256_f32<<<dim3(n_heads, P), 256, 0, g_stream>>>(
          g_q4_qsa_pf_q, output_gate ? g_q4_qsa_pf_g : nullptr,
          k_cache, v_cache, attn_out, P, n_heads, n_kv_heads, cur_pos0, output_gate);
      return (int)cudaGetLastError();
    }
  }
  for (int t = 0; t < P; ++t) {
    const int pos = pos0 + t;
    const int cp = cur_pos0 + t;
    if (kv_mode == 1) {
      uint16_t *kc16 = (uint16_t *)k_cache;
      uint16_t *vc16 = (uint16_t *)v_cache;
      k_qwen4moe_qsa_prep_half<1><<<n_heads + n_kv_heads, threads, 0, g_stream>>>(
          q_raw + (size_t)t * q_stride, k_in + (size_t)t * kv_stride, v_in + (size_t)t * kv_stride,
          q_norm_w, k_norm_w, q_buf, gate_buf, kc16, vc16,
          n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos, pos, pos, real_sec_h, sec_w,
          cp, eps, gain1p, output_gate);
      if (head_dim == 256) {
        k_qwen4moe_qsa_attend_fast256_half<1><<<n_heads, 256, 0, g_stream>>>(
            q_buf, gate_buf, kc16, vc16, attn_out + (size_t)t * o_stride,
            n_heads, n_kv_heads, cp, output_gate, nullptr);
      } else {
        k_qwen4moe_qsa_attend_half<1><<<n_heads, threads, 0, g_stream>>>(
            q_buf, gate_buf, kc16, vc16, attn_out + (size_t)t * o_stride,
            n_heads, n_kv_heads, head_dim, cp, output_gate);
      }
      continue;
    }
    if (kv_mode == 2) {
      uint16_t *kc16 = (uint16_t *)k_cache;
      uint16_t *vc16 = (uint16_t *)v_cache;
      k_qwen4moe_qsa_prep_half<2><<<n_heads + n_kv_heads, threads, 0, g_stream>>>(
          q_raw + (size_t)t * q_stride, k_in + (size_t)t * kv_stride, v_in + (size_t)t * kv_stride,
          q_norm_w, k_norm_w, q_buf, gate_buf, kc16, vc16,
          n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos, pos, pos, real_sec_h, sec_w,
          cp, eps, gain1p, output_gate);
      if (head_dim == 256) {
        k_qwen4moe_qsa_attend_fast256_half<2><<<n_heads, 256, 0, g_stream>>>(
            q_buf, gate_buf, kc16, vc16, attn_out + (size_t)t * o_stride,
            n_heads, n_kv_heads, cp, output_gate, nullptr);
      } else {
        k_qwen4moe_qsa_attend_half<2><<<n_heads, threads, 0, g_stream>>>(
            q_buf, gate_buf, kc16, vc16, attn_out + (size_t)t * o_stride,
            n_heads, n_kv_heads, head_dim, cp, output_gate);
      }
      continue;
    }
    k_qwen4moe_qsa_prep_f32<<<n_heads + n_kv_heads, threads, 0, g_stream>>>(
        q_raw + (size_t)t * q_stride, k_in + (size_t)t * kv_stride, v_in + (size_t)t * kv_stride,
        q_norm_w, k_norm_w, q_buf, gate_buf, k_cache, v_cache,
        n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos, pos, pos, real_sec_h, sec_w,
        cp, eps, gain1p, output_gate);
    if (head_dim == 256) {
      k_qwen4moe_qsa_attend_fast256_f32<<<n_heads, 256, 0, g_stream>>>(
          q_buf, gate_buf, k_cache, v_cache, attn_out + (size_t)t * o_stride,
          n_heads, n_kv_heads, cp, output_gate, nullptr);
    } else {
      k_qwen4moe_qsa_attend_f32<<<n_heads, threads, 0, g_stream>>>(
          q_buf, gate_buf, k_cache, v_cache, attn_out + (size_t)t * o_stride,
          n_heads, n_kv_heads, head_dim, cp, output_gate);
    }
  }
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_gather_rows_f32(
    const float *src, float *dst, const int *host_row_ids, int *dev_row_ids, int k, int width) {
  if (!src || !dst || !host_row_ids || !dev_row_ids || k <= 0 || width <= 0) return -1;
  cudaError_t e = cudaMemcpyAsync(dev_row_ids, host_row_ids, (size_t)k * sizeof(int), cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  k_qwen4moe_gather_rows_f32<<<dim3((width + 255) / 256, k), 256, 0, g_stream>>>(src, dst, dev_row_ids, k, width);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_scatter_add_weighted_f32(
    float *dst, const float *src, const int *host_row_ids, const float *host_weights,
    int *dev_row_ids, float *dev_weights, int k, int width) {
  if (!dst || !src || !host_row_ids || !host_weights || !dev_row_ids || !dev_weights || k <= 0 || width <= 0) return -1;
  if (g_q4_pf_pin_cap < 262144 || k > g_q4_pf_pin_cap) {
    int ncap = k > 262144 ? k : 262144;
    if (g_q4_pf_pin_ids) { cudaStreamSynchronize(g_stream); cudaFreeHost(g_q4_pf_pin_ids); }
    if (g_q4_pf_pin_w) cudaFreeHost(g_q4_pf_pin_w);
    g_q4_pf_pin_ids = nullptr; g_q4_pf_pin_w = nullptr; g_q4_pf_pin_cap = 0; g_q4_pf_pin_off = 0;
    if (cudaHostAlloc(&g_q4_pf_pin_ids, (size_t)ncap * sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
        cudaHostAlloc(&g_q4_pf_pin_w, (size_t)ncap * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
      g_q4_pf_pin_cap = ncap;
    }
  }
  const int *src_ids = host_row_ids;
  const float *src_w = host_weights;
  if (g_q4_pf_pin_ids && g_q4_pf_pin_w && g_q4_pf_pin_cap >= k) {
    if (g_q4_pf_pin_off + k > g_q4_pf_pin_cap) {
      cudaStreamSynchronize(g_stream);
      g_q4_pf_pin_off = 0;
    }
    int *dst_ids = g_q4_pf_pin_ids + g_q4_pf_pin_off;
    float *dst_w = g_q4_pf_pin_w + g_q4_pf_pin_off;
    g_q4_pf_pin_off += k;
    memcpy(dst_ids, host_row_ids, (size_t)k * sizeof(int));
    memcpy(dst_w, host_weights, (size_t)k * sizeof(float));
    src_ids = dst_ids;
    src_w = dst_w;
  }
  cudaError_t e = cudaMemcpyAsync(dev_row_ids, src_ids, (size_t)k * sizeof(int), cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(dev_weights, src_w, (size_t)k * sizeof(float), cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  k_qwen4moe_scatter_add_weighted_f32<<<(width + 255) / 256, 256, 0, g_stream>>>(dst, src, dev_row_ids, dev_weights, k, width);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_zero_f32(float *dst, size_t count) {
  if (!dst || count == 0) return 0;
  return (int)cudaMemsetAsync(dst, 0, count * sizeof(float), g_stream);
}

extern "C" int fcuda_qwen4moe_copy_slice_f32(const float *src, size_t src_off, float *dst, size_t dst_off, size_t count) {
  if (!src || !dst || count == 0) return 0;
  return (int)cudaMemcpyAsync(dst + dst_off, src + src_off, count * sizeof(float), cudaMemcpyDeviceToDevice, g_stream);
}

__global__ void k_qwen4moe_route_topk_f32(
    const float *logits, int *out_ids, float *out_weights,
    int num_experts, int top_k, int norm_topk) {
  __shared__ float s_probs[512];
  __shared__ float s_red[256];
  const int tid = (int)threadIdx.x;
  float local_max = -1e30f;
  for (int i = tid; i < num_experts; i += blockDim.x) {
    float v = logits[i];
    if (v > local_max) local_max = v;
  }
  s_red[tid] = local_max;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off && s_red[tid + off] > s_red[tid]) s_red[tid] = s_red[tid + off];
    __syncthreads();
  }
  const float max_v = s_red[0];
  float local_sum = 0.0f;
  for (int i = tid; i < num_experts; i += blockDim.x) {
    float e = expf(logits[i] - max_v);
    s_probs[i] = e;
    local_sum += e;
  }
  s_red[tid] = local_sum;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) s_red[tid] += s_red[tid + off];
    __syncthreads();
  }
  const float inv_sum = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
  for (int i = tid; i < num_experts; i += blockDim.x) {
    s_probs[i] *= inv_sum;
  }
  __syncthreads();
  if (tid == 0) {
    float wsum = 0.0f;
    for (int sel = 0; sel < top_k; ++sel) {
      int best_id = 0;
      float best_p = -1.0f;
      for (int i = 0; i < num_experts; ++i) {
        float p = s_probs[i];
        if (p > best_p) {
          best_p = p;
          best_id = i;
        }
      }
      out_ids[sel] = best_id;
      out_weights[sel] = best_p;
      wsum += best_p;
      s_probs[best_id] = -2.0f;
    }
    if (norm_topk && wsum > 0.0f) {
      const float inv_w = 1.0f / wsum;
      for (int sel = 0; sel < top_k; ++sel) {
        out_weights[sel] *= inv_w;
      }
    }
  }
}

__launch_bounds__(128, 1)
__global__ void k_qwen4moe_slab_q4k_gate_up_swiglu_f32(
    const uint8_t *__restrict__ gate_slab, const uint8_t *__restrict__ up_slab,
    size_t gate_stride, size_t up_stride,
    const int *__restrict__ d_ids,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ out_mid,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  constexpr int nwarps = 4;
  constexpr int qi = dot_q4::qi;
  constexpr int vdr = dot_q4::vdr;
  constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

  const int row = (int)blockIdx.x;
  const int slot = (int)blockIdx.y;
  if (row >= inter) return;
  const int eid = d_ids[slot];
  const void *vg = gate_slab + (size_t)eid * gate_stride;
  const void *vu = up_slab + (size_t)eid * up_stride;

  const int tid = warp_size * (int)threadIdx.y + (int)threadIdx.x;
  const int blocks_per_row = in_dim / QK_K;
  float tg = 0.0f;
  float tu = 0.0f;
  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
    const int ib = row * blocks_per_row + kbx;
    tg += dot_q4::run(vg, &y[kby], ib, kqs);
    tu += dot_q4::run(vu, &y[kby], ib, kqs);
  }
  __shared__ float sg[nwarps - 1][warp_size];
  __shared__ float su[nwarps - 1][warp_size];
  if (threadIdx.y > 0) {
    sg[threadIdx.y - 1][threadIdx.x] = tg;
    su[threadIdx.y - 1][threadIdx.x] = tu;
  }
  __syncthreads();
  if (threadIdx.y > 0) return;
#pragma unroll
  for (int l = 0; l < nwarps - 1; ++l) {
    tg += sg[l][threadIdx.x];
    tu += su[l][threadIdx.x];
  }
  tg = warp_reduce_sum<warp_size>(tg);
  tu = warp_reduce_sum<warp_size>(tu);
  if (threadIdx.x == 0) {
    out_mid[(size_t)slot * inter + row] = qwen4moe_silu(tg) * tu;
  }
}

__launch_bounds__(128, 1)
__global__ void k_qwen4moe_slab_q4k_down_f32(
    const uint8_t *__restrict__ down_slab, size_t down_stride,
    const int *__restrict__ d_ids,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y_all,
    float *__restrict__ out_down,
    int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  constexpr int nwarps = 4;
  constexpr int qi = dot_q4::qi;
  constexpr int vdr = dot_q4::vdr;
  constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

  const int row = (int)blockIdx.x;
  const int slot = (int)blockIdx.y;
  if (row >= hidden) return;
  const int eid = d_ids[slot];
  const void *vd = down_slab + (size_t)eid * down_stride;
  const block_q8_1 *y = y_all + (size_t)slot * (inter / QK8_1);

  const int tid = warp_size * (int)threadIdx.y + (int)threadIdx.x;
  const int blocks_per_row = inter / QK_K;
  float td = 0.0f;
  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
    td += dot_q4::run(vd, &y[kby], row * blocks_per_row + kbx, kqs);
  }
  __shared__ float sd[nwarps - 1][warp_size];
  if (threadIdx.y > 0) {
    sd[threadIdx.y - 1][threadIdx.x] = td;
  }
  __syncthreads();
  if (threadIdx.y > 0) return;
#pragma unroll
  for (int l = 0; l < nwarps - 1; ++l) {
    td += sd[l][threadIdx.x];
  }
  td = warp_reduce_sum<warp_size>(td);
  if (threadIdx.x == 0) {
    out_down[(size_t)slot * hidden + row] = td;
  }
}

static int qwen4_ensure_mmvq_q8_1(size_t need) {
  if (need <= g_q4k_mmvq_y_cap) return 0;
  if (g_q4k_mmvq_y) {
    trantor_alloc_untrack(g_q4k_mmvq_y);
    cudaFree(g_q4k_mmvq_y);
  }
  g_q4k_mmvq_y = nullptr;
  g_q4k_mmvq_y_cap = 0;
  if (fcuda_alloc_status(cudaMalloc(&g_q4k_mmvq_y, need)) != cudaSuccess || !g_q4k_mmvq_y) {
    g_q4k_mmvq_y = nullptr;
    return FCUDA_SCRATCH_ALLOC_FAILED;
  }
  trantor_alloc_track(g_q4k_mmvq_y, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL,
                  TRANTOR_ALLOC_SITE("q4k-mmvq-q8_1-activations"), need);
  g_q4k_mmvq_y_cap = need;
  return 0;
}

extern "C" int fcuda_qwen4moe_route_topk_f32(
    const float *logits, int *out_ids, float *out_weights,
    int num_experts, int top_k, int norm_topk) {
  if (!logits || !out_ids || !out_weights || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > num_experts) return -1;
  k_qwen4moe_route_topk_f32<<<1, 256, 0, g_stream>>>(logits, out_ids, out_weights, num_experts, top_k, norm_topk);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_moe_q4k_slab_step_f32(
    const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const int *d_ids, const float *d_weights, int k,
    const float *x, float *out, float *scratch_mid, float *scratch_down,
    int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  if (!gate_slab || !up_slab || !down_slab || !d_ids || !d_weights || !x || !out || !scratch_mid || !scratch_down) return -1;
  if (k <= 0 || k > 64 || inter <= 0 || hidden <= 0 || (inter % QK_K) != 0 || (hidden % QK_K) != 0) return -1;

  const size_t need_x = (size_t)(hidden / QK8_1) * sizeof(block_q8_1);
  const size_t need_m = (size_t)k * (size_t)(inter / QK8_1) * sizeof(block_q8_1);
  const size_t need = need_x > need_m ? need_x : need_m;
  int rc = qwen4_ensure_mmvq_q8_1(need);
  if (rc != 0) return rc;

  quantize_q8_1<<<dim3((hidden + 255) / 256, 1), 256, 0, g_stream>>>(x, g_q4k_mmvq_y, hidden);
  k_qwen4moe_slab_q4k_gate_up_swiglu_f32<<<dim3(inter, k), dim3(warp_size, 4), 0, g_stream>>>(
      gate_slab, up_slab, gate_stride, up_stride, d_ids, g_q4k_mmvq_y, scratch_mid, hidden, inter);

  quantize_q8_1<<<dim3((inter + 255) / 256, k), 256, 0, g_stream>>>(scratch_mid, g_q4k_mmvq_y, inter);
  k_qwen4moe_slab_q4k_down_f32<<<dim3(hidden, k), dim3(warp_size, 4), 0, g_stream>>>(
      down_slab, down_stride, d_ids, g_q4k_mmvq_y, scratch_down, inter, hidden);

  k_qwen4moe_weighted_reduce_f32<<<(hidden + 255) / 256, 256, 0, g_stream>>>(scratch_down, d_weights, out, k, hidden);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_moe_q4k_slab_prefill_expert_f32(
    const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab,
    size_t gate_stride, size_t up_stride, size_t down_stride, int eid,
    const float *d_x, float *d_moe_out, float *d_gather_x,
    float *d_exp_g, float *d_exp_u, float *d_exp_mid, float *d_exp_down,
    const int *host_row_ids, const float *host_weights,
    int *dev_row_ids, float *dev_weights, int k, int inter, int hidden) {
  if (!gate_slab || !up_slab || !down_slab || !d_x || !d_moe_out || !d_gather_x ||
      !d_exp_g || !d_exp_u || !d_exp_mid || !d_exp_down || !host_row_ids || !host_weights ||
      !dev_row_ids || !dev_weights || k <= 0 || inter <= 0 || hidden <= 0) return -1;
  cudaError_t e = cudaMemcpyAsync(dev_row_ids, host_row_ids, (size_t)k * sizeof(int), cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(dev_weights, host_weights, (size_t)k * sizeof(float), cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  k_qwen4moe_gather_rows_f32<<<dim3((hidden + 255) / 256, k), 256, 0, g_stream>>>(d_x, d_gather_x, dev_row_ids, k, hidden);
  const uint8_t *gp = gate_slab + (size_t)eid * gate_stride;
  const uint8_t *up = up_slab + (size_t)eid * up_stride;
  const uint8_t *dp = down_slab + (size_t)eid * down_stride;
  int rc = fcuda_q4k_matmul_f32(gp, d_gather_x, d_exp_g, inter, hidden, k);
  if (rc != 0) return rc;
  rc = fcuda_q4k_matmul_f32(up, d_gather_x, d_exp_u, inter, hidden, k);
  if (rc != 0) return rc;
  fcuda_swiglu_f32(d_exp_g, d_exp_u, d_exp_mid, k * inter);
  rc = fcuda_q4k_matmul_f32(dp, d_exp_mid, d_exp_down, hidden, inter, k);
  if (rc != 0) return rc;
  k_qwen4moe_scatter_add_weighted_f32<<<(hidden + 255) / 256, 256, 0, g_stream>>>(
      d_moe_out, d_exp_down, dev_row_ids, dev_weights, k, hidden);
  return (int)cudaGetLastError();
}


static float *g_qwen4moe_argmax_vals = nullptr;
static int *g_qwen4moe_argmax_idxs = nullptr;

__global__ void k_qwen4moe_argmax_stage1_f32(const float *logits, int n, float *part_vals, int *part_idxs) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  int tid = (int)threadIdx.x;
  int gid = (int)blockIdx.x * 256 + tid;
  int stride = (int)gridDim.x * 256;
  float bv = -3.402823466e+38f;
  int bi = n;
  for (int i = gid; i < n; i += stride) {
    float v = logits[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  s_val[tid] = bv;
  s_idx[tid] = bi;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) {
      float rv = s_val[tid + off];
      int ri = s_idx[tid + off];
      float lv = s_val[tid];
      int li = s_idx[tid];
      if (rv > lv || (rv == lv && ri < li)) {
        s_val[tid] = rv;
        s_idx[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    part_vals[blockIdx.x] = s_val[0];
    part_idxs[blockIdx.x] = s_idx[0];
  }
}

__global__ void k_qwen4moe_argmax_stage2_f32(const float *part_vals, const int *part_idxs, int m, int *out_idx) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  int tid = (int)threadIdx.x;
  if (tid < m) {
    s_val[tid] = part_vals[tid];
    s_idx[tid] = part_idxs[tid];
  } else {
    s_val[tid] = -3.402823466e+38f;
    s_idx[tid] = 0x7fffffff;
  }
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) {
      float rv = s_val[tid + off];
      int ri = s_idx[tid + off];
      float lv = s_val[tid];
      int li = s_idx[tid];
      if (rv > lv || (rv == lv && ri < li)) {
        s_val[tid] = rv;
        s_idx[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    *out_idx = s_idx[0];
  }
}

extern "C" int fcuda_qwen4moe_argmax_f32(const float *logits, int n, int *d_out_idx, int *out_idx) {
  if (!logits || n <= 0 || !d_out_idx || !out_idx) return -1;
  const int blocks = 256;
  if (!g_qwen4moe_argmax_vals) {
    if (fcuda_alloc_status(cudaMalloc(&g_qwen4moe_argmax_vals, (size_t)blocks * sizeof(float))) != cudaSuccess || !g_qwen4moe_argmax_vals) {
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_qwen4moe_argmax_vals, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4moe-argmax-vals"), (size_t)blocks * sizeof(float));
  }
  if (!g_qwen4moe_argmax_idxs) {
    if (fcuda_alloc_status(cudaMalloc(&g_qwen4moe_argmax_idxs, (size_t)blocks * sizeof(int))) != cudaSuccess || !g_qwen4moe_argmax_idxs) {
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_qwen4moe_argmax_idxs, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4moe-argmax-idxs"), (size_t)blocks * sizeof(int));
  }
  k_qwen4moe_argmax_stage1_f32<<<blocks, 256, 0, g_stream>>>(logits, n, g_qwen4moe_argmax_vals, g_qwen4moe_argmax_idxs);
  k_qwen4moe_argmax_stage2_f32<<<1, 256, 0, g_stream>>>(g_qwen4moe_argmax_vals, g_qwen4moe_argmax_idxs, blocks, d_out_idx);
  if (g_q4_graph.capturing) {
    *out_idx = 0;
    return (int)cudaGetLastError();
  }
  cudaError_t e = cudaMemcpyAsync(out_idx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamSynchronize(g_stream);
  return (int)e;
}


extern "C" int fcuda_qwen4moe_alloc_mapped_host(size_t bytes, void **host_ptr, void **dev_ptr) {
  if (bytes == 0 || !host_ptr || !dev_ptr) return -1;
  *host_ptr = nullptr;
  *dev_ptr = nullptr;
  cudaError_t e = cudaHostAlloc(host_ptr, bytes, cudaHostAllocMapped);
  if (e != cudaSuccess || !*host_ptr) {
    *host_ptr = nullptr;
    return (int)(e != cudaSuccess ? e : cudaErrorMemoryAllocation);
  }
  e = cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0);
  if (e != cudaSuccess || !*dev_ptr) {
    cudaFreeHost(*host_ptr);
    *host_ptr = nullptr;
    *dev_ptr = nullptr;
    return (int)(e != cudaSuccess ? e : cudaErrorInvalidValue);
  }
  return 0;
}

extern "C" void fcuda_qwen4moe_free_mapped_host(void *host_ptr) {
  if (host_ptr) cudaFreeHost(host_ptr);
}


struct qwen4_lru_slot_meta {
  int layer;
  int eid;
  int prev;
  int next;
};

static struct {
  bool ready;
  int num_layers;
  int num_experts;
  int max_slots;
  size_t gate_stride;
  size_t up_stride;
  size_t down_stride;
  uint8_t *d_gate;
  uint8_t *d_up;
  uint8_t *d_down;
  int *d_slot_map;
  int *h_slot_vals;
  int *d_miss_layers;
  int *d_miss_eids;
  int *d_miss_count;
  int *h_miss_layers;
  int *h_miss_eids;
  int *h_miss_count;
  uint8_t *h_ref_bits;
  uint8_t *d_ref_bits;
  unsigned long long *h_hit_count;
  unsigned long long *d_hit_count;
  int clock_hand;
  uint64_t steps;
  bool stats_on;
  const uint8_t **d_ptrs;
  const uint8_t *mapped_g[64];
  const uint8_t *mapped_u[64];
  const uint8_t *mapped_d[64];
  bool is_mapped[64];
  qwen4_lru_slot_meta *meta;
  int *cpu_slot_map;
  int head;
  int tail;
  int used;
  uint64_t hits;
  uint64_t misses;
  uint64_t promotions;
  cudaStream_t h2d_stream;
  cudaEvent_t comp_ev;
  cudaEvent_t pf_ev;
  int pf_base;
  int pf_cap;
  int pf_slots[512];
} g_q4_lru = {};

static constexpr int Q4_LRU_MISS_CAP = 512;
static constexpr uint8_t Q4_LRU_DECODE_BIT = 0x80u;
static constexpr uint8_t Q4_LRU_FREQ_MASK = 0x7Fu;
static constexpr uint8_t Q4_LRU_FREQ_MAX = 15u;

__global__ void k_qwen4moe_resolve_lru_ptrs(
    int layer,
    const uint8_t *gate_mapped, const uint8_t *up_mapped, const uint8_t *down_mapped,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const uint8_t *d_lru_gate, const uint8_t *d_lru_up, const uint8_t *d_lru_down,
    const int *d_slot_map, int num_experts,
    const int *d_ids, int k,
    const uint8_t **out_gate_ptrs, const uint8_t **out_up_ptrs, const uint8_t **out_down_ptrs,
    int *miss_layers, int *miss_eids, int *miss_count, int miss_cap,
    uint8_t *d_ref_bits, unsigned long long *d_hit_count) {
  int slot = (int)threadIdx.x;
  if (slot >= k) return;
  int eid = d_ids[slot];
  int lru_idx = d_slot_map[layer * num_experts + eid];
  if (lru_idx >= 0) {
    out_gate_ptrs[slot] = d_lru_gate + (size_t)lru_idx * gate_stride;
    out_up_ptrs[slot] = d_lru_up + (size_t)lru_idx * up_stride;
    out_down_ptrs[slot] = d_lru_down + (size_t)lru_idx * down_stride;
    uint8_t cur = d_ref_bits[lru_idx];
    uint8_t freq = cur & Q4_LRU_FREQ_MASK;
    if (freq < Q4_LRU_FREQ_MAX) freq++;
    d_ref_bits[lru_idx] = (uint8_t)(Q4_LRU_DECODE_BIT | freq);
    if (d_hit_count) atomicAdd(d_hit_count, 1ULL);
  } else {
    out_gate_ptrs[slot] = gate_mapped + (size_t)eid * gate_stride;
    out_up_ptrs[slot] = up_mapped + (size_t)eid * up_stride;
    out_down_ptrs[slot] = down_mapped + (size_t)eid * down_stride;
    int pos = atomicAdd(miss_count, 1);
    if (pos < miss_cap) {
      miss_layers[pos] = layer;
      miss_eids[pos] = eid;
    }
  }
}

__global__ void k_qwen4moe_set_i32(int *dst, int idx, int val) {
  dst[idx] = val;
}

extern "C" void fcuda_qwen4moe_lru_close(void) {
  if (g_q4_lru.d_gate) { trantor_alloc_untrack(g_q4_lru.d_gate); cudaFree(g_q4_lru.d_gate); }
  if (g_q4_lru.d_up) { trantor_alloc_untrack(g_q4_lru.d_up); cudaFree(g_q4_lru.d_up); }
  if (g_q4_lru.d_down) { trantor_alloc_untrack(g_q4_lru.d_down); cudaFree(g_q4_lru.d_down); }
  if (g_q4_lru.d_slot_map) { trantor_alloc_untrack(g_q4_lru.d_slot_map); cudaFree(g_q4_lru.d_slot_map); }
  if (g_q4_lru.d_ptrs) { trantor_alloc_untrack(g_q4_lru.d_ptrs); cudaFree(g_q4_lru.d_ptrs); }
  if (g_q4_lru.h_slot_vals) cudaFreeHost(g_q4_lru.h_slot_vals);
  if (g_q4_lru.h_miss_layers) cudaFreeHost(g_q4_lru.h_miss_layers);
  if (g_q4_lru.h_miss_eids) cudaFreeHost(g_q4_lru.h_miss_eids);
  if (g_q4_lru.h_miss_count) cudaFreeHost(g_q4_lru.h_miss_count);
  if (g_q4_lru.h_ref_bits) cudaFreeHost(g_q4_lru.h_ref_bits);
  if (g_q4_lru.h_hit_count) cudaFreeHost(g_q4_lru.h_hit_count);
  if (g_q4_lru.h2d_stream) cudaStreamDestroy(g_q4_lru.h2d_stream);
  if (g_q4_lru.comp_ev) cudaEventDestroy(g_q4_lru.comp_ev);
  if (g_q4_lru.pf_ev) cudaEventDestroy(g_q4_lru.pf_ev);
  delete[] g_q4_lru.meta;
  delete[] g_q4_lru.cpu_slot_map;
  memset(&g_q4_lru, 0, sizeof(g_q4_lru));
}

extern "C" int fcuda_qwen4moe_lru_init(
    int num_layers, int num_experts,
    size_t gate_stride, size_t up_stride, size_t down_stride, int headroom_mib) {
  if (g_q4_lru.ready &&
      g_q4_lru.num_layers == num_layers &&
      g_q4_lru.num_experts == num_experts &&
      g_q4_lru.gate_stride == gate_stride &&
      g_q4_lru.up_stride == up_stride &&
      g_q4_lru.down_stride == down_stride) {
    return g_q4_lru.max_slots + g_q4_lru.pf_cap;
  }
  fcuda_qwen4moe_lru_close();
  if (num_layers <= 0 || num_layers > 64 || num_experts <= 0) return -1;
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
  size_t headroom = (size_t)headroom_mib << 20;
  if (free_b <= headroom) return 0;
  size_t budget = free_b - headroom;
  size_t triple = gate_stride + up_stride + down_stride;
  if (triple == 0) return -1;
  int max_slots = (int)(budget / triple);
  if (max_slots < 32) return 0;

  if (fcuda_alloc_status(cudaMalloc(&g_q4_lru.d_gate, (size_t)max_slots * gate_stride)) != cudaSuccess || !g_q4_lru.d_gate ||
      fcuda_alloc_status(cudaMalloc(&g_q4_lru.d_up, (size_t)max_slots * up_stride)) != cudaSuccess || !g_q4_lru.d_up ||
      fcuda_alloc_status(cudaMalloc(&g_q4_lru.d_down, (size_t)max_slots * down_stride)) != cudaSuccess || !g_q4_lru.d_down) {
    fcuda_qwen4moe_lru_close();
    return 0;
  }
  trantor_alloc_track(g_q4_lru.d_gate, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-lru-gate"), (size_t)max_slots * gate_stride);
  trantor_alloc_track(g_q4_lru.d_up, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-lru-up"), (size_t)max_slots * up_stride);
  trantor_alloc_track(g_q4_lru.d_down, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-lru-down"), (size_t)max_slots * down_stride);

  size_t map_n = (size_t)num_layers * num_experts;
  if (fcuda_alloc_status(cudaMalloc(&g_q4_lru.d_slot_map, map_n * sizeof(int))) != cudaSuccess || !g_q4_lru.d_slot_map ||
      fcuda_alloc_status(cudaMalloc(&g_q4_lru.d_ptrs, 192 * sizeof(uint8_t *))) != cudaSuccess || !g_q4_lru.d_ptrs) {
    fcuda_qwen4moe_lru_close();
    return 0;
  }
  trantor_alloc_track(g_q4_lru.d_slot_map, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-lru-map"), map_n * sizeof(int));
  trantor_alloc_track(g_q4_lru.d_ptrs, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-lru-ptrs"), 192 * sizeof(uint8_t *));
  cudaMemset(g_q4_lru.d_slot_map, 0xff, map_n * sizeof(int));

  if (cudaHostAlloc(&g_q4_lru.h_slot_vals, (size_t)max_slots * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&g_q4_lru.h_miss_layers, Q4_LRU_MISS_CAP * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
      cudaHostAlloc(&g_q4_lru.h_miss_eids, Q4_LRU_MISS_CAP * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
      cudaHostAlloc(&g_q4_lru.h_miss_count, sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
      cudaHostAlloc(&g_q4_lru.h_ref_bits, (size_t)max_slots * sizeof(uint8_t), cudaHostAllocMapped) != cudaSuccess ||
      cudaHostAlloc(&g_q4_lru.h_hit_count, sizeof(unsigned long long), cudaHostAllocMapped) != cudaSuccess) {
    fcuda_qwen4moe_lru_close();
    return 0;
  }
  cudaHostGetDevicePointer(&g_q4_lru.d_miss_layers, g_q4_lru.h_miss_layers, 0);
  cudaHostGetDevicePointer(&g_q4_lru.d_miss_eids, g_q4_lru.h_miss_eids, 0);
  cudaHostGetDevicePointer(&g_q4_lru.d_miss_count, g_q4_lru.h_miss_count, 0);
  cudaHostGetDevicePointer(&g_q4_lru.d_ref_bits, g_q4_lru.h_ref_bits, 0);
  cudaHostGetDevicePointer(&g_q4_lru.d_hit_count, g_q4_lru.h_hit_count, 0);
  *g_q4_lru.h_miss_count = 0;
  *g_q4_lru.h_hit_count = 0;
  memset(g_q4_lru.h_ref_bits, 0, (size_t)max_slots * sizeof(uint8_t));
  g_q4_lru.clock_hand = 0;
  g_q4_lru.steps = 0;
  g_q4_lru.stats_on = (getenv("TRANTOR_QWEN4_LRU_STATS") != nullptr);

  for (int i = 0; i < max_slots; ++i) g_q4_lru.h_slot_vals[i] = i;
  cudaStreamCreateWithFlags(&g_q4_lru.h2d_stream, cudaStreamNonBlocking);
  cudaEventCreateWithFlags(&g_q4_lru.comp_ev, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_q4_lru.pf_ev, cudaEventDisableTiming);

  int pf_cap = 0;
  int lru_slots = max_slots;
  if (max_slots >= 320 && num_experts <= 512) {
    pf_cap = num_experts;
    lru_slots = max_slots - pf_cap;
  }
  g_q4_lru.meta = new qwen4_lru_slot_meta[lru_slots];
  for (int i = 0; i < lru_slots; ++i) {
    g_q4_lru.meta[i] = {-1, -1, -1, -1};
  }
  g_q4_lru.cpu_slot_map = new int[map_n];
  for (size_t i = 0; i < map_n; ++i) g_q4_lru.cpu_slot_map[i] = -1;

  g_q4_lru.num_layers = num_layers;
  g_q4_lru.num_experts = num_experts;
  g_q4_lru.max_slots = lru_slots;
  g_q4_lru.pf_base = lru_slots;
  g_q4_lru.pf_cap = pf_cap;
  g_q4_lru.gate_stride = gate_stride;
  g_q4_lru.up_stride = up_stride;
  g_q4_lru.down_stride = down_stride;
  g_q4_lru.head = -1;
  g_q4_lru.tail = -1;
  g_q4_lru.used = 0;
  g_q4_lru.ready = true;
  return max_slots;
}

extern "C" void fcuda_qwen4moe_lru_register_layer(
    int layer, const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped) {
  if (layer >= 0 && layer < 64) {
    g_q4_lru.mapped_g[layer] = g_mapped;
    g_q4_lru.mapped_u[layer] = u_mapped;
    g_q4_lru.mapped_d[layer] = d_mapped;
    g_q4_lru.is_mapped[layer] = (g_mapped != nullptr && u_mapped != nullptr && d_mapped != nullptr);
  }
}

static void q4_lru_move_front(int s) {
  if (g_q4_lru.head == s) return;
  int p = g_q4_lru.meta[s].prev;
  int n = g_q4_lru.meta[s].next;
  if (p >= 0) g_q4_lru.meta[p].next = n;
  if (n >= 0) g_q4_lru.meta[n].prev = p;
  if (g_q4_lru.tail == s) g_q4_lru.tail = p;
  g_q4_lru.meta[s].prev = -1;
  g_q4_lru.meta[s].next = g_q4_lru.head;
  if (g_q4_lru.head >= 0) g_q4_lru.meta[g_q4_lru.head].prev = s;
  g_q4_lru.head = s;
  if (g_q4_lru.tail < 0) g_q4_lru.tail = s;
}

extern "C" int fcuda_qwen4moe_lru_promote_pending(int max_per_step) {
  if (!g_q4_lru.ready) return 0;
  g_q4_lru.steps++;
  int n = *g_q4_lru.h_miss_count;
  if (n > Q4_LRU_MISS_CAP) n = Q4_LRU_MISS_CAP;
  if (n > 0) {
    *g_q4_lru.h_miss_count = 0;
    g_q4_lru.misses += (uint64_t)n;
  }
  if (g_q4_lru.stats_on && (g_q4_lru.steps % 64 == 0)) {
    static uint64_t prev_h = 0, prev_m = 0;
    uint64_t h = (uint64_t)(*g_q4_lru.h_hit_count);
    uint64_t m = g_q4_lru.misses;
    uint64_t dh = h >= prev_h ? (h - prev_h) : h;
    uint64_t dm = m >= prev_m ? (m - prev_m) : m;
    prev_h = h; prev_m = m;
    double hr_tot = (h + m) > 0 ? 100.0 * (double)h / (double)(h + m) : 0.0;
    double hr_win = (dh + dm) > 0 ? 100.0 * (double)dh / (double)(dh + dm) : 0.0;
    fprintf(stderr, "qwen4_lru_stats step=%llu slots=%d/%d win_hr=%.2f%% tot_hr=%.2f%% hits=%llu misses=%llu promos=%llu\n",
            (unsigned long long)g_q4_lru.steps, g_q4_lru.used, g_q4_lru.max_slots,
            hr_win, hr_tot, (unsigned long long)h, (unsigned long long)m, (unsigned long long)g_q4_lru.promotions);
  }
  if (n <= 0) return 0;

  int cap = (g_q4_lru.used < g_q4_lru.max_slots) ? 256 : max_per_step;
  int promoted = 0;
  bool invalidated = false;
  for (int i = 0; i < n && promoted < cap; ++i) {
    int layer = g_q4_lru.h_miss_layers[i];
    int eid = g_q4_lru.h_miss_eids[i];
    if (layer < 0 || layer >= g_q4_lru.num_layers || eid < 0 || eid >= g_q4_lru.num_experts) continue;
    if (!g_q4_lru.is_mapped[layer]) continue;
    int key = layer * g_q4_lru.num_experts + eid;
    if (g_q4_lru.cpu_slot_map[key] >= 0) {
      int es = g_q4_lru.cpu_slot_map[key];
      uint8_t cur = g_q4_lru.h_ref_bits[es];
      uint8_t freq = cur & Q4_LRU_FREQ_MASK;
      if (freq < Q4_LRU_FREQ_MAX) freq++;
      g_q4_lru.h_ref_bits[es] = (uint8_t)(Q4_LRU_DECODE_BIT | freq);
      continue;
    }
    int slot = -1;
    if (g_q4_lru.used < g_q4_lru.max_slots) {
      slot = g_q4_lru.used++;
    } else {
      for (;;) {
        int s = g_q4_lru.clock_hand;
        g_q4_lru.clock_hand = (s + 1) % g_q4_lru.max_slots;
        uint8_t ref = g_q4_lru.h_ref_bits[s];
        uint8_t freq = ref & Q4_LRU_FREQ_MASK;
        if (freq > 0) {
          freq--;
          g_q4_lru.h_ref_bits[s] = (freq > 0) ? (uint8_t)((ref & Q4_LRU_DECODE_BIT) | freq) : 0u;
          continue;
        }
        slot = s;
        break;
      }
      int old_key = g_q4_lru.meta[slot].layer * g_q4_lru.num_experts + g_q4_lru.meta[slot].eid;
      if (old_key >= 0) {
        g_q4_lru.cpu_slot_map[old_key] = -1;
        k_qwen4moe_set_i32<<<1, 1, 0, g_stream>>>(g_q4_lru.d_slot_map, old_key, -1);
        invalidated = true;
      }
    }
    if (invalidated) {
      cudaEventRecord(g_q4_lru.comp_ev, g_stream);
      cudaStreamWaitEvent(g_q4_lru.h2d_stream, g_q4_lru.comp_ev, 0);
      invalidated = false;
    }
    g_q4_lru.meta[slot].layer = layer;
    g_q4_lru.meta[slot].eid = eid;
    g_q4_lru.cpu_slot_map[key] = slot;
    g_q4_lru.h_ref_bits[slot] = (uint8_t)(Q4_LRU_DECODE_BIT | 2u);

    size_t goff = (size_t)slot * g_q4_lru.gate_stride;
    size_t uoff = (size_t)slot * g_q4_lru.up_stride;
    size_t doff = (size_t)slot * g_q4_lru.down_stride;
    cudaMemcpyAsync(g_q4_lru.d_gate + goff, g_q4_lru.mapped_g[layer] + (size_t)eid * g_q4_lru.gate_stride, g_q4_lru.gate_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
    cudaMemcpyAsync(g_q4_lru.d_up + uoff, g_q4_lru.mapped_u[layer] + (size_t)eid * g_q4_lru.up_stride, g_q4_lru.up_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
    cudaMemcpyAsync(g_q4_lru.d_down + doff, g_q4_lru.mapped_d[layer] + (size_t)eid * g_q4_lru.down_stride, g_q4_lru.down_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
    cudaMemcpyAsync(g_q4_lru.d_slot_map + key, &g_q4_lru.h_slot_vals[slot], sizeof(int), cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
    promoted++;
    g_q4_lru.promotions++;
  }
  return promoted;
}

extern "C" int fcuda_qwen4moe_moe_q4k_mapped_lru_step_ex_f32(
    int layer,
    const uint8_t *gate_mapped, const uint8_t *up_mapped, const uint8_t *down_mapped,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const int *d_ids, const float *d_weights, int k,
    const float *x, float *out, float *scratch_mid, float *scratch_down,
    int inter, int hidden, int reuse_q8) {
  if (!g_q4_lru.ready || !g_q4_lru.is_mapped[layer]) {
    return fcuda_qwen4moe_moe_q4k_slab_step_f32(
        gate_mapped, up_mapped, down_mapped, gate_stride, up_stride, down_stride,
        d_ids, d_weights, k, x, out, scratch_mid, scratch_down, inter, hidden);
  }
  using namespace trantor_q4k_mmvq;
  const size_t x_blocks = (size_t)(hidden / QK8_1);
  const size_t need_x = x_blocks * sizeof(block_q8_1);
  const size_t need_m = (size_t)k * (size_t)(inter / QK8_1) * sizeof(block_q8_1);
  const size_t need = need_x + need_m;
  int rc = qwen4_ensure_mmvq_q8_1(need);
  if (rc != 0) return rc;
  block_q8_1 *mid_q8 = g_q4k_mmvq_y + x_blocks;

  k_qwen4moe_resolve_lru_ptrs<<<1, k, 0, g_stream>>>(
      layer, gate_mapped, up_mapped, down_mapped, gate_stride, up_stride, down_stride,
      g_q4_lru.d_gate, g_q4_lru.d_up, g_q4_lru.d_down,
      g_q4_lru.d_slot_map, g_q4_lru.num_experts,
      d_ids, k,
      g_q4_lru.d_ptrs, g_q4_lru.d_ptrs + 64, g_q4_lru.d_ptrs + 128,
      g_q4_lru.d_miss_layers, g_q4_lru.d_miss_eids, g_q4_lru.d_miss_count, Q4_LRU_MISS_CAP,
      g_q4_lru.d_ref_bits, g_q4_lru.stats_on ? g_q4_lru.d_hit_count : nullptr);

  const bool do_reuse_q8 = (reuse_q8 & 1) != 0;
  const bool force_scalar = (reuse_q8 & 2) != 0;
  if (!do_reuse_q8) {
    quantize_q8_1<<<dim3((hidden + 255) / 256, 1), 256, 0, g_stream>>>(x, g_q4k_mmvq_y, hidden);
  }

  const bool aligned_128b =
      ((hidden % QK_K) == 0) && ((inter % QK_K) == 0) &&
      ((((uintptr_t)g_q4_lru.d_gate | (uintptr_t)g_q4_lru.d_up | (uintptr_t)g_q4_lru.d_down |
         (uintptr_t)gate_mapped | (uintptr_t)up_mapped | (uintptr_t)down_mapped |
         gate_stride | up_stride | down_stride) & 15u) == 0);
  const bool use_128b = aligned_128b && !force_scalar;

  FakSlotArgPack gate_up_pack = {
      (uint64_t)(uintptr_t)g_q4_lru.d_ptrs,
      (uint64_t)(uintptr_t)(g_q4_lru.d_ptrs + 64),
      (uint64_t)(uintptr_t)g_q4k_mmvq_y,
      (uint64_t)(uintptr_t)scratch_mid,
      (uint64_t)(uint32_t)hidden,
      (uint64_t)(uint32_t)inter,
      (uint64_t)(uint32_t)k,
      0u};
  bool fused_q8_mid = false;
  if (!fcuda_hotreload_try_argpack_slot(
          FCUDA_HR_ARGPACK_QWEN4_MOE_DECODE_GATE_UP,
          (unsigned int)((inter + 3) / 4), (unsigned int)k, 1u, 128u, &gate_up_pack)) {
    if (use_128b && (inter % QK8_1) == 0) {
      k_qwen4moe_ptrs_q4k_gate_up_swiglu_q8_128b_f32<<<dim3(inter / QK8_1, k), 256, 0, g_stream>>>(
          g_q4_lru.d_ptrs, g_q4_lru.d_ptrs + 64, g_q4k_mmvq_y, mid_q8, hidden, inter);
      fused_q8_mid = true;
    } else if (use_128b) {
      k_qwen4moe_ptrs_q4k_gate_up_swiglu_128b_f32<<<dim3((inter + 3) / 4, k), 128, 0, g_stream>>>(
          g_q4_lru.d_ptrs, g_q4_lru.d_ptrs + 64, g_q4k_mmvq_y, scratch_mid, hidden, inter);
    } else {
      k_qwen4moe_ptrs_q4k_gate_up_swiglu_f32<<<dim3(inter, k), dim3(warp_size, 4), 0, g_stream>>>(
          g_q4_lru.d_ptrs, g_q4_lru.d_ptrs + 64, g_q4k_mmvq_y, scratch_mid, hidden, inter);
    }
  }

  if (!fused_q8_mid) {
    quantize_q8_1<<<dim3((inter + 255) / 256, k), 256, 0, g_stream>>>(scratch_mid, mid_q8, inter);
  }

  FakSlotArgPack down_pack = {
      (uint64_t)(uintptr_t)(g_q4_lru.d_ptrs + 128),
      (uint64_t)(uintptr_t)mid_q8,
      (uint64_t)(uintptr_t)d_weights,
      (uint64_t)(uintptr_t)out,
      (uint64_t)(uint32_t)k,
      (uint64_t)(uint32_t)inter,
      (uint64_t)(uint32_t)hidden,
      0u};
  if (!fcuda_hotreload_try_argpack_slot(
          FCUDA_HR_ARGPACK_QWEN4_MOE_DECODE_DOWN,
          (unsigned int)((hidden + 3) / 4), 1u, 1u, 128u, &down_pack)) {
    if (use_128b) {
      k_qwen4moe_ptrs_q4k_down_reduce_128b_f32<<<(hidden + 3) / 4, 128, 0, g_stream>>>(
          g_q4_lru.d_ptrs + 128, mid_q8, d_weights, out, k, inter, hidden);
    } else {
      k_qwen4moe_ptrs_q4k_down_reduce_1warp_f32<<<(hidden + 3) / 4, dim3(warp_size, 4), 0, g_stream>>>(
          g_q4_lru.d_ptrs + 128, mid_q8, d_weights, out, k, inter, hidden);
    }
  }
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_moe_q4k_mapped_lru_step_f32(
    int layer,
    const uint8_t *gate_mapped, const uint8_t *up_mapped, const uint8_t *down_mapped,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const int *d_ids, const float *d_weights, int k,
    const float *x, float *out, float *scratch_mid, float *scratch_down,
    int inter, int hidden) {
  return fcuda_qwen4moe_moe_q4k_mapped_lru_step_ex_f32(
      layer, gate_mapped, up_mapped, down_mapped, gate_stride, up_stride, down_stride,
      d_ids, d_weights, k, x, out, scratch_mid, scratch_down, inter, hidden, 0);
}


extern "C" int fcuda_qwen4moe_prefill_stage_begin(
    int layer,
    const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped,
    size_t g_stride, size_t u_stride, size_t d_stride,
    const int *h_eids, int n_eids) {
  if (!g_q4_lru.ready || g_q4_lru.pf_cap <= 0 || !h_eids || n_eids <= 0) return 0;
  if (layer < 0 || layer >= g_q4_lru.num_layers || !g_mapped || !u_mapped || !d_mapped) return 0;
  for (int i = 0; i < g_q4_lru.num_experts && i < 512; ++i) g_q4_lru.pf_slots[i] = -1;
  int pf_idx = 0;
  int promo_budget = (g_q4_lru.used < g_q4_lru.max_slots) ? 256 : (n_eids <= 192 ? 4 : 0);
  int promoted = 0;
  for (int i = 0; i < n_eids; ++i) {
    int eid = h_eids[i];
    if (eid < 0 || eid >= g_q4_lru.num_experts || eid >= 512) continue;
    int key = layer * g_q4_lru.num_experts + eid;
    int lru_slot = g_q4_lru.cpu_slot_map[key];
    if (lru_slot >= 0) {
      uint8_t cur = g_q4_lru.h_ref_bits[lru_slot];
      uint8_t freq = cur & Q4_LRU_FREQ_MASK;
      if (freq < Q4_LRU_FREQ_MAX) freq++;
      g_q4_lru.h_ref_bits[lru_slot] = (uint8_t)((cur & Q4_LRU_DECODE_BIT) | freq);
      g_q4_lru.pf_slots[eid] = lru_slot;
      continue;
    }
    int slot = -1;
    bool into_lru = false;
    if (promoted < promo_budget && g_q4_lru.max_slots > 0) {
      if (g_q4_lru.used < g_q4_lru.max_slots) {
        slot = g_q4_lru.used++;
        into_lru = true;
      } else {
        for (int tries = 0; tries < g_q4_lru.max_slots; ++tries) {
          int cand = g_q4_lru.clock_hand;
          g_q4_lru.clock_hand = (cand + 1) % g_q4_lru.max_slots;
          if (g_q4_lru.meta[cand].layer == layer) continue;
          uint8_t ref = g_q4_lru.h_ref_bits[cand];
          uint8_t freq = ref & Q4_LRU_FREQ_MASK;
          if ((ref & Q4_LRU_DECODE_BIT) != 0 && freq >= 2u) {
            continue;
          }
          if (freq > 0) {
            freq--;
            g_q4_lru.h_ref_bits[cand] = (freq > 0) ? (uint8_t)((ref & Q4_LRU_DECODE_BIT) | freq) : 0u;
            continue;
          }
          int old_key = g_q4_lru.meta[cand].layer * g_q4_lru.num_experts + g_q4_lru.meta[cand].eid;
          if (old_key >= 0) {
            g_q4_lru.cpu_slot_map[old_key] = -1;
            k_qwen4moe_set_i32<<<1, 1, 0, g_q4_lru.h2d_stream>>>(g_q4_lru.d_slot_map, old_key, -1);
          }
          slot = cand;
          into_lru = true;
          break;
        }
      }
    }
    if (into_lru && slot >= 0) {
      promoted++;
      g_q4_lru.promotions++;
      g_q4_lru.meta[slot].layer = layer;
      g_q4_lru.meta[slot].eid = eid;
      g_q4_lru.cpu_slot_map[key] = slot;
      g_q4_lru.h_ref_bits[slot] = 1u;
      g_q4_lru.pf_slots[eid] = slot;
      cudaMemcpyAsync(g_q4_lru.d_gate + (size_t)slot * g_stride, g_mapped + (size_t)eid * g_stride, g_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
      cudaMemcpyAsync(g_q4_lru.d_up + (size_t)slot * u_stride, u_mapped + (size_t)eid * u_stride, u_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
      cudaMemcpyAsync(g_q4_lru.d_down + (size_t)slot * d_stride, d_mapped + (size_t)eid * d_stride, d_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
      k_qwen4moe_set_i32<<<1, 1, 0, g_q4_lru.h2d_stream>>>(g_q4_lru.d_slot_map, key, slot);
    } else if (pf_idx < g_q4_lru.pf_cap) {
      slot = g_q4_lru.pf_base + pf_idx++;
      g_q4_lru.pf_slots[eid] = slot;
      cudaMemcpyAsync(g_q4_lru.d_gate + (size_t)slot * g_stride, g_mapped + (size_t)eid * g_stride, g_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
      cudaMemcpyAsync(g_q4_lru.d_up + (size_t)slot * u_stride, u_mapped + (size_t)eid * u_stride, u_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
      cudaMemcpyAsync(g_q4_lru.d_down + (size_t)slot * d_stride, d_mapped + (size_t)eid * d_stride, d_stride, cudaMemcpyHostToDevice, g_q4_lru.h2d_stream);
    }
  }
  cudaEventRecord(g_q4_lru.pf_ev, g_q4_lru.h2d_stream);
  return 1;
}

extern "C" int fcuda_qwen4moe_prefill_stage_wait(void) {
  if (!g_q4_lru.ready || g_q4_lru.pf_cap <= 0) return 0;
  return (int)cudaStreamWaitEvent(g_stream, g_q4_lru.pf_ev, 0);
}

extern "C" int fcuda_qwen4moe_moe_q4k_prefill_staged_expert_f32(
    const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab,
    size_t gate_stride, size_t up_stride, size_t down_stride, int eid,
    const float *d_x, float *d_moe_out, float *d_gather_x,
    float *d_exp_g, float *d_exp_u, float *d_exp_mid, float *d_exp_down,
    const int *host_row_ids, const float *host_weights,
    int *dev_row_ids, float *dev_weights, int k, int inter, int hidden) {
  if (g_q4_lru.ready && eid >= 0 && eid < 512 && g_q4_lru.pf_slots[eid] >= 0) {
    int slot = g_q4_lru.pf_slots[eid];
    return fcuda_qwen4moe_moe_q4k_slab_prefill_expert_f32(
        g_q4_lru.d_gate + (size_t)slot * gate_stride,
        g_q4_lru.d_up + (size_t)slot * up_stride,
        g_q4_lru.d_down + (size_t)slot * down_stride,
        gate_stride, up_stride, down_stride, 0,
        d_x, d_moe_out, d_gather_x, d_exp_g, d_exp_u, d_exp_mid, d_exp_down,
        host_row_ids, host_weights, dev_row_ids, dev_weights, k, inter, hidden);
  }
  return fcuda_qwen4moe_moe_q4k_slab_prefill_expert_f32(
      gate_slab, up_slab, down_slab, gate_stride, up_stride, down_stride, eid,
      d_x, d_moe_out, d_gather_x, d_exp_g, d_exp_u, d_exp_mid, d_exp_down,
      host_row_ids, host_weights, dev_row_ids, dev_weights, k, inter, hidden);
}



__launch_bounds__(128, 4)
__global__ void k_qwen4moe_prefill_gate_up_swiglu_q4k_q8_f32(
    const uint8_t *const *__restrict__ gate_ptrs,
    const uint8_t *const *__restrict__ up_ptrs,
    const int *__restrict__ offsets,
    const int *__restrict__ row_ids,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ d_x_q8,
    float *__restrict__ d_mid_all,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  constexpr int qi = dot_q4::qi;
  constexpr int vdr = dot_q4::vdr;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const int row = (int)blockIdx.x * 4 + (int)threadIdx.y;
  const int e = (int)blockIdx.y;
  if (row >= inter) return;
  const int start = offsets[e];
  const int end = offsets[e + 1];
  if (start >= end) return;

  const void *vg = gate_ptrs[e];
  const void *vu = up_ptrs[e];
  const int lane = (int)threadIdx.x;
  const int blocks_per_row = in_dim / QK_K;
  const int x_q8_stride = in_dim / QK8_1;

  for (int t0 = start; t0 < end; t0 += 8) {
    const int nt = (end - t0 < 8) ? (end - t0) : 8;
    int rids[8];
    float tg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float tu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      rids[j] = (j < nt) ? row_ids[t0 + j] : 0;
    }
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const int kqs = vdr * (lane % (qi / vdr));
      const int ib = row * blocks_per_row + kbx;
      for (int j = 0; j < nt; ++j) {
        const block_q8_1 *yj = d_x_q8 + (size_t)rids[j] * x_q8_stride + kby;
        tg[j] += dot_q4::run(vg, yj, ib, kqs);
        tu[j] += dot_q4::run(vu, yj, ib, kqs);
      }
    }
    for (int j = 0; j < nt; ++j) {
      float g = warp_reduce_sum<warp_size>(tg[j]);
      float u = warp_reduce_sum<warp_size>(tu[j]);
      if (lane == 0) {
        d_mid_all[(size_t)(t0 + j) * inter + row] = qwen4moe_silu(g) * u;
      }
    }
  }
}

__launch_bounds__(128, 4)
__global__ void k_qwen4moe_prefill_down_q4k_q8_f32(
    const uint8_t *const *__restrict__ down_ptrs,
    const int *__restrict__ offsets,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ d_mid_q8,
    float *__restrict__ d_down_all,
    int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  constexpr int qi = dot_q4::qi;
  constexpr int vdr = dot_q4::vdr;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const int row = (int)blockIdx.x * 4 + (int)threadIdx.y;
  const int e = (int)blockIdx.y;
  if (row >= hidden) return;
  const int start = offsets[e];
  const int end = offsets[e + 1];
  if (start >= end) return;

  const void *vd = down_ptrs[e];
  const int lane = (int)threadIdx.x;
  const int blocks_per_row = inter / QK_K;
  const int mid_q8_stride = inter / QK8_1;

  for (int t0 = start; t0 < end; t0 += 8) {
    const int nt = (end - t0 < 8) ? (end - t0) : 8;
    float td[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const int kqs = vdr * (lane % (qi / vdr));
      const int ib = row * blocks_per_row + kbx;
      for (int j = 0; j < nt; ++j) {
        const block_q8_1 *yj = d_mid_q8 + (size_t)(t0 + j) * mid_q8_stride + kby;
        td[j] += dot_q4::run(vd, yj, ib, kqs);
      }
    }
    for (int j = 0; j < nt; ++j) {
      float d = warp_reduce_sum<warp_size>(td[j]);
      if (lane == 0) {
        d_down_all[(size_t)(t0 + j) * hidden + row] = d;
      }
    }
  }
}

__global__ void k_qwen4moe_prefill_reduce_tokens_f32(
    const float *__restrict__ d_down_all,
    const int *__restrict__ tok_m,
    const float *__restrict__ tok_w,
    float *__restrict__ d_moe_out,
    int P, int top_k, int hidden) {
  const int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int tok = (int)blockIdx.y;
  if (col >= hidden || tok >= P) return;
  float acc = 0.0f;
  const int base = tok * top_k;
  for (int k = 0; k < top_k; ++k) {
    const int m = tok_m[base + k];
    const float w = tok_w[base + k];
    acc += w * d_down_all[(size_t)m * hidden + col];
  }
  d_moe_out[(size_t)tok * hidden + col] = acc;
}

struct qwen4_pf_moe_scratch {
  trantor_q4k_mmvq::block_q8_1 *d_x_q8;
  size_t x_q8_cap;
  float *d_mid_all;
  size_t mid_cap;
  trantor_q4k_mmvq::block_q8_1 *d_mid_q8;
  size_t mid_q8_cap;
  float *d_down_all;
  size_t down_cap;
  uint8_t *h_meta_pin;
  uint8_t *d_meta;
  size_t meta_cap;
  size_t meta_pin_cap;
  size_t meta_pin_off;
};
static qwen4_pf_moe_scratch g_q4_pf_moe = {};

extern "C" int fcuda_qwen4moe_moe_q4k_prefill_layer_f32(
    const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const int *h_eids, int n_eids,
    const int *h_offsets, const int *h_row_ids,
    const int *h_tok_m, const float *h_tok_w,
    const float *d_x, float *d_moe_out,
    int P, int top_k, int M, int inter, int hidden) {
  using namespace trantor_q4k_mmvq;
  if (!gate_slab || !up_slab || !down_slab || !h_eids || !h_offsets || !h_row_ids ||
      !h_tok_m || !h_tok_w || !d_x || !d_moe_out || n_eids <= 0 || P <= 0 || M <= 0) return -1;
  if ((hidden % QK_K) != 0 || (inter % QK_K) != 0) return -2;

  size_t need_xq8 = (size_t)P * (size_t)(hidden / QK8_1);
  if (!g_q4_pf_moe.d_x_q8 || need_xq8 > g_q4_pf_moe.x_q8_cap) {
    if (g_q4_pf_moe.d_x_q8) { trantor_alloc_untrack(g_q4_pf_moe.d_x_q8); cudaFree(g_q4_pf_moe.d_x_q8); }
    g_q4_pf_moe.d_x_q8 = nullptr; g_q4_pf_moe.x_q8_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_pf_moe.d_x_q8, need_xq8 * sizeof(block_q8_1))) != cudaSuccess || !g_q4_pf_moe.d_x_q8) { g_q4_pf_moe.d_x_q8 = nullptr; return -3; }
    trantor_alloc_track(g_q4_pf_moe.d_x_q8, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-moe-xq8"), need_xq8 * sizeof(block_q8_1));
    g_q4_pf_moe.x_q8_cap = need_xq8;
  }
  size_t need_mid = (size_t)M * (size_t)inter;
  if (!g_q4_pf_moe.d_mid_all || need_mid > g_q4_pf_moe.mid_cap) {
    if (g_q4_pf_moe.d_mid_all) { trantor_alloc_untrack(g_q4_pf_moe.d_mid_all); cudaFree(g_q4_pf_moe.d_mid_all); }
    g_q4_pf_moe.d_mid_all = nullptr; g_q4_pf_moe.mid_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_pf_moe.d_mid_all, need_mid * sizeof(float))) != cudaSuccess || !g_q4_pf_moe.d_mid_all) { g_q4_pf_moe.d_mid_all = nullptr; return -4; }
    trantor_alloc_track(g_q4_pf_moe.d_mid_all, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-moe-mid"), need_mid * sizeof(float));
    g_q4_pf_moe.mid_cap = need_mid;
  }
  size_t need_mq8 = (size_t)M * (size_t)(inter / QK8_1);
  if (!g_q4_pf_moe.d_mid_q8 || need_mq8 > g_q4_pf_moe.mid_q8_cap) {
    if (g_q4_pf_moe.d_mid_q8) { trantor_alloc_untrack(g_q4_pf_moe.d_mid_q8); cudaFree(g_q4_pf_moe.d_mid_q8); }
    g_q4_pf_moe.d_mid_q8 = nullptr; g_q4_pf_moe.mid_q8_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_pf_moe.d_mid_q8, need_mq8 * sizeof(block_q8_1))) != cudaSuccess || !g_q4_pf_moe.d_mid_q8) { g_q4_pf_moe.d_mid_q8 = nullptr; return -5; }
    trantor_alloc_track(g_q4_pf_moe.d_mid_q8, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-moe-midq8"), need_mq8 * sizeof(block_q8_1));
    g_q4_pf_moe.mid_q8_cap = need_mq8;
  }
  size_t need_down = (size_t)M * (size_t)hidden;
  if (!g_q4_pf_moe.d_down_all || need_down > g_q4_pf_moe.down_cap) {
    if (g_q4_pf_moe.d_down_all) { trantor_alloc_untrack(g_q4_pf_moe.d_down_all); cudaFree(g_q4_pf_moe.d_down_all); }
    g_q4_pf_moe.d_down_all = nullptr; g_q4_pf_moe.down_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_pf_moe.d_down_all, need_down * sizeof(float))) != cudaSuccess || !g_q4_pf_moe.d_down_all) { g_q4_pf_moe.d_down_all = nullptr; return -6; }
    trantor_alloc_track(g_q4_pf_moe.d_down_all, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-moe-down"), need_down * sizeof(float));
    g_q4_pf_moe.down_cap = need_down;
  }

  auto align16 = [](size_t x) -> size_t { return (x + 15) & ~(size_t)15; };
  size_t off_g = 0;
  size_t off_u = align16(off_g + (size_t)n_eids * sizeof(const uint8_t *));
  size_t off_d = align16(off_u + (size_t)n_eids * sizeof(const uint8_t *));
  size_t off_o = align16(off_d + (size_t)n_eids * sizeof(const uint8_t *));
  size_t off_r = align16(off_o + (size_t)(n_eids + 1) * sizeof(int));
  size_t off_tm = align16(off_r + (size_t)M * sizeof(int));
  size_t off_tw = align16(off_tm + (size_t)(P * top_k) * sizeof(int));
  size_t meta_bytes = align16(off_tw + (size_t)(P * top_k) * sizeof(float));

  if (!g_q4_pf_moe.d_meta || meta_bytes > g_q4_pf_moe.meta_cap) {
    if (g_q4_pf_moe.d_meta) { trantor_alloc_untrack(g_q4_pf_moe.d_meta); cudaFree(g_q4_pf_moe.d_meta); }
    g_q4_pf_moe.d_meta = nullptr; g_q4_pf_moe.meta_cap = 0;
    size_t ncap = meta_bytes > 262144 ? meta_bytes : 262144;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_pf_moe.d_meta, ncap)) != cudaSuccess || !g_q4_pf_moe.d_meta) { g_q4_pf_moe.d_meta = nullptr; return -7; }
    trantor_alloc_track(g_q4_pf_moe.d_meta, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-pf-moe-meta"), ncap);
    g_q4_pf_moe.meta_cap = ncap;
  }
  size_t want_pin = meta_bytes * 64;
  if (want_pin < (4u << 20)) want_pin = (4u << 20);
  if (want_pin > g_q4_pf_moe.meta_pin_cap) {
    if (g_q4_pf_moe.h_meta_pin) { cudaStreamSynchronize(g_stream); cudaFreeHost(g_q4_pf_moe.h_meta_pin); }
    g_q4_pf_moe.h_meta_pin = nullptr; g_q4_pf_moe.meta_pin_cap = 0; g_q4_pf_moe.meta_pin_off = 0;
    if (cudaHostAlloc(&g_q4_pf_moe.h_meta_pin, want_pin, cudaHostAllocDefault) != cudaSuccess) return -8;
    g_q4_pf_moe.meta_pin_cap = want_pin;
  }
  if (g_q4_pf_moe.meta_pin_off + meta_bytes > g_q4_pf_moe.meta_pin_cap) {
    cudaStreamSynchronize(g_stream);
    g_q4_pf_moe.meta_pin_off = 0;
  }
  uint8_t *hp = g_q4_pf_moe.h_meta_pin + g_q4_pf_moe.meta_pin_off;
  g_q4_pf_moe.meta_pin_off += meta_bytes;

  const uint8_t **hg = (const uint8_t **)(hp + off_g);
  const uint8_t **hu = (const uint8_t **)(hp + off_u);
  const uint8_t **hd = (const uint8_t **)(hp + off_d);
  for (int i = 0; i < n_eids; ++i) {
    int eid = h_eids[i];
    if (g_q4_lru.ready && eid >= 0 && eid < 512 && g_q4_lru.pf_slots[eid] >= 0) {
      int slot = g_q4_lru.pf_slots[eid];
      hg[i] = g_q4_lru.d_gate + (size_t)slot * gate_stride;
      hu[i] = g_q4_lru.d_up + (size_t)slot * up_stride;
      hd[i] = g_q4_lru.d_down + (size_t)slot * down_stride;
    } else {
      hg[i] = gate_slab + (size_t)eid * gate_stride;
      hu[i] = up_slab + (size_t)eid * up_stride;
      hd[i] = down_slab + (size_t)eid * down_stride;
    }
  }
  memcpy(hp + off_o, h_offsets, (size_t)(n_eids + 1) * sizeof(int));
  memcpy(hp + off_r, h_row_ids, (size_t)M * sizeof(int));
  memcpy(hp + off_tm, h_tok_m, (size_t)(P * top_k) * sizeof(int));
  memcpy(hp + off_tw, h_tok_w, (size_t)(P * top_k) * sizeof(float));

  cudaError_t e = cudaMemcpyAsync(g_q4_pf_moe.d_meta, hp, meta_bytes, cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;

  const uint8_t *const *dg = (const uint8_t *const *)(g_q4_pf_moe.d_meta + off_g);
  const uint8_t *const *du = (const uint8_t *const *)(g_q4_pf_moe.d_meta + off_u);
  const uint8_t *const *dd = (const uint8_t *const *)(g_q4_pf_moe.d_meta + off_d);
  const int *doff = (const int *)(g_q4_pf_moe.d_meta + off_o);
  const int *drids = (const int *)(g_q4_pf_moe.d_meta + off_r);
  const int *dtm = (const int *)(g_q4_pf_moe.d_meta + off_tm);
  const float *dtw = (const float *)(g_q4_pf_moe.d_meta + off_tw);

  quantize_q8_1<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(d_x, g_q4_pf_moe.d_x_q8, hidden);
  k_qwen4moe_prefill_gate_up_swiglu_q4k_q8_f32<<<dim3((inter + 3) / 4, n_eids), dim3(32, 4), 0, g_stream>>>(
      dg, du, doff, drids, g_q4_pf_moe.d_x_q8, g_q4_pf_moe.d_mid_all, hidden, inter);
  quantize_q8_1<<<dim3((inter + 255) / 256, M), 256, 0, g_stream>>>(g_q4_pf_moe.d_mid_all, g_q4_pf_moe.d_mid_q8, inter);
  k_qwen4moe_prefill_down_q4k_q8_f32<<<dim3((hidden + 3) / 4, n_eids), dim3(32, 4), 0, g_stream>>>(
      dd, doff, g_q4_pf_moe.d_mid_q8, g_q4_pf_moe.d_down_all, inter, hidden);
  k_qwen4moe_prefill_reduce_tokens_f32<<<dim3((hidden + 255) / 256, P), 256, 0, g_stream>>>(
      g_q4_pf_moe.d_down_all, dtm, dtw, d_moe_out, P, top_k, hidden);
  return (int)cudaGetLastError();
}


__global__ void k_qwen4moe_route_topk_batch_f32(
    const float *__restrict__ logits,
    int *__restrict__ out_ids,
    float *__restrict__ out_w,
    int P, int n_experts, int top_k, int norm_topk) {
  const int tok = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (tok >= P) return;

  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  __shared__ float s_prob[256];

  const float *row = logits + (size_t)tok * n_experts;
  float v = (tid < n_experts) ? row[tid] : -3.402823466e+38f;
  s_val[tid] = v;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off && s_val[tid + off] > s_val[tid]) s_val[tid] = s_val[tid + off];
    __syncthreads();
  }
  const float maxv = s_val[0];
  float ex = (tid < n_experts) ? expf(v - maxv) : 0.0f;
  s_prob[tid] = ex;
  s_val[tid] = ex;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) s_val[tid] += s_val[tid + off];
    __syncthreads();
  }
  const float inv_sum = (s_val[0] > 0.0f) ? (1.0f / s_val[0]) : 0.0f;
  s_prob[tid] = ex * inv_sum;
  __syncthreads();

  float wsum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    s_val[tid] = (tid < n_experts) ? s_prob[tid] : -1.0f;
    s_idx[tid] = tid;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) {
        float va = s_val[tid];
        float vb = s_val[tid + off];
        int ia = s_idx[tid];
        int ib = s_idx[tid + off];
        if (vb > va || (vb == va && ib < ia)) {
          s_val[tid] = vb;
          s_idx[tid] = ib;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      int best_i = s_idx[0];
      float best_v = s_val[0];
      out_ids[(size_t)tok * top_k + k] = best_i;
      out_w[(size_t)tok * top_k + k] = best_v;
      wsum += best_v;
      if (best_i >= 0 && best_i < n_experts) s_prob[best_i] = -2.0f;
    }
    __syncthreads();
  }
  if (norm_topk && tid == 0 && wsum > 0.0f) {
    float inv_w = 1.0f / wsum;
    for (int k = 0; k < top_k; ++k) {
      out_w[(size_t)tok * top_k + k] *= inv_w;
    }
  }
}

static int *g_q4_rt_d_ids = nullptr;
static float *g_q4_rt_d_w = nullptr;
static int *g_q4_rt_h_ids = nullptr;
static float *g_q4_rt_h_w = nullptr;
static int g_q4_rt_cap = 0;

extern "C" int fcuda_qwen4moe_route_topk_batch_f32(
    const float *d_logits, int *h_out_ids, float *h_out_w,
    int P, int n_experts, int top_k, int norm_topk) {
  if (!d_logits || !h_out_ids || !h_out_w || P <= 0 || n_experts <= 0 || n_experts > 256 || top_k <= 0) return -1;
  int total = P * top_k;
  if (!g_q4_rt_d_ids || !g_q4_rt_d_w || !g_q4_rt_h_ids || !g_q4_rt_h_w || total > g_q4_rt_cap) {
    int ncap = total > 8192 ? total : 8192;
    if (g_q4_rt_d_ids) { trantor_alloc_untrack(g_q4_rt_d_ids); cudaFree(g_q4_rt_d_ids); }
    if (g_q4_rt_d_w) { trantor_alloc_untrack(g_q4_rt_d_w); cudaFree(g_q4_rt_d_w); }
    if (g_q4_rt_h_ids) cudaFreeHost(g_q4_rt_h_ids);
    if (g_q4_rt_h_w) cudaFreeHost(g_q4_rt_h_w);
    g_q4_rt_d_ids = nullptr; g_q4_rt_d_w = nullptr; g_q4_rt_h_ids = nullptr; g_q4_rt_h_w = nullptr; g_q4_rt_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_rt_d_ids, (size_t)ncap * sizeof(int))) != cudaSuccess || !g_q4_rt_d_ids ||
        fcuda_alloc_status(cudaMalloc(&g_q4_rt_d_w, (size_t)ncap * sizeof(float))) != cudaSuccess || !g_q4_rt_d_w ||
        cudaHostAlloc(&g_q4_rt_h_ids, (size_t)ncap * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_q4_rt_h_w, (size_t)ncap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
      if (g_q4_rt_d_ids) { cudaFree(g_q4_rt_d_ids); g_q4_rt_d_ids = nullptr; }
      if (g_q4_rt_d_w) { cudaFree(g_q4_rt_d_w); g_q4_rt_d_w = nullptr; }
      if (g_q4_rt_h_ids) { cudaFreeHost(g_q4_rt_h_ids); g_q4_rt_h_ids = nullptr; }
      if (g_q4_rt_h_w) { cudaFreeHost(g_q4_rt_h_w); g_q4_rt_h_w = nullptr; }
      return -2;
    }
    trantor_alloc_track(g_q4_rt_d_ids, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-rt-ids"), (size_t)ncap * sizeof(int));
    trantor_alloc_track(g_q4_rt_d_w, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-rt-w"), (size_t)ncap * sizeof(float));
    g_q4_rt_cap = ncap;
  }
  k_qwen4moe_route_topk_batch_f32<<<P, 256, 0, g_stream>>>(
      d_logits, g_q4_rt_d_ids, g_q4_rt_d_w, P, n_experts, top_k, norm_topk);
  cudaError_t e = cudaMemcpyAsync(g_q4_rt_h_ids, g_q4_rt_d_ids, (size_t)total * sizeof(int), cudaMemcpyDeviceToHost, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(g_q4_rt_h_w, g_q4_rt_d_w, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamSynchronize(g_stream);
  if (e != cudaSuccess) return (int)e;
  memcpy(h_out_ids, g_q4_rt_h_ids, (size_t)total * sizeof(int));
  memcpy(h_out_w, g_q4_rt_h_w, (size_t)total * sizeof(float));
  return 0;
}

extern "C" void fcuda_qwen4moe_graph_reset(void) {
  if (g_q4_graph.exec) {
    cudaGraphExecDestroy(g_q4_graph.exec);
    g_q4_graph.exec = nullptr;
  }
  g_q4_graph.capturing = false;
  g_q4_graph.ready = false;
}

extern "C" int fcuda_qwen4moe_graph_begin_capture(void) {
  fcuda_qwen4moe_graph_reset();
  if (!g_q4_graph.d_step_params) {
    if (fcuda_alloc_status(cudaMalloc(&g_q4_graph.d_step_params, 6 * sizeof(int))) != cudaSuccess || !g_q4_graph.d_step_params) {
      g_q4_graph.d_step_params = nullptr;
      return -1;
    }
    trantor_alloc_track(g_q4_graph.d_step_params, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-graph-params"), 6 * sizeof(int));
  }
  if (!g_q4_graph.h_step_params) {
    if (cudaHostAlloc(&g_q4_graph.h_step_params, 6 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return -1;
  }
  if (!g_q4_graph.h_out_idx) {
    if (cudaHostAlloc(&g_q4_graph.h_out_idx, sizeof(int), cudaHostAllocDefault) != cudaSuccess) return -1;
  }
  cudaError_t e = cudaStreamSynchronize(g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed);
  if (e != cudaSuccess) return (int)e;
  g_q4_graph.capturing = true;
  return 0;
}

extern "C" int fcuda_qwen4moe_graph_end_capture(void) {
  g_q4_graph.capturing = false;
  cudaGraph_t graph = nullptr;
  cudaError_t e = cudaStreamEndCapture(g_stream, &graph);
  if (e != cudaSuccess || !graph) {
    if (graph) cudaGraphDestroy(graph);
    return e != cudaSuccess ? (int)e : -1;
  }
  e = cudaGraphInstantiate(&g_q4_graph.exec, graph, 0);
  cudaGraphDestroy(graph);
  if (e != cudaSuccess || !g_q4_graph.exec) {
    g_q4_graph.exec = nullptr;
    return e != cudaSuccess ? (int)e : -1;
  }
  g_q4_graph.ready = true;
  return 0;
}

extern "C" int fcuda_qwen4moe_graph_replay(
    int cur_pos, int pos_t, int pos_h, int pos_w, int ple_pos,
    const int *d_out_idx, int *out_idx) {
  if (!g_q4_graph.ready || !g_q4_graph.exec || !d_out_idx || !out_idx) return -1;
  static int timing_init = 0;
  static bool timing_on = false;
  static cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  static double sum_ms = 0.0;
  static int cnt = 0;
  if (!timing_init) {
    timing_init = 1;
    timing_on = (getenv("TRANTOR_QWEN4_GRAPH_TIMING") != nullptr);
    if (timing_on) {
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
    }
  }
  g_q4_graph.h_step_params[0] = cur_pos;
  g_q4_graph.h_step_params[1] = pos_t;
  g_q4_graph.h_step_params[2] = pos_h;
  g_q4_graph.h_step_params[3] = pos_w;
  g_q4_graph.h_step_params[4] = ple_pos;
  g_q4_graph.h_step_params[5] = 0;
  cudaError_t e = cudaMemcpyAsync(g_q4_graph.d_step_params, g_q4_graph.h_step_params, 6 * sizeof(int), cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  if (timing_on) cudaEventRecord(ev0, g_stream);
  e = cudaGraphLaunch(g_q4_graph.exec, g_stream);
  if (e != cudaSuccess) return (int)e;
  if (timing_on) cudaEventRecord(ev1, g_stream);
  e = cudaMemcpyAsync(g_q4_graph.h_out_idx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamSynchronize(g_stream);
  if (e != cudaSuccess) return (int)e;
  if (timing_on) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    sum_ms += ms;
    cnt++;
    if (cnt % 64 == 0) {
      fprintf(stderr, "qwen4_graph_timing replays=%d avg_gpu_ms=%.3f (%.2f tok/s GPU-only)\n", cnt, sum_ms / cnt, 1000.0 / (sum_ms / cnt));
    }
  }
  *out_idx = *g_q4_graph.h_out_idx;
  return 0;
}


__global__ void k_qwen4moe_silu_scale_slice_q8_f32(
    const float *src, float *dst, int n, float scale, void *q_scratch) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (i >= n) return;
  float out_v = qwen4moe_silu(src[i] * scale);
  dst[i] = out_v;
  if (q_scratch) {
    signed char *qcodes = (signed char *)q_scratch;
    float *qscales = (float *)(qcodes + n);
    float a = q8_activation_warp_max(fabsf(out_v));
    float sc = a / 127.0f;
    if ((i & 31) == 0) qscales[i >> 5] = sc;
    float qinv = sc > 0.0f ? 1.0f / sc : 0.0f;
    qcodes[i] = sc > 0.0f ? q8round_dev(out_v * qinv) : (signed char)0;
  }
}

extern "C" int fcuda_qwen4moe_grouped_rmsnorm_q8_f32(
    const float *x, const float *w, float *y, void *q_scratch,
    int hc_count, int hidden, float eps, int gain1p) {
  if (!x || !y || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_grouped_rmsnorm_f32<<<hc_count, 256, 0, g_stream>>>(x, w, y, hc_count, hidden, eps, gain1p, q_scratch);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_mhc_collapse_q8_f32(
    const float *normed, const float *up_out, float *collapsed, void *q_scratch,
    int hc_count, int hidden) {
  if (!normed || !up_out || !collapsed || hc_count <= 0 || hidden <= 0) return -1;
  k_qwen4moe_mhc_collapse_f32<<<(hidden + 255) / 256, 256, 0, g_stream>>>(normed, up_out, collapsed, hc_count, hidden, q_scratch);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_silu_scale_slice_q8_f32(
    const float *src, float *dst, void *q_scratch, int n, float scale) {
  if (!src || !dst || n <= 0) return -1;
  k_qwen4moe_silu_scale_slice_q8_f32<<<(n + 255) / 256, 256, 0, g_stream>>>(src, dst, n, scale, q_scratch);
  return (int)cudaGetLastError();
}

#endif
#endif
