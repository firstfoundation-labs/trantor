#ifndef TRANTOR_QWEN4MOE_DECODE_FAST_CUH
#define TRANTOR_QWEN4MOE_DECODE_FAST_CUH

#ifdef __CUDACC__
#ifndef TRANTOR_CUDA_DEVICE_SCOPE_HOST_TEST

struct qwen4_block_q5_K {
  half2 dm;
  uint8_t scales[12];
  uint8_t qh[32];
  uint8_t qs[128];
};
static_assert(sizeof(qwen4_block_q5_K) == 176, "Q5_K block is 176 bytes");

struct qwen4_block_q6_K {
  uint8_t ql[128];
  uint8_t qh[64];
  int8_t scales[16];
  __half d;
};
static_assert(sizeof(qwen4_block_q6_K) == 210, "Q6_K block is 210 bytes");

static __device__ __forceinline__ int qwen4_get_int_b2(const void *p, int i) {
  const uint16_t *v = (const uint16_t *)p;
  return (int)((uint32_t)v[2 * i] | ((uint32_t)v[2 * i + 1] << 16));
}

static __device__ __forceinline__ int qwen4_get_int_b2_cs(const void *p, int i) {
  const uint16_t *v = (const uint16_t *)p;
  const uint32_t lo = (uint32_t)__ldcs(&v[2 * i]);
  const uint32_t hi = (uint32_t)__ldcs(&v[2 * i + 1]);
  return (int)(lo | (hi << 16));
}

static __device__ __forceinline__ float qwen4_vec_dot_q5k_q8_1(
    const void *__restrict__ vbq, const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_1,
    int kbx, int iqs) {
  const qwen4_block_q5_K *bq5_K = (const qwen4_block_q5_K *)vbq + kbx;
  int vl[2];
  int vh[2];
  int u[4];
  float d8[2];
  const int bq8_offset = 2 * ((iqs / 2) / 4);
  const int *ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
  const int *qh = (const int *)(bq5_K->qh + 4 * ((iqs / 2) % 4));
  vl[0] = ql[0];
  vl[1] = ql[4];
  vh[0] = qh[0] >> bq8_offset;
  vh[1] = qh[4] >> bq8_offset;
  const uint16_t *scales = (const uint16_t *)bq5_K->scales;
  uint16_t aux[2];
  const int j = bq8_offset / 2;
  if (j < 2) {
    aux[0] = scales[j + 0] & 0x3f3f;
    aux[1] = scales[j + 2] & 0x3f3f;
  } else {
    aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
    aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
  }
  const uint8_t *sc = (const uint8_t *)aux;
  const uint8_t *m = sc + 2;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const trantor_q4k_mmvq::block_q8_1 *bq8i = bq8_1 + bq8_offset + i;
    d8[i] = __low2float(bq8i->ds);
    const int *q8 = (const int *)bq8i->qs + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
  }
  float sumf_d = 0.0f;
  float sumf_m = 0.0f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int v0i = ((vl[0] >> (4 * i)) & 0x0F0F0F0F) | (((vh[0] >> i) << 4) & 0x10101010);
    const int v1i = ((vl[1] >> (4 * i)) & 0x0F0F0F0F) | (((vh[1] >> i) << 4) & 0x10101010);
    const int dot1 = __dp4a(v0i, u[2 * i + 0], __dp4a(v1i, u[2 * i + 1], 0));
    const int dot2 = __dp4a(0x01010101, u[2 * i + 0], __dp4a(0x01010101, u[2 * i + 1], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);
  }
  const float2 dm5f = __half22float2(bq5_K->dm);
  return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

static __device__ __forceinline__ float qwen4_vec_dot_q6k_q8_1(
    const void *__restrict__ vbq, const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_1,
    int kbx, int iqs) {
  const qwen4_block_q6_K *bq6_K = (const qwen4_block_q6_K *)vbq + kbx;
  const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
  const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
  const int vh_shift = 2 * ((iqs % 16) / 8);
  const int vl = qwen4_get_int_b2(bq6_K->ql, iqs);
  const int vh = qwen4_get_int_b2(bq6_K->qh, 8 * (iqs / 16) + (iqs % 8)) >> vh_shift;
  const int8_t *scales = bq6_K->scales + scale_offset;
  float sumf = 0.0f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const trantor_q4k_mmvq::block_q8_1 *bq8i = bq8_1 + bq8_offset + 2 * i;
    const int u = ((const int *)bq8i->qs)[iqs % 8];
    const float d8 = __low2float(bq8i->ds);
    const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
    const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
    const int vi = __vsubss4(vil | vih, 0x20202020);
    sumf += d8 * (__dp4a(vi, u, 0) * (int)scales[4 * i]);
  }
  return __half2float(bq6_K->d) * sumf;
}

static __device__ __forceinline__ float qwen4_vec_dot_q4k_q8_1_128b(
    const trantor_q4k_mmvq::block_q4_K *__restrict__ bq4,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_base,
    int t8) {
  const uint4 hdr = __ldcs((const uint4 *)bq4);
  const uint4 wq = __ldcs((const uint4 *)bq4->qs + t8);
  const int c = t8 >> 1;
  const int half = t8 & 1;
  const uint16_t *scales = (const uint16_t *)&hdr.y;
  uint16_t aux[2];
  if (c < 2) {
    aux[0] = scales[c + 0] & 0x3f3f;
    aux[1] = scales[c + 2] & 0x3f3f;
  } else {
    aux[0] = ((scales[c + 2] >> 0) & 0x0f0f) | ((scales[c - 2] & 0xc0c0) >> 2);
    aux[1] = ((scales[c + 2] >> 4) & 0x0f0f) | ((scales[c - 0] & 0xc0c0) >> 2);
  }
  const uint8_t *sc = (const uint8_t *)aux;
  const uint8_t *m = sc + 2;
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
  int dot1_0 = __dp4a(v0_0, u0_0, __dp4a(v0_1, u0_1, __dp4a(v0_2, u0_2, __dp4a(v0_3, u0_3, 0))));
  int dot2_0 = __dp4a(0x01010101, u0_0, __dp4a(0x01010101, u0_1, __dp4a(0x01010101, u0_2, __dp4a(0x01010101, u0_3, 0))));
  int dot1_1 = __dp4a(v1_0, u1_0, __dp4a(v1_1, u1_1, __dp4a(v1_2, u1_2, __dp4a(v1_3, u1_3, 0))));
  int dot2_1 = __dp4a(0x01010101, u1_0, __dp4a(0x01010101, u1_1, __dp4a(0x01010101, u1_2, __dp4a(0x01010101, u1_3, 0))));
  const float d8_0 = __low2float(__ldg(&bq8_0->ds));
  const float d8_1 = __low2float(__ldg(&bq8_1->ds));
  const half2 dm = *(const half2 *)&hdr.x;
  const float2 dm4f = __half22float2(dm);
  const float sumf_d = d8_0 * (float)(dot1_0 * (int)sc[0]) + d8_1 * (float)(dot1_1 * (int)sc[1]);
  const float sumf_m = d8_0 * (float)(dot2_0 * (int)m[0]) + d8_1 * (float)(dot2_1 * (int)m[1]);
  return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__global__ void k_qwen4moe_f32_gemv_1warp(
    const float *__restrict__ W, const float *__restrict__ X, float *__restrict__ Y,
    int out, int in) {
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int o = (int)blockIdx.x * 4 + warp;
  if (o >= out) return;
  const float *wr = W + (size_t)o * in;
  float sum = 0.0f;
  const int in4 = in >> 2;
  const float4 *w4 = (const float4 *)wr;
  const float4 *x4 = (const float4 *)X;
  for (int i = lane; i < in4; i += 32) {
    const float4 a = __ldcs(&w4[i]);
    const float4 b = __ldg(&x4[i]);
    sum = fmaf(a.x, b.x, sum);
    sum = fmaf(a.y, b.y, sum);
    sum = fmaf(a.z, b.z, sum);
    sum = fmaf(a.w, b.w, sum);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  if (lane == 0) Y[o] = sum;
}

__global__ void k_qwen4moe_f32_gemv_4warp(
    const float *__restrict__ W, const float *__restrict__ X, float *__restrict__ Y,
    int out, int in) {
  const int o = (int)blockIdx.x;
  if (o >= out) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int in4 = in >> 2;
  const float4 *w4 = (const float4 *)(W + (size_t)o * in);
  const float4 *x4 = (const float4 *)X;
  float sum = 0.0f;
  for (int i = tid; i < in4; i += 128) {
    const float4 a = __ldcs(&w4[i]);
    const float4 b = __ldg(&x4[i]);
    sum = fmaf(a.x, b.x, sum);
    sum = fmaf(a.y, b.y, sum);
    sum = fmaf(a.z, b.z, sum);
    sum = fmaf(a.w, b.w, sum);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  __shared__ float sw[4];
  if (lane == 0) sw[warp] = sum;
  __syncthreads();
  if (tid == 0) Y[o] = sw[0] + sw[1] + sw[2] + sw[3];
}

extern "C" int fcuda_qwen4moe_f32_gemv_f32(
    const float *W, const float *X, float *Y, int out, int in) {
  if (!W || !X || !Y || out <= 0 || in <= 0) return -1;
  if ((in & 3) != 0 || ((uintptr_t)W & 15) != 0 || ((uintptr_t)X & 15) != 0) {
    fcuda_matmul_f32(W, X, Y, out, in, 1);
    return (int)cudaGetLastError();
  }
  if (out <= 512 && in >= 1024) {
    k_qwen4moe_f32_gemv_4warp<<<out, 128, 0, g_stream>>>(W, X, Y, out, in);
  } else {
    k_qwen4moe_f32_gemv_1warp<<<(out + 3) / 4, 128, 0, g_stream>>>(W, X, Y, out, in);
  }
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_f16_gemv_1warp(
    const __half *__restrict__ W, const float *__restrict__ X, float *__restrict__ Y,
    int out, int in) {
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int o = (int)blockIdx.x * 4 + warp;
  if (o >= out) return;
  const int in8 = in >> 3;
  const uint4 *w8 = (const uint4 *)(W + (size_t)o * in);
  const float4 *x4 = (const float4 *)X;
  float sum = 0.0f;
  for (int i = lane; i < in8; i += 32) {
    const uint4 h = __ldcs(&w8[i]);
    const half2 *hp = (const half2 *)&h;
    const float4 xa = __ldg(&x4[2 * i]);
    const float4 xb = __ldg(&x4[2 * i + 1]);
    const float2 w0 = __half22float2(hp[0]);
    const float2 w1 = __half22float2(hp[1]);
    const float2 w2 = __half22float2(hp[2]);
    const float2 w3 = __half22float2(hp[3]);
    sum = fmaf(w0.x, xa.x, sum);
    sum = fmaf(w0.y, xa.y, sum);
    sum = fmaf(w1.x, xa.z, sum);
    sum = fmaf(w1.y, xa.w, sum);
    sum = fmaf(w2.x, xb.x, sum);
    sum = fmaf(w2.y, xb.y, sum);
    sum = fmaf(w3.x, xb.z, sum);
    sum = fmaf(w3.y, xb.w, sum);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  if (lane == 0) Y[o] = sum;
}

__global__ void k_qwen4moe_f16_gemv_4warp(
    const __half *__restrict__ W, const float *__restrict__ X, float *__restrict__ Y,
    int out, int in) {
  const int o = (int)blockIdx.x;
  if (o >= out) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int in8 = in >> 3;
  const uint4 *w8 = (const uint4 *)(W + (size_t)o * in);
  const float4 *x4 = (const float4 *)X;
  float sum = 0.0f;
  for (int i = tid; i < in8; i += 128) {
    const uint4 h = __ldcs(&w8[i]);
    const half2 *hp = (const half2 *)&h;
    const float4 xa = __ldg(&x4[2 * i]);
    const float4 xb = __ldg(&x4[2 * i + 1]);
    const float2 w0 = __half22float2(hp[0]);
    const float2 w1 = __half22float2(hp[1]);
    const float2 w2 = __half22float2(hp[2]);
    const float2 w3 = __half22float2(hp[3]);
    sum = fmaf(w0.x, xa.x, sum);
    sum = fmaf(w0.y, xa.y, sum);
    sum = fmaf(w1.x, xa.z, sum);
    sum = fmaf(w1.y, xa.w, sum);
    sum = fmaf(w2.x, xb.x, sum);
    sum = fmaf(w2.y, xb.y, sum);
    sum = fmaf(w3.x, xb.z, sum);
    sum = fmaf(w3.y, xb.w, sum);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  __shared__ float sw[4];
  if (lane == 0) sw[warp] = sum;
  __syncthreads();
  if (tid == 0) Y[o] = sw[0] + sw[1] + sw[2] + sw[3];
}

extern "C" int fcuda_qwen4moe_f16_gemv_f32(
    const void *W, const float *X, float *Y, int out, int in, int col_major) {
  if (!W || !X || !Y || out <= 0 || in <= 0) return -1;
  if (col_major || (in & 7) != 0 || ((uintptr_t)W & 15) != 0 || ((uintptr_t)X & 15) != 0) {
    fcuda_matmul_f16(W, X, Y, out, in, 1, col_major);
    return (int)cudaGetLastError();
  }
  if (out <= 512 && in >= 1024) {
    k_qwen4moe_f16_gemv_4warp<<<out, 128, 0, g_stream>>>((const __half *)W, X, Y, out, in);
  } else {
    k_qwen4moe_f16_gemv_1warp<<<(out + 3) / 4, 128, 0, g_stream>>>((const __half *)W, X, Y, out, in);
  }
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_q8_gemv_wide_fast_f32(
    const signed char *__restrict__ W, const float *__restrict__ Wscale,
    const signed char *__restrict__ Xq, const float *__restrict__ Xscale,
    float *__restrict__ Y, int out, int in) {
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int o = (int)blockIdx.x * 4 + warp;
  if (o >= out) return;
  const int nblk = in >> 5;
  const int4 *w4 = (const int4 *)(W + (size_t)o * in);
  const int4 *x4 = (const int4 *)Xq;
  const float *ws = Wscale + (size_t)o * nblk;
  float sum = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    const int4 a0 = __ldcs(&w4[2 * b]);
    const int4 a1 = __ldcs(&w4[2 * b + 1]);
    const int4 x0 = __ldg(&x4[2 * b]);
    const int4 x1 = __ldg(&x4[2 * b + 1]);
    int acc = __dp4a(a0.x, x0.x, 0);
    acc = __dp4a(a0.y, x0.y, acc);
    acc = __dp4a(a0.z, x0.z, acc);
    acc = __dp4a(a0.w, x0.w, acc);
    acc = __dp4a(a1.x, x1.x, acc);
    acc = __dp4a(a1.y, x1.y, acc);
    acc = __dp4a(a1.z, x1.z, acc);
    acc = __dp4a(a1.w, x1.w, acc);
    sum += (float)acc * ws[b] * Xscale[b];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  if (lane == 0) Y[o] = sum;
}

__global__ void k_qwen4moe_q8_gemv_4warp_fast_f32(
    const signed char *__restrict__ W, const float *__restrict__ Wscale,
    const signed char *__restrict__ Xq, const float *__restrict__ Xscale,
    float *__restrict__ Y, int out, int in) {
  const int o = (int)blockIdx.x;
  if (o >= out) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nblk = in >> 5;
  const int4 *w4 = (const int4 *)(W + (size_t)o * in);
  const int4 *x4 = (const int4 *)Xq;
  const float *ws = Wscale + (size_t)o * nblk;
  float sum = 0.0f;
  for (int b = tid; b < nblk; b += 128) {
    const int4 a0 = __ldcs(&w4[2 * b]);
    const int4 a1 = __ldcs(&w4[2 * b + 1]);
    const int4 x0 = __ldg(&x4[2 * b]);
    const int4 x1 = __ldg(&x4[2 * b + 1]);
    int acc = __dp4a(a0.x, x0.x, 0);
    acc = __dp4a(a0.y, x0.y, acc);
    acc = __dp4a(a0.z, x0.z, acc);
    acc = __dp4a(a0.w, x0.w, acc);
    acc = __dp4a(a1.x, x1.x, acc);
    acc = __dp4a(a1.y, x1.y, acc);
    acc = __dp4a(a1.z, x1.z, acc);
    acc = __dp4a(a1.w, x1.w, acc);
    sum += (float)acc * ws[b] * Xscale[b];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  __shared__ float sw[4];
  if (lane == 0) sw[warp] = sum;
  __syncthreads();
  if (tid == 0) Y[o] = sw[0] + sw[1] + sw[2] + sw[3];
}

extern "C" int fcuda_qwen4moe_q8_gemv_fast_f32(
    const int8_t *W, const float *Wscale, const float *x, void *q,
    int quantize, float *y, int out, int in, int block) {
  if (!W || !Wscale || !x || !q || !y || block != 32 || (in % 32) != 0) return -1;
  signed char *codes = (signed char *)q;
  float *scales = (float *)(codes + in);
  const int nblk = in / 32;
  if (quantize) {
    k_q8_quant_act<<<dim3(nblk, 1), 32, 0, g_stream>>>(x, codes, scales, 1, in, 32);
  }
  if (out <= 512 && nblk >= 64) {
    k_qwen4moe_q8_gemv_4warp_fast_f32<<<out, 128, 0, g_stream>>>((const signed char *)W, Wscale, codes, scales, y, out, in);
  } else {
    k_qwen4moe_q8_gemv_wide_fast_f32<<<(out + 3) / 4, 128, 0, g_stream>>>((const signed char *)W, Wscale, codes, scales, y, out, in);
  }
  return (int)cudaGetLastError();
}

template <int KIND>
__launch_bounds__(128, 1)
__global__ void k_qwen4moe_kquant_mmvq_f32(
    const void *__restrict__ vx,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ dst, int out, int in) {
  using namespace trantor_q4k_mmvq;
  constexpr int nwarps = 4;
  constexpr int qi = 32;
  constexpr int vdr = (KIND == 6) ? 1 : 2;
  constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;
  const int row = (int)blockIdx.x;
  if (row >= out) return;
  const int tid = warp_size * (int)threadIdx.y + (int)threadIdx.x;
  const int blocks_per_row = in / QK_K;
  float sum = 0.0f;
  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
    const int ib = row * blocks_per_row + kbx;
    if constexpr (KIND == 4) {
      sum += dot_q4::run(vx, &y[kby], ib, kqs);
    } else if constexpr (KIND == 5) {
      sum += qwen4_vec_dot_q5k_q8_1(vx, &y[kby], ib, kqs);
    } else {
      sum += qwen4_vec_dot_q6k_q8_1(vx, &y[kby], ib, kqs);
    }
  }
  __shared__ float s[nwarps - 1][warp_size];
  if (threadIdx.y > 0) s[threadIdx.y - 1][threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.y > 0) return;
#pragma unroll
  for (int l = 0; l < nwarps - 1; ++l) sum += s[l][threadIdx.x];
  sum = warp_reduce_sum<warp_size>(sum);
  if (threadIdx.x == 0) dst[row] = sum;
}

__launch_bounds__(128, 4)
__global__ void k_qwen4moe_q4k_gemv_128b_warp_f32(
    const void *__restrict__ vx,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ dst, int out, int in) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= out) return;
  const int blocks_per_row = in / QK_K;
  const block_q4_K *w_row = (const block_q4_K *)vx + (size_t)row * blocks_per_row;
  const int t8 = lane & 7;
  const int sb0 = lane >> 3;
  float sum = 0.0f;
  for (int kbx = sb0; kbx < blocks_per_row; kbx += 4) {
    sum += qwen4_vec_dot_q4k_q8_1_128b(w_row + kbx, y + kbx * (QK_K / QK8_1), t8);
  }
  sum = warp_reduce_sum<32>(sum);
  if (lane == 0) dst[row] = sum;
}

__launch_bounds__(128, 4)
__global__ void k_qwen4moe_q4k_gemv_128b_4warp_f32(
    const void *__restrict__ vx,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ dst, int out, int in) {
  using namespace trantor_q4k_mmvq;
  const int row = (int)blockIdx.x;
  if (row >= out) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int blocks_per_row = in / QK_K;
  const block_q4_K *w_row = (const block_q4_K *)vx + (size_t)row * blocks_per_row;
  const int t8 = lane & 7;
  const int sb0 = tid >> 3;
  float sum = 0.0f;
  for (int kbx = sb0; kbx < blocks_per_row; kbx += 16) {
    sum += qwen4_vec_dot_q4k_q8_1_128b(w_row + kbx, y + kbx * (QK_K / QK8_1), t8);
  }
  sum = warp_reduce_sum<32>(sum);
  __shared__ float sw[4];
  if (lane == 0) sw[warp] = sum;
  __syncthreads();
  if (tid == 0) dst[row] = sw[0] + sw[1] + sw[2] + sw[3];
}

static __device__ __forceinline__ float qwen4_eval_q4k_q8_preloaded(
    uint4 hdr, uint4 wq, int c,
    int u0_0, int u0_1, int u0_2, int u0_3,
    int u1_0, int u1_1, int u1_2, int u1_3,
    float d8_0, float d8_1, int dot2_0, int dot2_1) {
  const uint16_t *scales = (const uint16_t *)&hdr.y;
  uint16_t aux[2];
  if (c < 2) {
    aux[0] = scales[c + 0] & 0x3f3f;
    aux[1] = scales[c + 2] & 0x3f3f;
  } else {
    aux[0] = ((scales[c + 2] >> 0) & 0x0f0f) | ((scales[c - 2] & 0xc0c0) >> 2);
    aux[1] = ((scales[c + 2] >> 4) & 0x0f0f) | ((scales[c - 0] & 0xc0c0) >> 2);
  }
  const uint8_t *sc = (const uint8_t *)aux;
  const uint8_t *m = sc + 2;
  const int dot1_0 = __dp4a((int)(wq.x & 0x0F0F0F0Fu), u0_0,
                     __dp4a((int)(wq.y & 0x0F0F0F0Fu), u0_1,
                     __dp4a((int)(wq.z & 0x0F0F0F0Fu), u0_2,
                     __dp4a((int)(wq.w & 0x0F0F0F0Fu), u0_3, 0))));
  const int dot1_1 = __dp4a((int)((wq.x >> 4) & 0x0F0F0F0Fu), u1_0,
                     __dp4a((int)((wq.y >> 4) & 0x0F0F0F0Fu), u1_1,
                     __dp4a((int)((wq.z >> 4) & 0x0F0F0F0Fu), u1_2,
                     __dp4a((int)((wq.w >> 4) & 0x0F0F0F0Fu), u1_3, 0))));
  const float sumf_d = d8_0 * (float)(dot1_0 * (int)sc[0]) + d8_1 * (float)(dot1_1 * (int)sc[1]);
  const float sumf_m = d8_0 * (float)(dot2_0 * (int)m[0]) + d8_1 * (float)(dot2_1 * (int)m[1]);
  const half2 dm = *(const half2 *)&hdr.x;
  const float2 dmf = __half22float2(dm);
  return dmf.x * sumf_d - dmf.y * sumf_m;
}

static __device__ __forceinline__ void qwen4_vec_dot_q4k_pair_q8_1_128b(
    const trantor_q4k_mmvq::block_q4_K *__restrict__ bq4_g,
    const trantor_q4k_mmvq::block_q4_K *__restrict__ bq4_u,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_base,
    int t8, float &tg, float &tu) {
  const uint4 hdr_g = __ldcs((const uint4 *)bq4_g);
  const uint4 wq_g = __ldcs((const uint4 *)bq4_g->qs + t8);
  const uint4 hdr_u = __ldcs((const uint4 *)bq4_u);
  const uint4 wq_u = __ldcs((const uint4 *)bq4_u->qs + t8);
  const int c = t8 >> 1;
  const int half = t8 & 1;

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
  const float d8_0 = __low2float(__ldg(&bq8_0->ds));
  const float d8_1 = __low2float(__ldg(&bq8_1->ds));
  const int dot2_0 = __dp4a(0x01010101, u0_0, __dp4a(0x01010101, u0_1, __dp4a(0x01010101, u0_2, __dp4a(0x01010101, u0_3, 0))));
  const int dot2_1 = __dp4a(0x01010101, u1_0, __dp4a(0x01010101, u1_1, __dp4a(0x01010101, u1_2, __dp4a(0x01010101, u1_3, 0))));

  tg += qwen4_eval_q4k_q8_preloaded(hdr_g, wq_g, c, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, d8_0, d8_1, dot2_0, dot2_1);
  tu += qwen4_eval_q4k_q8_preloaded(hdr_u, wq_u, c, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, d8_0, d8_1, dot2_0, dot2_1);
}

__launch_bounds__(128, 6)
__global__ void k_qwen4moe_q4k_gemv_128b_2row_f32(
    const void *__restrict__ vx,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ dst, int out) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int half_warp = lane >> 4;
  const int row = (int)blockIdx.x * 8 + warp * 2 + half_warp;
  if (row >= out) return;
  const int sb = (lane >> 3) & 1;
  const int t8 = lane & 7;
  const block_q4_K *w_row = (const block_q4_K *)vx + (size_t)row * 2;
  float sum = qwen4_vec_dot_q4k_q8_1_128b(w_row + sb, y + sb * (QK_K / QK8_1), t8);
  sum = warp_reduce_sum<16>(sum);
  if ((lane & 15) == 0) dst[row] = sum;
}

static __device__ __forceinline__ float qwen4_vec_dot_q6k_q8_1_cs(
    const qwen4_block_q6_K *__restrict__ bq6_K,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_1,
    int iqs) {
  const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
  const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
  const int vh_shift = 2 * ((iqs % 16) / 8);
  const int vl = qwen4_get_int_b2_cs(bq6_K->ql, iqs);
  const int vh = qwen4_get_int_b2_cs(bq6_K->qh, 8 * (iqs / 16) + (iqs % 8)) >> vh_shift;
  const int8_t *scales = bq6_K->scales + scale_offset;
  float sumf = 0.0f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const trantor_q4k_mmvq::block_q8_1 *bq8i = bq8_1 + bq8_offset + 2 * i;
    const int u = ((const int *)bq8i->qs)[iqs & 7];
    const float d8 = __low2float(bq8i->ds);
    const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
    const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
    const int vi = __vsubss4(vil | vih, 0x20202020);
    sumf = fmaf(d8, (float)(__dp4a(vi, u, 0) * (int)__ldcs(&scales[4 * i])), sumf);
  }
  return __half2float(__ldcs(&bq6_K->d)) * sumf;
}

__launch_bounds__(128, 6)
__global__ void k_qwen4moe_q6k_gemv_warp_f32(
    const void *__restrict__ vx,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ dst, int out, int in) {
  using namespace trantor_q4k_mmvq;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  const int blocks_per_row = in / QK_K;
  const int q8_blocks = in / QK8_1;
  __shared__ block_q8_1 s_y[128];
  const bool use_smem = (q8_blocks <= 128);
  if (use_smem) {
    const uint32_t *ys = (const uint32_t *)y;
    uint32_t *yd = (uint32_t *)s_y;
    const int total_u32 = (q8_blocks * (int)sizeof(block_q8_1)) >> 2;
    for (int i = tid; i < total_u32; i += 128) {
      yd[i] = __ldg(&ys[i]);
    }
    __syncthreads();
  }
  if (row >= out) return;
  const qwen4_block_q6_K *w_row = (const qwen4_block_q6_K *)vx + (size_t)row * blocks_per_row;
  const block_q8_1 *y_src = use_smem ? s_y : y;
  float sum = 0.0f;
#pragma unroll 4
  for (int kbx = 0; kbx < blocks_per_row; ++kbx) {
    sum += qwen4_vec_dot_q6k_q8_1_cs(w_row + kbx, &y_src[kbx * (QK_K / QK8_1)], lane);
  }
  sum = warp_reduce_sum<32>(sum);
  if (lane == 0) dst[row] = sum;
}

static __device__ __forceinline__ uint4 qwen4_ld_global_lu_v4(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.lu.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

static __device__ __forceinline__ void qwen4_vec_dot_q4k_pair_q8_1_ldlu(
    const trantor_q4k_mmvq::block_q4_K *__restrict__ bq4_g,
    const trantor_q4k_mmvq::block_q4_K *__restrict__ bq4_u,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ bq8_base,
    int t8, float &tg, float &tu) {
  const uint4 hdr_g = qwen4_ld_global_lu_v4((const uint4 *)bq4_g);
  const uint4 wq_g = qwen4_ld_global_lu_v4((const uint4 *)bq4_g->qs + t8);
  const uint4 hdr_u = qwen4_ld_global_lu_v4((const uint4 *)bq4_u);
  const uint4 wq_u = qwen4_ld_global_lu_v4((const uint4 *)bq4_u->qs + t8);
  const int c = t8 >> 1;
  const int half = t8 & 1;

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
  const float d8_0 = __low2float(__ldg(&bq8_0->ds));
  const float d8_1 = __low2float(__ldg(&bq8_1->ds));
  const int dot2_0 = __dp4a(0x01010101, u0_0, __dp4a(0x01010101, u0_1, __dp4a(0x01010101, u0_2, __dp4a(0x01010101, u0_3, 0))));
  const int dot2_1 = __dp4a(0x01010101, u1_0, __dp4a(0x01010101, u1_1, __dp4a(0x01010101, u1_2, __dp4a(0x01010101, u1_3, 0))));

  tg += qwen4_eval_q4k_q8_preloaded(hdr_g, wq_g, c, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, d8_0, d8_1, dot2_0, dot2_1);
  tu += qwen4_eval_q4k_q8_preloaded(hdr_u, wq_u, c, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, d8_0, d8_1, dot2_0, dot2_1);
}

__launch_bounds__(128, 8)
__global__ void k_qwen4moe_q4k_gate_up_swiglu_128b_f32(
    const void *__restrict__ vg, const void *__restrict__ vu,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ dst, int out, int in) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= out) return;
  const int blocks_per_row = in / QK_K;
  const block_q4_K *wg_row = (const block_q4_K *)vg + (size_t)row * blocks_per_row;
  const block_q4_K *wu_row = (const block_q4_K *)vu + (size_t)row * blocks_per_row;
  const int t8 = lane & 7;
  const int sb0 = lane >> 3;
  float tg = 0.0f;
  float tu = 0.0f;
  for (int kbx = sb0; kbx < blocks_per_row; kbx += 4) {
    const block_q8_1 *yb = y + kbx * (QK_K / QK8_1);
    qwen4_vec_dot_q4k_pair_q8_1_ldlu(wg_row + kbx, wu_row + kbx, yb, t8, tg, tu);
  }
  tg = warp_reduce_sum<32>(tg);
  tu = warp_reduce_sum<32>(tu);
  if (lane == 0) dst[row] = qwen4moe_silu(tg) * tu;
}

template <int KIND>
static int qwen4_launch_kquant_mmvq(const uint8_t *w, const float *x, float *y, int out, int in, int reuse_q8) {
  using namespace trantor_q4k_mmvq;
  if (!w || !x || !y || out <= 0 || in <= 0 || (in % QK_K) != 0) return -1;
  const size_t need = (size_t)(in / QK8_1) * sizeof(block_q8_1);
  int rc = qwen4_ensure_mmvq_q8_1(need);
  if (rc != 0) return rc;
  if (!reuse_q8) {
    quantize_q8_1<<<dim3((in + 255) / 256, 1), 256, 0, g_stream>>>(x, g_q4k_mmvq_y, in);
  }
  if constexpr (KIND == 4) {
    if (((uintptr_t)w & 15) == 0) {
      if (out > 512 && in == 512) {
        k_qwen4moe_q4k_gemv_128b_2row_f32<<<(out + 7) / 8, 128, 0, g_stream>>>(w, g_q4k_mmvq_y, y, out);
      } else if (out > 512) {
        k_qwen4moe_q4k_gemv_128b_warp_f32<<<(out + 3) / 4, 128, 0, g_stream>>>(w, g_q4k_mmvq_y, y, out, in);
      } else {
        k_qwen4moe_q4k_gemv_128b_4warp_f32<<<out, 128, 0, g_stream>>>(w, g_q4k_mmvq_y, y, out, in);
      }
    } else {
      k_qwen4moe_kquant_mmvq_f32<4><<<out, dim3(warp_size, 4), 0, g_stream>>>(w, g_q4k_mmvq_y, y, out, in);
    }
  } else if constexpr (KIND == 6) {
    if (out > 512) {
      FakSlotArgPack q6k_pack = {
          (uint64_t)(uintptr_t)w,
          (uint64_t)(uintptr_t)g_q4k_mmvq_y,
          (uint64_t)(uintptr_t)y,
          (uint64_t)(uint32_t)out,
          (uint64_t)(uint32_t)in,
          0u, 0u, 0u};
      if (!fcuda_hotreload_try_argpack_slot(
              FCUDA_HR_ARGPACK_QWEN4_Q6K_LM_HEAD,
              (unsigned int)((out + 3) / 4), 1u, 1u, 128u, &q6k_pack)) {
        k_qwen4moe_q6k_gemv_warp_f32<<<(out + 3) / 4, 128, 0, g_stream>>>(w, g_q4k_mmvq_y, y, out, in);
      }
    } else {
      k_qwen4moe_kquant_mmvq_f32<6><<<out, dim3(warp_size, 4), 0, g_stream>>>(w, g_q4k_mmvq_y, y, out, in);
    }
  } else {
    k_qwen4moe_kquant_mmvq_f32<KIND><<<out, dim3(warp_size, 4), 0, g_stream>>>(w, g_q4k_mmvq_y, y, out, in);
  }
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_q4k_matmul_fast_f32(
    const uint8_t *w, const float *x, float *y, int out, int in, int P, int reuse_q8) {
  if (P == 1 && (in % 256) == 0) {
    return qwen4_launch_kquant_mmvq<4>(w, x, y, out, in, reuse_q8);
  }
  if (P >= FCUDA_Q4K_MMQ_MIN_COLS && (in % 256) == 0) {
    int rc = fcuda_q4k_mmq_matmul(w, x, y, out, in, P);
    if (rc != FCUDA_Q4K_MMQ_REFUSED) return rc;
  }
  return fcuda_q4k_matmul_f32(w, x, y, out, in, P);
}

extern "C" int fcuda_qwen4moe_q5k_matmul_fast_f32(
    const uint8_t *w, const float *x, float *y, int out, int in, int P, int reuse_q8) {
  if (P == 1 && (in % 256) == 0) {
    return qwen4_launch_kquant_mmvq<5>(w, x, y, out, in, reuse_q8);
  }
  return fcuda_q5k_matmul_checked_f32(w, x, y, out, in, P);
}

extern "C" int fcuda_qwen4moe_q6k_matmul_fast_f32(
    const uint8_t *w, const float *x, float *y, int out, int in, int P, int reuse_q8) {
  if (P == 1 && (in % 256) == 0) {
    return qwen4_launch_kquant_mmvq<6>(w, x, y, out, in, reuse_q8);
  }
  if (P >= FCUDA_Q6K_PREFILL_MMQ_MIN_COLS && (in % 256) == 0) {
    int rc = trantor_q56k_mmq::run<6>(w, x, y, out, in, P, FCUDA_Q6K_PREFILL_MMQ_DECLINED);
    if (rc != FCUDA_Q6K_PREFILL_MMQ_DECLINED) return rc;
  }
  return fcuda_q6k_matmul_checked_f32(w, x, y, out, in, P);
}

extern "C" int fcuda_qwen4moe_q4k_gate_up_swiglu_f32(
    const uint8_t *wg, const uint8_t *wu, const float *x, float *y,
    int out, int in, int reuse_q8) {
  using namespace trantor_q4k_mmvq;
  if (!wg || !wu || !x || !y || out <= 0 || in <= 0 || (in % QK_K) != 0) return -1;
  const size_t need = (size_t)(in / QK8_1) * sizeof(block_q8_1);
  int rc = qwen4_ensure_mmvq_q8_1(need);
  if (rc != 0) return rc;
  if (!reuse_q8) {
    quantize_q8_1<<<dim3((in + 255) / 256, 1), 256, 0, g_stream>>>(x, g_q4k_mmvq_y, in);
  }
  FakSlotArgPack sh_pack = {
      (uint64_t)(uintptr_t)wg,
      (uint64_t)(uintptr_t)wu,
      (uint64_t)(uintptr_t)g_q4k_mmvq_y,
      (uint64_t)(uintptr_t)y,
      (uint64_t)(uint32_t)out,
      (uint64_t)(uint32_t)in,
      0u, 0u};
  if (!fcuda_hotreload_try_argpack_slot(
          FCUDA_HR_ARGPACK_QWEN4_MOE_SHARED_GATE_UP,
          (unsigned int)((out + 3) / 4), 1u, 1u, 128u, &sh_pack)) {
    k_qwen4moe_q4k_gate_up_swiglu_128b_f32<<<(out + 3) / 4, 128, 0, g_stream>>>(wg, wu, g_q4k_mmvq_y, y, out, in);
  }
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_ensure_decode_scratch_fast(int max_in, int inter, int top_k) {
  using namespace trantor_q4k_mmvq;
  if (max_in <= 0) return 0;
  const size_t need_x = (size_t)((max_in + QK8_1 - 1) / QK8_1) * sizeof(block_q8_1);
  const size_t need_m = (inter > 0 && top_k > 0) ? ((size_t)top_k * (size_t)((inter + QK8_1 - 1) / QK8_1) * sizeof(block_q8_1)) : 0;
  const size_t need = need_x + need_m;
  return qwen4_ensure_mmvq_q8_1(need);
}

__global__ void k_qwen4moe_gdn_delta_fast_f32(
    const float *__restrict__ conv_out, const float *__restrict__ z_in, const float *__restrict__ ba,
    const float *__restrict__ a_log, const float *__restrict__ dt_bias, const float *__restrict__ norm_w,
    float *__restrict__ rec_state, float *__restrict__ core_out,
    int n_k_heads, int n_v_heads, int k_dim, int v_dim, float eps, int tiled_v_heads) {
  const int h = (int)blockIdx.x;
  if (h >= n_v_heads) return;
  const int d = (int)threadIdx.x;
  const int ty = (int)threadIdx.y;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int total_k = n_k_heads * k_dim;
  const float *q_src = conv_out + (size_t)kh * k_dim;
  const float *k_src = conv_out + (size_t)total_k + (size_t)kh * k_dim;
  const float *v_src = conv_out + (size_t)(2 * total_k) + (size_t)h * v_dim;
  const float *z_src = z_in + (size_t)h * v_dim;

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float sm_red[4][128];
  __shared__ float s_warp_q[4];
  __shared__ float s_warp_k[4];
  __shared__ float s_beta_decay[2];

  if (ty == 0) {
    const float qv = (d < k_dim) ? q_src[d] : 0.0f;
    float wq = qv * qv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wq += __shfl_xor_sync(0xffffffffu, wq, off);
    if ((d & 31) == 0) s_warp_q[d >> 5] = wq;
    if (d == 0) {
      s_beta_decay[0] = qwen4moe_sigmoid(ba[h]);
      const float aa = expf(a_log[h]);
      const float ax = ba[n_v_heads + h] + dt_bias[h];
      const float dt = (ax > 20.0f) ? ax : log1pf(expf(ax));
      s_beta_decay[1] = expf(-aa * dt);
    }
  } else if (ty == 1) {
    const float kv = (d < k_dim) ? k_src[d] : 0.0f;
    float wk = kv * kv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wk += __shfl_xor_sync(0xffffffffu, wk, off);
    if ((d & 31) == 0) s_warp_k[d >> 5] = wk;
  }
  __syncthreads();
  if (ty == 0 && d < k_dim) {
    const float q_ss = s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3];
    const float q_inv = rsqrtf(q_ss + eps) * rsqrtf((float)k_dim);
    sq[d] = q_src[d] * q_inv;
  } else if (ty == 1 && d < k_dim) {
    const float k_ss = s_warp_k[0] + s_warp_k[1] + s_warp_k[2] + s_warp_k[3];
    const float k_inv = rsqrtf(k_ss + eps);
    sk[d] = k_src[d] * k_inv;
  }
  __syncthreads();

  const float beta = s_beta_decay[0];
  const float decay = s_beta_decay[1];

  float *S = rec_state + (size_t)h * (size_t)k_dim * (size_t)v_dim;
  float ro_part = 0.0f;
  if (k_dim == 128 && v_dim == 128) {
    const int i0 = ty * 32;
    float sr[32];
    float kv_part = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float sd = S[(size_t)(i0 + j) * 128 + d] * decay;
      sr[j] = sd;
      kv_part = fmaf(sd, sk[i0 + j], kv_part);
    }
    sm_red[ty][d] = kv_part;
    __syncthreads();
    const float kvmem = sm_red[0][d] + sm_red[1][d] + sm_red[2][d] + sm_red[3][d];
    const float delta = (v_src[d] - kvmem) * beta;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float sv = fmaf(sk[i0 + j], delta, sr[j]);
      S[(size_t)(i0 + j) * 128 + d] = sv;
      ro_part = fmaf(sv, sq[i0 + j], ro_part);
    }
  } else {
    const int chunk = (k_dim + 3) >> 2;
    const int i0 = ty * chunk;
    const int i1 = (i0 + chunk < k_dim) ? (i0 + chunk) : k_dim;
    float sr[32];
    float kv_part = 0.0f;
    if (d < v_dim) {
      for (int i = i0; i < i1; ++i) {
        const float sd = S[(size_t)i * v_dim + d] * decay;
        sr[i - i0] = sd;
        kv_part = fmaf(sd, sk[i], kv_part);
      }
    }
    sm_red[ty][d] = kv_part;
    __syncthreads();

    if (d < v_dim) {
      const float kvmem = sm_red[0][d] + sm_red[1][d] + sm_red[2][d] + sm_red[3][d];
      const float delta = (v_src[d] - kvmem) * beta;
      for (int i = i0; i < i1; ++i) {
        const float sv = fmaf(sk[i], delta, sr[i - i0]);
        S[(size_t)i * v_dim + d] = sv;
        ro_part = fmaf(sv, sq[i], ro_part);
      }
    }
  }
  sm_red[ty][d] = ro_part;
  __syncthreads();

  float out_d = 0.0f;
  if (ty == 0) {
    out_d = (d < v_dim) ? (sm_red[0][d] + sm_red[1][d] + sm_red[2][d] + sm_red[3][d]) : 0.0f;
    float wo = out_d * out_d;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wo += __shfl_xor_sync(0xffffffffu, wo, off);
    if ((d & 31) == 0) s_warp_q[d >> 5] = wo;
  }
  __syncthreads();
  if (ty == 0 && d < v_dim) {
    const float out_ss = s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3];
    const float inv = rsqrtf(out_ss / (float)v_dim + eps);
    core_out[(size_t)h * v_dim + d] = norm_w[d] * (out_d * inv) * qwen4moe_sigmoid(z_src[d]);
  }
}

__launch_bounds__(512, 2)
__global__ void k_qwen4moe_gdn_delta_fast_vec4_128_f32(
    const float *__restrict__ conv_out, const float *__restrict__ z_in, const float *__restrict__ ba,
    const float *__restrict__ a_log, const float *__restrict__ dt_bias, const float *__restrict__ norm_w,
    float *__restrict__ rec_state, float *__restrict__ core_out,
    int n_k_heads, int n_v_heads, float eps, int tiled_v_heads) {
  const int h = (int)blockIdx.x;
  if (h >= n_v_heads) return;
  const int tx = (int)threadIdx.x;
  const int ty = (int)threadIdx.y;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int total_k = n_k_heads * 128;
  const float4 *q_src4 = (const float4 *)(conv_out + (size_t)kh * 128);
  const float4 *k_src4 = (const float4 *)(conv_out + (size_t)total_k + (size_t)kh * 128);
  const float4 *v_src4 = (const float4 *)(conv_out + (size_t)(2 * total_k) + (size_t)h * 128);
  const float4 *z_src4 = (const float4 *)(z_in + (size_t)h * 128);

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float4 sm_red4[16][32];
  __shared__ float s_beta_decay[2];

  if (ty == 0) {
    const float4 qv = __ldg(&q_src4[tx]);
    float wq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wq += __shfl_xor_sync(0xffffffffu, wq, off);
    const float q_inv = rsqrtf(wq + eps) * (1.0f / 11.313708498984761f);
    ((float4 *)sq)[tx] = make_float4(qv.x * q_inv, qv.y * q_inv, qv.z * q_inv, qv.w * q_inv);
    if (tx == 0) {
      s_beta_decay[0] = qwen4moe_sigmoid(__ldg(&ba[h]));
      const float aa = expf(__ldg(&a_log[h]));
      const float ax = __ldg(&ba[n_v_heads + h]) + __ldg(&dt_bias[h]);
      const float dt = (ax > 20.0f) ? ax : log1pf(expf(ax));
      s_beta_decay[1] = expf(-aa * dt);
    }
  } else if (ty == 1) {
    const float4 kv = __ldg(&k_src4[tx]);
    float wk = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wk += __shfl_xor_sync(0xffffffffu, wk, off);
    const float k_inv = rsqrtf(wk + eps);
    ((float4 *)sk)[tx] = make_float4(kv.x * k_inv, kv.y * k_inv, kv.z * k_inv, kv.w * k_inv);
  }
  __syncthreads();

  const float beta = s_beta_decay[0];
  const float decay = s_beta_decay[1];
  float4 *S4 = (float4 *)(rec_state + (size_t)h * 16384);
  const int i0 = ty * 8;

  float4 sr[8];
  float4 kv_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float4 s_in = S4[(size_t)(i0 + j) * 32 + tx];
    const float4 sd = make_float4(s_in.x * decay, s_in.y * decay, s_in.z * decay, s_in.w * decay);
    sr[j] = sd;
    const float skj = sk[i0 + j];
    kv_part.x = fmaf(sd.x, skj, kv_part.x);
    kv_part.y = fmaf(sd.y, skj, kv_part.y);
    kv_part.z = fmaf(sd.z, skj, kv_part.z);
    kv_part.w = fmaf(sd.w, skj, kv_part.w);
  }
  sm_red4[ty][tx] = kv_part;
  __syncthreads();

  float4 kvmem = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float4 p = sm_red4[r][tx];
    kvmem.x += p.x;
    kvmem.y += p.y;
    kvmem.z += p.z;
    kvmem.w += p.w;
  }
  const float4 vv = __ldg(&v_src4[tx]);
  const float4 delta = make_float4(
      (vv.x - kvmem.x) * beta,
      (vv.y - kvmem.y) * beta,
      (vv.z - kvmem.z) * beta,
      (vv.w - kvmem.w) * beta);

  float4 ro_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float skj = sk[i0 + j];
    const float sqj = sq[i0 + j];
    const float4 sv = make_float4(
        fmaf(skj, delta.x, sr[j].x),
        fmaf(skj, delta.y, sr[j].y),
        fmaf(skj, delta.z, sr[j].z),
        fmaf(skj, delta.w, sr[j].w));
    S4[(size_t)(i0 + j) * 32 + tx] = sv;
    ro_part.x = fmaf(sv.x, sqj, ro_part.x);
    ro_part.y = fmaf(sv.y, sqj, ro_part.y);
    ro_part.z = fmaf(sv.z, sqj, ro_part.z);
    ro_part.w = fmaf(sv.w, sqj, ro_part.w);
  }
  sm_red4[ty][tx] = ro_part;
  __syncthreads();

  if (ty == 0) {
    float4 out4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float4 p = sm_red4[r][tx];
      out4.x += p.x;
      out4.y += p.y;
      out4.z += p.z;
      out4.w += p.w;
    }
    float wo = fmaf(out4.x, out4.x, fmaf(out4.y, out4.y, fmaf(out4.z, out4.z, out4.w * out4.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wo += __shfl_xor_sync(0xffffffffu, wo, off);
    const float inv = rsqrtf(wo * (1.0f / 128.0f) + eps);
    const float4 nw = __ldg(&((const float4 *)norm_w)[tx]);
    const float4 zv = __ldg(&z_src4[tx]);
    ((float4 *)(core_out + (size_t)h * 128))[tx] = make_float4(
        nw.x * (out4.x * inv) * qwen4moe_sigmoid(zv.x),
        nw.y * (out4.y * inv) * qwen4moe_sigmoid(zv.y),
        nw.z * (out4.z * inv) * qwen4moe_sigmoid(zv.z),
        nw.w * (out4.w * inv) * qwen4moe_sigmoid(zv.w));
  }
}

extern "C" int fcuda_qwen4moe_gdn_step_fast_f32(
    const float *qkvz, const float *ba, const float *conv_w,
    const float *a_log, const float *dt_bias, const float *norm_w,
    float *conv_ring, float *conv_out, float *rec_state, float *core_out,
    int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads) {
  if (k_dim > 128 || v_dim > 128) {
    return fcuda_qwen4moe_gdn_step_f32(
        qkvz, ba, conv_w, a_log, dt_bias, norm_w,
        conv_ring, conv_out, rec_state, core_out,
        n_k_heads, n_v_heads, k_dim, v_dim, conv_k, ring_len, eps, tiled_v_heads);
  }
  if (!qkvz || !ba || !conv_w || !a_log || !dt_bias || !norm_w || !conv_out || !rec_state || !core_out) return -1;
  const int conv_dim = 2 * n_k_heads * k_dim + n_v_heads * v_dim;
  k_qwen4moe_gdn_conv_f32<<<(conv_dim + 255) / 256, 256, 0, g_stream>>>(
      qkvz, conv_w, conv_ring, conv_out, conv_dim, conv_k, ring_len);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  if (k_dim == 128 && v_dim == 128 &&
      (((uintptr_t)conv_out | (uintptr_t)(qkvz + conv_dim) | (uintptr_t)norm_w | (uintptr_t)rec_state | (uintptr_t)core_out) & 15u) == 0) {
    k_qwen4moe_gdn_delta_fast_vec4_128_f32<<<n_v_heads, dim3(32, 16), 0, g_stream>>>(
        conv_out, qkvz + conv_dim, ba, a_log, dt_bias, norm_w, rec_state, core_out,
        n_k_heads, n_v_heads, eps, tiled_v_heads);
  } else {
    k_qwen4moe_gdn_delta_fast_f32<<<n_v_heads, dim3(128, 4), 0, g_stream>>>(
        conv_out, qkvz + conv_dim, ba, a_log, dt_bias, norm_w, rec_state, core_out,
        n_k_heads, n_v_heads, k_dim, v_dim, eps, tiled_v_heads);
  }
  return (int)cudaGetLastError();
}

__launch_bounds__(256, 4)
__global__ void k_qwen4moe_mhc_inject_rmsnorm_f32(
    float *__restrict__ streams, const float *__restrict__ down_inject, int inject_off,
    const float *__restrict__ block_out, const float *__restrict__ next_norm_w,
    float *__restrict__ next_normed, void *q_scratch,
    int hc_count, int hidden, float eps, int gain1p) {
  const int c = (int)blockIdx.x;
  if (c >= hc_count) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float inv_hc = 1.0f / (float)hc_count;
  const float beta = 2.0f * qwen4moe_sigmoid(__ldg(&down_inject[inject_off + c]) * inv_hc);
  float *sr = streams + (size_t)c * hidden;
  const float *wr = next_norm_w ? (next_norm_w + (size_t)c * hidden) : nullptr;
  float *yr = next_normed + (size_t)c * hidden;

  __shared__ float s_warp[8];
  float local_ss = 0.0f;

  if (hidden == 2048 && !q_scratch) {
    float4 *sr4 = (float4 *)sr;
    const float4 *bo4 = (const float4 *)block_out;
    float4 s0 = sr4[tid];
    const float4 b0 = __ldg(&bo4[tid]);
    s0.x = fmaf(beta, b0.x, s0.x);
    s0.y = fmaf(beta, b0.y, s0.y);
    s0.z = fmaf(beta, b0.z, s0.z);
    s0.w = fmaf(beta, b0.w, s0.w);
    sr4[tid] = s0;

    float4 s1 = sr4[tid + 256];
    const float4 b1 = __ldg(&bo4[tid + 256]);
    s1.x = fmaf(beta, b1.x, s1.x);
    s1.y = fmaf(beta, b1.y, s1.y);
    s1.z = fmaf(beta, b1.z, s1.z);
    s1.w = fmaf(beta, b1.w, s1.w);
    sr4[tid + 256] = s1;

    local_ss = fmaf(s0.x, s0.x, local_ss);
    local_ss = fmaf(s0.y, s0.y, local_ss);
    local_ss = fmaf(s0.z, s0.z, local_ss);
    local_ss = fmaf(s0.w, s0.w, local_ss);
    local_ss = fmaf(s1.x, s1.x, local_ss);
    local_ss = fmaf(s1.y, s1.y, local_ss);
    local_ss = fmaf(s1.z, s1.z, local_ss);
    local_ss = fmaf(s1.w, s1.w, local_ss);

    float ws = local_ss;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
    if (lane == 0) s_warp[warp] = ws;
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
        yr4[tid] = make_float4(s0.x * inv * (1.0f + w0.x), s0.y * inv * (1.0f + w0.y),
                               s0.z * inv * (1.0f + w0.z), s0.w * inv * (1.0f + w0.w));
        yr4[tid + 256] = make_float4(s1.x * inv * (1.0f + w1.x), s1.y * inv * (1.0f + w1.y),
                                     s1.z * inv * (1.0f + w1.z), s1.w * inv * (1.0f + w1.w));
      } else {
        yr4[tid] = make_float4(s0.x * inv * w0.x, s0.y * inv * w0.y,
                               s0.z * inv * w0.z, s0.w * inv * w0.w);
        yr4[tid + 256] = make_float4(s1.x * inv * w1.x, s1.y * inv * w1.y,
                                     s1.z * inv * w1.z, s1.w * inv * w1.w);
      }
    } else {
      yr4[tid] = make_float4(s0.x * inv, s0.y * inv, s0.z * inv, s0.w * inv);
      yr4[tid + 256] = make_float4(s1.x * inv, s1.y * inv, s1.z * inv, s1.w * inv);
    }
    return;
  }

  if ((hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    float4 *sr4 = (float4 *)sr;
    const float4 *bo4 = (const float4 *)block_out;
    for (int i = tid; i < h4; i += blockDim.x) {
      float4 s = sr4[i];
      const float4 b = __ldg(&bo4[i]);
      s.x = fmaf(beta, b.x, s.x);
      s.y = fmaf(beta, b.y, s.y);
      s.z = fmaf(beta, b.z, s.z);
      s.w = fmaf(beta, b.w, s.w);
      sr4[i] = s;
      local_ss = fmaf(s.x, s.x, local_ss);
      local_ss = fmaf(s.y, s.y, local_ss);
      local_ss = fmaf(s.z, s.z, local_ss);
      local_ss = fmaf(s.w, s.w, local_ss);
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      const float v = fmaf(beta, __ldg(&block_out[i]), sr[i]);
      sr[i] = v;
      local_ss = fmaf(v, v, local_ss);
    }
  }
  float ws = local_ss;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
  if (lane == 0) s_warp[warp] = ws;
  __syncthreads();
  const float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] +
                    s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
  const float inv = rsqrtf(tot / (float)hidden + eps);
  signed char *qcodes = q_scratch ? (signed char *)q_scratch : nullptr;
  float *qscales = q_scratch ? (float *)(qcodes + (size_t)hc_count * hidden) : nullptr;
  if (!qcodes && (hidden & 3) == 0) {
    const int h4 = hidden >> 2;
    const float4 *sr4 = (const float4 *)sr;
    const float4 *wr4 = wr ? (const float4 *)wr : nullptr;
    float4 *yr4 = (float4 *)yr;
    for (int i = tid; i < h4; i += blockDim.x) {
      const float4 s = sr4[i];
      float4 y;
      if (wr4) {
        const float4 w = wr4[i];
        y.x = s.x * inv * (gain1p ? (1.0f + w.x) : w.x);
        y.y = s.y * inv * (gain1p ? (1.0f + w.y) : w.y);
        y.z = s.z * inv * (gain1p ? (1.0f + w.z) : w.z);
        y.w = s.w * inv * (gain1p ? (1.0f + w.w) : w.w);
      } else {
        y.x = s.x * inv;
        y.y = s.y * inv;
        y.z = s.z * inv;
        y.w = s.w * inv;
      }
      yr4[i] = y;
    }
  } else {
    for (int i = tid; i < hidden; i += blockDim.x) {
      float g = 1.0f;
      if (wr) g = gain1p ? (1.0f + wr[i]) : wr[i];
      const float out_v = sr[i] * inv * g;
      yr[i] = out_v;
      if (qcodes) {
        const float a = q8_activation_warp_max(fabsf(out_v));
        const float sc = a / 127.0f;
        const int blk = (c * hidden + i) >> 5;
        if (lane == 0) qscales[blk] = sc;
        const float qinv = sc > 0.0f ? 1.0f / sc : 0.0f;
        qcodes[(size_t)c * hidden + i] = sc > 0.0f ? q8round_dev(out_v * qinv) : (signed char)0;
      }
    }
  }
}

extern "C" int fcuda_qwen4moe_mhc_inject_rmsnorm_f32(
    float *streams, const float *down_inject, int inject_off,
    const float *block_out, const float *next_norm_w,
    float *next_normed, void *q_scratch,
    int hc_count, int hidden, float eps, int gain1p) {
  if (!streams || !down_inject || !block_out || !next_normed || hc_count <= 0 || hidden <= 0) return -1;
  uint32_t eps_bits = 0;
  memcpy(&eps_bits, &eps, sizeof(eps_bits));
  FakSlotArgPack mhc_pack = {
      (uint64_t)(uintptr_t)streams,
      (uint64_t)(uintptr_t)(down_inject + inject_off),
      (uint64_t)(uintptr_t)block_out,
      (uint64_t)(uintptr_t)next_norm_w,
      (uint64_t)(uintptr_t)next_normed,
      (uint64_t)(uintptr_t)q_scratch,
      (uint64_t)(uint32_t)hc_count | ((uint64_t)(uint32_t)hidden << 16) | ((uint64_t)(gain1p ? 1u : 0u) << 48),
      eps_bits};
  if (!fcuda_hotreload_try_argpack_slot(
          FCUDA_HR_ARGPACK_QWEN4_MHC_INJECT_RMSNORM,
          (unsigned int)hc_count, 1u, 1u, 256u, &mhc_pack)) {
    k_qwen4moe_mhc_inject_rmsnorm_f32<<<hc_count, 256, 0, g_stream>>>(
        streams, down_inject, inject_off, block_out, next_norm_w, next_normed, q_scratch,
        hc_count, hidden, eps, gain1p);
  }
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_mhc_silu_up_collapse_f32(
    const float *__restrict__ down_inj, const float *__restrict__ W_up,
    const float *__restrict__ normed, float *__restrict__ collapsed,
    int hc_count, int hidden, int hc_rank) {
  __shared__ float s_down[256];
  const int tid = (int)threadIdx.x;
  const float inv_hc = 1.0f / (float)hc_count;
  for (int i = tid; i < hc_rank; i += blockDim.x) {
    s_down[i] = qwen4moe_silu(down_inj[i] * inv_hc);
  }
  __syncthreads();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = (int)blockIdx.x * 4 + warp;
  if (d >= hidden) return;
  const int r4 = hc_rank >> 2;
  const float4 *sd4 = (const float4 *)s_down;
  float acc = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    const size_t row = (size_t)c * hidden + d;
    const float4 *w4 = (const float4 *)(W_up + row * hc_rank);
    float sum = 0.0f;
    for (int i = lane; i < r4; i += 32) {
      const float4 a = w4[i];
      const float4 b = sd4[i];
      sum = fmaf(a.x, b.x, sum);
      sum = fmaf(a.y, b.y, sum);
      sum = fmaf(a.z, b.z, sum);
      sum = fmaf(a.w, b.w, sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) acc += qwen4moe_sigmoid(sum) * normed[row];
  }
  if (lane == 0) collapsed[d] = acc * inv_hc;
}

__global__ void k_qwen4moe_mhc_silu_up_collapse_f16(
    const float *__restrict__ down_inj, const __half *__restrict__ W_up,
    const float *__restrict__ normed, float *__restrict__ collapsed,
    int hc_count, int hidden, int hc_rank) {
  __shared__ float s_down[256];
  const int tid = (int)threadIdx.x;
  const float inv_hc = 1.0f / (float)hc_count;
  for (int i = tid; i < hc_rank; i += blockDim.x) {
    s_down[i] = qwen4moe_silu(down_inj[i] * inv_hc);
  }
  __syncthreads();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = (int)blockIdx.x * 4 + warp;
  if (d >= hidden) return;
  const int r8 = hc_rank >> 3;
  const float4 *sd4 = (const float4 *)s_down;
  float acc = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    const size_t row = (size_t)c * hidden + d;
    const uint4 *w8 = (const uint4 *)(W_up + row * hc_rank);
    float sum = 0.0f;
    for (int i = lane; i < r8; i += 32) {
      const uint4 h = w8[i];
      const half2 *hp = (const half2 *)&h;
      const float4 xa = sd4[2 * i];
      const float4 xb = sd4[2 * i + 1];
      const float2 w0 = __half22float2(hp[0]);
      const float2 w1 = __half22float2(hp[1]);
      const float2 w2 = __half22float2(hp[2]);
      const float2 w3 = __half22float2(hp[3]);
      sum = fmaf(w0.x, xa.x, sum);
      sum = fmaf(w0.y, xa.y, sum);
      sum = fmaf(w1.x, xa.z, sum);
      sum = fmaf(w1.y, xa.w, sum);
      sum = fmaf(w2.x, xb.x, sum);
      sum = fmaf(w2.y, xb.y, sum);
      sum = fmaf(w3.x, xb.z, sum);
      sum = fmaf(w3.y, xb.w, sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) acc += qwen4moe_sigmoid(sum) * normed[row];
  }
  if (lane == 0) collapsed[d] = acc * inv_hc;
}

__launch_bounds__(256, 6)
__global__ void k_qwen4moe_mhc_silu_up_collapse_q8(
    const float *__restrict__ down_inj, const signed char *__restrict__ W_up,
    const float *__restrict__ W_scale, const float *__restrict__ normed,
    float *__restrict__ collapsed, void *q_scratch, int hc_count, int hidden, int hc_rank) {
  __shared__ signed char s_q[256];
  __shared__ float s_sc[8];
  __shared__ float s_col[32];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 3;
  const int sub = lane & 7;
  const float inv_hc = 1.0f / (float)hc_count;
  const int nblk = hc_rank >> 5;
  for (int b = warp; b < nblk; b += 8) {
    const float v = qwen4moe_silu(__ldg(&down_inj[b * 32 + lane]) * inv_hc);
    const float a = q8_activation_warp_max(fabsf(v));
    const float sc = a * (1.0f / 127.0f);
    if (lane == 0) s_sc[b] = sc;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    s_q[b * 32 + lane] = (sc > 0.0f) ? q8round_dev(v * inv) : (signed char)0;
  }
  __syncthreads();
  const int d_local = warp * 4 + grp;
  const int d = (int)blockIdx.x * 32 + d_local;
  const int4 *x4 = (const int4 *)s_q;
  const size_t row_stride_w = (size_t)hidden * (size_t)hc_rank;
  const size_t row_stride_s = (size_t)hidden * (size_t)nblk;
  const signed char *w_base = W_up + (size_t)d * (size_t)hc_rank;
  const float *ws_base = W_scale + (size_t)d * (size_t)nblk;
  float acc = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    float sum = 0.0f;
    if (d < hidden) {
      const int4 *w4 = (const int4 *)(w_base + (size_t)c * row_stride_w);
      const float *ws = ws_base + (size_t)c * row_stride_s;
      for (int b = sub; b < nblk; b += 8) {
        const int4 a0 = __ldcs(&w4[2 * b]);
        const int4 a1 = __ldcs(&w4[2 * b + 1]);
        const int4 q0 = x4[2 * b];
        const int4 q1 = x4[2 * b + 1];
        int dp = __dp4a(a0.x, q0.x, 0);
        dp = __dp4a(a0.y, q0.y, dp);
        dp = __dp4a(a0.z, q0.z, dp);
        dp = __dp4a(a0.w, q0.w, dp);
        dp = __dp4a(a1.x, q1.x, dp);
        dp = __dp4a(a1.y, q1.y, dp);
        dp = __dp4a(a1.z, q1.z, dp);
        dp = __dp4a(a1.w, q1.w, dp);
        sum = fmaf((float)dp * __ldg(&ws[b]), s_sc[b], sum);
      }
    }
    sum += __shfl_down_sync(0xffffffff, sum, 4);
    sum += __shfl_down_sync(0xffffffff, sum, 2);
    sum += __shfl_down_sync(0xffffffff, sum, 1);
    if (sub == 0 && d < hidden) {
      acc = fmaf(qwen4moe_sigmoid(sum), __ldg(&normed[(size_t)c * hidden + d]), acc);
    }
  }
  if (sub == 0) {
    const float cv = (d < hidden) ? (acc * inv_hc) : 0.0f;
    if (d < hidden) collapsed[d] = cv;
    if (q_scratch) s_col[d_local] = cv;
  }
  if (q_scratch) {
    __syncthreads();
    if (warp == 0) {
      const int g_d = (int)blockIdx.x * 32 + lane;
      const float v = s_col[lane];
      const float a = q8_activation_warp_max(fabsf(v));
      const float sc = a / 127.0f;
      signed char *qcodes = (signed char *)q_scratch;
      float *qscales = (float *)(qcodes + hidden);
      if (lane == 0 && (int)blockIdx.x < (hidden >> 5)) qscales[blockIdx.x] = sc;
      if (g_d < hidden) {
        const float qinv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        qcodes[g_d] = (sc > 0.0f) ? q8round_dev(v * qinv) : (signed char)0;
      }
    }
  }
}

extern "C" int fcuda_qwen4moe_mhc_silu_up_collapse_q8_f32(
    const float *down_inj, const void *W_up, const float *W_scale, int dtype,
    const float *normed, float *collapsed, void *q_scratch, int hc_count, int hidden, int hc_rank) {
  if (!down_inj || !W_up || !normed || !collapsed || hc_count <= 0 || hidden <= 0 || hc_rank <= 0 || hc_rank > 256) return -1;
  if (dtype == 2 && W_scale && (hc_rank & 31) == 0 && (!q_scratch || (hidden & 31) == 0)) {
    FakSlotArgPack collapse_pack = {
        (uint64_t)(uintptr_t)down_inj,
        (uint64_t)(uintptr_t)W_up,
        (uint64_t)(uintptr_t)W_scale,
        (uint64_t)(uintptr_t)normed,
        (uint64_t)(uintptr_t)collapsed,
        (uint64_t)(uintptr_t)q_scratch,
        (uint64_t)(uint32_t)hc_count | ((uint64_t)(uint32_t)hidden << 16) | ((uint64_t)(uint32_t)hc_rank << 40),
        0u};
    if (!fcuda_hotreload_try_argpack_slot(
            FCUDA_HR_ARGPACK_QWEN4_MHC_SILU_UP_COLLAPSE_Q8,
            (unsigned int)((hidden + 31) / 32), 1u, 1u, 256u, &collapse_pack)) {
      k_qwen4moe_mhc_silu_up_collapse_q8<<<(hidden + 31) / 32, 256, 0, g_stream>>>(
          down_inj, (const signed char *)W_up, W_scale, normed, collapsed, q_scratch, hc_count, hidden, hc_rank);
    }
    return (int)cudaGetLastError();
  }
  if (q_scratch) return -2;
  const int blocks = (hidden + 3) / 4;
  if (dtype == 0 && (hc_rank & 3) == 0) {
    k_qwen4moe_mhc_silu_up_collapse_f32<<<blocks, 128, 0, g_stream>>>(
        down_inj, (const float *)W_up, normed, collapsed, hc_count, hidden, hc_rank);
    return (int)cudaGetLastError();
  }
  if (dtype == 1 && (hc_rank & 7) == 0) {
    k_qwen4moe_mhc_silu_up_collapse_f16<<<blocks, 128, 0, g_stream>>>(
        down_inj, (const __half *)W_up, normed, collapsed, hc_count, hidden, hc_rank);
    return (int)cudaGetLastError();
  }
  return -2;
}

extern "C" int fcuda_qwen4moe_mhc_silu_up_collapse_f32(
    const float *down_inj, const void *W_up, const float *W_scale, int dtype,
    const float *normed, float *collapsed, int hc_count, int hidden, int hc_rank) {
  return fcuda_qwen4moe_mhc_silu_up_collapse_q8_f32(
      down_inj, W_up, W_scale, dtype, normed, collapsed, nullptr, hc_count, hidden, hc_rank);
}

extern "C" int fcuda_qwen4moe_alloc_ptr_table(const void *const *host_ptrs, int count, void **dev_out) {
  if (!host_ptrs || count <= 0 || !dev_out) return -1;
  *dev_out = nullptr;
  const size_t bytes = (size_t)count * sizeof(void *);
  void *dev = nullptr;
  if (fcuda_alloc_status(cudaMalloc(&dev, bytes)) != cudaSuccess || !dev) {
    return FCUDA_SCRATCH_ALLOC_FAILED;
  }
  trantor_alloc_track(dev, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-allvram-ptr-table"), bytes);
  cudaError_t e = cudaMemcpy(dev, host_ptrs, bytes, cudaMemcpyHostToDevice);
  if (e != cudaSuccess) {
    trantor_alloc_untrack(dev);
    cudaFree(dev);
    return (int)e;
  }
  *dev_out = dev;
  return 0;
}

extern "C" void fcuda_qwen4moe_free_ptr_table(void *dev_ptr) {
  if (!dev_ptr) return;
  trantor_alloc_untrack(dev_ptr);
  cudaFree(dev_ptr);
}

__launch_bounds__(128, 6)
__global__ void k_qwen4moe_allvram_q4k_gate_up_swiglu_128b_f32(
    const void *const *__restrict__ d_gate_ptrs,
    const void *const *__restrict__ d_up_ptrs,
    const int *__restrict__ d_ids,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    float *__restrict__ out_mid,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  const int slot = (int)blockIdx.y;
  if (row >= inter) return;
  const int eid = d_ids[slot];
  const int blocks_per_row = in_dim / QK_K;
  const block_q4_K *wg_row = (const block_q4_K *)d_gate_ptrs[eid] + (size_t)row * blocks_per_row;
  const block_q4_K *wu_row = (const block_q4_K *)d_up_ptrs[eid] + (size_t)row * blocks_per_row;
  const int t8 = lane & 7;
  const int sb0 = lane >> 3;
  float tg = 0.0f;
  float tu = 0.0f;
  for (int kbx = sb0; kbx < blocks_per_row; kbx += 4) {
    qwen4_vec_dot_q4k_pair_q8_1_128b(wg_row + kbx, wu_row + kbx, y + kbx * (QK_K / QK8_1), t8, tg, tu);
  }
  tg = warp_reduce_sum<32>(tg);
  tu = warp_reduce_sum<32>(tu);
  if (lane == 0) {
    out_mid[(size_t)slot * inter + row] = qwen4moe_silu(tg) * tu;
  }
}

__launch_bounds__(256, 4)
__global__ void k_qwen4moe_allvram_q4k_gate_up_swiglu_q8_128b_f32(
    const void *const *__restrict__ d_gate_ptrs,
    const void *const *__restrict__ d_up_ptrs,
    const int *__restrict__ d_ids,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y,
    trantor_q4k_mmvq::block_q8_1 *__restrict__ out_q8,
    int in_dim, int inter) {
  using namespace trantor_q4k_mmvq;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int blk_idx = (int)blockIdx.x;
  const int slot = (int)blockIdx.y;
  const int eid = d_ids[slot];
  const int row_base = blk_idx * 32;
  const int blocks_per_row = in_dim / QK_K;
  const int t8 = lane & 7;
  const int sb0 = lane >> 3;
  const block_q4_K *wg_base = (const block_q4_K *)d_gate_ptrs[eid];
  const block_q4_K *wu_base = (const block_q4_K *)d_up_ptrs[eid];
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
        qwen4_vec_dot_q4k_pair_q8_1_128b(wg_row + kbx, wu_row + kbx, y + kbx * (QK_K / QK8_1), t8, tg, tu);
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
__global__ void k_qwen4moe_allvram_q4k_down_reduce_128b_f32(
    const void *const *__restrict__ d_down_ptrs,
    const int *__restrict__ d_ids,
    const float *__restrict__ d_weights,
    const trantor_q4k_mmvq::block_q8_1 *__restrict__ y_all,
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
      const int eid = d_ids[slot];
      const block_q4_K *wd_row = (const block_q4_K *)d_down_ptrs[eid] + (size_t)row * 2;
      const block_q8_1 *yb = y_all + (size_t)slot * y_stride + sb * (QK_K / QK8_1);
      float td = qwen4_vec_dot_q4k_q8_1_128b(wd_row + sb, yb, t8);
      td = warp_reduce_sum<16>(td);
      if ((lane & 15) == 0) {
        acc = fmaf(d_weights[slot], td, acc);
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
    const int eid = d_ids[slot];
    const block_q4_K *wd_row = (const block_q4_K *)d_down_ptrs[eid] + (size_t)row * blocks_per_row;
    const block_q8_1 *y_slot = y_all + (size_t)slot * y_stride;
    float td = 0.0f;
    for (int kbx = sb0; kbx < blocks_per_row; kbx += 4) {
      td += qwen4_vec_dot_q4k_q8_1_128b(wd_row + kbx, y_slot + kbx * (QK_K / QK8_1), t8);
    }
    td = warp_reduce_sum<32>(td);
    if (lane == 0) {
      acc = fmaf(d_weights[slot], td, acc);
    }
  }
  if (lane == 0) {
    out[row] = acc;
  }
}

extern "C" int fcuda_qwen4moe_moe_q4k_allvram_ptrs_step_f32(
    const void *const *d_gate_ptrs, const void *const *d_up_ptrs, const void *const *d_down_ptrs,
    const int *d_ids, const float *d_weights, int k,
    const float *x, float *out, float *scratch_mid,
    int inter, int hidden, int reuse_q8) {
  using namespace trantor_q4k_mmvq;
  if (!d_gate_ptrs || !d_up_ptrs || !d_down_ptrs || !d_ids || !d_weights || !x || !out || !scratch_mid) return -1;
  if (k <= 0 || inter <= 0 || hidden <= 0 || (hidden % QK_K) != 0 || (inter % QK_K) != 0) return -1;
  const size_t x_blocks = (size_t)(hidden / QK8_1);
  const size_t need_x = x_blocks * sizeof(block_q8_1);
  const size_t need_m = (size_t)k * (size_t)(inter / QK8_1) * sizeof(block_q8_1);
  const size_t need = need_x + need_m;
  int rc = qwen4_ensure_mmvq_q8_1(need);
  if (rc != 0) return rc;
  block_q8_1 *mid_q8 = g_q4k_mmvq_y + x_blocks;

  if (!reuse_q8) {
    quantize_q8_1<<<dim3((hidden + 255) / 256, 1), 256, 0, g_stream>>>(x, g_q4k_mmvq_y, hidden);
  }
  FakSlotArgPack av_gate_up_pack = {
      (uint64_t)(uintptr_t)d_gate_ptrs,
      (uint64_t)(uintptr_t)d_up_ptrs,
      (uint64_t)(uintptr_t)d_ids,
      (uint64_t)(uintptr_t)g_q4k_mmvq_y,
      (uint64_t)(uintptr_t)scratch_mid,
      (uint64_t)(uint32_t)hidden,
      (uint64_t)(uint32_t)inter,
      0u};
  bool fused_q8_mid = false;
  if (!fcuda_hotreload_try_argpack_slot(
          FCUDA_HR_ARGPACK_QWEN4_MOE_ALLVRAM_GATE_UP,
          (unsigned int)((inter + 3) / 4), (unsigned int)k, 1u, 128u, &av_gate_up_pack)) {
    k_qwen4moe_allvram_q4k_gate_up_swiglu_128b_f32<<<dim3((inter + 3) / 4, k), 128, 0, g_stream>>>(
        d_gate_ptrs, d_up_ptrs, d_ids, g_q4k_mmvq_y, scratch_mid, hidden, inter);
  }

  if (!fused_q8_mid) {
    quantize_q8_1<<<dim3((inter + 255) / 256, k), 256, 0, g_stream>>>(scratch_mid, mid_q8, inter);
  }
  FakSlotArgPack av_down_pack = {
      (uint64_t)(uintptr_t)d_down_ptrs,
      (uint64_t)(uintptr_t)d_ids,
      (uint64_t)(uintptr_t)d_weights,
      (uint64_t)(uintptr_t)mid_q8,
      (uint64_t)(uintptr_t)out,
      (uint64_t)(uint32_t)k,
      (uint64_t)(uint32_t)inter | ((uint64_t)(uint32_t)hidden << 32),
      0u};
  if (!fcuda_hotreload_try_argpack_slot(
          FCUDA_HR_ARGPACK_QWEN4_MOE_ALLVRAM_DOWN,
          (unsigned int)((hidden + 3) / 4), 1u, 1u, 128u, &av_down_pack)) {
    k_qwen4moe_allvram_q4k_down_reduce_128b_f32<<<(hidden + 3) / 4, 128, 0, g_stream>>>(
        d_down_ptrs, d_ids, d_weights, mid_q8, out, k, inter, hidden);
  }
  return (int)cudaGetLastError();
}

extern "C" int fcuda_qwen4moe_ple_table_alloc(size_t total_bytes, void **dev_out) {
  if (total_bytes == 0 || !dev_out) return -1;
  *dev_out = nullptr;
  void *dev = nullptr;
  if (fcuda_alloc_status(cudaMalloc(&dev, total_bytes)) != cudaSuccess || !dev) {
    return FCUDA_SCRATCH_ALLOC_FAILED;
  }
  trantor_alloc_track(dev, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-ple-device-table"), total_bytes);
  *dev_out = dev;
  return 0;
}

extern "C" int fcuda_qwen4moe_ple_table_copy_chunk(
    void *dev_table, size_t dst_offset, const void *host_src, size_t bytes) {
  if (!dev_table || !host_src || bytes == 0) return -1;
  cudaError_t e = cudaMemcpy((uint8_t *)dev_table + dst_offset, host_src, bytes, cudaMemcpyHostToDevice);
  return (int)e;
}

extern "C" void fcuda_qwen4moe_ple_table_free(void *dev_table) {
  if (!dev_table) return;
  trantor_alloc_untrack(dev_table);
  cudaFree(dev_table);
}

__global__ void k_qwen4moe_ple_update_token_i64(
    int64_t *d_input_ids, int64_t *d_context,
    int64_t token_id, int64_t ctx0, int64_t ctx1, int ctx_len) {
  d_input_ids[0] = token_id;
  if (ctx_len > 0) d_context[0] = ctx0;
  if (ctx_len > 1) d_context[1] = ctx1;
}

extern "C" int fcuda_qwen4moe_ple_hash_update_token_async(
    int64_t *d_input_ids, int64_t *d_context,
    int64_t token_id, const int64_t *host_context, int ctx_len) {
  if (!d_input_ids || (ctx_len > 0 && (!d_context || !host_context))) return -1;
  if (ctx_len <= 2) {
    const int64_t c0 = ctx_len > 0 ? host_context[0] : 0;
    const int64_t c1 = ctx_len > 1 ? host_context[1] : 0;
    k_qwen4moe_ple_update_token_i64<<<1, 1, 0, g_stream>>>(d_input_ids, d_context, token_id, c0, c1, ctx_len);
    return (int)cudaGetLastError();
  }
  cudaError_t e = cudaMemcpyAsync(d_input_ids, &token_id, sizeof(int64_t), cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaMemcpyAsync(d_context, host_context, (size_t)ctx_len * sizeof(int64_t), cudaMemcpyHostToDevice, g_stream);
  return (int)e;
}

__global__ void k_qwen4moe_ple_gather_f32(
    const uint8_t *__restrict__ d_table, int64_t num_rows, int row_dim, int row_bytes, int fmt,
    const int64_t *__restrict__ d_rows, int num_heads, float *__restrict__ d_out, int hidden) {
  const int head = (int)blockIdx.x;
  if (head >= num_heads) return;
  const int d = (int)threadIdx.x;
  const int out_base = head * row_dim;
  const int64_t row_idx = d_rows[head];
  if (row_idx < 0 || row_idx >= num_rows) {
    if (d < row_dim && out_base + d < hidden) d_out[out_base + d] = 0.0f;
    return;
  }
  const uint8_t *src = d_table + (size_t)row_idx * (size_t)row_bytes;
  if (fmt == 0) {
    const float *fp = (const float *)src;
    if (d < row_dim && out_base + d < hidden) d_out[out_base + d] = fp[d];
  } else if (fmt == 1) {
    const uint16_t *bp = (const uint16_t *)src;
    if (d < row_dim && out_base + d < hidden) {
      d_out[out_base + d] = __uint_as_float((uint32_t)bp[d] << 16);
    }
  } else if (fmt == 3) {
    const uint16_t *hp = (const uint16_t *)src;
    if (d < row_dim && out_base + d < hidden) {
      d_out[out_base + d] = __half2float(__ushort_as_half(hp[d]));
    }
  } else if (fmt == 2) {
    if (d < row_dim && out_base + d < hidden) {
      const int blk = d >> 5;
      const int rem = d & 31;
      const uint8_t *bp = src + (size_t)blk * 18;
      const uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
      const float scale = __half2float(__ushort_as_half(d_bits));
      const uint8_t q = bp[2 + (rem & 15)];
      const int nib = (rem < 16) ? (q & 0x0f) : (q >> 4);
      d_out[out_base + d] = scale * (float)fcuda_kvalues_iq4nl[nib];
    }
  }
}

extern "C" int fcuda_qwen4moe_ple_device_gather_f32(
    const void *d_table, int64_t num_rows, int row_dim, int row_bytes, int fmt,
    const int64_t *d_rows, int num_heads, float *d_out, int hidden) {
  if (!d_table || !d_rows || !d_out || num_rows <= 0 || row_dim <= 0 || row_bytes <= 0 || num_heads <= 0 || hidden <= 0) {
    return -1;
  }
  if (fmt < 0 || fmt > 3) return -1;
  int threads = 32;
  while (threads < row_dim && threads < 1024) threads <<= 1;
  k_qwen4moe_ple_gather_f32<<<num_heads, threads, 0, g_stream>>>(
      (const uint8_t *)d_table, num_rows, row_dim, row_bytes, fmt, d_rows, num_heads, d_out, hidden);
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_ple_gather_batch_f32(
    const uint8_t *__restrict__ d_table, int64_t num_rows, int row_dim, int row_bytes, int fmt,
    const int64_t *__restrict__ d_rows, int P, int num_heads, float *__restrict__ d_out, int hidden) {
  const int head = (int)blockIdx.x;
  const int tok = (int)blockIdx.y;
  if (head >= num_heads || tok >= P) return;
  const int d = (int)threadIdx.x;
  const int out_base = head * row_dim;
  if (d >= row_dim || out_base + d >= hidden) return;
  const int64_t row_idx = d_rows[(size_t)tok * num_heads + head];
  float *dst = d_out + (size_t)tok * hidden + out_base;
  if (row_idx < 0 || row_idx >= num_rows) {
    dst[d] = 0.0f;
    return;
  }
  const uint8_t *src = d_table + (size_t)row_idx * (size_t)row_bytes;
  if (fmt == 0) {
    dst[d] = ((const float *)src)[d];
  } else if (fmt == 1) {
    dst[d] = __uint_as_float((uint32_t)((const uint16_t *)src)[d] << 16);
  } else if (fmt == 3) {
    dst[d] = __half2float(__ushort_as_half(((const uint16_t *)src)[d]));
  } else if (fmt == 2) {
    const int blk = d >> 5;
    const int rem = d & 31;
    const uint8_t *bp = src + (size_t)blk * 18;
    const uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    const float scale = __half2float(__ushort_as_half(d_bits));
    const uint8_t q = bp[2 + (rem & 15)];
    const int nib = (rem < 16) ? (q & 0x0f) : (q >> 4);
    dst[d] = scale * (float)fcuda_kvalues_iq4nl[nib];
  }
}

static int64_t *g_q4_ple_batch_d_rows = nullptr;
static size_t g_q4_ple_batch_d_cap = 0;
static int64_t *g_q4_ple_batch_h_rows = nullptr;
static size_t g_q4_ple_batch_h_cap = 0;
static size_t g_q4_ple_batch_h_off = 0;

extern "C" int fcuda_qwen4moe_ple_device_gather_batch_f32(
    const void *d_table, int64_t num_rows, int row_dim, int row_bytes, int fmt,
    const int64_t *h_rows, int P, int num_heads, float *d_out, int hidden) {
  if (!d_table || !h_rows || !d_out || num_rows <= 0 || row_dim <= 0 || row_bytes <= 0 || P <= 0 || num_heads <= 0 || hidden <= 0) {
    return -1;
  }
  if (fmt < 0 || fmt > 3) return -1;
  const size_t need = (size_t)P * (size_t)num_heads;
  const size_t bytes = need * sizeof(int64_t);
  if (!g_q4_ple_batch_d_rows || need > g_q4_ple_batch_d_cap) {
    if (g_q4_ple_batch_d_rows) {
      trantor_alloc_untrack(g_q4_ple_batch_d_rows);
      cudaFree(g_q4_ple_batch_d_rows);
    }
    g_q4_ple_batch_d_rows = nullptr;
    g_q4_ple_batch_d_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_ple_batch_d_rows, bytes)) != cudaSuccess || !g_q4_ple_batch_d_rows) {
      g_q4_ple_batch_d_rows = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_q4_ple_batch_d_rows, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-ple-batch-rows"), bytes);
    g_q4_ple_batch_d_cap = need;
  }
  const size_t want_pin = (need * 8 > 65536) ? (need * 8) : 65536;
  if (!g_q4_ple_batch_h_rows || need > g_q4_ple_batch_h_cap) {
    if (g_q4_ple_batch_h_rows) {
      cudaStreamSynchronize(g_stream);
      cudaFreeHost(g_q4_ple_batch_h_rows);
    }
    g_q4_ple_batch_h_rows = nullptr;
    g_q4_ple_batch_h_cap = 0;
    g_q4_ple_batch_h_off = 0;
    if (cudaHostAlloc(&g_q4_ple_batch_h_rows, want_pin * sizeof(int64_t), cudaHostAllocDefault) != cudaSuccess || !g_q4_ple_batch_h_rows) {
      g_q4_ple_batch_h_rows = nullptr;
      return -2;
    }
    g_q4_ple_batch_h_cap = want_pin;
  }
  if (g_q4_ple_batch_h_off + need > g_q4_ple_batch_h_cap) {
    cudaStreamSynchronize(g_stream);
    g_q4_ple_batch_h_off = 0;
  }
  int64_t *hp = g_q4_ple_batch_h_rows + g_q4_ple_batch_h_off;
  g_q4_ple_batch_h_off += need;
  memcpy(hp, h_rows, bytes);
  cudaError_t e = cudaMemcpyAsync(g_q4_ple_batch_d_rows, hp, bytes, cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  int threads = 32;
  while (threads < row_dim && threads < 1024) threads <<= 1;
  k_qwen4moe_ple_gather_batch_f32<<<dim3(num_heads, P), threads, 0, g_stream>>>(
      (const uint8_t *)d_table, num_rows, row_dim, row_bytes, fmt, g_q4_ple_batch_d_rows, P, num_heads, d_out, hidden);
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_argmax_batch_stage1_f32(
    const float *__restrict__ logits, int B, int n, float *__restrict__ block_vals, int *__restrict__ block_idxs) {
  const int b = (int)blockIdx.y;
  if (b >= B) return;
  const int tid = (int)threadIdx.x;
  const int stride = (int)gridDim.x * (int)blockDim.x;
  const float *row = logits + (size_t)b * n;
  float best_v = -3.402823466e+38f;
  int best_i = 0;
  for (int i = (int)blockIdx.x * (int)blockDim.x + tid; i < n; i += stride) {
    const float v = row[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) {
      const float rv = s_val[tid + off];
      const int ri = s_idx[tid + off];
      const float lv = s_val[tid];
      const int li = s_idx[tid];
      if (rv > lv || (rv == lv && ri < li)) {
        s_val[tid] = rv;
        s_idx[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    const size_t o = (size_t)b * gridDim.x + blockIdx.x;
    block_vals[o] = s_val[0];
    block_idxs[o] = s_idx[0];
  }
}

__global__ void k_qwen4moe_argmax_batch_stage2_f32(
    const float *__restrict__ block_vals, const int *__restrict__ block_idxs,
    int B, int num_blocks, int *__restrict__ out_idxs) {
  const int b = (int)blockIdx.x;
  if (b >= B) return;
  const int tid = (int)threadIdx.x;
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  if (tid < num_blocks) {
    const size_t o = (size_t)b * num_blocks + tid;
    s_val[tid] = block_vals[o];
    s_idx[tid] = block_idxs[o];
  } else {
    s_val[tid] = -3.402823466e+38f;
    s_idx[tid] = 0;
  }
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) {
      const float rv = s_val[tid + off];
      const int ri = s_idx[tid + off];
      const float lv = s_val[tid];
      const int li = s_idx[tid];
      if (rv > lv || (rv == lv && ri < li)) {
        s_val[tid] = rv;
        s_idx[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_idxs[b] = s_idx[0];
}

static float *g_q4_am_b_vals = nullptr;
static int *g_q4_am_b_idxs = nullptr;
static int *g_q4_am_b_out = nullptr;
static int g_q4_am_b_cap = 0;

extern "C" int fcuda_qwen4moe_argmax_batch_f32(const float *logits, int B, int n, int *h_out_idxs) {
  if (!logits || B <= 0 || n <= 0 || !h_out_idxs) return -1;
  constexpr int kBlocks = 256;
  if (!g_q4_am_b_vals || !g_q4_am_b_idxs || !g_q4_am_b_out || B > g_q4_am_b_cap) {
    if (g_q4_am_b_vals) { trantor_alloc_untrack(g_q4_am_b_vals); cudaFree(g_q4_am_b_vals); }
    if (g_q4_am_b_idxs) { trantor_alloc_untrack(g_q4_am_b_idxs); cudaFree(g_q4_am_b_idxs); }
    if (g_q4_am_b_out) { trantor_alloc_untrack(g_q4_am_b_out); cudaFree(g_q4_am_b_out); }
    g_q4_am_b_vals = nullptr; g_q4_am_b_idxs = nullptr; g_q4_am_b_out = nullptr; g_q4_am_b_cap = 0;
    const size_t vb = (size_t)B * kBlocks * sizeof(float);
    const size_t ib = (size_t)B * kBlocks * sizeof(int);
    const size_t ob = (size_t)B * sizeof(int);
    if (fcuda_alloc_status(cudaMalloc(&g_q4_am_b_vals, vb)) != cudaSuccess || !g_q4_am_b_vals ||
        fcuda_alloc_status(cudaMalloc(&g_q4_am_b_idxs, ib)) != cudaSuccess || !g_q4_am_b_idxs ||
        fcuda_alloc_status(cudaMalloc(&g_q4_am_b_out, ob)) != cudaSuccess || !g_q4_am_b_out) {
      if (g_q4_am_b_vals) { cudaFree(g_q4_am_b_vals); g_q4_am_b_vals = nullptr; }
      if (g_q4_am_b_idxs) { cudaFree(g_q4_am_b_idxs); g_q4_am_b_idxs = nullptr; }
      if (g_q4_am_b_out) { cudaFree(g_q4_am_b_out); g_q4_am_b_out = nullptr; }
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_q4_am_b_vals, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-am-b-vals"), vb);
    trantor_alloc_track(g_q4_am_b_idxs, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-am-b-idxs"), ib);
    trantor_alloc_track(g_q4_am_b_out, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-am-b-out"), ob);
    g_q4_am_b_cap = B;
  }
  k_qwen4moe_argmax_batch_stage1_f32<<<dim3(kBlocks, B), 256, 0, g_stream>>>(
      logits, B, n, g_q4_am_b_vals, g_q4_am_b_idxs);
  k_qwen4moe_argmax_batch_stage2_f32<<<B, 256, 0, g_stream>>>(
      g_q4_am_b_vals, g_q4_am_b_idxs, B, kBlocks, g_q4_am_b_out);
  cudaError_t e = cudaMemcpyAsync(h_out_idxs, g_q4_am_b_out, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, g_stream);
  if (e != cudaSuccess) return (int)e;
  return (int)cudaStreamSynchronize(g_stream);
}

struct qwen4_batch_graph_state {
  cudaGraphExec_t exec = nullptr;
  bool capturing = false;
  bool ready = false;
  int batch_size = 0;
  int *d_step_pos = nullptr;
  int *h_step_pos = nullptr;
  int cap_b = 0;
  uint8_t *h_cap_meta = nullptr;
  size_t h_cap_cap = 0;
  size_t h_cap_off = 0;
};
static qwen4_batch_graph_state g_q4_bgraph;

struct qwen4_batch_meta_ring {
  uint8_t *h_pin = nullptr;
  uint8_t *d_buf = nullptr;
  size_t h_cap = 0;
  size_t h_off = 0;
  size_t d_cap = 0;
};
static qwen4_batch_meta_ring g_q4_bmeta;

static int qwen4_batch_meta_reserve(size_t bytes, uint8_t **h_out, uint8_t **d_out) {
  if (g_q4_bgraph.capturing) {
    const size_t aligned = (bytes + 15) & ~(size_t)15;
    if (!g_q4_bmeta.d_buf || bytes > g_q4_bmeta.d_cap ||
        !g_q4_bgraph.h_cap_meta || g_q4_bgraph.h_cap_off + aligned > g_q4_bgraph.h_cap_cap) {
      return -4;
    }
    *h_out = g_q4_bgraph.h_cap_meta + g_q4_bgraph.h_cap_off;
    g_q4_bgraph.h_cap_off += aligned;
    *d_out = g_q4_bmeta.d_buf;
    return 0;
  }
  if (!g_q4_bmeta.d_buf || bytes > g_q4_bmeta.d_cap) {
    if (g_q4_bmeta.d_buf) { trantor_alloc_untrack(g_q4_bmeta.d_buf); cudaFree(g_q4_bmeta.d_buf); }
    g_q4_bmeta.d_buf = nullptr; g_q4_bmeta.d_cap = 0;
    const size_t ncap = bytes > 65536 ? bytes : 65536;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_bmeta.d_buf, ncap)) != cudaSuccess || !g_q4_bmeta.d_buf) {
      g_q4_bmeta.d_buf = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_q4_bmeta.d_buf, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-batch-meta"), ncap);
    g_q4_bmeta.d_cap = ncap;
  }
  const size_t want_pin = (bytes * 64 > (2u << 20)) ? (bytes * 64) : (2u << 20);
  if (!g_q4_bmeta.h_pin || bytes > g_q4_bmeta.h_cap) {
    if (g_q4_bmeta.h_pin) { cudaStreamSynchronize(g_stream); cudaFreeHost(g_q4_bmeta.h_pin); }
    g_q4_bmeta.h_pin = nullptr; g_q4_bmeta.h_cap = 0; g_q4_bmeta.h_off = 0;
    if (cudaHostAlloc(&g_q4_bmeta.h_pin, want_pin, cudaHostAllocDefault) != cudaSuccess || !g_q4_bmeta.h_pin) {
      g_q4_bmeta.h_pin = nullptr;
      return -2;
    }
    g_q4_bmeta.h_cap = want_pin;
  }
  if (g_q4_bmeta.h_off + bytes > g_q4_bmeta.h_cap) {
    cudaStreamSynchronize(g_stream);
    g_q4_bmeta.h_off = 0;
  }
  *h_out = g_q4_bmeta.h_pin + g_q4_bmeta.h_off;
  g_q4_bmeta.h_off += bytes;
  *d_out = g_q4_bmeta.d_buf;
  return 0;
}

static int qwen4_batch_meta_commit(const uint8_t *h_ptr, size_t bytes) {
  cudaError_t e = cudaMemcpyAsync(g_q4_bmeta.d_buf, h_ptr, bytes, cudaMemcpyHostToDevice, g_stream);
  return (int)e;
}

__global__ void k_qwen4moe_gdn_conv_batch_ptrs_f32(
    const float *__restrict__ qkvz, const float *__restrict__ conv_w,
    float *const *__restrict__ conv_rings, const int *__restrict__ ring_lens,
    float *__restrict__ conv_out, int B, int qkvz_stride, int conv_dim, int conv_k) {
  const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int b = (int)blockIdx.y;
  if (c >= conv_dim || b >= B) return;
  const float *qt = qkvz + (size_t)b * qkvz_stride;
  float *ring = conv_rings[b];
  const int ring_len = ring_lens[b];
  const float *cw = conv_w + (size_t)c * conv_k;
  const int hist_needed = conv_k - 1;
  float acc = 0.0f;
  for (int j = 0; j < hist_needed; ++j) {
    const int hp = ring_len - hist_needed + j;
    if (ring && hp >= 0 && hp < ring_len) {
      acc += cw[j] * ring[(size_t)hp * conv_dim + c];
    }
  }
  const float cur = qt[c];
  acc += cw[hist_needed] * cur;
  conv_out[(size_t)b * conv_dim + c] = qwen4moe_silu(acc);
  if (hist_needed > 0 && ring) {
    if (ring_len < hist_needed) {
      ring[(size_t)ring_len * conv_dim + c] = cur;
    } else {
      for (int j = 0; j < hist_needed - 1; ++j) {
        ring[(size_t)j * conv_dim + c] = ring[(size_t)(j + 1) * conv_dim + c];
      }
      ring[(size_t)(hist_needed - 1) * conv_dim + c] = cur;
    }
  }
}

__global__ void k_qwen4moe_gdn_delta_batch_ptrs_f32(
    const float *__restrict__ conv_out, const float *__restrict__ qkvz, const float *__restrict__ ba,
    const float *__restrict__ a_log, const float *__restrict__ dt_bias, const float *__restrict__ norm_w,
    float *const *__restrict__ rec_states, float *__restrict__ core_out,
    int B, int qkvz_stride, int conv_dim, int n_k_heads, int n_v_heads, int k_dim, int v_dim, float eps, int tiled_v_heads) {
  const int h = (int)blockIdx.x;
  const int b = (int)blockIdx.y;
  if (h >= n_v_heads || b >= B) return;
  const int d = (int)threadIdx.x;
  const int ty = (int)threadIdx.y;
  const int repeat = n_v_heads / n_k_heads;
  const int kh = tiled_v_heads ? (h % n_k_heads) : (h / (repeat > 0 ? repeat : 1));
  const int total_k = n_k_heads * k_dim;
  const int v_total = n_v_heads * v_dim;
  const float *co = conv_out + (size_t)b * conv_dim;
  const float *q_src = co + (size_t)kh * k_dim;
  const float *k_src = co + (size_t)total_k + (size_t)kh * k_dim;
  const float *v_src = co + (size_t)(2 * total_k) + (size_t)h * v_dim;
  const float *z_src = qkvz + (size_t)b * qkvz_stride + conv_dim + (size_t)h * v_dim;
  const float *ba_b = ba + (size_t)b * (2 * n_v_heads);

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float sm_red[4][128];

  if (ty == 0) {
    float qv = (d < k_dim) ? q_src[d] : 0.0f;
    sm_red[0][d] = qv * qv;
  } else if (ty == 1) {
    float kv = (d < k_dim) ? k_src[d] : 0.0f;
    sm_red[1][d] = kv * kv;
  }
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (ty < 2 && d < off) sm_red[ty][d] += sm_red[ty][d + off];
    __syncthreads();
  }
  if (ty == 0 && d < k_dim) {
    const float q_inv = rsqrtf(sm_red[0][0] + eps) * rsqrtf((float)k_dim);
    sq[d] = q_src[d] * q_inv;
  } else if (ty == 1 && d < k_dim) {
    const float k_inv = rsqrtf(sm_red[1][0] + eps);
    sk[d] = k_src[d] * k_inv;
  }
  __syncthreads();

  const float beta = qwen4moe_sigmoid(ba_b[h]);
  const float aa = expf(a_log[h]);
  const float ax = ba_b[n_v_heads + h] + dt_bias[h];
  const float dt = (ax > 20.0f) ? ax : log1pf(expf(ax));
  const float decay = expf(-aa * dt);

  const int chunk = (k_dim + 3) >> 2;
  const int i0 = ty * chunk;
  const int i1 = (i0 + chunk < k_dim) ? (i0 + chunk) : k_dim;
  float *S = rec_states[b] + (size_t)h * (size_t)k_dim * (size_t)v_dim;

  float sr[32];
  float kv_part = 0.0f;
  if (d < v_dim) {
    for (int i = i0; i < i1; ++i) {
      const float sd = S[(size_t)i * v_dim + d] * decay;
      sr[i - i0] = sd;
      kv_part = fmaf(sd, sk[i], kv_part);
    }
  }
  sm_red[ty][d] = kv_part;
  __syncthreads();

  float ro_part = 0.0f;
  if (d < v_dim) {
    const float kvmem = sm_red[0][d] + sm_red[1][d] + sm_red[2][d] + sm_red[3][d];
    const float delta = (v_src[d] - kvmem) * beta;
    for (int i = i0; i < i1; ++i) {
      const float sv = fmaf(sk[i], delta, sr[i - i0]);
      S[(size_t)i * v_dim + d] = sv;
      ro_part = fmaf(sv, sq[i], ro_part);
    }
  }
  sm_red[ty][d] = ro_part;
  __syncthreads();

  float out_d = 0.0f;
  if (ty == 0) {
    out_d = (d < v_dim) ? (sm_red[0][d] + sm_red[1][d] + sm_red[2][d] + sm_red[3][d]) : 0.0f;
    sm_red[0][d] = out_d * out_d;
  }
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (ty == 0 && d < off) sm_red[0][d] += sm_red[0][d + off];
    __syncthreads();
  }
  if (ty == 0 && d < v_dim) {
    const float inv = rsqrtf(sm_red[0][0] / (float)v_dim + eps);
    core_out[(size_t)b * v_total + (size_t)h * v_dim + d] = norm_w[d] * (out_d * inv) * qwen4moe_sigmoid(z_src[d]);
  }
}

static float *g_q4_batch_gdn_conv = nullptr;
static size_t g_q4_batch_gdn_conv_cap = 0;

extern "C" int fcuda_qwen4moe_gdn_step_batch_ptrs_f32(
    const float *qkvz, const float *ba, const float *conv_w,
    const float *a_log, const float *dt_bias, const float *norm_w,
    void *const *h_conv_rings, void *const *h_rec_states, const int *h_ring_lens,
    float *core_out, int B, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, float eps, int tiled_v_heads) {
  if (!qkvz || !ba || !conv_w || !a_log || !dt_bias || !norm_w || !h_conv_rings || !h_rec_states || !h_ring_lens || !core_out) return -1;
  if (B <= 0 || n_k_heads <= 0 || n_v_heads <= 0 || k_dim <= 0 || v_dim <= 0 || k_dim > 128 || v_dim > 128 || conv_k <= 0) return -1;
  const int v_total = n_v_heads * v_dim;
  const int conv_dim = 2 * n_k_heads * k_dim + v_total;
  const int qkvz_stride = conv_dim + v_total;
  const size_t need_c = (size_t)B * (size_t)conv_dim;
  if (!g_q4_batch_gdn_conv || need_c > g_q4_batch_gdn_conv_cap) {
    if (g_q4_batch_gdn_conv) { trantor_alloc_untrack(g_q4_batch_gdn_conv); cudaFree(g_q4_batch_gdn_conv); }
    g_q4_batch_gdn_conv = nullptr; g_q4_batch_gdn_conv_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_batch_gdn_conv, need_c * sizeof(float))) != cudaSuccess || !g_q4_batch_gdn_conv) {
      g_q4_batch_gdn_conv = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_q4_batch_gdn_conv, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-batch-gdn-conv"), need_c * sizeof(float));
    g_q4_batch_gdn_conv_cap = need_c;
  }
  auto align16 = [](size_t x) -> size_t { return (x + 15) & ~(size_t)15; };
  const size_t off_cr = 0;
  const size_t off_rs = align16(off_cr + (size_t)B * sizeof(void *));
  const size_t off_rl = align16(off_rs + (size_t)B * sizeof(void *));
  const size_t meta_bytes = align16(off_rl + (size_t)B * sizeof(int));
  uint8_t *h_meta = nullptr;
  uint8_t *d_meta = nullptr;
  int rc = qwen4_batch_meta_reserve(meta_bytes, &h_meta, &d_meta);
  if (rc != 0) return rc;
  memcpy(h_meta + off_cr, h_conv_rings, (size_t)B * sizeof(void *));
  memcpy(h_meta + off_rs, h_rec_states, (size_t)B * sizeof(void *));
  memcpy(h_meta + off_rl, h_ring_lens, (size_t)B * sizeof(int));
  rc = qwen4_batch_meta_commit(h_meta, meta_bytes);
  if (rc != 0) return rc;
  float *const *d_cr = (float *const *)(d_meta + off_cr);
  float *const *d_rs = (float *const *)(d_meta + off_rs);
  const int *d_rl = (const int *)(d_meta + off_rl);
  k_qwen4moe_gdn_conv_batch_ptrs_f32<<<dim3((conv_dim + 255) / 256, B), 256, 0, g_stream>>>(
      qkvz, conv_w, d_cr, d_rl, g_q4_batch_gdn_conv, B, qkvz_stride, conv_dim, conv_k);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  k_qwen4moe_gdn_delta_batch_ptrs_f32<<<dim3(n_v_heads, B), dim3(128, 4), 0, g_stream>>>(
      g_q4_batch_gdn_conv, qkvz, ba, a_log, dt_bias, norm_w, d_rs, core_out,
      B, qkvz_stride, conv_dim, n_k_heads, n_v_heads, k_dim, v_dim, eps, tiled_v_heads);
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_qsa_prep_batch_ptrs_f32(
    const float *__restrict__ q_raw, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    float *__restrict__ q_buf, float *__restrict__ gate_buf,
    float *const *__restrict__ k_caches, float *const *__restrict__ v_caches,
    const int *__restrict__ cur_positions, const int *__restrict__ pos_ts,
    const int *__restrict__ pos_hs, const int *__restrict__ pos_ws,
    int B, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int sec_h, int sec_w, float eps, int gain1p, int output_gate) {
  const int b = (int)blockIdx.x;
  const int lane_b = (int)blockIdx.y;
  if (lane_b >= B) return;
  const int tid = (int)threadIdx.x;
  const int cur_pos = cur_positions[lane_b];
  const int pos_t = pos_ts[lane_b];
  const int pos_h = pos_hs[lane_b];
  const int pos_w = pos_ws[lane_b];
  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  const size_t o_stride = (size_t)n_heads * head_dim;
  if (b < n_heads) {
    const size_t q_stride = (size_t)n_heads * (output_gate ? 2 * head_dim : head_dim);
    const float *src = q_raw + (size_t)lane_b * q_stride + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    const float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && gate_buf && tid < head_dim) {
      gate_buf[(size_t)lane_b * o_stride + (size_t)b * head_dim + tid] = src[head_dim + tid];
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
      q_buf[(size_t)lane_b * o_stride + (size_t)b * head_dim + tid] = sh[tid];
    }
    return;
  }
  const int kvh = b - n_heads;
  if (kvh >= n_kv_heads) return;
  const int kv_dim = n_kv_heads * head_dim;
  const float *ks = k_in + (size_t)lane_b * kv_dim + (size_t)kvh * head_dim;
  const float *vs = v_in + (size_t)lane_b * kv_dim + (size_t)kvh * head_dim;
  float *kc = k_caches[lane_b];
  float *vc = v_caches[lane_b];
  if (tid < head_dim) {
    vc[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = vs[tid];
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
    kc[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = sh[tid];
  }
}

__global__ void k_qwen4moe_qsa_attend_fast256_batch_ptrs_f32(
    const float *__restrict__ q_buf, const float *__restrict__ gate_buf,
    float *const *__restrict__ k_caches, float *const *__restrict__ v_caches,
    const int *__restrict__ cur_positions, float *__restrict__ attn_out,
    int B, int n_heads, int n_kv_heads, int output_gate) {
  const int h = (int)blockIdx.x;
  const int lane_b = (int)blockIdx.y;
  if (h >= n_heads || lane_b >= B) return;
  const int cur_pos = cur_positions[lane_b];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;
  const size_t o_base = ((size_t)lane_b * n_heads + h) * 256;
  const float *qh = q_buf + o_base;
  const float *k_cache = k_caches[lane_b];
  const float *v_cache = v_caches[lane_b];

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
  float out_v = g_acc / g_den;
  if (output_gate && gate_buf) out_v *= qwen4moe_sigmoid(gate_buf[o_base + tid]);
  attn_out[o_base + tid] = out_v;
}

static float *g_q4_batch_qsa_q = nullptr;
static float *g_q4_batch_qsa_g = nullptr;
static size_t g_q4_batch_qsa_cap = 0;
static float *g_q4_batch_qsa_split_ml = nullptr;
static float *g_q4_batch_qsa_split_o = nullptr;
static size_t g_q4_batch_qsa_split_cap = 0;

static int qwen4_batch_qsa_split_reserve(size_t need_slots) {
  if (g_q4_batch_qsa_split_ml && g_q4_batch_qsa_split_o && need_slots <= g_q4_batch_qsa_split_cap) {
    return 0;
  }
  if (g_q4_batch_qsa_split_ml) { trantor_alloc_untrack(g_q4_batch_qsa_split_ml); cudaFree(g_q4_batch_qsa_split_ml); }
  if (g_q4_batch_qsa_split_o) { trantor_alloc_untrack(g_q4_batch_qsa_split_o); cudaFree(g_q4_batch_qsa_split_o); }
  g_q4_batch_qsa_split_ml = nullptr;
  g_q4_batch_qsa_split_o = nullptr;
  g_q4_batch_qsa_split_cap = 0;
  const size_t ml_bytes = need_slots * 2u * sizeof(float);
  const size_t o_bytes = need_slots * 256u * sizeof(float);
  if (fcuda_alloc_status(cudaMalloc(&g_q4_batch_qsa_split_ml, ml_bytes)) != cudaSuccess || !g_q4_batch_qsa_split_ml ||
      fcuda_alloc_status(cudaMalloc(&g_q4_batch_qsa_split_o, o_bytes)) != cudaSuccess || !g_q4_batch_qsa_split_o) {
    if (g_q4_batch_qsa_split_ml) { cudaFree(g_q4_batch_qsa_split_ml); g_q4_batch_qsa_split_ml = nullptr; }
    if (g_q4_batch_qsa_split_o) { cudaFree(g_q4_batch_qsa_split_o); g_q4_batch_qsa_split_o = nullptr; }
    return FCUDA_SCRATCH_ALLOC_FAILED;
  }
  trantor_alloc_track(g_q4_batch_qsa_split_ml, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-batch-qsa-split-ml"), ml_bytes);
  trantor_alloc_track(g_q4_batch_qsa_split_o, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-batch-qsa-split-o"), o_bytes);
  g_q4_batch_qsa_split_cap = need_slots;
  return 0;
}

__global__ void k_qwen4moe_qsa_attend_fast256_batch_ptrs_splitk_f32(
    const float *__restrict__ q_buf,
    float *const *__restrict__ k_caches, float *const *__restrict__ v_caches,
    const int *__restrict__ cur_positions,
    float *__restrict__ split_m_l, float *__restrict__ split_o,
    int B, int n_heads, int n_kv_heads, int splits) {
  const int h = (int)blockIdx.x;
  const int lane_b = (int)blockIdx.y;
  const int sp = (int)blockIdx.z;
  if (h >= n_heads || lane_b >= B || sp >= splits) return;
  const int tid = (int)threadIdx.x;
  const int cur_pos = cur_positions[lane_b];
  const int n_tok = cur_pos + 1;
  const int chunk = (n_tok + splits - 1) / splits;
  const int t_start = sp * chunk;
  const int t_end = (t_start + chunk < n_tok) ? (t_start + chunk) : n_tok;
  const size_t slot_idx = ((size_t)lane_b * n_heads + h) * (size_t)splits + (size_t)sp;
  if (t_start >= t_end) {
    if (tid == 0) {
      split_m_l[slot_idx * 2] = -1e30f;
      split_m_l[slot_idx * 2 + 1] = 0.0f;
    }
    split_o[slot_idx * 256u + (size_t)tid] = 0.0f;
    return;
  }
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;
  const size_t o_base = ((size_t)lane_b * n_heads + h) * 256u;
  const float *qh = q_buf + o_base;
  const float *k_cache = k_caches[lane_b];
  const float *v_cache = v_caches[lane_b];

  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = qh[lane + j * 32];

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int t = t_start + warp; t < t_end; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256u;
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
    split_m_l[slot_idx * 2] = g_max;
    split_m_l[slot_idx * 2 + 1] = g_den;
  }
  split_o[slot_idx * 256u + (size_t)tid] = g_acc;
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_attend_fast256_batch_ptrs_splitk_half(
    const float *__restrict__ q_buf,
    uint16_t *const *__restrict__ k_caches, uint16_t *const *__restrict__ v_caches,
    const int *__restrict__ cur_positions,
    float *__restrict__ split_m_l, float *__restrict__ split_o,
    int B, int n_heads, int n_kv_heads, int splits) {
  const int h = (int)blockIdx.x;
  const int lane_b = (int)blockIdx.y;
  const int sp = (int)blockIdx.z;
  if (h >= n_heads || lane_b >= B || sp >= splits) return;
  const int tid = (int)threadIdx.x;
  const int cur_pos = cur_positions[lane_b];
  const int n_tok = cur_pos + 1;
  const int chunk = (n_tok + splits - 1) / splits;
  const int t_start = sp * chunk;
  const int t_end = (t_start + chunk < n_tok) ? (t_start + chunk) : n_tok;
  const size_t slot_idx = ((size_t)lane_b * n_heads + h) * (size_t)splits + (size_t)sp;
  if (t_start >= t_end) {
    if (tid == 0) {
      split_m_l[slot_idx * 2] = -1e30f;
      split_m_l[slot_idx * 2 + 1] = 0.0f;
    }
    split_o[slot_idx * 256u + (size_t)tid] = 0.0f;
    return;
  }
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;
  const size_t o_base = ((size_t)lane_b * n_heads + h) * 256u;
  const float *qh = q_buf + o_base;
  const uint16_t *k_cache = k_caches[lane_b];
  const uint16_t *v_cache = v_caches[lane_b];

  float q_reg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = qh[lane + j * 32];

  float max_s = -1e30f;
  float denom = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int t = t_start + warp; t < t_end; t += 8) {
    const size_t kv_off = (size_t)t * kv_dim + (size_t)kvh * 256u;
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
    split_m_l[slot_idx * 2] = g_max;
    split_m_l[slot_idx * 2 + 1] = g_den;
  }
  split_o[slot_idx * 256u + (size_t)tid] = g_acc;
}

__global__ void k_qwen4moe_qsa_batch_splitk_merge(
    const float *__restrict__ split_m_l, const float *__restrict__ split_o,
    const float *__restrict__ gate_buf, float *__restrict__ attn_out,
    int B, int n_heads, int splits, int output_gate) {
  const int h = (int)blockIdx.x;
  const int lane_b = (int)blockIdx.y;
  if (h >= n_heads || lane_b >= B) return;
  const int tid = (int)threadIdx.x;
  const size_t base_slot = ((size_t)lane_b * n_heads + h) * (size_t)splits;
  float m_max = -1e30f;
  for (int s = 0; s < splits; ++s) {
    const float l_s = split_m_l[(base_slot + (size_t)s) * 2u + 1u];
    if (l_s > 0.0f) {
      m_max = fmaxf(m_max, split_m_l[(base_slot + (size_t)s) * 2u]);
    }
  }
  float den = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float l_s = split_m_l[(base_slot + (size_t)s) * 2u + 1u];
    if (l_s > 0.0f) {
      const float m_s = split_m_l[(base_slot + (size_t)s) * 2u];
      const float c = expf(m_s - m_max);
      den += l_s * c;
      acc += split_o[(base_slot + (size_t)s) * 256u + (size_t)tid] * c;
    }
  }
  const size_t o_base = ((size_t)lane_b * n_heads + h) * 256u;
  float out_v = (den > 0.0f) ? (acc / den) : 0.0f;
  if (output_gate && gate_buf) out_v *= qwen4moe_sigmoid(gate_buf[o_base + tid]);
  attn_out[o_base + tid] = out_v;
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_prep_batch_ptrs_half(
    const float *__restrict__ q_raw, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    float *__restrict__ q_buf, float *__restrict__ gate_buf,
    uint16_t *const *__restrict__ k_caches, uint16_t *const *__restrict__ v_caches,
    const int *__restrict__ cur_positions, const int *__restrict__ pos_ts,
    const int *__restrict__ pos_hs, const int *__restrict__ pos_ws,
    int B, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int sec_h, int sec_w, float eps, int gain1p, int output_gate) {
  const int b = (int)blockIdx.x;
  const int lane_b = (int)blockIdx.y;
  if (lane_b >= B) return;
  const int tid = (int)threadIdx.x;
  const int cur_pos = cur_positions[lane_b];
  const int pos_t = pos_ts[lane_b];
  const int pos_h = pos_hs[lane_b];
  const int pos_w = pos_ws[lane_b];
  __shared__ float sh[256];
  __shared__ float sred[256];
  const int half = rotary_dim / 2;
  const size_t o_stride = (size_t)n_heads * head_dim;
  if (b < n_heads) {
    const size_t q_stride = (size_t)n_heads * (output_gate ? 2 * head_dim : head_dim);
    const float *src = q_raw + (size_t)lane_b * q_stride + (size_t)b * (output_gate ? 2 * head_dim : head_dim);
    const float v = (tid < head_dim) ? src[tid] : 0.0f;
    if (output_gate && gate_buf && tid < head_dim) {
      gate_buf[(size_t)lane_b * o_stride + (size_t)b * head_dim + tid] = src[head_dim + tid];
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
      q_buf[(size_t)lane_b * o_stride + (size_t)b * head_dim + tid] = sh[tid];
    }
    return;
  }
  const int kvh = b - n_heads;
  if (kvh >= n_kv_heads) return;
  const int kv_dim = n_kv_heads * head_dim;
  const float *ks = k_in + (size_t)lane_b * kv_dim + (size_t)kvh * head_dim;
  const float *vs = v_in + (size_t)lane_b * kv_dim + (size_t)kvh * head_dim;
  uint16_t *kc = k_caches[lane_b];
  uint16_t *vc = v_caches[lane_b];
  if (tid < head_dim) {
    vc[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = qwen4_f32_to_kv16<KV_MODE>(vs[tid]);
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
    kc[(size_t)cur_pos * kv_dim + (size_t)kvh * head_dim + tid] = qwen4_f32_to_kv16<KV_MODE>(sh[tid]);
  }
}

template <int KV_MODE>
__global__ void k_qwen4moe_qsa_attend_fast256_batch_ptrs_half(
    const float *__restrict__ q_buf, const float *__restrict__ gate_buf,
    uint16_t *const *__restrict__ k_caches, uint16_t *const *__restrict__ v_caches,
    const int *__restrict__ cur_positions, float *__restrict__ attn_out,
    int B, int n_heads, int n_kv_heads, int output_gate) {
  const int h = (int)blockIdx.x;
  const int lane_b = (int)blockIdx.y;
  if (h >= n_heads || lane_b >= B) return;
  const int cur_pos = cur_positions[lane_b];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_heads / n_kv_heads;
  const int kvh = h / (group > 0 ? group : 1);
  const int kv_dim = n_kv_heads * 256;
  const float scale = 0.0625f;
  const size_t o_base = ((size_t)lane_b * n_heads + h) * 256;
  const float *qh = q_buf + o_base;
  const uint16_t *k_cache = k_caches[lane_b];
  const uint16_t *v_cache = v_caches[lane_b];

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
  float out_v = g_acc / g_den;
  if (output_gate && gate_buf) out_v *= qwen4moe_sigmoid(gate_buf[o_base + tid]);
  attn_out[o_base + tid] = out_v;
}

extern "C" int fcuda_qwen4moe_qsa_step_batch_ptrs_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    void *const *h_k_caches, void *const *h_v_caches,
    const int *h_cur_pos, const int *h_pos_t, const int *h_pos_h, const int *h_pos_w,
    float *attn_out, int B, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int sec_h, int sec_w, float eps, int gain1p, int output_gate) {
  if (!q_raw || !k_in || !v_in || !h_k_caches || !h_v_caches || !h_cur_pos || !h_pos_t || !h_pos_h || !h_pos_w || !attn_out) return -1;
  if (B <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256) return -1;
  const size_t need_q = (size_t)B * (size_t)n_heads * (size_t)head_dim;
  if (!g_q4_batch_qsa_q || !g_q4_batch_qsa_g || need_q > g_q4_batch_qsa_cap) {
    if (g_q4_batch_qsa_q) { trantor_alloc_untrack(g_q4_batch_qsa_q); cudaFree(g_q4_batch_qsa_q); }
    if (g_q4_batch_qsa_g) { trantor_alloc_untrack(g_q4_batch_qsa_g); cudaFree(g_q4_batch_qsa_g); }
    g_q4_batch_qsa_q = nullptr; g_q4_batch_qsa_g = nullptr; g_q4_batch_qsa_cap = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_batch_qsa_q, need_q * sizeof(float))) != cudaSuccess || !g_q4_batch_qsa_q ||
        fcuda_alloc_status(cudaMalloc(&g_q4_batch_qsa_g, need_q * sizeof(float))) != cudaSuccess || !g_q4_batch_qsa_g) {
      if (g_q4_batch_qsa_q) { cudaFree(g_q4_batch_qsa_q); g_q4_batch_qsa_q = nullptr; }
      if (g_q4_batch_qsa_g) { cudaFree(g_q4_batch_qsa_g); g_q4_batch_qsa_g = nullptr; }
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_q4_batch_qsa_q, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-batch-qsa-q"), need_q * sizeof(float));
    trantor_alloc_track(g_q4_batch_qsa_g, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-batch-qsa-g"), need_q * sizeof(float));
    g_q4_batch_qsa_cap = need_q;
  }
  auto align16 = [](size_t x) -> size_t { return (x + 15) & ~(size_t)15; };
  const size_t off_kc = 0;
  const size_t off_vc = align16(off_kc + (size_t)B * sizeof(void *));
  const size_t off_cp = align16(off_vc + (size_t)B * sizeof(void *));
  const size_t off_pt = align16(off_cp + (size_t)B * sizeof(int));
  const size_t off_ph = align16(off_pt + (size_t)B * sizeof(int));
  const size_t off_pw = align16(off_ph + (size_t)B * sizeof(int));
  const size_t meta_bytes = align16(off_pw + (size_t)B * sizeof(int));
  uint8_t *h_meta = nullptr;
  uint8_t *d_meta = nullptr;
  int rc = qwen4_batch_meta_reserve(meta_bytes, &h_meta, &d_meta);
  if (rc != 0) return rc;
  memcpy(h_meta + off_kc, h_k_caches, (size_t)B * sizeof(void *));
  memcpy(h_meta + off_vc, h_v_caches, (size_t)B * sizeof(void *));
  memcpy(h_meta + off_cp, h_cur_pos, (size_t)B * sizeof(int));
  memcpy(h_meta + off_pt, h_pos_t, (size_t)B * sizeof(int));
  memcpy(h_meta + off_ph, h_pos_h, (size_t)B * sizeof(int));
  memcpy(h_meta + off_pw, h_pos_w, (size_t)B * sizeof(int));
  rc = qwen4_batch_meta_commit(h_meta, meta_bytes);
  if (rc != 0) return rc;
  const int *d_cp = (const int *)(d_meta + off_cp);
  const int *d_pt = (const int *)(d_meta + off_pt);
  const int *d_ph = (const int *)(d_meta + off_ph);
  const int *d_pw = (const int *)(d_meta + off_pw);
  if (g_q4_bgraph.capturing && B == g_q4_bgraph.batch_size && g_q4_bgraph.d_step_pos != nullptr) {
    d_cp = g_q4_bgraph.d_step_pos;
    d_pt = g_q4_bgraph.d_step_pos + B;
    d_ph = g_q4_bgraph.d_step_pos + 2 * B;
    d_pw = g_q4_bgraph.d_step_pos + 3 * B;
  }
  const int kv_mode = (sec_h >> 16) & 3;
  const int real_sec_h = sec_h & 0xFFFF;
  int max_cur_pos = 0;
  for (int b = 0; b < B; ++b) {
    if (h_cur_pos[b] > max_cur_pos) max_cur_pos = h_cur_pos[b];
  }
  int splits = 1;
  if (max_cur_pos >= 1024) {
    const int target_blocks = 256;
    const int base_blocks = B * n_heads;
    int s = (target_blocks + base_blocks - 1) / (base_blocks > 0 ? base_blocks : 1);
    if (s < 4 && base_blocks < 128) s = 4;
    const int max_by_len = (max_cur_pos + 1) / 64;
    if (s > max_by_len) s = max_by_len;
    if (s > 32) s = 32;
    if (s < 1) s = 1;
    splits = s;
  }
  if (kv_mode == 1) {
    uint16_t *const *d_kc16 = (uint16_t *const *)(d_meta + off_kc);
    uint16_t *const *d_vc16 = (uint16_t *const *)(d_meta + off_vc);
    k_qwen4moe_qsa_prep_batch_ptrs_half<1><<<dim3(n_heads + n_kv_heads, B), 256, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, g_q4_batch_qsa_q, output_gate ? g_q4_batch_qsa_g : nullptr,
        d_kc16, d_vc16, d_cp, d_pt, d_ph, d_pw, B, n_heads, n_kv_heads, head_dim, rotary_dim,
        theta, real_sec_h, sec_w, eps, gain1p, output_gate);
  } else if (kv_mode == 2) {
    uint16_t *const *d_kc16 = (uint16_t *const *)(d_meta + off_kc);
    uint16_t *const *d_vc16 = (uint16_t *const *)(d_meta + off_vc);
    k_qwen4moe_qsa_prep_batch_ptrs_half<2><<<dim3(n_heads + n_kv_heads, B), 256, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, g_q4_batch_qsa_q, output_gate ? g_q4_batch_qsa_g : nullptr,
        d_kc16, d_vc16, d_cp, d_pt, d_ph, d_pw, B, n_heads, n_kv_heads, head_dim, rotary_dim,
        theta, real_sec_h, sec_w, eps, gain1p, output_gate);
  } else {
    float *const *d_kc = (float *const *)(d_meta + off_kc);
    float *const *d_vc = (float *const *)(d_meta + off_vc);
    k_qwen4moe_qsa_prep_batch_ptrs_f32<<<dim3(n_heads + n_kv_heads, B), 256, 0, g_stream>>>(
        q_raw, k_in, v_in, q_norm_w, k_norm_w, g_q4_batch_qsa_q, output_gate ? g_q4_batch_qsa_g : nullptr,
        d_kc, d_vc, d_cp, d_pt, d_ph, d_pw, B, n_heads, n_kv_heads, head_dim, rotary_dim,
        theta, real_sec_h, sec_w, eps, gain1p, output_gate);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;

  bool hr_qsa_active = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_QSA_DECODE_ATTEND
  if (fcuda_hotreload_argpack_active(FCUDA_HR_ARGPACK_QWEN4_QSA_DECODE_ATTEND) &&
      B <= 255 && n_heads <= 255 && n_kv_heads <= 63) {
    hr_qsa_active = true;
  }
#endif
  if (hr_qsa_active || splits > 1) {
    const size_t need_slots = (size_t)B * (size_t)n_heads * (size_t)splits;
    rc = qwen4_batch_qsa_split_reserve(need_slots);
    if (rc != 0) return rc;
    bool dispatched = false;
#ifdef FCUDA_HR_ARGPACK_QWEN4_QSA_DECODE_ATTEND
    if (hr_qsa_active) {
      FakSlotArgPack pack{};
      pack.a0 = (uint64_t)(uintptr_t)g_q4_batch_qsa_q;
      pack.a1 = (uint64_t)(uintptr_t)(output_gate ? g_q4_batch_qsa_g : nullptr);
      pack.a2 = (uint64_t)(uintptr_t)(d_meta + off_kc);
      pack.a3 = (uint64_t)(uintptr_t)(d_meta + off_vc);
      pack.a4 = (uint64_t)(uintptr_t)d_cp;
      pack.a5 = (uint64_t)(uintptr_t)g_q4_batch_qsa_split_ml;
      pack.a6 = (uint64_t)(uintptr_t)g_q4_batch_qsa_split_o;
      pack.a7 = ((uint32_t)(B & 0xFF) << 24) |
                ((uint32_t)(n_heads & 0xFF) << 16) |
                ((uint32_t)(n_kv_heads & 0x3F) << 10) |
                ((uint32_t)(kv_mode & 0x3) << 8) |
                (uint32_t)(splits & 0xFF);
      if (fcuda_hotreload_try_argpack_slot(
              FCUDA_HR_ARGPACK_QWEN4_QSA_DECODE_ATTEND,
              (unsigned int)n_heads, (unsigned int)B, (unsigned int)splits, 256u, &pack)) {
        dispatched = true;
      }
    }
#endif
    if (!dispatched) {
      if (kv_mode == 1) {
        uint16_t *const *d_kc16 = (uint16_t *const *)(d_meta + off_kc);
        uint16_t *const *d_vc16 = (uint16_t *const *)(d_meta + off_vc);
        k_qwen4moe_qsa_attend_fast256_batch_ptrs_splitk_half<1><<<dim3(n_heads, B, splits), 256, 0, g_stream>>>(
            g_q4_batch_qsa_q, d_kc16, d_vc16, d_cp, g_q4_batch_qsa_split_ml, g_q4_batch_qsa_split_o,
            B, n_heads, n_kv_heads, splits);
      } else if (kv_mode == 2) {
        uint16_t *const *d_kc16 = (uint16_t *const *)(d_meta + off_kc);
        uint16_t *const *d_vc16 = (uint16_t *const *)(d_meta + off_vc);
        k_qwen4moe_qsa_attend_fast256_batch_ptrs_splitk_half<2><<<dim3(n_heads, B, splits), 256, 0, g_stream>>>(
            g_q4_batch_qsa_q, d_kc16, d_vc16, d_cp, g_q4_batch_qsa_split_ml, g_q4_batch_qsa_split_o,
            B, n_heads, n_kv_heads, splits);
      } else {
        float *const *d_kc = (float *const *)(d_meta + off_kc);
        float *const *d_vc = (float *const *)(d_meta + off_vc);
        k_qwen4moe_qsa_attend_fast256_batch_ptrs_splitk_f32<<<dim3(n_heads, B, splits), 256, 0, g_stream>>>(
            g_q4_batch_qsa_q, d_kc, d_vc, d_cp, g_q4_batch_qsa_split_ml, g_q4_batch_qsa_split_o,
            B, n_heads, n_kv_heads, splits);
      }
      err = cudaGetLastError();
      if (err != cudaSuccess) return (int)err;
    }
    k_qwen4moe_qsa_batch_splitk_merge<<<dim3(n_heads, B), 256, 0, g_stream>>>(
        g_q4_batch_qsa_split_ml, g_q4_batch_qsa_split_o,
        output_gate ? g_q4_batch_qsa_g : nullptr, attn_out,
        B, n_heads, splits, output_gate);
    return (int)cudaGetLastError();
  }

  if (kv_mode == 1) {
    uint16_t *const *d_kc16 = (uint16_t *const *)(d_meta + off_kc);
    uint16_t *const *d_vc16 = (uint16_t *const *)(d_meta + off_vc);
    k_qwen4moe_qsa_attend_fast256_batch_ptrs_half<1><<<dim3(n_heads, B), 256, 0, g_stream>>>(
        g_q4_batch_qsa_q, output_gate ? g_q4_batch_qsa_g : nullptr, d_kc16, d_vc16, d_cp, attn_out,
        B, n_heads, n_kv_heads, output_gate);
    return (int)cudaGetLastError();
  }
  if (kv_mode == 2) {
    uint16_t *const *d_kc16 = (uint16_t *const *)(d_meta + off_kc);
    uint16_t *const *d_vc16 = (uint16_t *const *)(d_meta + off_vc);
    k_qwen4moe_qsa_attend_fast256_batch_ptrs_half<2><<<dim3(n_heads, B), 256, 0, g_stream>>>(
        g_q4_batch_qsa_q, output_gate ? g_q4_batch_qsa_g : nullptr, d_kc16, d_vc16, d_cp, attn_out,
        B, n_heads, n_kv_heads, output_gate);
    return (int)cudaGetLastError();
  }
  float *const *d_kc = (float *const *)(d_meta + off_kc);
  float *const *d_vc = (float *const *)(d_meta + off_vc);
  k_qwen4moe_qsa_attend_fast256_batch_ptrs_f32<<<dim3(n_heads, B), 256, 0, g_stream>>>(
      g_q4_batch_qsa_q, output_gate ? g_q4_batch_qsa_g : nullptr, d_kc, d_vc, d_cp, attn_out,
      B, n_heads, n_kv_heads, output_gate);
  return (int)cudaGetLastError();
}

__global__ void k_qwen4moe_ple_dilated_conv_add_batch_ptrs_f32(
    float *__restrict__ streams, const float *__restrict__ gv, const float *__restrict__ conv_in,
    const float *__restrict__ conv_w, float *const *__restrict__ conv_rings, const int *__restrict__ ring_lens,
    int B, int hc_dim, int conv_k, int dilation) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  const int b = (int)blockIdx.y;
  if (i >= hc_dim || b >= B) return;
  const int ring_cap = (conv_k - 1) * dilation;
  const int ring_len = ring_lens[b];
  float *ring = conv_rings[b];
  const float *cw = conv_w + (size_t)i * conv_k;
  const float cur = conv_in[(size_t)b * hc_dim + i];
  float acc = cw[conv_k - 1] * cur;
  if (ring_cap > 0 && ring) {
    for (int j = 0; j < conv_k - 1; ++j) {
      const int lag = (conv_k - 1 - j) * dilation;
      if (ring_len >= lag) {
        const int slot = (ring_len - lag) % ring_cap;
        acc += cw[j] * ring[(size_t)slot * hc_dim + i];
      }
    }
    ring[(size_t)(ring_len % ring_cap) * hc_dim + i] = cur;
  }
  streams[(size_t)b * hc_dim + i] += gv[(size_t)b * hc_dim + i] + qwen4moe_silu(acc);
}

extern "C" int fcuda_qwen4moe_ple_dilated_conv_add_batch_ptrs_f32(
    float *streams, const float *gv, const float *conv_in, const float *conv_w,
    void *const *h_conv_rings, const int *h_ring_lens, int B, int hc_dim, int conv_k, int dilation) {
  if (!streams || !gv || !conv_in || !conv_w || !h_conv_rings || !h_ring_lens || B <= 0 || hc_dim <= 0 || conv_k <= 0 || dilation <= 0) {
    return -1;
  }
  auto align16 = [](size_t x) -> size_t { return (x + 15) & ~(size_t)15; };
  const size_t off_cr = 0;
  const size_t off_rl = align16(off_cr + (size_t)B * sizeof(void *));
  const size_t meta_bytes = align16(off_rl + (size_t)B * sizeof(int));
  uint8_t *h_meta = nullptr;
  uint8_t *d_meta = nullptr;
  int rc = qwen4_batch_meta_reserve(meta_bytes, &h_meta, &d_meta);
  if (rc != 0) return rc;
  memcpy(h_meta + off_cr, h_conv_rings, (size_t)B * sizeof(void *));
  memcpy(h_meta + off_rl, h_ring_lens, (size_t)B * sizeof(int));
  rc = qwen4_batch_meta_commit(h_meta, meta_bytes);
  if (rc != 0) return rc;
  float *const *d_cr = (float *const *)(d_meta + off_cr);
  const int *d_rl = (const int *)(d_meta + off_rl);
  k_qwen4moe_ple_dilated_conv_add_batch_ptrs_f32<<<dim3((hc_dim + 255) / 256, B), 256, 0, g_stream>>>(
      streams, gv, conv_in, conv_w, d_cr, d_rl, B, hc_dim, conv_k, dilation);
  return (int)cudaGetLastError();
}

extern "C" void fcuda_qwen4moe_batch_graph_reset(void) {
  if (g_q4_bgraph.exec) {
    cudaGraphExecDestroy(g_q4_bgraph.exec);
    g_q4_bgraph.exec = nullptr;
  }
  g_q4_bgraph.capturing = false;
  g_q4_bgraph.ready = false;
  g_q4_bgraph.batch_size = 0;
  g_q4_bgraph.h_cap_off = 0;
}

struct fcuda_qwen4moe_batch_graph_reset_reg {
  fcuda_qwen4moe_batch_graph_reset_reg() { fcuda_hr_register_graph_reset(fcuda_qwen4moe_batch_graph_reset); }
};
static fcuda_qwen4moe_batch_graph_reset_reg g_qwen4moe_batch_graph_reset_reg;

extern "C" int fcuda_qwen4moe_batch_graph_begin_capture(
    int B, const int *h_cur_pos, const int *h_pos_t, const int *h_pos_h, const int *h_pos_w) {
  if (B < 2 || B > 128 || !h_cur_pos || !h_pos_t || !h_pos_h || !h_pos_w) return -1;
  fcuda_qwen4moe_batch_graph_reset();
  if (B > g_q4_bgraph.cap_b || !g_q4_bgraph.d_step_pos || !g_q4_bgraph.h_step_pos) {
    const int ncap = B > 32 ? B : 32;
    const size_t nbytes = (size_t)4 * (size_t)ncap * sizeof(int);
    if (g_q4_bgraph.d_step_pos) { trantor_alloc_untrack(g_q4_bgraph.d_step_pos); cudaFree(g_q4_bgraph.d_step_pos); g_q4_bgraph.d_step_pos = nullptr; }
    if (g_q4_bgraph.h_step_pos) { cudaStreamSynchronize(g_stream); cudaFreeHost(g_q4_bgraph.h_step_pos); g_q4_bgraph.h_step_pos = nullptr; }
    g_q4_bgraph.cap_b = 0;
    if (fcuda_alloc_status(cudaMalloc(&g_q4_bgraph.d_step_pos, nbytes)) != cudaSuccess || !g_q4_bgraph.d_step_pos) {
      g_q4_bgraph.d_step_pos = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    trantor_alloc_track(g_q4_bgraph.d_step_pos, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, TRANTOR_ALLOC_SITE("qwen4-batch-graph-pos"), nbytes);
    if (cudaHostAlloc(&g_q4_bgraph.h_step_pos, nbytes, cudaHostAllocDefault) != cudaSuccess || !g_q4_bgraph.h_step_pos) {
      g_q4_bgraph.h_step_pos = nullptr;
      return -2;
    }
    g_q4_bgraph.cap_b = ncap;
  }
  if (!g_q4_bgraph.h_cap_meta) {
    const size_t cap_bytes = 512u << 10;
    if (cudaHostAlloc(&g_q4_bgraph.h_cap_meta, cap_bytes, cudaHostAllocDefault) != cudaSuccess || !g_q4_bgraph.h_cap_meta) {
      g_q4_bgraph.h_cap_meta = nullptr;
      return -2;
    }
    g_q4_bgraph.h_cap_cap = cap_bytes;
  }
  if (!g_q4_bmeta.d_buf || g_q4_bmeta.d_cap < 65536) {
    uint8_t *tmp_h = nullptr, *tmp_d = nullptr;
    int rc = qwen4_batch_meta_reserve(65536, &tmp_h, &tmp_d);
    if (rc != 0) return rc;
  }
  const size_t b_bytes = (size_t)B * sizeof(int);
  memcpy(g_q4_bgraph.h_step_pos, h_cur_pos, b_bytes);
  memcpy(g_q4_bgraph.h_step_pos + B, h_pos_t, b_bytes);
  memcpy(g_q4_bgraph.h_step_pos + 2 * B, h_pos_h, b_bytes);
  memcpy(g_q4_bgraph.h_step_pos + 3 * B, h_pos_w, b_bytes);
  cudaError_t e = cudaMemcpyAsync(g_q4_bgraph.d_step_pos, g_q4_bgraph.h_step_pos, 4 * b_bytes, cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamSynchronize(g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed);
  if (e != cudaSuccess) return (int)e;
  g_q4_bgraph.capturing = true;
  g_q4_bgraph.batch_size = B;
  g_q4_bgraph.h_cap_off = 0;
  return 0;
}

extern "C" int fcuda_qwen4moe_batch_graph_end_capture(void) {
  g_q4_bgraph.capturing = false;
  cudaGraph_t graph = nullptr;
  cudaError_t e = cudaStreamEndCapture(g_stream, &graph);
  if (e != cudaSuccess || !graph) {
    if (graph) cudaGraphDestroy(graph);
    fcuda_qwen4moe_batch_graph_reset();
    return e != cudaSuccess ? (int)e : -1;
  }
  e = cudaGraphInstantiate(&g_q4_bgraph.exec, graph, 0);
  cudaGraphDestroy(graph);
  if (e != cudaSuccess || !g_q4_bgraph.exec) {
    fcuda_qwen4moe_batch_graph_reset();
    return e != cudaSuccess ? (int)e : -1;
  }
  g_q4_bgraph.ready = true;
  e = cudaGraphLaunch(g_q4_bgraph.exec, g_stream);
  if (e != cudaSuccess) {
    fcuda_qwen4moe_batch_graph_reset();
    return (int)e;
  }
  return 0;
}

extern "C" int fcuda_qwen4moe_batch_graph_launch(
    int B, const int *h_cur_pos, const int *h_pos_t, const int *h_pos_h, const int *h_pos_w) {
  if (!g_q4_bgraph.ready || !g_q4_bgraph.exec || B != g_q4_bgraph.batch_size || B > g_q4_bgraph.cap_b ||
      !h_cur_pos || !h_pos_t || !h_pos_h || !h_pos_w) {
    return -1;
  }
  const size_t b_bytes = (size_t)B * sizeof(int);
  memcpy(g_q4_bgraph.h_step_pos, h_cur_pos, b_bytes);
  memcpy(g_q4_bgraph.h_step_pos + B, h_pos_t, b_bytes);
  memcpy(g_q4_bgraph.h_step_pos + 2 * B, h_pos_h, b_bytes);
  memcpy(g_q4_bgraph.h_step_pos + 3 * B, h_pos_w, b_bytes);
  cudaError_t e = cudaMemcpyAsync(g_q4_bgraph.d_step_pos, g_q4_bgraph.h_step_pos, 4 * b_bytes, cudaMemcpyHostToDevice, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaGraphLaunch(g_q4_bgraph.exec, g_stream);
  return (int)e;
}

#endif
#endif
#endif
