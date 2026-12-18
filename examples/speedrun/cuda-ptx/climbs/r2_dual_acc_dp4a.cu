extern "C" __global__ void k_q8_0_gemv(
    const signed char *W, const float *Wscale,
    const signed char *qX, const float *xScale,
    float *Y, int out, int in, int P, int block) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int warps = blockDim.x >> 5;
  int row = blockIdx.x * warps + warp;
  int p = blockIdx.y;
  if (row >= out || p >= P) return;
  int nblk = in / block;
  const signed char *w_row = W + (size_t)row * in;
  const float *ws_row = Wscale + (size_t)row * nblk;
  const signed char *x_row = qX + (size_t)p * in;
  const float *xs_row = xScale + (size_t)p * nblk;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  int vecs = in >> 4;
  const int4 *wv = (const int4 *)w_row;
  const int4 *xv = (const int4 *)x_row;
  int i = lane;
  for (; i + 32 < vecs; i += 64) {
    int4 w0 = __ldg(wv + i);
    int4 x0 = __ldg(xv + i);
    int4 w1 = __ldg(wv + i + 32);
    int4 x1 = __ldg(xv + i + 32);
    int d0 = 0, d1 = 0;
#if __CUDA_ARCH__ >= 610
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.x), "r"(x0.x));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.y), "r"(x0.y));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.z), "r"(x0.z));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.w), "r"(x0.w));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d1) : "r"(w1.x), "r"(x1.x));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d1) : "r"(w1.y), "r"(x1.y));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d1) : "r"(w1.z), "r"(x1.z));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d1) : "r"(w1.w), "r"(x1.w));
#else
    const signed char *wb0 = (const signed char *)&w0;
    const signed char *xb0 = (const signed char *)&x0;
    const signed char *wb1 = (const signed char *)&w1;
    const signed char *xb1 = (const signed char *)&x1;
    for (int k = 0; k < 16; ++k) {
      d0 += (int)wb0[k] * (int)xb0[k];
      d1 += (int)wb1[k] * (int)xb1[k];
    }
#endif
    int b0 = (i << 4) / block;
    int b1 = ((i + 32) << 4) / block;
    acc0 += (float)d0 * ws_row[b0] * xs_row[b0];
    acc1 += (float)d1 * ws_row[b1] * xs_row[b1];
  }
  for (; i < vecs; i += 32) {
    int4 w0 = __ldg(wv + i);
    int4 x0 = __ldg(xv + i);
    int d0 = 0;
#if __CUDA_ARCH__ >= 610
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.x), "r"(x0.x));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.y), "r"(x0.y));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.z), "r"(x0.z));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d0) : "r"(w0.w), "r"(x0.w));
#else
    const signed char *wb0 = (const signed char *)&w0;
    const signed char *xb0 = (const signed char *)&x0;
    for (int k = 0; k < 16; ++k) d0 += (int)wb0[k] * (int)xb0[k];
#endif
    int b0 = (i << 4) / block;
    acc0 += (float)d0 * ws_row[b0] * xs_row[b0];
  }
  float acc = acc0 + acc1;
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) Y[(size_t)p * out + row] = acc;
}
