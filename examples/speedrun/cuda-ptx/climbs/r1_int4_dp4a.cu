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
  float acc = 0.0f;
  int vecs = in >> 4;
  const int4 *wv = (const int4 *)w_row;
  const int4 *xv = (const int4 *)x_row;
  for (int i = lane; i < vecs; i += 32) {
    int4 w4 = __ldg(wv + i);
    int4 x4 = __ldg(xv + i);
    int dot = 0;
#if __CUDA_ARCH__ >= 610
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(w4.x), "r"(x4.x));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(w4.y), "r"(x4.y));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(w4.z), "r"(x4.z));
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(w4.w), "r"(x4.w));
#else
    const signed char *wb = (const signed char *)&w4;
    const signed char *xb = (const signed char *)&x4;
    for (int k = 0; k < 16; ++k) dot += (int)wb[k] * (int)xb[k];
#endif
    int b = (i << 4) / block;
    acc += (float)dot * ws_row[b] * xs_row[b];
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) Y[(size_t)p * out + row] = acc;
}
