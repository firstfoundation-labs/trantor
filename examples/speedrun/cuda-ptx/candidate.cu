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
  for (int b = 0; b < nblk; ++b) {
    float s = ws_row[b] * xs_row[b];
    int sum = 0;
    for (int k = lane; k < block; k += 32) {
      sum += (int)w_row[b * block + k] * (int)x_row[b * block + k];
    }
    for (int off = 16; off > 0; off >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) acc += s * (float)sum;
  }
  if (lane == 0) Y[(size_t)p * out + row] = acc;
}
