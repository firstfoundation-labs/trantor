extern "C" __global__ void k_q8_0_gemv(
    const signed char *W, const float *Wscale,
    const signed char *qX, const float *xScale,
    float *Y, int out, int in, int P, int block) {
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int p = blockIdx.y;
  if (row >= out || p >= P || (threadIdx.x & 31) != 0) return;
  Y[(size_t)p * out + row] = 42.0f;
}
