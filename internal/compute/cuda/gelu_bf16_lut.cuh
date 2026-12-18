// Device-side SM80+ BF16 GELU lookup-table (LUT) epilogue helpers.
//
// Because BF16 has only 65,536 bit patterns, the entire GELU function fits in:
//   - 128 KiB (65536 * uint16_t) for forward BF16->BF16 zero-transcendental lookup
//   - 512 KiB (65536 * int64_t)  for packed (low 16b BF16 GELU, high 32b FP32 dGELU)
// Both tables stay resident in L2/L1 cache on SM80+ GPUs and eliminate erf/tanh/exp
// instructions with 0-ULP drift relative to IEEE-754 RNE BF16 reference evaluation.
#pragma once

#include <stdint.h>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

#define TRANTOR_BF16_GELU_LUT_ENTRIES 65536
#define TRANTOR_BF16_GELU_LUT_BYTES (TRANTOR_BF16_GELU_LUT_ENTRIES * sizeof(uint16_t))
#define TRANTOR_BF16_GELU_PACKED_LUT_BYTES (TRANTOR_BF16_GELU_LUT_ENTRIES * sizeof(int64_t))

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// bf16_gelu_lut_eval evaluates GELU(x) in BF16 via a single 128 KiB LUT load.
static __device__ __forceinline__ __nv_bfloat16
bf16_gelu_lut_eval(__nv_bfloat16 x, const uint16_t *__restrict__ lut) {
    const uint16_t idx = __bfloat16_as_ushort(x);
    return __ushort_as_bfloat16(__ldg(lut + idx));
}

// bf16_gelu_lut_f32 converts FP32 -> BF16 (RNE), looks up GELU in the 128 KiB LUT,
// and widens the BF16 result back to FP32.
static __device__ __forceinline__ float
bf16_gelu_lut_f32(float x, const uint16_t *__restrict__ lut) {
    const __nv_bfloat16 bx = __float2bfloat16_rn(x);
    return __bfloat162float(bf16_gelu_lut_eval(bx, lut));
}

// bf16_gelu_packed_lut_eval unpacks (BF16 GELU in low 16 bits, FP32 dGELU in high 32 bits)
// from the 512 KiB packed int64 LUT in a single 64-bit load.
static __device__ __forceinline__ void
bf16_gelu_packed_lut_eval(__nv_bfloat16 x,
                          const int64_t *__restrict__ packed_lut,
                          __nv_bfloat16 *out_y,
                          float *out_dy) {
    const uint16_t idx = __bfloat16_as_ushort(x);
    const uint64_t packed = static_cast<uint64_t>(__ldg(packed_lut + idx));
    const uint16_t y_bits = static_cast<uint16_t>(packed & 0xFFFFull);
    const uint32_t dy_bits = static_cast<uint32_t>(packed >> 32);
    *out_y = __ushort_as_bfloat16(y_bits);
    *out_dy = __uint_as_float(dy_bits);
}

// bf16_gelu_lut_gated_epilogue computes GELU(gate) * up in BF16 using the 128 KiB LUT.
static __device__ __forceinline__ __nv_bfloat16
bf16_gelu_lut_gated_epilogue(__nv_bfloat16 gate,
                             __nv_bfloat16 up,
                             const uint16_t *__restrict__ lut) {
    const float g = __bfloat162float(bf16_gelu_lut_eval(gate, lut));
    const float u = __bfloat162float(up);
    return __float2bfloat16_rn(g * u);
}

// bf16_gelu_lut_gated_epilogue_f32 computes GELU_bf16_lut(gate) * up for FP32 accumulators.
static __device__ __forceinline__ float
bf16_gelu_lut_gated_epilogue_f32(float gate,
                                 float up,
                                 const uint16_t *__restrict__ lut) {
    return bf16_gelu_lut_f32(gate, lut) * up;
}

// k_bf16_gelu_lut_gated_epilogue applies out[i] = GELU_lut(gate[i]) * up[i] over n BF16 elements.
static __global__ void
k_bf16_gelu_lut_gated_epilogue(const __nv_bfloat16 *__restrict__ gate,
                               const __nv_bfloat16 *__restrict__ up,
                               __nv_bfloat16 *__restrict__ out,
                               const uint16_t *__restrict__ lut,
                               int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = bf16_gelu_lut_gated_epilogue(gate[i], up[i], lut);
    }
}

#endif
