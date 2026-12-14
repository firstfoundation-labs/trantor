#ifndef TRANTOR_CUDA_INKLING2_PREFILL_DENSE_H
#define TRANTOR_CUDA_INKLING2_PREFILL_DENSE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// fcuda_ink2p_dense_mmq runs the int8 tensor-core GEMM (kind 8=Q8_0, 4=Q4_K, 5=Q5_K, 6=Q6_K, 14=IQ4_XS, 15=IQ2_XXS).
int fcuda_ink2p_dense_mmq(const void *W, const float *S, const float *X, float *Y, int out, int in, int T, int kind);
/* fcuda_ink2p_dense_mmq_q8_cached runs Q8_0 k_ink2d_mmq with caller-owned (qx, xs) scratch
 * so multiple projections over the same activation slice share one quantization pass. */
int fcuda_ink2p_dense_mmq_q8_cached(const void *W, const float *S, const float *X,
    int8_t *qx, void *xs, float *Y, int out, int in, int T, int quantize);
int fcuda_ink2p_gemm_f32_v2(const float *W, const float *X, float *Y, int rows, int cols, int T);

#ifdef __cplusplus
}
#endif
#endif
