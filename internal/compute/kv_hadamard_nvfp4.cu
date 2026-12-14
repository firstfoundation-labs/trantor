// CUDA twin of internal/kvmmu FWHTNVFP4RoundTrip (encode half) and ApplyRoPEDeltaShift; offline nvcc only, no host launches.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#define KVH_FWHT_BLOCK 32
#define KVH_NVFP4_GROUP 16

struct __attribute__((packed)) KvhNVFP4Block16 {
    __nv_bfloat16 scale;
    uint8_t nibbles[8];
};

__device__ __forceinline__ uint8_t kvh_quantize_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 0x08u : 0x00u;
    float ax = fabsf(x);
    uint8_t code;
    if (ax <= 0.25f) code = 0;
    else if (ax <= 0.75f) code = 1;
    else if (ax <= 1.25f) code = 2;
    else if (ax <= 1.75f) code = 3;
    else if (ax <= 2.50f) code = 4;
    else if (ax <= 3.50f) code = 5;
    else if (ax <= 5.00f) code = 6;
    else code = 7;
    return sign | code;
}

__device__ __forceinline__ float kvh_warp_fwht32(float v, int lane) {
#pragma unroll
    for (int stride = 1; stride < KVH_FWHT_BLOCK; stride <<= 1) {
        float partner = __shfl_xor_sync(0xffffffffu, v, stride);
        v = ((lane & stride) == 0) ? (v + partner) : (partner - v);
    }
    return v * 0.17677669529663689f;
}

extern "C" __global__ void k_kv_compress_fwht_nvfp4(
    KvhNVFP4Block16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in,
    const float* __restrict__ ch_mean,
    int num_vecs,
    int head_dim
) {
    const int tiles_per_vec = head_dim / KVH_FWHT_BLOCK;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (tiles_per_vec <= 0 || tile >= num_vecs * tiles_per_vec) return;

    float val = __bfloat162float(in[size_t(tile) * KVH_FWHT_BLOCK + lane]);
    if (ch_mean != nullptr) {
        val -= ch_mean[(tile % tiles_per_vec) * KVH_FWHT_BLOCK + lane];
    }
    float rot = kvh_warp_fwht32(val, lane);

    float amax = fabsf(rot);
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    float scale = amax / 6.0f;
    float inv = (scale > 1e-30f) ? (1.0f / scale) : 0.0f;
    uint8_t nib = kvh_quantize_e2m1(rot * inv);
    uint8_t odd = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, nib, 1));

    KvhNVFP4Block16* dst = out + size_t(tile) * 2;
    const int half_id = lane / KVH_NVFP4_GROUP;
    const int half_lane = lane % KVH_NVFP4_GROUP;
    if (half_lane == 0) {
        dst[half_id].scale = __float2bfloat16(scale);
    }
    if ((half_lane & 1) == 0) {
        dst[half_id].nibbles[half_lane >> 1] = static_cast<uint8_t>((odd << 4) | (nib & 0x0Fu));
    }
}

extern "C" __global__ void k_kv_rope_delta_shift_bf16(
    __nv_bfloat16* __restrict__ keys,
    const float* __restrict__ cos_sin,
    int rows,
    int head_dim
) {
    const int half = head_dim / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (half <= 0 || idx >= rows * half) return;

    const int pair = idx % half;
    __nv_bfloat16* k = keys + size_t(idx / half) * head_dim;
    const float c = cos_sin[2 * pair];
    const float s = cos_sin[2 * pair + 1];
    const float k0 = __bfloat162float(k[pair]);
    const float k1 = __bfloat162float(k[pair + half]);
    k[pair] = __float2bfloat16(k0 * c - k1 * s);
    k[pair + half] = __float2bfloat16(k0 * s + k1 * c);
}
