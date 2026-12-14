#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void trantor_attn_pre_fused_f16(
    uint64_t x,
    uint64_t w_norm,
    uint64_t w_qkv,
    uint64_t q_out,
    uint64_t k_out,
    uint64_t v_out,
    uint64_t scratch,
    uint32_t dims_flags) {
    const __half* in_ptr = reinterpret_cast<const __half*>(static_cast<uintptr_t>(x));
    const __half* norm_ptr = reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_norm));
    const __half* qkv_ptr = reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_qkv));
    __half* q_ptr = reinterpret_cast<__half*>(static_cast<uintptr_t>(q_out));
    __half* k_ptr = reinterpret_cast<__half*>(static_cast<uintptr_t>(k_out));
    __half* v_ptr = reinterpret_cast<__half*>(static_cast<uintptr_t>(v_out));
    float* scratch_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(scratch));

    const uint32_t hidden = dims_flags & 0xFFFFu;
    const uint32_t kv_dim = (dims_flags >> 16) & 0xFFFFu;
    if (hidden == 0 || in_ptr == nullptr || norm_ptr == nullptr || qkv_ptr == nullptr || q_ptr == nullptr) {
        return;
    }

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const __half* row_x = in_ptr + static_cast<size_t>(row) * hidden;

    float partial_sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float val = __half2float(row_x[i]);
        partial_sq += val * val;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial_sq += __shfl_down_sync(0xFFFFFFFFu, partial_sq, offset);
    }

    __shared__ float warp_sums[32];
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (lane == 0) {
        warp_sums[warp] = partial_sq;
    }
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        const uint32_t num_warps = (blockDim.x + 31u) >> 5;
        float total_sq = 0.0f;
        for (uint32_t w = 0; w < num_warps; ++w) {
            total_sq += warp_sums[w];
        }
        inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + 1e-6f);
        if (scratch_ptr != nullptr) {
            scratch_ptr[row] = inv_rms;
        }
    }
    __syncthreads();

    const uint32_t out_dim = hidden + 2u * kv_dim;
    for (uint32_t o = tid; o < out_dim; o += blockDim.x) {
        const __half* w_row = qkv_ptr + static_cast<size_t>(o) * hidden;
        float acc = 0.0f;
        for (uint32_t i = 0; i < hidden; ++i) {
            float xn = __half2float(row_x[i]) * inv_rms * __half2float(norm_ptr[i]);
            acc += xn * __half2float(w_row[i]);
        }
        if (o < hidden) {
            q_ptr[static_cast<size_t>(row) * hidden + o] = __float2half(acc);
        } else if (o < hidden + kv_dim) {
            if (k_ptr != nullptr) {
                k_ptr[static_cast<size_t>(row) * kv_dim + (o - hidden)] = __float2half(acc);
            }
        } else if (v_ptr != nullptr) {
            v_ptr[static_cast<size_t>(row) * kv_dim + (o - hidden - kv_dim)] = __float2half(acc);
        }
    }
}
