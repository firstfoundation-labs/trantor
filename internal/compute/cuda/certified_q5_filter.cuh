// Compiler-only exact-candidate diagnostic. Include after inkling2_verify_rows.cuh.
namespace trantor_cert_q5 {
constexpr int hidden = 2304;
constexpr int stride = 201024;
constexpr int active_vocab = 200058;
constexpr int threads = 256;
constexpr float gamma = 1.5260e-5f;

struct norms {
    float a, b, c, d, e;
};

__device__ __forceinline__ float rounded_norm(double square) {
    return __double2float_ru(sqrt(square * (1.0 + 2.0e-12)));
}

__device__ __forceinline__ double warp_sum(double v) {
    for (int dx = 16; dx; dx >>= 1) v += __shfl_down_sync(0xffffffffu, v, dx);
    return v;
}

__global__ void weight_norms(const unsigned char *weight, norms *out) {
    const int row = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= stride) return;
    double ref = 0, donor = 0, drift = 0, code = 0, minsq = 0;
    const unsigned char *packed = weight + (size_t)row * (hidden / 256) * 176;
    for (int sb = 0; sb < hidden / 256; ++sb) {
        const unsigned char *b = packed + sb * 176;
        const float d = __half2float(*(const __half *)b);
        const float m = __half2float(*(const __half *)(b + 2));
        for (int g = 0; g < 8; ++g) {
            unsigned char sc, mn;
            getScaleMinK4_dev(g, b + 4, &sc, &mn);
            const float dd = d * sc, mm = m * mn;
            const double dh = __half2float(__float2half_rn(dd)), mh = __half2float(__float2half_rn(mm));
            const unsigned char pair = b[48 + (g / 2) * 32 + lane];
            const int q = ((pair >> (4 * (g % 2))) & 15) + (((b[16 + lane] >> g) & 1) << 4);
            const double exact = (double)dd * q - mm;
            const double dcode = dh * q;
            const double approximate = dcode - mh;
            const double delta = approximate - exact;
            ref += exact * exact;
            donor += approximate * approximate;
            drift += delta * delta;
            code += dcode * dcode;
            if (lane == 0) minsq += mh * mh;
        }
    }
    ref = warp_sum(ref);
    donor = warp_sum(donor);
    drift = warp_sum(drift);
    code = warp_sum(code);
    if (lane == 0) out[row] = {rounded_norm(ref), rounded_norm(donor), rounded_norm(drift), rounded_norm(code), rounded_norm(minsq)};
}

// One warp per query. Lay out the five accumulators as x, xhat, residual,
// the original-input half sums, and the reconstructed-sum residual.
__global__ void input_norms(const float *x, const unsigned char *ds4, norms *out, int rows) {
    const int row = blockIdx.x, lane = threadIdx.x;
    double ref = 0, approx = 0, err = 0, sumsq = 0, diffsq = 0;
    for (int g = lane; g < hidden / 32; g += 32) {
        const unsigned char *block = ds4 + (size_t)(g / 4 * rows + row) * 144;
        const float2 meta = __half22float2(((const half2 *)block)[g % 4]);
        const signed char *q = (const signed char *)(block + 16 + (g % 4) * 32);
        double sum = 0;
        for (int k = 0; k < 32; ++k) {
            const double a = x[(size_t)row * hidden + g * 32 + k];
            const double b = (double)meta.x * q[k];
            const double d = a - b;
            sum += b;
            ref += a * a;
            approx += b * b;
            err += d * d;
        }
        sumsq += (double)meta.y * meta.y;
        const double delta = sum - (double)meta.y;
        diffsq += delta * delta;
    }
    ref = warp_sum(ref);
    approx = warp_sum(approx);
    err = warp_sum(err);
    sumsq = warp_sum(sumsq);
    diffsq = warp_sum(diffsq);
    if (lane == 0) out[row] = {rounded_norm(ref), rounded_norm(approx), rounded_norm(err), rounded_norm(sumsq), rounded_norm(diffsq)};
}

__device__ __forceinline__ float bound(norms w, norms x) {
    const float data = __fadd_ru(__fadd_ru(__fmul_ru(w.b, x.c), __fmul_ru(w.c, x.a)), __fmul_ru(w.e, x.e));
    const float arithmetic = __fadd_ru(__fadd_ru(__fmul_ru(w.d, x.b), __fmul_ru(w.e, x.d)), __fmul_ru(w.a, x.a));
    return __fadd_ru(__fadd_ru(data, __fmul_ru(gamma, arithmetic)), 1.0e-9f);
}

__device__ __forceinline__ unsigned int float_key(float v) {
    const unsigned int u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : u ^ 0x80000000u;
}

__device__ __forceinline__ float from_key(unsigned int key) {
    return __uint_as_float((key & 0x80000000u) ? key ^ 0x80000000u : ~key);
}

__device__ __forceinline__ float soft_envelope(float v, float cap, bool upper) {
    // Cover the difference between libdevice tanh at this point and at
    // any smaller/larger argument of the monotone mathematical function.
    constexpr double margin = 0x1p-49;
    const double center = tanh((double)__fdiv_rn(v, cap));
    const double edge = upper ? __dadd_ru(center, margin) : __dadd_rd(center, -margin);
    return __fmul_rn(cap, __double2float_rn(edge));
}

__global__ void lower_bound(const float *scores, const norms *w, const norms *x, unsigned int *best,
                            int *counts, int capacity) {
    const int row = blockIdx.y;
    unsigned int key = 0;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < active_vocab; id += gridDim.x * blockDim.x) {
        const float a = scores[(size_t)row * stride + id];
        const float e = bound(w[id], x[row]);
        const float lower = __fsub_rd(a, e);
        if (!isfinite(lower)) atomicMax(counts + row, capacity + 1);
        else key = max(key, float_key(lower));
    }
    for (int dx = 16; dx; dx >>= 1) key = max(key, __shfl_down_sync(0xffffffffu, key, dx));
    __shared__ unsigned int peaks[threads / 32];
    if (!(threadIdx.x & 31)) peaks[threadIdx.x / 32] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < threads / 32; ++i) key = max(key, peaks[i]);
        if (key) atomicMax(best + row, key);
    }
}

__global__ void cutoff(const unsigned int *best, unsigned int *cut, const int *counts,
                       int rows, int capacity, float cap) {
    const int row = threadIdx.x;
    if (row >= rows) return;
    const unsigned int high = best[row];
    if (!high || counts[row] > capacity) {
        cut[row] = 0;
        return;
    }
    const float down = __uint_as_float(0xff800000u);
    if (cap == 0) {
        cut[row] = float_key(nextafterf(from_key(high), down));
        return;
    }
    // Keep exact transformed ties. The additional ULP avoids exclusion by
    // the numerical boundary of the softcap calculation.
    const float target = soft_envelope(from_key(high), cap, false);
    const unsigned int finite_min = float_key(-3.402823466e+38F);
    unsigned int left = finite_min, right = high;
    while (left < right) {
        const unsigned int mid = left + (right - left) / 2;
        if (soft_envelope(from_key(mid), cap, true) >= target) right = mid;
        else left = mid + 1;
    }
    // Validate the actual exclusion endpoint. The search need not be monotone.
    cut[row] = left > finite_min && soft_envelope(from_key(left-1), cap, true) < target ? left : finite_min;
}

__global__ void shortlist(const float *scores, const norms *w, const norms *x,
                          const unsigned int *cut, int *ids, int *counts, int capacity) {
    const int row = blockIdx.y;
    const unsigned int threshold = cut[row];
    if (!threshold) return;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < active_vocab; id += gridDim.x * blockDim.x) {
        const float upper = __fadd_ru(scores[(size_t)row * stride + id], bound(w[id], x[row]));
        if (!isfinite(upper)) {
            atomicMax(counts + row, capacity + 1);
        } else if (float_key(upper) >= threshold) {
            const int at = atomicAdd(counts + row, 1);
            if (at < capacity) ids[(size_t)row * capacity + at] = id;
        }
    }
}
} // namespace trantor_cert_q5

extern "C" int fcuda_certified_q5_weight_norms(const unsigned char *w, float *out) {
    using namespace trantor_cert_q5;
    if (!w || !out) return -1;
    FCUDA_TS("k_ink2_cert_q5_weight_norms", (stride+7)/8,
        weight_norms<<<(stride+7)/8, threads, 0, g_stream>>>(w, (norms *)out));
    return (int)cudaGetLastError();
}

extern "C" int fcuda_certified_q5_filter(const float *x, const void *ds4, const float *approx, const float *w,
        float *xn, unsigned int *best, unsigned int *cut, int *ids, int *counts, int rows, int capacity, float cap) {
    using namespace trantor_cert_q5;
    if (!x || !ds4 || !approx || !w || !xn || !best || !cut || !ids || !counts ||
        rows < 8 || rows > 56 || capacity < 1 || capacity > 256 || !isfinite(cap) || cap < 0) return -1;
    cudaError_t err = cudaSuccess;
    FCUDA_TS("fill", dim3(0, 0), err = cudaMemsetAsync(best, 0, rows * sizeof(*best), g_stream));
    if (err == cudaSuccess)
        FCUDA_TS("fill", dim3(0, 0), err = cudaMemsetAsync(counts, 0, rows * sizeof(*counts), g_stream));
    if (err != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_input_norms", rows,
        input_norms<<<rows, 32, 0, g_stream>>>(x, (const unsigned char *)ds4, (norms *)xn, rows));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    constexpr int scan_tile = 8 * threads;
    const dim3 grid((active_vocab + scan_tile - 1) / scan_tile, rows, 1);
    FCUDA_TS("k_ink2_cert_q5_lower_bound", grid,
        lower_bound<<<grid, threads, 0, g_stream>>>(approx, (const norms *)w, (const norms *)xn, best, counts, capacity));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_cutoff", 1,
        cutoff<<<1, 64, 0, g_stream>>>(best, cut, counts, rows, capacity, cap));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_shortlist", grid,
        shortlist<<<grid, threads, 0, g_stream>>>(approx, (const norms *)w, (norms *)xn, cut, ids, counts, capacity));
    return (int)cudaGetLastError();
}

// Draft-only hybrid 32K vocab shortlist (24K static + 8K dynamic) with
// 1/4-dim activation-guided 4-bit first-pass and top-256 exact BF16 rescore.
// Main model unembed precision and full 200,058 vocab remain unchanged.
namespace trantor_draft_shortlist {
constexpr int full_vocab = trantor_cert_q5::active_vocab;
constexpr int static_slots = 24576;
constexpr int dynamic_slots = 8192;
constexpr int max_shortlist = static_slots + dynamic_slots;
constexpr int rescore_topk = 256;
constexpr int q4_group_size = 32;
constexpr int threads = 256;

__device__ __forceinline__ float bf16_bits_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ float dequant_q4_elem(const unsigned char *row_q4, const float *row_scales, int col) {
    const unsigned char packed = row_q4[col >> 1];
    const int nib = (int)((packed >> ((col & 1) << 2)) & 0x0Fu) - 8;
    return (float)nib * row_scales[col >> 5];
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int dx = 16; dx; dx >>= 1) v += __shfl_down_sync(0xffffffffu, v, dx);
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    for (int dx = 16; dx; dx >>= 1) v += __shfl_down_sync(0xffffffffu, v, dx);
    return v;
}

__device__ __forceinline__ unsigned int mag_key(float v) {
    return isfinite(v) ? __float_as_uint(fabsf(v)) : 0x7f7fffffu;
}

__device__ __forceinline__ unsigned int score_key(float v) {
    return isfinite(v) ? trantor_cert_q5::float_key(v) : 0u;
}

__global__ void select_top_quarter_channels(const float *x, int hidden, int active_k,
                                            int *active_idx, float *active_val) {
    __shared__ int warp_counts[threads / 32];
    __shared__ int total_ge;
    __shared__ int write_pos;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    unsigned long long lo = 0ull, hi = 0x7f7fffffull;
    while (lo < hi) {
        const unsigned int mid = (unsigned int)((lo + hi + 1ull) >> 1);
        int local = 0;
        for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
            if (mag_key(x[c]) >= mid) ++local;
        }
        local = warp_sum_i32(local);
        if (lane == 0) warp_counts[warp] = local;
        __syncthreads();
        if (threadIdx.x == 0) {
            int sum = 0;
            for (int w = 0; w < threads / 32; ++w) sum += warp_counts[w];
            total_ge = sum;
        }
        __syncthreads();
        if (total_ge >= active_k) lo = mid;
        else hi = mid - 1ull;
    }
    const unsigned int thresh = (unsigned int)lo;
    if (threadIdx.x == 0) write_pos = 0;
    __syncthreads();

    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        if (mag_key(x[c]) > thresh) {
            const int pos = atomicAdd(&write_pos, 1);
            if (pos < active_k) {
                active_idx[pos] = c;
                active_val[pos] = x[c];
            }
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        if (mag_key(x[c]) == thresh) {
            const int pos = atomicAdd(&write_pos, 1);
            if (pos < active_k) {
                active_idx[pos] = c;
                active_val[pos] = x[c];
            }
        }
    }
}

__global__ void first_pass_q4_shortlist(const unsigned char *w_q4, const float *w_scales,
                                        const int *shortlist_ids, int shortlist_len,
                                        const int *active_idx, const float *active_val, int active_k,
                                        int vocab, int hidden, float *shortlist_scores) {
    const int s = blockIdx.x * (threads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (s >= shortlist_len) return;
    const int tok = shortlist_ids[s];
    if (tok < 0 || tok >= vocab) {
        if (lane == 0) shortlist_scores[s] = -3.402823466e+38F;
        return;
    }
    const int row_q4_bytes = (hidden + 1) >> 1;
    const int num_groups = (hidden + q4_group_size - 1) / q4_group_size;
    const unsigned char *row_q4 = w_q4 + (size_t)tok * row_q4_bytes;
    const float *row_scales = w_scales + (size_t)tok * num_groups;
    float acc = 0.0f;
    for (int i = lane; i < active_k; i += 32) {
        const int c = active_idx[i];
        acc += dequant_q4_elem(row_q4, row_scales, c) * active_val[i];
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) shortlist_scores[s] = acc;
}

__global__ void select_top256_candidates(const int *shortlist_ids, const float *shortlist_scores,
                                         int shortlist_len, int top_k,
                                         int *cand_ids, int *cand_count) {
    if (shortlist_len <= top_k) {
        for (int s = threadIdx.x; s < shortlist_len; s += blockDim.x) {
            cand_ids[s] = shortlist_ids[s];
        }
        if (threadIdx.x == 0) *cand_count = shortlist_len;
        return;
    }
    __shared__ int warp_counts[threads / 32];
    __shared__ int total_ge;
    __shared__ int write_pos;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    unsigned long long lo = 0ull, hi = 0xffffffffull;
    while (lo < hi) {
        const unsigned int mid = (unsigned int)((lo + hi + 1ull) >> 1);
        int local = 0;
        for (int s = threadIdx.x; s < shortlist_len; s += blockDim.x) {
            if (score_key(shortlist_scores[s]) >= mid) ++local;
        }
        local = warp_sum_i32(local);
        if (lane == 0) warp_counts[warp] = local;
        __syncthreads();
        if (threadIdx.x == 0) {
            int sum = 0;
            for (int w = 0; w < threads / 32; ++w) sum += warp_counts[w];
            total_ge = sum;
        }
        __syncthreads();
        if (total_ge >= top_k) lo = mid;
        else hi = mid - 1ull;
    }
    const unsigned int thresh = (unsigned int)lo;
    if (threadIdx.x == 0) write_pos = 0;
    __syncthreads();

    for (int s = threadIdx.x; s < shortlist_len; s += blockDim.x) {
        if (score_key(shortlist_scores[s]) > thresh) {
            const int pos = atomicAdd(&write_pos, 1);
            if (pos < top_k) cand_ids[pos] = shortlist_ids[s];
        }
    }
    __syncthreads();
    for (int s = threadIdx.x; s < shortlist_len; s += blockDim.x) {
        if (score_key(shortlist_scores[s]) == thresh) {
            const int pos = atomicAdd(&write_pos, 1);
            if (pos < top_k) cand_ids[pos] = shortlist_ids[s];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *cand_count = top_k;
}

__global__ void rescore_bf16_candidates(const unsigned short *w_bf16, const float *x,
                                        const int *cand_ids, const int *cand_count,
                                        int vocab, int hidden, float *cand_scores) {
    const int idx = blockIdx.x * (threads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int n = *cand_count;
    if (idx >= n) return;
    const int tok = cand_ids[idx];
    if (tok < 0 || tok >= vocab) {
        if (lane == 0) cand_scores[idx] = -3.402823466e+38F;
        return;
    }
    const unsigned short *row_bf16 = w_bf16 + (size_t)tok * hidden;
    float acc = 0.0f;
    for (int c = lane; c < hidden; c += 32) {
        acc += bf16_bits_to_f32(row_bf16[c]) * x[c];
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) cand_scores[idx] = acc;
}
} // namespace trantor_draft_shortlist

extern "C" int fcuda_draft_shortlist_score(
        const float *x, const unsigned char *w_q4, const float *w_scales, const unsigned short *w_bf16,
        const int *shortlist_ids, int shortlist_len, int vocab, int hidden, int active_k, int top_k,
        int *active_idx, float *active_val, float *shortlist_scores,
        int *cand_ids, int *cand_count, float *cand_scores) {
    using namespace trantor_draft_shortlist;
    if (!x || !w_q4 || !w_scales || !w_bf16 || !shortlist_ids || !active_idx || !active_val ||
        !shortlist_scores || !cand_ids || !cand_count || !cand_scores) return -1;
    if (vocab <= 0 || hidden <= 0 || shortlist_len <= 0 || shortlist_len > max_shortlist ||
        active_k <= 0 || active_k > hidden || top_k <= 0 || top_k > rescore_topk) return -1;
    cudaError_t err = cudaSuccess;
    FCUDA_TS("k_ink2_draft_top_quarter_channels", 1,
        select_top_quarter_channels<<<1, threads, 0, g_stream>>>(x, hidden, active_k, active_idx, active_val));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    const int fp_blocks = (shortlist_len + (threads / 32) - 1) / (threads / 32);
    FCUDA_TS("k_ink2_draft_q4_first_pass", fp_blocks,
        first_pass_q4_shortlist<<<fp_blocks, threads, 0, g_stream>>>(
            w_q4, w_scales, shortlist_ids, shortlist_len, active_idx, active_val, active_k,
            vocab, hidden, shortlist_scores));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_draft_select_top256", 1,
        select_top256_candidates<<<1, threads, 0, g_stream>>>(
            shortlist_ids, shortlist_scores, shortlist_len, top_k, cand_ids, cand_count));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    const int rs_blocks = (top_k + (threads / 32) - 1) / (threads / 32);
    FCUDA_TS("k_ink2_draft_bf16_rescore", rs_blocks,
        rescore_bf16_candidates<<<rs_blocks, threads, 0, g_stream>>>(
            w_bf16, x, cand_ids, cand_count, vocab, hidden, cand_scores));
    return (int)cudaGetLastError();
}
