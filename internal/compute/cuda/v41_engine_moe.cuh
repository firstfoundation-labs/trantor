// SPDX-License-Identifier: Apache-2.0
#ifndef TRANTOR_V41_ENGINE_MOE_CUH
#define TRANTOR_V41_ENGINE_MOE_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#if defined(__linux__)
#include <unistd.h>
#endif
#include "../hostiq/hostiq.h"

#define V41M_MAX_TOPK 8
#define V41M_WARP_SIZE 32

__device__ static __forceinline__ float v41m_round_bf16(float x) {
	return __bfloat162float(__float2bfloat16(x));
}

__device__ static __forceinline__ float v41m_sigmoid(float x) {
	return 1.0f / (1.0f + expf(-x));
}

__device__ static __forceinline__ float v41m_load_weight(const trantor_v41_tensor_dev &t, int row, int col, int cols) {
	long long idx = (long long)row * cols + col;
	switch (t.dtype) {
		case TRANTOR_V41_DTYPE_F32:
			return ((const float *)t.data)[idx];
		case TRANTOR_V41_DTYPE_BF16:
			return __bfloat162float(((const __nv_bfloat16 *)t.data)[idx]);
		case TRANTOR_V41_DTYPE_FP8_E4M3: {
			float v = (float)(((const __nv_fp8_e4m3 *)t.data)[idx]);
			if (t.scale) {
				v *= ((const float *)t.scale)[row];
			}
			return v;
		}
		case TRANTOR_V41_DTYPE_Q8_0: {
			int blk = col >> 5;
			int off = col & 31;
			const uint8_t *base = (const uint8_t *)t.data + ((long long)row * (cols >> 5) + blk) * 34;
			float d = __half2float(*(const __half *)base);
			int8_t q = ((const int8_t *)(base + 2))[off];
			return d * (float)q;
		}
		default:
			return ((const float *)t.data)[idx];
	}
}

__global__ void k_v41m_rmsnorm(
	const float *__restrict__ x,
	const trantor_v41_tensor_dev w,
	float *__restrict__ y,
	int rows,
	int n,
	float eps,
	int round_bf16) {
	int r = blockIdx.x;
	if (r >= rows) return;
	const float *xr = x + (long long)r * n;
	float *yr = y + (long long)r * n;
	__shared__ float red[256];
	float local = 0.0f;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		float v = round_bf16 ? v41m_round_bf16(xr[i]) : xr[i];
		local += v * v;
	}
	red[threadIdx.x] = local;
	__syncthreads();
	for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
		if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
		__syncthreads();
	}
	float inv = rsqrtf(red[0] / (float)n + eps);
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		float v = round_bf16 ? v41m_round_bf16(xr[i]) : xr[i];
		float wi = v41m_load_weight(w, 0, i, n);
		float out = v * inv * wi;
		yr[i] = round_bf16 ? v41m_round_bf16(out) : out;
	}
}

__global__ void k_v41m_linear(
	const float *__restrict__ x,
	const trantor_v41_tensor_dev w,
	float *__restrict__ y,
	int rows,
	int out_dim,
	int in_dim,
	float scale) {
	int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
	int lane = threadIdx.x & 31;
	int r = warp_id / out_dim;
	int o = warp_id % out_dim;
	if (r >= rows) return;
	const float *xr = x + (long long)r * in_dim;
	float acc = 0.0f;
	for (int c = lane; c < in_dim; c += 32) {
		acc += xr[c] * v41m_load_weight(w, o, c, in_dim);
	}
	for (int off = 16; off > 0; off >>= 1) {
		acc += __shfl_xor_sync(0xffffffffu, acc, off);
	}
	if (lane == 0) {
		y[(long long)r * out_dim + o] = acc * scale;
	}
}

static void v41m_launch_linear(
	cudaStream_t st,
	const float *d_x,
	const trantor_v41_tensor_dev &w,
	float *d_y,
	int rows,
	int out_dim,
	int in_dim,
	float scale) {
	if (!w.data || rows <= 0 || out_dim <= 0 || in_dim <= 0) return;
	if (w.dtype == TRANTOR_V41_DTYPE_MXFP4 && w.scale) {
		v41e_launch_linear_t(st, d_x, w, d_y, rows, out_dim, in_dim, w.dtype, scale);
		return;
	}
	if ((w.dtype == TRANTOR_V41_DTYPE_BF16 || w.dtype == TRANTOR_V41_DTYPE_F32) && !w.scale) {
		v41e_launch_linear(st, d_x, w.data, d_y, rows, out_dim, in_dim, w.dtype, scale);
		return;
	}
	int total_warps = rows * out_dim;
	int warps_per_blk = 8;
	int blocks = (total_warps + warps_per_blk - 1) / warps_per_blk;
	k_v41m_linear<<<blocks, warps_per_blk * 32, 0, st>>>(d_x, w, d_y, rows, out_dim, in_dim, scale);
}

__global__ void k_v41m_swiglu_mul(
	const float *__restrict__ gate,
	const float *__restrict__ up,
	float *__restrict__ out,
	long long n,
	float swiglu_limit) {
	long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	float g = gate[i];
	float u = up[i];
	if (swiglu_limit > 0.0f) {
		if (g > swiglu_limit) g = swiglu_limit;
		if (u > swiglu_limit) u = swiglu_limit;
		if (u < -swiglu_limit) u = -swiglu_limit;
	}
	float silu = g / (1.0f + expf(-g));
	out[i] = silu * u;
}

__global__ void k_v41m_add_vec(float *__restrict__ dst, const float *__restrict__ src, long long n) {
	long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) dst[i] += src[i];
}

__global__ void k_v41m_mhc_flat_proj(
	const float *__restrict__ s0,
	const float *__restrict__ s1,
	const float *__restrict__ s2,
	const float *__restrict__ s3,
	const trantor_v41_tensor_dev w_mix,
	float *__restrict__ out_mixes,
	int num_tokens,
	int hidden_size,
	int transposed,
	float eps) {
	int t = blockIdx.x;
	if (t >= num_tokens) return;
	const int flat_width = 4 * hidden_size;
	const float *streams[4] = {
		s0 + (long long)t * hidden_size,
		s1 + (long long)t * hidden_size,
		s2 + (long long)t * hidden_size,
		s3 + (long long)t * hidden_size,
	};
	__shared__ float red[256];
	float ss = 0.0f;
	for (int i = threadIdx.x; i < flat_width; i += blockDim.x) {
		int st = i / hidden_size;
		int d = i - st * hidden_size;
		float v = streams[st][d];
		ss += v * v;
	}
	red[threadIdx.x] = ss;
	__syncthreads();
	for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
		if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
		__syncthreads();
	}
	float inv_rms = rsqrtf(red[0] / (float)flat_width + eps);
	if (!transposed && w_mix.dtype == 1 && (hidden_size & 7) == 0 &&
	    ((((uintptr_t)w_mix.data) & 15) == 0)) {
		const int n_vec8 = hidden_size >> 3;
		const int warp_id = threadIdx.x >> 5;
		const int lane = threadIdx.x & 31;
		for (int m = warp_id; m < 24; m += 8) {
			const uint4 *wrow = (const uint4 *)((const uint16_t *)w_mix.data + (long long)m * flat_width);
			float acc = 0.0f;
			for (int st_idx = 0; st_idx < 4; ++st_idx) {
				const float4 *xv = (const float4 *)streams[st_idx];
				const uint4 *wv = wrow + (long long)st_idx * n_vec8;
				for (int c = lane; c < n_vec8; c += 32) {
					uint4 wp = wv[c];
					float4 x0 = xv[2 * c];
					float4 x1 = xv[2 * c + 1];
					acc += x0.x * __uint_as_float((wp.x & 0xffffu) << 16);
					acc += x0.y * __uint_as_float(wp.x & 0xffff0000u);
					acc += x0.z * __uint_as_float((wp.y & 0xffffu) << 16);
					acc += x0.w * __uint_as_float(wp.y & 0xffff0000u);
					acc += x1.x * __uint_as_float((wp.z & 0xffffu) << 16);
					acc += x1.y * __uint_as_float(wp.z & 0xffff0000u);
					acc += x1.z * __uint_as_float((wp.w & 0xffffu) << 16);
					acc += x1.w * __uint_as_float(wp.w & 0xffff0000u);
				}
			}
			for (int off = 16; off > 0; off >>= 1) {
				acc += __shfl_down_sync(0xffffffffu, acc, off);
			}
			if (lane == 0) {
				out_mixes[(long long)t * 24 + m] = acc * inv_rms;
			}
		}
		return;
	}
	for (int m = 0; m < 24; ++m) {
		float local = 0.0f;
		for (int i = threadIdx.x; i < flat_width; i += blockDim.x) {
			int st = i / hidden_size;
			int d = i - st * hidden_size;
			float v = streams[st][d] * inv_rms;
			float w = transposed
				? v41m_load_weight(w_mix, i, m, 24)
				: v41m_load_weight(w_mix, m, i, flat_width);
			local += v * w;
		}
		red[threadIdx.x] = local;
		__syncthreads();
		for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
			if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
			__syncthreads();
		}
		if (threadIdx.x == 0) {
			out_mixes[(long long)t * 24 + m] = red[0];
		}
		__syncthreads();
	}
}

__global__ void k_v41m_mhc_split_sinkhorn(
	const float *__restrict__ mixes,
	const float *__restrict__ scale,
	const float *__restrict__ base,
	float *__restrict__ out_pre,
	float *__restrict__ out_post,
	float *__restrict__ out_comb,
	int num_tokens,
	int iters,
	float eps) {
	int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= num_tokens) return;
	const float *m = mixes + (long long)t * 24;
	float s0 = scale ? scale[0] : 1.0f;
	float s1 = scale ? scale[1] : 1.0f;
	float s2 = scale ? scale[2] : 1.0f;
	for (int i = 0; i < 4; ++i) {
		float b = base ? base[i] : 0.0f;
		out_pre[t * 4 + i] = v41m_sigmoid(m[i] * s0 + b) + eps;
	}
	for (int i = 0; i < 4; ++i) {
		float b = base ? base[4 + i] : 0.0f;
		out_post[t * 4 + i] = 2.0f * v41m_sigmoid(m[4 + i] * s1 + b);
	}
	float mat[16];
	for (int i = 0; i < 16; ++i) {
		float b = base ? base[8 + i] : 0.0f;
		mat[i] = m[8 + i] * s2 + b;
	}
	for (int r = 0; r < 4; ++r) {
		int start = r * 4;
		float mv = mat[start];
		for (int c = 1; c < 4; ++c) mv = fmaxf(mv, mat[start + c]);
		float sum = 0.0f;
		for (int c = 0; c < 4; ++c) {
			mat[start + c] = expf(mat[start + c] - mv);
			sum += mat[start + c];
		}
		for (int c = 0; c < 4; ++c) {
			mat[start + c] = mat[start + c] / sum + eps;
		}
	}
	for (int c = 0; c < 4; ++c) {
		float csum = mat[c] + mat[4 + c] + mat[8 + c] + mat[12 + c] + eps;
		float inv = 1.0f / csum;
		for (int r = 0; r < 4; ++r) mat[r * 4 + c] *= inv;
	}
	for (int it = 1; it < iters; ++it) {
		for (int r = 0; r < 4; ++r) {
			float rsum = mat[r * 4] + mat[r * 4 + 1] + mat[r * 4 + 2] + mat[r * 4 + 3] + eps;
			float inv = 1.0f / rsum;
			for (int c = 0; c < 4; ++c) mat[r * 4 + c] *= inv;
		}
		for (int c = 0; c < 4; ++c) {
			float csum = mat[c] + mat[4 + c] + mat[8 + c] + mat[12 + c] + eps;
			float inv = 1.0f / csum;
			for (int r = 0; r < 4; ++r) mat[r * 4 + c] *= inv;
		}
	}
	for (int i = 0; i < 16; ++i) {
		out_comb[t * 16 + i] = mat[i];
	}
}

__global__ void k_v41m_mhc_pre_collapse_norm(
	const float *__restrict__ s0,
	const float *__restrict__ s1,
	const float *__restrict__ s2,
	const float *__restrict__ s3,
	const float *__restrict__ pre_w,
	const trantor_v41_tensor_dev norm_w,
	float *__restrict__ out_norm,
	int num_tokens,
	int hidden_size,
	float eps) {
	int t = blockIdx.x;
	if (t >= num_tokens) return;
	long long base = (long long)t * hidden_size;
	const float *pw = pre_w + t * 4;
	__shared__ float red[256];
	float local = 0.0f;
	for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
		float v = pw[0] * s0[base + d] + pw[1] * s1[base + d] + pw[2] * s2[base + d] + pw[3] * s3[base + d];
		v = v41m_round_bf16(v);
		local += v * v;
	}
	red[threadIdx.x] = local;
	__syncthreads();
	for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
		if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
		__syncthreads();
	}
	float inv = rsqrtf(red[0] / (float)hidden_size + eps);
	for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
		float v = pw[0] * s0[base + d] + pw[1] * s1[base + d] + pw[2] * s2[base + d] + pw[3] * s3[base + d];
		v = v41m_round_bf16(v);
		float wi = norm_w.data ? v41m_load_weight(norm_w, 0, d, hidden_size) : 1.0f;
		out_norm[base + d] = v41m_round_bf16(v * inv * wi);
	}
}

__global__ void k_v41m_mhc_post_mix(
	float *__restrict__ s0,
	float *__restrict__ s1,
	float *__restrict__ s2,
	float *__restrict__ s3,
	const float *__restrict__ branch_out,
	const float *__restrict__ post_w,
	const float *__restrict__ comb_w,
	int num_tokens,
	int hidden_size) {
	long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	long long total = (long long)num_tokens * hidden_size;
	if (idx >= total) return;
	int t = (int)(idx / hidden_size);
	float v[4] = {s0[idx], s1[idx], s2[idx], s3[idx]};
	float b = branch_out[idx];
	const float *pw = post_w + t * 4;
	const float *cw = comb_w + t * 16;
	float out[4];
	for (int i = 0; i < 4; ++i) {
		float acc = cw[0 * 4 + i] * v[0] + cw[1 * 4 + i] * v[1] + cw[2 * 4 + i] * v[2] + cw[3 * 4 + i] * v[3];
		out[i] = v41m_round_bf16(acc + pw[i] * b);
	}
	s0[idx] = out[0];
	s1[idx] = out[1];
	s2[idx] = out[2];
	s3[idx] = out[3];
}

#ifndef V41RT_LANES
__device__ static __forceinline__ float v41m_router_score(float z) {
	if (z < -20.0f) return expf(__fmul_rn(0.5f, z));
	const float e = expf(-fabsf(z));
	const float u = __fadd_rn(1.0f, e);
	const float lp = (u == 1.0f) ? e : __fmul_rn(logf(u), __fdiv_rn(e, __fsub_rn(u, 1.0f)));
	return __fsqrt_rn(__fadd_rn(fmaxf(z, 0.0f), lp));
}

__global__ void k_v41m_router_topk(
	const float *__restrict__ logits,
	const float *__restrict__ bias,
	int *__restrict__ ids_out,
	float *__restrict__ wts_out,
	int rows,
	int experts,
	int top_k,
	int has_bias,
	float route_scale) {
	const int lane = threadIdx.x;
	const int row = blockIdx.x * 4 + threadIdx.y;
	if (row >= rows) return;
	const float *z = logits + (size_t)row * experts;
	int *pick_e = ids_out + (size_t)row * top_k;
	float *pick_w = wts_out + (size_t)row * top_k;

	int held = 0;
	int picked[V41M_MAX_TOPK];
	float sel_val[V41M_MAX_TOPK];
	float sel_score[V41M_MAX_TOPK];
	for (int e = lane; e < experts; e += 32) {
		float s = v41m_router_score(z[e]);
		float c = has_bias ? __fadd_rn(s, bias[e]) : s;
		int ins = held;
		for (int slot = 0; slot < held; ++slot) {
			if (c > sel_val[slot]) { ins = slot; break; }
		}
		if (ins < top_k) {
			for (int slot = min(held, top_k - 1); slot > ins; --slot) {
				picked[slot] = picked[slot - 1];
				sel_val[slot] = sel_val[slot - 1];
				sel_score[slot] = sel_score[slot - 1];
			}
			picked[ins] = e;
			sel_val[ins] = c;
			sel_score[ins] = s;
			held = min(held + 1, top_k);
		}
	}

	int head = 0;
	int row_pick[V41M_MAX_TOPK];
	float row_score[V41M_MAX_TOPK];
	for (int round = 0; round < top_k; ++round) {
		bool has = head < held;
		float bv = has ? sel_val[head] : -INFINITY;
		float bs = has ? sel_score[head] : 0.0f;
		int be = has ? picked[head] : 0x7fffffff;
		int bl = lane;
		for (int mask = 16; mask > 0; mask >>= 1) {
			float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
			float os = __shfl_xor_sync(0xffffffffu, bs, mask);
			int oe = __shfl_xor_sync(0xffffffffu, be, mask);
			int ol = __shfl_xor_sync(0xffffffffu, bl, mask);
			if (ov > bv || (ov == bv && oe < be)) {
				bv = ov; bs = os; be = oe; bl = ol;
			}
		}
		if (bl == lane) ++head;
		row_pick[round] = be;
		row_score[round] = bs;
	}
	if (lane != 0) return;

	float sum = 0.0f;
	for (int s = 0; s < top_k; ++s) sum = __fadd_rn(sum, row_score[s]);
	const float denom = __fadd_rn(sum, 1e-20f);
	for (int s = 0; s < top_k; ++s) {
		pick_e[s] = row_pick[s];
		pick_w[s] = __fmul_rn(__fdiv_rn(row_score[s], denom), route_scale);
	}
}
#endif

struct v41m_hybrid_host_bufs {
	trantor_v41_cuda_engine *owner;
	int *h_topk_ids;
	float *h_topk_wts;
	size_t cap_pairs;
	float *h_rowf;
	float *h_wtf;
	size_t cap_mmq_pairs;
	unsigned long long *h_ptrs;
	int *counts;
	int *used_map;
	int *group_off;
	int *cursor;
	int *fmt_of;
	int *bucket_of;
	int *tile_exps;
	int cap_e;
};

static v41m_hybrid_host_bufs g_v41m_host = {};

static int v41m_ensure_mmq_host_bufs(size_t pairs, int E) {
	if (g_v41m_host.cap_mmq_pairs < pairs) {
		if (g_v41m_host.h_rowf) { cudaFreeHost(g_v41m_host.h_rowf); g_v41m_host.h_rowf = nullptr; }
		if (g_v41m_host.h_wtf) { cudaFreeHost(g_v41m_host.h_wtf); g_v41m_host.h_wtf = nullptr; }
		g_v41m_host.cap_mmq_pairs = 0;
		if (cudaMallocHost(&g_v41m_host.h_rowf, pairs * sizeof(float)) != cudaSuccess ||
		    cudaMallocHost(&g_v41m_host.h_wtf, pairs * sizeof(float)) != cudaSuccess) {
			if (g_v41m_host.h_rowf) { cudaFreeHost(g_v41m_host.h_rowf); g_v41m_host.h_rowf = nullptr; }
			if (g_v41m_host.h_wtf) { cudaFreeHost(g_v41m_host.h_wtf); g_v41m_host.h_wtf = nullptr; }
			return -1;
		}
		g_v41m_host.cap_mmq_pairs = pairs;
	}
	if (g_v41m_host.cap_e < E) {
		free(g_v41m_host.h_ptrs);
		free(g_v41m_host.counts);
		free(g_v41m_host.used_map);
		free(g_v41m_host.group_off);
		free(g_v41m_host.cursor);
		free(g_v41m_host.fmt_of);
		free(g_v41m_host.bucket_of);
		free(g_v41m_host.tile_exps);
		g_v41m_host.h_ptrs = (unsigned long long *)malloc((size_t)3 * E * sizeof(unsigned long long));
		g_v41m_host.counts = (int *)malloc((size_t)E * sizeof(int));
		g_v41m_host.used_map = (int *)malloc((size_t)E * sizeof(int));
		g_v41m_host.group_off = (int *)malloc(((size_t)E + 1) * sizeof(int));
		g_v41m_host.cursor = (int *)malloc((size_t)E * sizeof(int));
		g_v41m_host.fmt_of = (int *)malloc((size_t)E * sizeof(int));
		g_v41m_host.bucket_of = (int *)malloc((size_t)E * sizeof(int));
		g_v41m_host.tile_exps = (int *)malloc((size_t)E * sizeof(int));
		if (!g_v41m_host.h_ptrs || !g_v41m_host.counts || !g_v41m_host.used_map ||
		    !g_v41m_host.group_off || !g_v41m_host.cursor || !g_v41m_host.fmt_of ||
		    !g_v41m_host.bucket_of || !g_v41m_host.tile_exps) {
			g_v41m_host.cap_e = 0;
			return -1;
		}
		g_v41m_host.cap_e = E;
	}
	memset(g_v41m_host.counts, 0, (size_t)E * sizeof(int));
	return 0;
}

static void v41m_pin_layer_host_experts(trantor_v41_cuda_engine *eng, trantor_v41_layer_weights &lw, int H, int ff, int E) {
	if (lw.num_pinned_ranges != 0 || !lw.host_experts || E <= 0) return;
#if defined(__linux__)
	{
		long pages = sysconf(_SC_PHYS_PAGES);
		long page_sz = sysconf(_SC_PAGE_SIZE);
		if (pages > 0 && page_sz > 0) {
			uint64_t phys_bytes = (uint64_t)pages * (uint64_t)page_sz;
			int host_layers = eng ? (eng->cfg.num_layers - eng->resident_moe_layers) : 1;
			if (host_layers < 1) host_layers = 1;
			uint64_t layer_est = 0;
			for (int e = 0; e < E; ++e) {
				const trantor_v41_host_expert_desc &d = lw.host_experts[e];
				if (d.rb_w1 > 0) layer_est += (uint64_t)d.rb_w1 * (uint64_t)ff;
				if (d.rb_w3 > 0) layer_est += (uint64_t)d.rb_w3 * (uint64_t)ff;
				if (d.rb_w2 > 0) layer_est += (uint64_t)d.rb_w2 * (uint64_t)H;
			}
			if (layer_est * (uint64_t)host_layers > phys_bytes / 2u) {
				lw.num_pinned_ranges = -1;
				return;
			}
		}
	}
#endif
	struct iv_t { uintptr_t s, e; };
	iv_t *ivs = (iv_t *)malloc((size_t)3 * E * sizeof(iv_t));
	if (!ivs) { lw.num_pinned_ranges = -1; return; }
	int n = 0;
	const uintptr_t pmask = ~(uintptr_t)4095;
	auto add_iv = [&](const uint8_t *p, size_t sz) {
		if (!p || sz == 0) return;
		uintptr_t a = (uintptr_t)p & pmask;
		uintptr_t b = ((uintptr_t)p + sz + 4095) & pmask;
		if (b > a) ivs[n++] = {a, b};
	};
	for (int e = 0; e < E; ++e) {
		const trantor_v41_host_expert_desc &d = lw.host_experts[e];
		if (d.rb_w1 > 0) add_iv(d.w1_raw, (size_t)d.rb_w1 * (size_t)ff);
		if (d.rb_w3 > 0) add_iv(d.w3_raw, (size_t)d.rb_w3 * (size_t)ff);
		if (d.rb_w2 > 0) add_iv(d.w2_raw, (size_t)d.rb_w2 * (size_t)H);
	}
	if (n == 0) { free(ivs); lw.num_pinned_ranges = -1; return; }
	for (int i = 1; i < n; ++i) {
		iv_t key = ivs[i];
		int j = i - 1;
		while (j >= 0 && ivs[j].s > key.s) { ivs[j + 1] = ivs[j]; j--; }
		ivs[j + 1] = key;
	}
	int m = 0;
	for (int i = 0; i < n; ++i) {
		if (m > 0 && ivs[i].s <= ivs[m - 1].e) {
			if (ivs[i].e > ivs[m - 1].e) ivs[m - 1].e = ivs[i].e;
		} else {
			ivs[m++] = ivs[i];
		}
	}
	trantor_v41_pinned_range *pr = (trantor_v41_pinned_range *)calloc((size_t)m, sizeof(trantor_v41_pinned_range));
	if (!pr) { free(ivs); lw.num_pinned_ranges = -1; return; }
	int reg_cnt = 0;
	for (int i = 0; i < m; ++i) {
		size_t len = (size_t)(ivs[i].e - ivs[i].s);
		if (cudaHostRegister((void *)ivs[i].s, len, cudaHostRegisterReadOnly) == cudaSuccess) {
			pr[reg_cnt].ptr = (void *)ivs[i].s;
			pr[reg_cnt].len = len;
			reg_cnt++;
		}
	}
	free(ivs);
	if (reg_cnt == 0) {
		free(pr);
		lw.num_pinned_ranges = -1;
	} else {
		lw.pinned_ranges = pr;
		lw.num_pinned_ranges = reg_cnt;
	}
}

static int v41m_ensure_hybrid_host_bufs(trantor_v41_cuda_engine *eng, size_t pairs) {
	if (g_v41m_host.owner == eng && g_v41m_host.cap_pairs >= pairs) return 0;
	if (g_v41m_host.h_topk_ids) { cudaFreeHost(g_v41m_host.h_topk_ids); g_v41m_host.h_topk_ids = nullptr; }
	if (g_v41m_host.h_topk_wts) { cudaFreeHost(g_v41m_host.h_topk_wts); g_v41m_host.h_topk_wts = nullptr; }
	g_v41m_host.cap_pairs = 0;
	if (cudaMallocHost(&g_v41m_host.h_topk_ids, pairs * sizeof(int)) != cudaSuccess ||
	    cudaMallocHost(&g_v41m_host.h_topk_wts, pairs * sizeof(float)) != cudaSuccess) {
		if (g_v41m_host.h_topk_ids) { cudaFreeHost(g_v41m_host.h_topk_ids); g_v41m_host.h_topk_ids = nullptr; }
		if (g_v41m_host.h_topk_wts) { cudaFreeHost(g_v41m_host.h_topk_wts); g_v41m_host.h_topk_wts = nullptr; }
		return -1;
	}
	g_v41m_host.owner = eng;
	g_v41m_host.cap_pairs = pairs;
	return 0;
}

static inline int v41m_q8c_fmt(int dtype) {
	switch (dtype) {
		case TRANTOR_V41_DTYPE_IQ2_XXS: return 0;
		case TRANTOR_V41_DTYPE_IQ2_XS:  return 1;
		case TRANTOR_V41_DTYPE_IQ1_M:   return 2;
		case TRANTOR_V41_DTYPE_Q2_K:    return 3;
		default:                    return 0;
	}
}

static void v41m_launch_shared_expert(
	cudaStream_t st,
	const trantor_v41_layer_weights &lw,
	const float *d_in,
	float *d_out,
	float *d_gate,
	float *d_up,
	int T,
	int H,
	int shared_I,
	float swiglu_limit) {
	if (!lw.shared_w1.data || !lw.shared_w3.data || !lw.shared_w2.data || shared_I <= 0) {
		cudaMemsetAsync(d_out, 0, (size_t)T * H * sizeof(float), st);
		return;
	}
	v41m_launch_linear(st, d_in, lw.shared_w1, d_gate, T, shared_I, H, 1.0f);
	v41m_launch_linear(st, d_in, lw.shared_w3, d_up, T, shared_I, H, 1.0f);
	long long n = (long long)T * shared_I;
	k_v41m_swiglu_mul<<<(int)((n + 255) / 256), 256, 0, st>>>(d_gate, d_up, d_gate, n, swiglu_limit);
	v41m_launch_linear(st, d_gate, lw.shared_w2, d_out, T, H, shared_I, 1.0f);
}

#ifdef TRANTOR_V41_PREFILL_MMQ_CUH
static int v41m_run_prefill_mmq_resident(
	trantor_v41_cuda_engine *eng,
	trantor_v41_layer_weights &lw,
	const float *d_ffn_in,
	const int *d_topk_ids,
	const float *d_topk_wts,
	float *d_routed_out,
	int T,
	int H,
	int ff,
	int K,
	int E,
	int fmt) {
	if (H % 256 != 0 || ff % 256 != 0 || !lw.d_expert_w1 || !lw.d_expert_w3 || !lw.d_expert_w2) {
		return -1;
	}
	const int pairs = T * K;
	if (v41m_ensure_hybrid_host_bufs(eng, (size_t)pairs) != 0) return -1;
	if (v41m_ensure_mmq_host_bufs((size_t)pairs, E) != 0) return -1;
	if (fcuda_v41_prefill_mmq_reserve(pairs, E, H, ff) != 0) {
		return -1;
	}
	if (!lw.h_expert_w1) {
		lw.h_expert_w1 = (void **)malloc((size_t)E * sizeof(void *));
		lw.h_expert_w3 = (void **)malloc((size_t)E * sizeof(void *));
		lw.h_expert_w2 = (void **)malloc((size_t)E * sizeof(void *));
		if (!lw.h_expert_w1 || !lw.h_expert_w3 || !lw.h_expert_w2) {
			free(lw.h_expert_w1); lw.h_expert_w1 = nullptr;
			free(lw.h_expert_w3); lw.h_expert_w3 = nullptr;
			free(lw.h_expert_w2); lw.h_expert_w2 = nullptr;
			return -1;
		}
		cudaMemcpyAsync(lw.h_expert_w1, lw.d_expert_w1, (size_t)E * sizeof(void *), cudaMemcpyDeviceToHost, eng->stream_compute);
		cudaMemcpyAsync(lw.h_expert_w3, lw.d_expert_w3, (size_t)E * sizeof(void *), cudaMemcpyDeviceToHost, eng->stream_compute);
		cudaMemcpyAsync(lw.h_expert_w2, lw.d_expert_w2, (size_t)E * sizeof(void *), cudaMemcpyDeviceToHost, eng->stream_compute);
	}
	cudaMemcpyAsync(g_v41m_host.h_topk_ids, d_topk_ids, (size_t)pairs * sizeof(int), cudaMemcpyDeviceToHost, eng->stream_compute);
	cudaMemcpyAsync(g_v41m_host.h_topk_wts, d_topk_wts, (size_t)pairs * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_compute);
	cudaStreamSynchronize(eng->stream_compute);

	const int *h_ids = g_v41m_host.h_topk_ids;
	const float *h_wts = g_v41m_host.h_topk_wts;
	void **h_w1 = lw.h_expert_w1;
	void **h_w3 = lw.h_expert_w3;
	void **h_w2 = lw.h_expert_w2;

	int *counts = g_v41m_host.counts;
	int *used_map = g_v41m_host.used_map;
	int *group_off = g_v41m_host.group_off;
	float *h_rowf = g_v41m_host.h_rowf;
	float *h_wtf = g_v41m_host.h_wtf;
	unsigned long long *h_ptrs = g_v41m_host.h_ptrs;
	int *cursor = g_v41m_host.cursor;
	for (int p = 0; p < pairs; ++p) {
		int e = h_ids[p];
		if (e >= 0 && e < E) counts[e]++;
	}
	int U = 0;
	group_off[0] = 0;
	for (int e = 0; e < E; ++e) {
		if (counts[e] > 0) {
			used_map[e] = U;
			group_off[U + 1] = group_off[U] + counts[e];
			U++;
		} else {
			used_map[e] = -1;
		}
	}
	if (U == 0) {
		cudaMemsetAsync(d_routed_out, 0, (size_t)T * H * sizeof(float), eng->stream_compute);
		return 0;
	}
	for (int u = 0; u < U; ++u) cursor[u] = group_off[u];
	for (int e = 0; e < E; ++e) {
		int u = used_map[e];
		if (u >= 0) {
			h_ptrs[u] = (unsigned long long)(uintptr_t)h_w1[e];
			h_ptrs[U + u] = (unsigned long long)(uintptr_t)h_w3[e];
			h_ptrs[2 * U + u] = (unsigned long long)(uintptr_t)h_w2[e];
		}
	}
	for (int p = 0; p < pairs; ++p) {
		int e = h_ids[p];
		if (e < 0 || e >= E) continue;
		int u = used_map[e];
		int pos = cursor[u]++;
		h_rowf[pos] = (float)(p / K);
		h_wtf[pos] = h_wts[p];
	}
	float *d_rowf = (float *)(d_topk_wts + pairs);
	float *d_wtf = d_rowf + pairs;
	cudaMemcpyAsync(d_rowf, h_rowf, (size_t)pairs * sizeof(float), cudaMemcpyHostToDevice, eng->stream_compute);
	cudaMemcpyAsync(d_wtf, h_wtf, (size_t)pairs * sizeof(float), cudaMemcpyHostToDevice, eng->stream_compute);

	cudaStream_t prev = g_stream;
	g_stream = eng->stream_compute;
	int rc = fcuda_v41_prefill_mmq_layer_ptrs(h_ptrs, fmt, d_ffn_in, d_rowf, d_wtf, group_off, U, H, ff, T, eng->hostiq_swiglu_limit, d_routed_out);
	g_stream = prev;

	return rc == 0 ? 0 : -1;
}

static int v41m_run_prefill_mmq_staged(
	trantor_v41_cuda_engine *eng,
	trantor_v41_layer_weights &lw,
	int layer_idx,
	const float *d_ffn_in,
	const int *d_topk_ids,
	const float *d_topk_wts,
	float *d_rowf,
	float *d_wtf,
	float *d_routed_tmp,
	float *d_routed_out,
	float *d_shared_gate,
	float *d_shared_up,
	int T,
	int H,
	int ff,
	int shared_I,
	int K,
	int E) {
	static int staged_fail_logged = 0;
	auto log_fail = [&](const char *reason, int U_val, int code) -> int {
		if (!staged_fail_logged) {
			staged_fail_logged = 1;
			fprintf(stderr, "v41m_staged_fail layer=%d T=%d U=%d stage_bytes=%zu reason=%s rc=%d\n",
				layer_idx, T, U_val, eng ? eng->prefill_stage_bytes : (size_t)0, reason, code);
		}
		return -1;
	};
	if (!eng->d_prefill_stage || eng->prefill_stage_bytes == 0 || !lw.host_experts) return log_fail("no_stage_or_host", 0, -1);
	if (H % 256 != 0 || ff % 256 != 0) return log_fail("bad_align", 0, -1);
	const int pairs = T * K;
	if (v41m_ensure_hybrid_host_bufs(eng, (size_t)pairs) != 0) return log_fail("ensure_host_bufs", 0, -1);
	if (v41m_ensure_mmq_host_bufs((size_t)pairs, E) != 0) return log_fail("ensure_mmq_bufs", 0, -1);
	int rsv_rc = fcuda_v41_prefill_mmq_reserve(pairs, E, H, ff);
	if (rsv_rc != 0) return log_fail("mmq_reserve", 0, rsv_rc);
	v41m_pin_layer_host_experts(eng, lw, H, ff, E);

	cudaMemcpyAsync(g_v41m_host.h_topk_ids, d_topk_ids, (size_t)pairs * sizeof(int), cudaMemcpyDeviceToHost, eng->stream_compute);
	cudaMemcpyAsync(g_v41m_host.h_topk_wts, d_topk_wts, (size_t)pairs * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_compute);
	cudaStreamSynchronize(eng->stream_compute);

	int *counts = g_v41m_host.counts;
	int *fmt_of = g_v41m_host.fmt_of;
	int *bucket_of = g_v41m_host.bucket_of;
	int *used_map = g_v41m_host.used_map;
	int *group_off = g_v41m_host.group_off;
	float *h_rowf = g_v41m_host.h_rowf;
	float *h_wtf = g_v41m_host.h_wtf;
	unsigned long long *h_ptrs = g_v41m_host.h_ptrs;
	int *cursor = g_v41m_host.cursor;
	int *tile_exps = g_v41m_host.tile_exps;
	const int *h_ids = g_v41m_host.h_topk_ids;
	const float *h_wts = g_v41m_host.h_topk_wts;
	for (int p = 0; p < pairs; ++p) {
		int e = h_ids[p];
		if (e >= 0 && e < E) counts[e]++;
	}
	int U = 0;
	int num_buckets = 0;
	int bucket_fmts[32];
	for (int e = 0; e < E; ++e) {
		if (counts[e] > 0) {
			const trantor_v41_host_expert_desc &desc = lw.host_experts[e];
			if (!desc.w1_raw || !desc.w3_raw || !desc.w2_raw || desc.rb_w1 <= 0 || desc.rb_w3 <= 0 || desc.rb_w2 <= 0) {
				return log_fail("missing_host_expert", U, -1);
			}
			size_t b1 = (size_t)desc.rb_w1 * (size_t)ff;
			size_t b3 = (size_t)desc.rb_w3 * (size_t)ff;
			size_t b2 = (size_t)desc.rb_w2 * (size_t)H;
			if (b1 + b3 + b2 + 768 > eng->prefill_stage_bytes) {
				return log_fail("single_expert_exceeds_stage", U, -1);
			}
			int fk = (desc.fmt_w1 & 0xF) | ((desc.fmt_w3 & 0xF) << 4) | ((desc.fmt_w2 & 0xF) << 8);
			int bi = -1;
			for (int k = 0; k < num_buckets; ++k) {
				if (bucket_fmts[k] == fk) { bi = k; break; }
			}
			if (bi < 0) {
				if (num_buckets >= 32) {
					return log_fail("too_many_buckets", U, num_buckets);
				}
				bi = num_buckets++;
				bucket_fmts[bi] = fk;
			}
			fmt_of[e] = fk;
			bucket_of[e] = bi;
			U++;
		} else {
			bucket_of[e] = -1;
		}
	}
	if (U == 0) {
		v41m_launch_shared_expert(eng->stream_compute, lw, d_ffn_in, eng->d_hidden, d_shared_gate, d_shared_up, T, H, shared_I, eng->hostiq_swiglu_limit);
		cudaMemsetAsync(d_routed_out, 0, (size_t)T * H * sizeof(float), eng->stream_compute);
		return 0;
	}

	v41m_launch_shared_expert(eng->stream_compute, lw, d_ffn_in, eng->d_hidden, d_shared_gate, d_shared_up, T, H, shared_I, eng->hostiq_swiglu_limit);

	uint8_t *stage_base = (uint8_t *)eng->d_prefill_stage;
	int rc = 0;
	int global_pass = 0;
	for (int bi = 0; bi < num_buckets && rc == 0; ++bi) {
		int nb_e = 0;
		for (int e = 0; e < E; ++e) {
			if (bucket_of[e] == bi) tile_exps[nb_e++] = e;
		}
		int idx = 0;
		while (idx < nb_e && rc == 0) {
			size_t stage_off = 0;
			int U_t = 0;
			for (int e = 0; e < E; ++e) used_map[e] = -1;
			group_off[0] = 0;
			while (idx < nb_e) {
				int e = tile_exps[idx];
				const trantor_v41_host_expert_desc &desc = lw.host_experts[e];
				size_t b1 = (size_t)desc.rb_w1 * (size_t)ff;
				size_t b3 = (size_t)desc.rb_w3 * (size_t)ff;
				size_t b2 = (size_t)desc.rb_w2 * (size_t)H;
				size_t next_off = (stage_off + 255) & ~(size_t)255;
				next_off += b1;
				next_off = (next_off + 255) & ~(size_t)255;
				next_off += b3;
				next_off = (next_off + 255) & ~(size_t)255;
				next_off += b2;
				if (next_off > eng->prefill_stage_bytes) break;
				stage_off = (stage_off + 255) & ~(size_t)255;
				uint8_t *p1 = stage_base + stage_off;
				cudaMemcpyAsync(p1, desc.w1_raw, b1, cudaMemcpyHostToDevice, eng->stream_transfer);
				stage_off += b1;
				stage_off = (stage_off + 255) & ~(size_t)255;
				uint8_t *p3 = stage_base + stage_off;
				cudaMemcpyAsync(p3, desc.w3_raw, b3, cudaMemcpyHostToDevice, eng->stream_transfer);
				stage_off += b3;
				stage_off = (stage_off + 255) & ~(size_t)255;
				uint8_t *p2 = stage_base + stage_off;
				cudaMemcpyAsync(p2, desc.w2_raw, b2, cudaMemcpyHostToDevice, eng->stream_transfer);
				stage_off += b2;
				used_map[e] = U_t;
				group_off[U_t + 1] = group_off[U_t] + counts[e];
				h_ptrs[U_t] = (unsigned long long)(uintptr_t)p1;
				// Temporarily store p3/p2 in staged slots; pack into 3*U_t after loop.
				h_ptrs[E + U_t] = (unsigned long long)(uintptr_t)p3;
				h_ptrs[2 * E + U_t] = (unsigned long long)(uintptr_t)p2;
				U_t++;
				idx++;
			}
			for (int u = 0; u < U_t; ++u) h_ptrs[U_t + u] = h_ptrs[E + u];
			for (int u = 0; u < U_t; ++u) h_ptrs[2 * U_t + u] = h_ptrs[2 * E + u];
			for (int u = 0; u < U_t; ++u) cursor[u] = group_off[u];
			int P_t = group_off[U_t];
			for (int p = 0; p < pairs; ++p) {
				int e = h_ids[p];
				if (e < 0 || e >= E) continue;
				int u = used_map[e];
				if (u < 0) continue;
				int pos = cursor[u]++;
				h_rowf[pos] = (float)(p / K);
				h_wtf[pos] = h_wts[p];
			}
			cudaMemcpyAsync(d_rowf, h_rowf, (size_t)P_t * sizeof(float), cudaMemcpyHostToDevice, eng->stream_transfer);
			cudaMemcpyAsync(d_wtf, h_wtf, (size_t)P_t * sizeof(float), cudaMemcpyHostToDevice, eng->stream_transfer);
			cudaEventRecord(eng->ev_transfer, eng->stream_transfer);
			cudaStreamWaitEvent(eng->stream_compute, eng->ev_transfer, 0);

			int fmt = 0x1000 | bucket_fmts[bi];
			float *dst_out = (global_pass == 0) ? d_routed_out : d_routed_tmp;
			cudaStream_t prev = g_stream;
			g_stream = eng->stream_compute;
			rc = fcuda_v41_prefill_mmq_layer_ptrs(h_ptrs, fmt, d_ffn_in, d_rowf, d_wtf, group_off, U_t, H, ff, T, eng->hostiq_swiglu_limit, dst_out);
			g_stream = prev;
			if (rc == 0 && global_pass > 0) {
				long long total_h = (long long)T * H;
				k_v41m_add_vec<<<(int)((total_h + 255) / 256), 256, 0, eng->stream_compute>>>(d_routed_out, d_routed_tmp, total_h);
			}
			cudaEventRecord(eng->ev_compute, eng->stream_compute);
			cudaStreamWaitEvent(eng->stream_transfer, eng->ev_compute, 0);
			global_pass++;
		}
	}

	if (rc != 0) return log_fail("mmq_layer_ptrs", U, rc);
	return 0;
}
#endif

#ifdef V41Q8C_IQ2XXS
template <int FG, int FU>
__global__ void __launch_bounds__(256) k_v41m_gate_up_split(
	const unsigned char *const *__restrict__ TG,
	const unsigned char *const *__restrict__ TU,
	int ff, int nb, int K, int n_expert, const int *__restrict__ ids,
	const float *__restrict__ QD, const signed char *__restrict__ QQ,
	float swiglu_limit, float *__restrict__ H) {
	__shared__ unsigned long long s_g64_g[FG == V41Q8C_IQ2XS ? 512 : (FG == V41Q8C_IQ2XXS ? 256 : 1)];
	__shared__ unsigned long long s_g64_u[FU == V41Q8C_IQ2XS ? 512 : (FU == V41Q8C_IQ2XXS ? 256 : 1)];
	__shared__ unsigned long long s_smask[128];
	__shared__ unsigned int s_g32[(FG == V41Q8C_IQ1M || FU == V41Q8C_IQ1M) ? 2048 : 1];
	__shared__ __align__(16) unsigned char s_q[V41F_MAXNB * V41F_QSTRIDE];
	__shared__ float s_qd[V41F_MAXNB];
	__shared__ __align__(8) unsigned char s_row[8][V41F_ROWMAX];
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int k = blockIdx.y, t = blockIdx.z, tk = t * K + k;
	const int bbg = v41q8c_block_bytes(FG);
	const int bbu = v41q8c_block_bytes(FU);
	v41f_load_tables<FG>(s_g64_g, s_smask, s_g32, tid);
	v41f_load_tables<FU>(s_g64_u, s_smask, s_g32, tid);
	v41f_stage_q8(QD + (size_t)t * nb, QQ + (size_t)t * nb * 256, nb, s_q, s_qd, tid);
	__syncthreads();
	const size_t e = (size_t)(unsigned)ids[tk];
	const bool valid = e < (size_t)n_expert;
	const size_t rbg = (size_t)nb * bbg;
	const size_t rbu = (size_t)nb * bbu;
#pragma unroll
	for (int r = 0; r < V41F_RPW; ++r) {
		const int o = (blockIdx.x * V41F_RPW + r) * 8 + warp;
		if (o >= ff) continue;
		if (!valid) {
			if (lane == 0) H[(size_t)tk * ff + o] = 0.f;
			continue;
		}
		v41f_stage_row(TG[e] + (size_t)o * rbg, (int)rbg, s_row[warp], lane);
		__syncwarp();
		float g = v41f_row_dot<FG>(s_row[warp], nb, s_qd, s_q, s_g64_g, s_smask, s_g32);
		__syncwarp();
		v41f_stage_row(TU[e] + (size_t)o * rbu, (int)rbu, s_row[warp], lane);
		__syncwarp();
		float u = v41f_row_dot<FU>(s_row[warp], nb, s_qd, s_q, s_g64_u, s_smask, s_g32);
		__syncwarp();
		if (swiglu_limit > 0.f) {
			g = fminf(g, swiglu_limit);
			u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
		}
		if (lane == 0) H[(size_t)tk * ff + o] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, v41q8c_expf(-g))), u);
	}
}

static int v41m_mmid_launch_pt(
	int fg, int fu, int fd,
	const uint8_t *const *dTg, const uint8_t *const *dTu, const uint8_t *const *dTd,
	int hidden, int ff, int K, int T, int n_expert,
	const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
	float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD, signed char *dHQQ,
	float *dOut) {
	if (fg < 0 || fg > V41Q8C_Q2K || fu < 0 || fu > V41Q8C_Q2K || fd < 0 || fd > V41Q8C_Q2K) return 1;
	if (fg == fu && fu == fd) {
		return v41f_mmid_launch<true>(
			fg, nullptr, nullptr, nullptr, dTg, dTu, dTd,
			0, 0, hidden, ff, K, T, n_expert,
			dX, dIds, dPW, swiglu_limit,
			dScratchQD, dScratchQQ, dH, dHQD, dHQQ, dOut);
	}
	if (hidden <= 0 || ff <= 0 || (hidden % 256) || (ff % 256)) return 1;
	if (K < 1 || K > V41Q8C_MAX_K || T < 1 || T > 65535 || n_expert < 1) return 1;
	const int nb = hidden / 256, nbf = ff / 256;
	if (nb > V41F_MAXNB || nbf > V41F_MAXNB) return 1;
	int rc = fcuda_v41q8c_quantize(dX, T * nb, dScratchQD, dScratchQQ);
	if (rc) return rc;
	const dim3 gu_grid((ff + V41F_RPW * 8 - 1) / (V41F_RPW * 8), K, T);
	const unsigned char *const *tg = reinterpret_cast<const unsigned char *const *>(dTg);
	const unsigned char *const *tu = reinterpret_cast<const unsigned char *const *>(dTu);
	const unsigned char *const *td = reinterpret_cast<const unsigned char *const *>(dTd);
	if (fg == fu) {
		if (fg == V41Q8C_IQ2XXS)
			k_v41f_gate_up<V41Q8C_IQ2XXS, true><<<gu_grid, 256, 0, g_stream>>>(nullptr, nullptr, tg, tu, 0, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH);
		else if (fg == V41Q8C_IQ2XS)
			k_v41f_gate_up<V41Q8C_IQ2XS, true><<<gu_grid, 256, 0, g_stream>>>(nullptr, nullptr, tg, tu, 0, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH);
		else if (fg == V41Q8C_Q2K)
			k_v41f_gate_up<V41Q8C_Q2K, true><<<gu_grid, 256, 0, g_stream>>>(nullptr, nullptr, tg, tu, 0, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH);
		else
			k_v41f_gate_up<V41Q8C_IQ1M, true><<<gu_grid, 256, 0, g_stream>>>(nullptr, nullptr, tg, tu, 0, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH);
	} else {
		switch ((fg << 2) | fu) {
			case (V41Q8C_IQ2XXS << 2) | V41Q8C_IQ2XS: k_v41m_gate_up_split<V41Q8C_IQ2XXS, V41Q8C_IQ2XS><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ2XXS << 2) | V41Q8C_IQ1M:  k_v41m_gate_up_split<V41Q8C_IQ2XXS, V41Q8C_IQ1M><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ2XXS << 2) | V41Q8C_Q2K:   k_v41m_gate_up_split<V41Q8C_IQ2XXS, V41Q8C_Q2K><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ2XS << 2) | V41Q8C_IQ2XXS: k_v41m_gate_up_split<V41Q8C_IQ2XS, V41Q8C_IQ2XXS><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ2XS << 2) | V41Q8C_IQ1M:   k_v41m_gate_up_split<V41Q8C_IQ2XS, V41Q8C_IQ1M><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ2XS << 2) | V41Q8C_Q2K:    k_v41m_gate_up_split<V41Q8C_IQ2XS, V41Q8C_Q2K><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ1M << 2) | V41Q8C_IQ2XXS:  k_v41m_gate_up_split<V41Q8C_IQ1M, V41Q8C_IQ2XXS><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ1M << 2) | V41Q8C_IQ2XS:   k_v41m_gate_up_split<V41Q8C_IQ1M, V41Q8C_IQ2XS><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_IQ1M << 2) | V41Q8C_Q2K:     k_v41m_gate_up_split<V41Q8C_IQ1M, V41Q8C_Q2K><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_Q2K << 2) | V41Q8C_IQ2XXS:   k_v41m_gate_up_split<V41Q8C_Q2K, V41Q8C_IQ2XXS><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_Q2K << 2) | V41Q8C_IQ2XS:    k_v41m_gate_up_split<V41Q8C_Q2K, V41Q8C_IQ2XS><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			case (V41Q8C_Q2K << 2) | V41Q8C_IQ1M:     k_v41m_gate_up_split<V41Q8C_Q2K, V41Q8C_IQ1M><<<gu_grid, 256, 0, g_stream>>>(tg, tu, ff, nb, K, n_expert, dIds, dScratchQD, dScratchQQ, swiglu_limit, dH); break;
			default: return 1;
		}
	}
	rc = (int)cudaGetLastError();
	if (rc) return rc;
	rc = fcuda_v41q8c_quantize(dH, T * K * nbf, dHQD, dHQQ);
	if (rc) return rc;
	const dim3 d_grid((hidden + V41F_RPW * 8 - 1) / (V41F_RPW * 8), T);
	if (fd == V41Q8C_IQ2XXS)
		k_v41f_down<V41Q8C_IQ2XXS, true><<<d_grid, 256, 0, g_stream>>>(nullptr, td, 0, hidden, nbf, K, n_expert, dIds, dPW, dHQD, dHQQ, dOut);
	else if (fd == V41Q8C_IQ2XS)
		k_v41f_down<V41Q8C_IQ2XS, true><<<d_grid, 256, 0, g_stream>>>(nullptr, td, 0, hidden, nbf, K, n_expert, dIds, dPW, dHQD, dHQQ, dOut);
	else if (fd == V41Q8C_Q2K)
		k_v41f_down<V41Q8C_Q2K, true><<<d_grid, 256, 0, g_stream>>>(nullptr, td, 0, hidden, nbf, K, n_expert, dIds, dPW, dHQD, dHQQ, dOut);
	else
		k_v41f_down<V41Q8C_IQ1M, true><<<d_grid, 256, 0, g_stream>>>(nullptr, td, 0, hidden, nbf, K, n_expert, dIds, dPW, dHQD, dHQQ, dOut);
	return (int)cudaGetLastError();
}
#endif

extern "C" {

int trantor_v41_cuda_engine_register_hostiq(
	trantor_v41_cuda_engine *eng,
	trantor_v41_hostiq_batch_fn fn,
	void *ctx) {
	if (!eng) return -1;
	eng->hostiq_fn = fn;
	eng->hostiq_ctx = ctx;
	return 0;
}

static inline int v41m_hostiq_isa(int fmt) {
	if (hostiq_have_avx2()) {
		if (hostiq_have_avx512vnni()) {
			return HOSTIQ_ISA_VNNI;
		}
		return HOSTIQ_ISA_AVX2;
	}
	return HOSTIQ_ISA_SCALAR;
}

static void v41m_quantize_q8k_rows(const float *x, hostiq_q8k *q, int rows, int cols) {
	int nb = cols / 256;
	for (int r = 0; r < rows; ++r) {
		const float *xr = x + (size_t)r * cols;
		hostiq_q8k *qr = q + (size_t)r * nb;
		for (int b = 0; b < nb; ++b) {
			const float *xb = xr + b * 256;
			float amax = 0.0f;
			float maxv = 0.0f;
			for (int i = 0; i < 256; ++i) {
				float av = fabsf(xb[i]);
				if (av > amax) {
					amax = av;
					maxv = xb[i];
				}
			}
			if (amax == 0.0f) {
				qr[b].d = 0.0f;
				memset(qr[b].qs, 0, 256);
				continue;
			}
			float iscale = -127.0f / maxv;
			qr[b].d = 1.0f / iscale;
			for (int i = 0; i < 256; ++i) {
				int v = (int)lrintf(xb[i] * iscale);
				if (v > 127) v = 127;
				if (v < -128) v = -128;
				qr[b].qs[i] = (int8_t)v;
			}
		}
	}
}

int trantor_v41_cuda_engine_set_host_expert(
	trantor_v41_cuda_engine *eng,
	int layer_idx,
	int expert_idx,
	const uint8_t *w1_raw,
	const uint8_t *w3_raw,
	const uint8_t *w2_raw,
	int fmt_w1,
	int fmt_w3,
	int fmt_w2,
	int64_t rb_w1,
	int64_t rb_w3,
	int64_t rb_w2) {
	if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || layer_idx >= TRANTOR_V41_MAX_LAYERS) return -1;
	int E = eng->cfg.num_experts;
	if (expert_idx < 0 || expert_idx >= E) return -2;
	trantor_v41_layer_weights *lw = &eng->layers[layer_idx];
	if (!lw->host_experts) {
		lw->host_experts = (trantor_v41_host_expert_desc *)calloc((size_t)E, sizeof(trantor_v41_host_expert_desc));
		if (!lw->host_experts) return -3;
		lw->num_host_experts = E;
	}
	trantor_v41_host_expert_desc *d = &lw->host_experts[expert_idx];
	d->w1_raw = w1_raw;
	d->w3_raw = w3_raw;
	d->w2_raw = w2_raw;
	d->fmt_w1 = fmt_w1;
	d->fmt_w3 = fmt_w3;
	d->fmt_w2 = fmt_w2;
	d->rb_w1 = rb_w1;
	d->rb_w3 = rb_w3;
	d->rb_w2 = rb_w2;
	return 0;
}

static int trantor_v41_hostiq_c2c_batch(
	void *ctx,
	int layer_idx,
	int num_tokens,
	const float *x_host,
	const int *topk_ids,
	const float *topk_wts,
	float *out_host) {
	trantor_v41_cuda_engine *eng = (trantor_v41_cuda_engine *)ctx;
	if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || num_tokens <= 0) return -1;
	trantor_v41_layer_weights &lw = eng->layers[layer_idx];
	if (!lw.host_experts) return -2;

	const int H = eng->cfg.hidden_size;
	const int ff = eng->cfg.moe_inter_size;
	const int K = eng->cfg.top_k > 0 ? eng->cfg.top_k : 6;
	const int E = eng->cfg.num_experts;
	const int nb_h = H / 256;
	const int nb_ff = ff / 256;
	const int pairs = num_tokens * K;
	const int nworkers = eng->hostiq_nworkers > 0 ? eng->hostiq_nworkers : 16;
	const int chunk_rows = (num_tokens == 1) ? 64 : 256;

	static hostiq_q8k *s_qx = nullptr, *s_qh = nullptr;
	static size_t s_qx_cap = 0, s_qh_cap = 0;
	static float *s_gate = nullptr, *s_up = nullptr, *s_dn = nullptr;
	static size_t s_ff_cap = 0, s_dn_cap = 0;
	static hostiq_q8k_task *s_tasks = nullptr;
	static int s_tasks_cap = 0;
	static hostiq_q8k_batch_task *s_btasks = nullptr;
	static int s_btasks_cap = 0;

	size_t need_qx = (size_t)num_tokens * nb_h;
	size_t need_qh = (size_t)pairs * nb_ff;
	size_t need_ff = (size_t)pairs * ff;
	size_t need_dn = (size_t)pairs * H;
	int ff_chunks = (ff + chunk_rows - 1) / chunk_rows;
	int h_chunks = (H + chunk_rows - 1) / chunk_rows;
	int max_tasks = pairs * (ff_chunks * 2 > h_chunks ? ff_chunks * 2 : h_chunks);
	if (need_qx > s_qx_cap) { free(s_qx); s_qx = (hostiq_q8k *)malloc(need_qx * sizeof(hostiq_q8k)); s_qx_cap = s_qx ? need_qx : 0; }
	if (need_qh > s_qh_cap) { free(s_qh); s_qh = (hostiq_q8k *)malloc(need_qh * sizeof(hostiq_q8k)); s_qh_cap = s_qh ? need_qh : 0; }
	if (need_ff > s_ff_cap) { free(s_gate); free(s_up); s_gate = (float *)malloc(need_ff * sizeof(float)); s_up = (float *)malloc(need_ff * sizeof(float)); s_ff_cap = (s_gate && s_up) ? need_ff : 0; }
	if (need_dn > s_dn_cap) { free(s_dn); s_dn = (float *)malloc(need_dn * sizeof(float)); s_dn_cap = s_dn ? need_dn : 0; }
	if (max_tasks > s_tasks_cap) { free(s_tasks); s_tasks = (hostiq_q8k_task *)malloc((size_t)max_tasks * sizeof(hostiq_q8k_task)); s_tasks_cap = s_tasks ? max_tasks : 0; }
	if (max_tasks > s_btasks_cap) { free(s_btasks); s_btasks = (hostiq_q8k_batch_task *)malloc((size_t)max_tasks * sizeof(hostiq_q8k_batch_task)); s_btasks_cap = s_btasks ? max_tasks : 0; }

	hostiq_q8k *q_x = s_qx;
	hostiq_q8k *q_h = s_qh;
	float *gate_buf = s_gate;
	float *up_buf = s_up;
	float *dn_buf = s_dn;
	hostiq_q8k_task *tasks = s_tasks;
	hostiq_q8k_batch_task *btasks = s_btasks;
	if (!q_x || !q_h || !gate_buf || !up_buf || !dn_buf || !tasks || !btasks) {
		return -3;
	}

	hostiq_quantize_q8k_rows(x_host, q_x, num_tokens, H);

	int ntasks = 0;
	int nbtasks = 0;
	static int *s_porder = nullptr;
	static int s_porder_cap = 0;
	if (num_tokens == 1) {
		for (int p = 0; p < pairs; ++p) {
			int e = topk_ids[p];
			if (e < 0 || e >= E) return -4;
			const trantor_v41_host_expert_desc &desc = lw.host_experts[e];
			if (!desc.w1_raw || !desc.w3_raw || !desc.w2_raw) return -5;
			const hostiq_q8k *qt = q_x;
			int isa1 = v41m_hostiq_isa(desc.fmt_w1);
			int isa3 = v41m_hostiq_isa(desc.fmt_w3);
			for (int lo = 0; lo < ff; lo += chunk_rows) {
				int hi = lo + chunk_rows < ff ? lo + chunk_rows : ff;
				tasks[ntasks++] = hostiq_q8k_task{desc.fmt_w1, isa1, desc.w1_raw, desc.rb_w1, nb_h, qt, lo, hi, gate_buf + (size_t)p * ff + lo};
				tasks[ntasks++] = hostiq_q8k_task{desc.fmt_w3, isa3, desc.w3_raw, desc.rb_w3, nb_h, qt, lo, hi, up_buf + (size_t)p * ff + lo};
			}
		}
		hostiq_q8k_run_batch(nworkers, tasks, ntasks, 1);
	} else {
		if (v41m_ensure_mmq_host_bufs((size_t)pairs, E) != 0) return -3;
		int *counts = g_v41m_host.counts;
		int *goff = g_v41m_host.group_off;
		int *cur = g_v41m_host.cursor;
		memset(counts, 0, (size_t)E * sizeof(int));
		if (pairs > s_porder_cap) {
			free(s_porder);
			s_porder = (int *)malloc((size_t)pairs * sizeof(int));
			s_porder_cap = s_porder ? pairs : 0;
		}
		if (!s_porder) return -3;
		for (int p = 0; p < pairs; ++p) {
			int e = topk_ids[p];
			if (e < 0 || e >= E) return -4;
			if (!lw.host_experts[e].w1_raw || !lw.host_experts[e].w3_raw || !lw.host_experts[e].w2_raw) return -5;
			counts[e]++;
		}
		goff[0] = 0;
		for (int e = 0; e < E; ++e) {
			goff[e + 1] = goff[e] + counts[e];
			cur[e] = goff[e];
		}
		for (int p = 0; p < pairs; ++p) {
			int e = topk_ids[p];
			s_porder[cur[e]++] = p;
		}
		for (int e = 0; e < E; ++e) {
			int start = goff[e], end = goff[e + 1];
			if (start == end) continue;
			const trantor_v41_host_expert_desc &desc = lw.host_experts[e];
			int isa1 = v41m_hostiq_isa(desc.fmt_w1);
			int isa3 = v41m_hostiq_isa(desc.fmt_w3);
			for (int base = start; base < end; base += HOSTIQ_MAX_BATCH) {
				int nq = end - base;
				if (nq > HOSTIQ_MAX_BATCH) nq = HOSTIQ_MAX_BATCH;
				for (int lo = 0; lo < ff; lo += chunk_rows) {
					int hi = lo + chunk_rows < ff ? lo + chunk_rows : ff;
					hostiq_q8k_batch_task t1 = {};
					t1.fmt = desc.fmt_w1; t1.isa = isa1; t1.raw = desc.w1_raw; t1.row_bytes = desc.rb_w1;
					t1.nblk = nb_h; t1.nq = nq; t1.lo = lo; t1.hi = hi;
					hostiq_q8k_batch_task t3 = {};
					t3.fmt = desc.fmt_w3; t3.isa = isa3; t3.raw = desc.w3_raw; t3.row_bytes = desc.rb_w3;
					t3.nblk = nb_h; t3.nq = nq; t3.lo = lo; t3.hi = hi;
					for (int j = 0; j < nq; ++j) {
						int p = s_porder[base + j];
						const hostiq_q8k *qt = q_x + (size_t)(p / K) * nb_h;
						t1.qs[j] = qt;
						t1.ys[j] = gate_buf + (size_t)p * ff + lo;
						t3.qs[j] = qt;
						t3.ys[j] = up_buf + (size_t)p * ff + lo;
					}
					btasks[nbtasks++] = t1;
					btasks[nbtasks++] = t3;
				}
			}
		}
		hostiq_q8k_run_batch_multi(nworkers, btasks, nbtasks, 1);
	}

	hostiq_swiglu_q8c_rows(gate_buf, up_buf, gate_buf, pairs, ff, eng->hostiq_swiglu_limit);
	hostiq_quantize_q8k_rows(gate_buf, q_h, pairs, ff);

	if (num_tokens == 1) {
		ntasks = 0;
		for (int p = 0; p < pairs; ++p) {
			int e = topk_ids[p];
			const trantor_v41_host_expert_desc &desc = lw.host_experts[e];
			const hostiq_q8k *qh = q_h + (size_t)p * nb_ff;
			int isa2 = v41m_hostiq_isa(desc.fmt_w2);
			for (int lo = 0; lo < H; lo += chunk_rows) {
				int hi = lo + chunk_rows < H ? lo + chunk_rows : H;
				tasks[ntasks++] = hostiq_q8k_task{desc.fmt_w2, isa2, desc.w2_raw, desc.rb_w2, nb_ff, qh, lo, hi, dn_buf + (size_t)p * H + lo};
			}
		}
		hostiq_q8k_run_batch(nworkers, tasks, ntasks, 1);
	} else {
		nbtasks = 0;
		int *goff = g_v41m_host.group_off;
		for (int e = 0; e < E; ++e) {
			int start = goff[e], end = goff[e + 1];
			if (start == end) continue;
			const trantor_v41_host_expert_desc &desc = lw.host_experts[e];
			int isa2 = v41m_hostiq_isa(desc.fmt_w2);
			for (int base = start; base < end; base += HOSTIQ_MAX_BATCH) {
				int nq = end - base;
				if (nq > HOSTIQ_MAX_BATCH) nq = HOSTIQ_MAX_BATCH;
				for (int lo = 0; lo < H; lo += chunk_rows) {
					int hi = lo + chunk_rows < H ? lo + chunk_rows : H;
					hostiq_q8k_batch_task t2 = {};
					t2.fmt = desc.fmt_w2; t2.isa = isa2; t2.raw = desc.w2_raw; t2.row_bytes = desc.rb_w2;
					t2.nblk = nb_ff; t2.nq = nq; t2.lo = lo; t2.hi = hi;
					for (int j = 0; j < nq; ++j) {
						int p = s_porder[base + j];
						t2.qs[j] = q_h + (size_t)p * nb_ff;
						t2.ys[j] = dn_buf + (size_t)p * H + lo;
					}
					btasks[nbtasks++] = t2;
				}
			}
		}
		hostiq_q8k_run_batch_multi(nworkers, btasks, nbtasks, 1);
	}

	memset(out_host, 0, (size_t)num_tokens * H * sizeof(float));
	for (int t = 0; t < num_tokens; ++t) {
		float *ot = out_host + (size_t)t * H;
		for (int k = 0; k < K; ++k) {
			int p = t * K + k;
			float w = topk_wts[p];
			const float *dp = dn_buf + (size_t)p * H;
			for (int d = 0; d < H; ++d) {
				ot[d] += w * dp[d];
			}
		}
	}

	return 0;
}

int trantor_v41_cuda_engine_enable_hostiq_c2c(
	trantor_v41_cuda_engine *eng,
	int nworkers,
	float swiglu_limit) {
	if (!eng) return -1;
	eng->hostiq_nworkers = nworkers;
	eng->hostiq_swiglu_limit = swiglu_limit;
	return trantor_v41_cuda_engine_register_hostiq(eng, trantor_v41_hostiq_c2c_batch, eng);
}

__global__ void k_v41m_set_l1_ptrs_and_wt1(
	uint8_t **d_ptrs,
	uint8_t *p1,
	uint8_t *p3,
	uint8_t *p2,
	float *d_wt,
	float wt0,
	int set_wt) {
	d_ptrs[0] = p1;
	d_ptrs[1] = p3;
	d_ptrs[2] = p2;
	if (set_wt && d_wt) {
		d_wt[0] = wt0;
	}
}

__global__ void k_v41m_gather_rows(
	const float *__restrict__ src,
	const int *__restrict__ indices,
	float *__restrict__ dst,
	int n,
	int H) {
	long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	long long total = (long long)n * H;
	if (idx >= total) return;
	int r = (int)(idx / H);
	int d = (int)(idx - (long long)r * H);
	int src_r = indices[r];
	dst[idx] = src[(long long)src_r * H + d];
}

__global__ void k_v41m_scatter_add_rows(
	const float *__restrict__ src,
	const int *__restrict__ indices,
	float *__restrict__ dst,
	int n,
	int H) {
	long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	long long total = (long long)n * H;
	if (idx >= total) return;
	int r = (int)(idx / H);
	int d = (int)(idx - (long long)r * H);
	int dst_r = indices[r];
	dst[(long long)dst_r * H + d] += src[idx];
}

int trantor_v41_cuda_engine_alloc_l1_arena(
	trantor_v41_cuda_engine *eng,
	size_t arena_bytes,
	size_t slot_bytes) {
	if (!eng || arena_bytes == 0 || slot_bytes == 0 || arena_bytes < slot_bytes) return -1;
	if (eng->d_l1_arena) {
		cudaFree(eng->d_l1_arena);
		eng->d_l1_arena = nullptr;
		eng->vram_used_bytes -= (int64_t)eng->l1_arena_bytes;
		eng->l1_arena_bytes = 0;
		eng->l1_slot_bytes = 0;
		eng->l1_num_slots = 0;
	}
	const size_t max_t = (size_t)(eng->cfg.max_prefill_tokens > 0 ? eng->cfg.max_prefill_tokens : 512);
	const size_t H = (size_t)eng->cfg.hidden_size;
	const size_t ff = (size_t)(eng->cfg.moe_inter_size > 0 ? eng->cfg.moe_inter_size : H);
	const size_t nb = (H + 255) / 256;
	const size_t nbf = (ff + 255) / 256;

	const size_t ring_slots = 512;
	if (fcuda_alloc_status(cudaMalloc(&eng->d_l1_arena, arena_bytes)) != cudaSuccess) return -2;
	if (!eng->d_l1_ptrs && fcuda_alloc_status(cudaMalloc(&eng->d_l1_ptrs, 3 * sizeof(uint8_t *))) != cudaSuccess) return -3;
	if (!eng->d_l1_routed_out && fcuda_alloc_status(cudaMalloc(&eng->d_l1_routed_out, max_t * H * sizeof(float))) != cudaSuccess) return -4;
	if (!eng->d_l1_expert_out && fcuda_alloc_status(cudaMalloc(&eng->d_l1_expert_out, max_t * H * sizeof(float))) != cudaSuccess) return -5;
	if (!eng->d_l1_x_sub && fcuda_alloc_status(cudaMalloc(&eng->d_l1_x_sub, max_t * H * sizeof(float))) != cudaSuccess) return -6;
	if (!eng->d_l1_tok_idx && fcuda_alloc_status(cudaMalloc(&eng->d_l1_tok_idx, ring_slots * max_t * sizeof(int))) != cudaSuccess) return -7;
	if (!eng->d_l1_tok_ids) {
		if (fcuda_alloc_status(cudaMalloc(&eng->d_l1_tok_ids, max_t * sizeof(int))) != cudaSuccess) return -8;
		cudaMemset(eng->d_l1_tok_ids, 0, max_t * sizeof(int));
	}
	if (!eng->d_l1_tok_wts && fcuda_alloc_status(cudaMalloc(&eng->d_l1_tok_wts, ring_slots * max_t * sizeof(float))) != cudaSuccess) return -9;
	if (!eng->h_l1_tok_idx && cudaHostAlloc(&eng->h_l1_tok_idx, ring_slots * max_t * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return -15;
	if (!eng->h_l1_tok_wts && cudaHostAlloc(&eng->h_l1_tok_wts, ring_slots * max_t * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return -16;
	if (!eng->d_l1_qd && fcuda_alloc_status(cudaMalloc(&eng->d_l1_qd, max_t * nb * sizeof(float))) != cudaSuccess) return -10;
	if (!eng->d_l1_qq && fcuda_alloc_status(cudaMalloc(&eng->d_l1_qq, max_t * H * sizeof(signed char))) != cudaSuccess) return -11;
	if (!eng->d_l1_h && fcuda_alloc_status(cudaMalloc(&eng->d_l1_h, max_t * ff * sizeof(float))) != cudaSuccess) return -12;
	if (!eng->d_l1_hqd && fcuda_alloc_status(cudaMalloc(&eng->d_l1_hqd, max_t * nbf * sizeof(float))) != cudaSuccess) return -13;
	if (!eng->d_l1_hqq && fcuda_alloc_status(cudaMalloc(&eng->d_l1_hqq, max_t * ff * sizeof(signed char))) != cudaSuccess) return -14;

	eng->l1_arena_bytes = arena_bytes;
	eng->l1_slot_bytes = slot_bytes;
	eng->l1_num_slots = (int)(arena_bytes / slot_bytes);
	eng->l1_max_t = max_t;
	eng->l1_ring_pos = 0;
	eng->vram_used_bytes += (int64_t)arena_bytes;
	return 0;
}

int trantor_v41_cuda_engine_upload_l1_slot(
	trantor_v41_cuda_engine *eng,
	int64_t device_offset,
	const uint8_t *packed_host,
	size_t packed_bytes) {
	if (!eng || !eng->d_l1_arena || !packed_host || packed_bytes == 0) return -1;
	if (device_offset < 0 || (size_t)device_offset + packed_bytes > eng->l1_arena_bytes) return -2;
	cudaEventRecord(eng->ev_compute, eng->stream_compute);
	cudaStreamWaitEvent(eng->stream_transfer, eng->ev_compute, 0);
	if (cudaMemcpyAsync(eng->d_l1_arena + device_offset, packed_host, packed_bytes, cudaMemcpyHostToDevice, eng->stream_transfer) != cudaSuccess) {
		return -3;
	}
	cudaEventRecord(eng->ev_transfer, eng->stream_transfer);
	cudaStreamWaitEvent(eng->stream_compute, eng->ev_transfer, 0);
	if (cudaStreamSynchronize(eng->stream_transfer) != cudaSuccess) return -4;
	return 0;
}

int trantor_v41_cuda_engine_run_l1_expert(
	trantor_v41_cuda_engine *eng,
	int64_t dev_off_w1,
	int64_t dev_off_w3,
	int64_t dev_off_w2,
	int dt1,
	int dt3,
	int dt2,
	const int *token_indices,
	const float *token_weights,
	int num_active) {
	if (!eng || !eng->d_l1_arena || !token_indices || !token_weights || num_active <= 0) return -1;
	if (dev_off_w1 < 0 || dev_off_w3 < 0 || dev_off_w2 < 0) return -2;
	if ((size_t)dev_off_w1 >= eng->l1_arena_bytes || (size_t)dev_off_w3 >= eng->l1_arena_bytes || (size_t)dev_off_w2 >= eng->l1_arena_bytes) return -2;
#ifdef V41Q8C_IQ2XXS
	const int H = eng->cfg.hidden_size;
	const int ff = eng->cfg.moe_inter_size;
	int fg = v41m_q8c_fmt(dt1);
	int fu = v41m_q8c_fmt(dt3);
	int fd = v41m_q8c_fmt(dt2);
	cudaStream_t st = eng->stream_compute;

	uint8_t *p1 = eng->d_l1_arena + dev_off_w1;
	uint8_t *p3 = eng->d_l1_arena + dev_off_w3;
	uint8_t *p2 = eng->d_l1_arena + dev_off_w2;

	if (num_active == 1 && token_indices[0] == 0) {
		k_v41m_set_l1_ptrs_and_wt1<<<1, 1, 0, st>>>(eng->d_l1_ptrs, p1, p3, p2, eng->d_l1_tok_wts, token_weights[0], 1);
		int hr_fmt = 0x1000 | fg | (fu << 4) | (fd << 8);
		int hr_rc = trantor_v41_hr_try_moe_res ? trantor_v41_hr_try_moe_res(
			(void *)st, hr_fmt,
			(const uint8_t *const *)&eng->d_l1_ptrs[0],
			(const uint8_t *const *)&eng->d_l1_ptrs[1],
			(const uint8_t *const *)&eng->d_l1_ptrs[2],
			H, ff, 1, 1, 1,
			eng->d_attn_norm_out, eng->d_l1_tok_ids, eng->d_l1_tok_wts,
			eng->d_l1_qd, eng->d_l1_qq, eng->d_l1_h, eng->d_l1_hqd, eng->d_l1_hqq, eng->d_l1_expert_out,
			eng->hostiq_swiglu_limit) : 0;
		if (hr_rc <= 0) {
			cudaStream_t prev = g_stream;
			g_stream = st;
			int rc = v41m_mmid_launch_pt(
				fg, fu, fd,
				(const uint8_t *const *)&eng->d_l1_ptrs[0],
				(const uint8_t *const *)&eng->d_l1_ptrs[1],
				(const uint8_t *const *)&eng->d_l1_ptrs[2],
				H, ff, 1, 1, 1,
				eng->d_attn_norm_out, eng->d_l1_tok_ids, eng->d_l1_tok_wts, eng->hostiq_swiglu_limit,
				eng->d_l1_qd, eng->d_l1_qq, eng->d_l1_h, eng->d_l1_hqd, eng->d_l1_hqq, eng->d_l1_expert_out);
			g_stream = prev;
			if (rc != 0) return -3;
		}
		k_v41m_add_vec<<<(H + 255) / 256, 256, 0, st>>>(eng->d_l1_routed_out, eng->d_l1_expert_out, H);
		return cudaGetLastError() == cudaSuccess ? 0 : -4;
	}

	k_v41m_set_l1_ptrs_and_wt1<<<1, 1, 0, st>>>(eng->d_l1_ptrs, p1, p3, p2, nullptr, 0.0f, 0);
	if (eng->l1_ring_pos >= 512 && (eng->l1_ring_pos & 511) == 0) {
		cudaStreamSynchronize(st);
	}
	size_t ring_off = (size_t)(eng->l1_ring_pos & 511) * eng->l1_max_t;
	eng->l1_ring_pos++;
	int *h_idx = eng->h_l1_tok_idx + ring_off;
	float *h_wts = eng->h_l1_tok_wts + ring_off;
	int *d_idx = eng->d_l1_tok_idx + ring_off;
	float *d_wts = eng->d_l1_tok_wts + ring_off;
	memcpy(h_idx, token_indices, (size_t)num_active * sizeof(int));
	memcpy(h_wts, token_weights, (size_t)num_active * sizeof(float));
	if (cudaMemcpyAsync(d_idx, h_idx, (size_t)num_active * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess ||
	    cudaMemcpyAsync(d_wts, h_wts, (size_t)num_active * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
		return -5;
	}
	long long total = (long long)num_active * H;
	k_v41m_gather_rows<<<(int)((total + 255) / 256), 256, 0, st>>>(eng->d_attn_norm_out, d_idx, eng->d_l1_x_sub, num_active, H);
	cudaStream_t prev = g_stream;
	g_stream = st;
	int rc = v41m_mmid_launch_pt(
		fg, fu, fd,
		(const uint8_t *const *)&eng->d_l1_ptrs[0],
		(const uint8_t *const *)&eng->d_l1_ptrs[1],
		(const uint8_t *const *)&eng->d_l1_ptrs[2],
		H, ff, 1, num_active, 1,
		eng->d_l1_x_sub, eng->d_l1_tok_ids, d_wts, eng->hostiq_swiglu_limit,
		eng->d_l1_qd, eng->d_l1_qq, eng->d_l1_h, eng->d_l1_hqd, eng->d_l1_hqq, eng->d_l1_expert_out);
	g_stream = prev;
	if (rc != 0) return -3;
	k_v41m_scatter_add_rows<<<(int)((total + 255) / 256), 256, 0, st>>>(eng->d_l1_expert_out, d_idx, eng->d_l1_routed_out, num_active, H);
	return cudaGetLastError() == cudaSuccess ? 0 : -6;
#else
	(void)dt1; (void)dt3; (void)dt2;
	return -7;
#endif
}

int trantor_v41_cuda_engine_run_hostiq_expert(
	trantor_v41_cuda_engine *eng,
	const uint8_t *w1_raw,
	const uint8_t *w3_raw,
	const uint8_t *w2_raw,
	int fmt_w1,
	int fmt_w3,
	int fmt_w2,
	int64_t rb_w1,
	int64_t rb_w3,
	int64_t rb_w2,
	const int *token_indices,
	const float *token_weights,
	int num_active) {
	if (!eng || !w1_raw || !w3_raw || !w2_raw || !token_indices || !token_weights || num_active <= 0) return -1;
	if (!eng->h_tiered_qx || !eng->h_moe_out) return -2;

	const int H = eng->cfg.hidden_size;
	const int ff = eng->cfg.moe_inter_size;
	const int nb_h = H / 256;
	const int nb_ff = ff / 256;
	const int nworkers = eng->hostiq_nworkers > 0 ? eng->hostiq_nworkers : 16;
	const int chunk_rows = (num_active == 1) ? 64 : 256;
	const hostiq_q8k *q_x = (const hostiq_q8k *)eng->h_tiered_qx;

	static hostiq_q8k *s_tqh = nullptr;
	static size_t s_tqh_cap = 0;
	static float *s_tgate = nullptr, *s_tup = nullptr, *s_tdn = nullptr;
	static size_t s_tff_cap = 0, s_tdn_cap = 0;
	static hostiq_q8k_task *s_ttasks = nullptr;
	static int s_ttasks_cap = 0;
	static hostiq_q8k_batch_task *s_tbtasks = nullptr;
	static int s_tbtasks_cap = 0;

	size_t need_qh = (size_t)num_active * nb_ff;
	size_t need_ff = (size_t)num_active * ff;
	size_t need_dn = (size_t)num_active * H;
	int ff_chunks = (ff + chunk_rows - 1) / chunk_rows;
	int h_chunks = (H + chunk_rows - 1) / chunk_rows;
	int max_tasks = num_active * (ff_chunks * 2 > h_chunks ? ff_chunks * 2 : h_chunks);
	if (need_qh > s_tqh_cap) { free(s_tqh); s_tqh = (hostiq_q8k *)malloc(need_qh * sizeof(hostiq_q8k)); s_tqh_cap = s_tqh ? need_qh : 0; }
	if (need_ff > s_tff_cap) { free(s_tgate); free(s_tup); s_tgate = (float *)malloc(need_ff * sizeof(float)); s_tup = (float *)malloc(need_ff * sizeof(float)); s_tff_cap = (s_tgate && s_tup) ? need_ff : 0; }
	if (need_dn > s_tdn_cap) { free(s_tdn); s_tdn = (float *)malloc(need_dn * sizeof(float)); s_tdn_cap = s_tdn ? need_dn : 0; }
	if (max_tasks > s_ttasks_cap) { free(s_ttasks); s_ttasks = (hostiq_q8k_task *)malloc((size_t)max_tasks * sizeof(hostiq_q8k_task)); s_ttasks_cap = s_ttasks ? max_tasks : 0; }
	if (max_tasks > s_tbtasks_cap) { free(s_tbtasks); s_tbtasks = (hostiq_q8k_batch_task *)malloc((size_t)max_tasks * sizeof(hostiq_q8k_batch_task)); s_tbtasks_cap = s_tbtasks ? max_tasks : 0; }
	if (!s_tqh || !s_tgate || !s_tup || !s_tdn || !s_ttasks || !s_tbtasks) return -3;

	int isa1 = v41m_hostiq_isa(fmt_w1);
	int isa3 = v41m_hostiq_isa(fmt_w3);
	int isa2 = v41m_hostiq_isa(fmt_w2);

	if (num_active == 1) {
		int ntasks = 0;
		const hostiq_q8k *qt = q_x + (size_t)token_indices[0] * nb_h;
		for (int lo = 0; lo < ff; lo += chunk_rows) {
			int hi = lo + chunk_rows < ff ? lo + chunk_rows : ff;
			s_ttasks[ntasks++] = hostiq_q8k_task{fmt_w1, isa1, w1_raw, rb_w1, nb_h, qt, lo, hi, s_tgate + lo};
			s_ttasks[ntasks++] = hostiq_q8k_task{fmt_w3, isa3, w3_raw, rb_w3, nb_h, qt, lo, hi, s_tup + lo};
		}
		hostiq_q8k_run_batch(nworkers, s_ttasks, ntasks, 1);
	} else {
		int nbtasks = 0;
		for (int base = 0; base < num_active; base += HOSTIQ_MAX_BATCH) {
			int nq = num_active - base;
			if (nq > HOSTIQ_MAX_BATCH) nq = HOSTIQ_MAX_BATCH;
			for (int lo = 0; lo < ff; lo += chunk_rows) {
				int hi = lo + chunk_rows < ff ? lo + chunk_rows : ff;
				hostiq_q8k_batch_task t1 = {};
				t1.fmt = fmt_w1; t1.isa = isa1; t1.raw = w1_raw; t1.row_bytes = rb_w1;
				t1.nblk = nb_h; t1.nq = nq; t1.lo = lo; t1.hi = hi;
				hostiq_q8k_batch_task t3 = {};
				t3.fmt = fmt_w3; t3.isa = isa3; t3.raw = w3_raw; t3.row_bytes = rb_w3;
				t3.nblk = nb_h; t3.nq = nq; t3.lo = lo; t3.hi = hi;
				for (int j = 0; j < nq; ++j) {
					int tidx = token_indices[base + j];
					const hostiq_q8k *qt = q_x + (size_t)tidx * nb_h;
					t1.qs[j] = qt;
					t1.ys[j] = s_tgate + (size_t)(base + j) * ff + lo;
					t3.qs[j] = qt;
					t3.ys[j] = s_tup + (size_t)(base + j) * ff + lo;
				}
				s_tbtasks[nbtasks++] = t1;
				s_tbtasks[nbtasks++] = t3;
			}
		}
		hostiq_q8k_run_batch_multi(nworkers, s_tbtasks, nbtasks, 1);
	}

	hostiq_swiglu_q8c_rows(s_tgate, s_tup, s_tgate, num_active, ff, eng->hostiq_swiglu_limit);
	hostiq_quantize_q8k_rows(s_tgate, s_tqh, num_active, ff);

	if (num_active == 1) {
		int ntasks = 0;
		for (int lo = 0; lo < H; lo += chunk_rows) {
			int hi = lo + chunk_rows < H ? lo + chunk_rows : H;
			s_ttasks[ntasks++] = hostiq_q8k_task{fmt_w2, isa2, w2_raw, rb_w2, nb_ff, s_tqh, lo, hi, s_tdn + lo};
		}
		hostiq_q8k_run_batch(nworkers, s_ttasks, ntasks, 1);
	} else {
		int nbtasks = 0;
		for (int base = 0; base < num_active; base += HOSTIQ_MAX_BATCH) {
			int nq = num_active - base;
			if (nq > HOSTIQ_MAX_BATCH) nq = HOSTIQ_MAX_BATCH;
			for (int lo = 0; lo < H; lo += chunk_rows) {
				int hi = lo + chunk_rows < H ? lo + chunk_rows : H;
				hostiq_q8k_batch_task t2 = {};
				t2.fmt = fmt_w2; t2.isa = isa2; t2.raw = w2_raw; t2.row_bytes = rb_w2;
				t2.nblk = nb_ff; t2.nq = nq; t2.lo = lo; t2.hi = hi;
				for (int j = 0; j < nq; ++j) {
					t2.qs[j] = s_tqh + (size_t)(base + j) * nb_ff;
					t2.ys[j] = s_tdn + (size_t)(base + j) * H + lo;
				}
				s_tbtasks[nbtasks++] = t2;
			}
		}
		hostiq_q8k_run_batch_multi(nworkers, s_tbtasks, nbtasks, 1);
	}

	for (int i = 0; i < num_active; ++i) {
		int tidx = token_indices[i];
		float w = token_weights[i];
		float *ot = eng->h_moe_out + (size_t)tidx * H;
		const float *dp = s_tdn + (size_t)i * H;
		for (int d = 0; d < H; ++d) {
			ot[d] += w * dp[d];
		}
	}
	return 0;
}

int trantor_v41_cuda_engine_register_tiered_moe(
	trantor_v41_cuda_engine *eng,
	trantor_v41_tiered_moe_fn fn,
	void *ctx) {
	if (!eng) return -1;
	eng->tiered_moe_fn = fn;
	eng->tiered_moe_ctx = ctx;
	return 0;
}

int trantor_v41_eng_moe_layer(
	trantor_v41_cuda_engine *eng,
	int layer_idx,
	int num_tokens) {
	if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || num_tokens <= 0) return -1;
	const trantor_v41_engine_cfg &cfg = eng->cfg;
	trantor_v41_layer_weights &lw = eng->layers[layer_idx];
	const int H = cfg.hidden_size;
	const int E = cfg.num_experts;
	const int K = cfg.top_k > 0 ? cfg.top_k : 6;
	const int ff = cfg.moe_inter_size;
	const int shared_I = cfg.shared_inter_size;
	cudaStream_t st = eng->stream_compute;

	uint8_t *sc = (uint8_t *)eng->d_scratch;
	auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~255u; };
	size_t off = 0;

	float *d_mixes = (float *)(sc + off);
	off += align256((size_t)num_tokens * 24 * sizeof(float));
	float *d_pre = (float *)(sc + off);
	off += align256((size_t)num_tokens * 4 * sizeof(float));

	float *d_ffn_in = eng->d_attn_norm_out;
	if (lw.mhc_ffn_mixes.data) {
		int mix_dtype = lw.mhc_ffn_mixes.dtype;
		int norm_dtype = lw.ffn_norm.data ? lw.ffn_norm.dtype : cfg.weight_dtype;
		if (!lw.mhc_transposed && mix_dtype == 1 && (H & 7) == 0 && ((((uintptr_t)lw.mhc_ffn_mixes.data) & 15) == 0)) {
			if (num_tokens == 1) {
				if (!trantor_v41_hr_try_mhc || trantor_v41_hr_try_mhc(
						(void *)st, eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
						lw.mhc_ffn_mixes.data, lw.ffn_norm.data, eng->d_mhc_carry_pre, d_mixes,
						d_ffn_in, H, cfg.rms_norm_eps, norm_dtype) <= 0) {
					k_v41e_mhc_pre_t1_p1<<<25, 256, 0, st>>>(
						eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
						lw.mhc_ffn_mixes.data, lw.ffn_norm.data, eng->d_mhc_carry_pre, d_mixes,
						d_ffn_in, H, cfg.rms_norm_eps, norm_dtype);
				}
				k_v41e_mhc_pre_t1_p2<<<1, 32, 0, st>>>(
					d_mixes, (const float *)lw.mhc_ffn_scale.data, (const float *)lw.mhc_ffn_base.data,
					eng->d_mhc_carry_pre, eng->d_mhc_post_buf, eng->d_mhc_comb_buf,
					cfg.hc_sinkhorn_iters, cfg.hc_eps);
			} else {
				k_v41e_mhc_pre_fused<<<num_tokens, 256, 0, st>>>(
					eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
					lw.mhc_ffn_mixes.data, (const float *)lw.mhc_ffn_scale.data, (const float *)lw.mhc_ffn_base.data,
					lw.ffn_norm.data, eng->d_mhc_carry_pre, eng->d_mhc_post_buf, eng->d_mhc_comb_buf,
					d_ffn_in, num_tokens, H, cfg.rms_norm_eps,
					cfg.hc_sinkhorn_iters, cfg.hc_eps, norm_dtype);
			}
		} else {
			k_v41m_mhc_flat_proj<<<num_tokens, 256, 0, st>>>(
				eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
				lw.mhc_ffn_mixes, d_mixes, num_tokens, H, lw.mhc_transposed, cfg.rms_norm_eps);
			int split_blocks = (num_tokens + 63) / 64;
			k_v41m_mhc_split_sinkhorn<<<split_blocks, 64, 0, st>>>(
				d_mixes, (const float *)lw.mhc_ffn_scale.data, (const float *)lw.mhc_ffn_base.data,
				d_pre, eng->d_mhc_post_buf, eng->d_mhc_comb_buf,
				num_tokens, cfg.hc_sinkhorn_iters, cfg.hc_eps);
			k_v41m_mhc_pre_collapse_norm<<<num_tokens, 256, 0, st>>>(
				eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
				eng->d_mhc_carry_pre, lw.ffn_norm, d_ffn_in, num_tokens, H, cfg.rms_norm_eps);
			cudaMemcpyAsync(eng->d_mhc_carry_pre, d_pre, (size_t)num_tokens * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st);
		}
	} else if (lw.ffn_norm.data) {
		k_v41m_rmsnorm<<<num_tokens, 256, 0, st>>>(
			eng->d_streams[0], lw.ffn_norm, d_ffn_in, num_tokens, H, cfg.rms_norm_eps, 1);
	} else {
		cudaMemcpyAsync(d_ffn_in, eng->d_streams[0], (size_t)num_tokens * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
	}

	float *d_routed_out = (float *)(sc + off);
	off += align256((size_t)num_tokens * H * sizeof(float));
	float *d_shared_gate = (float *)(sc + off);
	off += align256((size_t)num_tokens * (shared_I > 0 ? shared_I : 1) * sizeof(float));
	float *d_shared_up = (float *)(sc + off);
	off += align256((size_t)num_tokens * (shared_I > 0 ? shared_I : 1) * sizeof(float));

	float *d_router_logits = (float *)(sc + off);
	off += align256((size_t)num_tokens * (E > 0 ? E : 1) * sizeof(float));
	int *d_topk_ids = (int *)(sc + off);
	off += align256((size_t)num_tokens * K * sizeof(int));
	float *d_topk_wts = (float *)(sc + off);
	off += align256((size_t)num_tokens * K * sizeof(float));
#ifdef TRANTOR_V41_PREFILL_MMQ_CUH
	float *d_rowf = (float *)(sc + off);
	off += align256((size_t)num_tokens * K * sizeof(float));
	float *d_wtf = (float *)(sc + off);
	off += align256((size_t)num_tokens * K * sizeof(float));
	float *d_routed_tmp = (float *)(sc + off);
	if (!lw.is_resident && num_tokens > 16) {
		off += align256((size_t)num_tokens * H * sizeof(float));
	}
#endif

	if (E > 0 && lw.router_w.data) {
		v41m_launch_linear(st, d_ffn_in, lw.router_w, d_router_logits, num_tokens, E, H, 1.0f);
		int has_bias = lw.router_bias.data != nullptr ? 1 : 0;
		float route_scale = cfg.route_scale > 0.0f ? cfg.route_scale : 1.0f;
#ifdef V41RT_LANES
		unsigned *d_status = (unsigned *)(sc + off);
		off += align256((size_t)num_tokens * 4 * sizeof(unsigned));
		const dim3 rblock(V41RT_LANES, V41RT_ROWS);
		const unsigned rgrid = (unsigned)((num_tokens + V41RT_ROWS - 1) / V41RT_ROWS);
		k_v41_router_argmax_topk<<<rgrid, rblock, 0, st>>>(
			d_router_logits, (const float *)lw.router_bias.data, nullptr,
			(unsigned *)d_topk_ids, d_topk_wts, d_status,
			num_tokens, E, K, 1, has_bias, 0, route_scale);
#else
		const dim3 rblock(32, 4);
		const unsigned rgrid = (unsigned)((num_tokens + 3) / 4);
		k_v41m_router_topk<<<rgrid, rblock, 0, st>>>(
			d_router_logits, (const float *)lw.router_bias.data,
			d_topk_ids, d_topk_wts,
			num_tokens, E, K, has_bias, route_scale);
#endif
	}

	if (lw.is_resident) {
		v41m_launch_shared_expert(st, lw, d_ffn_in, eng->d_hidden, d_shared_gate, d_shared_up, num_tokens, H, shared_I, eng->hostiq_swiglu_limit);
		if (E > 0 && lw.d_expert_w1 && lw.d_expert_w3 && lw.d_expert_w2) {
			int dt1 = (lw.expert_dtype & 0x1000000) ? (lw.expert_dtype & 0xFF) : lw.expert_dtype;
			int dt3 = (lw.expert_dtype & 0x1000000) ? ((lw.expert_dtype >> 8) & 0xFF) : lw.expert_dtype;
			int dt2 = (lw.expert_dtype & 0x1000000) ? ((lw.expert_dtype >> 16) & 0xFF) : lw.expert_dtype;
			int fg = v41m_q8c_fmt(dt1);
			int fu = v41m_q8c_fmt(dt3);
			int fd = v41m_q8c_fmt(dt2);
			int fmt = 0x1000 | fg | (fu << 4) | (fd << 8);
			int mmq_done = 0;
#ifdef TRANTOR_V41_PREFILL_MMQ_CUH
			if (num_tokens > 16) {
				if (v41m_run_prefill_mmq_resident(eng, lw, d_ffn_in, d_topk_ids, d_topk_wts, d_routed_out, num_tokens, H, ff, K, E, fmt) == 0) {
					mmq_done = 1;
				}
			}
#endif
			if (!mmq_done) {
#ifdef V41Q8C_IQ2XXS
				int nb = H / 256;
				int nbf = ff / 256;
				float *d_qd = (float *)(sc + off);
				off += align256((size_t)num_tokens * nb * sizeof(float));
				signed char *d_qq = (signed char *)(sc + off);
				off += align256((size_t)num_tokens * H * sizeof(signed char));
				float *d_h = (float *)(sc + off);
				off += align256((size_t)num_tokens * K * ff * sizeof(float));
				float *d_hqd = (float *)(sc + off);
				off += align256((size_t)num_tokens * K * nbf * sizeof(float));
				signed char *d_hqq = (signed char *)(sc + off);
				int hr_rc = trantor_v41_hr_try_moe_res ? trantor_v41_hr_try_moe_res(
					(void *)st, fmt,
					(const uint8_t *const *)lw.d_expert_w1,
					(const uint8_t *const *)lw.d_expert_w3,
					(const uint8_t *const *)lw.d_expert_w2,
					H, ff, K, num_tokens, E,
					d_ffn_in, d_topk_ids, d_topk_wts,
					d_qd, d_qq, d_h, d_hqd, d_hqq, d_routed_out,
					eng->hostiq_swiglu_limit) : 0;
				if (hr_rc <= 0) {
					cudaStream_t prev = g_stream;
					g_stream = st;
					int rc = v41m_mmid_launch_pt(
						fg, fu, fd,
						(const uint8_t *const *)lw.d_expert_w1,
						(const uint8_t *const *)lw.d_expert_w3,
						(const uint8_t *const *)lw.d_expert_w2,
						H, ff, K, num_tokens, E,
						d_ffn_in, d_topk_ids, d_topk_wts, eng->hostiq_swiglu_limit,
						d_qd, d_qq, d_h, d_hqd, d_hqq, d_routed_out);
					g_stream = prev;
					if (rc != 0) return -3;
				}
#else
				cudaMemsetAsync(d_routed_out, 0, (size_t)num_tokens * H * sizeof(float), st);
#endif
			}
			long long total_h = (long long)num_tokens * H;
			k_v41m_add_vec<<<(int)((total_h + 255) / 256), 256, 0, st>>>(eng->d_hidden, d_routed_out, total_h);
		}
	} else if (eng->tiered_moe_fn && eng->h_moe_act && eng->h_moe_out && E > 0) {
		size_t act_bytes = (size_t)num_tokens * H * sizeof(float);
		size_t pairs = (size_t)num_tokens * K;
		if (act_bytes > eng->h_moe_buf_bytes || v41m_ensure_hybrid_host_bufs(eng, pairs) != 0) {
			return -4;
		}
		cudaEventRecord(eng->ev_compute, st);
		cudaStreamWaitEvent(eng->stream_transfer, eng->ev_compute, 0);
		cudaMemcpyAsync(eng->h_moe_act, d_ffn_in, act_bytes, cudaMemcpyDeviceToHost, eng->stream_transfer);
		cudaMemcpyAsync(g_v41m_host.h_topk_ids, d_topk_ids, pairs * sizeof(int), cudaMemcpyDeviceToHost, eng->stream_transfer);
		cudaMemcpyAsync(g_v41m_host.h_topk_wts, d_topk_wts, pairs * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_transfer);

		v41m_launch_shared_expert(st, lw, d_ffn_in, eng->d_hidden, d_shared_gate, d_shared_up, num_tokens, H, shared_I, eng->hostiq_swiglu_limit);
		if (eng->d_l1_routed_out) {
			cudaMemsetAsync(eng->d_l1_routed_out, 0, act_bytes, st);
		}

		cudaError_t terr = cudaStreamSynchronize(eng->stream_transfer);
		if (terr != cudaSuccess) {
			fprintf(stderr, "trantor_v41_moe: tiered layer=%d stream_transfer sync failed cuda=%s\n", layer_idx, cudaGetErrorString(terr));
			return -5;
		}
		memset(eng->h_moe_out, 0, act_bytes);
		size_t need_qx = (size_t)num_tokens * (size_t)(H / 256);
		if (need_qx > eng->h_tiered_qx_cap) {
			free(eng->h_tiered_qx);
			eng->h_tiered_qx = malloc(need_qx * sizeof(hostiq_q8k));
			eng->h_tiered_qx_cap = eng->h_tiered_qx ? need_qx : 0;
		}
		if (!eng->h_tiered_qx) return -6;
		hostiq_quantize_q8k_rows(eng->h_moe_act, (hostiq_q8k *)eng->h_tiered_qx, num_tokens, H);

		int has_gpu = 0, has_cpu = 0;
		int trc = eng->tiered_moe_fn(
			eng->tiered_moe_ctx, layer_idx, num_tokens, K,
			eng->h_moe_act, g_v41m_host.h_topk_ids, g_v41m_host.h_topk_wts,
			eng->h_moe_out, &has_gpu, &has_cpu);
		if (trc != 0) return -6;

		long long total_h = (long long)num_tokens * H;
		if (has_gpu && eng->d_l1_routed_out) {
			k_v41m_add_vec<<<(int)((total_h + 255) / 256), 256, 0, st>>>(eng->d_hidden, eng->d_l1_routed_out, total_h);
		}
		if (has_cpu) {
			cudaMemcpyAsync(d_routed_out, eng->h_moe_out, act_bytes, cudaMemcpyHostToDevice, eng->stream_transfer);
			cudaEventRecord(eng->ev_transfer, eng->stream_transfer);
			cudaStreamWaitEvent(st, eng->ev_transfer, 0);
			cudaStreamSynchronize(eng->stream_transfer);
			k_v41m_add_vec<<<(int)((total_h + 255) / 256), 256, 0, st>>>(eng->d_hidden, d_routed_out, total_h);
		}
	} else {
		int staged_done = 0;
#ifdef TRANTOR_V41_PREFILL_MMQ_CUH
		if (num_tokens > 16 && eng->d_prefill_stage && lw.host_experts && E > 0) {
			if (v41m_run_prefill_mmq_staged(eng, lw, layer_idx, d_ffn_in, d_topk_ids, d_topk_wts, d_rowf, d_wtf, d_routed_tmp, d_routed_out, d_shared_gate, d_shared_up, num_tokens, H, ff, shared_I, K, E) == 0) {
				staged_done = 1;
				long long total_h = (long long)num_tokens * H;
				k_v41m_add_vec<<<(int)((total_h + 255) / 256), 256, 0, st>>>(eng->d_hidden, d_routed_out, total_h);
			}
		}
#endif
		if (!staged_done && eng->hostiq_fn && eng->h_moe_act && eng->h_moe_out && E > 0) {
			size_t act_bytes = (size_t)num_tokens * H * sizeof(float);
			size_t pairs = (size_t)num_tokens * K;
			if (act_bytes > eng->h_moe_buf_bytes || v41m_ensure_hybrid_host_bufs(eng, pairs) != 0) {
				return -4;
			}
			cudaEventRecord(eng->ev_compute, st);
			cudaStreamWaitEvent(eng->stream_transfer, eng->ev_compute, 0);
			cudaMemcpyAsync(eng->h_moe_act, d_ffn_in, act_bytes, cudaMemcpyDeviceToHost, eng->stream_transfer);
			cudaMemcpyAsync(g_v41m_host.h_topk_ids, d_topk_ids, pairs * sizeof(int), cudaMemcpyDeviceToHost, eng->stream_transfer);
			cudaMemcpyAsync(g_v41m_host.h_topk_wts, d_topk_wts, pairs * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_transfer);

			v41m_launch_shared_expert(st, lw, d_ffn_in, eng->d_hidden, d_shared_gate, d_shared_up, num_tokens, H, shared_I, eng->hostiq_swiglu_limit);

			cudaError_t terr = cudaStreamSynchronize(eng->stream_transfer);
			if (terr != cudaSuccess) {
				fprintf(stderr, "trantor_v41_moe: layer=%d stream_transfer sync failed cuda=%s\n", layer_idx, cudaGetErrorString(terr));
				return -5;
			}
			int hrc = eng->hostiq_fn(
				eng->hostiq_ctx, layer_idx, num_tokens,
				eng->h_moe_act, g_v41m_host.h_topk_ids, g_v41m_host.h_topk_wts, eng->h_moe_out);
			if (hrc != 0) return -6;

			cudaMemcpyAsync(d_routed_out, eng->h_moe_out, act_bytes, cudaMemcpyHostToDevice, eng->stream_transfer);
			cudaEventRecord(eng->ev_transfer, eng->stream_transfer);
			cudaStreamWaitEvent(st, eng->ev_transfer, 0);
			cudaStreamSynchronize(eng->stream_transfer);
			long long total_h = (long long)num_tokens * H;
			k_v41m_add_vec<<<(int)((total_h + 255) / 256), 256, 0, st>>>(eng->d_hidden, d_routed_out, total_h);
		} else if (!staged_done) {
			v41m_launch_shared_expert(st, lw, d_ffn_in, eng->d_hidden, d_shared_gate, d_shared_up, num_tokens, H, shared_I, eng->hostiq_swiglu_limit);
		}
	}

	long long total_h = (long long)num_tokens * H;
	if (lw.mhc_ffn_mixes.data) {
		k_v41m_mhc_post_mix<<<(int)((total_h + 255) / 256), 256, 0, st>>>(
			eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3],
			eng->d_hidden, eng->d_mhc_post_buf, eng->d_mhc_comb_buf, num_tokens, H);
	} else {
		k_v41m_add_vec<<<(int)((total_h + 255) / 256), 256, 0, st>>>(eng->d_streams[0], eng->d_hidden, total_h);
	}
	return cudaGetLastError() == cudaSuccess ? 0 : -7;
}

static int g_v41m_graph_captured_pos = -1;

int trantor_v41_eng_decode_graph_invalidate(trantor_v41_cuda_engine *eng) {
	if (!eng) return -1;
	if (eng->decode_graph_exec) {
		cudaGraphExecDestroy(eng->decode_graph_exec);
		eng->decode_graph_exec = nullptr;
	}
	if (eng->decode_graph) {
		cudaGraphDestroy(eng->decode_graph);
		eng->decode_graph = nullptr;
	}
	eng->decode_graph_valid = 0;
	g_v41m_graph_captured_pos = -1;
	return 0;
}

int trantor_v41_eng_decode_resident_capture(
	trantor_v41_cuda_engine *eng,
	int pos) {
	if (!eng || pos < 0 || pos >= eng->cfg.max_seq_len) return -1;
	int resident_end = 0;
	while (resident_end < eng->cfg.num_layers && eng->layers[resident_end].is_resident) {
		resident_end++;
	}
	if (resident_end == 0) return 0;

	trantor_v41_eng_decode_graph_invalidate(eng);

	cudaStream_t st = eng->stream_compute;
	if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
		return -2;
	}
	int rc = trantor_v41_eng_embed_tokens(eng, eng->d_token_ids, 1);
	for (int l = 0; rc == 0 && l < resident_end; ++l) {
		rc = trantor_v41_eng_mhc_pre(eng, l, 1);
		if (rc == 0) rc = trantor_v41_eng_attn_layer(eng, l, 1, pos);
		if (rc == 0) rc = trantor_v41_eng_moe_layer(eng, l, 1);
	}
	cudaGraph_t graph = nullptr;
	cudaError_t end_err = cudaStreamEndCapture(st, &graph);
	if (rc != 0 || end_err != cudaSuccess || !graph) {
		if (graph) cudaGraphDestroy(graph);
		return -3;
	}
	cudaGraphExec_t exec = nullptr;
	if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
		cudaGraphDestroy(graph);
		return -4;
	}
	eng->decode_graph = graph;
	eng->decode_graph_exec = exec;
	eng->decode_graph_valid = 1;
	g_v41m_graph_captured_pos = pos;
	return 0;
}

int trantor_v41_eng_decode_resident_launch(
	trantor_v41_cuda_engine *eng,
	int32_t token_id,
	int pos) {
	if (!eng || pos < 0 || pos >= eng->cfg.max_seq_len) return -1;
	int resident_end = 0;
	while (resident_end < eng->cfg.num_layers && eng->layers[resident_end].is_resident) {
		resident_end++;
	}
	if (cudaMemcpyAsync(eng->d_token_ids, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
		return -2;
	}
	if (resident_end > 0) {
		if (!eng->decode_graph_valid || g_v41m_graph_captured_pos != pos) {
			int rc = trantor_v41_eng_decode_resident_capture(eng, pos);
			if (rc != 0) return rc;
		}
		if (cudaGraphLaunch(eng->decode_graph_exec, eng->stream_compute) != cudaSuccess) {
			return -3;
		}
	} else {
		int rc = trantor_v41_eng_embed_tokens(eng, eng->d_token_ids, 1);
		if (rc != 0) return rc;
	}
	for (int l = resident_end; l < eng->cfg.num_layers; ++l) {
		int rc = trantor_v41_eng_mhc_pre(eng, l, 1);
		if (rc != 0) return rc;
		rc = trantor_v41_eng_attn_layer(eng, l, 1, pos);
		if (rc != 0) return rc;
		rc = trantor_v41_eng_moe_layer(eng, l, 1);
		if (rc != 0) return rc;
	}
	return 0;
}

static uint16_t v41_hr_f32_to_bf16(float v) {
	uint32_t u = 0;
	memcpy(&u, &v, sizeof(u));
	u += 0x7fffu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static int v41_hr_cmp_f32(const float *ref, const float *cand, int n, double *max_diff) {
	for (int i = 0; i < n; ++i) {
		if (!isfinite(ref[i]) || !isfinite(cand[i])) {
			*max_diff = INFINITY;
			return 0;
		}
		double d = fabs((double)ref[i] - (double)cand[i]);
		if (d > *max_diff) *max_diff = d;
	}
	return 0;
}

int trantor_v41_hr_eval_slot(
	int slot,
	int iters,
	double *out_max_abs_diff,
	double *out_base_us,
	double *out_cand_us,
	char *err_buf,
	int err_cap) {
	if (err_buf && err_cap > 0) err_buf[0] = '\0';
	if (out_max_abs_diff) *out_max_abs_diff = 0.0;
	if (out_base_us) *out_base_us = 0.0;
	if (out_cand_us) *out_cand_us = 0.0;
	if (iters <= 0) iters = 10;
	if (iters > 100) iters = 100;
	const int warmup = 2;

	cudaStream_t st = nullptr;
	cudaEvent_t ev0 = nullptr, ev1 = nullptr;
	if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
	    cudaEventCreate(&ev0) != cudaSuccess ||
	    cudaEventCreate(&ev1) != cudaSuccess) {
		if (ev1) cudaEventDestroy(ev1);
		if (ev0) cudaEventDestroy(ev0);
		if (st) cudaStreamDestroy(st);
		if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "cuda stream/event create failed");
		return -1;
	}

	int rc = 0;
	double max_diff = 0.0;
	float base_ms = 0.0f, cand_ms = 0.0f;

	if (slot == 0) {
#ifdef TRANTOR_V41_HAS_ATTN_MHC
		const int H = 4096;
		const float rms_eps = 1e-6f;
		const int norm_dtype = 1;
		size_t stream_bytes = (size_t)H * sizeof(float);
		size_t wmix_elems = (size_t)24 * 4 * H;
		size_t wmix_bytes = wmix_elems * sizeof(uint16_t);
		size_t norm_bytes = (size_t)H * sizeof(uint16_t);
		size_t tmp_bytes = 25 * sizeof(float);

		float *h_s0 = (float *)malloc(stream_bytes);
		float *h_s1 = (float *)malloc(stream_bytes);
		float *h_s2 = (float *)malloc(stream_bytes);
		float *h_s3 = (float *)malloc(stream_bytes);
		uint16_t *h_wmix = (uint16_t *)malloc(wmix_bytes);
		uint16_t *h_norm = (uint16_t *)malloc(norm_bytes);
		float h_carry[4] = {0.25f, 0.25f, 0.25f, 0.25f};
		float h_ref_tmp[25], h_cand_tmp[25];
		float *h_ref_out = (float *)malloc(stream_bytes);
		float *h_cand_out = (float *)malloc(stream_bytes);

		float *d_s0 = nullptr, *d_s1 = nullptr, *d_s2 = nullptr, *d_s3 = nullptr;
		uint16_t *d_wmix = nullptr, *d_norm = nullptr;
		float *d_carry = nullptr, *d_tmp = nullptr, *d_out = nullptr;

		if (!h_s0 || !h_s1 || !h_s2 || !h_s3 || !h_wmix || !h_norm || !h_ref_out || !h_cand_out) {
			rc = -2;
			if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "host oom in mhc eval");
		} else {
			for (int i = 0; i < H; ++i) {
				h_s0[i] = 0.05f * sinf((float)i * 0.013f + 0.1f);
				h_s1[i] = 0.05f * cosf((float)i * 0.017f + 0.2f);
				h_s2[i] = 0.05f * sinf((float)i * 0.023f + 0.3f);
				h_s3[i] = 0.05f * cosf((float)i * 0.029f + 0.4f);
				h_norm[i] = v41_hr_f32_to_bf16(0.9f + 0.2f * sinf((float)i * 0.007f));
			}
			for (size_t i = 0; i < wmix_elems; ++i) {
				h_wmix[i] = v41_hr_f32_to_bf16(0.02f * sinf((float)(i & 1023) * 0.031f + (float)(i >> 10) * 0.11f));
			}
			if (fcuda_alloc_status(cudaMalloc(&d_s0, stream_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_s1, stream_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_s2, stream_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_s3, stream_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_wmix, wmix_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_norm, norm_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_carry, 4 * sizeof(float))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_tmp, tmp_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_out, stream_bytes)) != cudaSuccess) {
				rc = -3;
				if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "cudaMalloc failed in mhc eval");
			} else {
				cudaMemcpyAsync(d_s0, h_s0, stream_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_s1, h_s1, stream_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_s2, h_s2, stream_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_s3, h_s3, stream_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_wmix, h_wmix, wmix_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_norm, h_norm, norm_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_carry, h_carry, 4 * sizeof(float), cudaMemcpyHostToDevice, st);
				cudaMemsetAsync(d_tmp, 0, tmp_bytes, st);
				cudaMemsetAsync(d_out, 0, stream_bytes, st);

				for (int it = 0; it < warmup; ++it) {
					k_v41e_mhc_pre_t1_p1<<<25, 256, 0, st>>>(d_s0, d_s1, d_s2, d_s3, d_wmix, d_norm, d_carry, d_tmp, d_out, H, rms_eps, norm_dtype);
				}
				cudaEventRecord(ev0, st);
				for (int it = 0; it < iters; ++it) {
					k_v41e_mhc_pre_t1_p1<<<25, 256, 0, st>>>(d_s0, d_s1, d_s2, d_s3, d_wmix, d_norm, d_carry, d_tmp, d_out, H, rms_eps, norm_dtype);
				}
				cudaEventRecord(ev1, st);
				cudaMemcpyAsync(h_ref_tmp, d_tmp, tmp_bytes, cudaMemcpyDeviceToHost, st);
				cudaMemcpyAsync(h_ref_out, d_out, stream_bytes, cudaMemcpyDeviceToHost, st);
				if (cudaStreamSynchronize(st) != cudaSuccess) {
					rc = -4;
					if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "mhc reference kernel failed");
				} else {
					cudaEventElapsedTime(&base_ms, ev0, ev1);
					cudaMemsetAsync(d_tmp, 0, tmp_bytes, st);
					cudaMemsetAsync(d_out, 0, stream_bytes, st);
					int hrc = 0;
					for (int it = 0; it < warmup; ++it) {
						hrc = trantor_v41_hr_try_mhc_staged ? trantor_v41_hr_try_mhc_staged((void *)st, d_s0, d_s1, d_s2, d_s3, d_wmix, d_norm, d_carry, d_tmp, d_out, H, rms_eps, norm_dtype) : 0;
						if (hrc != 1) break;
					}
					if (hrc != 1) {
						rc = -5;
						if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "mhc candidate launch returned %d", hrc);
					} else {
						cudaEventRecord(ev0, st);
						for (int it = 0; it < iters; ++it) {
							hrc = trantor_v41_hr_try_mhc_staged((void *)st, d_s0, d_s1, d_s2, d_s3, d_wmix, d_norm, d_carry, d_tmp, d_out, H, rms_eps, norm_dtype);
							if (hrc != 1) break;
						}
						cudaEventRecord(ev1, st);
						cudaMemcpyAsync(h_cand_tmp, d_tmp, tmp_bytes, cudaMemcpyDeviceToHost, st);
						cudaMemcpyAsync(h_cand_out, d_out, stream_bytes, cudaMemcpyDeviceToHost, st);
						if (hrc != 1 || cudaStreamSynchronize(st) != cudaSuccess) {
							rc = -6;
							if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "mhc candidate execution failed");
						} else {
							cudaEventElapsedTime(&cand_ms, ev0, ev1);
							v41_hr_cmp_f32(h_ref_tmp, h_cand_tmp, 25, &max_diff);
							v41_hr_cmp_f32(h_ref_out, h_cand_out, H, &max_diff);
						}
					}
				}
			}
		}
		if (d_out) cudaFree(d_out);
		if (d_tmp) cudaFree(d_tmp);
		if (d_carry) cudaFree(d_carry);
		if (d_norm) cudaFree(d_norm);
		if (d_wmix) cudaFree(d_wmix);
		if (d_s3) cudaFree(d_s3);
		if (d_s2) cudaFree(d_s2);
		if (d_s1) cudaFree(d_s1);
		if (d_s0) cudaFree(d_s0);
		free(h_cand_out);
		free(h_ref_out);
		free(h_norm);
		free(h_wmix);
		free(h_s3);
		free(h_s2);
		free(h_s1);
		free(h_s0);
#else
		rc = -10;
		if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "v41 mhc kernels not compiled");
#endif
	} else if (slot == 1) {
#ifdef TRANTOR_V41_HAS_ATTN_MHC
		const int num_tokens = 1;
		const int num_heads = 16;
		const int head_dim = 512;
		const int max_k = 64;
		const float scale = 1.0f / sqrtf((float)head_dim);
		const unsigned int smem = (unsigned int)(max_k + 1) * (unsigned int)sizeof(float);
		size_t q_bytes = (size_t)num_tokens * num_heads * head_dim * sizeof(float);
		size_t kv_bytes = (size_t)max_k * head_dim * sizeof(float);
		size_t idx_bytes = (size_t)max_k * sizeof(int);

		float *h_q = (float *)malloc(q_bytes);
		float *h_kv = (float *)malloc(kv_bytes);
		int *h_idx = (int *)malloc(idx_bytes);
		int h_cnt = max_k;
		float *h_ref_out = (float *)malloc(q_bytes);
		float *h_cand_out = (float *)malloc(q_bytes);

		float *d_q = nullptr, *d_kv = nullptr, *d_out = nullptr;
		int *d_idx = nullptr, *d_cnt = nullptr;

		if (!h_q || !h_kv || !h_idx || !h_ref_out || !h_cand_out) {
			rc = -2;
			if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "host oom in attn eval");
		} else {
			for (size_t i = 0; i < (size_t)num_heads * head_dim; ++i) {
				h_q[i] = 0.1f * sinf((float)i * 0.019f + 0.1f);
			}
			for (size_t i = 0; i < (size_t)max_k * head_dim; ++i) {
				h_kv[i] = 0.1f * cosf((float)i * 0.011f + 0.3f);
			}
			for (int i = 0; i < max_k; ++i) h_idx[i] = i;

			if (fcuda_alloc_status(cudaMalloc(&d_q, q_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_kv, kv_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_idx, idx_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_cnt, sizeof(int))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_out, q_bytes)) != cudaSuccess) {
				rc = -3;
				if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "cudaMalloc failed in attn eval");
			} else {
				cudaMemcpyAsync(d_q, h_q, q_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_kv, h_kv, kv_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_idx, h_idx, idx_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_cnt, &h_cnt, sizeof(int), cudaMemcpyHostToDevice, st);
				cudaMemsetAsync(d_out, 0, q_bytes, st);

				dim3 grid((unsigned int)num_heads, (unsigned int)num_tokens, 1);
				for (int it = 0; it < warmup; ++it) {
					k_v41e_sparse_mla_attn<<<grid, 128, smem, st>>>(d_q, d_kv, d_idx, d_cnt, nullptr, d_out, num_tokens, num_heads, head_dim, max_k, scale, nullptr, 0, 0, nullptr);
				}
				cudaEventRecord(ev0, st);
				for (int it = 0; it < iters; ++it) {
					k_v41e_sparse_mla_attn<<<grid, 128, smem, st>>>(d_q, d_kv, d_idx, d_cnt, nullptr, d_out, num_tokens, num_heads, head_dim, max_k, scale, nullptr, 0, 0, nullptr);
				}
				cudaEventRecord(ev1, st);
				cudaMemcpyAsync(h_ref_out, d_out, q_bytes, cudaMemcpyDeviceToHost, st);
				if (cudaStreamSynchronize(st) != cudaSuccess) {
					rc = -4;
					if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "attn reference kernel failed");
				} else {
					cudaEventElapsedTime(&base_ms, ev0, ev1);
					cudaMemsetAsync(d_out, 0, q_bytes, st);
					int hrc = 0;
					for (int it = 0; it < warmup; ++it) {
						hrc = trantor_v41_hr_try_attn_staged ? trantor_v41_hr_try_attn_staged((void *)st, d_q, d_kv, d_idx, d_cnt, nullptr, d_out, num_tokens, num_heads, head_dim, max_k, scale, nullptr, 0, 0, nullptr, smem) : 0;
						if (hrc != 1) break;
					}
					if (hrc != 1) {
						rc = -5;
						if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "attn candidate launch returned %d", hrc);
					} else {
						cudaEventRecord(ev0, st);
						for (int it = 0; it < iters; ++it) {
							hrc = trantor_v41_hr_try_attn_staged((void *)st, d_q, d_kv, d_idx, d_cnt, nullptr, d_out, num_tokens, num_heads, head_dim, max_k, scale, nullptr, 0, 0, nullptr, smem);
							if (hrc != 1) break;
						}
						cudaEventRecord(ev1, st);
						cudaMemcpyAsync(h_cand_out, d_out, q_bytes, cudaMemcpyDeviceToHost, st);
						if (hrc != 1 || cudaStreamSynchronize(st) != cudaSuccess) {
							rc = -6;
							if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "attn candidate execution failed");
						} else {
							cudaEventElapsedTime(&cand_ms, ev0, ev1);
							v41_hr_cmp_f32(h_ref_out, h_cand_out, num_heads * head_dim, &max_diff);
						}
					}
				}
			}
		}
		if (d_out) cudaFree(d_out);
		if (d_cnt) cudaFree(d_cnt);
		if (d_idx) cudaFree(d_idx);
		if (d_kv) cudaFree(d_kv);
		if (d_q) cudaFree(d_q);
		free(h_cand_out);
		free(h_ref_out);
		free(h_idx);
		free(h_kv);
		free(h_q);
#else
		rc = -10;
		if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "v41 attn kernels not compiled");
#endif
	} else if (slot == 2) {
#ifdef V41Q8C_IQ2XXS
		const int H = 512;
		const int ff = 512;
		const int nb = H / 256;
		const int nbf = ff / 256;
		const size_t blk_bytes = 66;
		const size_t w_bytes = (size_t)ff * nb * blk_bytes;
		const size_t x_bytes = (size_t)H * sizeof(float);

		uint8_t *h_w1 = (uint8_t *)calloc(1, w_bytes);
		uint8_t *h_w3 = (uint8_t *)calloc(1, w_bytes);
		uint8_t *h_w2 = (uint8_t *)calloc(1, w_bytes);
		float *h_x = (float *)malloc(x_bytes);
		float *h_ref_out = (float *)malloc(x_bytes);
		float *h_cand_out = (float *)malloc(x_bytes);
		int h_kid = 0;
		float h_kwt = 1.0f;

		uint8_t *d_w1 = nullptr, *d_w3 = nullptr, *d_w2 = nullptr;
		uint8_t **d_ptrs = nullptr;
		float *d_x = nullptr, *d_kwt = nullptr, *d_qd = nullptr, *d_h = nullptr, *d_hqd = nullptr, *d_out = nullptr;
		signed char *d_qq = nullptr, *d_hqq = nullptr;
		int *d_kid = nullptr;

		if (!h_w1 || !h_w3 || !h_w2 || !h_x || !h_ref_out || !h_cand_out) {
			rc = -2;
			if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "host oom in moe_res eval");
		} else {
			for (int i = 0; i < H; ++i) {
				h_x[i] = 0.1f * sinf((float)i * 0.037f + 0.2f);
			}
			for (size_t b = 0; b < (size_t)ff * nb; ++b) {
				uint8_t *p1 = h_w1 + b * blk_bytes;
				uint8_t *p3 = h_w3 + b * blk_bytes;
				uint8_t *p2 = h_w2 + b * blk_bytes;
				p1[0] = 0x00; p1[1] = 0x34;
				p3[0] = 0x00; p3[1] = 0x34;
				p2[0] = 0x00; p2[1] = 0x34;
				for (size_t k = 2; k < blk_bytes; ++k) {
					p1[k] = (uint8_t)((b * 7 + k * 13) & 0xffu);
					p3[k] = (uint8_t)((b * 11 + k * 17) & 0xffu);
					p2[k] = (uint8_t)((b * 5 + k * 19) & 0xffu);
				}
			}
			if (fcuda_alloc_status(cudaMalloc(&d_w1, w_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_w3, w_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_w2, w_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_ptrs, 3 * sizeof(uint8_t *))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_x, x_bytes)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_kid, sizeof(int))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_kwt, sizeof(float))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_qd, (size_t)nb * sizeof(float))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_qq, (size_t)H * sizeof(signed char))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_h, (size_t)ff * sizeof(float))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_hqd, (size_t)nbf * sizeof(float))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_hqq, (size_t)ff * sizeof(signed char))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&d_out, x_bytes)) != cudaSuccess) {
				rc = -3;
				if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "cudaMalloc failed in moe_res eval");
			} else {
				uint8_t *h_ptrs[3] = {d_w1, d_w3, d_w2};
				cudaMemcpyAsync(d_w1, h_w1, w_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_w3, h_w3, w_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_w2, h_w2, w_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_ptrs, h_ptrs, 3 * sizeof(uint8_t *), cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_x, h_x, x_bytes, cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_kid, &h_kid, sizeof(int), cudaMemcpyHostToDevice, st);
				cudaMemcpyAsync(d_kwt, &h_kwt, sizeof(float), cudaMemcpyHostToDevice, st);
				cudaMemsetAsync(d_out, 0, x_bytes, st);

				const float swiglu_limit = 1.5f;
				cudaStream_t prev_st = g_stream;
				g_stream = st;
				int mrc = 0;
				for (int it = 0; it < warmup && mrc == 0; ++it) {
					mrc = v41m_mmid_launch_pt(V41Q8C_IQ2XXS, V41Q8C_IQ2XXS, V41Q8C_IQ2XXS,
						(const uint8_t *const *)&d_ptrs[0], (const uint8_t *const *)&d_ptrs[1], (const uint8_t *const *)&d_ptrs[2],
						H, ff, 1, 1, 1, d_x, d_kid, d_kwt, swiglu_limit, d_qd, d_qq, d_h, d_hqd, d_hqq, d_out);
				}
				cudaEventRecord(ev0, st);
				for (int it = 0; it < iters && mrc == 0; ++it) {
					mrc = v41m_mmid_launch_pt(V41Q8C_IQ2XXS, V41Q8C_IQ2XXS, V41Q8C_IQ2XXS,
						(const uint8_t *const *)&d_ptrs[0], (const uint8_t *const *)&d_ptrs[1], (const uint8_t *const *)&d_ptrs[2],
						H, ff, 1, 1, 1, d_x, d_kid, d_kwt, swiglu_limit, d_qd, d_qq, d_h, d_hqd, d_hqq, d_out);
				}
				cudaEventRecord(ev1, st);
				g_stream = prev_st;
				cudaMemcpyAsync(h_ref_out, d_out, x_bytes, cudaMemcpyDeviceToHost, st);
				if (mrc != 0 || cudaStreamSynchronize(st) != cudaSuccess) {
					rc = -4;
					if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "moe_res reference kernel failed (rc=%d)", mrc);
				} else {
					cudaEventElapsedTime(&base_ms, ev0, ev1);
					cudaMemsetAsync(d_out, 0, x_bytes, st);
					int hrc = 0;
					for (int it = 0; it < warmup; ++it) {
						hrc = trantor_v41_hr_try_moe_res_staged ? trantor_v41_hr_try_moe_res_staged((void *)st, V41Q8C_IQ2XXS,
							(const uint8_t *const *)&d_ptrs[0], (const uint8_t *const *)&d_ptrs[1], (const uint8_t *const *)&d_ptrs[2],
							H, ff, 1, 1, 1, d_x, d_kid, d_kwt, d_qd, d_qq, d_h, d_hqd, d_hqq, d_out, swiglu_limit) : 0;
						if (hrc != 1) break;
					}
					if (hrc != 1) {
						rc = -5;
						if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "moe_res candidate launch returned %d", hrc);
					} else {
						cudaEventRecord(ev0, st);
						for (int it = 0; it < iters; ++it) {
							hrc = trantor_v41_hr_try_moe_res_staged((void *)st, V41Q8C_IQ2XXS,
								(const uint8_t *const *)&d_ptrs[0], (const uint8_t *const *)&d_ptrs[1], (const uint8_t *const *)&d_ptrs[2],
								H, ff, 1, 1, 1, d_x, d_kid, d_kwt, d_qd, d_qq, d_h, d_hqd, d_hqq, d_out, swiglu_limit);
							if (hrc != 1) break;
						}
						cudaEventRecord(ev1, st);
						cudaMemcpyAsync(h_cand_out, d_out, x_bytes, cudaMemcpyDeviceToHost, st);
						if (hrc != 1 || cudaStreamSynchronize(st) != cudaSuccess) {
							rc = -6;
							if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "moe_res candidate execution failed");
						} else {
							cudaEventElapsedTime(&cand_ms, ev0, ev1);
							v41_hr_cmp_f32(h_ref_out, h_cand_out, H, &max_diff);
						}
					}
				}
			}
		}
		if (d_out) cudaFree(d_out);
		if (d_hqq) cudaFree(d_hqq);
		if (d_hqd) cudaFree(d_hqd);
		if (d_h) cudaFree(d_h);
		if (d_qq) cudaFree(d_qq);
		if (d_qd) cudaFree(d_qd);
		if (d_kwt) cudaFree(d_kwt);
		if (d_kid) cudaFree(d_kid);
		if (d_x) cudaFree(d_x);
		if (d_ptrs) cudaFree(d_ptrs);
		if (d_w2) cudaFree(d_w2);
		if (d_w3) cudaFree(d_w3);
		if (d_w1) cudaFree(d_w1);
		free(h_cand_out);
		free(h_ref_out);
		free(h_x);
		free(h_w2);
		free(h_w3);
		free(h_w1);
#else
		rc = -10;
		if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "v41 moe_res kernels not compiled");
#endif
	} else {
		rc = -11;
		if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "invalid v41 hotreload eval slot %d", slot);
	}

	cudaEventDestroy(ev1);
	cudaEventDestroy(ev0);
	cudaStreamDestroy(st);

	if (rc == 0) {
		if (out_max_abs_diff) *out_max_abs_diff = max_diff;
		if (out_base_us) *out_base_us = ((double)base_ms * 1000.0) / (double)iters;
		if (out_cand_us) *out_cand_us = ((double)cand_ms * 1000.0) / (double)iters;
	}
	return rc;
}

}  // extern "C"

#endif  // TRANTOR_V41_ENGINE_MOE_CUH
