//go:build cuda && cgo

// SPDX-License-Identifier: Apache-2.0

package compute

/*
#cgo linux LDFLAGS: -ldl
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda_backend.h"
#if defined(__linux__)
#include <dlfcn.h>
#endif

#define TRANTOR_V41_HR_SLOT_MHC     0
#define TRANTOR_V41_HR_SLOT_ATTN    1
#define TRANTOR_V41_HR_SLOT_MOE_RES 2
#define TRANTOR_V41_HR_SLOT_COUNT   3

typedef int v41_cu_result_t;
typedef void *v41_cu_module_t;
typedef void *v41_cu_function_t;

typedef v41_cu_result_t (*v41_pfn_cuModuleLoadData)(v41_cu_module_t *, const void *);
typedef v41_cu_result_t (*v41_pfn_cuModuleLoadDataEx)(v41_cu_module_t *, const void *, unsigned int, int *, void **);
typedef v41_cu_result_t (*v41_pfn_cuModuleUnload)(v41_cu_module_t);
typedef v41_cu_result_t (*v41_pfn_cuModuleGetFunction)(v41_cu_function_t *, v41_cu_module_t, const char *);
typedef v41_cu_result_t (*v41_pfn_cuLaunchKernel)(
	v41_cu_function_t,
	unsigned int, unsigned int, unsigned int,
	unsigned int, unsigned int, unsigned int,
	unsigned int, void *, void **, void **);
typedef v41_cu_result_t (*v41_pfn_cuCtxSynchronize)(void);
typedef v41_cu_result_t (*v41_pfn_cuGetErrorString)(v41_cu_result_t, const char **);

typedef int v41_nvrtc_result_t;
typedef void *v41_nvrtc_program_t;
typedef v41_nvrtc_result_t (*v41_pfn_nvrtcCreateProgram)(v41_nvrtc_program_t *, const char *, const char *, int, const char *const *, const char *const *);
typedef v41_nvrtc_result_t (*v41_pfn_nvrtcDestroyProgram)(v41_nvrtc_program_t *);
typedef v41_nvrtc_result_t (*v41_pfn_nvrtcCompileProgram)(v41_nvrtc_program_t, int, const char *const *);
typedef v41_nvrtc_result_t (*v41_pfn_nvrtcGetPTXSize)(v41_nvrtc_program_t, size_t *);
typedef v41_nvrtc_result_t (*v41_pfn_nvrtcGetPTX)(v41_nvrtc_program_t, char *);
typedef v41_nvrtc_result_t (*v41_pfn_nvrtcGetProgramLogSize)(v41_nvrtc_program_t, size_t *);
typedef v41_nvrtc_result_t (*v41_pfn_nvrtcGetProgramLog)(v41_nvrtc_program_t, char *);
typedef const char *(*v41_pfn_nvrtcGetErrorString)(v41_nvrtc_result_t);

struct v41_hr_slot {
	v41_cu_module_t mod;
	v41_cu_function_t fn;
	int grid_dim;
	int block_dim;
	int shared_mem_bytes;
	uint64_t launches;
	uint64_t generation;
};

static int g_v41_cu_loaded = 0;
static int g_v41_cu_avail = 0;
static v41_pfn_cuModuleLoadData p_v41_cuModuleLoadData = NULL;
static v41_pfn_cuModuleLoadDataEx p_v41_cuModuleLoadDataEx = NULL;
static v41_pfn_cuModuleUnload p_v41_cuModuleUnload = NULL;
static v41_pfn_cuModuleGetFunction p_v41_cuModuleGetFunction = NULL;
static v41_pfn_cuLaunchKernel p_v41_cuLaunchKernel = NULL;
static v41_pfn_cuCtxSynchronize p_v41_cuCtxSynchronize = NULL;
static v41_pfn_cuGetErrorString p_v41_cuGetErrorString = NULL;

static int g_v41_nvrtc_loaded = 0;
static int g_v41_nvrtc_avail = 0;
static v41_pfn_nvrtcCreateProgram p_v41_nvrtcCreateProgram = NULL;
static v41_pfn_nvrtcDestroyProgram p_v41_nvrtcDestroyProgram = NULL;
static v41_pfn_nvrtcCompileProgram p_v41_nvrtcCompileProgram = NULL;
static v41_pfn_nvrtcGetPTXSize p_v41_nvrtcGetPTXSize = NULL;
static v41_pfn_nvrtcGetPTX p_v41_nvrtcGetPTX = NULL;
static v41_pfn_nvrtcGetProgramLogSize p_v41_nvrtcGetProgramLogSize = NULL;
static v41_pfn_nvrtcGetProgramLog p_v41_nvrtcGetProgramLog = NULL;
static v41_pfn_nvrtcGetErrorString p_v41_nvrtcGetErrorString = NULL;

static struct v41_hr_slot g_v41_hr_slots[TRANTOR_V41_HR_SLOT_COUNT];
static struct v41_hr_slot g_v41_hr_staged[TRANTOR_V41_HR_SLOT_COUNT];
static uint32_t g_v41_hr_active_mask = 0;
static uint64_t g_v41_hr_graph_gen = 0;

static int trantor_v41_hr_ensure_driver(void) {
#if !defined(__linux__)
	return 0;
#else
	if (g_v41_cu_loaded) return g_v41_cu_avail;
	g_v41_cu_loaded = 1;
	void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
	if (!lib) return 0;
	p_v41_cuModuleLoadData = (v41_pfn_cuModuleLoadData)dlsym(lib, "cuModuleLoadData");
	p_v41_cuModuleLoadDataEx = (v41_pfn_cuModuleLoadDataEx)dlsym(lib, "cuModuleLoadDataEx");
	p_v41_cuModuleUnload = (v41_pfn_cuModuleUnload)dlsym(lib, "cuModuleUnload");
	p_v41_cuModuleGetFunction = (v41_pfn_cuModuleGetFunction)dlsym(lib, "cuModuleGetFunction");
	p_v41_cuLaunchKernel = (v41_pfn_cuLaunchKernel)dlsym(lib, "cuLaunchKernel");
	p_v41_cuCtxSynchronize = (v41_pfn_cuCtxSynchronize)dlsym(lib, "cuCtxSynchronize");
	p_v41_cuGetErrorString = (v41_pfn_cuGetErrorString)dlsym(lib, "cuGetErrorString");
	if (p_v41_cuModuleLoadData && p_v41_cuModuleUnload &&
	    p_v41_cuModuleGetFunction && p_v41_cuLaunchKernel) {
		g_v41_cu_avail = 1;
	}
	return g_v41_cu_avail;
#endif
}

static int trantor_v41_hr_ensure_nvrtc(void) {
#if !defined(__linux__)
	return 0;
#else
	if (g_v41_nvrtc_loaded) return g_v41_nvrtc_avail;
	g_v41_nvrtc_loaded = 1;
	const char *cands[] = {
		"libnvrtc.so",
		"libnvrtc.so.13",
		"libnvrtc.so.12",
		"/usr/local/cuda/lib64/libnvrtc.so",
		"/opt/cuda/targets/x86_64-linux/lib/libnvrtc.so",
		NULL,
	};
	void *lib = NULL;
	for (int i = 0; cands[i] != NULL; ++i) {
		lib = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
		if (lib) break;
	}
	if (!lib) return 0;
	p_v41_nvrtcCreateProgram = (v41_pfn_nvrtcCreateProgram)dlsym(lib, "nvrtcCreateProgram");
	p_v41_nvrtcDestroyProgram = (v41_pfn_nvrtcDestroyProgram)dlsym(lib, "nvrtcDestroyProgram");
	p_v41_nvrtcCompileProgram = (v41_pfn_nvrtcCompileProgram)dlsym(lib, "nvrtcCompileProgram");
	p_v41_nvrtcGetPTXSize = (v41_pfn_nvrtcGetPTXSize)dlsym(lib, "nvrtcGetPTXSize");
	p_v41_nvrtcGetPTX = (v41_pfn_nvrtcGetPTX)dlsym(lib, "nvrtcGetPTX");
	p_v41_nvrtcGetProgramLogSize = (v41_pfn_nvrtcGetProgramLogSize)dlsym(lib, "nvrtcGetProgramLogSize");
	p_v41_nvrtcGetProgramLog = (v41_pfn_nvrtcGetProgramLog)dlsym(lib, "nvrtcGetProgramLog");
	p_v41_nvrtcGetErrorString = (v41_pfn_nvrtcGetErrorString)dlsym(lib, "nvrtcGetErrorString");
	if (p_v41_nvrtcCreateProgram && p_v41_nvrtcDestroyProgram &&
	    p_v41_nvrtcCompileProgram && p_v41_nvrtcGetPTXSize && p_v41_nvrtcGetPTX) {
		g_v41_nvrtc_avail = 1;
	}
	return g_v41_nvrtc_avail;
#endif
}

static int trantor_v41_hr_nvrtc_compile(
	const char *src, const char *arch_opt,
	char **out_ptx, size_t *out_len, char **out_log) {
	*out_ptx = NULL;
	*out_len = 0;
	*out_log = NULL;
	if (!trantor_v41_hr_ensure_nvrtc()) return -1;
	v41_nvrtc_program_t prog = NULL;
	v41_nvrtc_result_t rc = p_v41_nvrtcCreateProgram(&prog, src, "v41_hot_kernel.cu", 0, NULL, NULL);
	if (rc != 0) {
		if (p_v41_nvrtcGetErrorString) *out_log = strdup(p_v41_nvrtcGetErrorString(rc));
		return rc;
	}
	const char *opts[2];
	int nopts = 0;
	if (arch_opt && arch_opt[0] != '\0') {
		opts[nopts++] = arch_opt;
	}
	rc = p_v41_nvrtcCompileProgram(prog, nopts, nopts > 0 ? opts : NULL);
	if (rc != 0) {
		size_t log_sz = 0;
		if (p_v41_nvrtcGetProgramLogSize && p_v41_nvrtcGetProgramLog &&
		    p_v41_nvrtcGetProgramLogSize(prog, &log_sz) == 0 && log_sz > 1) {
			char *buf = (char *)malloc(log_sz);
			if (buf) {
				p_v41_nvrtcGetProgramLog(prog, buf);
				*out_log = buf;
			}
		} else if (p_v41_nvrtcGetErrorString) {
			*out_log = strdup(p_v41_nvrtcGetErrorString(rc));
		}
		p_v41_nvrtcDestroyProgram(&prog);
		return rc;
	}
	size_t ptx_sz = 0;
	rc = p_v41_nvrtcGetPTXSize(prog, &ptx_sz);
	if (rc != 0 || ptx_sz == 0) {
		p_v41_nvrtcDestroyProgram(&prog);
		return rc != 0 ? rc : -2;
	}
	char *ptx = (char *)malloc(ptx_sz);
	if (!ptx) {
		p_v41_nvrtcDestroyProgram(&prog);
		return -3;
	}
	rc = p_v41_nvrtcGetPTX(prog, ptx);
	p_v41_nvrtcDestroyProgram(&prog);
	if (rc != 0) {
		free(ptx);
		return rc;
	}
	while (ptx_sz > 0 && ptx[ptx_sz - 1] == '\0') ptx_sz--;
	*out_ptx = ptx;
	*out_len = ptx_sz;
	return 0;
}

static int trantor_v41_hr_stage_ptx(
	int slot, const void *image, size_t image_bytes, const char *symbol,
	int grid_dim, int block_dim, int shared_mem_bytes, char *err_buf, int err_cap) {
	if (err_buf && err_cap > 0) err_buf[0] = '\0';
	if (slot < 0 || slot >= TRANTOR_V41_HR_SLOT_COUNT) {
		snprintf(err_buf, (size_t)err_cap, "invalid v41 hotreload slot %d", slot);
		return -1;
	}
	if (!trantor_v41_hr_ensure_driver()) {
		snprintf(err_buf, (size_t)err_cap, "libcuda.so.1 driver API unavailable");
		return -3;
	}
	char *nul_img = (char *)malloc(image_bytes + 1);
	if (!nul_img) {
		snprintf(err_buf, (size_t)err_cap, "oom allocating ptx buffer");
		return -4;
	}
	memcpy(nul_img, image, image_bytes);
	nul_img[image_bytes] = '\0';

	v41_cu_module_t new_mod = NULL;
	v41_cu_result_t rc = 0;
	char jit_err[512];
	jit_err[0] = '\0';
	if (p_v41_cuModuleLoadDataEx) {
		int opts[2] = {5, 6};
		void *vals[2] = {(void *)jit_err, (void *)(uintptr_t)(sizeof(jit_err) - 1)};
		rc = p_v41_cuModuleLoadDataEx(&new_mod, nul_img, 2, opts, vals);
	} else {
		rc = p_v41_cuModuleLoadData(&new_mod, nul_img);
	}
	free(nul_img);
	if (rc != 0 || !new_mod) {
		if (jit_err[0] != '\0') {
			snprintf(err_buf, (size_t)err_cap, "cuModuleLoadDataEx failed (code %d): %s", rc, jit_err);
		} else {
			const char *es = NULL;
			if (p_v41_cuGetErrorString) p_v41_cuGetErrorString(rc, &es);
			snprintf(err_buf, (size_t)err_cap, "cuModuleLoadData failed (code %d): %s", rc, es ? es : "unknown");
		}
		return rc != 0 ? rc : -5;
	}

	v41_cu_function_t new_fn = NULL;
	rc = p_v41_cuModuleGetFunction(&new_fn, new_mod, symbol);
	if (rc != 0 || !new_fn) {
		p_v41_cuModuleUnload(new_mod);
		const char *es = NULL;
		if (p_v41_cuGetErrorString) p_v41_cuGetErrorString(rc, &es);
		snprintf(err_buf, (size_t)err_cap, "cuModuleGetFunction(%s) failed (code %d): %s", symbol, rc, es ? es : "unknown");
		return rc != 0 ? rc : -6;
	}

	v41_cu_module_t prev_staged = g_v41_hr_staged[slot].mod;
	if (prev_staged) {
		if (p_v41_cuCtxSynchronize) {
			p_v41_cuCtxSynchronize();
		}
		if (p_v41_cuModuleUnload) {
			p_v41_cuModuleUnload(prev_staged);
		}
	}

	g_v41_hr_staged[slot].fn = new_fn;
	g_v41_hr_staged[slot].mod = new_mod;
	g_v41_hr_staged[slot].grid_dim = grid_dim;
	g_v41_hr_staged[slot].block_dim = block_dim;
	g_v41_hr_staged[slot].shared_mem_bytes = shared_mem_bytes;
	g_v41_hr_staged[slot].launches = 0;
	g_v41_hr_staged[slot].generation = 0;
	return 0;
}

static int trantor_v41_hr_commit_staged(int slot) {
	if (slot < 0 || slot >= TRANTOR_V41_HR_SLOT_COUNT) return -1;
	if (!g_v41_hr_staged[slot].mod || !g_v41_hr_staged[slot].fn) return -2;
	if (p_v41_cuCtxSynchronize) {
		p_v41_cuCtxSynchronize();
	}
	v41_cu_module_t old_mod = g_v41_hr_slots[slot].mod;
	g_v41_hr_slots[slot].fn = g_v41_hr_staged[slot].fn;
	g_v41_hr_slots[slot].mod = g_v41_hr_staged[slot].mod;
	g_v41_hr_slots[slot].grid_dim = g_v41_hr_staged[slot].grid_dim;
	g_v41_hr_slots[slot].block_dim = g_v41_hr_staged[slot].block_dim;
	g_v41_hr_slots[slot].shared_mem_bytes = g_v41_hr_staged[slot].shared_mem_bytes;
	g_v41_hr_slots[slot].launches = 0;
	memset(&g_v41_hr_staged[slot], 0, sizeof(g_v41_hr_staged[slot]));
	uint64_t next_gen = __atomic_add_fetch(&g_v41_hr_graph_gen, 1, __ATOMIC_SEQ_CST);
	g_v41_hr_slots[slot].generation = next_gen;
	__atomic_or_fetch(&g_v41_hr_active_mask, (1u << (unsigned int)slot), __ATOMIC_SEQ_CST);
	if (old_mod && p_v41_cuModuleUnload) {
		p_v41_cuModuleUnload(old_mod);
	}
	return 0;
}

static int trantor_v41_hr_discard_staged(int slot) {
	if (slot < 0 || slot >= TRANTOR_V41_HR_SLOT_COUNT) return -1;
	v41_cu_module_t staged_mod = g_v41_hr_staged[slot].mod;
	memset(&g_v41_hr_staged[slot], 0, sizeof(g_v41_hr_staged[slot]));
	if (staged_mod) {
		if (p_v41_cuCtxSynchronize) {
			p_v41_cuCtxSynchronize();
		}
		if (p_v41_cuModuleUnload) {
			p_v41_cuModuleUnload(staged_mod);
		}
	}
	return 0;
}

static int trantor_v41_hr_unload(int slot) {
	if (slot < 0 || slot >= TRANTOR_V41_HR_SLOT_COUNT) return -1;
	if (p_v41_cuCtxSynchronize) {
		p_v41_cuCtxSynchronize();
	}
	__atomic_and_fetch(&g_v41_hr_active_mask, ~(1u << (unsigned int)slot), __ATOMIC_SEQ_CST);
	v41_cu_module_t old_mod = g_v41_hr_slots[slot].mod;
	g_v41_hr_slots[slot].fn = NULL;
	g_v41_hr_slots[slot].mod = NULL;
	g_v41_hr_slots[slot].grid_dim = 0;
	g_v41_hr_slots[slot].block_dim = 0;
	g_v41_hr_slots[slot].shared_mem_bytes = 0;
	g_v41_hr_slots[slot].launches = 0;
	uint64_t next_gen = __atomic_add_fetch(&g_v41_hr_graph_gen, 1, __ATOMIC_SEQ_CST);
	g_v41_hr_slots[slot].generation = next_gen;
	if (old_mod && p_v41_cuModuleUnload) {
		p_v41_cuModuleUnload(old_mod);
	}
	return 0;
}

uint64_t trantor_v41_hr_generation(void) {
	return __atomic_load_n(&g_v41_hr_graph_gen, __ATOMIC_ACQUIRE);
}

uint32_t trantor_v41_hr_active_mask(void) {
	return __atomic_load_n(&g_v41_hr_active_mask, __ATOMIC_ACQUIRE);
}

uint64_t trantor_v41_hr_launches(int slot) {
	if (slot < 0 || slot >= TRANTOR_V41_HR_SLOT_COUNT) return 0;
	return __atomic_load_n(&g_v41_hr_slots[slot].launches, __ATOMIC_RELAXED);
}

static int trantor_v41_hr_launch_mhc(
	struct v41_hr_slot *s, int count_launch,
	void *stream,
	const float *s0, const float *s1, const float *s2, const float *s3,
	const void *w_mix, const void *attn_norm, const float *carry_pre,
	float *tmp_buf, float *out_normed,
	int hidden_size, float rms_eps, int norm_dtype) {
	if (!s || !s->fn || !p_v41_cuLaunchKernel) return 0;
	unsigned int grid_x = s->grid_dim > 0 ? (unsigned int)s->grid_dim : 25u;
	unsigned int block_x = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
	void *params[] = {
		(void *)&s0, (void *)&s1, (void *)&s2, (void *)&s3,
		(void *)&w_mix, (void *)&attn_norm, (void *)&carry_pre,
		(void *)&tmp_buf, (void *)&out_normed,
		&hidden_size, &rms_eps, &norm_dtype
	};
	v41_cu_result_t rc = p_v41_cuLaunchKernel(
		s->fn, grid_x, 1, 1, block_x, 1, 1,
		(unsigned int)s->shared_mem_bytes, stream, params, NULL);
	if (rc != 0) return -1;
	if (count_launch) {
		__atomic_add_fetch(&s->launches, 1, __ATOMIC_RELAXED);
	}
	return 1;
}

int trantor_v41_hr_try_mhc(
	void *stream,
	const float *s0, const float *s1, const float *s2, const float *s3,
	const void *w_mix, const void *attn_norm, const float *carry_pre,
	float *tmp_buf, float *out_normed,
	int hidden_size, float rms_eps, int norm_dtype) {
	if (__builtin_expect((__atomic_load_n(&g_v41_hr_active_mask, __ATOMIC_ACQUIRE) & (1u << TRANTOR_V41_HR_SLOT_MHC)) == 0, 1)) {
		return 0;
	}
	return trantor_v41_hr_launch_mhc(
		&g_v41_hr_slots[TRANTOR_V41_HR_SLOT_MHC], 1, stream,
		s0, s1, s2, s3, w_mix, attn_norm, carry_pre, tmp_buf, out_normed,
		hidden_size, rms_eps, norm_dtype);
}

int trantor_v41_hr_try_mhc_staged(
	void *stream,
	const float *s0, const float *s1, const float *s2, const float *s3,
	const void *w_mix, const void *attn_norm, const float *carry_pre,
	float *tmp_buf, float *out_normed,
	int hidden_size, float rms_eps, int norm_dtype) {
	return trantor_v41_hr_launch_mhc(
		&g_v41_hr_staged[TRANTOR_V41_HR_SLOT_MHC], 0, stream,
		s0, s1, s2, s3, w_mix, attn_norm, carry_pre, tmp_buf, out_normed,
		hidden_size, rms_eps, norm_dtype);
}

static int trantor_v41_hr_launch_attn(
	struct v41_hr_slot *s, int count_launch,
	void *stream,
	const float *q, const float *kv_bank, const int *rowidx, const int *counts,
	const float *sink, float *out,
	int num_tokens, int num_heads, int head_dim, int max_k, float scale,
	const float *win_bank, int start_pos, int win_cap, const int *d_pos,
	unsigned int default_smem_bytes) {
	if (!s || !s->fn || !p_v41_cuLaunchKernel || num_heads <= 0 || num_tokens <= 0) return 0;
	unsigned int block_x = s->block_dim > 0 ? (unsigned int)s->block_dim : 128u;
	unsigned int smem = s->shared_mem_bytes > 0 ? (unsigned int)s->shared_mem_bytes : default_smem_bytes;
	void *params[] = {
		(void *)&q, (void *)&kv_bank, (void *)&rowidx, (void *)&counts,
		(void *)&sink, (void *)&out,
		&num_tokens, &num_heads, &head_dim, &max_k, &scale,
		(void *)&win_bank, &start_pos, &win_cap, (void *)&d_pos
	};
	v41_cu_result_t rc = p_v41_cuLaunchKernel(
		s->fn, (unsigned int)num_heads, (unsigned int)num_tokens, 1,
		block_x, 1, 1, smem, stream, params, NULL);
	if (rc != 0) return -1;
	if (count_launch) {
		__atomic_add_fetch(&s->launches, 1, __ATOMIC_RELAXED);
	}
	return 1;
}

int trantor_v41_hr_try_attn(
	void *stream,
	const float *q, const float *kv_bank, const int *rowidx, const int *counts,
	const float *sink, float *out,
	int num_tokens, int num_heads, int head_dim, int max_k, float scale,
	const float *win_bank, int start_pos, int win_cap, const int *d_pos,
	unsigned int default_smem_bytes) {
	if (__builtin_expect((__atomic_load_n(&g_v41_hr_active_mask, __ATOMIC_ACQUIRE) & (1u << TRANTOR_V41_HR_SLOT_ATTN)) == 0, 1)) {
		return 0;
	}
	return trantor_v41_hr_launch_attn(
		&g_v41_hr_slots[TRANTOR_V41_HR_SLOT_ATTN], 1, stream,
		q, kv_bank, rowidx, counts, sink, out,
		num_tokens, num_heads, head_dim, max_k, scale,
		win_bank, start_pos, win_cap, d_pos, default_smem_bytes);
}

int trantor_v41_hr_try_attn_staged(
	void *stream,
	const float *q, const float *kv_bank, const int *rowidx, const int *counts,
	const float *sink, float *out,
	int num_tokens, int num_heads, int head_dim, int max_k, float scale,
	const float *win_bank, int start_pos, int win_cap, const int *d_pos,
	unsigned int default_smem_bytes) {
	return trantor_v41_hr_launch_attn(
		&g_v41_hr_staged[TRANTOR_V41_HR_SLOT_ATTN], 0, stream,
		q, kv_bank, rowidx, counts, sink, out,
		num_tokens, num_heads, head_dim, max_k, scale,
		win_bank, start_pos, win_cap, d_pos, default_smem_bytes);
}

static int trantor_v41_hr_launch_moe_res(
	struct v41_hr_slot *s, int count_launch,
	void *stream,
	int fmt,
	const uint8_t *const *d_expert_w1,
	const uint8_t *const *d_expert_w3,
	const uint8_t *const *d_expert_w2,
	int hidden_size, int moe_inter_size, int top_k, int num_tokens, int num_experts,
	const float *d_ffn_in, const int *d_topk_ids, const float *d_topk_wts,
	float *d_qd, signed char *d_qq, float *d_h, float *d_hqd, signed char *d_hqq,
	float *d_routed_out,
	float swiglu_limit) {
	if (!s || !s->fn || !p_v41_cuLaunchKernel || num_tokens <= 0 || top_k <= 0) return 0;
	unsigned int grid_x = s->grid_dim > 0 ? (unsigned int)s->grid_dim : (unsigned int)(num_tokens * top_k);
	unsigned int block_x = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
	void *params[] = {
		&fmt,
		(void *)&d_expert_w1, (void *)&d_expert_w3, (void *)&d_expert_w2,
		&hidden_size, &moe_inter_size, &top_k, &num_tokens, &num_experts,
		(void *)&d_ffn_in, (void *)&d_topk_ids, (void *)&d_topk_wts,
		(void *)&d_qd, (void *)&d_qq, (void *)&d_h, (void *)&d_hqd, (void *)&d_hqq,
		(void *)&d_routed_out,
		&swiglu_limit
	};
	v41_cu_result_t rc = p_v41_cuLaunchKernel(
		s->fn, grid_x, 1, 1, block_x, 1, 1,
		(unsigned int)s->shared_mem_bytes, stream, params, NULL);
	if (rc != 0) return -1;
	if (count_launch) {
		__atomic_add_fetch(&s->launches, 1, __ATOMIC_RELAXED);
	}
	return 1;
}

int trantor_v41_hr_try_moe_res(
	void *stream,
	int fmt,
	const uint8_t *const *d_expert_w1,
	const uint8_t *const *d_expert_w3,
	const uint8_t *const *d_expert_w2,
	int hidden_size, int moe_inter_size, int top_k, int num_tokens, int num_experts,
	const float *d_ffn_in, const int *d_topk_ids, const float *d_topk_wts,
	float *d_qd, signed char *d_qq, float *d_h, float *d_hqd, signed char *d_hqq,
	float *d_routed_out,
	float swiglu_limit) {
	if (__builtin_expect((__atomic_load_n(&g_v41_hr_active_mask, __ATOMIC_ACQUIRE) & (1u << TRANTOR_V41_HR_SLOT_MOE_RES)) == 0, 1)) {
		return 0;
	}
	return trantor_v41_hr_launch_moe_res(
		&g_v41_hr_slots[TRANTOR_V41_HR_SLOT_MOE_RES], 1, stream, fmt,
		d_expert_w1, d_expert_w3, d_expert_w2,
		hidden_size, moe_inter_size, top_k, num_tokens, num_experts,
		d_ffn_in, d_topk_ids, d_topk_wts,
		d_qd, d_qq, d_h, d_hqd, d_hqq, d_routed_out, swiglu_limit);
}

int trantor_v41_hr_try_moe_res_staged(
	void *stream,
	int fmt,
	const uint8_t *const *d_expert_w1,
	const uint8_t *const *d_expert_w3,
	const uint8_t *const *d_expert_w2,
	int hidden_size, int moe_inter_size, int top_k, int num_tokens, int num_experts,
	const float *d_ffn_in, const int *d_topk_ids, const float *d_topk_wts,
	float *d_qd, signed char *d_qq, float *d_h, float *d_hqd, signed char *d_hqq,
	float *d_routed_out,
	float swiglu_limit) {
	return trantor_v41_hr_launch_moe_res(
		&g_v41_hr_staged[TRANTOR_V41_HR_SLOT_MOE_RES], 0, stream, fmt,
		d_expert_w1, d_expert_w3, d_expert_w2,
		hidden_size, moe_inter_size, top_k, num_tokens, num_experts,
		d_ffn_in, d_topk_ids, d_topk_wts,
		d_qd, d_qq, d_h, d_hqd, d_hqq, d_routed_out, swiglu_limit);
}
*/
import "C"

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"unsafe"
)

type v41HRCUDABackend struct {
	nvrtcMu sync.Mutex
}

func newDefaultV41HRBackend() v41HRBackend {
	return &v41HRCUDABackend{}
}

func (b *v41HRCUDABackend) available() bool {
	return C.trantor_v41_hr_ensure_driver() != 0
}

func (b *v41HRCUDABackend) compileNVRTC(src []byte, arch string) ([]byte, error) {
	b.nvrtcMu.Lock()
	avail := C.trantor_v41_hr_ensure_nvrtc()
	b.nvrtcMu.Unlock()
	if avail == 0 {
		return nil, ErrV41NVRTCUnavailable
	}
	if strings.TrimSpace(arch) == "" {
		if det, err := ensureCUDADeviceForHotReload(); err == nil && det != "" {
			arch = det
		}
	}
	cSrc := C.CString(string(src))
	defer C.free(unsafe.Pointer(cSrc))

	var cArch *C.char
	if flag := v41NVRTCArchFlag(arch); flag != "" {
		cArch = C.CString(flag)
		defer C.free(unsafe.Pointer(cArch))
	}

	var outPTX *C.char
	var outLen C.size_t
	var outLog *C.char
	rc := C.trantor_v41_hr_nvrtc_compile(cSrc, cArch, &outPTX, &outLen, &outLog)
	if outLog != nil {
		defer C.free(unsafe.Pointer(outLog))
	}
	if outPTX != nil {
		defer C.free(unsafe.Pointer(outPTX))
	}
	if rc == -1 {
		return nil, ErrV41NVRTCUnavailable
	}
	if rc != 0 {
		msg := ""
		if outLog != nil {
			msg = strings.TrimSpace(C.GoString(outLog))
		}
		if msg != "" {
			return nil, fmt.Errorf("v41 nvrtc compile failed (code %d): %s", int(rc), msg)
		}
		return nil, fmt.Errorf("v41 nvrtc compile failed (code %d)", int(rc))
	}
	if outPTX == nil || outLen == 0 {
		return nil, fmt.Errorf("v41 nvrtc produced empty ptx")
	}
	return C.GoBytes(unsafe.Pointer(outPTX), C.int(outLen)), nil
}

func (b *v41HRCUDABackend) stagePTX(slot int, ptx []byte, symbol string, gridDim, blockDim, sharedMemBytes int) error {
	if _, err := ensureCUDADeviceForHotReload(); err != nil {
		return err
	}
	cSym := C.CString(symbol)
	defer C.free(unsafe.Pointer(cSym))
	var errBuf [512]C.char
	rc := C.trantor_v41_hr_stage_ptx(
		C.int(slot),
		unsafe.Pointer(&ptx[0]),
		C.size_t(len(ptx)),
		cSym,
		C.int(gridDim),
		C.int(blockDim),
		C.int(sharedMemBytes),
		&errBuf[0],
		C.int(len(errBuf)),
	)
	if rc != 0 {
		return fmt.Errorf("v41 hot-reload stage_ptx failed (code %d): %s", int(rc), C.GoString(&errBuf[0]))
	}
	return nil
}

func (b *v41HRCUDABackend) commitStaged(slot int) error {
	if rc := C.trantor_v41_hr_commit_staged(C.int(slot)); rc != 0 {
		return fmt.Errorf("v41 hot-reload commit_staged failed (code %d)", int(rc))
	}
	return nil
}

func (b *v41HRCUDABackend) discardStaged(slot int) error {
	if rc := C.trantor_v41_hr_discard_staged(C.int(slot)); rc != 0 {
		return fmt.Errorf("v41 hot-reload discard_staged failed (code %d)", int(rc))
	}
	return nil
}

func (b *v41HRCUDABackend) unload(slot int) error {
	if rc := C.trantor_v41_hr_unload(C.int(slot)); rc != 0 {
		return fmt.Errorf("v41 hot-reload unload failed (code %d)", int(rc))
	}
	return nil
}

func (b *v41HRCUDABackend) launches(slot int) uint64 {
	return uint64(C.trantor_v41_hr_launches(C.int(slot)))
}

func (b *v41HRCUDABackend) graphGeneration() uint64 {
	return uint64(C.trantor_v41_hr_generation())
}

func (b *v41HRCUDABackend) evalParityAndBench(_ context.Context, slot int, req V41HotReloadRequest) (V41HotReloadEvalResult, error) {
	if _, err := ensureCUDADeviceForHotReload(); err != nil {
		return V41HotReloadEvalResult{}, err
	}
	iters := req.BenchmarkIters
	if iters <= 0 {
		iters = 10
	}
	var maxDiff, baseUs, candUs C.double
	var errBuf [512]C.char
	cudaMu.Lock()
	rc := C.trantor_v41_hr_eval_slot(
		C.int(slot),
		C.int(iters),
		&maxDiff,
		&baseUs,
		&candUs,
		&errBuf[0],
		C.int(len(errBuf)),
	)
	cudaMu.Unlock()
	if rc != 0 {
		msg := strings.TrimSpace(C.GoString(&errBuf[0]))
		if msg == "" {
			msg = fmt.Sprintf("trantor_v41_hr_eval_slot failed (code %d)", int(rc))
		}
		return V41HotReloadEvalResult{}, fmt.Errorf("v41 hot-reload eval failed: %s", msg)
	}
	diff := float64(maxDiff)
	tol := req.parityTolerance()
	passed := !math.IsNaN(diff) && !math.IsInf(diff, 0) && diff <= tol
	return V41HotReloadEvalResult{
		ParityChecked: true,
		ParityPassed:  passed,
		MaxAbsDiff:    diff,
		BaselineUs:    float64(baseUs),
		SwappedUs:     float64(candUs),
	}, nil
}
