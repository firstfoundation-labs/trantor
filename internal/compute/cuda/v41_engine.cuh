// SPDX-License-Identifier: Apache-2.0
#ifndef TRANTOR_V41_ENGINE_CUH
#define TRANTOR_V41_ENGINE_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifndef TRANTOR_V41_MAX_LAYERS
#define TRANTOR_V41_MAX_LAYERS 64
#endif
#define TRANTOR_V41_MHC_STREAMS 4
#define TRANTOR_V41_ENGINE_TYPES_DEFINED 1

enum trantor_v41_dtype {
	TRANTOR_V41_DTYPE_F32 = 0,
	TRANTOR_V41_DTYPE_BF16 = 1,
	TRANTOR_V41_DTYPE_FP8_E4M3 = 2,
	TRANTOR_V41_DTYPE_MXFP4 = 3,
	TRANTOR_V41_DTYPE_Q8_0 = 4,
	TRANTOR_V41_DTYPE_IQ2_XXS = 5,
	TRANTOR_V41_DTYPE_IQ2_XS = 6,
	TRANTOR_V41_DTYPE_IQ1_M = 7,
	TRANTOR_V41_DTYPE_Q4_K = 8,
	TRANTOR_V41_DTYPE_F16 = 9,
	TRANTOR_V41_DTYPE_Q2_K = 10,
};

struct trantor_v41_host_expert_desc {
	const uint8_t *w1_raw;
	const uint8_t *w3_raw;
	const uint8_t *w2_raw;
	int fmt_w1;
	int fmt_w3;
	int fmt_w2;
	int64_t rb_w1;
	int64_t rb_w3;
	int64_t rb_w2;
};

struct trantor_v41_tensor_dev {
	void *data;
	void *scale;
	size_t data_bytes;
	size_t scale_bytes;
	int dtype;
	int rows;
	int cols;
	float global_scale;
};

struct trantor_v41_pinned_range {
	void *ptr;
	size_t len;
};

struct trantor_v41_layer_weights {
	trantor_v41_tensor_dev attn_norm;
	trantor_v41_tensor_dev ffn_norm;
	trantor_v41_tensor_dev wq_a;
	trantor_v41_tensor_dev wq_b;
	trantor_v41_tensor_dev wkv;
	trantor_v41_tensor_dev wo_a;
	trantor_v41_tensor_dev wo_b;
	trantor_v41_tensor_dev q_norm;
	trantor_v41_tensor_dev kv_norm;
	trantor_v41_tensor_dev attn_sink;

	trantor_v41_tensor_dev mhc_mixes;
	trantor_v41_tensor_dev mhc_scale;
	trantor_v41_tensor_dev mhc_base;
	trantor_v41_tensor_dev mhc_ffn_mixes;
	trantor_v41_tensor_dev mhc_ffn_scale;
	trantor_v41_tensor_dev mhc_ffn_base;
	int mhc_transposed;

	trantor_v41_tensor_dev idx_wq_b;
	trantor_v41_tensor_dev idx_wk;
	trantor_v41_tensor_dev idx_k_norm;
	trantor_v41_tensor_dev idx_weights_proj;
	trantor_v41_tensor_dev comp_wkv;
	trantor_v41_tensor_dev comp_score_w;
	trantor_v41_tensor_dev comp_norm;
	trantor_v41_tensor_dev engram_proj;
	trantor_v41_tensor_dev engram_norm;

	trantor_v41_tensor_dev router_w;
	trantor_v41_tensor_dev router_bias;

	trantor_v41_tensor_dev shared_w1;
	trantor_v41_tensor_dev shared_w3;
	trantor_v41_tensor_dev shared_w2;

	int is_resident;
	void *routed_slab;
	size_t routed_slab_bytes;
	void **d_expert_w1;
	void **d_expert_w3;
	void **d_expert_w2;
	void **d_expert_s1;
	void **d_expert_s3;
	void **d_expert_s2;
	void **h_expert_w1;
	void **h_expert_w3;
	void **h_expert_w2;
	int expert_dtype;

	void *host_routed_ctx;
	trantor_v41_host_expert_desc *host_experts;
	int num_host_experts;
	trantor_v41_pinned_range *pinned_ranges;
	int num_pinned_ranges;
};

struct trantor_v41_kv_cache {
	void *d_kv_latent;
	void *d_k_rope;
	void *d_kv_compressed;
	void *d_window_k;
	void *d_window_v;
	float *d_kv[TRANTOR_V41_MAX_LAYERS];
	float *d_idx_k[TRANTOR_V41_MAX_LAYERS];
	float *d_comp_kv[TRANTOR_V41_MAX_LAYERS];
	float *d_comp_scores[TRANTOR_V41_MAX_LAYERS];
	float *d_win_kv[TRANTOR_V41_MAX_LAYERS];
	int comp_pos[TRANTOR_V41_MAX_LAYERS];
	size_t total_bytes;
	int max_seq_len;
	int cur_pos;
};

#ifndef TRANTOR_CUDA_BACKEND_H
struct trantor_v41_engine_cfg {
	int num_layers;
	int hidden_size;
	int vocab_size;
	int num_heads;
	int head_dim;
	int q_lora_rank;
	int kv_lora_rank;
	int rope_dim;
	int o_groups;
	int o_lora_rank;
	int index_heads;
	int index_head_dim;
	int index_top_k;
	int weight_dtype;
	int kv_quant_dtype;
	int num_experts;
	int top_k;
	int moe_inter_size;
	int shared_inter_size;
	int hc_mult;
	int hc_sinkhorn_iters;
	float hc_eps;
	float rms_norm_eps;
	float rope_theta;
	float compress_rope_theta;
	float logit_scale;
	float route_scale;
	int max_seq_len;
	int max_prefill_tokens;
	int defer_routed_alloc;
	int64_t vram_budget_bytes;
	int64_t vram_headroom_bytes;
	int64_t non_routed_bytes;
	int64_t layer_routed_bytes[TRANTOR_V41_MAX_LAYERS];
	int32_t layer_window[TRANTOR_V41_MAX_LAYERS];
	int32_t layer_role[TRANTOR_V41_MAX_LAYERS];
	int32_t layer_compress_ratio[TRANTOR_V41_MAX_LAYERS];
	int32_t layer_kv_source[TRANTOR_V41_MAX_LAYERS];
	int32_t layer_has_engram[TRANTOR_V41_MAX_LAYERS];
};

struct trantor_v41_engine_stats {
	int num_layers;
	int resident_moe_layers;
	int start_layer;
	int end_layer;
	int skip_prefill_stage;
	int64_t vram_total_bytes;
	int64_t vram_used_bytes;
	int64_t vram_free_bytes;
	int64_t kv_cache_bytes;
	int64_t scratch_bytes;
	int64_t routed_resident_bytes;
	int cur_pos;
};
#endif

typedef int (*trantor_v41_hostiq_batch_fn)(void *ctx, int layer_idx, int num_tokens, const float *x_host, const int *topk_ids, const float *topk_wts, float *out_host);
typedef int (*trantor_v41_engram_fn)(void *ctx, int layer_idx, int num_tokens, float *s0, float *s1, float *s2, float *s3);
typedef int (*trantor_v41_engram_gather_fn)(void *ctx, int layer_idx, int num_tokens, int in_dim, float *out_row_vec);
typedef int (*trantor_v41_engram_gather_batch_fn)(void *ctx, int layer_idx, int batch_size, int *slots, int in_dim, float *out_row_vec);
typedef int (*trantor_v41_embed_gather_fn)(void *ctx, int32_t *token_ids, int num_tokens, int hidden_size, float *out_rows);
typedef int (*trantor_v41_tiered_moe_fn)(void *ctx, int layer_idx, int num_tokens, int top_k, float *x_host, int *topk_ids, float *topk_wts, float *out_host, int *out_has_gpu, int *out_has_cpu);

struct trantor_v41_cuda_engine {
	trantor_v41_engine_cfg cfg;
	cudaStream_t stream_compute;
	cudaStream_t stream_transfer;
	cudaEvent_t ev_compute;
	cudaEvent_t ev_transfer;

	cudaGraph_t decode_graph;
	cudaGraphExec_t decode_graph_exec;
	int decode_graph_valid;
	cudaGraph_t seg_graph[8];
	cudaGraphExec_t seg_graph_exec[8];
	int seg_start[8];
	int seg_end[8];
	int num_segs;
	int seg_graph_valid;
	uint64_t seg_graph_hr_gen;
	int *d_decode_pos;
	int *d_shared_rowidx;
	int *d_shared_counts;

	int spec_snap_valid;
	int spec_snap_recording;
	int spec_snap_slot;
	int spec_snap_start_pos;
	int spec_snap_num_tokens;
	float *d_spec_win_backup[TRANTOR_V41_MAX_LAYERS];
	float *d_spec_comp_kv_backup[TRANTOR_V41_MAX_LAYERS];
	float *d_spec_comp_sc_backup[TRANTOR_V41_MAX_LAYERS];
	float *d_spec_comp_kv_hist[TRANTOR_V41_MAX_LAYERS];
	float *d_spec_comp_sc_hist[TRANTOR_V41_MAX_LAYERS];

	trantor_v41_hostiq_batch_fn hostiq_fn;
	void *hostiq_ctx;
	int hostiq_nworkers;
	float hostiq_swiglu_limit;
	float *h_moe_act;
	float *h_moe_out;
	size_t h_moe_buf_bytes;

	trantor_v41_engram_fn engram_fn;
	void *engram_ctx;
	trantor_v41_engram_gather_fn engram_gather_fn;
	void *engram_gather_ctx;
	trantor_v41_engram_gather_batch_fn engram_gather_batch_fn;
	void *engram_gather_batch_ctx;
	float *h_engram_row[8];
	size_t h_engram_row_bytes[8];
	int h_engram_ring_idx;
	trantor_v41_embed_gather_fn embed_gather_fn;
	void *embed_gather_ctx;
	float *h_embed_buf;
	size_t h_embed_buf_bytes;

	trantor_v41_tensor_dev embed_w;
	trantor_v41_tensor_dev final_norm_w;
	trantor_v41_tensor_dev head_w;
	trantor_v41_layer_weights layers[TRANTOR_V41_MAX_LAYERS];

	float *d_streams[TRANTOR_V41_MHC_STREAMS];
	float *d_hidden;
	float *d_attn_norm_out;
	float *d_mhc_post_buf;
	float *d_mhc_comb_buf;
	float *d_mhc_carry_pre;
	float *d_kv_compressed;
	float *d_logits;
	float *d_logits_batch;
	size_t d_logits_batch_cap;
	int32_t *d_token_ids;
	void *d_scratch;
	size_t scratch_bytes;
	void *d_prefill_stage;
	size_t prefill_stage_bytes;

	// 3-tier offload L1 VRAM arena + tiered MoE dispatch state.
	trantor_v41_tiered_moe_fn tiered_moe_fn;
	void *tiered_moe_ctx;
	uint8_t *d_l1_arena;
	size_t l1_arena_bytes;
	size_t l1_slot_bytes;
	int l1_num_slots;
	uint8_t **d_l1_ptrs;
	float *d_l1_routed_out;
	float *d_l1_expert_out;
	float *d_l1_x_sub;
	int *d_l1_tok_idx;
	int *d_l1_tok_ids;
	float *d_l1_tok_wts;
	int *h_l1_tok_idx;
	float *h_l1_tok_wts;
	size_t l1_max_t;
	int l1_ring_pos;
	float *d_l1_qd;
	signed char *d_l1_qq;
	float *d_l1_h;
	float *d_l1_hqd;
	signed char *d_l1_hqq;
	void *h_tiered_qx;
	size_t h_tiered_qx_cap;

	trantor_v41_kv_cache kv;
	trantor_v41_kv_cache kv_slots[16];
	int slot_used[16];
	int slot_allocated[16];
	int active_slot;

	int resident_moe_layers;
	int start_layer;
	int end_layer;
	int skip_prefill_stage;
	int64_t vram_total_bytes;
	int64_t vram_used_bytes;
	int64_t routed_resident_bytes;
};

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) uint64_t trantor_v41_hr_generation(void);
__attribute__((weak)) int trantor_v41_hr_try_mhc(
	void *stream,
	const float *s0, const float *s1, const float *s2, const float *s3,
	const void *w_mix, const void *attn_norm, const float *carry_pre,
	float *tmp_buf, float *out_normed,
	int hidden_size, float rms_eps, int norm_dtype);
__attribute__((weak)) int trantor_v41_hr_try_mhc_staged(
	void *stream,
	const float *s0, const float *s1, const float *s2, const float *s3,
	const void *w_mix, const void *attn_norm, const float *carry_pre,
	float *tmp_buf, float *out_normed,
	int hidden_size, float rms_eps, int norm_dtype);
__attribute__((weak)) int trantor_v41_hr_try_attn(
	void *stream,
	const float *q, const float *kv_bank, const int *rowidx, const int *counts,
	const float *sink, float *out,
	int num_tokens, int num_heads, int head_dim, int max_k, float scale,
	const float *win_bank, int start_pos, int win_cap, const int *d_pos,
	unsigned int default_smem_bytes);
__attribute__((weak)) int trantor_v41_hr_try_attn_staged(
	void *stream,
	const float *q, const float *kv_bank, const int *rowidx, const int *counts,
	const float *sink, float *out,
	int num_tokens, int num_heads, int head_dim, int max_k, float scale,
	const float *win_bank, int start_pos, int win_cap, const int *d_pos,
	unsigned int default_smem_bytes);
__attribute__((weak)) int trantor_v41_hr_try_moe_res(
	void *stream,
	int fmt,
	const uint8_t *const *d_expert_w1,
	const uint8_t *const *d_expert_w3,
	const uint8_t *const *d_expert_w2,
	int hidden_size, int moe_inter_size, int top_k, int num_tokens, int num_experts,
	const float *d_ffn_in, const int *d_topk_ids, const float *d_topk_wts,
	float *d_qd, signed char *d_qq, float *d_h, float *d_hqd, signed char *d_hqq,
	float *d_routed_out,
	float swiglu_limit);
__attribute__((weak)) int trantor_v41_hr_try_moe_res_staged(
	void *stream,
	int fmt,
	const uint8_t *const *d_expert_w1,
	const uint8_t *const *d_expert_w3,
	const uint8_t *const *d_expert_w2,
	int hidden_size, int moe_inter_size, int top_k, int num_tokens, int num_experts,
	const float *d_ffn_in, const int *d_topk_ids, const float *d_topk_wts,
	float *d_qd, signed char *d_qq, float *d_h, float *d_hqd, signed char *d_hqq,
	float *d_routed_out,
	float swiglu_limit);
#else
static inline uint64_t (*trantor_v41_hr_generation)(void) = nullptr;
static inline int (*trantor_v41_hr_try_mhc)(void *, const float *, const float *, const float *, const float *, const void *, const void *, const float *, float *, float *, int, float, int) = nullptr;
static inline int (*trantor_v41_hr_try_mhc_staged)(void *, const float *, const float *, const float *, const float *, const void *, const void *, const float *, float *, float *, int, float, int) = nullptr;
static inline int (*trantor_v41_hr_try_attn)(void *, const float *, const float *, const int *, const int *, const float *, float *, int, int, int, int, float, const float *, int, int, const int *, unsigned int) = nullptr;
static inline int (*trantor_v41_hr_try_attn_staged)(void *, const float *, const float *, const int *, const int *, const float *, float *, int, int, int, int, float, const float *, int, int, const int *, unsigned int) = nullptr;
static inline int (*trantor_v41_hr_try_moe_res)(void *, int, const uint8_t *const *, const uint8_t *const *, const uint8_t *const *, int, int, int, int, int, const float *, const int *, const float *, float *, signed char *, float *, float *, signed char *, float *, float) = nullptr;
static inline int (*trantor_v41_hr_try_moe_res_staged)(void *, int, const uint8_t *const *, const uint8_t *const *, const uint8_t *const *, int, int, int, int, int, const float *, const int *, const float *, float *, signed char *, float *, float *, signed char *, float *, float) = nullptr;
#endif
#ifdef TRANTOR_V41_HAS_ATTN_MHC
int trantor_v41_eng_embed_tokens(trantor_v41_cuda_engine *eng, const int32_t *d_token_ids, int num_tokens);
int trantor_v41_eng_mhc_pre(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens);
int trantor_v41_eng_attn_layer(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens, int start_pos);
int trantor_v41_eng_attn_layer_dpos(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens, int start_pos, const int *d_pos);
int trantor_v41_eng_attn_layer_batch(trantor_v41_cuda_engine *eng, int layer_idx, int B, trantor_v41_kv_cache *const *slot_kvs, const int *positions);
int trantor_v41_eng_engram_gpu(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens, const float *h_row_vec);
int trantor_v41_eng_final_tail(trantor_v41_cuda_engine *eng, int num_tokens, float *out_logits_dev);
int trantor_v41_eng_final_tail_batch(trantor_v41_cuda_engine *eng, int B, float *out_logits_dev);
#else
static inline int trantor_v41_eng_embed_tokens(trantor_v41_cuda_engine *eng, const int32_t *d_token_ids, int num_tokens) {
	(void)eng; (void)d_token_ids; (void)num_tokens;
	return 0;
}
static inline int trantor_v41_eng_mhc_pre(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens) {
	(void)eng; (void)layer_idx; (void)num_tokens;
	return 0;
}
static inline int trantor_v41_eng_attn_layer(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens, int start_pos) {
	(void)eng; (void)layer_idx; (void)num_tokens; (void)start_pos;
	return 0;
}
static inline int trantor_v41_eng_attn_layer_dpos(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens, int start_pos, const int *d_pos) {
	(void)eng; (void)layer_idx; (void)num_tokens; (void)start_pos; (void)d_pos;
	return 0;
}
static inline int trantor_v41_eng_attn_layer_batch(trantor_v41_cuda_engine *eng, int layer_idx, int B, trantor_v41_kv_cache *const *slot_kvs, const int *positions) {
	(void)eng; (void)layer_idx; (void)B; (void)slot_kvs; (void)positions;
	return 0;
}
static inline int trantor_v41_eng_engram_gpu(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens, const float *h_row_vec) {
	(void)eng; (void)layer_idx; (void)num_tokens; (void)h_row_vec;
	return 0;
}
static inline int trantor_v41_eng_final_tail(trantor_v41_cuda_engine *eng, int num_tokens, float *out_logits_dev) {
	(void)eng; (void)num_tokens; (void)out_logits_dev;
	return 0;
}
static inline int trantor_v41_eng_final_tail_batch(trantor_v41_cuda_engine *eng, int B, float *out_logits_dev) {
	(void)eng; (void)B; (void)out_logits_dev;
	return 0;
}
#endif

#ifdef TRANTOR_V41_HAS_MOE_HYBRID
int trantor_v41_eng_moe_layer(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens);
#else
static inline int trantor_v41_eng_moe_layer(trantor_v41_cuda_engine *eng, int layer_idx, int num_tokens) {
	(void)eng; (void)layer_idx; (void)num_tokens;
	return 0;
}
#endif
#ifdef __cplusplus
}
#endif

static inline void trantor_v41_free_tensor_dev(trantor_v41_tensor_dev *t) {
	if (!t) return;
	if (t->data) {
		cudaFree(t->data);
		t->data = nullptr;
	}
	if (t->scale) {
		cudaFree(t->scale);
		t->scale = nullptr;
	}
}

static inline void trantor_v41_free_layer_weights(trantor_v41_layer_weights *lw) {
	if (!lw) return;
	trantor_v41_free_tensor_dev(&lw->attn_norm);
	trantor_v41_free_tensor_dev(&lw->ffn_norm);
	trantor_v41_free_tensor_dev(&lw->wq_a);
	trantor_v41_free_tensor_dev(&lw->wq_b);
	trantor_v41_free_tensor_dev(&lw->wkv);
	trantor_v41_free_tensor_dev(&lw->wo_a);
	trantor_v41_free_tensor_dev(&lw->wo_b);
	trantor_v41_free_tensor_dev(&lw->q_norm);
	trantor_v41_free_tensor_dev(&lw->kv_norm);
	trantor_v41_free_tensor_dev(&lw->attn_sink);
	trantor_v41_free_tensor_dev(&lw->mhc_mixes);
	trantor_v41_free_tensor_dev(&lw->mhc_scale);
	trantor_v41_free_tensor_dev(&lw->mhc_base);
	trantor_v41_free_tensor_dev(&lw->mhc_ffn_mixes);
	trantor_v41_free_tensor_dev(&lw->mhc_ffn_scale);
	trantor_v41_free_tensor_dev(&lw->mhc_ffn_base);
	trantor_v41_free_tensor_dev(&lw->idx_wq_b);
	trantor_v41_free_tensor_dev(&lw->idx_wk);
	trantor_v41_free_tensor_dev(&lw->idx_k_norm);
	trantor_v41_free_tensor_dev(&lw->idx_weights_proj);
	trantor_v41_free_tensor_dev(&lw->comp_wkv);
	trantor_v41_free_tensor_dev(&lw->comp_score_w);
	trantor_v41_free_tensor_dev(&lw->comp_norm);
	trantor_v41_free_tensor_dev(&lw->engram_proj);
	trantor_v41_free_tensor_dev(&lw->engram_norm);
	trantor_v41_free_tensor_dev(&lw->router_w);
	trantor_v41_free_tensor_dev(&lw->router_bias);
	trantor_v41_free_tensor_dev(&lw->shared_w1);
	trantor_v41_free_tensor_dev(&lw->shared_w3);
	trantor_v41_free_tensor_dev(&lw->shared_w2);
	if (lw->routed_slab) {
		cudaFree(lw->routed_slab);
		lw->routed_slab = nullptr;
	}
	if (lw->d_expert_w1) { cudaFree(lw->d_expert_w1); lw->d_expert_w1 = nullptr; }
	if (lw->d_expert_w3) { cudaFree(lw->d_expert_w3); lw->d_expert_w3 = nullptr; }
	if (lw->d_expert_w2) { cudaFree(lw->d_expert_w2); lw->d_expert_w2 = nullptr; }
	if (lw->d_expert_s1) { cudaFree(lw->d_expert_s1); lw->d_expert_s1 = nullptr; }
	if (lw->d_expert_s3) { cudaFree(lw->d_expert_s3); lw->d_expert_s3 = nullptr; }
	if (lw->d_expert_s2) { cudaFree(lw->d_expert_s2); lw->d_expert_s2 = nullptr; }
	if (lw->pinned_ranges) {
		for (int i = 0; i < lw->num_pinned_ranges; ++i) {
			if (lw->pinned_ranges[i].ptr) cudaHostUnregister(lw->pinned_ranges[i].ptr);
		}
		free(lw->pinned_ranges);
		lw->pinned_ranges = nullptr;
	}
	lw->num_pinned_ranges = 0;
	if (lw->host_experts) { free(lw->host_experts); lw->host_experts = nullptr; }
	if (lw->h_expert_w1) { free(lw->h_expert_w1); lw->h_expert_w1 = nullptr; }
	if (lw->h_expert_w3) { free(lw->h_expert_w3); lw->h_expert_w3 = nullptr; }
	if (lw->h_expert_w2) { free(lw->h_expert_w2); lw->h_expert_w2 = nullptr; }
	lw->num_host_experts = 0;
}

extern "C" {

int trantor_v41_cuda_engine_destroy(trantor_v41_cuda_engine *eng) {
	if (!eng) return 0;
	if (eng->stream_compute) cudaStreamSynchronize(eng->stream_compute);
	if (eng->stream_transfer) cudaStreamSynchronize(eng->stream_transfer);
	for (int s = 0; s < TRANTOR_V41_MHC_STREAMS; ++s) {
		if (eng->d_streams[s]) cudaFree(eng->d_streams[s]);
	}
	if (eng->d_hidden) cudaFree(eng->d_hidden);
	if (eng->d_attn_norm_out) cudaFree(eng->d_attn_norm_out);
	if (eng->d_mhc_post_buf) cudaFree(eng->d_mhc_post_buf);
	if (eng->d_mhc_comb_buf) cudaFree(eng->d_mhc_comb_buf);
	if (eng->d_mhc_carry_pre) cudaFree(eng->d_mhc_carry_pre);
	if (eng->d_kv_compressed) cudaFree(eng->d_kv_compressed);
	if (eng->d_logits) cudaFree(eng->d_logits);
	if (eng->d_logits_batch) cudaFree(eng->d_logits_batch);
	if (eng->d_token_ids) cudaFree(eng->d_token_ids);
	if (eng->h_embed_buf) cudaFreeHost(eng->h_embed_buf);
	if (eng->d_decode_pos) cudaFree(eng->d_decode_pos);
	if (eng->d_shared_rowidx) cudaFree(eng->d_shared_rowidx);
	if (eng->d_shared_counts) cudaFree(eng->d_shared_counts);
	if (eng->d_scratch) cudaFree(eng->d_scratch);
	if (eng->d_prefill_stage) cudaFree(eng->d_prefill_stage);
	if (eng->d_l1_arena) cudaFree(eng->d_l1_arena);
	if (eng->d_l1_ptrs) cudaFree(eng->d_l1_ptrs);
	if (eng->d_l1_routed_out) cudaFree(eng->d_l1_routed_out);
	if (eng->d_l1_expert_out) cudaFree(eng->d_l1_expert_out);
	if (eng->d_l1_x_sub) cudaFree(eng->d_l1_x_sub);
	if (eng->d_l1_tok_idx) cudaFree(eng->d_l1_tok_idx);
	if (eng->d_l1_tok_ids) cudaFree(eng->d_l1_tok_ids);
	if (eng->d_l1_tok_wts) cudaFree(eng->d_l1_tok_wts);
	if (eng->h_l1_tok_idx) cudaFreeHost(eng->h_l1_tok_idx);
	if (eng->h_l1_tok_wts) cudaFreeHost(eng->h_l1_tok_wts);
	if (eng->d_l1_qd) cudaFree(eng->d_l1_qd);
	if (eng->d_l1_qq) cudaFree(eng->d_l1_qq);
	if (eng->d_l1_h) cudaFree(eng->d_l1_h);
	if (eng->d_l1_hqd) cudaFree(eng->d_l1_hqd);
	if (eng->d_l1_hqq) cudaFree(eng->d_l1_hqq);
	if (eng->h_tiered_qx) free(eng->h_tiered_qx);
	if (eng->kv.d_kv_latent) cudaFree(eng->kv.d_kv_latent);
	if (eng->kv.d_k_rope) cudaFree(eng->kv.d_k_rope);
	if (eng->kv.d_kv_compressed) cudaFree(eng->kv.d_kv_compressed);
	if (eng->kv.d_window_k) cudaFree(eng->kv.d_window_k);
	if (eng->kv.d_window_v) cudaFree(eng->kv.d_window_v);
	for (int l = 0; l < TRANTOR_V41_MAX_LAYERS; ++l) {
		if (eng->kv.d_kv[l]) cudaFree(eng->kv.d_kv[l]);
		if (eng->kv.d_idx_k[l]) cudaFree(eng->kv.d_idx_k[l]);
		if (eng->kv.d_comp_kv[l]) cudaFree(eng->kv.d_comp_kv[l]);
		if (eng->kv.d_comp_scores[l]) cudaFree(eng->kv.d_comp_scores[l]);
		if (eng->kv.d_win_kv[l]) cudaFree(eng->kv.d_win_kv[l]);
		if (eng->d_spec_win_backup[l]) cudaFree(eng->d_spec_win_backup[l]);
		if (eng->d_spec_comp_kv_backup[l]) cudaFree(eng->d_spec_comp_kv_backup[l]);
		if (eng->d_spec_comp_sc_backup[l]) cudaFree(eng->d_spec_comp_sc_backup[l]);
		if (eng->d_spec_comp_kv_hist[l]) cudaFree(eng->d_spec_comp_kv_hist[l]);
		if (eng->d_spec_comp_sc_hist[l]) cudaFree(eng->d_spec_comp_sc_hist[l]);
	}
	for (int s = 1; s < 16; ++s) {
		if (!eng->slot_allocated[s]) continue;
		for (int l = 0; l < TRANTOR_V41_MAX_LAYERS; ++l) {
			if (eng->kv_slots[s].d_kv[l]) cudaFree(eng->kv_slots[s].d_kv[l]);
			if (eng->kv_slots[s].d_idx_k[l]) cudaFree(eng->kv_slots[s].d_idx_k[l]);
			if (eng->kv_slots[s].d_comp_kv[l]) cudaFree(eng->kv_slots[s].d_comp_kv[l]);
			if (eng->kv_slots[s].d_comp_scores[l]) cudaFree(eng->kv_slots[s].d_comp_scores[l]);
			if (eng->kv_slots[s].d_win_kv[l]) cudaFree(eng->kv_slots[s].d_win_kv[l]);
		}
	}
	trantor_v41_free_tensor_dev(&eng->embed_w);
	trantor_v41_free_tensor_dev(&eng->final_norm_w);
	trantor_v41_free_tensor_dev(&eng->head_w);
	for (int l = 0; l < eng->cfg.num_layers && l < TRANTOR_V41_MAX_LAYERS; ++l) {
		trantor_v41_free_layer_weights(&eng->layers[l]);
	}
	if (eng->ev_compute) cudaEventDestroy(eng->ev_compute);
	if (eng->ev_transfer) cudaEventDestroy(eng->ev_transfer);
	if (eng->decode_graph_exec) cudaGraphExecDestroy(eng->decode_graph_exec);
	if (eng->decode_graph) cudaGraphDestroy(eng->decode_graph);
	for (int i = 0; i < 8; ++i) {
		if (eng->seg_graph_exec[i]) cudaGraphExecDestroy(eng->seg_graph_exec[i]);
		if (eng->seg_graph[i]) cudaGraphDestroy(eng->seg_graph[i]);
	}
	if (eng->h_moe_act) cudaFreeHost(eng->h_moe_act);
	if (eng->h_moe_out) cudaFreeHost(eng->h_moe_out);
	for (int i = 0; i < 8; ++i) {
		if (eng->h_engram_row[i]) cudaFreeHost(eng->h_engram_row[i]);
	}
	if (eng->stream_compute) cudaStreamDestroy(eng->stream_compute);
	if (eng->stream_transfer) cudaStreamDestroy(eng->stream_transfer);
	free(eng);
	return 0;
}

int trantor_v41_cuda_engine_create_range(const trantor_v41_engine_cfg *cfg, int start_layer, int end_layer, int skip_prefill_stage, trantor_v41_cuda_engine **out_engine) {
	if (!cfg || !out_engine) return -1;
	if (cfg->num_layers <= 0 || cfg->num_layers > TRANTOR_V41_MAX_LAYERS || cfg->hidden_size <= 0 || cfg->vocab_size <= 0) {
		return -2;
	}
	*out_engine = nullptr;

	trantor_v41_cuda_engine *eng = (trantor_v41_cuda_engine *)calloc(1, sizeof(trantor_v41_cuda_engine));
	if (!eng) return -3;
	eng->cfg = *cfg;
	if (eng->cfg.max_prefill_tokens <= 0) eng->cfg.max_prefill_tokens = 1024;
	if (eng->cfg.max_seq_len <= 0) eng->cfg.max_seq_len = 4096;
	if (eng->cfg.vram_headroom_bytes <= 0) eng->cfg.vram_headroom_bytes = (int64_t)2 << 30;
	int sl = start_layer;
	int el = end_layer;
	if (el <= 0 || el > eng->cfg.num_layers) el = eng->cfg.num_layers;
	if (sl < 0 || sl >= el) {
		sl = 0;
		el = eng->cfg.num_layers;
	}
	eng->start_layer = sl;
	eng->end_layer = el;
	eng->skip_prefill_stage = skip_prefill_stage ? 1 : 0;
	int owned_layers = el - sl;
	int owns_head = (el == eng->cfg.num_layers);

	if (cudaStreamCreateWithFlags(&eng->stream_compute, cudaStreamNonBlocking) != cudaSuccess ||
	    cudaStreamCreateWithFlags(&eng->stream_transfer, cudaStreamNonBlocking) != cudaSuccess ||
	    cudaEventCreateWithFlags(&eng->ev_compute, cudaEventDisableTiming) != cudaSuccess ||
	    cudaEventCreateWithFlags(&eng->ev_transfer, cudaEventDisableTiming) != cudaSuccess) {
		trantor_v41_cuda_engine_destroy(eng);
		return -4;
	}

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
		trantor_v41_cuda_engine_destroy(eng);
		return -5;
	}
	eng->vram_total_bytes = (int64_t)total_b;
	int64_t budget = (cfg->vram_budget_bytes > 0 && cfg->vram_budget_bytes < (int64_t)free_b)
		? cfg->vram_budget_bytes
		: (int64_t)free_b;

	size_t max_t = (size_t)eng->cfg.max_prefill_tokens;
	size_t H = (size_t)eng->cfg.hidden_size;
	size_t stream_bytes = max_t * H * sizeof(float);
	for (int s = 0; s < TRANTOR_V41_MHC_STREAMS; ++s) {
		if (fcuda_alloc_status(cudaMalloc(&eng->d_streams[s], stream_bytes)) != cudaSuccess) {
			trantor_v41_cuda_engine_destroy(eng);
			return -6;
		}
		eng->vram_used_bytes += (int64_t)stream_bytes;
	}
	size_t shared_topk = (size_t)(eng->cfg.index_top_k > 0 ? eng->cfg.index_top_k : eng->cfg.max_seq_len);
	size_t logits_bytes = owns_head ? ((size_t)eng->cfg.vocab_size * sizeof(float)) : 0;
	if (fcuda_alloc_status(cudaMalloc(&eng->d_hidden, stream_bytes)) != cudaSuccess ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_attn_norm_out, stream_bytes)) != cudaSuccess ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_mhc_post_buf, max_t * 4 * sizeof(float))) != cudaSuccess ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_mhc_comb_buf, max_t * 16 * sizeof(float))) != cudaSuccess ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_mhc_carry_pre, max_t * 4 * sizeof(float))) != cudaSuccess ||
	    (owns_head && fcuda_alloc_status(cudaMalloc(&eng->d_logits, logits_bytes)) != cudaSuccess) ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_token_ids, max_t * sizeof(int32_t))) != cudaSuccess ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_shared_rowidx, max_t * shared_topk * sizeof(int))) != cudaSuccess ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_shared_counts, max_t * sizeof(int))) != cudaSuccess) {
		trantor_v41_cuda_engine_destroy(eng);
		return -7;
	}
	eng->vram_used_bytes += (int64_t)(stream_bytes * 2 + max_t * 24 * sizeof(float) + logits_bytes + max_t * sizeof(int32_t) + max_t * (shared_topk + 1) * sizeof(int));

	eng->kv.max_seq_len = eng->cfg.max_seq_len;
	eng->kv.total_bytes = 0;
	if (eng->cfg.kv_quant_dtype == 0) {
		size_t kv_lat_bytes = (size_t)owned_layers * (size_t)eng->cfg.max_seq_len * (size_t)(eng->cfg.kv_lora_rank > 0 ? eng->cfg.kv_lora_rank : 512) * sizeof(uint16_t);
		size_t kv_rope_bytes = (size_t)owned_layers * (size_t)eng->cfg.max_seq_len * (size_t)(eng->cfg.rope_dim > 0 ? eng->cfg.rope_dim : 64) * sizeof(uint16_t);
		if (fcuda_alloc_status(cudaMalloc(&eng->kv.d_kv_latent, kv_lat_bytes)) != cudaSuccess ||
		    fcuda_alloc_status(cudaMalloc(&eng->kv.d_k_rope, kv_rope_bytes)) != cudaSuccess) {
			trantor_v41_cuda_engine_destroy(eng);
			return -8;
		}
		eng->kv.total_bytes = kv_lat_bytes + kv_rope_bytes;
	}
	int kv_hd = eng->cfg.head_dim > 0 ? eng->cfg.head_dim : 128;
	int idx_hd = eng->cfg.index_head_dim > 0 ? eng->cfg.index_head_dim : 128;
	uint8_t ext_kv_src[TRANTOR_V41_MAX_LAYERS];
	memset(ext_kv_src, 0, sizeof(ext_kv_src));
	for (int l = sl; l < el; ++l) {
		size_t win_b = (size_t)128 * (size_t)kv_hd * sizeof(float);
		if (fcuda_alloc_status(cudaMalloc(&eng->kv.d_win_kv[l], win_b)) != cudaSuccess) {
			trantor_v41_cuda_engine_destroy(eng);
			return -8;
		}
		eng->kv.total_bytes += win_b;
		if (eng->cfg.layer_kv_source[l] >= 0) {
			int src = eng->cfg.layer_kv_source[l];
			if (src >= 0 && src < sl && src < TRANTOR_V41_MAX_LAYERS) {
				ext_kv_src[src] = 1;
			}
			continue;
		}
		size_t layer_kv_b = (size_t)eng->cfg.max_seq_len * (size_t)kv_hd * sizeof(float);
		size_t layer_idx_b = (size_t)eng->cfg.max_seq_len * (size_t)idx_hd * sizeof(float);
		if (fcuda_alloc_status(cudaMalloc(&eng->kv.d_kv[l], layer_kv_b)) != cudaSuccess ||
		    fcuda_alloc_status(cudaMalloc(&eng->kv.d_idx_k[l], layer_idx_b)) != cudaSuccess) {
			trantor_v41_cuda_engine_destroy(eng);
			return -8;
		}
		eng->kv.total_bytes += layer_kv_b + layer_idx_b;
		int ratio = eng->cfg.layer_compress_ratio[l];
		if (ratio > 1) {
			size_t comp_b = (size_t)ratio * (size_t)kv_hd * sizeof(float);
			if (fcuda_alloc_status(cudaMalloc(&eng->kv.d_comp_kv[l], comp_b)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&eng->kv.d_comp_scores[l], comp_b)) != cudaSuccess) {
				trantor_v41_cuda_engine_destroy(eng);
				return -8;
			}
			cudaMemset(eng->kv.d_comp_scores[l], 0, comp_b);
			eng->kv.total_bytes += 2 * comp_b;
		}
	}
	for (int src = 0; src < sl && src < TRANTOR_V41_MAX_LAYERS; ++src) {
		if (!ext_kv_src[src]) continue;
		size_t layer_kv_b = (size_t)eng->cfg.max_seq_len * (size_t)kv_hd * sizeof(float);
		size_t layer_idx_b = (size_t)eng->cfg.max_seq_len * (size_t)idx_hd * sizeof(float);
		if (fcuda_alloc_status(cudaMalloc(&eng->kv.d_kv[src], layer_kv_b)) != cudaSuccess ||
		    fcuda_alloc_status(cudaMalloc(&eng->kv.d_idx_k[src], layer_idx_b)) != cudaSuccess) {
			trantor_v41_cuda_engine_destroy(eng);
			return -8;
		}
		eng->kv.total_bytes += layer_kv_b + layer_idx_b;
	}
	eng->vram_used_bytes += (int64_t)eng->kv.total_bytes;

	size_t scratch_b = (size_t)256 << 20;
	if (fcuda_alloc_status(cudaMalloc(&eng->d_scratch, scratch_b)) != cudaSuccess) {
		trantor_v41_cuda_engine_destroy(eng);
		return -9;
	}
	eng->scratch_bytes = scratch_b;
	eng->vram_used_bytes += (int64_t)scratch_b;

	if (!eng->skip_prefill_stage && eng->cfg.num_experts > 0 && (eng->cfg.hidden_size % 256 == 0) && (eng->cfg.moe_inter_size % 256 == 0)) {
		int64_t max_routed_b = 0;
		for (int l = sl; l < el; ++l) {
			if (cfg->layer_routed_bytes[l] > max_routed_b) max_routed_b = cfg->layer_routed_bytes[l];
		}
		if (max_routed_b > 0) {
			int64_t stage_cap = (int64_t)768 << 20;
			if (max_routed_b > stage_cap) max_routed_b = stage_cap;
			int k_act = eng->cfg.top_k > 0 ? eng->cfg.top_k : 8;
			int max_pairs = (int)max_t * k_act;
			size_t rcap = (size_t)max_pairs + (size_t)15 * (size_t)eng->cfg.num_experts;
			size_t mmq_b = rcap * ((size_t)H * 2 + (size_t)eng->cfg.moe_inter_size * 10 + (size_t)H * 4);
			int64_t avail = budget - eng->vram_used_bytes - eng->cfg.non_routed_bytes - eng->cfg.vram_headroom_bytes;
			if (max_routed_b + (int64_t)mmq_b < avail) {
				if (fcuda_alloc_status(cudaMalloc(&eng->d_prefill_stage, (size_t)max_routed_b)) == cudaSuccess) {
					eng->prefill_stage_bytes = (size_t)max_routed_b;
					eng->vram_used_bytes += max_routed_b;
				}
#ifdef TRANTOR_V41_PREFILL_MMQ_CUH
				if (fcuda_v41_prefill_mmq_reserve(max_pairs, eng->cfg.num_experts, (int)H, eng->cfg.moe_inter_size) == 0) {
					eng->vram_used_bytes += (int64_t)mmq_b;
				}
#endif
			}
		}
	}

	size_t h_moe_b = max_t * H * sizeof(float);
	if (cudaMallocHost(&eng->h_moe_act, h_moe_b) != cudaSuccess ||
	    cudaMallocHost(&eng->h_moe_out, h_moe_b) != cudaSuccess ||
	    fcuda_alloc_status(cudaMalloc(&eng->d_decode_pos, sizeof(int))) != cudaSuccess) {
		trantor_v41_cuda_engine_destroy(eng);
		return -10;
	}
	eng->h_moe_buf_bytes = h_moe_b;

	if (!eng->cfg.defer_routed_alloc) {
		int64_t remaining = budget - eng->vram_used_bytes - eng->cfg.non_routed_bytes - eng->cfg.vram_headroom_bytes;
		for (int l = sl; l < el; ++l) {
			int64_t lb = cfg->layer_routed_bytes[l];
			if (lb > 0 && lb <= remaining) {
				if (fcuda_alloc_status(cudaMalloc(&eng->layers[l].routed_slab, (size_t)lb)) == cudaSuccess) {
					eng->layers[l].routed_slab_bytes = (size_t)lb;
					eng->layers[l].is_resident = 1;
					eng->resident_moe_layers++;
					eng->routed_resident_bytes += lb;
					eng->vram_used_bytes += lb;
					remaining -= lb;
				} else {
					break;
				}
			} else {
				break;
			}
		}
	}

	*out_engine = eng;
	return 0;
}

int trantor_v41_cuda_engine_create(const trantor_v41_engine_cfg *cfg, trantor_v41_cuda_engine **out_engine) {
	if (!cfg) return -1;
	return trantor_v41_cuda_engine_create_range(cfg, 0, cfg->num_layers, 0, out_engine);
}

int trantor_v41_cuda_engine_allocate_routed(trantor_v41_cuda_engine *eng) {
	if (!eng) return -1;
	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -2;
	int64_t remaining = (int64_t)free_b - eng->cfg.vram_headroom_bytes;
	if (eng->cfg.vram_budget_bytes > 0) {
		int64_t cap = eng->cfg.vram_budget_bytes - eng->vram_used_bytes - eng->cfg.vram_headroom_bytes;
		if (cap < remaining) remaining = cap;
	}
	for (int l = eng->start_layer; l < eng->end_layer; ++l) {
		if (eng->layers[l].is_resident) continue;
		int64_t lb = eng->cfg.layer_routed_bytes[l];
		if (lb > 0 && lb <= remaining) {
			if (fcuda_alloc_status(cudaMalloc(&eng->layers[l].routed_slab, (size_t)lb)) == cudaSuccess) {
				eng->layers[l].routed_slab_bytes = (size_t)lb;
				eng->layers[l].is_resident = 1;
				eng->resident_moe_layers++;
				eng->routed_resident_bytes += lb;
				eng->vram_used_bytes += lb;
				remaining -= lb;
			} else {
				break;
			}
		} else {
			break;
		}
	}
	return 0;
}

int trantor_v41_cuda_engine_stats(const trantor_v41_cuda_engine *eng, trantor_v41_engine_stats *out_stats) {
	if (!eng || !out_stats) return -1;
	memset(out_stats, 0, sizeof(*out_stats));
	out_stats->num_layers = eng->cfg.num_layers;
	out_stats->resident_moe_layers = eng->resident_moe_layers;
	out_stats->vram_total_bytes = eng->vram_total_bytes;
	out_stats->vram_used_bytes = eng->vram_used_bytes;
	out_stats->vram_free_bytes = eng->vram_total_bytes - eng->vram_used_bytes;
	out_stats->kv_cache_bytes = (int64_t)eng->kv.total_bytes;
	out_stats->scratch_bytes = (int64_t)eng->scratch_bytes;
	out_stats->routed_resident_bytes = eng->routed_resident_bytes;
	out_stats->cur_pos = eng->kv.cur_pos;
	return 0;
}

int trantor_v41_cuda_engine_upload_tensor(trantor_v41_cuda_engine *eng, trantor_v41_tensor_dev *dst, const void *host_data, size_t data_bytes, const void *host_scale, size_t scale_bytes, int dtype, int rows, int cols) {
	if (!eng || !dst || !host_data || data_bytes == 0) return -1;
	trantor_v41_free_tensor_dev(dst);
	float gscale = 1.0f;
	if (dtype == TRANTOR_V41_DTYPE_MXFP4 && host_scale && scale_bytes > 4) {
		memcpy(&gscale, (const uint8_t *)host_scale + (scale_bytes - 4), sizeof(float));
		scale_bytes -= 4;
	}
	if (fcuda_alloc_status(cudaMalloc(&dst->data, data_bytes)) != cudaSuccess) return -2;
	if (cudaMemcpyAsync(dst->data, host_data, data_bytes, cudaMemcpyHostToDevice, eng->stream_transfer) != cudaSuccess) {
		trantor_v41_free_tensor_dev(dst);
		return -3;
	}
	if (host_scale && scale_bytes > 0) {
		if (fcuda_alloc_status(cudaMalloc(&dst->scale, scale_bytes)) != cudaSuccess) {
			trantor_v41_free_tensor_dev(dst);
			return -4;
		}
		if (cudaMemcpyAsync(dst->scale, host_scale, scale_bytes, cudaMemcpyHostToDevice, eng->stream_transfer) != cudaSuccess) {
			trantor_v41_free_tensor_dev(dst);
			return -5;
		}
	}
	dst->data_bytes = data_bytes;
	dst->scale_bytes = scale_bytes;
	dst->dtype = dtype;
	dst->rows = rows;
	dst->cols = cols;
	dst->global_scale = gscale;
	eng->vram_used_bytes += (int64_t)(data_bytes + scale_bytes);
	cudaStreamSynchronize(eng->stream_transfer);
	return 0;
}

static inline trantor_v41_tensor_dev *trantor_v41_resolve_tensor_slot(trantor_v41_cuda_engine *eng, int layer_idx, const char *slot) {
	if (!eng || !slot) return nullptr;
	if (layer_idx < 0) {
		if (strcmp(slot, "embed_w") == 0) return &eng->embed_w;
		if (strcmp(slot, "final_norm_w") == 0) return &eng->final_norm_w;
		if (strcmp(slot, "head_w") == 0) return &eng->head_w;
		return nullptr;
	}
	if (layer_idx >= eng->cfg.num_layers || layer_idx >= TRANTOR_V41_MAX_LAYERS) return nullptr;
	trantor_v41_layer_weights *lw = &eng->layers[layer_idx];
	if (strcmp(slot, "attn_norm") == 0) return &lw->attn_norm;
	if (strcmp(slot, "ffn_norm") == 0) return &lw->ffn_norm;
	if (strcmp(slot, "wq_a") == 0) return &lw->wq_a;
	if (strcmp(slot, "wq_b") == 0) return &lw->wq_b;
	if (strcmp(slot, "wkv") == 0) return &lw->wkv;
	if (strcmp(slot, "wo_a") == 0) return &lw->wo_a;
	if (strcmp(slot, "wo_b") == 0) return &lw->wo_b;
	if (strcmp(slot, "q_norm") == 0) return &lw->q_norm;
	if (strcmp(slot, "kv_norm") == 0) return &lw->kv_norm;
	if (strcmp(slot, "attn_sink") == 0) return &lw->attn_sink;
	if (strcmp(slot, "mhc_mixes") == 0) return &lw->mhc_mixes;
	if (strcmp(slot, "mhc_scale") == 0) return &lw->mhc_scale;
	if (strcmp(slot, "mhc_base") == 0) return &lw->mhc_base;
	if (strcmp(slot, "mhc_ffn_mixes") == 0) return &lw->mhc_ffn_mixes;
	if (strcmp(slot, "mhc_ffn_scale") == 0) return &lw->mhc_ffn_scale;
	if (strcmp(slot, "mhc_ffn_base") == 0) return &lw->mhc_ffn_base;
	if (strcmp(slot, "idx_wq_b") == 0) return &lw->idx_wq_b;
	if (strcmp(slot, "idx_wk") == 0) return &lw->idx_wk;
	if (strcmp(slot, "idx_k_norm") == 0) return &lw->idx_k_norm;
	if (strcmp(slot, "idx_weights_proj") == 0) return &lw->idx_weights_proj;
	if (strcmp(slot, "comp_wkv") == 0) return &lw->comp_wkv;
	if (strcmp(slot, "comp_score_w") == 0) return &lw->comp_score_w;
	if (strcmp(slot, "comp_norm") == 0) return &lw->comp_norm;
	if (strcmp(slot, "engram_proj") == 0) return &lw->engram_proj;
	if (strcmp(slot, "engram_norm") == 0) return &lw->engram_norm;
	if (strcmp(slot, "router_w") == 0) return &lw->router_w;
	if (strcmp(slot, "router_bias") == 0) return &lw->router_bias;
	if (strcmp(slot, "shared_w1") == 0) return &lw->shared_w1;
	if (strcmp(slot, "shared_w3") == 0) return &lw->shared_w3;
	if (strcmp(slot, "shared_w2") == 0) return &lw->shared_w2;
	return nullptr;
}

int trantor_v41_cuda_engine_upload_named_tensor(trantor_v41_cuda_engine *eng, int layer_idx, const char *slot, const void *host_data, size_t data_bytes, const void *host_scale, size_t scale_bytes, int dtype, int rows, int cols) {
	trantor_v41_tensor_dev *dst = trantor_v41_resolve_tensor_slot(eng, layer_idx, slot);
	if (!dst) return -10;
	if (layer_idx >= 0 && layer_idx < eng->cfg.num_layers && strcmp(slot, "idx_wk") == 0 && !eng->kv.d_idx_k[layer_idx]) {
		int idx_hd = eng->cfg.index_head_dim > 0 ? eng->cfg.index_head_dim : 128;
		size_t layer_idx_b = (size_t)eng->cfg.max_seq_len * (size_t)idx_hd * sizeof(float);
		if (fcuda_alloc_status(cudaMalloc(&eng->kv.d_idx_k[layer_idx], layer_idx_b)) == cudaSuccess) {
			eng->kv.total_bytes += layer_idx_b;
			eng->vram_used_bytes += (int64_t)layer_idx_b;
		}
	}
	return trantor_v41_cuda_engine_upload_tensor(eng, dst, host_data, data_bytes, host_scale, scale_bytes, dtype, rows, cols);
}

int trantor_v41_cuda_engine_set_mhc_transposed(trantor_v41_cuda_engine *eng, int layer_idx, int transposed) {
	if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || layer_idx >= TRANTOR_V41_MAX_LAYERS) return -1;
	eng->layers[layer_idx].mhc_transposed = transposed;
	return 0;
}

static inline size_t trantor_v41_iq_block_bytes(int expert_dtype) {
	switch (expert_dtype) {
		case TRANTOR_V41_DTYPE_IQ2_XXS: return 66;
		case TRANTOR_V41_DTYPE_IQ2_XS:  return 74;
		case TRANTOR_V41_DTYPE_IQ1_M:   return 56;
		case TRANTOR_V41_DTYPE_Q2_K:    return 84;
		default:                    return 0;
	}
}

int trantor_v41_cuda_engine_upload_routed_layer(trantor_v41_cuda_engine *eng, int layer_idx, const void *host_slab, size_t slab_bytes, int expert_dtype) {
	if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.num_layers || !host_slab || slab_bytes == 0) return -1;
	trantor_v41_layer_weights *lw = &eng->layers[layer_idx];
	if (!lw->is_resident || !lw->routed_slab || slab_bytes > lw->routed_slab_bytes) return -2;
	if (cudaMemcpyAsync(lw->routed_slab, host_slab, slab_bytes, cudaMemcpyHostToDevice, eng->stream_transfer) != cudaSuccess) {
		return -3;
	}
	lw->expert_dtype = expert_dtype;
	int E = eng->cfg.num_experts;
	int H = eng->cfg.hidden_size;
	int ff = eng->cfg.moe_inter_size;
	int dt1 = (expert_dtype & 0x1000000) ? (expert_dtype & 0xFF) : expert_dtype;
	int dt3 = (expert_dtype & 0x1000000) ? ((expert_dtype >> 8) & 0xFF) : expert_dtype;
	int dt2 = (expert_dtype & 0x1000000) ? ((expert_dtype >> 16) & 0xFF) : expert_dtype;
	size_t blk_b1 = trantor_v41_iq_block_bytes(dt1);
	size_t blk_b3 = trantor_v41_iq_block_bytes(dt3);
	size_t blk_b2 = trantor_v41_iq_block_bytes(dt2);
	if (E > 0 && H > 0 && ff > 0 && blk_b1 > 0 && blk_b3 > 0 && blk_b2 > 0 && (H % 256 == 0) && (ff % 256 == 0)) {
		size_t w1_bytes = (size_t)ff * (size_t)(H / 256) * blk_b1;
		size_t w3_bytes = (size_t)ff * (size_t)(H / 256) * blk_b3;
		size_t w2_bytes = (size_t)H * (size_t)(ff / 256) * blk_b2;
		size_t expected = (size_t)E * (w1_bytes + w3_bytes + w2_bytes);
		if (slab_bytes == expected) {
			if (lw->d_expert_w1) { cudaFree(lw->d_expert_w1); lw->d_expert_w1 = nullptr; }
			if (lw->d_expert_w3) { cudaFree(lw->d_expert_w3); lw->d_expert_w3 = nullptr; }
			if (lw->d_expert_w2) { cudaFree(lw->d_expert_w2); lw->d_expert_w2 = nullptr; }
			void **h_w1 = (void **)malloc((size_t)E * sizeof(void *));
			void **h_w3 = (void **)malloc((size_t)E * sizeof(void *));
			void **h_w2 = (void **)malloc((size_t)E * sizeof(void *));
			if (!h_w1 || !h_w3 || !h_w2) {
				free(h_w1); free(h_w3); free(h_w2);
				return -4;
			}
			uint8_t *base = (uint8_t *)lw->routed_slab;
			size_t w3_base = (size_t)E * w1_bytes;
			size_t w2_base = w3_base + (size_t)E * w3_bytes;
			for (int e = 0; e < E; ++e) {
				h_w1[e] = base + (size_t)e * w1_bytes;
				h_w3[e] = base + w3_base + (size_t)e * w3_bytes;
				h_w2[e] = base + w2_base + (size_t)e * w2_bytes;
			}
			if (fcuda_alloc_status(cudaMalloc(&lw->d_expert_w1, (size_t)E * sizeof(void *))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&lw->d_expert_w3, (size_t)E * sizeof(void *))) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&lw->d_expert_w2, (size_t)E * sizeof(void *))) != cudaSuccess ||
			    cudaMemcpyAsync(lw->d_expert_w1, h_w1, (size_t)E * sizeof(void *), cudaMemcpyHostToDevice, eng->stream_transfer) != cudaSuccess ||
			    cudaMemcpyAsync(lw->d_expert_w3, h_w3, (size_t)E * sizeof(void *), cudaMemcpyHostToDevice, eng->stream_transfer) != cudaSuccess ||
			    cudaMemcpyAsync(lw->d_expert_w2, h_w2, (size_t)E * sizeof(void *), cudaMemcpyHostToDevice, eng->stream_transfer) != cudaSuccess) {
				free(h_w1); free(h_w3); free(h_w2);
				return -5;
			}
			cudaStreamSynchronize(eng->stream_transfer);
			free(h_w1); free(h_w3); free(h_w2);
			return 0;
		}
	}
	cudaStreamSynchronize(eng->stream_transfer);
	return 0;
}

int trantor_v41_cuda_engine_register_engram(trantor_v41_cuda_engine *eng, trantor_v41_engram_fn fn, void *ctx) {
	if (!eng) return -1;
	eng->engram_fn = fn;
	eng->engram_ctx = ctx;
	return 0;
}

int trantor_v41_cuda_engine_register_engram_gather(trantor_v41_cuda_engine *eng, trantor_v41_engram_gather_fn fn, void *ctx) {
	if (!eng) return -1;
	eng->engram_gather_fn = fn;
	eng->engram_gather_ctx = ctx;
	return 0;
}

int trantor_v41_cuda_engine_register_embed_gather(trantor_v41_cuda_engine *eng, trantor_v41_embed_gather_fn fn, void *ctx) {
	if (!eng) return -1;
	eng->embed_gather_fn = fn;
	eng->embed_gather_ctx = ctx;
	return 0;
}

static int v41_stage_host_embed(trantor_v41_cuda_engine *eng, const int32_t *token_ids, int num_tokens) {
	if (eng->embed_w.data || !eng->embed_gather_fn) return 0;
	size_t need = (size_t)num_tokens * (size_t)eng->cfg.hidden_size * sizeof(float);
	if (need > eng->h_embed_buf_bytes) {
		if (eng->h_embed_buf) { cudaFreeHost(eng->h_embed_buf); eng->h_embed_buf = nullptr; eng->h_embed_buf_bytes = 0; }
		if (cudaMallocHost(&eng->h_embed_buf, need) != cudaSuccess) return -6;
		eng->h_embed_buf_bytes = need;
	}
	int rc = eng->embed_gather_fn(eng->embed_gather_ctx, const_cast<int32_t *>(token_ids), num_tokens, eng->cfg.hidden_size, eng->h_embed_buf);
	if (rc != 0) return rc;
	if (cudaMemcpyAsync(eng->d_streams[0], eng->h_embed_buf, need, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
		return -5;
	}
	return 0;
}

int trantor_v41_copy_streams_d2h(trantor_v41_cuda_engine *eng, int num_tokens, float *h0, float *h1, float *h2, float *h3) {
	if (!eng || num_tokens <= 0) return -1;
	size_t bytes = (size_t)num_tokens * (size_t)eng->cfg.hidden_size * sizeof(float);
	if (cudaMemcpy(h0, eng->d_streams[0], bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
	    cudaMemcpy(h1, eng->d_streams[1], bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
	    cudaMemcpy(h2, eng->d_streams[2], bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
	    cudaMemcpy(h3, eng->d_streams[3], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
		return -2;
	}
	return 0;
}

int trantor_v41_copy_streams_h2d(trantor_v41_cuda_engine *eng, int num_tokens, const float *h0, const float *h1, const float *h2, const float *h3) {
	if (!eng || num_tokens <= 0) return -1;
	size_t bytes = (size_t)num_tokens * (size_t)eng->cfg.hidden_size * sizeof(float);
	if (cudaMemcpy(eng->d_streams[0], h0, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(eng->d_streams[1], h1, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(eng->d_streams[2], h2, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(eng->d_streams[3], h3, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
		return -2;
	}
	return 0;
}

int trantor_v41_cuda_engine_prefill(trantor_v41_cuda_engine *eng, const int32_t *token_ids, int num_tokens, int start_pos, float *out_logits, int want_logits) {
	if (!eng || !token_ids || num_tokens <= 0 || num_tokens > eng->cfg.max_prefill_tokens) return -1;
	if (start_pos < 0 || start_pos + num_tokens > eng->cfg.max_seq_len) return -2;
	if (want_logits && !out_logits) return -3;
	if (!eng->spec_snap_recording) eng->spec_snap_valid = 0;

	if (cudaMemcpyAsync(eng->d_token_ids, token_ids, (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
		return -4;
	}
	int sync_dbg = getenv("TRANTOR_V41_SYNC_DEBUG") && getenv("TRANTOR_V41_SYNC_DEBUG")[0] == '1';
	auto check_sync = [&](int l, const char *phase) -> int {
		if (!sync_dbg) return 0;
		cudaError_t se = cudaStreamSynchronize(eng->stream_compute);
		if (se != cudaSuccess) {
			fprintf(stderr, "trantor_v41_prefill[SYNC]: layer=%d phase=%s cuda=%s\n", l, phase, cudaGetErrorString(se));
			return -7;
		}
		return 0;
	};
	int prof = getenv("TRANTOR_V41_CUDA_ENGINE_PROFILE") && getenv("TRANTOR_V41_CUDA_ENGINE_PROFILE")[0] == '1';
	static int prof_dec_cnt = 0;
	cudaEvent_t pe0 = nullptr, pe1 = nullptr;
	float t_emb = 0.0f, t_mhc = 0.0f, t_attn = 0.0f, t_moe_res = 0.0f, t_moe_host = 0.0f, t_tail = 0.0f, t_d2h = 0.0f;
	if (prof) {
		cudaEventCreate(&pe0);
		cudaEventCreate(&pe1);
	}
	auto prof_begin = [&]() {
		if (prof && pe0) cudaEventRecord(pe0, eng->stream_compute);
	};
	auto prof_end = [&](float &acc) {
		if (prof && pe0 && pe1) {
			cudaEventRecord(pe1, eng->stream_compute);
			cudaEventSynchronize(pe1);
			float ms = 0.0f;
			cudaEventElapsedTime(&ms, pe0, pe1);
			acc += ms;
		}
	};

	int dbg_norm = getenv("TRANTOR_V41_DEBUG_NORM") && getenv("TRANTOR_V41_DEBUG_NORM")[0] == '1';
	const char *parity_env = getenv("TRANTOR_V41_CUDA_ENGINE_PARITY_DUMP");
	int parity_dump = (parity_env && parity_env[0] == '1');
	static int dbg_norm_done = 0;
	int do_dbg = (dbg_norm || parity_dump) && !dbg_norm_done && start_pos == 0 && num_tokens > 1;
	auto print_vec_norm = [&](const char *tag, int layer, const float *d_ptr, int n) {
		if (!do_dbg || !d_ptr || n <= 0) return;
		int sample = n < 4096 ? n : 4096;
		float *tmp = (float *)malloc((size_t)sample * sizeof(float));
		if (!tmp) return;
		if (cudaMemcpyAsync(tmp, d_ptr, (size_t)sample * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_compute) == cudaSuccess &&
		    cudaStreamSynchronize(eng->stream_compute) == cudaSuccess) {
			double ss = 0.0;
			int nans = 0;
			for (int i = 0; i < sample; ++i) {
				if (!isfinite(tmp[i])) { ++nans; } else { ss += (double)tmp[i] * (double)tmp[i]; }
			}
			fprintf(stderr, "trantor_v41_dbg[%s l=%d]: rms=%.5f nans=%d first3=(%.4f,%.4f,%.4f)\n",
				tag, layer, sqrt(ss / (double)sample), nans, tmp[0], sample > 1 ? tmp[1] : 0.0f, sample > 2 ? tmp[2] : 0.0f);
		}
		free(tmp);
	};
	if (do_dbg) {
		fprintf(stderr, "trantor_v41_dbg[cfg]: L=%d H=%d nH=%d hd=%d kv_rank=%d q_rank=%d rope_dim=%d theta=%.1f comp_theta=%.1f route_scale=%.3f logit_scale=%.3f ratio0=%d win0=%d src0=%d\n",
			eng->cfg.num_layers, eng->cfg.hidden_size, eng->cfg.num_heads, eng->cfg.head_dim,
			eng->cfg.kv_lora_rank, eng->cfg.q_lora_rank, eng->cfg.rope_dim,
			eng->cfg.rope_theta, eng->cfg.compress_rope_theta, eng->cfg.route_scale, eng->cfg.logit_scale,
			eng->cfg.layer_compress_ratio[0], eng->cfg.layer_window[0], eng->cfg.layer_kv_source[0]);
	}

	int rc = 0;
	auto run_engram = [&](int l) -> int {
		if (!eng->cfg.layer_has_engram[l]) return 0;
		const trantor_v41_layer_weights &lw = eng->layers[l];
		if (eng->engram_gather_fn && lw.engram_proj.data && lw.engram_norm.data) {
			int in_dim = lw.engram_proj.cols;
			size_t need = (size_t)num_tokens * (size_t)in_dim * sizeof(float);
			int ridx = eng->h_engram_ring_idx & 7;
			eng->h_engram_ring_idx = (eng->h_engram_ring_idx + 1) & 7;
			if (need > eng->h_engram_row_bytes[ridx]) {
				if (eng->h_engram_row[ridx]) { cudaFreeHost(eng->h_engram_row[ridx]); eng->h_engram_row[ridx] = nullptr; eng->h_engram_row_bytes[ridx] = 0; }
				if (cudaMallocHost(&eng->h_engram_row[ridx], need) != cudaSuccess) return -6;
				eng->h_engram_row_bytes[ridx] = need;
			}
			int erc = 0;
			if (num_tokens == 1 && eng->engram_gather_batch_fn) {
				int slot = eng->active_slot;
				erc = eng->engram_gather_batch_fn(eng->engram_gather_batch_ctx, l, 1, &slot, in_dim, eng->h_engram_row[ridx]);
			} else {
				erc = eng->engram_gather_fn(eng->engram_gather_ctx, l, num_tokens, in_dim, eng->h_engram_row[ridx]);
			}
			if (erc != 0) return erc;
			return trantor_v41_eng_engram_gpu(eng, l, num_tokens, eng->h_engram_row[ridx]);
		}
		if (eng->engram_fn) {
			if (cudaStreamSynchronize(eng->stream_compute) != cudaSuccess) return -6;
			return eng->engram_fn(eng->engram_ctx, l, num_tokens, eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3]);
		}
		return 0;
	};

	const char *ng_env = getenv("TRANTOR_V41_NO_GRAPH");
	const int no_graph = (ng_env && ng_env[0] == '1');
	if (num_tokens == 1 && eng->active_slot == 0 && !do_dbg && !prof && !no_graph && eng->d_decode_pos && eng->seg_graph_valid >= 0) {
		int resident_end = 0;
		while (resident_end < eng->cfg.num_layers && eng->layers[resident_end].is_resident) {
			resident_end++;
		}
		uint64_t cur_hr_gen = trantor_v41_hr_generation ? trantor_v41_hr_generation() : 0;
		if (eng->seg_graph_valid == 1 && eng->seg_graph_hr_gen != cur_hr_gen) {
			for (int s = 0; s < 8; ++s) {
				if (eng->seg_graph_exec[s]) { cudaGraphExecDestroy(eng->seg_graph_exec[s]); eng->seg_graph_exec[s] = nullptr; }
				if (eng->seg_graph[s]) { cudaGraphDestroy(eng->seg_graph[s]); eng->seg_graph[s] = nullptr; }
			}
			eng->seg_graph_valid = 0;
		}
		if (resident_end > 0 && eng->seg_graph_valid == 0) {
			int ns = 0, cur = 0;
			int cap_ok = eng->cfg.layer_has_engram[0] ? 0 : 1;
			for (int l = 0; l < resident_end && cap_ok; ++l) {
				if (l > cur && eng->cfg.layer_has_engram[l]) {
					if (ns >= 7) {
						cap_ok = 0;
						break;
					}
					eng->seg_start[ns] = cur;
					eng->seg_end[ns] = l;
					ns++;
					cur = l;
				}
			}
			eng->seg_start[ns] = cur;
			eng->seg_end[ns] = resident_end;
			ns++;
			eng->num_segs = ns;
			for (int s = 0; s < ns && cap_ok; ++s) {
				if (cudaStreamBeginCapture(eng->stream_compute, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
					cap_ok = 0;
					break;
				}
				int crc = 0;
				if (s == 0) crc = trantor_v41_eng_embed_tokens(eng, eng->d_token_ids, 1);
				for (int l = eng->seg_start[s]; crc == 0 && l < eng->seg_end[s]; ++l) {
					crc = trantor_v41_eng_mhc_pre(eng, l, 1);
					if (crc == 0) crc = trantor_v41_eng_attn_layer_dpos(eng, l, 1, start_pos, eng->d_decode_pos);
					if (crc == 0) crc = trantor_v41_eng_moe_layer(eng, l, 1);
				}
				cudaGraph_t g = nullptr;
				cudaError_t end_e = cudaStreamEndCapture(eng->stream_compute, &g);
				cudaGraphExec_t ex = nullptr;
				if (crc != 0 || end_e != cudaSuccess || !g ||
				    cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0) != cudaSuccess) {
					if (g) cudaGraphDestroy(g);
					cap_ok = 0;
					break;
				}
				eng->seg_graph[s] = g;
				eng->seg_graph_exec[s] = ex;
			}
			if (cap_ok) {
				eng->seg_graph_hr_gen = cur_hr_gen;
				eng->seg_graph_valid = 1;
			} else {
				for (int s = 0; s < 8; ++s) {
					if (eng->seg_graph_exec[s]) { cudaGraphExecDestroy(eng->seg_graph_exec[s]); eng->seg_graph_exec[s] = nullptr; }
					if (eng->seg_graph[s]) { cudaGraphDestroy(eng->seg_graph[s]); eng->seg_graph[s] = nullptr; }
				}
				eng->seg_graph_valid = -1;
			}
		}
		if (eng->seg_graph_valid == 1) {
			if (cudaMemcpyAsync(eng->d_decode_pos, &start_pos, sizeof(int), cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
				return -5;
			}
			if (v41_stage_host_embed(eng, token_ids, num_tokens) != 0) {
				return -5;
			}
			for (int s = 0; s < eng->num_segs; ++s) {
				if (s > 0 || eng->cfg.layer_has_engram[eng->seg_start[s]]) {
					rc = run_engram(eng->seg_start[s]);
					if (rc != 0) return rc;
				}
				if (cudaGraphLaunch(eng->seg_graph_exec[s], eng->stream_compute) != cudaSuccess) {
					return -6;
				}
			}
			for (int l = resident_end; l < eng->cfg.num_layers; ++l) {
				rc = run_engram(l);
				if (rc != 0) return rc;
				rc = trantor_v41_eng_mhc_pre(eng, l, 1);
				if (rc != 0) return rc;
				rc = trantor_v41_eng_attn_layer(eng, l, 1, start_pos);
				if (rc != 0) return rc;
				rc = trantor_v41_eng_moe_layer(eng, l, 1);
				if (rc != 0) return rc;
			}
			goto tail_label;
		}
	}

	prof_begin();
	rc = v41_stage_host_embed(eng, token_ids, num_tokens);
	if (rc == 0) rc = trantor_v41_eng_embed_tokens(eng, eng->d_token_ids, num_tokens);
	if (rc != 0) {
		fprintf(stderr, "trantor_v41_prefill: embed failed rc=%d cuda=%s\n", rc, cudaGetErrorString(cudaGetLastError()));
		if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
		return rc;
	}
	prof_end(t_emb);
	print_vec_norm("embed_s0", -1, eng->d_streams[0], eng->cfg.hidden_size);
	if (check_sync(-1, "embed") != 0) { if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); } return -7; }

	for (int l = 0; l < eng->cfg.num_layers; ++l) {
		rc = run_engram(l);
		if (rc != 0) {
			if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
			return rc;
		}
		prof_begin();
		rc = trantor_v41_eng_mhc_pre(eng, l, num_tokens);
		if (rc != 0) {
			fprintf(stderr, "trantor_v41_prefill: layer=%d mhc_pre failed rc=%d cuda=%s\n", l, rc, cudaGetErrorString(cudaGetLastError()));
			if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
			return rc;
		}
		prof_end(t_mhc);
		if (check_sync(l, "mhc_pre") != 0) { if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); } return -7; }
		prof_begin();
		rc = trantor_v41_eng_attn_layer(eng, l, num_tokens, start_pos);
		if (rc != 0) {
			fprintf(stderr, "trantor_v41_prefill: layer=%d attn failed rc=%d cuda=%s\n", l, rc, cudaGetErrorString(cudaGetLastError()));
			if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
			return rc;
		}
		prof_end(t_attn);
		if (parity_dump) print_vec_norm("post_attn_s0", l, eng->d_streams[0], eng->cfg.hidden_size);
		if (check_sync(l, "attn") != 0) { if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); } return -7; }
		prof_begin();
		rc = trantor_v41_eng_moe_layer(eng, l, num_tokens);
		if (rc != 0) {
			fprintf(stderr, "trantor_v41_prefill: layer=%d moe failed rc=%d cuda=%s\n", l, rc, cudaGetErrorString(cudaGetLastError()));
			if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
			return rc;
		}
		prof_end(eng->layers[l].is_resident ? t_moe_res : t_moe_host);
		if (l < 3 || parity_dump) print_vec_norm("post_moe_s0", l, eng->d_streams[0], eng->cfg.hidden_size);
		if (check_sync(l, "moe") != 0) { if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); } return -7; }
	}

tail_label:
	prof_begin();
	if (want_logits == 2) {
		size_t need_logits = (size_t)num_tokens * (size_t)eng->cfg.vocab_size;
		if (need_logits > eng->d_logits_batch_cap) {
			if (eng->d_logits_batch) { cudaFree(eng->d_logits_batch); eng->d_logits_batch = nullptr; eng->d_logits_batch_cap = 0; }
			if (fcuda_alloc_status(cudaMalloc(&eng->d_logits_batch, need_logits * sizeof(float))) != cudaSuccess) {
				if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
				return -5;
			}
			eng->d_logits_batch_cap = need_logits;
		}
		rc = trantor_v41_eng_final_tail_batch(eng, num_tokens, eng->d_logits_batch);
	} else {
		rc = trantor_v41_eng_final_tail(eng, num_tokens, want_logits ? eng->d_logits : nullptr);
	}
	if (rc != 0) {
		fprintf(stderr, "trantor_v41_prefill: final_tail failed rc=%d cuda=%s\n", rc, cudaGetErrorString(cudaGetLastError()));
		if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
		return rc;
	}
	prof_end(t_tail);
	if (check_sync(-1, "final_tail") != 0) { if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); } return -7; }

	if (want_logits) {
		prof_begin();
		const float *src_logits = (want_logits == 2) ? eng->d_logits_batch : eng->d_logits;
		size_t copy_elems = (want_logits == 2) ? ((size_t)num_tokens * (size_t)eng->cfg.vocab_size) : (size_t)eng->cfg.vocab_size;
		cudaError_t cerr = cudaMemcpyAsync(out_logits, src_logits, copy_elems * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_compute);
		if (cerr != cudaSuccess) {
			fprintf(stderr, "trantor_v41_prefill: d2h logits failed cuda=%s\n", cudaGetErrorString(cerr));
			if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
			return -5;
		}
		prof_end(t_d2h);
	}
	cudaError_t serr = cudaStreamSynchronize(eng->stream_compute);
	if (serr != cudaSuccess) {
		fprintf(stderr, "trantor_v41_prefill: stream_sync failed cuda=%s\n", cudaGetErrorString(serr));
		if (prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
		return -6;
	}
	if (do_dbg && want_logits) {
		dbg_norm_done = 1;
		int best_id = 0;
		float best_v = out_logits[0], min_v = out_logits[0];
		for (int i = 1; i < eng->cfg.vocab_size; ++i) {
			if (out_logits[i] > best_v) { best_v = out_logits[i]; best_id = i; }
			if (out_logits[i] < min_v) { min_v = out_logits[i]; }
		}
		fprintf(stderr, "trantor_v41_dbg[logits]: argmax=%d max=%.4f min=%.4f\n", best_id, best_v, min_v);
	}
	if (prof) {
		cudaEventDestroy(pe0);
		cudaEventDestroy(pe1);
		if (num_tokens > 1 || (++prof_dec_cnt % 10) == 1) {
			float tot = t_emb + t_mhc + t_attn + t_moe_res + t_moe_host + t_tail + t_d2h;
			fprintf(stderr, "trantor_v41_prof[T=%d pos=%d]: total=%.2fms emb=%.2f mhc=%.2f attn=%.2f moe_res=%.2f moe_host=%.2f tail=%.2f d2h=%.2f\n",
				num_tokens, start_pos, tot, t_emb, t_mhc, t_attn, t_moe_res, t_moe_host, t_tail, t_d2h);
		}
	}
	eng->kv.cur_pos = start_pos + num_tokens;
	return 0;
}

int trantor_v41_cuda_engine_decode(trantor_v41_cuda_engine *eng, int32_t token_id, int pos, float *out_logits) {
	if (!eng || !out_logits) return -1;
	return trantor_v41_cuda_engine_prefill(eng, &token_id, 1, pos, out_logits, 1);
}

int trantor_v41_cuda_engine_register_engram_gather_batch(trantor_v41_cuda_engine *eng, trantor_v41_engram_gather_batch_fn fn, void *ctx) {
	if (!eng) return -1;
	eng->engram_gather_batch_fn = fn;
	eng->engram_gather_batch_ctx = ctx;
	return 0;
}

static int trantor_v41_alloc_kv_slot_mem(trantor_v41_cuda_engine *eng, int slot) {
	if (slot == 0) {
		eng->slot_allocated[0] = 1;
		return 0;
	}
	if (slot < 1 || slot >= 16) return -1;
	if (eng->slot_allocated[slot]) return 0;
	trantor_v41_kv_cache *kv = &eng->kv_slots[slot];
	memset(kv, 0, sizeof(*kv));
	kv->max_seq_len = eng->cfg.max_seq_len;
	int kv_hd = eng->cfg.head_dim > 0 ? eng->cfg.head_dim : 128;
	int idx_hd = eng->cfg.index_head_dim > 0 ? eng->cfg.index_head_dim : 128;
	int sl = eng->start_layer;
	int el = eng->end_layer;
	uint8_t ext_kv_src[TRANTOR_V41_MAX_LAYERS];
	memset(ext_kv_src, 0, sizeof(ext_kv_src));
	for (int l = sl; l < el; ++l) {
		size_t win_b = (size_t)128 * (size_t)kv_hd * sizeof(float);
		if (fcuda_alloc_status(cudaMalloc(&kv->d_win_kv[l], win_b)) != cudaSuccess) return -2;
		if (eng->cfg.layer_kv_source[l] >= 0) {
			int src = eng->cfg.layer_kv_source[l];
			if (src >= 0 && src < sl && src < TRANTOR_V41_MAX_LAYERS) {
				ext_kv_src[src] = 1;
			}
			if (eng->layers[l].idx_wk.data) {
				size_t layer_idx_b = (size_t)eng->cfg.max_seq_len * (size_t)idx_hd * sizeof(float);
				if (fcuda_alloc_status(cudaMalloc(&kv->d_idx_k[l], layer_idx_b)) != cudaSuccess) return -2;
			}
			continue;
		}
		size_t layer_kv_b = (size_t)eng->cfg.max_seq_len * (size_t)kv_hd * sizeof(float);
		size_t layer_idx_b = (size_t)eng->cfg.max_seq_len * (size_t)idx_hd * sizeof(float);
		if (fcuda_alloc_status(cudaMalloc(&kv->d_kv[l], layer_kv_b)) != cudaSuccess ||
		    fcuda_alloc_status(cudaMalloc(&kv->d_idx_k[l], layer_idx_b)) != cudaSuccess) {
			return -2;
		}
		int ratio = eng->cfg.layer_compress_ratio[l];
		if (ratio > 1) {
			size_t comp_b = (size_t)ratio * (size_t)kv_hd * sizeof(float);
			if (fcuda_alloc_status(cudaMalloc(&kv->d_comp_kv[l], comp_b)) != cudaSuccess ||
			    fcuda_alloc_status(cudaMalloc(&kv->d_comp_scores[l], comp_b)) != cudaSuccess) {
				return -2;
			}
			cudaMemset(kv->d_comp_scores[l], 0, comp_b);
		}
	}
	for (int src = 0; src < sl && src < TRANTOR_V41_MAX_LAYERS; ++src) {
		if (!ext_kv_src[src]) continue;
		size_t layer_kv_b = (size_t)eng->cfg.max_seq_len * (size_t)kv_hd * sizeof(float);
		size_t layer_idx_b = (size_t)eng->cfg.max_seq_len * (size_t)idx_hd * sizeof(float);
		if (fcuda_alloc_status(cudaMalloc(&kv->d_kv[src], layer_kv_b)) != cudaSuccess ||
		    fcuda_alloc_status(cudaMalloc(&kv->d_idx_k[src], layer_idx_b)) != cudaSuccess) {
			return -2;
		}
	}
	eng->slot_allocated[slot] = 1;
	return 0;
}

int trantor_v41_cuda_engine_alloc_slot(trantor_v41_cuda_engine *eng, int *out_slot) {
	if (!eng || !out_slot) return -1;
	for (int s = 0; s < 16; ++s) {
		if (!eng->slot_used[s]) {
			if (trantor_v41_alloc_kv_slot_mem(eng, s) != 0) return -2;
			eng->slot_used[s] = 1;
			*out_slot = s;
			return 0;
		}
	}
	return -3;
}

int trantor_v41_cuda_engine_free_slot(trantor_v41_cuda_engine *eng, int slot) {
	if (!eng || slot < 0 || slot >= 16) return -1;
	eng->slot_used[slot] = 0;
	return 0;
}

int trantor_v41_cuda_engine_prefill_slot(trantor_v41_cuda_engine *eng, int slot, const int32_t *token_ids, int num_tokens, int start_pos, float *out_logits, int want_logits) {
	if (!eng || slot < 0 || slot >= 16) return -1;
	if (slot == 0) {
		eng->active_slot = 0;
		return trantor_v41_cuda_engine_prefill(eng, token_ids, num_tokens, start_pos, out_logits, want_logits);
	}
	if (!eng->slot_allocated[slot]) return -2;
	trantor_v41_kv_cache saved = eng->kv;
	eng->kv = eng->kv_slots[slot];
	eng->active_slot = slot;
	int rc = trantor_v41_cuda_engine_prefill(eng, token_ids, num_tokens, start_pos, out_logits, want_logits);
	eng->kv_slots[slot] = eng->kv;
	eng->kv = saved;
	eng->active_slot = 0;
	return rc;
}

int trantor_v41_cuda_engine_verify_slot(trantor_v41_cuda_engine *eng, int slot, const int32_t *token_ids, int num_tokens, int start_pos, float *out_logits) {
	if (!eng || slot < 0 || slot >= 16 || !token_ids || !out_logits || num_tokens <= 0 || num_tokens > 16) return -1;
	if (slot > 0 && !eng->slot_allocated[slot]) return -2;
	trantor_v41_kv_cache *kv = (slot == 0) ? &eng->kv : &eng->kv_slots[slot];
	int kv_hd = eng->cfg.head_dim > 0 ? eng->cfg.head_dim : 128;
	cudaStream_t st = eng->stream_compute;
	for (int l = 0; l < eng->cfg.num_layers; ++l) {
		int win_cap = (eng->cfg.layer_window[l] > 0 && eng->cfg.layer_window[l] <= 128) ? eng->cfg.layer_window[l] : 128;
		if (kv->d_win_kv[l]) {
			if (!eng->d_spec_win_backup[l]) {
				if (fcuda_alloc_status(cudaMalloc(&eng->d_spec_win_backup[l], (size_t)16 * (size_t)kv_hd * sizeof(float))) != cudaSuccess) return -3;
			}
			for (int t = 0; t < num_tokens; ++t) {
				int rslot = (start_pos + t) % win_cap;
				if (cudaMemcpyAsync(eng->d_spec_win_backup[l] + (size_t)t * kv_hd, kv->d_win_kv[l] + (size_t)rslot * kv_hd,
				                    (size_t)kv_hd * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
					return -4;
				}
			}
		}
		int ratio = eng->cfg.layer_compress_ratio[l];
		if (ratio > 1 && kv->d_comp_kv[l] && kv->d_comp_scores[l]) {
			size_t comp_b = (size_t)ratio * (size_t)kv_hd * sizeof(float);
			size_t hist_b = (size_t)16 * (size_t)kv_hd * sizeof(float);
			if (!eng->d_spec_comp_kv_backup[l]) {
				if (fcuda_alloc_status(cudaMalloc(&eng->d_spec_comp_kv_backup[l], comp_b)) != cudaSuccess) return -3;
			}
			if (!eng->d_spec_comp_sc_backup[l]) {
				if (fcuda_alloc_status(cudaMalloc(&eng->d_spec_comp_sc_backup[l], comp_b)) != cudaSuccess) return -3;
			}
			if (!eng->d_spec_comp_kv_hist[l]) {
				if (fcuda_alloc_status(cudaMalloc(&eng->d_spec_comp_kv_hist[l], hist_b)) != cudaSuccess) return -3;
			}
			if (!eng->d_spec_comp_sc_hist[l]) {
				if (fcuda_alloc_status(cudaMalloc(&eng->d_spec_comp_sc_hist[l], hist_b)) != cudaSuccess) return -3;
			}
			if (cudaMemcpyAsync(eng->d_spec_comp_kv_backup[l], kv->d_comp_kv[l], comp_b, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
			    cudaMemcpyAsync(eng->d_spec_comp_sc_backup[l], kv->d_comp_scores[l], comp_b, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
				return -4;
			}
		}
	}
	eng->spec_snap_valid = 1;
	eng->spec_snap_slot = slot;
	eng->spec_snap_start_pos = start_pos;
	eng->spec_snap_num_tokens = num_tokens;
	eng->spec_snap_recording = 1;
	int rc = trantor_v41_cuda_engine_prefill_slot(eng, slot, token_ids, num_tokens, start_pos, out_logits, 2);
	eng->spec_snap_recording = 0;
	if (rc != 0) eng->spec_snap_valid = 0;
	return rc;
}

int trantor_v41_cuda_engine_rewind_slot(trantor_v41_cuda_engine *eng, int slot, int new_pos) {
	if (!eng || slot < 0 || slot >= 16 || new_pos < 0 || new_pos > eng->cfg.max_seq_len) return -1;
	if (slot > 0 && !eng->slot_allocated[slot]) return -2;
	trantor_v41_kv_cache *kv = (slot == 0) ? &eng->kv : &eng->kv_slots[slot];
	if (eng->spec_snap_valid && eng->spec_snap_slot == slot) {
		int start_pos = eng->spec_snap_start_pos;
		int num_tokens = eng->spec_snap_num_tokens;
		int keep = new_pos - start_pos;
		if (keep < 0) keep = 0;
		if (keep < num_tokens) {
			int kv_hd = eng->cfg.head_dim > 0 ? eng->cfg.head_dim : 128;
			cudaStream_t st = eng->stream_compute;
			for (int l = 0; l < eng->cfg.num_layers; ++l) {
				int win_cap = (eng->cfg.layer_window[l] > 0 && eng->cfg.layer_window[l] <= 128) ? eng->cfg.layer_window[l] : 128;
				if (kv->d_win_kv[l] && eng->d_spec_win_backup[l]) {
					for (int t = keep; t < num_tokens; ++t) {
						int rslot = (start_pos + t) % win_cap;
						if (cudaMemcpyAsync(kv->d_win_kv[l] + (size_t)rslot * kv_hd, eng->d_spec_win_backup[l] + (size_t)t * kv_hd,
						                    (size_t)kv_hd * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
							return -4;
						}
					}
				}
				int ratio = eng->cfg.layer_compress_ratio[l];
				int rem = (ratio > 1) ? (new_pos % ratio) : 0;
				if (rem > 0 && kv->d_comp_kv[l] && kv->d_comp_scores[l] &&
				    eng->d_spec_comp_kv_backup[l] && eng->d_spec_comp_sc_backup[l] &&
				    eng->d_spec_comp_kv_hist[l] && eng->d_spec_comp_sc_hist[l]) {
					int grp_base = (new_pos / ratio) * ratio;
					for (int s = 0; s < rem; ++s) {
						int pos = grp_base + s;
						const float *src_kv = (pos < start_pos)
						                          ? (eng->d_spec_comp_kv_backup[l] + (size_t)s * kv_hd)
						                          : (eng->d_spec_comp_kv_hist[l] + (size_t)(pos - start_pos) * kv_hd);
						const float *src_sc = (pos < start_pos)
						                          ? (eng->d_spec_comp_sc_backup[l] + (size_t)s * kv_hd)
						                          : (eng->d_spec_comp_sc_hist[l] + (size_t)(pos - start_pos) * kv_hd);
						if (cudaMemcpyAsync(kv->d_comp_kv[l] + (size_t)s * kv_hd, src_kv, (size_t)kv_hd * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
						    cudaMemcpyAsync(kv->d_comp_scores[l] + (size_t)s * kv_hd, src_sc, (size_t)kv_hd * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
							return -4;
						}
					}
				}
			}
			if (cudaStreamSynchronize(st) != cudaSuccess) return -5;
		}
	}
	kv->cur_pos = new_pos;
	return 0;
}

int trantor_v41_cuda_engine_decode_batch(trantor_v41_cuda_engine *eng, const int *slots, const int32_t *token_ids, const int *positions, int batch_size, float *out_logits) {
	if (!eng || !slots || !token_ids || !positions || !out_logits || batch_size <= 0 || batch_size > 16) return -1;
	eng->spec_snap_valid = 0;
	if (batch_size == 1) {
		return trantor_v41_cuda_engine_prefill_slot(eng, slots[0], &token_ids[0], 1, positions[0], out_logits, 1);
	}
	trantor_v41_kv_cache *slot_kvs[16];
	for (int b = 0; b < batch_size; ++b) {
		int s = slots[b];
		if (s < 0 || s >= 16) return -2;
		if (s > 0 && !eng->slot_allocated[s]) return -2;
		slot_kvs[b] = (s == 0) ? &eng->kv : &eng->kv_slots[s];
	}
	size_t need_logits = (size_t)batch_size * (size_t)eng->cfg.vocab_size;
	if (need_logits > eng->d_logits_batch_cap) {
		if (eng->d_logits_batch) { cudaFree(eng->d_logits_batch); eng->d_logits_batch = nullptr; eng->d_logits_batch_cap = 0; }
		if (fcuda_alloc_status(cudaMalloc(&eng->d_logits_batch, need_logits * sizeof(float))) != cudaSuccess) return -3;
		eng->d_logits_batch_cap = need_logits;
	}
	if (cudaMemcpyAsync(eng->d_token_ids, token_ids, (size_t)batch_size * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
		return -4;
	}
	int rc = v41_stage_host_embed(eng, token_ids, batch_size);
	if (rc != 0) return rc;
	rc = trantor_v41_eng_embed_tokens(eng, eng->d_token_ids, batch_size);
	if (rc != 0) return rc;
	for (int l = 0; l < eng->cfg.num_layers; ++l) {
		if (eng->cfg.layer_has_engram[l] && eng->engram_gather_batch_fn && eng->layers[l].engram_proj.data && eng->layers[l].engram_norm.data) {
			int in_dim = eng->layers[l].engram_proj.cols;
			size_t need = (size_t)batch_size * (size_t)in_dim * sizeof(float);
			int ridx = eng->h_engram_ring_idx & 7;
			eng->h_engram_ring_idx = (eng->h_engram_ring_idx + 1) & 7;
			if (need > eng->h_engram_row_bytes[ridx]) {
				if (eng->h_engram_row[ridx]) { cudaFreeHost(eng->h_engram_row[ridx]); eng->h_engram_row[ridx] = nullptr; eng->h_engram_row_bytes[ridx] = 0; }
				if (cudaMallocHost(&eng->h_engram_row[ridx], need) != cudaSuccess) return -6;
				eng->h_engram_row_bytes[ridx] = need;
			}
			rc = eng->engram_gather_batch_fn(eng->engram_gather_batch_ctx, l, batch_size, (int *)slots, in_dim, eng->h_engram_row[ridx]);
			if (rc != 0) return rc;
			rc = trantor_v41_eng_engram_gpu(eng, l, batch_size, eng->h_engram_row[ridx]);
			if (rc != 0) return rc;
		}
		rc = trantor_v41_eng_mhc_pre(eng, l, batch_size);
		if (rc != 0) return rc;
		rc = trantor_v41_eng_attn_layer_batch(eng, l, batch_size, slot_kvs, positions);
		if (rc != 0) return rc;
		rc = trantor_v41_eng_moe_layer(eng, l, batch_size);
		if (rc != 0) return rc;
	}
	rc = trantor_v41_eng_final_tail_batch(eng, batch_size, eng->d_logits_batch);
	if (rc != 0) return rc;
	if (cudaMemcpyAsync(out_logits, eng->d_logits_batch, need_logits * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess) {
		return -5;
	}
	if (cudaStreamSynchronize(eng->stream_compute) != cudaSuccess) return -6;
	return 0;
}

int trantor_v41_cuda_engine_run_layer_range(
	trantor_v41_cuda_engine *eng,
	int slot,
	int start_layer,
	int end_layer,
	int num_tokens,
	int start_pos,
	const float *h_s0_in, const float *h_s1_in, const float *h_s2_in, const float *h_s3_in,
	const float *h_carry_pre_in,
	float *h_s0_out, float *h_s1_out, float *h_s2_out, float *h_s3_out,
	float *h_carry_pre_out) {
	if (!eng || slot < 0 || slot >= 16 || num_tokens <= 0 || num_tokens > eng->cfg.max_prefill_tokens) return -1;
	if (start_pos < 0 || start_pos + num_tokens > eng->cfg.max_seq_len) return -2;
	if (start_layer < eng->start_layer || end_layer > eng->end_layer || start_layer >= end_layer) return -3;
	if (!h_s0_in || !h_s1_in || !h_s2_in || !h_s3_in || !h_s0_out || !h_s1_out || !h_s2_out || !h_s3_out) return -4;
	if (slot > 0 && !eng->slot_allocated[slot]) return -5;

	trantor_v41_kv_cache saved_kv;
	int prev_slot = eng->active_slot;
	if (slot > 0) {
		saved_kv = eng->kv;
		eng->kv = eng->kv_slots[slot];
	}
	eng->active_slot = slot;
	eng->spec_snap_valid = 0;

	int rc = 0;
	size_t stream_bytes = (size_t)num_tokens * (size_t)eng->cfg.hidden_size * sizeof(float);
	size_t carry_bytes = (size_t)num_tokens * 4 * sizeof(float);
	if (cudaMemcpyAsync(eng->d_streams[0], h_s0_in, stream_bytes, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess ||
	    cudaMemcpyAsync(eng->d_streams[1], h_s1_in, stream_bytes, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess ||
	    cudaMemcpyAsync(eng->d_streams[2], h_s2_in, stream_bytes, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess ||
	    cudaMemcpyAsync(eng->d_streams[3], h_s3_in, stream_bytes, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
		rc = -6;
		goto done;
	}
	if (h_carry_pre_in) {
		if (cudaMemcpyAsync(eng->d_mhc_carry_pre, h_carry_pre_in, carry_bytes, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
			rc = -6;
			goto done;
		}
	} else {
		float *tmp_carry = (float *)malloc(carry_bytes);
		if (!tmp_carry) {
			rc = -7;
			goto done;
		}
		for (int t = 0; t < num_tokens; ++t) {
			tmp_carry[t * 4 + 0] = 1.0f;
			tmp_carry[t * 4 + 1] = 0.0f;
			tmp_carry[t * 4 + 2] = 0.0f;
			tmp_carry[t * 4 + 3] = 0.0f;
		}
		cudaError_t ce = cudaMemcpyAsync(eng->d_mhc_carry_pre, tmp_carry, carry_bytes, cudaMemcpyHostToDevice, eng->stream_compute);
		if (ce == cudaSuccess) ce = cudaStreamSynchronize(eng->stream_compute);
		free(tmp_carry);
		if (ce != cudaSuccess) {
			rc = -6;
			goto done;
		}
	}

	for (int l = start_layer; l < end_layer; ++l) {
		if (eng->cfg.layer_has_engram[l]) {
			const trantor_v41_layer_weights &lw = eng->layers[l];
			if (eng->engram_gather_fn && lw.engram_proj.data && lw.engram_norm.data) {
				int in_dim = lw.engram_proj.cols;
				size_t need = (size_t)num_tokens * (size_t)in_dim * sizeof(float);
				int ridx = eng->h_engram_ring_idx & 7;
				eng->h_engram_ring_idx = (eng->h_engram_ring_idx + 1) & 7;
				if (need > eng->h_engram_row_bytes[ridx]) {
					if (eng->h_engram_row[ridx]) { cudaFreeHost(eng->h_engram_row[ridx]); eng->h_engram_row[ridx] = nullptr; eng->h_engram_row_bytes[ridx] = 0; }
					if (cudaMallocHost(&eng->h_engram_row[ridx], need) != cudaSuccess) { rc = -8; goto done; }
					eng->h_engram_row_bytes[ridx] = need;
				}
				int erc = 0;
				if (num_tokens == 1 && eng->engram_gather_batch_fn) {
					int s_id = eng->active_slot;
					erc = eng->engram_gather_batch_fn(eng->engram_gather_batch_ctx, l, 1, &s_id, in_dim, eng->h_engram_row[ridx]);
				} else {
					erc = eng->engram_gather_fn(eng->engram_gather_ctx, l, num_tokens, in_dim, eng->h_engram_row[ridx]);
				}
				if (erc != 0) { rc = erc; goto done; }
				rc = trantor_v41_eng_engram_gpu(eng, l, num_tokens, eng->h_engram_row[ridx]);
				if (rc != 0) goto done;
			} else if (eng->engram_fn) {
				if (cudaStreamSynchronize(eng->stream_compute) != cudaSuccess) { rc = -8; goto done; }
				rc = eng->engram_fn(eng->engram_ctx, l, num_tokens, eng->d_streams[0], eng->d_streams[1], eng->d_streams[2], eng->d_streams[3]);
				if (rc != 0) goto done;
			}
		}
		rc = trantor_v41_eng_mhc_pre(eng, l, num_tokens);
		if (rc != 0) goto done;
		rc = trantor_v41_eng_attn_layer(eng, l, num_tokens, start_pos);
		if (rc != 0) goto done;
		rc = trantor_v41_eng_moe_layer(eng, l, num_tokens);
		if (rc != 0) goto done;
	}

	if (cudaMemcpyAsync(h_s0_out, eng->d_streams[0], stream_bytes, cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess ||
	    cudaMemcpyAsync(h_s1_out, eng->d_streams[1], stream_bytes, cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess ||
	    cudaMemcpyAsync(h_s2_out, eng->d_streams[2], stream_bytes, cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess ||
	    cudaMemcpyAsync(h_s3_out, eng->d_streams[3], stream_bytes, cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess) {
		rc = -9;
		goto done;
	}
	if (h_carry_pre_out) {
		if (cudaMemcpyAsync(h_carry_pre_out, eng->d_mhc_carry_pre, carry_bytes, cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess) {
			rc = -9;
			goto done;
		}
	}
	if (cudaStreamSynchronize(eng->stream_compute) != cudaSuccess) {
		rc = -10;
		goto done;
	}
	eng->kv.cur_pos = start_pos + num_tokens;

done:
	if (slot > 0) {
		eng->kv_slots[slot] = eng->kv;
		eng->kv = saved_kv;
	}
	eng->active_slot = prev_slot;
	return rc;
}

int trantor_v41_cuda_engine_export_kv_rows(
	trantor_v41_cuda_engine *eng,
	int slot,
	int layer_idx,
	int row_start,
	int num_rows,
	float *h_kv_out,
	float *h_idx_k_out) {
	if (!eng || slot < 0 || slot >= 16 || layer_idx < 0 || layer_idx >= eng->cfg.num_layers) return -1;
	if (num_rows <= 0) return 0;
	if (row_start < 0 || row_start + num_rows > eng->cfg.max_seq_len) return -2;
	if (slot > 0 && !eng->slot_allocated[slot]) return -3;
	trantor_v41_kv_cache *kv = (slot == 0) ? &eng->kv : &eng->kv_slots[slot];
	int kv_hd = eng->cfg.head_dim > 0 ? eng->cfg.head_dim : 128;
	int idx_hd = eng->cfg.index_head_dim > 0 ? eng->cfg.index_head_dim : 128;
	if (h_kv_out && kv->d_kv[layer_idx]) {
		size_t bytes = (size_t)num_rows * (size_t)kv_hd * sizeof(float);
		if (cudaMemcpyAsync(h_kv_out, kv->d_kv[layer_idx] + (size_t)row_start * kv_hd, bytes, cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess) {
			return -4;
		}
	}
	if (h_idx_k_out && kv->d_idx_k[layer_idx]) {
		size_t bytes = (size_t)num_rows * (size_t)idx_hd * sizeof(float);
		if (cudaMemcpyAsync(h_idx_k_out, kv->d_idx_k[layer_idx] + (size_t)row_start * idx_hd, bytes, cudaMemcpyDeviceToHost, eng->stream_compute) != cudaSuccess) {
			return -5;
		}
	}
	if (cudaStreamSynchronize(eng->stream_compute) != cudaSuccess) return -6;
	return 0;
}

int trantor_v41_cuda_engine_import_kv_rows(
	trantor_v41_cuda_engine *eng,
	int slot,
	int layer_idx,
	int row_start,
	int num_rows,
	const float *h_kv_in,
	const float *h_idx_k_in) {
	if (!eng || slot < 0 || slot >= 16 || layer_idx < 0 || layer_idx >= eng->cfg.num_layers) return -1;
	if (num_rows <= 0) return 0;
	if (row_start < 0 || row_start + num_rows > eng->cfg.max_seq_len) return -2;
	if (slot > 0 && !eng->slot_allocated[slot]) return -3;
	trantor_v41_kv_cache *kv = (slot == 0) ? &eng->kv : &eng->kv_slots[slot];
	int kv_hd = eng->cfg.head_dim > 0 ? eng->cfg.head_dim : 128;
	int idx_hd = eng->cfg.index_head_dim > 0 ? eng->cfg.index_head_dim : 128;
	if (h_kv_in && kv->d_kv[layer_idx]) {
		size_t bytes = (size_t)num_rows * (size_t)kv_hd * sizeof(float);
		if (cudaMemcpyAsync(kv->d_kv[layer_idx] + (size_t)row_start * kv_hd, h_kv_in, bytes, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
			return -4;
		}
	}
	if (h_idx_k_in && kv->d_idx_k[layer_idx]) {
		size_t bytes = (size_t)num_rows * (size_t)idx_hd * sizeof(float);
		if (cudaMemcpyAsync(kv->d_idx_k[layer_idx] + (size_t)row_start * idx_hd, h_idx_k_in, bytes, cudaMemcpyHostToDevice, eng->stream_compute) != cudaSuccess) {
			return -5;
		}
	}
	if (cudaStreamSynchronize(eng->stream_compute) != cudaSuccess) return -6;
	return 0;
}

}  // extern "C"

#endif  // TRANTOR_V41_ENGINE_CUH
