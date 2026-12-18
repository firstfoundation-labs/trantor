#ifndef TRANTOR_CUDA_QWEN4MOE_H
#define TRANTOR_CUDA_QWEN4MOE_H
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef __cplusplus
extern "C" {
#endif

int fcuda_qwen4moe_grouped_rmsnorm_f32(const float *x, const float *w, float *y, int hc_count, int hidden, float eps, int gain1p);
int fcuda_qwen4moe_mhc_collapse_f32(const float *normed, const float *up_out, float *collapsed, int hc_count, int hidden);
int fcuda_qwen4moe_mhc_inject_f32(float *streams, const float *inject_raw, const float *block_out, int hc_count, int hidden);
int fcuda_qwen4moe_ple_gate_f32(const float *k_norm, const float *q_norm, const float *v_proj, float *gv, int hc_count, int hidden);
int fcuda_qwen4moe_ple_dilated_conv_add_f32(float *streams, const float *gv, const float *conv_in, const float *conv_w, float *conv_ring, int hc_dim, int conv_k, int dilation, int ring_len);
int fcuda_qwen4moe_interleaved_mrope_f32(float *heads, int n_heads, int head_dim, int rotary_dim, double theta, int pos_t, int pos_h, int pos_w, int sec_h, int sec_w);
int fcuda_qwen4moe_qsa_indexer_score_f32(const float *idx_q, const float *pool_k, float *scores, int n_heads, int n_pools, int head_dim, float scale);
int fcuda_qwen4moe_mhc_inject_offset_f32(float *streams, const float *down_inject, int inject_off, const float *block_out, int hc_count, int hidden);
int fcuda_qwen4moe_silu_scale_slice_f32(const float *src, float *dst, int n, float scale);
int fcuda_qwen4moe_axpy_f32(float *dst, const float *src, float alpha, int n, int zero_first);
int fcuda_qwen4moe_shared_gate_add_f32(float *moe_out, const float *sh_out, const float *sh_gate_inp, const float *x, int hidden);
int fcuda_qwen4moe_gdn_step_f32(const float *qkvz, const float *ba, const float *conv_w, const float *a_log, const float *dt_bias, const float *norm_w, float *conv_ring, float *conv_out, float *rec_state, float *core_out, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads);
int fcuda_qwen4moe_qsa_step_f32(const float *q_raw, const float *k_in, const float *v_in, const float *q_norm_w, const float *k_norm_w, float *q_buf, float *gate_buf, float *k_cache, float *v_cache, float *attn_out, int n_heads, int n_kv_heads, int head_dim, int rotary_dim, double theta, int pos_t, int pos_h, int pos_w, int sec_h, int sec_w, int cur_pos, int max_pos, float eps, int gain1p, int output_gate);
int fcuda_qwen4moe_swiglu_f32(const float *g, const float *u, float *y, int n);
int fcuda_qwen4moe_moe_q4k_step_f32(const uint8_t *const *gate_ptrs, const uint8_t *const *up_ptrs, const uint8_t *const *down_ptrs, const float *weights, int k, const float *x, float *out, float *scratch_g, float *scratch_u, float *scratch_mid, float *scratch_down, float *d_weights, int inter, int hidden);
int fcuda_qwen4moe_stage_experts_async(void *const *dst_ptrs, const void *const *src_ptrs, const size_t *sizes, int count);
int fcuda_qwen4moe_wait_stage(void);
int fcuda_qwen4moe_grouped_rmsnorm_batch_f32(const float *x, const float *w, float *y, int P, int hc_count, int hidden, float eps, int gain1p);
int fcuda_qwen4moe_mhc_collapse_batch_f32(const float *normed, const float *up_out, float *collapsed, int P, int hc_count, int hidden);
int fcuda_qwen4moe_silu_scale_slice_batch_f32(const float *src, float *dst, int P, int src_stride, int dst_n, float scale);
int fcuda_qwen4moe_mhc_inject_offset_batch_f32(float *streams, const float *down_inject, int P, int di_stride, int inject_off, const float *block_out, int hc_count, int hidden);
int fcuda_qwen4moe_shared_gate_add_batch_f32(float *moe_out, const float *sh_out, const float *sh_gate_inp, const float *x, int P, int hidden);
int fcuda_qwen4moe_gdn_prefill_f32(const float *qkvz, const float *ba, const float *conv_w, const float *a_log, const float *dt_bias, const float *norm_w, float *conv_ring, float *conv_out, float *rec_state, float *core_out, int P, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads);
int fcuda_qwen4moe_qsa_prefill_f32(const float *q_raw, const float *k_in, const float *v_in, const float *q_norm_w, const float *k_norm_w, float *q_buf, float *gate_buf, float *k_cache, float *v_cache, float *attn_out, int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim, double theta, int pos0, int sec_h, int sec_w, int cur_pos0, int max_pos, float eps, int gain1p, int output_gate);
int fcuda_qwen4moe_gather_rows_f32(const float *src, float *dst, const int *host_row_ids, int *dev_row_ids, int k, int width);
int fcuda_qwen4moe_scatter_add_weighted_f32(float *dst, const float *src, const int *host_row_ids, const float *host_weights, int *dev_row_ids, float *dev_weights, int k, int width);
int fcuda_qwen4moe_zero_f32(float *dst, size_t count);
int fcuda_qwen4moe_copy_slice_f32(const float *src, size_t src_off, float *dst, size_t dst_off, size_t count);
int fcuda_qwen4moe_argmax_f32(const float *logits, int n, int *d_out_idx, int *out_idx);
int fcuda_qwen4moe_ple_gate_batch_f32(const float *k_norm, const float *q_norm, const float *v_proj, float *gv, int P, int hc_count, int hidden);
int fcuda_qwen4moe_ple_dilated_conv_add_batch_f32(float *streams, const float *gv, const float *conv_in, const float *conv_w, float *conv_ring, int P, int hc_dim, int conv_k, int dilation, int ring_len);
int fcuda_qwen4moe_alloc_mapped_host(size_t bytes, void **host_ptr, void **dev_ptr);
void fcuda_qwen4moe_free_mapped_host(void *host_ptr);
int fcuda_qwen4moe_lru_init(int num_layers, int num_experts, size_t gate_stride, size_t up_stride, size_t down_stride, int headroom_mib);
void fcuda_qwen4moe_lru_close(void);
void fcuda_qwen4moe_lru_register_layer(int layer, const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped);
int fcuda_qwen4moe_lru_promote_pending(int max_per_step);
int fcuda_qwen4moe_moe_q4k_mapped_lru_step_f32(int layer, const uint8_t *gate_mapped, const uint8_t *up_mapped, const uint8_t *down_mapped, size_t gate_stride, size_t up_stride, size_t down_stride, const int *d_ids, const float *d_weights, int k, const float *x, float *out, float *scratch_mid, float *scratch_down, int inter, int hidden);
int fcuda_qwen4moe_moe_q4k_mapped_lru_step_ex_f32(int layer, const uint8_t *gate_mapped, const uint8_t *up_mapped, const uint8_t *down_mapped, size_t gate_stride, size_t up_stride, size_t down_stride, const int *d_ids, const float *d_weights, int k, const float *x, float *out, float *scratch_mid, float *scratch_down, int inter, int hidden, int reuse_q8);
int fcuda_qwen4moe_prefill_stage_begin(int layer, const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped, size_t g_stride, size_t u_stride, size_t d_stride, const int *h_eids, int n_eids);
int fcuda_qwen4moe_prefill_stage_wait(void);
int fcuda_qwen4moe_route_topk_batch_f32(const float *d_logits, int *h_out_ids, float *h_out_w, int P, int n_experts, int top_k, int norm_topk);
int fcuda_qwen4moe_moe_q4k_prefill_layer_f32(const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab, size_t gate_stride, size_t up_stride, size_t down_stride, const int *h_eids, int n_eids, const int *h_offsets, const int *h_row_ids, const int *h_tok_m, const float *h_tok_w, const float *d_x, float *d_moe_out, int P, int top_k, int M, int inter, int hidden);
int fcuda_qwen4moe_moe_q4k_prefill_staged_expert_f32(const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab, size_t gate_stride, size_t up_stride, size_t down_stride, int eid, const float *d_x, float *d_moe_out, float *d_gather_x, float *d_exp_g, float *d_exp_u, float *d_exp_mid, float *d_exp_down, const int *host_row_ids, const float *host_weights, int *dev_row_ids, float *dev_weights, int k, int inter, int hidden);
int fcuda_qwen4moe_route_topk_f32(const float *logits, int *out_ids, float *out_weights, int num_experts, int top_k, int norm_topk);
int fcuda_qwen4moe_moe_q4k_slab_step_f32(const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab, size_t gate_stride, size_t up_stride, size_t down_stride, const int *d_ids, const float *d_weights, int k, const float *x, float *out, float *scratch_mid, float *scratch_down, int inter, int hidden);
int fcuda_qwen4moe_moe_q4k_slab_prefill_expert_f32(const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab, size_t gate_stride, size_t up_stride, size_t down_stride, int eid, const float *d_x, float *d_moe_out, float *d_gather_x, float *d_exp_g, float *d_exp_u, float *d_exp_mid, float *d_exp_down, const int *host_row_ids, const float *host_weights, int *dev_row_ids, float *dev_weights, int k, int inter, int hidden);
void fcuda_qwen4moe_graph_reset(void);
int fcuda_qwen4moe_graph_begin_capture(void);
int fcuda_qwen4moe_graph_end_capture(void);
int fcuda_qwen4moe_graph_replay(int cur_pos, int pos_t, int pos_h, int pos_w, int ple_pos, const int *d_out_idx, int *out_idx);
int fcuda_qwen4moe_grouped_rmsnorm_q8_f32(const float *x, const float *w, float *y, void *q_scratch, int hc_count, int hidden, float eps, int gain1p);
int fcuda_qwen4moe_mhc_collapse_q8_f32(const float *normed, const float *up_out, float *collapsed, void *q_scratch, int hc_count, int hidden);
int fcuda_qwen4moe_silu_scale_slice_q8_f32(const float *src, float *dst, void *q_scratch, int n, float scale);

int fcuda_hotreload_argpack_load(int slot, const void *image, size_t image_bytes, const char *symbol, int block_dim, int shared_mem_bytes, char *err_buf, int err_cap);
int fcuda_hotreload_argpack_unload(int slot);
int fcuda_hotreload_argpack_active(int slot);
uint64_t fcuda_hotreload_argpack_launches(int slot);
void fcuda_hotreload_argpack_reset_launches(int slot);
uint32_t fcuda_hotreload_argpack_active_mask(void);

#ifdef __cplusplus
}
#endif
#endif
