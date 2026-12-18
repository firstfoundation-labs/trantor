#ifndef TRANTOR_CUDA_QWEN4MOE_DECODE_FAST_H
#define TRANTOR_CUDA_QWEN4MOE_DECODE_FAST_H
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef __cplusplus
extern "C" {
#endif

int fcuda_qwen4moe_f32_gemv_f32(const float *W, const float *X, float *Y, int out, int in);
int fcuda_qwen4moe_f16_gemv_f32(const void *W, const float *X, float *Y, int out, int in, int col_major);
int fcuda_qwen4moe_q8_gemv_fast_f32(const int8_t *W, const float *Wscale, const float *x, void *q, int quantize, float *y, int out, int in, int block);
int fcuda_qwen4moe_q4k_matmul_fast_f32(const uint8_t *w, const float *x, float *y, int out, int in, int P, int reuse_q8);
int fcuda_qwen4moe_q5k_matmul_fast_f32(const uint8_t *w, const float *x, float *y, int out, int in, int P, int reuse_q8);
int fcuda_qwen4moe_q6k_matmul_fast_f32(const uint8_t *w, const float *x, float *y, int out, int in, int P, int reuse_q8);
int fcuda_qwen4moe_q4k_gate_up_swiglu_f32(const uint8_t *wg, const uint8_t *wu, const float *x, float *y, int out, int in, int reuse_q8);
int fcuda_qwen4moe_ensure_decode_scratch_fast(int max_in, int inter, int top_k);
int fcuda_qwen4moe_gdn_step_fast_f32(const float *qkvz, const float *ba, const float *conv_w, const float *a_log, const float *dt_bias, const float *norm_w, float *conv_ring, float *conv_out, float *rec_state, float *core_out, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads);
int fcuda_qwen4moe_mhc_inject_rmsnorm_f32(float *streams, const float *down_inject, int inject_off, const float *block_out, const float *next_norm_w, float *next_normed, void *q_scratch, int hc_count, int hidden, float eps, int gain1p);
int fcuda_qwen4moe_mhc_silu_up_collapse_f32(const float *down_inj, const void *W_up, const float *W_scale, int dtype, const float *normed, float *collapsed, int hc_count, int hidden, int hc_rank);
int fcuda_qwen4moe_mhc_silu_up_collapse_q8_f32(const float *down_inj, const void *W_up, const float *W_scale, int dtype, const float *normed, float *collapsed, void *q_scratch, int hc_count, int hidden, int hc_rank);
int fcuda_qwen4moe_alloc_ptr_table(const void *const *host_ptrs, int count, void **dev_out);
void fcuda_qwen4moe_free_ptr_table(void *dev_ptr);
int fcuda_qwen4moe_moe_q4k_allvram_ptrs_step_f32(const void *const *d_gate_ptrs, const void *const *d_up_ptrs, const void *const *d_down_ptrs, const int *d_ids, const float *d_weights, int k, const float *x, float *out, float *scratch_mid, int inter, int hidden, int reuse_q8);
int fcuda_qwen4moe_ple_table_alloc(size_t total_bytes, void **dev_out);
int fcuda_qwen4moe_ple_table_copy_chunk(void *dev_table, size_t dst_offset, const void *host_src, size_t bytes);
void fcuda_qwen4moe_ple_table_free(void *dev_table);
int fcuda_qwen4moe_ple_hash_update_token_async(int64_t *d_input_ids, int64_t *d_context, int64_t token_id, const int64_t *host_context, int ctx_len);
int fcuda_qwen4moe_ple_device_gather_f32(const void *d_table, int64_t num_rows, int row_dim, int row_bytes, int fmt, const int64_t *d_rows, int num_heads, float *d_out, int hidden);
int fcuda_qwen4moe_ple_device_gather_batch_f32(const void *d_table, int64_t num_rows, int row_dim, int row_bytes, int fmt, const int64_t *h_rows, int P, int num_heads, float *d_out, int hidden);
int fcuda_qwen4moe_argmax_batch_f32(const float *logits, int B, int n, int *h_out_idxs);
int fcuda_qwen4moe_gdn_step_batch_ptrs_f32(const float *qkvz, const float *ba, const float *conv_w, const float *a_log, const float *dt_bias, const float *norm_w, void *const *h_conv_rings, void *const *h_rec_states, const int *h_ring_lens, float *core_out, int B, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, float eps, int tiled_v_heads);
int fcuda_qwen4moe_qsa_step_batch_ptrs_f32(const float *q_raw, const float *k_in, const float *v_in, const float *q_norm_w, const float *k_norm_w, void *const *h_k_caches, void *const *h_v_caches, const int *h_cur_pos, const int *h_pos_t, const int *h_pos_h, const int *h_pos_w, float *attn_out, int B, int n_heads, int n_kv_heads, int head_dim, int rotary_dim, double theta, int sec_h, int sec_w, float eps, int gain1p, int output_gate);
int fcuda_qwen4moe_ple_dilated_conv_add_batch_ptrs_f32(float *streams, const float *gv, const float *conv_in, const float *conv_w, void *const *h_conv_rings, const int *h_ring_lens, int B, int hc_dim, int conv_k, int dilation);
void fcuda_qwen4moe_batch_graph_reset(void);
int fcuda_qwen4moe_batch_graph_begin_capture(int B, const int *h_cur_pos, const int *h_pos_t, const int *h_pos_h, const int *h_pos_w);
int fcuda_qwen4moe_batch_graph_end_capture(void);
int fcuda_qwen4moe_batch_graph_launch(int B, const int *h_cur_pos, const int *h_pos_t, const int *h_pos_h, const int *h_pos_w);

#ifdef __cplusplus
}
#endif
#endif
