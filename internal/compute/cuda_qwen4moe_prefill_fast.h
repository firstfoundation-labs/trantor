#ifndef TRANTOR_CUDA_QWEN4MOE_PREFILL_FAST_H
#define TRANTOR_CUDA_QWEN4MOE_PREFILL_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int fcuda_qwen4moe_qsa_ensure_flash_scratch(int n_heads, int head_dim, int max_panel, int max_pos);
int fcuda_qwen4moe_qsa_prefill_flash_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf_batch, float *gate_buf_batch, float *k_cache, float *v_cache, float *attn_out,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int cur_pos0, int max_pos, float eps, int gain1p, int output_gate);
int fcuda_qwen4moe_qsa_indexer_split_qk_f32(const float *qk_batch, float *q_out, float *k_out, int P, int q_dim, int k_dim);
int fcuda_qwen4moe_qsa_indexer_prefill_f32(
    const float *idx_k_batch, const float *k_norm_w,
    float *raw_idx_k_cache, float *pool_k_cache,
    int P, int cur_pos0, int ratio, int idx_hdim, int rotary_dim,
    double theta, float eps, int gain1p);
int fcuda_qwen4moe_qsa_prefill_sparse_mma_f32(
    const float *q_raw, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_buf_batch, float *gate_buf_batch, float *k_cache, float *v_cache, float *attn_out,
    const float *idx_q_batch, const float *idx_q_norm_w, const float *pool_k_cache,
    int P, int n_heads, int n_kv_heads, int head_dim, int rotary_dim,
    double theta, int pos0, int cur_pos0, int max_pos, float eps, int gain1p, int output_gate,
    int idx_n_heads, int idx_hdim, int idx_rotary_dim, double idx_theta, int ratio, int budget);
int fcuda_qwen4moe_gdn_prefill_chunked_f32(
    const float *qkvz, const float *ba, const float *conv_w,
    const float *a_log, const float *dt_bias, const float *norm_w,
    float *conv_ring, float *conv_out_unused, float *rec_state, float *core_out,
    int P, int n_k_heads, int n_v_heads, int k_dim, int v_dim, int conv_k, int ring_len, float eps, int tiled_v_heads);
int fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32(
    const uint8_t *gate_slab, const uint8_t *up_slab, const uint8_t *down_slab,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const float *d_gate_logits, const float *d_x, float *d_moe_out,
    int P, int num_experts, int top_k, int norm_topk, int inter, int hidden);
int fcuda_qwen4moe_moe_q4k_ptrs_prefill_grouped_f32(
    const void *d_gate_ptrs, const void *d_up_ptrs, const void *d_down_ptrs,
    const float *d_gate_logits, const float *d_x, float *d_moe_out,
    int P, int num_experts, int top_k, int norm_topk, int inter, int hidden);
int fcuda_qwen4moe_moe_q4k_mapped_lru_batch_f32(
    int layer,
    const uint8_t *gate_mapped, const uint8_t *up_mapped, const uint8_t *down_mapped,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const float *d_gate_logits, const float *d_x, float *d_moe_out,
    int P, int num_experts, int top_k, int norm_topk, int inter, int hidden);
int fcuda_qwen4moe_layer_prefetch_init(int num_experts, size_t gate_stride, size_t up_stride, size_t down_stride);
void fcuda_qwen4moe_layer_prefetch_close(void);
int fcuda_qwen4moe_layer_prefetch_begin(int buf_idx, const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped);
int fcuda_qwen4moe_layer_prefetch_begin_lru(int buf_idx, int layer, const uint8_t *g_mapped, const uint8_t *u_mapped, const uint8_t *d_mapped);
int fcuda_qwen4moe_layer_prefetch_wait(int buf_idx);
int fcuda_qwen4moe_layer_prefetch_mark_done(int buf_idx);
int fcuda_qwen4moe_layer_prefetch_slabs(int buf_idx, const uint8_t **g_out, const uint8_t **u_out, const uint8_t **d_out);
int fcuda_qwen4moe_layer_prefetch_ptrs(int buf_idx, const void **g_ptrs_out, const void **u_ptrs_out, const void **d_ptrs_out);
int fcuda_qwen4moe_q8_matmul_prefill_f32(const int8_t *dCodes, const float *dScales, const float *dX, float *dY, int out, int in, int P, int block);
int fcuda_qwen4moe_q8_matmul_prefill_reuse_f32(const int8_t *dCodes, const float *dScales, const float *dX, float *dY, int out, int in, int P, int block, int reuse_q8);
int fcuda_qwen4moe_broadcast_streams_batch_f32(const float *embed, float *streams, int P, int hc_count, int hidden);
int fcuda_qwen4moe_f32_matmul_tc_f32(const float *dW, const float *dX, float *dY, int out, int in, int P);
int fcuda_qwen4moe_cast_f32_to_f16(const float *src, void *dst, int n);
int fcuda_qwen4moe_matmul_f16_act_f32(const void *dWhalf, const void *dXhalf, float *dY, int out, int in, int P, int colMajor);
int fcuda_qwen4moe_route_topk_dev_batch_f32(const float *d_logits, int *d_out_ids, float *d_out_w, int P, int num_experts, int top_k, int norm_topk);

#ifdef __cplusplus
}
#endif

#endif
