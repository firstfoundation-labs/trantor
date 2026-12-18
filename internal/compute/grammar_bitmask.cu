// grammar_bitmask.cu — grammar bitmask device application.
//
// ADAPTED from vllm-project/vllm,
// vllm/v1/worker/gpu/structured_outputs.py:133 (_apply_grammar_bitmask_kernel)
// THIRD_PARTY_NOTICES.md), lineage xgrammar
// apply_token_bitmask_inplace_triton (mlc-ai/xgrammar
// python/xgrammar/kernels/apply_token_bitmask_inplace_triton.py): a packed
// int32 bitmask (32 tokens per word, bit=0 => forbidden) applied to
// device-resident f32 logits rows addressed by an explicit row-index vector.
// Re-expressed against trantor conventions (extern "C" fcuda_* entry, int status
// returns, explicit stream argument); no upstream code copied.
//
// Wired into cuda_kernels.cu via #include "grammar_bitmask.cu". The Go oracle
// in grammar_bitmask.go pins the observable contract (packing, tail-word guard,
// row-index addressing, -inf placement).
//
// Deltas from upstream:
//   - The triton program grid (num_masks, cdiv(vocab_size, BLOCK_SIZE=8192))
//     becomes a CUDA grid (cdiv(vocab_size, 256), num_rows) with 256 threads
//     per block: one thread owns one vocab token for coalesced warp writes
//     and unsigned bit-31 extraction.
//   - Upstream decomposes the flat-logit mapping via MASK_STRIDE +
//     cu_num_logits to skip adaptively-trimmed draft positions; here the
//     caller pre-folds that decomposition into the row-index vector, so the
//     kernel receives target row indices directly.
//   - Empty-row collapse to a forced stop token happens on the host at pack
//     time (PackGrammarBitmask) before H2D; the kernel applies the packed
//     words verbatim.
//   - No GPU or throughput claim attaches to this candidate.

#include <cuda_runtime.h>
#include <cstdint>

#define GB_OK 0
#define GB_BAD_ARGS 1
#define GB_CUDA_ERROR 4

// One thread owns one vocab token for coalesced warp writes and unsigned bit-31
// extraction; the column guard keeps tail threads from writing past vocab_size.
__global__ void k_grammar_bitmask_apply(float* __restrict__ logits,
                                        const int32_t* __restrict__ rows,
                                        const int32_t* __restrict__ bitmask,
                                        int vocab_size, int words_per_row) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= vocab_size) return;
  const int row = blockIdx.y;
  const uint32_t word =
      static_cast<uint32_t>(bitmask[(size_t)row * words_per_row + (col >> 5)]);
  if (((word >> (col & 31)) & 1u) == 0u) {
    float* orow = logits + (size_t)rows[row] * vocab_size;
    orow[col] = __int_as_float(0xff800000);  // -inf, exact
  }
}

// rows addresses num_rows target rows of the flat logits buffer; bitmask holds
// num_rows * ceil(vocab_size/32) packed words. Forbidden tokens are stored as
// -inf in place; allowed tokens are never touched.
extern "C" int fcuda_grammar_bitmask_apply(float* logits,
                                           const int32_t* rows,
                                           const int32_t* bitmask,
                                           int num_rows, int vocab_size,
                                           cudaStream_t stream) {
  if (!logits || !rows || !bitmask || num_rows <= 0 || vocab_size <= 0)
    return GB_BAD_ARGS;
  const int words_per_row = (vocab_size + 31) / 32;
  const dim3 block(256);
  const dim3 grid((vocab_size + 255) / 256, num_rows);
  k_grammar_bitmask_apply<<<grid, block, 0, stream>>>(
      logits, rows, bitmask, vocab_size, words_per_row);
  return cudaPeekAtLastError() == cudaSuccess ? GB_OK : GB_CUDA_ERROR;
}

#undef GB_OK
#undef GB_BAD_ARGS
#undef GB_CUDA_ERROR
