//go:build cuda && cgo && !((trantor_cuda_v41_compressor && !trantor_cuda_v41_compressor_pool && trantor_cuda_v41_compressor_pending) || (trantor_cuda_q4k_qkv_qualification && trantor_cuda_v41_index_select && trantor_cuda_q4k_qkv_async))

package compute

// Async owners have not qualified capture-once coexistence.
func cudaAsyncGraphOnceAllowed() bool { return true }
