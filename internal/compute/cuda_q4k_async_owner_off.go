//go:build cuda && cgo && (!trantor_cuda_q4k_qkv_qualification || !trantor_cuda_v41_index_select || !trantor_cuda_q4k_qkv_async)

package compute

func cudaQ4KAsyncRequireDrainLocked(c *cudaBackend) {}

// Terminal cleanup must preserve the primary failure and all storage.
func cudaQ4KAsyncReleaseBlockedLocked() bool { return false }
