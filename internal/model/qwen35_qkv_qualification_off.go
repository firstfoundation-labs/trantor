//go:build !cuda || !cgo || !trantor_cuda_q4k_qkv_qualification || !trantor_cuda_v41_index_select

package model

import "firstfoundation.si/trantor/internal/compute"

// Ordinary builds do not probe a candidate, stage weights, or change dispatch.
func (s *Session) qwen35QKVQualification(_ int, _ compute.Tensor) (compute.Tensor, compute.Tensor, compute.Tensor, bool, error) {
	return compute.Tensor{}, compute.Tensor{}, compute.Tensor{}, false, nil
}
