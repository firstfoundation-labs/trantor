//go:build cuda && cgo && trantor_cuda_q4k_qkv_qualification && trantor_cuda_v41_index_select

package model

import "firstfoundation.si/trantor/internal/compute"

type qwen35QKVQualificationBackend interface {
	Q4KQKVSharedInputQualification(wq, wk, wv, x compute.Tensor) (compute.Tensor, compute.Tensor, compute.Tensor, bool, error)
}

func (s *Session) qwen35QKVQualification(layer int, x compute.Tensor) (compute.Tensor, compute.Tensor, compute.Tensor, bool, error) {
	candidate, ok := s.Backend.(qwen35QKVQualificationBackend)
	if !ok {
		return compute.Tensor{}, compute.Tensor{}, compute.Tensor{}, false, nil
	}
	if s.M.Cfg.AttnOutputGate {
		if _, ok := s.Backend.(qwen35QueryGateSplitBackend); !ok {
			return compute.Tensor{}, compute.Tensor{}, compute.Tensor{}, false, nil
		}
	}
	return candidate.Q4KQKVSharedInputQualification(
		s.matWeightHAL(layerName(layer, "self_attn.q_proj.weight")),
		s.matWeightHAL(layerName(layer, "self_attn.k_proj.weight")),
		s.matWeightHAL(layerName(layer, "self_attn.v_proj.weight")), x)
}
