package ggufload

import (
	"fmt"
	"strings"

	"firstfoundation.si/trantor/internal/modeldescriptor"
)

// DenseGQAWeightPlanSpec builds a declarative weight plan specification for
// standard dense GQA transformer families (e.g. llama, qwen4, mistral).
func DenseGQAWeightPlanSpec(family string, numLayers int) GenericWeightPlanSpec {
	fam := strings.TrimSpace(family)
	if fam == "" {
		fam = "llama"
	}
	return GenericWeightPlanSpec{
		Family:          fam,
		Arch:            fam,
		NumLayers:       numLayers,
		HasLoop:         false,
		RejectUnmatched: true,
		Rules: []GenericTensorRule{
			{Name: "token_embd", Role: RoleEmbedding, Pattern: "token_embd.weight", MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "output_norm", Role: RoleNorm, Pattern: "output_norm.weight", MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: true},
			{Name: "output", Role: RoleOutput, Pattern: "output.weight", MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: false},
			{Name: "rope_freqs", Role: RoleAuxiliary, Pattern: "rope_freqs.weight", MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},

			{Name: "attn_norm", Role: RoleNorm, Pattern: "blk.{layer}.attn_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: true},
			{Name: "attn_q", Role: RoleAttention, Pattern: "blk.{layer}.attn_q.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "attn_k", Role: RoleAttention, Pattern: "blk.{layer}.attn_k.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "attn_v", Role: RoleAttention, Pattern: "blk.{layer}.attn_v.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "attn_output", Role: RoleAttention, Pattern: "blk.{layer}.attn_output.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "attn_q_norm", Role: RoleNorm, Pattern: "blk.{layer}.attn_q_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
			{Name: "attn_k_norm", Role: RoleNorm, Pattern: "blk.{layer}.attn_k_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
			{Name: "attn_bias", Role: RoleAttention, Pattern: "blk.{layer}.attn_*.bias", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
			{Name: "post_attention_norm", Role: RoleNorm, Pattern: "blk.{layer}.post_attention_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},

			{Name: "ffn_norm", Role: RoleNorm, Pattern: "blk.{layer}.ffn_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: true},
			{Name: "ffn_gate", Role: RoleDenseFFN, Pattern: "blk.{layer}.ffn_gate.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "ffn_up", Role: RoleDenseFFN, Pattern: "blk.{layer}.ffn_up.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "ffn_down", Role: RoleDenseFFN, Pattern: "blk.{layer}.ffn_down.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
			{Name: "post_ffw_norm", Role: RoleNorm, Pattern: "blk.{layer}.post_ffw_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		},
	}
}

func DenseGQAStateContracts(numLayers int) []modeldescriptor.StateContract {
	if numLayers <= 0 {
		return nil
	}
	out := make([]modeldescriptor.StateContract, 0, numLayers)
	for i := 0; i < numLayers; i++ {
		out = append(out, modeldescriptor.StateContract{
			ProducerID:         fmt.Sprintf("layer.%02d.kv", i),
			Kind:               "kv",
			CoordSystem:        modeldescriptor.CoordSystemTokenPosition,
			RecoverabilityKind: modeldescriptor.RecoverabilityCompleteHistory,
			Consumers: []modeldescriptor.StateConsumerDemand{
				{
					ConsumerID: fmt.Sprintf("layer.%02d.attn", i),
					Retention:  modeldescriptor.RetentionFullPrefix,
				},
			},
			EffectiveRetention: modeldescriptor.RetentionSpec{
				Kind: modeldescriptor.RetentionFullPrefix,
			},
		})
	}
	return out
}
