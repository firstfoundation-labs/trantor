package ggufload

import (
	"fmt"
	"strings"

	"firstfoundation.si/trantor/internal/modeldescriptor"
)

// MoEHybridLoopWeightPlanSpec builds a declarative weight plan specification for
// MoE / hybrid attention / optional looped-controller families (e.g. inkling2_loop).
func MoEHybridLoopWeightPlanSpec(family string, numLayers int, hasLoop bool) GenericWeightPlanSpec {
	fam := strings.TrimSpace(family)
	if fam == "" {
		if hasLoop {
			fam = inkling2ArchLoop
		} else {
			fam = inkling2ArchBase
		}
	}
	rules := []GenericTensorRule{
		{Name: "token_embd", Role: RoleEmbedding, Pattern: "token_embd.weight", MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
		{Name: "token_embd_norm", Role: RoleNorm, Pattern: "token_embd_norm.weight", MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "output_norm", Role: RoleNorm, Pattern: "output_norm.weight", MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: true},
		{Name: "output_res_query", Role: RoleAuxiliary, Pattern: "output_res_query.weight", MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "output", Role: RoleOutput, Pattern: "output.weight", MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: false},

		{Name: "attn_q", Role: RoleAttention, Pattern: "blk.{layer}.attn_q.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
		{Name: "attn_k", Role: RoleAttention, Pattern: "blk.{layer}.attn_k.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
		{Name: "attn_v", Role: RoleAttention, Pattern: "blk.{layer}.attn_v.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
		{Name: "attn_output", Role: RoleAttention, Pattern: "blk.{layer}.attn_output.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
		{Name: "attn_gate", Role: RoleAttention, Pattern: "blk.{layer}.attn_gate.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: false},
		{Name: "attn_rel", Role: RoleAttention, Pattern: "blk.{layer}.attn_rel.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: false},
		{Name: "attn_sink_proj", Role: RoleAttention, Pattern: "blk.{layer}.attn_sink_proj.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: false},
		{Name: "attn_conv_proj", Role: RoleAttention, Pattern: "blk.{layer}.attn_*_conv_proj.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: false},
		{Name: "attn_norm", Role: RoleNorm, Pattern: "blk.{layer}.attn_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_inp_norm", Role: RoleNorm, Pattern: "blk.{layer}.attn_*_inp_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_q_clip", Role: RoleAuxiliary, Pattern: "blk.{layer}.attn_q_clip.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_rel_bias", Role: RoleAuxiliary, Pattern: "blk.{layer}.attn_rel_bias.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_rel_clip", Role: RoleAuxiliary, Pattern: "blk.{layer}.attn_rel_clip.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_k_conv", Role: RoleAuxiliary, Pattern: "blk.{layer}.attn_k_conv.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_v_conv", Role: RoleAuxiliary, Pattern: "blk.{layer}.attn_v_conv.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_post_conv", Role: RoleAuxiliary, Pattern: "blk.{layer}.attn_post_conv.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "attn_res_query", Role: RoleAuxiliary, Pattern: "blk.{layer}.attn_res_query.weight", LayerScoped: true, MinRank: 1, MaxRank: 2, AllowedDTypes: genericNormDTypes, Required: false},

		{Name: "ffn_norm", Role: RoleNorm, Pattern: "blk.{layer}.ffn_norm.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: true},
		{Name: "ffn_post_conv", Role: RoleAuxiliary, Pattern: "blk.{layer}.ffn_post_conv.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "ffn_res_query", Role: RoleAuxiliary, Pattern: "blk.{layer}.ffn_res_query.weight", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "exp_probs_bias", Role: RoleRouter, Pattern: "blk.{layer}.exp_probs_b.bias", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: genericNormDTypes, Required: false},
		{Name: "ffn_router", Role: RoleRouter, Pattern: "blk.{layer}.ffn_gate_inp.weight", LayerScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true},
		{Name: "ffn_gate_up_exps", Role: RoleMoEExpert, Pattern: "blk.{layer}.ffn_gate_up_exps.weight", LayerScoped: true, MinRank: 3, MaxRank: 3, AllowedDTypes: genericMoEExpertDTypes, Required: true},
		{Name: "ffn_down_exps", Role: RoleMoEExpert, Pattern: "blk.{layer}.ffn_down_exps.weight", LayerScoped: true, MinRank: 3, MaxRank: 3, AllowedDTypes: genericMoEExpertDTypes, Required: true},
		{Name: "ffn_split_exps", Role: RoleMoEExpert, Pattern: "blk.{layer}.ffn_*_exps.weight", LayerScoped: true, MinRank: 3, MaxRank: 3, AllowedDTypes: genericMoEExpertDTypes, Required: false},
		{Name: "ffn_exps_scale", Role: RoleNVFP4Scale, Pattern: "blk.{layer}.ffn_*_exps.scale", LayerScoped: true, MinRank: 1, MaxRank: 1, AllowedDTypes: []TensorType{TensorF32}, Required: false},
	}
	if hasLoop {
		rules = append(rules, GenericTensorRule{
			Name: "loop_msg_query", Role: RoleLoopControl, Pattern: "blk.{layer}.loop_msg_query.weight",
			LayerScoped: true, LoopScoped: true, Rows: 4, MinRank: 2, MaxRank: 2, AllowedDTypes: genericNormDTypes, Required: true,
		})
		for _, op := range []string{"q", "k", "v", "ffn"} {
			for _, slot := range []string{"down", "gain", "forget"} {
				name := "loop_" + op + "_ctrl_" + slot
				rules = append(rules, GenericTensorRule{
					Name: name, Role: RoleLoopControl, Pattern: "blk.{layer}." + name + ".weight",
					LayerScoped: true, LoopScoped: true, MinRank: 2, MaxRank: 2, AllowedDTypes: genericDenseWeightDTypes, Required: true,
				})
			}
		}
	}
	return GenericWeightPlanSpec{
		Family:          fam,
		Arch:            fam,
		NumLayers:       numLayers,
		HasLoop:         hasLoop,
		RejectUnmatched: true,
		Rules:           rules,
	}
}

func MoEHybridLoopStateContracts(globalLayers, windowLayers, recurrentLayers, windowSize, loopBlockSize int) []modeldescriptor.StateContract {
	capHint := max(0, globalLayers) + max(0, windowLayers) + max(0, recurrentLayers) + 1
	out := make([]modeldescriptor.StateContract, 0, capHint)
	for i := 0; i < globalLayers; i++ {
		out = append(out, modeldescriptor.StateContract{
			ProducerID:         fmt.Sprintf("global.layer.%02d.kv", i),
			Kind:               "kv_global",
			CoordSystem:        modeldescriptor.CoordSystemTokenPosition,
			RecoverabilityKind: modeldescriptor.RecoverabilityCompleteHistory,
			Consumers: []modeldescriptor.StateConsumerDemand{
				{
					ConsumerID: fmt.Sprintf("global.layer.%02d.attn", i),
					Retention:  modeldescriptor.RetentionFullPrefix,
				},
			},
			EffectiveRetention: modeldescriptor.RetentionSpec{
				Kind: modeldescriptor.RetentionFullPrefix,
			},
		})
	}
	for i := 0; i < windowLayers; i++ {
		out = append(out, modeldescriptor.StateContract{
			ProducerID:         fmt.Sprintf("window.layer.%02d.kv", i),
			Kind:               "kv_window",
			CoordSystem:        modeldescriptor.CoordSystemWindowOffset,
			RecoverabilityKind: modeldescriptor.RecoverabilitySnapshotOnly,
			Consumers: []modeldescriptor.StateConsumerDemand{
				{
					ConsumerID: fmt.Sprintf("window.layer.%02d.swa", i),
					Retention:  modeldescriptor.RetentionWindow,
					WindowSize: windowSize,
				},
			},
			EffectiveRetention: modeldescriptor.RetentionSpec{
				Kind:       modeldescriptor.RetentionWindow,
				WindowSize: windowSize,
			},
		})
	}
	for i := 0; i < recurrentLayers; i++ {
		out = append(out, modeldescriptor.StateContract{
			ProducerID:         fmt.Sprintf("recurrent.layer.%02d.state", i),
			Kind:               "recurrent",
			CoordSystem:        modeldescriptor.CoordSystemRecurrentStep,
			RecoverabilityKind: modeldescriptor.RecoverabilitySnapshotOnly,
			Consumers: []modeldescriptor.StateConsumerDemand{
				{
					ConsumerID: fmt.Sprintf("recurrent.layer.%02d.mixer", i),
					Retention:  modeldescriptor.RetentionNewestOnly,
				},
			},
			EffectiveRetention: modeldescriptor.RetentionSpec{
				Kind: modeldescriptor.RetentionNewestOnly,
			},
		})
	}
	if loopBlockSize > 0 {
		out = append(out, modeldescriptor.StateContract{
			ProducerID:         "loop.block.state",
			Kind:               "loop_block",
			CoordSystem:        modeldescriptor.CoordSystemBlockIndex,
			RecoverabilityKind: modeldescriptor.RecoverabilityClosedBlockBoundary,
			Consumers: []modeldescriptor.StateConsumerDemand{
				{
					ConsumerID: "loop.block.controller",
					Retention:  modeldescriptor.RetentionWindow,
					WindowSize: loopBlockSize,
				},
			},
			EffectiveRetention: modeldescriptor.RetentionSpec{
				Kind:       modeldescriptor.RetentionWindow,
				WindowSize: loopBlockSize,
			},
		})
	}
	return out
}
