package modelgraph

import (
	"errors"
	"fmt"
	"strings"

	"firstfoundation.si/trantor/internal/modeldescriptor"
)

var ErrInvalidGraph = errors.New("modelgraph: invalid graph")

func Validate(g *Graph) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", ErrInvalidGraph)
	}
	if g.Schema != Schema {
		return fmt.Errorf("%w: schema %q != %q", ErrInvalidGraph, g.Schema, Schema)
	}
	if strings.TrimSpace(g.ID) == "" {
		return fmt.Errorf("%w: empty id", ErrInvalidGraph)
	}
	if strings.TrimSpace(g.Family) == "" {
		return fmt.Errorf("%w: empty family", ErrInvalidGraph)
	}
	if err := validateDimensions(g.Dimensions); err != nil {
		return err
	}
	if strings.TrimSpace(g.Embedding.WeightRole) == "" {
		return fmt.Errorf("%w: embedding.weight_role is required", ErrInvalidGraph)
	}
	if err := validateNormOp("final_norm", &g.FinalNorm); err != nil {
		return err
	}
	if strings.TrimSpace(g.LMHead.WeightRole) == "" && !g.LMHead.TiedEmbeddings {
		return fmt.Errorf("%w: lm_head.weight_role is required when tied_embeddings is false", ErrInvalidGraph)
	}
	if len(g.Blocks) == 0 {
		return fmt.Errorf("%w: at least one block definition is required", ErrInvalidGraph)
	}
	for name, blk := range g.Blocks {
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("%w: empty block name", ErrInvalidGraph)
		}
		if err := validateBlock(name, blk, g.Dimensions); err != nil {
			return err
		}
	}
	steps, err := ExpandLayerSchedule(g)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidGraph, err)
	}
	if len(steps) == 0 {
		return fmt.Errorf("%w: schedule expands to zero steps", ErrInvalidGraph)
	}
	for _, st := range steps {
		if st.LayerIndex < 0 || st.LayerIndex >= g.Dimensions.NumLayers {
			return fmt.Errorf("%w: step %d layer_index %d out of range [0,%d)", ErrInvalidGraph, st.StepIndex, st.LayerIndex, g.Dimensions.NumLayers)
		}
		if _, ok := g.Blocks[st.BlockName]; !ok {
			return fmt.Errorf("%w: step %d references unknown block %q", ErrInvalidGraph, st.StepIndex, st.BlockName)
		}
	}
	if err := validateTensorBindings(g.TensorBindings, g.Blocks); err != nil {
		return err
	}
	if len(g.StateContracts) > 0 {
		if _, err := modeldescriptor.NormalizeStateContracts(g.StateContracts); err != nil {
			return fmt.Errorf("%w: state_contracts: %v", ErrInvalidGraph, err)
		}
	}
	return nil
}

func validateDimensions(d Dimensions) error {
	if d.VocabSize <= 0 {
		return fmt.Errorf("%w: vocab_size must be > 0", ErrInvalidGraph)
	}
	if d.HiddenSize <= 0 {
		return fmt.Errorf("%w: hidden_size must be > 0", ErrInvalidGraph)
	}
	if d.NumLayers <= 0 {
		return fmt.Errorf("%w: num_layers must be > 0", ErrInvalidGraph)
	}
	if d.NumHeads <= 0 || d.NumKVHeads <= 0 {
		return fmt.Errorf("%w: num_heads and num_kv_heads must be > 0", ErrInvalidGraph)
	}
	if d.NumHeads%d.NumKVHeads != 0 {
		return fmt.Errorf("%w: num_heads (%d) must be divisible by num_kv_heads (%d)", ErrInvalidGraph, d.NumHeads, d.NumKVHeads)
	}
	if d.HeadDim <= 0 {
		return fmt.Errorf("%w: head_dim must be > 0", ErrInvalidGraph)
	}
	if d.IntermediateSize <= 0 && d.MoEIntermediateSize <= 0 {
		return fmt.Errorf("%w: intermediate_size or moe_intermediate_size must be > 0", ErrInvalidGraph)
	}
	if d.NumExperts < 0 || d.NumExpertsPerTok < 0 {
		return fmt.Errorf("%w: negative expert counts", ErrInvalidGraph)
	}
	if d.NumExperts > 0 && (d.NumExpertsPerTok <= 0 || d.NumExpertsPerTok > d.NumExperts) {
		return fmt.Errorf("%w: num_experts_per_tok (%d) must be in [1,%d]", ErrInvalidGraph, d.NumExpertsPerTok, d.NumExperts)
	}
	return nil
}

func validateBlock(name string, blk BlockSpec, dims Dimensions) error {
	if len(blk.Ops) == 0 {
		return fmt.Errorf("%w: block %q has no ops", ErrInvalidGraph, name)
	}
	seen := make(map[string]bool, len(blk.Ops))
	for i, op := range blk.Ops {
		if strings.TrimSpace(op.Name) == "" {
			return fmt.Errorf("%w: block %q op[%d] has empty name", ErrInvalidGraph, name, i)
		}
		if seen[op.Name] {
			return fmt.Errorf("%w: block %q duplicate op name %q", ErrInvalidGraph, name, op.Name)
		}
		seen[op.Name] = true
		switch op.Kind {
		case OpNorm:
			if err := validateNormOp(name+"."+op.Name, op.Norm); err != nil {
				return err
			}
		case OpQKVProj:
			if op.QKV == nil {
				return fmt.Errorf("%w: block %q op %q missing qkv spec", ErrInvalidGraph, name, op.Name)
			}
			if op.QKV.FusedQKVRole == "" && (op.QKV.QRole == "" || op.QKV.KRole == "" || op.QKV.VRole == "") {
				return fmt.Errorf("%w: block %q op %q requires q/k/v roles or fused_qkv_role", ErrInvalidGraph, name, op.Name)
			}
			if op.QKV.ORole == "" {
				return fmt.Errorf("%w: block %q op %q requires o_role", ErrInvalidGraph, name, op.Name)
			}
		case OpRoPE:
			if op.RoPE == nil {
				return fmt.Errorf("%w: block %q op %q missing rope spec", ErrInvalidGraph, name, op.Name)
			}
		case OpAttn:
			if op.Attn == nil {
				return fmt.Errorf("%w: block %q op %q missing attn spec", ErrInvalidGraph, name, op.Name)
			}
			if op.Attn.SlidingWindow < 0 {
				return fmt.Errorf("%w: block %q op %q negative sliding_window", ErrInvalidGraph, name, op.Name)
			}
		case OpGDN:
			if op.GDN == nil {
				return fmt.Errorf("%w: block %q op %q missing gdn spec", ErrInvalidGraph, name, op.Name)
			}
			if op.GDN.QRole == "" || op.GDN.KRole == "" || op.GDN.VRole == "" || op.GDN.GateRole == "" || op.GDN.BetaRole == "" || op.GDN.DecayRole == "" || op.GDN.ORole == "" {
				return fmt.Errorf("%w: block %q op %q missing required GDN roles", ErrInvalidGraph, name, op.Name)
			}
		case OpMLA:
			if op.MLA == nil || op.MLA.KVLoRARank <= 0 || op.MLA.VHeadDim <= 0 {
				return fmt.Errorf("%w: block %q op %q invalid mla spec", ErrInvalidGraph, name, op.Name)
			}
		case OpMoE:
			if op.MoE == nil {
				return fmt.Errorf("%w: block %q op %q missing moe spec", ErrInvalidGraph, name, op.Name)
			}
			if op.MoE.NumExperts <= 0 || op.MoE.TopK <= 0 || op.MoE.TopK > op.MoE.NumExperts {
				return fmt.Errorf("%w: block %q op %q invalid moe experts/top_k", ErrInvalidGraph, name, op.Name)
			}
			if op.MoE.RouterRole == "" || op.MoE.GateRole == "" || op.MoE.UpRole == "" || op.MoE.DownRole == "" {
				return fmt.Errorf("%w: block %q op %q missing moe roles", ErrInvalidGraph, name, op.Name)
			}
			if dims.NumExperts > 0 && op.MoE.NumExperts != dims.NumExperts {
				return fmt.Errorf("%w: block %q op %q moe experts %d != dims %d", ErrInvalidGraph, name, op.Name, op.MoE.NumExperts, dims.NumExperts)
			}
		case OpDenseMLP:
			if op.MLP == nil || op.MLP.UpRole == "" || op.MLP.DownRole == "" {
				return fmt.Errorf("%w: block %q op %q invalid dense_mlp spec", ErrInvalidGraph, name, op.Name)
			}
		case OpResidual:
			if op.Residual == nil || (op.Residual.SaveAnchor == "" && op.Residual.AddFrom == "") {
				return fmt.Errorf("%w: block %q op %q residual requires save_anchor or add_from", ErrInvalidGraph, name, op.Name)
			}
		case OpEmbed, OpLMHead:
		default:
			return fmt.Errorf("%w: block %q op %q unknown kind %q", ErrInvalidGraph, name, op.Name, op.Kind)
		}
	}
	return nil
}

func validateNormOp(ctx string, n *NormOp) error {
	if n == nil {
		return fmt.Errorf("%w: %s missing norm spec", ErrInvalidGraph, ctx)
	}
	if n.Type != "rmsnorm" && n.Type != "layernorm" {
		return fmt.Errorf("%w: %s invalid norm type %q", ErrInvalidGraph, ctx, n.Type)
	}
	if strings.TrimSpace(n.WeightRole) == "" {
		return fmt.Errorf("%w: %s missing weight_role", ErrInvalidGraph, ctx)
	}
	return nil
}

func validateTensorBindings(bindings []TensorBinding, blocks map[string]BlockSpec) error {
	for i, b := range bindings {
		if strings.TrimSpace(b.Role) == "" || strings.TrimSpace(b.Canonical) == "" {
			return fmt.Errorf("%w: tensor_bindings[%d] requires role and canonical", ErrInvalidGraph, i)
		}
		switch b.Scope {
		case "global", "layer", "expert":
		default:
			return fmt.Errorf("%w: tensor_bindings[%d] invalid scope %q", ErrInvalidGraph, i, b.Scope)
		}
		if b.BlockFilter != "" {
			if _, ok := blocks[b.BlockFilter]; !ok {
				return fmt.Errorf("%w: tensor_bindings[%d] unknown block_filter %q", ErrInvalidGraph, i, b.BlockFilter)
			}
		}
	}
	return nil
}
