package modelgraph

func standardGlobalBindings(tied bool) []TensorBinding {
	return []TensorBinding{
		{Role: "embed_tokens.weight", Canonical: "model.embed_tokens.weight", Scope: "global"},
		{Role: "final_norm.weight", Canonical: "model.norm.weight", Scope: "global"},
		{Role: "lm_head.weight", Canonical: "lm_head.weight", Scope: "global", Optional: tied},
	}
}

func gqaBlockSpec(dims Dimensions, withMoE bool) BlockSpec {
	eps := dims.RMSEps
	if eps == 0 {
		eps = 1e-6
	}
	theta := dims.RoPETheta
	if theta == 0 {
		theta = 10000.0
	}
	ops := []OpSpec{
		{Kind: OpResidual, Name: "save_attn", Residual: &ResidualOp{SaveAnchor: "attn_in"}},
		{Kind: OpNorm, Name: "input_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "input_layernorm.weight"}},
		{Kind: OpQKVProj, Name: "qkv", QKV: &QKVProjOp{QRole: "self_attn.q_proj.weight", KRole: "self_attn.k_proj.weight", VRole: "self_attn.v_proj.weight", ORole: "self_attn.o_proj.weight"}},
		{Kind: OpRoPE, Name: "rope", RoPE: &RoPEOp{Theta: theta, PartialRotaryFactor: dims.PartialRotaryFactor}},
		{Kind: OpAttn, Name: "attn", Attn: &AttnOp{Causal: true, SlidingWindow: dims.SlidingWindow}},
		{Kind: OpResidual, Name: "add_attn", Residual: &ResidualOp{AddFrom: "attn_in", Scale: 1.0}},
		{Kind: OpResidual, Name: "save_ffn", Residual: &ResidualOp{SaveAnchor: "ffn_in"}},
		{Kind: OpNorm, Name: "post_attn_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "post_attention_layernorm.weight"}},
	}
	if withMoE {
		ops = append(ops, OpSpec{Kind: OpMoE, Name: "moe", MoE: &MoEOp{
			RouterRole:     "mlp.gate.weight",
			NumExperts:     dims.NumExperts,
			TopK:           dims.NumExpertsPerTok,
			GateRole:       "mlp.experts.{expert}.gate_proj.weight",
			UpRole:         "mlp.experts.{expert}.up_proj.weight",
			DownRole:       "mlp.experts.{expert}.down_proj.weight",
			Activation:     "swiglu",
			NormTopKProb:   true,
			SharedGateRole: "mlp.shared_expert.gate_proj.weight",
			SharedUpRole:   "mlp.shared_expert.up_proj.weight",
			SharedDownRole: "mlp.shared_expert.down_proj.weight",
		}})
	} else {
		ops = append(ops, OpSpec{Kind: OpDenseMLP, Name: "mlp", MLP: &DenseMLPOp{
			GateRole:   "mlp.gate_proj.weight",
			UpRole:     "mlp.up_proj.weight",
			DownRole:   "mlp.down_proj.weight",
			Activation: "swiglu",
		}})
	}
	ops = append(ops, OpSpec{Kind: OpResidual, Name: "add_ffn", Residual: &ResidualOp{AddFrom: "ffn_in", Scale: 1.0}})
	return BlockSpec{Ops: ops}
}

func gdnMoEBlockSpec(dims Dimensions) BlockSpec {
	eps := dims.RMSEps
	if eps == 0 {
		eps = 1e-6
	}
	return BlockSpec{Ops: []OpSpec{
		{Kind: OpResidual, Name: "save_gdn", Residual: &ResidualOp{SaveAnchor: "gdn_in"}},
		{Kind: OpNorm, Name: "input_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "input_layernorm.weight"}},
		{Kind: OpGDN, Name: "gdn", GDN: &GDNOp{
			QRole:     "linear_attn.q_proj.weight",
			KRole:     "linear_attn.k_proj.weight",
			VRole:     "linear_attn.v_proj.weight",
			GateRole:  "linear_attn.g_proj.weight",
			BetaRole:  "linear_attn.b_proj.weight",
			DecayRole: "linear_attn.a_proj.weight",
			ORole:     "linear_attn.o_proj.weight",
			NormRole:  "linear_attn.norm.weight",
		}},
		{Kind: OpResidual, Name: "add_gdn", Residual: &ResidualOp{AddFrom: "gdn_in", Scale: 1.0}},
		{Kind: OpResidual, Name: "save_ffn", Residual: &ResidualOp{SaveAnchor: "ffn_in"}},
		{Kind: OpNorm, Name: "post_attn_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "post_attention_layernorm.weight"}},
		{Kind: OpMoE, Name: "moe", MoE: &MoEOp{
			RouterRole:     "mlp.gate.weight",
			NumExperts:     dims.NumExperts,
			TopK:           dims.NumExpertsPerTok,
			GateRole:       "mlp.experts.{expert}.gate_proj.weight",
			UpRole:         "mlp.experts.{expert}.up_proj.weight",
			DownRole:       "mlp.experts.{expert}.down_proj.weight",
			Activation:     "swiglu",
			NormTopKProb:   true,
			SharedGateRole: "mlp.shared_expert.gate_proj.weight",
			SharedUpRole:   "mlp.shared_expert.up_proj.weight",
			SharedDownRole: "mlp.shared_expert.down_proj.weight",
		}},
		{Kind: OpResidual, Name: "add_ffn", Residual: &ResidualOp{AddFrom: "ffn_in", Scale: 1.0}},
	}}
}

func gqaLayerBindings(blockFilter string) []TensorBinding {
	return []TensorBinding{
		{Role: "input_layernorm.weight", Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.q_proj.weight", Canonical: "model.layers.{layer}.self_attn.q_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.k_proj.weight", Canonical: "model.layers.{layer}.self_attn.k_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.v_proj.weight", Canonical: "model.layers.{layer}.self_attn.v_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.o_proj.weight", Canonical: "model.layers.{layer}.self_attn.o_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "post_attention_layernorm.weight", Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
	}
}

func denseMLPBindings(blockFilter string) []TensorBinding {
	return []TensorBinding{
		{Role: "mlp.gate_proj.weight", Canonical: "model.layers.{layer}.mlp.gate_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "mlp.up_proj.weight", Canonical: "model.layers.{layer}.mlp.up_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "mlp.down_proj.weight", Canonical: "model.layers.{layer}.mlp.down_proj.weight", Scope: "layer", BlockFilter: blockFilter},
	}
}

func moeBindings(blockFilter string, hasShared bool) []TensorBinding {
	out := []TensorBinding{
		{Role: "mlp.gate.weight", Canonical: "model.layers.{layer}.mlp.gate.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "mlp.experts.{expert}.gate_proj.weight", Canonical: "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight", Scope: "expert", BlockFilter: blockFilter},
		{Role: "mlp.experts.{expert}.up_proj.weight", Canonical: "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight", Scope: "expert", BlockFilter: blockFilter},
		{Role: "mlp.experts.{expert}.down_proj.weight", Canonical: "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight", Scope: "expert", BlockFilter: blockFilter},
	}
	if hasShared {
		out = append(out,
			TensorBinding{Role: "mlp.shared_expert.gate_proj.weight", Canonical: "model.layers.{layer}.mlp.shared_expert.gate_proj.weight", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			TensorBinding{Role: "mlp.shared_expert.up_proj.weight", Canonical: "model.layers.{layer}.mlp.shared_expert.up_proj.weight", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			TensorBinding{Role: "mlp.shared_expert.down_proj.weight", Canonical: "model.layers.{layer}.mlp.shared_expert.down_proj.weight", Scope: "layer", BlockFilter: blockFilter, Optional: true},
		)
	}
	return out
}

func gdnBindings(blockFilter string) []TensorBinding {
	return []TensorBinding{
		{Role: "input_layernorm.weight", Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.q_proj.weight", Canonical: "model.layers.{layer}.linear_attn.q_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.k_proj.weight", Canonical: "model.layers.{layer}.linear_attn.k_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.v_proj.weight", Canonical: "model.layers.{layer}.linear_attn.v_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.g_proj.weight", Canonical: "model.layers.{layer}.linear_attn.g_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.b_proj.weight", Canonical: "model.layers.{layer}.linear_attn.b_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.a_proj.weight", Canonical: "model.layers.{layer}.linear_attn.a_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.o_proj.weight", Canonical: "model.layers.{layer}.linear_attn.o_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "linear_attn.norm.weight", Canonical: "model.layers.{layer}.linear_attn.norm.weight", Scope: "layer", BlockFilter: blockFilter, Optional: true},
		{Role: "post_attention_layernorm.weight", Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
	}
}

func PresetDenseGQA(id string, dims Dimensions) *Graph {
	eps := dims.RMSEps
	if eps == 0 {
		eps = 1e-6
	}
	bindings := standardGlobalBindings(false)
	bindings = append(bindings, gqaLayerBindings("dense_gqa")...)
	bindings = append(bindings, denseMLPBindings("dense_gqa")...)
	g := &Graph{
		Schema:     Schema,
		ID:         id,
		Family:     "dense_gqa",
		Dimensions: dims,
		Embedding:  EmbedSpec{WeightRole: "embed_tokens.weight"},
		Blocks: map[string]BlockSpec{
			"dense_gqa": gqaBlockSpec(dims, false),
		},
		Schedule: LayerSchedule{
			Mode:         ScheduleUniform,
			DefaultBlock: "dense_gqa",
		},
		FinalNorm:      NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "final_norm.weight"},
		LMHead:         LMHeadSpec{WeightRole: "lm_head.weight"},
		TensorBindings: bindings,
	}
	if sc, err := BindStateContracts(g); err == nil {
		g.StateContracts = sc
	}
	return g
}

func PresetHybridGDNMoE(id string, dims Dimensions, pattern []string) *Graph {
	eps := dims.RMSEps
	if eps == 0 {
		eps = 1e-6
	}
	if len(pattern) == 0 {
		pattern = make([]string, dims.NumLayers)
		for i := 0; i < dims.NumLayers; i++ {
			if (i+1)%4 == 0 || i == dims.NumLayers-1 {
				pattern[i] = "full_gqa_moe"
			} else {
				pattern[i] = "gdn_moe"
			}
		}
	}
	hasShared := dims.SharedExpertIntermediateSize > 0
	bindings := standardGlobalBindings(false)
	bindings = append(bindings, gdnBindings("gdn_moe")...)
	bindings = append(bindings, moeBindings("gdn_moe", hasShared)...)
	bindings = append(bindings, gqaLayerBindings("full_gqa_moe")...)
	bindings = append(bindings, moeBindings("full_gqa_moe", hasShared)...)
	g := &Graph{
		Schema:     Schema,
		ID:         id,
		Family:     "hybrid_gdn_moe",
		Dimensions: dims,
		Embedding:  EmbedSpec{WeightRole: "embed_tokens.weight"},
		Blocks: map[string]BlockSpec{
			"gdn_moe":      gdnMoEBlockSpec(dims),
			"full_gqa_moe": gqaBlockSpec(dims, true),
		},
		Schedule: LayerSchedule{
			Mode:        SchedulePattern,
			LayerBlocks: pattern,
		},
		FinalNorm:      NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "final_norm.weight"},
		LMHead:         LMHeadSpec{WeightRole: "lm_head.weight"},
		TensorBindings: bindings,
	}
	if sc, err := BindStateContracts(g); err == nil {
		g.StateContracts = sc
	}
	return g
}

func PresetRecurrentLoop(id string, dims Dimensions, prelude, core, coda, repeats int) *Graph {
	eps := dims.RMSEps
	if eps == 0 {
		eps = 1e-6
	}
	var preludeLayers, coreLayers, codaLayers []int
	idx := 0
	for i := 0; i < prelude; i++ {
		preludeLayers = append(preludeLayers, idx)
		idx++
	}
	for i := 0; i < core; i++ {
		coreLayers = append(coreLayers, idx)
		idx++
	}
	for i := 0; i < coda; i++ {
		codaLayers = append(codaLayers, idx)
		idx++
	}
	dims.NumLayers = idx
	bindings := standardGlobalBindings(false)
	bindings = append(bindings, gqaLayerBindings("loop_block")...)
	bindings = append(bindings, denseMLPBindings("loop_block")...)
	g := &Graph{
		Schema:     Schema,
		ID:         id,
		Family:     "recurrent_loop",
		Dimensions: dims,
		Embedding:  EmbedSpec{WeightRole: "embed_tokens.weight"},
		Blocks: map[string]BlockSpec{
			"loop_block": gqaBlockSpec(dims, false),
		},
		Schedule: LayerSchedule{
			Mode: ScheduleLoop,
			Loop: &LoopSchedule{
				PreludeLayers:     preludeLayers,
				CoreLayers:        coreLayers,
				CodaLayers:        codaLayers,
				RepeatCount:       repeats,
				PreludeBlock:      "loop_block",
				CoreBlock:         "loop_block",
				CodaBlock:         "loop_block",
				LoopResidualScale: 1.0,
			},
		},
		FinalNorm:      NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "final_norm.weight"},
		LMHead:         LMHeadSpec{WeightRole: "lm_head.weight"},
		TensorBindings: bindings,
	}
	if sc, err := BindStateContracts(g); err == nil {
		g.StateContracts = sc
	}
	return g
}
