package model

import (
	"fmt"
	"math"
	"strings"

	"firstfoundation.si/trantor/internal/model/modelgraph"
)

func CompileModelGraph(cfg Config) (*modelgraph.Graph, error) {
	if cfg.VocabSize <= 0 || cfg.HiddenSize <= 0 || cfg.NumLayers <= 0 || cfg.NumHeads <= 0 {
		return nil, fmt.Errorf("model: compile modelgraph: invalid dimensions vocab=%d hidden=%d layers=%d heads=%d",
			cfg.VocabSize, cfg.HiddenSize, cfg.NumLayers, cfg.NumHeads)
	}
	dims := compileModelGraphDims(cfg)
	id := compileModelGraphID(cfg)
	normType := "rmsnorm"
	if cfg.LayerNorm {
		normType = "layernorm"
	}
	unitOffset := cfg.NormGain1p || cfg.archFamilyHas("gemma")
	eps := dims.RMSEps

	embedScale := cfg.EmbedScale
	if embedScale == 0 && cfg.archFamilyHas("gemma") && cfg.HiddenSize > 0 {
		embedScale = math.Sqrt(float64(cfg.HiddenSize))
	}

	g := &modelgraph.Graph{
		Schema:     modelgraph.Schema,
		ID:         id,
		Dimensions: dims,
		Embedding: modelgraph.EmbedSpec{
			WeightRole: "embed_tokens.weight",
			Scale:      embedScale,
		},
		Blocks: make(map[string]modelgraph.BlockSpec),
		FinalNorm: modelgraph.NormOp{
			Type:       normType,
			Eps:        eps,
			WeightRole: "final_norm.weight",
			UnitOffset: unitOffset,
		},
		LMHead: modelgraph.LMHeadSpec{
			WeightRole:     "lm_head.weight",
			TiedEmbeddings: cfg.TieWordEmbeddings,
		},
		TensorBindings: compileGlobalBindings(cfg.TieWordEmbeddings, cfg.LayerNorm),
	}
	if cfg.LayerNorm {
		g.FinalNorm.BiasRole = "final_norm.bias"
	}

	switch {
	case isRecurrentLoopConfig(cfg):
		compileRecurrentLoopGraph(cfg, dims, g)
	case isHybridGDNOrMoEConfig(cfg):
		compileHybridOrMoEGraph(cfg, dims, g)
	case isGemmaStyleConfig(cfg):
		compileGemmaGraph(cfg, dims, g)
	default:
		compileDenseGQAGraph(cfg, dims, g)
	}

	contracts, err := modelgraph.BindStateContracts(g)
	if err != nil {
		return nil, fmt.Errorf("model: compile modelgraph: %w", err)
	}
	g.StateContracts = contracts

	if err := modelgraph.Validate(g); err != nil {
		return nil, fmt.Errorf("model: compile modelgraph: %w", err)
	}
	return g, nil
}

func ExtractModelGraphWeights(m *Model) (map[string]modelgraph.Tensor, error) {
	if m == nil {
		return nil, fmt.Errorf("model: nil model")
	}
	if len(m.manifest) == 0 {
		return nil, fmt.Errorf("model: no F32 manifest tensors available")
	}
	weights := make(map[string]modelgraph.Tensor, len(m.manifest))
	for name, meta := range m.manifest {
		if meta.Dtype != "" && !strings.EqualFold(meta.Dtype, "f32") {
			return nil, fmt.Errorf("model: tensor %q has unsupported dtype %q (want f32)", name, meta.Dtype)
		}
		if meta.Nbytes%4 != 0 || meta.Offset < 0 || meta.Offset+meta.Nbytes > len(m.raw) {
			return nil, fmt.Errorf("model: tensor %q has invalid manifest bounds offset=%d nbytes=%d raw=%d", name, meta.Offset, meta.Nbytes, len(m.raw))
		}
		src := m.tensor(name)
		data := make([]float32, len(src))
		copy(data, src)
		shape := append([]int(nil), meta.Shape...)
		if len(shape) == 0 {
			shape = []int{len(data)}
		}
		weights[name] = modelgraph.Tensor{
			Shape: shape,
			Data:  data,
		}
	}
	return weights, nil
}

func ExecuteModelViaGraph(m *Model, tokenIDs []int) ([]float32, error) {
	if m == nil {
		return nil, fmt.Errorf("model: nil model")
	}
	weights, err := ExtractModelGraphWeights(m)
	if err != nil {
		return nil, err
	}
	g, err := CompileModelGraph(m.Cfg)
	if err != nil {
		return nil, err
	}
	sess, err := modelgraph.NewSession(g, weights)
	if err != nil {
		return nil, err
	}
	return sess.Prefill(tokenIDs)
}

func compileModelGraphDims(cfg Config) modelgraph.Dimensions {
	numKVHeads := cfg.NumKVHeads
	if numKVHeads <= 0 {
		numKVHeads = cfg.NumHeads
	}
	headDim := cfg.HeadDim
	if headDim <= 0 && cfg.NumHeads > 0 {
		headDim = cfg.HiddenSize / cfg.NumHeads
	}
	eps := cfg.RMSNormEps
	if eps == 0 {
		eps = 1e-6
	}
	theta := cfg.RopeTheta
	if theta == 0 {
		theta = 10000.0
	}
	slidingWin := firstPositiveWindow(cfg)
	sharedInter := cfg.SharedIntermediateSize
	if sharedInter <= 0 && cfg.NSharedExperts > 0 {
		if cfg.MoEIntermediateSize > 0 {
			sharedInter = cfg.MoEIntermediateSize * cfg.NSharedExperts
		} else {
			sharedInter = cfg.IntermediateSize * cfg.NSharedExperts
		}
	}

	return modelgraph.Dimensions{
		VocabSize:                    cfg.VocabSize,
		HiddenSize:                   cfg.HiddenSize,
		NumLayers:                    cfg.NumLayers,
		NumHeads:                     cfg.NumHeads,
		NumKVHeads:                   numKVHeads,
		HeadDim:                      headDim,
		IntermediateSize:             cfg.IntermediateSize,
		MoEIntermediateSize:          cfg.MoEIntermediateSize,
		NumExperts:                   cfg.NumExperts,
		NumExpertsPerTok:             cfg.NumExpertsPerTok,
		SharedExpertIntermediateSize: sharedInter,
		LinearNumKeyHeads:            cfg.LinearNumKeyHeads,
		LinearNumValueHeads:          cfg.LinearNumValueHeads,
		LinearKeyHeadDim:             cfg.LinearKeyHeadDim,
		LinearValueHeadDim:           cfg.LinearValueHeadDim,
		SlidingWindow:                slidingWin,
		RoPETheta:                    theta,
		PartialRotaryFactor:          cfg.PartialRotaryFactor,
		RMSEps:                       eps,
	}
}

func compileModelGraphID(cfg Config) string {
	if s := strings.TrimSpace(cfg.Name); s != "" {
		return s
	}
	if s := strings.TrimSpace(cfg.ModelType); s != "" {
		return s
	}
	return "compiled_model"
}

func isRecurrentLoopConfig(cfg Config) bool {
	return cfg.NumLoops > 1 || cfg.IsInkling2Loop() || cfg.IsNanbeige()
}

func hasLinearAttnConfig(cfg Config) bool {
	if cfg.IsQwen35Hybrid() {
		return true
	}
	if cfg.LinearNumKeyHeads > 0 || cfg.LinearNumValueHeads > 0 ||
		cfg.LinearKeyHeadDim > 0 || cfg.LinearValueHeadDim > 0 || cfg.LinearConvKernelDim > 0 {
		return true
	}
	for _, lt := range cfg.LayerTypes {
		if lt == "linear_attention" {
			return true
		}
	}
	return false
}

func isHybridGDNOrMoEConfig(cfg Config) bool {
	return hasLinearAttnConfig(cfg) || cfg.IsQwen4Family() || cfg.NumExperts > 0
}

func isGemmaStyleConfig(cfg Config) bool {
	return cfg.archFamilyHas("gemma") || cfg.BlockTopology == SandwichNorm
}

func firstPositiveWindow(cfg Config) int {
	for _, w := range cfg.Window {
		if w > 0 {
			return w
		}
	}
	if cfg.LocalAttentionWindow > 0 {
		return cfg.LocalAttentionWindow
	}
	return 0
}

func layerSlidingWindow(cfg Config, layer, fallbackWin int) int {
	if layer >= 0 && layer < len(cfg.Window) {
		if cfg.Window[layer] > 0 {
			return cfg.Window[layer]
		}
		return 0
	}
	if layer >= 0 && layer < len(cfg.LayerTypes) {
		if cfg.LayerTypes[layer] == "sliding_attention" {
			return fallbackWin
		}
		if cfg.LayerTypes[layer] == "full_attention" {
			return 0
		}
	}
	if cfg.SlidingWindowPattern > 0 && fallbackWin > 0 {
		if (layer+1)%cfg.SlidingWindowPattern == 0 {
			return 0
		}
		return fallbackWin
	}
	return fallbackWin
}

func compileActivationName(cfg Config, gated bool) string {
	if gated {
		if cfg.ActGeluTanh || cfg.ActGeluErf || cfg.archFamilyHas("gemma") {
			return "geglu"
		}
		return "swiglu"
	}
	if cfg.ActGeluTanh || cfg.ActGeluErf {
		return "gelu"
	}
	return "silu"
}

func compileAttnScale(cfg Config) float64 {
	if cfg.QueryPreAttnScalar > 0 {
		return 1.0 / math.Sqrt(float64(cfg.QueryPreAttnScalar))
	}
	return 0
}

type compiledBlockOpts struct {
	normType   string
	unitOffset bool
	sandwich   bool
	qkNorm     bool
	hasBias    bool
	slidingWin int
	attnScale  float64
	logitCap   float64
	withMoE    bool
	hasShared  bool
	denseMLP   bool
	activation string
}

func buildCompiledGQABlock(dims modelgraph.Dimensions, cfg Config, opts compiledBlockOpts) modelgraph.BlockSpec {
	eps := dims.RMSEps
	qkv := &modelgraph.QKVProjOp{
		QRole:   "self_attn.q_proj.weight",
		KRole:   "self_attn.k_proj.weight",
		VRole:   "self_attn.v_proj.weight",
		ORole:   "self_attn.o_proj.weight",
		HasBias: opts.hasBias,
		QKNorm:  opts.qkNorm,
	}
	if opts.qkNorm {
		qkv.QNormRole = "self_attn.q_norm.weight"
		qkv.KNormRole = "self_attn.k_norm.weight"
	}

	inputNorm := &modelgraph.NormOp{
		Type:       opts.normType,
		Eps:        eps,
		WeightRole: "input_layernorm.weight",
		UnitOffset: opts.unitOffset,
	}
	postAttnNorm := &modelgraph.NormOp{
		Type:       opts.normType,
		Eps:        eps,
		WeightRole: "post_attention_layernorm.weight",
		UnitOffset: opts.unitOffset,
	}
	if opts.normType == "layernorm" {
		inputNorm.BiasRole = "input_layernorm.bias"
		postAttnNorm.BiasRole = "post_attention_layernorm.bias"
	}

	ops := []modelgraph.OpSpec{
		{Kind: modelgraph.OpResidual, Name: "save_attn", Residual: &modelgraph.ResidualOp{SaveAnchor: "attn_in"}},
		{Kind: modelgraph.OpNorm, Name: "input_norm", Norm: inputNorm},
		{Kind: modelgraph.OpQKVProj, Name: "qkv", QKV: qkv},
		{Kind: modelgraph.OpRoPE, Name: "rope", RoPE: &modelgraph.RoPEOp{Theta: dims.RoPETheta, PartialRotaryFactor: dims.PartialRotaryFactor}},
		{Kind: modelgraph.OpAttn, Name: "attn", Attn: &modelgraph.AttnOp{Causal: true, SlidingWindow: opts.slidingWin, Scale: opts.attnScale, LogitCap: opts.logitCap}},
	}

	if opts.sandwich {
		preFFNNorm := &modelgraph.NormOp{
			Type:       opts.normType,
			Eps:        eps,
			WeightRole: "pre_feedforward_layernorm.weight",
			UnitOffset: opts.unitOffset,
		}
		postFFNNorm := &modelgraph.NormOp{
			Type:       opts.normType,
			Eps:        eps,
			WeightRole: "post_feedforward_layernorm.weight",
			UnitOffset: opts.unitOffset,
		}
		if opts.normType == "layernorm" {
			preFFNNorm.BiasRole = "pre_feedforward_layernorm.bias"
			postFFNNorm.BiasRole = "post_feedforward_layernorm.bias"
		}
		ops = append(ops,
			modelgraph.OpSpec{Kind: modelgraph.OpNorm, Name: "post_attn_norm", Norm: postAttnNorm},
			modelgraph.OpSpec{Kind: modelgraph.OpResidual, Name: "add_attn", Residual: &modelgraph.ResidualOp{AddFrom: "attn_in", Scale: 1.0}},
			modelgraph.OpSpec{Kind: modelgraph.OpResidual, Name: "save_ffn", Residual: &modelgraph.ResidualOp{SaveAnchor: "ffn_in"}},
			modelgraph.OpSpec{Kind: modelgraph.OpNorm, Name: "pre_ffn_norm", Norm: preFFNNorm},
		)
		ops = append(ops, buildCompiledFFNOp(dims, cfg, opts))
		ops = append(ops,
			modelgraph.OpSpec{Kind: modelgraph.OpNorm, Name: "post_ffn_norm", Norm: postFFNNorm},
			modelgraph.OpSpec{Kind: modelgraph.OpResidual, Name: "add_ffn", Residual: &modelgraph.ResidualOp{AddFrom: "ffn_in", Scale: 1.0}},
		)
		return modelgraph.BlockSpec{Ops: ops}
	}

	ops = append(ops,
		modelgraph.OpSpec{Kind: modelgraph.OpResidual, Name: "add_attn", Residual: &modelgraph.ResidualOp{AddFrom: "attn_in", Scale: 1.0}},
		modelgraph.OpSpec{Kind: modelgraph.OpResidual, Name: "save_ffn", Residual: &modelgraph.ResidualOp{SaveAnchor: "ffn_in"}},
		modelgraph.OpSpec{Kind: modelgraph.OpNorm, Name: "post_attn_norm", Norm: postAttnNorm},
		buildCompiledFFNOp(dims, cfg, opts),
		modelgraph.OpSpec{Kind: modelgraph.OpResidual, Name: "add_ffn", Residual: &modelgraph.ResidualOp{AddFrom: "ffn_in", Scale: 1.0}},
	)
	return modelgraph.BlockSpec{Ops: ops}
}

func buildCompiledGDNBlock(dims modelgraph.Dimensions, cfg Config, opts compiledBlockOpts) modelgraph.BlockSpec {
	eps := dims.RMSEps
	ops := []modelgraph.OpSpec{
		{Kind: modelgraph.OpResidual, Name: "save_gdn", Residual: &modelgraph.ResidualOp{SaveAnchor: "gdn_in"}},
		{Kind: modelgraph.OpNorm, Name: "input_norm", Norm: &modelgraph.NormOp{Type: opts.normType, Eps: eps, WeightRole: "input_layernorm.weight", UnitOffset: opts.unitOffset}},
		{Kind: modelgraph.OpGDN, Name: "gdn", GDN: &modelgraph.GDNOp{
			QRole:          "linear_attn.q_proj.weight",
			KRole:          "linear_attn.k_proj.weight",
			VRole:          "linear_attn.v_proj.weight",
			GateRole:       "linear_attn.g_proj.weight",
			BetaRole:       "linear_attn.b_proj.weight",
			DecayRole:      "linear_attn.a_proj.weight",
			ORole:          "linear_attn.o_proj.weight",
			NormRole:       "linear_attn.norm.weight",
			ConvKernelSize: cfg.LinearConvKernelDim,
		}},
		{Kind: modelgraph.OpResidual, Name: "add_gdn", Residual: &modelgraph.ResidualOp{AddFrom: "gdn_in", Scale: 1.0}},
		{Kind: modelgraph.OpResidual, Name: "save_ffn", Residual: &modelgraph.ResidualOp{SaveAnchor: "ffn_in"}},
		{Kind: modelgraph.OpNorm, Name: "post_attn_norm", Norm: &modelgraph.NormOp{Type: opts.normType, Eps: eps, WeightRole: "post_attention_layernorm.weight", UnitOffset: opts.unitOffset}},
		buildCompiledFFNOp(dims, cfg, opts),
		{Kind: modelgraph.OpResidual, Name: "add_ffn", Residual: &modelgraph.ResidualOp{AddFrom: "ffn_in", Scale: 1.0}},
	}
	return modelgraph.BlockSpec{Ops: ops}
}

func buildCompiledFFNOp(dims modelgraph.Dimensions, cfg Config, opts compiledBlockOpts) modelgraph.OpSpec {
	if opts.withMoE {
		moe := &modelgraph.MoEOp{
			RouterRole:   "mlp.gate.weight",
			NumExperts:   dims.NumExperts,
			TopK:         dims.NumExpertsPerTok,
			GateRole:     "mlp.experts.{expert}.gate_proj.weight",
			UpRole:       "mlp.experts.{expert}.up_proj.weight",
			DownRole:     "mlp.experts.{expert}.down_proj.weight",
			Activation:   opts.activation,
			NormTopKProb: cfg.NormTopKProb,
		}
		if opts.hasShared {
			moe.SharedGateRole = "mlp.shared_expert.gate_proj.weight"
			moe.SharedUpRole = "mlp.shared_expert.up_proj.weight"
			moe.SharedDownRole = "mlp.shared_expert.down_proj.weight"
		}
		return modelgraph.OpSpec{Kind: modelgraph.OpMoE, Name: "moe", MoE: moe}
	}
	mlp := &modelgraph.DenseMLPOp{
		UpRole:     "mlp.up_proj.weight",
		DownRole:   "mlp.down_proj.weight",
		Activation: opts.activation,
	}
	if !opts.denseMLP {
		mlp.GateRole = "mlp.gate_proj.weight"
	}
	return modelgraph.OpSpec{Kind: modelgraph.OpDenseMLP, Name: "mlp", MLP: mlp}
}

func compileDenseGQAGraph(cfg Config, dims modelgraph.Dimensions, g *modelgraph.Graph) {
	g.Family = "dense_gqa"
	baseOpts := compiledBlockOpts{
		normType:   g.FinalNorm.Type,
		unitOffset: g.FinalNorm.UnitOffset,
		sandwich:   false,
		qkNorm:     cfg.QKNorm,
		hasBias:    cfg.AttentionBias,
		attnScale:  compileAttnScale(cfg),
		logitCap:   cfg.AttnSoftcap,
		withMoE:    false,
		denseMLP:   cfg.DenseMLP,
		activation: compileActivationName(cfg, !cfg.DenseMLP),
	}
	compileWindowedGQASchedule(cfg, dims, g, "dense_gqa", "dense_gqa_sliding", "dense_gqa_full", baseOpts)
}

func compileGemmaGraph(cfg Config, dims modelgraph.Dimensions, g *modelgraph.Graph) {
	g.Family = "gemma"
	sandwich := cfg.BlockTopology == SandwichNorm ||
		cfg.archFamilyHas("gemma2") || cfg.archFamilyHas("gemma3") || cfg.archFamilyHas("gemma4")
	qkNorm := cfg.QKNorm || cfg.archFamilyHas("gemma3") || cfg.archFamilyHas("gemma4")
	baseOpts := compiledBlockOpts{
		normType:   g.FinalNorm.Type,
		unitOffset: true,
		sandwich:   sandwich,
		qkNorm:     qkNorm,
		hasBias:    cfg.AttentionBias,
		attnScale:  compileAttnScale(cfg),
		logitCap:   cfg.AttnSoftcap,
		withMoE:    false,
		denseMLP:   cfg.DenseMLP,
		activation: compileActivationName(cfg, !cfg.DenseMLP),
	}
	compileWindowedGQASchedule(cfg, dims, g, "gemma_gqa", "gemma_sliding_gqa", "gemma_full_gqa", baseOpts)
}

func compileWindowedGQASchedule(cfg Config, dims modelgraph.Dimensions, g *modelgraph.Graph, uniformName, slidingName, fullName string, baseOpts compiledBlockOpts) {
	fallbackWin := dims.SlidingWindow
	if dims.NumLayers <= 0 {
		baseOpts.slidingWin = fallbackWin
		g.Blocks[uniformName] = buildCompiledGQABlock(dims, cfg, baseOpts)
		g.Schedule = modelgraph.LayerSchedule{Mode: modelgraph.ScheduleUniform, DefaultBlock: uniformName}
		g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings(uniformName, baseOpts)...)
		return
	}

	firstWin := layerSlidingWindow(cfg, 0, fallbackWin)
	uniform := true
	hasSliding := firstWin > 0
	slidingWinVal := firstWin
	for l := 1; l < dims.NumLayers; l++ {
		w := layerSlidingWindow(cfg, l, fallbackWin)
		if w != firstWin {
			uniform = false
		}
		if w > 0 {
			hasSliding = true
			if slidingWinVal == 0 {
				slidingWinVal = w
			}
		}
	}

	if uniform || !hasSliding {
		baseOpts.slidingWin = firstWin
		g.Blocks[uniformName] = buildCompiledGQABlock(dims, cfg, baseOpts)
		g.Schedule = modelgraph.LayerSchedule{Mode: modelgraph.ScheduleUniform, DefaultBlock: uniformName}
		g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings(uniformName, baseOpts)...)
		return
	}

	slidingOpts := baseOpts
	slidingOpts.slidingWin = slidingWinVal
	fullOpts := baseOpts
	fullOpts.slidingWin = 0

	g.Blocks[slidingName] = buildCompiledGQABlock(dims, cfg, slidingOpts)
	g.Blocks[fullName] = buildCompiledGQABlock(dims, cfg, fullOpts)
	g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings(slidingName, slidingOpts)...)
	g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings(fullName, fullOpts)...)

	pattern := make([]string, dims.NumLayers)
	for l := 0; l < dims.NumLayers; l++ {
		if layerSlidingWindow(cfg, l, fallbackWin) > 0 {
			pattern[l] = slidingName
		} else {
			pattern[l] = fullName
		}
	}
	g.Schedule = modelgraph.LayerSchedule{
		Mode:        modelgraph.SchedulePattern,
		LayerBlocks: pattern,
	}
}

func compileHybridOrMoEGraph(cfg Config, dims modelgraph.Dimensions, g *modelgraph.Graph) {
	hasLinear := hasLinearAttnConfig(cfg)
	hasMoE := cfg.NumExperts > 0
	hasShared := cfg.SharedIntermediateSize > 0 || cfg.NSharedExperts > 0

	baseOpts := compiledBlockOpts{
		normType:   g.FinalNorm.Type,
		unitOffset: g.FinalNorm.UnitOffset,
		sandwich:   cfg.BlockTopology == SandwichNorm,
		qkNorm:     cfg.QKNorm,
		hasBias:    cfg.AttentionBias,
		slidingWin: dims.SlidingWindow,
		attnScale:  compileAttnScale(cfg),
		logitCap:   cfg.AttnSoftcap,
		withMoE:    hasMoE,
		hasShared:  hasShared,
		denseMLP:   cfg.DenseMLP,
		activation: compileActivationName(cfg, true),
	}

	if hasLinear {
		gdnBlockName := "gdn_dense"
		gqaBlockName := "full_gqa_dense"
		g.Family = "hybrid_gdn"
		if hasMoE {
			gdnBlockName = "gdn_moe"
			gqaBlockName = "full_gqa_moe"
			g.Family = "hybrid_gdn_moe"
		}
		gqaOpts := baseOpts
		gqaOpts.slidingWin = 0
		g.Blocks[gdnBlockName] = buildCompiledGDNBlock(dims, cfg, baseOpts)
		g.Blocks[gqaBlockName] = buildCompiledGQABlock(dims, cfg, gqaOpts)
		g.TensorBindings = append(g.TensorBindings, compileGDNBlockBindings(gdnBlockName, baseOpts)...)
		g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings(gqaBlockName, gqaOpts)...)

		pattern := make([]string, dims.NumLayers)
		for l := 0; l < dims.NumLayers; l++ {
			isLinear := false
			switch {
			case len(cfg.LayerTypes) == dims.NumLayers:
				isLinear = cfg.LayerTypes[l] == "linear_attention"
			case cfg.FullAttentionInterval > 0:
				isLinear = (l+1)%cfg.FullAttentionInterval != 0 && l != dims.NumLayers-1
			default:
				isLinear = (l+1)%4 != 0 && l != dims.NumLayers-1
			}
			if isLinear {
				pattern[l] = gdnBlockName
			} else {
				pattern[l] = gqaBlockName
			}
		}
		g.Schedule = modelgraph.LayerSchedule{
			Mode:        modelgraph.SchedulePattern,
			LayerBlocks: pattern,
		}
		return
	}

	g.Family = "gqa_moe"
	if cfg.FirstKDenseReplace > 0 && cfg.FirstKDenseReplace < dims.NumLayers {
		denseOpts := baseOpts
		denseOpts.withMoE = false
		denseOpts.hasShared = false
		g.Blocks["dense_gqa"] = buildCompiledGQABlock(dims, cfg, denseOpts)
		g.Blocks["gqa_moe"] = buildCompiledGQABlock(dims, cfg, baseOpts)
		g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings("dense_gqa", denseOpts)...)
		g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings("gqa_moe", baseOpts)...)

		pattern := make([]string, dims.NumLayers)
		for l := 0; l < dims.NumLayers; l++ {
			if l < cfg.FirstKDenseReplace {
				pattern[l] = "dense_gqa"
			} else {
				pattern[l] = "gqa_moe"
			}
		}
		g.Schedule = modelgraph.LayerSchedule{
			Mode:        modelgraph.SchedulePattern,
			LayerBlocks: pattern,
		}
		return
	}

	g.Blocks["gqa_moe"] = buildCompiledGQABlock(dims, cfg, baseOpts)
	g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings("gqa_moe", baseOpts)...)
	g.Schedule = modelgraph.LayerSchedule{
		Mode:         modelgraph.ScheduleUniform,
		DefaultBlock: "gqa_moe",
	}
}

func compileRecurrentLoopGraph(cfg Config, dims modelgraph.Dimensions, g *modelgraph.Graph) {
	g.Family = "recurrent_loop"
	repeats := cfg.NumLoops
	if repeats <= 0 {
		repeats = 2
	}

	var preludeLayers, coreLayers, codaLayers []int
	if dims.NumLayers >= 3 {
		preludeLayers = []int{0}
		for l := 1; l < dims.NumLayers-1; l++ {
			coreLayers = append(coreLayers, l)
		}
		codaLayers = []int{dims.NumLayers - 1}
	} else {
		for l := 0; l < dims.NumLayers; l++ {
			coreLayers = append(coreLayers, l)
		}
	}

	opts := compiledBlockOpts{
		normType:   g.FinalNorm.Type,
		unitOffset: g.FinalNorm.UnitOffset,
		sandwich:   cfg.BlockTopology == SandwichNorm,
		qkNorm:     cfg.QKNorm,
		hasBias:    cfg.AttentionBias,
		slidingWin: dims.SlidingWindow,
		attnScale:  compileAttnScale(cfg),
		logitCap:   cfg.AttnSoftcap,
		withMoE:    cfg.NumExperts > 0,
		hasShared:  cfg.SharedIntermediateSize > 0 || cfg.NSharedExperts > 0,
		denseMLP:   cfg.DenseMLP,
		activation: compileActivationName(cfg, !cfg.DenseMLP || cfg.NumExperts > 0),
	}

	g.Blocks["loop_block"] = buildCompiledGQABlock(dims, cfg, opts)
	g.TensorBindings = append(g.TensorBindings, compileGQABlockBindings("loop_block", opts)...)
	g.Schedule = modelgraph.LayerSchedule{
		Mode: modelgraph.ScheduleLoop,
		Loop: &modelgraph.LoopSchedule{
			PreludeLayers:     preludeLayers,
			CoreLayers:        coreLayers,
			CodaLayers:        codaLayers,
			RepeatCount:       repeats,
			PreludeBlock:      "loop_block",
			CoreBlock:         "loop_block",
			CodaBlock:         "loop_block",
			LoopResidualScale: 1.0,
		},
	}
}

func compileGlobalBindings(tied, layerNorm bool) []modelgraph.TensorBinding {
	out := []modelgraph.TensorBinding{
		{Role: "embed_tokens.weight", Canonical: "model.embed_tokens.weight", Scope: "global"},
		{Role: "final_norm.weight", Canonical: "model.norm.weight", Scope: "global"},
		{Role: "lm_head.weight", Canonical: "lm_head.weight", Scope: "global", Optional: tied},
	}
	if layerNorm {
		out = append(out, modelgraph.TensorBinding{
			Role: "final_norm.bias", Canonical: "model.norm.bias", Scope: "global", Optional: true,
		})
	}
	return out
}

func compileGQABlockBindings(blockFilter string, opts compiledBlockOpts) []modelgraph.TensorBinding {
	out := []modelgraph.TensorBinding{
		{Role: "input_layernorm.weight", Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.q_proj.weight", Canonical: "model.layers.{layer}.self_attn.q_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.k_proj.weight", Canonical: "model.layers.{layer}.self_attn.k_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.v_proj.weight", Canonical: "model.layers.{layer}.self_attn.v_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "self_attn.o_proj.weight", Canonical: "model.layers.{layer}.self_attn.o_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		{Role: "post_attention_layernorm.weight", Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
	}
	if opts.normType == "layernorm" {
		out = append(out,
			modelgraph.TensorBinding{Role: "input_layernorm.bias", Canonical: "model.layers.{layer}.input_layernorm.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			modelgraph.TensorBinding{Role: "post_attention_layernorm.bias", Canonical: "model.layers.{layer}.post_attention_layernorm.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
		)
	}
	if opts.hasBias {
		out = append(out,
			modelgraph.TensorBinding{Role: "self_attn.q_proj.bias", Canonical: "model.layers.{layer}.self_attn.q_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			modelgraph.TensorBinding{Role: "self_attn.k_proj.bias", Canonical: "model.layers.{layer}.self_attn.k_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			modelgraph.TensorBinding{Role: "self_attn.v_proj.bias", Canonical: "model.layers.{layer}.self_attn.v_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			modelgraph.TensorBinding{Role: "self_attn.o_proj.bias", Canonical: "model.layers.{layer}.self_attn.o_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
		)
	}
	if opts.qkNorm {
		out = append(out,
			modelgraph.TensorBinding{Role: "self_attn.q_norm.weight", Canonical: "model.layers.{layer}.self_attn.q_norm.weight", Scope: "layer", BlockFilter: blockFilter},
			modelgraph.TensorBinding{Role: "self_attn.k_norm.weight", Canonical: "model.layers.{layer}.self_attn.k_norm.weight", Scope: "layer", BlockFilter: blockFilter},
		)
	}
	if opts.sandwich {
		out = append(out,
			modelgraph.TensorBinding{Role: "pre_feedforward_layernorm.weight", Canonical: "model.layers.{layer}.pre_feedforward_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
			modelgraph.TensorBinding{Role: "post_feedforward_layernorm.weight", Canonical: "model.layers.{layer}.post_feedforward_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
		)
		if opts.normType == "layernorm" {
			out = append(out,
				modelgraph.TensorBinding{Role: "pre_feedforward_layernorm.bias", Canonical: "model.layers.{layer}.pre_feedforward_layernorm.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
				modelgraph.TensorBinding{Role: "post_feedforward_layernorm.bias", Canonical: "model.layers.{layer}.post_feedforward_layernorm.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			)
		}
	}
	out = append(out, compileFFNBindings(blockFilter, opts)...)
	return out
}

func compileGDNBlockBindings(blockFilter string, opts compiledBlockOpts) []modelgraph.TensorBinding {
	out := []modelgraph.TensorBinding{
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
	out = append(out, compileFFNBindings(blockFilter, opts)...)
	return out
}

func compileFFNBindings(blockFilter string, opts compiledBlockOpts) []modelgraph.TensorBinding {
	if opts.withMoE {
		out := []modelgraph.TensorBinding{
			{
				Role:        "mlp.gate.weight",
				Canonical:   "model.layers.{layer}.mlp.gate.weight",
				Aliases:     []string{"model.layers.{layer}.block_sparse_moe.gate.weight"},
				Scope:       "layer",
				BlockFilter: blockFilter,
			},
			{
				Role:        "mlp.experts.{expert}.gate_proj.weight",
				Canonical:   "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight",
				Aliases:     []string{"model.layers.{layer}.block_sparse_moe.experts.{expert}.w1.weight"},
				Scope:       "expert",
				BlockFilter: blockFilter,
			},
			{
				Role:        "mlp.experts.{expert}.up_proj.weight",
				Canonical:   "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight",
				Aliases:     []string{"model.layers.{layer}.block_sparse_moe.experts.{expert}.w3.weight"},
				Scope:       "expert",
				BlockFilter: blockFilter,
			},
			{
				Role:        "mlp.experts.{expert}.down_proj.weight",
				Canonical:   "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight",
				Aliases:     []string{"model.layers.{layer}.block_sparse_moe.experts.{expert}.w2.weight"},
				Scope:       "expert",
				BlockFilter: blockFilter,
			},
		}
		if opts.hasShared {
			out = append(out,
				modelgraph.TensorBinding{Role: "mlp.shared_expert.gate_proj.weight", Canonical: "model.layers.{layer}.mlp.shared_expert.gate_proj.weight", Scope: "layer", BlockFilter: blockFilter, Optional: true},
				modelgraph.TensorBinding{Role: "mlp.shared_expert.up_proj.weight", Canonical: "model.layers.{layer}.mlp.shared_expert.up_proj.weight", Scope: "layer", BlockFilter: blockFilter, Optional: true},
				modelgraph.TensorBinding{Role: "mlp.shared_expert.down_proj.weight", Canonical: "model.layers.{layer}.mlp.shared_expert.down_proj.weight", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			)
		}
		return out
	}
	var out []modelgraph.TensorBinding
	if !opts.denseMLP {
		out = append(out, modelgraph.TensorBinding{
			Role: "mlp.gate_proj.weight", Canonical: "model.layers.{layer}.mlp.gate_proj.weight", Scope: "layer", BlockFilter: blockFilter,
		})
	}
	out = append(out,
		modelgraph.TensorBinding{Role: "mlp.up_proj.weight", Canonical: "model.layers.{layer}.mlp.up_proj.weight", Scope: "layer", BlockFilter: blockFilter},
		modelgraph.TensorBinding{Role: "mlp.down_proj.weight", Canonical: "model.layers.{layer}.mlp.down_proj.weight", Scope: "layer", BlockFilter: blockFilter},
	)
	return out
}
