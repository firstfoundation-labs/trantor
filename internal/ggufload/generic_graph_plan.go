package ggufload

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"firstfoundation.si/trantor/internal/model/modelgraph"
)

// GraphWeightPlanOptions configures how GraphWeightPlanSpec derives a
// GenericWeightPlanSpec from an expanded modelgraph.Graph.
type GraphWeightPlanOptions struct {
	// Family overrides g.Family when non-empty.
	Family string
	// Arch overrides the architecture key used for GGUF metadata (including
	// "<arch>.loop.start" and "<arch>.loop.end") and arch-specific tensor
	// naming. Defaults to Family when empty.
	Arch string
	// IncludeLoopControllers emits the 13 core-scoped loop controller rules
	// (4-row loop_msg_query + 12 loop_{q,k,v,ffn}_ctrl_{down,gain,forget}
	// weights) with LoopScoped=true so CompileGenericWeightPlan enforces the
	// file's [loop.start, loop.end) core range. Requires ScheduleLoop.
	IncludeLoopControllers bool
	// AllowBatchedMoEExperts emits exact 3D batched GGUF expert slab rules
	// (ffn_gate_up_exps / ffn_gate_exps / ffn_up_exps / ffn_down_exps +
	// companion .scale rules) instead of expanding per-expert 2D rules for
	// OpMoE blocks.
	AllowBatchedMoEExperts bool
	// ExtraRules appends optional caller-provided rules after graph-derived rules.
	ExtraRules []GenericTensorRule
}

// GraphWeightPlanSpec derives a deterministic, wildcard-free
// GenericWeightPlanSpec directly from g's validated ops, tensor bindings, and
// expanded modelgraph.ScheduledSteps.
func GraphWeightPlanSpec(g *modelgraph.Graph, opts ...GraphWeightPlanOptions) (GenericWeightPlanSpec, error) {
	if err := modelgraph.Validate(g); err != nil {
		return GenericWeightPlanSpec{}, fmt.Errorf("gguf graph plan: invalid modelgraph: %w", err)
	}
	var opt GraphWeightPlanOptions
	if len(opts) > 0 {
		opt = opts[0]
	}

	family := strings.TrimSpace(opt.Family)
	if family == "" {
		family = strings.TrimSpace(g.Family)
	}
	if family == "" {
		family = strings.TrimSpace(g.ID)
	}
	arch := strings.TrimSpace(opt.Arch)
	if arch == "" {
		arch = family
	}

	hasLoop := g.Schedule.Mode == modelgraph.ScheduleLoop
	if opt.IncludeLoopControllers && !hasLoop {
		return GenericWeightPlanSpec{}, fmt.Errorf("gguf graph plan: IncludeLoopControllers requires schedule mode %q, got %q", modelgraph.ScheduleLoop, g.Schedule.Mode)
	}

	steps, err := modelgraph.ExpandLayerSchedule(g)
	if err != nil {
		return GenericWeightPlanSpec{}, fmt.Errorf("gguf graph plan: expand layer schedule: %w", err)
	}

	b := &graphPlanBuilder{
		graph:         g,
		arch:          arch,
		opt:           opt,
		globalSeen:    make(map[string]int),
		layerAccIndex: make(map[layerRuleKey]int),
	}

	b.collectGlobalRules()
	b.collectScheduledLayerRules(steps)

	rules := b.buildRules()
	if opt.IncludeLoopControllers {
		rules = append(rules, graphLoopControllerRules()...)
	}
	if len(opt.ExtraRules) > 0 {
		rules = append(rules, opt.ExtraRules...)
	}

	return GenericWeightPlanSpec{
		Family:          family,
		Arch:            arch,
		NumLayers:       g.Dimensions.NumLayers,
		HasLoop:         hasLoop,
		RejectUnmatched: true,
		Rules:           rules,
	}, nil
}

type layerRuleKey struct {
	pattern  string
	role     GenericTensorRole
	minRank  int
	maxRank  int
	rows     uint64
	required bool
	dtypeKey string
}

type layerRuleAcc struct {
	baseName string
	key      layerRuleKey
	dtypes   []TensorType
	layers   map[int]struct{}
}

type graphPlanBuilder struct {
	graph         *modelgraph.Graph
	arch          string
	opt           GraphWeightPlanOptions
	globalRules   []GenericTensorRule
	globalSeen    map[string]int
	layerAccs     []*layerRuleAcc
	layerAccIndex map[layerRuleKey]int
}

func (b *graphPlanBuilder) collectGlobalRules() {
	g := b.graph

	b.addGlobalRole(g.Embedding.WeightRole, RoleEmbedding, 2, 2, genericDenseWeightDTypes, true)
	b.addGlobalRole(g.FinalNorm.WeightRole, RoleNorm, 1, 1, genericNormDTypes, true)
	if g.FinalNorm.BiasRole != "" {
		b.addGlobalRole(g.FinalNorm.BiasRole, RoleNorm, 1, 1, genericNormDTypes, true)
	}
	if g.LMHead.WeightRole != "" {
		b.addGlobalRole(g.LMHead.WeightRole, RoleOutput, 2, 2, genericDenseWeightDTypes, !g.LMHead.TiedEmbeddings)
	}

	for _, tb := range g.TensorBindings {
		if tb.Scope != "global" {
			continue
		}
		pat := b.bindingToGGUFPattern(tb)
		if _, exists := b.globalSeen[pat]; exists {
			continue
		}
		role, minR, maxR, dtypes := inferRoleAndConstraints(tb.Role, pat)
		b.addGlobalPattern(ruleNameFromPattern(pat), pat, role, minR, maxR, dtypes, !tb.Optional)
	}
}

func (b *graphPlanBuilder) addGlobalRole(roleName string, role GenericTensorRole, minRank, maxRank int, dtypes []TensorType, defaultRequired bool) {
	roleName = strings.TrimSpace(roleName)
	if roleName == "" {
		return
	}
	tb, found := b.findBinding(roleName, "")
	pat := ""
	required := defaultRequired
	if found {
		pat = b.bindingToGGUFPattern(tb)
		if tb.Optional {
			required = false
		}
	} else {
		pat = b.canonicalToGGUFPattern(roleName)
	}
	b.addGlobalPattern(ruleNameFromPattern(pat), pat, role, minRank, maxRank, dtypes, required)
}

func (b *graphPlanBuilder) addGlobalPattern(name, pattern string, role GenericTensorRole, minRank, maxRank int, dtypes []TensorType, required bool) {
	if pattern == "" {
		return
	}
	if idx, exists := b.globalSeen[pattern]; exists {
		if required {
			b.globalRules[idx].Required = true
		}
		return
	}
	b.globalSeen[pattern] = len(b.globalRules)
	b.globalRules = append(b.globalRules, GenericTensorRule{
		Name:          name,
		Role:          role,
		Pattern:       pattern,
		MinRank:       minRank,
		MaxRank:       maxRank,
		AllowedDTypes: dtypes,
		Required:      required,
	})
}

func (b *graphPlanBuilder) collectScheduledLayerRules(steps []modelgraph.ScheduledStep) {
	type layerBlockPair struct {
		layer int
		block string
	}
	seenPair := make(map[layerBlockPair]struct{}, len(steps))
	for _, st := range steps {
		pair := layerBlockPair{layer: st.LayerIndex, block: st.BlockName}
		if _, dup := seenPair[pair]; dup {
			continue
		}
		seenPair[pair] = struct{}{}

		blk, ok := b.graph.Blocks[st.BlockName]
		if !ok {
			continue
		}
		b.collectBlockOps(st.LayerIndex, st.BlockName, blk)
		b.collectExtraBlockBindings(st.LayerIndex, st.BlockName)
	}
}

func (b *graphPlanBuilder) collectBlockOps(layer int, blockName string, blk modelgraph.BlockSpec) {
	for _, op := range blk.Ops {
		switch op.Kind {
		case modelgraph.OpNorm:
			if op.Norm == nil {
				continue
			}
			b.addLayerRole(layer, blockName, op.Norm.WeightRole, RoleNorm, 1, 1, genericNormDTypes, true)
			if op.Norm.BiasRole != "" {
				b.addLayerRole(layer, blockName, op.Norm.BiasRole, RoleNorm, 1, 1, genericNormDTypes, true)
			}

		case modelgraph.OpQKVProj:
			if op.QKV == nil {
				continue
			}
			if op.QKV.FusedQKVRole != "" {
				b.addLayerRole(layer, blockName, op.QKV.FusedQKVRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
				if op.QKV.HasBias {
					b.addOptionalBiasRole(layer, blockName, op.QKV.FusedQKVRole, RoleAttention)
				}
			} else {
				b.addLayerRole(layer, blockName, op.QKV.QRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
				b.addLayerRole(layer, blockName, op.QKV.KRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
				b.addLayerRole(layer, blockName, op.QKV.VRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
				if op.QKV.HasBias {
					b.addOptionalBiasRole(layer, blockName, op.QKV.QRole, RoleAttention)
					b.addOptionalBiasRole(layer, blockName, op.QKV.KRole, RoleAttention)
					b.addOptionalBiasRole(layer, blockName, op.QKV.VRole, RoleAttention)
				}
			}
			b.addLayerRole(layer, blockName, op.QKV.ORole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			if op.QKV.HasBias {
				b.addOptionalBiasRole(layer, blockName, op.QKV.ORole, RoleAttention)
			}
			if op.QKV.QKNorm {
				qNorm := op.QKV.QNormRole
				if qNorm == "" {
					qNorm = "self_attn.q_norm.weight"
				}
				kNorm := op.QKV.KNormRole
				if kNorm == "" {
					kNorm = "self_attn.k_norm.weight"
				}
				b.addLayerRole(layer, blockName, qNorm, RoleNorm, 1, 1, genericNormDTypes, true)
				b.addLayerRole(layer, blockName, kNorm, RoleNorm, 1, 1, genericNormDTypes, true)
			}

		case modelgraph.OpGDN:
			if op.GDN == nil {
				continue
			}
			b.addLayerRole(layer, blockName, op.GDN.QRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			b.addLayerRole(layer, blockName, op.GDN.KRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			b.addLayerRole(layer, blockName, op.GDN.VRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			b.addLayerRole(layer, blockName, op.GDN.GateRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			b.addLayerRole(layer, blockName, op.GDN.BetaRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			b.addLayerRole(layer, blockName, op.GDN.DecayRole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			b.addLayerRole(layer, blockName, op.GDN.ORole, RoleAttention, 2, 2, genericDenseWeightDTypes, true)
			if op.GDN.NormRole != "" {
				b.addLayerRole(layer, blockName, op.GDN.NormRole, RoleNorm, 1, 1, genericNormDTypes, true)
			}

		case modelgraph.OpDenseMLP:
			if op.MLP == nil {
				continue
			}
			if op.MLP.GateRole != "" {
				b.addLayerRole(layer, blockName, op.MLP.GateRole, RoleDenseFFN, 2, 2, genericDenseWeightDTypes, true)
			}
			b.addLayerRole(layer, blockName, op.MLP.UpRole, RoleDenseFFN, 2, 2, genericDenseWeightDTypes, true)
			b.addLayerRole(layer, blockName, op.MLP.DownRole, RoleDenseFFN, 2, 2, genericDenseWeightDTypes, true)

		case modelgraph.OpMoE:
			if op.MoE == nil {
				continue
			}
			b.addLayerRole(layer, blockName, op.MoE.RouterRole, RoleRouter, 2, 2, genericDenseWeightDTypes, true)
			if b.opt.AllowBatchedMoEExperts {
				b.addBatchedMoERules(layer)
			} else {
				b.addPerExpertMoERules(layer, blockName, op.MoE)
			}
			sharedRequired := b.graph.Dimensions.SharedExpertIntermediateSize > 0
			if op.MoE.SharedGateRole != "" {
				b.addLayerRole(layer, blockName, op.MoE.SharedGateRole, RoleDenseFFN, 2, 2, genericDenseWeightDTypes, sharedRequired)
			}
			if op.MoE.SharedUpRole != "" {
				b.addLayerRole(layer, blockName, op.MoE.SharedUpRole, RoleDenseFFN, 2, 2, genericDenseWeightDTypes, sharedRequired)
			}
			if op.MoE.SharedDownRole != "" {
				b.addLayerRole(layer, blockName, op.MoE.SharedDownRole, RoleDenseFFN, 2, 2, genericDenseWeightDTypes, sharedRequired)
			}
		}
	}
}

func (b *graphPlanBuilder) addBatchedMoERules(layer int) {
	b.addLayerPattern(layer, "ffn_gate_up_exps", "blk.{layer}.ffn_gate_up_exps.weight", RoleMoEExpert, 3, 3, 0, genericMoEExpertDTypes, false)
	b.addLayerPattern(layer, "ffn_gate_exps", "blk.{layer}.ffn_gate_exps.weight", RoleMoEExpert, 3, 3, 0, genericMoEExpertDTypes, false)
	b.addLayerPattern(layer, "ffn_up_exps", "blk.{layer}.ffn_up_exps.weight", RoleMoEExpert, 3, 3, 0, genericMoEExpertDTypes, false)
	b.addLayerPattern(layer, "ffn_down_exps", "blk.{layer}.ffn_down_exps.weight", RoleMoEExpert, 3, 3, 0, genericMoEExpertDTypes, true)
	for _, stem := range []string{"ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"} {
		b.addLayerPattern(layer, stem+"_scale", "blk.{layer}."+stem+".scale", RoleNVFP4Scale, 1, 1, 0, []TensorType{TensorF32}, false)
	}
}

func (b *graphPlanBuilder) addPerExpertMoERules(layer int, blockName string, moe *modelgraph.MoEOp) {
	for _, roleName := range []string{moe.GateRole, moe.UpRole, moe.DownRole} {
		if strings.TrimSpace(roleName) == "" {
			continue
		}
		tb, found := b.findBinding(roleName, blockName)
		tmpl := ""
		required := true
		if found {
			tmpl = b.bindingToGGUFPattern(tb)
			if tb.Optional {
				required = false
			}
		} else {
			tmpl = b.canonicalToGGUFPattern("model.layers.{layer}." + roleName)
		}
		if !strings.Contains(tmpl, "{expert}") {
			b.addLayerPattern(layer, ruleNameFromPattern(tmpl), tmpl, RoleMoEExpert, 2, 2, 0, genericMoEExpertDTypes, required)
			continue
		}
		for e := 0; e < moe.NumExperts; e++ {
			pat := strings.ReplaceAll(tmpl, "{expert}", strconv.Itoa(e))
			b.addLayerPattern(layer, ruleNameFromPattern(pat), pat, RoleMoEExpert, 2, 2, 0, genericMoEExpertDTypes, required)
		}
	}
}

func (b *graphPlanBuilder) collectExtraBlockBindings(layer int, blockName string) {
	for _, tb := range b.graph.TensorBindings {
		if tb.Scope != "layer" {
			continue
		}
		if tb.BlockFilter != "" && tb.BlockFilter != blockName {
			continue
		}
		pat := b.bindingToGGUFPattern(tb)
		if b.hasLayerPattern(layer, pat) {
			continue
		}
		role, minR, maxR, dtypes := inferRoleAndConstraints(tb.Role, pat)
		b.addLayerPattern(layer, ruleNameFromPattern(pat), pat, role, minR, maxR, 0, dtypes, !tb.Optional)
	}
}

func (b *graphPlanBuilder) addOptionalBiasRole(layer int, blockName, weightRole string, role GenericTensorRole) {
	if !strings.HasSuffix(weightRole, ".weight") {
		return
	}
	biasRole := strings.TrimSuffix(weightRole, ".weight") + ".bias"
	tb, found := b.findBinding(biasRole, blockName)
	required := false
	pat := ""
	if found {
		pat = b.bindingToGGUFPattern(tb)
		required = !tb.Optional
	} else {
		pat = b.canonicalToGGUFPattern("model.layers.{layer}." + biasRole)
	}
	b.addLayerPattern(layer, ruleNameFromPattern(pat), pat, role, 1, 1, 0, genericNormDTypes, required)
}

func (b *graphPlanBuilder) addLayerRole(layer int, blockName, roleName string, role GenericTensorRole, minRank, maxRank int, dtypes []TensorType, defaultRequired bool) {
	roleName = strings.TrimSpace(roleName)
	if roleName == "" {
		return
	}
	tb, found := b.findBinding(roleName, blockName)
	pat := ""
	required := defaultRequired
	if found {
		pat = b.bindingToGGUFPattern(tb)
		if tb.Optional {
			required = false
		}
	} else {
		pat = b.canonicalToGGUFPattern("model.layers.{layer}." + roleName)
	}
	b.addLayerPattern(layer, ruleNameFromPattern(pat), pat, role, minRank, maxRank, 0, dtypes, required)
}

func (b *graphPlanBuilder) hasLayerPattern(layer int, pattern string) bool {
	for _, acc := range b.layerAccs {
		if acc.key.pattern != pattern {
			continue
		}
		if _, ok := acc.layers[layer]; ok {
			return true
		}
	}
	return false
}

func (b *graphPlanBuilder) addLayerPattern(layer int, baseName, pattern string, role GenericTensorRole, minRank, maxRank int, rows uint64, dtypes []TensorType, required bool) {
	if pattern == "" {
		return
	}
	key := layerRuleKey{
		pattern:  pattern,
		role:     role,
		minRank:  minRank,
		maxRank:  maxRank,
		rows:     rows,
		required: required,
		dtypeKey: formatAllowedDTypes(dtypes),
	}
	idx, exists := b.layerAccIndex[key]
	if !exists {
		idx = len(b.layerAccs)
		b.layerAccIndex[key] = idx
		b.layerAccs = append(b.layerAccs, &layerRuleAcc{
			baseName: baseName,
			key:      key,
			dtypes:   dtypes,
			layers:   make(map[int]struct{}),
		})
	}
	b.layerAccs[idx].layers[layer] = struct{}{}
}

func (b *graphPlanBuilder) buildRules() []GenericTensorRule {
	out := make([]GenericTensorRule, 0, len(b.globalRules)+len(b.layerAccs))
	out = append(out, b.globalRules...)

	for _, acc := range b.layerAccs {
		layers := make([]int, 0, len(acc.layers))
		for l := range acc.layers {
			layers = append(layers, l)
		}
		sort.Ints(layers)

		if strings.HasPrefix(acc.key.pattern, "blk.") {
			runs := contiguousLayerRuns(layers)
			for _, run := range runs {
				name := acc.baseName
				if len(runs) > 1 {
					name = fmt.Sprintf("%s_L%d_%d", acc.baseName, run[0], run[1]-1)
				}
				out = append(out, GenericTensorRule{
					Name:          name,
					Role:          acc.key.role,
					Pattern:       acc.key.pattern,
					LayerScoped:   true,
					LayerStart:    run[0],
					LayerEnd:      run[1],
					Rows:          acc.key.rows,
					MinRank:       acc.key.minRank,
					MaxRank:       acc.key.maxRank,
					AllowedDTypes: acc.dtypes,
					Required:      acc.key.required,
				})
			}
			continue
		}

		// Non-blk.* patterns cannot rely on parseTensorLayer; expand exact
		// per-layer rules so CompileGenericWeightPlan matches them without wildcards.
		for _, l := range layers {
			expanded := strings.ReplaceAll(acc.key.pattern, "{layer}", strconv.Itoa(l))
			out = append(out, GenericTensorRule{
				Name:          fmt.Sprintf("%s_L%d", acc.baseName, l),
				Role:          acc.key.role,
				Pattern:       expanded,
				LayerScoped:   false,
				Rows:          acc.key.rows,
				MinRank:       acc.key.minRank,
				MaxRank:       acc.key.maxRank,
				AllowedDTypes: acc.dtypes,
				Required:      acc.key.required,
			})
		}
	}
	return out
}

func (b *graphPlanBuilder) findBinding(role, blockName string) (modelgraph.TensorBinding, bool) {
	var matched *modelgraph.TensorBinding
	for i := range b.graph.TensorBindings {
		tb := &b.graph.TensorBindings[i]
		if tb.Role != role {
			continue
		}
		if tb.BlockFilter != "" && tb.BlockFilter != blockName {
			continue
		}
		if matched == nil || (tb.BlockFilter == blockName && matched.BlockFilter == "") {
			matched = tb
		}
	}
	if matched == nil {
		return modelgraph.TensorBinding{}, false
	}
	return *matched, true
}

func (b *graphPlanBuilder) bindingToGGUFPattern(tb modelgraph.TensorBinding) string {
	if isGGUFNativePattern(tb.Canonical) {
		return tb.Canonical
	}
	for _, alias := range tb.Aliases {
		if isGGUFNativePattern(alias) {
			return alias
		}
	}
	return b.canonicalToGGUFPattern(tb.Canonical)
}

func (b *graphPlanBuilder) canonicalToGGUFPattern(canonical string) string {
	c := strings.TrimSpace(canonical)
	if c == "" || isGGUFNativePattern(c) {
		return c
	}
	switch c {
	case "model.embed_tokens.weight", "embed_tokens.weight":
		return "token_embd.weight"
	case "model.norm.weight", "final_norm.weight":
		return "output_norm.weight"
	case "lm_head.weight":
		return "output.weight"
	case "model.rope_freqs.weight":
		return "rope_freqs.weight"
	}
	const layerPrefix = "model.layers.{layer}."
	if !strings.HasPrefix(c, layerPrefix) {
		return c
	}
	suffix := strings.TrimPrefix(c, layerPrefix)
	if ggufSuffix, ok := canonicalLayerSuffixToGGUF(suffix, b.arch); ok {
		return "blk.{layer}." + ggufSuffix
	}
	return c
}

func isGGUFNativePattern(name string) bool {
	if strings.HasPrefix(name, "blk.") {
		return true
	}
	switch name {
	case "token_embd.weight", "token_embd_norm.weight",
		"output_norm.weight", "output_res_query.weight",
		"output.weight", "rope_freqs.weight":
		return true
	}
	return false
}

func canonicalLayerSuffixToGGUF(suffix, arch string) (string, bool) {
	if suffix == "post_attention_layernorm.weight" {
		if archIsGemma(arch) {
			return "post_attention_norm.weight", true
		}
		return "ffn_norm.weight", true
	}
	if suffix == "pre_feedforward_layernorm.weight" {
		return "ffn_norm.weight", true
	}
	gguf, ok := map[string]string{
		"input_layernorm.weight":                "attn_norm.weight",
		"post_feedforward_layernorm.weight":     "post_ffw_norm.weight",
		"layer_output_scale.weight":             "layer_output_scale.weight",
		"self_attn.q_proj.weight":               "attn_q.weight",
		"self_attn.k_proj.weight":               "attn_k.weight",
		"self_attn.v_proj.weight":               "attn_v.weight",
		"self_attn.qkv_proj.weight":             "attn_qkv.weight",
		"self_attn.q_gate_proj.weight":          "attn_gate.weight",
		"self_attn.o_proj.weight":               "attn_output.weight",
		"self_attn.q_proj.bias":                 "attn_q.bias",
		"self_attn.k_proj.bias":                 "attn_k.bias",
		"self_attn.v_proj.bias":                 "attn_v.bias",
		"self_attn.o_proj.bias":                 "attn_output.bias",
		"self_attn.q_norm.weight":               "attn_q_norm.weight",
		"self_attn.k_norm.weight":               "attn_k_norm.weight",
		"mlp.gate_proj.weight":                  "ffn_gate.weight",
		"mlp.up_proj.weight":                    "ffn_up.weight",
		"mlp.down_proj.weight":                  "ffn_down.weight",
		"mlp.gate.weight":                       "ffn_gate_inp.weight",
		"mlp.shared_expert.gate_proj.weight":    "ffn_gate_shexp.weight",
		"mlp.shared_expert.up_proj.weight":      "ffn_up_shexp.weight",
		"mlp.shared_expert.down_proj.weight":    "ffn_down_shexp.weight",
		"mlp.experts.{expert}.gate_proj.weight": "ffn_gate_exp.{expert}.weight",
		"mlp.experts.{expert}.up_proj.weight":   "ffn_up_exp.{expert}.weight",
		"mlp.experts.{expert}.down_proj.weight": "ffn_down_exp.{expert}.weight",
		"linear_attn.q_proj.weight":             "linear_attn_q.weight",
		"linear_attn.k_proj.weight":             "linear_attn_k.weight",
		"linear_attn.v_proj.weight":             "linear_attn_v.weight",
		"linear_attn.g_proj.weight":             "linear_attn_g.weight",
		"linear_attn.b_proj.weight":             "ssm_beta.weight",
		"linear_attn.a_proj.weight":             "ssm_alpha.weight",
		"linear_attn.o_proj.weight":             "ssm_out.weight",
		"linear_attn.in_proj_a.weight":          "ssm_alpha.weight",
		"linear_attn.in_proj_b.weight":          "ssm_beta.weight",
		"linear_attn.out_proj.weight":           "ssm_out.weight",
		"linear_attn.norm.weight":               "ssm_norm.weight",
		"linear_attn.A_log":                     "ssm_a",
		"linear_attn.conv1d.weight":             "ssm_conv1d.weight",
		"linear_attn.dt_bias":                   "ssm_dt.bias",
	}[suffix]
	return gguf, ok
}

func graphLoopControllerRules() []GenericTensorRule {
	rules := make([]GenericTensorRule, 0, 13)
	rules = append(rules, GenericTensorRule{
		Name:          "loop_msg_query",
		Role:          RoleLoopControl,
		Pattern:       "blk.{layer}.loop_msg_query.weight",
		LayerScoped:   true,
		LoopScoped:    true,
		Rows:          4,
		MinRank:       2,
		MaxRank:       2,
		AllowedDTypes: genericNormDTypes,
		Required:      true,
	})
	for _, op := range []string{"q", "k", "v", "ffn"} {
		for _, slot := range []string{"down", "gain", "forget"} {
			name := "loop_" + op + "_ctrl_" + slot
			rules = append(rules, GenericTensorRule{
				Name:          name,
				Role:          RoleLoopControl,
				Pattern:       "blk.{layer}." + name + ".weight",
				LayerScoped:   true,
				LoopScoped:    true,
				MinRank:       2,
				MaxRank:       2,
				AllowedDTypes: genericDenseWeightDTypes,
				Required:      true,
			})
		}
	}
	return rules
}

func contiguousLayerRuns(sortedLayers []int) [][2]int {
	if len(sortedLayers) == 0 {
		return nil
	}
	var runs [][2]int
	start := sortedLayers[0]
	prev := sortedLayers[0]
	for _, l := range sortedLayers[1:] {
		if l == prev+1 {
			prev = l
			continue
		}
		runs = append(runs, [2]int{start, prev + 1})
		start = l
		prev = l
	}
	runs = append(runs, [2]int{start, prev + 1})
	return runs
}

func ruleNameFromPattern(pattern string) string {
	s := strings.TrimPrefix(pattern, "blk.{layer}.")
	s = strings.TrimPrefix(s, "model.layers.{layer}.")
	s = strings.TrimSuffix(s, ".weight")
	s = strings.ReplaceAll(s, ".", "_")
	if s == "" {
		return "tensor"
	}
	return s
}

func inferRoleAndConstraints(roleName, pattern string) (GenericTensorRole, int, int, []TensorType) {
	lower := strings.ToLower(roleName + " " + pattern)
	switch {
	case strings.Contains(lower, "embed"):
		return RoleEmbedding, 2, 2, genericDenseWeightDTypes
	case strings.Contains(lower, "lm_head") || pattern == "output.weight":
		return RoleOutput, 2, 2, genericDenseWeightDTypes
	case strings.Contains(lower, "norm") || strings.HasSuffix(pattern, ".bias"):
		return RoleNorm, 1, 1, genericNormDTypes
	case strings.Contains(lower, "rope_freqs"):
		return RoleAuxiliary, 1, 1, genericNormDTypes
	case strings.Contains(lower, "attn") || strings.Contains(lower, "ssm_"):
		return RoleAttention, 2, 2, genericDenseWeightDTypes
	case strings.Contains(lower, "router") || strings.Contains(lower, "gate_inp"):
		return RoleRouter, 2, 2, genericDenseWeightDTypes
	case strings.Contains(lower, "expert") || strings.Contains(lower, "_exps"):
		return RoleMoEExpert, 2, 3, genericMoEExpertDTypes
	case strings.Contains(lower, "mlp") || strings.Contains(lower, "ffn"):
		return RoleDenseFFN, 2, 2, genericDenseWeightDTypes
	default:
		return RoleAuxiliary, 1, 2, genericDenseWeightDTypes
	}
}
