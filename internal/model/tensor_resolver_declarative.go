package model

import (
	"fmt"
	"strings"

	"firstfoundation.si/trantor/internal/model/modelgraph"
)

// DeclarativeTensorRule describes a single tensor binding template in a
// family's declarative resolver rule set.
type DeclarativeTensorRule struct {
	Canonical         string
	Aliases           []string
	Scope             string // "global", "layer", or "expert"
	Optional          bool
	RequireConfigFlag string // when set (e.g. "qk_norm"), rule is only emitted if cfg enables it
	OptionalUnless    string // when set (e.g. "qk_norm"), rule is optional unless cfg enables it
}

// DeclarativeFamilyRule binds a model architecture family to its declarative
// tensor rules without per-family Go switch functions.
type DeclarativeFamilyRule struct {
	Family         string
	MatchSubstring string // matched against cfg.archFamilyKey(); "" is default fallback
	RequireV4      bool   // additionally requires isDeepSeekV4(cfg)
	Rules          []DeclarativeTensorRule
}

var (
	declBaseGlobals = []DeclarativeTensorRule{
		{Canonical: "model.embed_tokens.weight", Scope: "global"},
		{Canonical: "model.norm.weight", Scope: "global"},
		{Canonical: "model.norm.bias", Scope: "global", Optional: true},
		{Canonical: "lm_head.weight", Scope: "global", Optional: true},
	}

	declStdAttn = []DeclarativeTensorRule{
		{Canonical: "model.layers.{layer}.self_attn.q_proj.weight", Scope: "layer"},
		{Canonical: "model.layers.{layer}.self_attn.q_proj.bias", Scope: "layer", Optional: true},
		{Canonical: "model.layers.{layer}.self_attn.k_proj.weight", Scope: "layer"},
		{Canonical: "model.layers.{layer}.self_attn.k_proj.bias", Scope: "layer", Optional: true},
		{Canonical: "model.layers.{layer}.self_attn.v_proj.weight", Scope: "layer"},
		{Canonical: "model.layers.{layer}.self_attn.v_proj.bias", Scope: "layer", Optional: true},
		{Canonical: "model.layers.{layer}.self_attn.o_proj.weight", Scope: "layer"},
		{Canonical: "model.layers.{layer}.self_attn.o_proj.bias", Scope: "layer", Optional: true},
	}

	declSwigluMLP = []DeclarativeTensorRule{
		{Canonical: "model.layers.{layer}.mlp.gate_proj.weight", Scope: "layer"},
		{Canonical: "model.layers.{layer}.mlp.up_proj.weight", Scope: "layer"},
		{Canonical: "model.layers.{layer}.mlp.down_proj.weight", Scope: "layer"},
	}

	declIdentityLayer = concatRules(
		[]DeclarativeTensorRule{
			{Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer"},
			{Canonical: "model.layers.{layer}.input_layernorm.bias", Scope: "layer", Optional: true},
		},
		declStdAttn,
		[]DeclarativeTensorRule{
			{Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer"},
			{Canonical: "model.layers.{layer}.post_attention_layernorm.bias", Scope: "layer", Optional: true},
		},
		declSwigluMLP,
	)
)

func concatRules(groups ...[]DeclarativeTensorRule) []DeclarativeTensorRule {
	var total int
	for _, g := range groups {
		total += len(g)
	}
	out := make([]DeclarativeTensorRule, 0, total)
	for _, g := range groups {
		out = append(out, g...)
	}
	return out
}

// DeclarativeFamilyRules is the ordered data-driven table covering all model
// families supported by the legacy resolver.
var DeclarativeFamilyRules = []DeclarativeFamilyRule{
	{
		Family:         "gptneox",
		MatchSubstring: "gptneox",
		Rules: []DeclarativeTensorRule{
			{Canonical: "model.embed_tokens.weight", Aliases: []string{"gpt_neox.embed_in.weight"}, Scope: "global"},
			{Canonical: "model.norm.weight", Aliases: []string{"gpt_neox.final_layer_norm.weight"}, Scope: "global"},
			{Canonical: "model.norm.bias", Aliases: []string{"gpt_neox.final_layer_norm.bias"}, Scope: "global", Optional: true},
			{Canonical: "lm_head.weight", Aliases: []string{"embed_out.weight"}, Scope: "global", Optional: true},
			{Canonical: "model.layers.{layer}.input_layernorm.weight", Aliases: []string{"gpt_neox.layers.{layer}.input_layernorm.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.input_layernorm.bias", Aliases: []string{"gpt_neox.layers.{layer}.input_layernorm.bias"}, Scope: "layer", Optional: true},
			{Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Aliases: []string{"gpt_neox.layers.{layer}.post_attention_layernorm.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.post_attention_layernorm.bias", Aliases: []string{"gpt_neox.layers.{layer}.post_attention_layernorm.bias"}, Scope: "layer", Optional: true},
			{Canonical: "model.layers.{layer}.self_attn.q_proj.weight", Aliases: []string{"gpt_neox.layers.{layer}.attention.query_key_value.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.k_proj.weight", Aliases: []string{"gpt_neox.layers.{layer}.attention.query_key_value.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.v_proj.weight", Aliases: []string{"gpt_neox.layers.{layer}.attention.query_key_value.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.o_proj.weight", Aliases: []string{"gpt_neox.layers.{layer}.attention.dense.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.o_proj.bias", Aliases: []string{"gpt_neox.layers.{layer}.attention.dense.bias"}, Scope: "layer", Optional: true},
			{Canonical: "model.layers.{layer}.mlp.gate_proj.weight", Aliases: []string{"gpt_neox.layers.{layer}.mlp.dense_h_to_4h.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.mlp.down_proj.weight", Aliases: []string{"gpt_neox.layers.{layer}.mlp.dense_4h_to_h.weight"}, Scope: "layer"},
		},
	},
	{
		Family:         "falcon",
		MatchSubstring: "falcon",
		Rules: []DeclarativeTensorRule{
			{Canonical: "model.embed_tokens.weight", Aliases: []string{"transformer.word_embeddings.weight"}, Scope: "global"},
			{Canonical: "model.norm.weight", Aliases: []string{"transformer.ln_f.weight"}, Scope: "global"},
			{Canonical: "model.norm.bias", Aliases: []string{"transformer.ln_f.bias"}, Scope: "global", Optional: true},
			{Canonical: "lm_head.weight", Scope: "global", Optional: true},
			{Canonical: "model.layers.{layer}.input_layernorm.weight", Aliases: []string{"transformer.h.{layer}.input_layernorm.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.input_layernorm.bias", Aliases: []string{"transformer.h.{layer}.input_layernorm.bias"}, Scope: "layer", Optional: true},
			{Canonical: "model.layers.{layer}.self_attn.q_proj.weight", Aliases: []string{"transformer.h.{layer}.self_attention.query_key_value.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.k_proj.weight", Aliases: []string{"transformer.h.{layer}.self_attention.query_key_value.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.v_proj.weight", Aliases: []string{"transformer.h.{layer}.self_attention.query_key_value.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.o_proj.weight", Aliases: []string{"transformer.h.{layer}.self_attention.dense.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.o_proj.bias", Aliases: []string{"transformer.h.{layer}.self_attention.dense.bias"}, Scope: "layer", Optional: true},
			{Canonical: "model.layers.{layer}.mlp.gate_proj.weight", Aliases: []string{"transformer.h.{layer}.mlp.dense_h_to_4h.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.mlp.down_proj.weight", Aliases: []string{"transformer.h.{layer}.mlp.dense_4h_to_h.weight"}, Scope: "layer"},
		},
	},
	{
		Family:         "mpt",
		MatchSubstring: "mpt",
		Rules: []DeclarativeTensorRule{
			{Canonical: "model.embed_tokens.weight", Aliases: []string{"transformer.wte.weight"}, Scope: "global"},
			{Canonical: "model.norm.weight", Aliases: []string{"transformer.norm_f.weight"}, Scope: "global"},
			{Canonical: "lm_head.weight", Scope: "global", Optional: true},
			{Canonical: "model.layers.{layer}.input_layernorm.weight", Aliases: []string{"transformer.blocks.{layer}.norm_1.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Aliases: []string{"transformer.blocks.{layer}.norm_2.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.q_proj.weight", Aliases: []string{"transformer.blocks.{layer}.attn.Wqkv.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.k_proj.weight", Aliases: []string{"transformer.blocks.{layer}.attn.Wqkv.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.v_proj.weight", Aliases: []string{"transformer.blocks.{layer}.attn.Wqkv.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.self_attn.o_proj.weight", Aliases: []string{"transformer.blocks.{layer}.attn.out_proj.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.mlp.gate_proj.weight", Aliases: []string{"transformer.blocks.{layer}.ffn.up_proj.weight"}, Scope: "layer"},
			{Canonical: "model.layers.{layer}.mlp.down_proj.weight", Aliases: []string{"transformer.blocks.{layer}.ffn.down_proj.weight"}, Scope: "layer"},
		},
	},
	{
		Family:         "stablelm",
		MatchSubstring: "stablelm",
		Rules:          concatRules(declBaseGlobals, declIdentityLayer),
	},
	{
		Family:         "olmo2",
		MatchSubstring: "olmo2",
		Rules: concatRules(
			declBaseGlobals,
			declStdAttn,
			[]DeclarativeTensorRule{
				{Canonical: "model.layers.{layer}.self_attn.q_norm.weight", Scope: "layer"},
				{Canonical: "model.layers.{layer}.self_attn.k_norm.weight", Scope: "layer"},
				{Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer"},
				{Canonical: "model.layers.{layer}.post_feedforward_layernorm.weight", Scope: "layer"},
			},
			declSwigluMLP,
		),
	},
	{
		Family:         "cohere",
		MatchSubstring: "cohere",
		Rules: concatRules(
			declBaseGlobals,
			[]DeclarativeTensorRule{
				{Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer"},
				{Canonical: "model.layers.{layer}.input_layernorm.bias", Scope: "layer", Optional: true},
			},
			declStdAttn,
			[]DeclarativeTensorRule{
				{Canonical: "model.layers.{layer}.self_attn.q_norm.weight", Scope: "layer", OptionalUnless: "qk_norm"},
				{Canonical: "model.layers.{layer}.self_attn.k_norm.weight", Scope: "layer", OptionalUnless: "qk_norm"},
				{Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer", Optional: true},
			},
			declSwigluMLP,
		),
	},
	{
		Family:         "gemma",
		MatchSubstring: "gemma",
		Rules: concatRules(
			declBaseGlobals,
			[]DeclarativeTensorRule{
				{Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer"},
			},
			declStdAttn,
			[]DeclarativeTensorRule{
				{Canonical: "model.layers.{layer}.self_attn.q_norm.weight", Scope: "layer", RequireConfigFlag: "qk_norm"},
				{Canonical: "model.layers.{layer}.self_attn.k_norm.weight", Scope: "layer", RequireConfigFlag: "qk_norm"},
				{Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer"},
				{Canonical: "model.layers.{layer}.pre_feedforward_layernorm.weight", Scope: "layer"},
				{Canonical: "model.layers.{layer}.post_feedforward_layernorm.weight", Scope: "layer"},
			},
			declSwigluMLP,
		),
	},
	{
		Family:         "mixtral",
		MatchSubstring: "mixtral",
		Rules: concatRules(
			declBaseGlobals,
			[]DeclarativeTensorRule{
				{Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer"},
			},
			declStdAttn,
			[]DeclarativeTensorRule{
				{Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer"},
				{Canonical: "model.layers.{layer}.mlp.gate.weight", Aliases: []string{"model.layers.{layer}.block_sparse_moe.gate.weight"}, Scope: "layer"},
				{Canonical: "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight", Aliases: []string{"model.layers.{layer}.block_sparse_moe.experts.{expert}.w1.weight"}, Scope: "expert"},
				{Canonical: "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight", Aliases: []string{"model.layers.{layer}.block_sparse_moe.experts.{expert}.w2.weight"}, Scope: "expert"},
				{Canonical: "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight", Aliases: []string{"model.layers.{layer}.block_sparse_moe.experts.{expert}.w3.weight"}, Scope: "expert"},
			},
		),
	},
	{
		Family:         "gptoss",
		MatchSubstring: "gptoss",
		Rules:          declBaseGlobals,
	},
	{
		Family:         "deepseek-v4",
		MatchSubstring: "deepseek",
		RequireV4:      true,
		Rules:          declBaseGlobals,
	},
	{
		Family:         "deepseek-mla",
		MatchSubstring: "deepseek",
		Rules:          declBaseGlobals,
	},
	{
		Family:         "llama",
		MatchSubstring: "",
		Rules:          concatRules(declBaseGlobals, declIdentityLayer),
	},
}

func configFlagEnabled(cfg Config, flag string) bool {
	if flag == "qk_norm" {
		return cfg.QKNorm
	}
	return false
}

func matchDeclarativeFamilyRule(cfg Config) DeclarativeFamilyRule {
	fam := cfg.archFamilyKey()
	for _, rule := range DeclarativeFamilyRules {
		if rule.MatchSubstring == "" {
			return rule
		}
		if !strings.Contains(fam, rule.MatchSubstring) {
			continue
		}
		if rule.RequireV4 && !isDeepSeekV4(cfg) {
			continue
		}
		return rule
	}
	return DeclarativeFamilyRules[len(DeclarativeFamilyRules)-1]
}

func expandTemplate(tmpl string, layer, expert int) string {
	s := tmpl
	if strings.Contains(s, "{layer}") {
		s = strings.ReplaceAll(s, "{layer}", itoa(layer))
	}
	if strings.Contains(s, "{expert}") {
		s = strings.ReplaceAll(s, "{expert}", itoa(expert))
	}
	return s
}

func expandAliases(aliases []string, layer, expert int) []string {
	if len(aliases) == 0 {
		return nil
	}
	out := make([]string, len(aliases))
	for i, a := range aliases {
		out[i] = expandTemplate(a, layer, expert)
	}
	return out
}

func resolveTensorReqList(family string, reqs []tensorReq, manifest map[string]tensorMeta) (*Resolution, error) {
	res := &Resolution{Family: family, Resolved: make(map[string]string, len(reqs))}
	for _, r := range reqs {
		src, ok := r.resolve(manifest)
		if ok {
			res.Resolved[r.canonical] = src
			continue
		}
		if r.optional {
			continue
		}
		return nil, fmt.Errorf("model: %s family: required canonical tensor %q has no source in the manifest (searched: %s)",
			family, r.canonical, strings.Join(r.candidates(), ", "))
	}
	return res, nil
}

// ResolveTensorNamesDeclarative resolves checkpoint tensor names using the
// data-driven DeclarativeFamilyRules table.
func ResolveTensorNamesDeclarative(cfg Config, manifest map[string]tensorMeta) (*Resolution, error) {
	famRule := matchDeclarativeFamilyRule(cfg)
	var reqs []tensorReq

	for _, r := range famRule.Rules {
		if r.Scope != "global" {
			continue
		}
		if r.RequireConfigFlag != "" && !configFlagEnabled(cfg, r.RequireConfigFlag) {
			continue
		}
		opt := r.Optional
		if r.OptionalUnless != "" {
			opt = !configFlagEnabled(cfg, r.OptionalUnless)
		}
		reqs = append(reqs, tensorReq{
			canonical: r.Canonical,
			aliases:   append([]string(nil), r.Aliases...),
			optional:  opt,
		})
	}

	for l := 0; l < cfg.NumLayers; l++ {
		for _, r := range famRule.Rules {
			if r.Scope == "global" {
				continue
			}
			if r.RequireConfigFlag != "" && !configFlagEnabled(cfg, r.RequireConfigFlag) {
				continue
			}
			opt := r.Optional
			if r.OptionalUnless != "" {
				opt = !configFlagEnabled(cfg, r.OptionalUnless)
			}
			switch r.Scope {
			case "layer":
				reqs = append(reqs, tensorReq{
					canonical: expandTemplate(r.Canonical, l, 0),
					aliases:   expandAliases(r.Aliases, l, 0),
					optional:  opt,
				})
			case "expert":
				for e := 0; e < cfg.NumExperts; e++ {
					reqs = append(reqs, tensorReq{
						canonical: expandTemplate(r.Canonical, l, e),
						aliases:   expandAliases(r.Aliases, l, e),
						optional:  opt,
					})
				}
			}
		}
	}

	return resolveTensorReqList(famRule.Family, reqs, manifest)
}

// ResolveTensorNamesFromGraph resolves checkpoint tensor names directly from a
// declarative trantor.model-graph/v1 specification and its expanded layer schedule.
func ResolveTensorNamesFromGraph(g *modelgraph.Graph, manifest map[string]tensorMeta) (*Resolution, error) {
	if err := modelgraph.Validate(g); err != nil {
		return nil, err
	}
	steps, err := modelgraph.ExpandLayerSchedule(g)
	if err != nil {
		return nil, err
	}

	type layerBlock struct {
		layer int
		block string
	}
	seenLB := make(map[layerBlock]bool, len(steps))
	var uniqueSteps []layerBlock
	for _, st := range steps {
		lb := layerBlock{layer: st.LayerIndex, block: st.BlockName}
		if !seenLB[lb] {
			seenLB[lb] = true
			uniqueSteps = append(uniqueSteps, lb)
		}
	}

	var reqs []tensorReq
	seenCanonical := make(map[string]bool)
	addReq := func(r tensorReq) {
		if seenCanonical[r.canonical] {
			return
		}
		seenCanonical[r.canonical] = true
		reqs = append(reqs, r)
	}

	for _, b := range g.TensorBindings {
		if b.Scope != "global" {
			continue
		}
		addReq(tensorReq{
			canonical: b.Canonical,
			aliases:   append([]string(nil), b.Aliases...),
			optional:  b.Optional,
		})
	}

	for _, lb := range uniqueSteps {
		blk := g.Blocks[lb.block]
		numExperts := g.Dimensions.NumExperts
		if numExperts == 0 {
			for _, op := range blk.Ops {
				if op.Kind == modelgraph.OpMoE && op.MoE != nil && op.MoE.NumExperts > 0 {
					numExperts = op.MoE.NumExperts
					break
				}
			}
		}
		for _, b := range g.TensorBindings {
			if b.Scope == "global" {
				continue
			}
			if b.BlockFilter != "" && b.BlockFilter != lb.block {
				continue
			}
			switch b.Scope {
			case "layer":
				addReq(tensorReq{
					canonical: expandTemplate(b.Canonical, lb.layer, 0),
					aliases:   expandAliases(b.Aliases, lb.layer, 0),
					optional:  b.Optional,
				})
			case "expert":
				for e := 0; e < numExperts; e++ {
					addReq(tensorReq{
						canonical: expandTemplate(b.Canonical, lb.layer, e),
						aliases:   expandAliases(b.Aliases, lb.layer, e),
						optional:  b.Optional,
					})
				}
			}
		}
	}

	return resolveTensorReqList(g.Family, reqs, manifest)
}
