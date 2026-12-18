package newmodel

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"firstfoundation.si/trantor/internal/model/modelgraph"
)

type hfGraphConfig struct {
	ModelType                    string          `json:"model_type"`
	Architectures                []string        `json:"architectures"`
	VocabSize                    int             `json:"vocab_size"`
	HiddenSize                   int             `json:"hidden_size"`
	NumHiddenLayers              int             `json:"num_hidden_layers"`
	NumLayers                    int             `json:"num_layers"`
	NLayer                       int             `json:"n_layer"`
	NumAttentionHeads            int             `json:"num_attention_heads"`
	NHead                        int             `json:"n_head"`
	NumKeyValueHeads             int             `json:"num_key_value_heads"`
	HeadDim                      int             `json:"head_dim"`
	IntermediateSize             int             `json:"intermediate_size"`
	MoEIntermediateSize          int             `json:"moe_intermediate_size"`
	NumExperts                   int             `json:"num_experts"`
	NumLocalExperts              int             `json:"num_local_experts"`
	NRoutedExperts               int             `json:"n_routed_experts"`
	NumExpertsPerTok             int             `json:"num_experts_per_tok"`
	SharedExpertIntermediateSize int             `json:"shared_expert_intermediate_size"`
	LinearNumKeyHeads            int             `json:"linear_num_key_heads"`
	LinearNumValueHeads          int             `json:"linear_num_value_heads"`
	LinearKeyHeadDim             int             `json:"linear_key_head_dim"`
	LinearValueHeadDim           int             `json:"linear_value_head_dim"`
	LayerTypes                   []string        `json:"layer_types"`
	SlidingWindow                int             `json:"sliding_window"`
	RoPETheta                    float64         `json:"rope_theta"`
	PartialRotaryFactor          float64         `json:"partial_rotary_factor"`
	RMSNormEps                   float64         `json:"rms_norm_eps"`
	LayerNormEps                 float64         `json:"layer_norm_eps"`
	TieWordEmbeddings            bool            `json:"tie_word_embeddings"`
	NumLoops                     int             `json:"num_loops"`
	LoopRepeatCount              int             `json:"loop_repeat_count"`
	RecurrentDepth               int             `json:"recurrent_depth"`
	NumPreludeLayers             int             `json:"num_prelude_layers"`
	NumCoreLayers                int             `json:"num_core_layers"`
	NumCodaLayers                int             `json:"num_coda_layers"`
	TextConfig                   json.RawMessage `json:"text_config"`
}

func parseHFGraphConfig(cfgBytes []byte) (hfGraphConfig, error) {
	if len(cfgBytes) == 0 {
		return hfGraphConfig{}, fmt.Errorf("newmodel: empty HF config")
	}
	var top hfGraphConfig
	if err := json.Unmarshal(cfgBytes, &top); err != nil {
		return hfGraphConfig{}, fmt.Errorf("newmodel: parse HF config: %w", err)
	}
	if len(top.TextConfig) > 0 && string(top.TextConfig) != "null" {
		var sub hfGraphConfig
		if err := json.Unmarshal(top.TextConfig, &sub); err != nil {
			return hfGraphConfig{}, fmt.Errorf("newmodel: parse text_config: %w", err)
		}
		mergeHFGraphConfig(&top, &sub)
	}
	return top, nil
}

func mergeHFGraphConfig(dst, sub *hfGraphConfig) {
	if sub.ModelType != "" {
		dst.ModelType = sub.ModelType
	}
	if len(sub.Architectures) > 0 {
		dst.Architectures = sub.Architectures
	}
	if sub.VocabSize > 0 {
		dst.VocabSize = sub.VocabSize
	}
	if sub.HiddenSize > 0 {
		dst.HiddenSize = sub.HiddenSize
	}
	if sub.NumHiddenLayers > 0 {
		dst.NumHiddenLayers = sub.NumHiddenLayers
	}
	if sub.NumLayers > 0 {
		dst.NumLayers = sub.NumLayers
	}
	if sub.NLayer > 0 {
		dst.NLayer = sub.NLayer
	}
	if sub.NumAttentionHeads > 0 {
		dst.NumAttentionHeads = sub.NumAttentionHeads
	}
	if sub.NHead > 0 {
		dst.NHead = sub.NHead
	}
	if sub.NumKeyValueHeads > 0 {
		dst.NumKeyValueHeads = sub.NumKeyValueHeads
	}
	if sub.HeadDim > 0 {
		dst.HeadDim = sub.HeadDim
	}
	if sub.IntermediateSize > 0 {
		dst.IntermediateSize = sub.IntermediateSize
	}
	if sub.MoEIntermediateSize > 0 {
		dst.MoEIntermediateSize = sub.MoEIntermediateSize
	}
	if sub.NumExperts > 0 {
		dst.NumExperts = sub.NumExperts
	}
	if sub.NumLocalExperts > 0 {
		dst.NumLocalExperts = sub.NumLocalExperts
	}
	if sub.NRoutedExperts > 0 {
		dst.NRoutedExperts = sub.NRoutedExperts
	}
	if sub.NumExpertsPerTok > 0 {
		dst.NumExpertsPerTok = sub.NumExpertsPerTok
	}
	if sub.SharedExpertIntermediateSize > 0 {
		dst.SharedExpertIntermediateSize = sub.SharedExpertIntermediateSize
	}
	if sub.LinearNumKeyHeads > 0 {
		dst.LinearNumKeyHeads = sub.LinearNumKeyHeads
	}
	if sub.LinearNumValueHeads > 0 {
		dst.LinearNumValueHeads = sub.LinearNumValueHeads
	}
	if sub.LinearKeyHeadDim > 0 {
		dst.LinearKeyHeadDim = sub.LinearKeyHeadDim
	}
	if sub.LinearValueHeadDim > 0 {
		dst.LinearValueHeadDim = sub.LinearValueHeadDim
	}
	if len(sub.LayerTypes) > 0 {
		dst.LayerTypes = sub.LayerTypes
	}
	if sub.SlidingWindow > 0 {
		dst.SlidingWindow = sub.SlidingWindow
	}
	if sub.RoPETheta > 0 {
		dst.RoPETheta = sub.RoPETheta
	}
	if sub.PartialRotaryFactor > 0 {
		dst.PartialRotaryFactor = sub.PartialRotaryFactor
	}
	if sub.RMSNormEps > 0 {
		dst.RMSNormEps = sub.RMSNormEps
	}
	if sub.LayerNormEps > 0 {
		dst.LayerNormEps = sub.LayerNormEps
	}
	if sub.TieWordEmbeddings {
		dst.TieWordEmbeddings = true
	}
	if sub.NumLoops > 0 {
		dst.NumLoops = sub.NumLoops
	}
	if sub.LoopRepeatCount > 0 {
		dst.LoopRepeatCount = sub.LoopRepeatCount
	}
	if sub.RecurrentDepth > 0 {
		dst.RecurrentDepth = sub.RecurrentDepth
	}
	if sub.NumPreludeLayers > 0 {
		dst.NumPreludeLayers = sub.NumPreludeLayers
	}
	if sub.NumCoreLayers > 0 {
		dst.NumCoreLayers = sub.NumCoreLayers
	}
	if sub.NumCodaLayers > 0 {
		dst.NumCodaLayers = sub.NumCodaLayers
	}
}

func firstPositive(vals ...int) int {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

func isLinearLayerType(lt string) bool {
	s := strings.ToLower(lt)
	return strings.Contains(s, "linear") ||
		strings.Contains(s, "gdn") ||
		strings.Contains(s, "deltanet") ||
		strings.Contains(s, "mamba") ||
		strings.Contains(s, "ssm")
}

func hasLinearLayerTypes(types []string) bool {
	for _, lt := range types {
		if isLinearLayerType(lt) {
			return true
		}
	}
	return false
}

func sanitizeGraphFamily(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		}
	}
	out := strings.Trim(b.String(), "-_")
	if out == "" {
		return "model"
	}
	return out
}

// EmitModelGraph compiles an HF config.json (plus optional safetensors header
// census map) into a validated, state-bound trantor.model-graph/v1 specification.
func EmitModelGraph(cfgBytes []byte, tensors map[string]HFTensor, family string) (*modelgraph.Graph, error) {
	cfg, err := parseHFGraphConfig(cfgBytes)
	if err != nil {
		return nil, err
	}

	numLayers := firstPositive(cfg.NumHiddenLayers, cfg.NumLayers, cfg.NLayer)
	numHeads := firstPositive(cfg.NumAttentionHeads, cfg.NHead)
	numKVHeads := firstPositive(cfg.NumKeyValueHeads, numHeads)
	headDim := cfg.HeadDim
	if headDim <= 0 && cfg.HiddenSize > 0 && numHeads > 0 {
		headDim = cfg.HiddenSize / numHeads
	}
	numExperts := firstPositive(cfg.NumExperts, cfg.NumLocalExperts, cfg.NRoutedExperts)
	numExpertsPerTok := cfg.NumExpertsPerTok
	if numExperts > 0 && numExpertsPerTok <= 0 {
		numExpertsPerTok = min(2, numExperts)
	}
	eps := cfg.RMSNormEps
	if eps == 0 {
		eps = cfg.LayerNormEps
	}
	if eps == 0 {
		eps = 1e-6
	}
	inter := cfg.IntermediateSize
	if inter <= 0 && cfg.MoEIntermediateSize <= 0 && cfg.HiddenSize > 0 {
		inter = 4 * cfg.HiddenSize
	}

	dims := modelgraph.Dimensions{
		VocabSize:                    cfg.VocabSize,
		HiddenSize:                   cfg.HiddenSize,
		NumLayers:                    numLayers,
		NumHeads:                     numHeads,
		NumKVHeads:                   numKVHeads,
		HeadDim:                      headDim,
		IntermediateSize:             inter,
		MoEIntermediateSize:          cfg.MoEIntermediateSize,
		NumExperts:                   numExperts,
		NumExpertsPerTok:             numExpertsPerTok,
		SharedExpertIntermediateSize: cfg.SharedExpertIntermediateSize,
		LinearNumKeyHeads:            cfg.LinearNumKeyHeads,
		LinearNumValueHeads:          cfg.LinearNumValueHeads,
		LinearKeyHeadDim:             cfg.LinearKeyHeadDim,
		LinearValueHeadDim:           cfg.LinearValueHeadDim,
		SlidingWindow:                cfg.SlidingWindow,
		RoPETheta:                    cfg.RoPETheta,
		PartialRotaryFactor:          cfg.PartialRotaryFactor,
		RMSEps:                       eps,
	}

	resolvedFamily := strings.TrimSpace(family)
	if resolvedFamily == "" {
		if cfg.ModelType != "" {
			resolvedFamily = sanitizeGraphFamily(cfg.ModelType)
		} else if len(cfg.Architectures) > 0 {
			resolvedFamily = sanitizeGraphFamily(cfg.Architectures[0])
		} else {
			resolvedFamily = "model"
		}
	}

	repeatCount := max(cfg.NumLoops, max(cfg.LoopRepeatCount, cfg.RecurrentDepth))
	var g *modelgraph.Graph

	switch {
	case repeatCount > 1:
		prelude, core, coda := inferLoopPartition(numLayers, cfg.NumPreludeLayers, cfg.NumCoreLayers, cfg.NumCodaLayers)
		g = modelgraph.PresetRecurrentLoop(resolvedFamily, dims, prelude, core, coda, repeatCount)
	case hasLinearLayerTypes(cfg.LayerTypes) || cfg.LinearNumKeyHeads > 0 || numExperts > 0:
		var pattern []string
		if len(cfg.LayerTypes) == numLayers && numLayers > 0 {
			pattern = make([]string, numLayers)
			for i, lt := range cfg.LayerTypes {
				if isLinearLayerType(lt) {
					pattern[i] = "gdn_moe"
				} else {
					pattern[i] = "full_gqa_moe"
				}
			}
		} else if numExperts > 0 && !hasLinearLayerTypes(cfg.LayerTypes) && cfg.LinearNumKeyHeads == 0 && numLayers > 0 {
			pattern = make([]string, numLayers)
			for i := 0; i < numLayers; i++ {
				pattern[i] = "full_gqa_moe"
			}
		}
		g = modelgraph.PresetHybridGDNMoE(resolvedFamily, dims, pattern)
		if numExperts == 0 {
			downgradeHybridMoEToDenseMLP(g)
		}
	default:
		g = modelgraph.PresetDenseGQA(resolvedFamily, dims)
	}

	g.ID = resolvedFamily
	g.Family = resolvedFamily
	if cfg.TieWordEmbeddings {
		g.LMHead.TiedEmbeddings = true
		for i := range g.TensorBindings {
			if g.TensorBindings[i].Role == "lm_head.weight" {
				g.TensorBindings[i].Optional = true
			}
		}
	}

	if len(tensors) > 0 {
		attachDiscoveredAliases(g, tensors)
	}

	contracts, err := modelgraph.BindStateContracts(g)
	if err != nil {
		return nil, fmt.Errorf("newmodel: bind state contracts: %w", err)
	}
	g.StateContracts = contracts

	if err := modelgraph.Validate(g); err != nil {
		return nil, fmt.Errorf("newmodel: validate emitted graph: %w", err)
	}
	return g, nil
}

func inferLoopPartition(numLayers, prelude, core, coda int) (int, int, int) {
	if prelude+core+coda > 0 {
		if core <= 0 {
			core = max(1, numLayers-prelude-coda)
		}
		return prelude, core, coda
	}
	switch {
	case numLayers >= 3:
		return 1, numLayers - 2, 1
	case numLayers == 2:
		return 1, 1, 0
	default:
		return 0, max(1, numLayers), 0
	}
}

func downgradeHybridMoEToDenseMLP(g *modelgraph.Graph) {
	for name, blk := range g.Blocks {
		for i, op := range blk.Ops {
			if op.Kind == modelgraph.OpMoE {
				blk.Ops[i] = modelgraph.OpSpec{
					Kind: modelgraph.OpDenseMLP,
					Name: "mlp",
					MLP: &modelgraph.DenseMLPOp{
						GateRole:   "mlp.gate_proj.weight",
						UpRole:     "mlp.up_proj.weight",
						DownRole:   "mlp.down_proj.weight",
						Activation: "swiglu",
					},
				}
			}
		}
		g.Blocks[name] = blk
	}
	var kept []modelgraph.TensorBinding
	for _, b := range g.TensorBindings {
		if b.Scope == "expert" || b.Role == "mlp.gate.weight" || strings.HasPrefix(b.Role, "mlp.shared_expert.") {
			continue
		}
		kept = append(kept, b)
	}
	for _, blkName := range []string{"gdn_moe", "full_gqa_moe"} {
		kept = append(kept,
			modelgraph.TensorBinding{Role: "mlp.gate_proj.weight", Canonical: "model.layers.{layer}.mlp.gate_proj.weight", Scope: "layer", BlockFilter: blkName},
			modelgraph.TensorBinding{Role: "mlp.up_proj.weight", Canonical: "model.layers.{layer}.mlp.up_proj.weight", Scope: "layer", BlockFilter: blkName},
			modelgraph.TensorBinding{Role: "mlp.down_proj.weight", Canonical: "model.layers.{layer}.mlp.down_proj.weight", Scope: "layer", BlockFilter: blkName},
		)
	}
	g.TensorBindings = kept
}

var (
	layerIndexPattern  = regexp.MustCompile(`^(.+?\.(?:layers|h|blocks)\.)(\d+)\.(.+)$`)
	expertIndexPattern = regexp.MustCompile(`^(.*?experts\.)(\d+)\.(.+)$`)
)

func attachDiscoveredAliases(g *modelgraph.Graph, tensors map[string]HFTensor) {
	names := sortedKeys(tensors)
	byLayerSuffix := make(map[string][]string)
	byExpertSuffix := make(map[string][]string)

	for _, name := range names {
		m := layerIndexPattern.FindStringSubmatch(name)
		if m == nil {
			continue
		}
		prefix, rest := m[1], m[3]
		if em := expertIndexPattern.FindStringSubmatch(rest); em != nil {
			tmpl := prefix + "{layer}." + em[1] + "{expert}." + em[3]
			suffix := em[3]
			byExpertSuffix[suffix] = appendUnique(byExpertSuffix[suffix], tmpl)
			continue
		}
		tmpl := prefix + "{layer}." + rest
		byLayerSuffix[rest] = appendUnique(byLayerSuffix[rest], tmpl)
	}

	knownGlobals := map[string][]string{
		"embed_tokens.weight": {"embed_tokens.weight", "word_embeddings.weight", "wte.weight", "embed_in.weight"},
		"final_norm.weight":   {"norm.weight", "ln_f.weight", "norm_f.weight", "final_layer_norm.weight"},
		"lm_head.weight":      {"lm_head.weight", "embed_out.weight"},
	}

	for i := range g.TensorBindings {
		b := &g.TensorBindings[i]
		sample := strings.ReplaceAll(strings.ReplaceAll(b.Canonical, "{layer}", "0"), "{expert}", "0")
		if _, ok := tensors[sample]; ok {
			continue
		}
		switch b.Scope {
		case "global":
			suffixes := knownGlobals[b.Role]
			for _, name := range names {
				if name == b.Canonical || layerIndexPattern.MatchString(name) {
					continue
				}
				for _, suf := range suffixes {
					if name == suf || strings.HasSuffix(name, "."+suf) {
						b.Aliases = appendUnique(b.Aliases, name)
					}
				}
			}
		case "layer":
			for _, cand := range byLayerSuffix[b.Role] {
				if cand != b.Canonical {
					b.Aliases = appendUnique(b.Aliases, cand)
				}
			}
			// Mixtral router alias: block_sparse_moe.gate.weight
			if b.Role == "mlp.gate.weight" {
				for _, cand := range byLayerSuffix["block_sparse_moe.gate.weight"] {
					if cand != b.Canonical {
						b.Aliases = appendUnique(b.Aliases, cand)
					}
				}
			}
		case "expert":
			parts := strings.Split(b.Role, ".{expert}.")
			if len(parts) == 2 {
				leaf := parts[1]
				for _, cand := range byExpertSuffix[leaf] {
					if cand != b.Canonical {
						b.Aliases = appendUnique(b.Aliases, cand)
					}
				}
				altLeaf := map[string]string{
					"gate_proj.weight": "w1.weight",
					"down_proj.weight": "w2.weight",
					"up_proj.weight":   "w3.weight",
				}[leaf]
				if altLeaf != "" {
					for _, cand := range byExpertSuffix[altLeaf] {
						if cand != b.Canonical {
							b.Aliases = appendUnique(b.Aliases, cand)
						}
					}
				}
			}
		}
		sort.Strings(b.Aliases)
	}
}

func appendUnique(s []string, v string) []string {
	for _, cur := range s {
		if cur == v {
			return s
		}
	}
	return append(s, v)
}

// EmitModelGraphFromCensus compiles a header-only HF Hub census into a
// validated trantor.model-graph/v1 specification with revision provenance.
func EmitModelGraphFromCensus(c *HFCensus, family string) (*modelgraph.Graph, error) {
	if c == nil {
		return nil, fmt.Errorf("newmodel: nil HF census")
	}
	g, err := EmitModelGraph(c.Config, c.Tensors, family)
	if err != nil {
		return nil, err
	}
	if c.Revision != "" {
		g.Revision = c.Revision
	}
	if err := modelgraph.Validate(g); err != nil {
		return nil, err
	}
	return g, nil
}

// WriteModelGraph writes g to <outDir>/<family>.modelgraph.json and returns
// the written file path.
func WriteModelGraph(outDir, family string, g *modelgraph.Graph) (string, error) {
	if g == nil {
		return "", fmt.Errorf("newmodel: nil graph")
	}
	if err := modelgraph.Validate(g); err != nil {
		return "", err
	}
	name := strings.TrimSpace(family)
	if name == "" {
		name = g.Family
	}
	name = sanitizeGraphFamily(name)
	if outDir == "" {
		outDir = "."
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", err
	}
	raw, err := g.MarshalJSONIndent()
	if err != nil {
		return "", err
	}
	dst := filepath.Join(outDir, name+".modelgraph.json")
	if err := os.WriteFile(dst, append(raw, '\n'), 0o644); err != nil {
		return "", err
	}
	return dst, nil
}
