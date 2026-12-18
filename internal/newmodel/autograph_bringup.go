package newmodel

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/model/modelgraph"
	"firstfoundation.si/trantor/internal/modeldescriptor"
)

const AutoGraphReceiptSchema = "trantor.newmodel.autograph_bringup/v1"

type GGUFHeaderTensor struct {
	Name   string   `json:"name"`
	Dims   []uint64 `json:"dims"`
	TypeID uint32   `json:"type_id"`
}

type GGUFHeader struct {
	Version uint32             `json:"version"`
	Arch    string             `json:"arch"`
	Tensors []GGUFHeaderTensor `json:"tensors"`
}

type GenericTensorRuleSpec struct {
	Name        string `json:"name"`
	Role        string `json:"role"`
	Pattern     string `json:"pattern"`
	LayerScoped bool   `json:"layer_scoped,omitempty"`
	LayerStart  int    `json:"layer_start,omitempty"`
	LayerEnd    int    `json:"layer_end,omitempty"`
	MinRank     int    `json:"min_rank,omitempty"`
	MaxRank     int    `json:"max_rank,omitempty"`
	DTypeClass  string `json:"dtype_class"`
	Required    bool   `json:"required,omitempty"`
}

type GenericWeightPlanSpec struct {
	Family          string                  `json:"family"`
	Arch            string                  `json:"arch"`
	NumLayers       int                     `json:"num_layers"`
	Recurrent       bool                    `json:"recurrent,omitempty"`
	Rules           []GenericTensorRuleSpec `json:"rules"`
	RejectUnmatched bool                    `json:"reject_unmatched"`
}

type AutoGraphBringupInput struct {
	ConfigPath     string
	ConfigJSON     []byte
	GGUFPath       string
	GGUFHeader     *GGUFHeader
	FamilyOverride string
}

type AutoGraphBringupResult struct {
	Schema           string                          `json:"schema"`
	Family           string                          `json:"family"`
	ArchClass        modelgraph.HFArchClass          `json:"arch_class"`
	Traits           []string                        `json:"traits"`
	Graph            *modelgraph.Graph               `json:"graph"`
	GraphDigest      string                          `json:"graph_digest"`
	TensorSpec       GenericWeightPlanSpec           `json:"tensor_spec"`
	StateContracts   []modeldescriptor.StateContract `json:"state_contracts"`
	GGUFArch         string                          `json:"gguf_arch"`
	TotalGGUFTensors int                             `json:"total_gguf_tensors"`
	MappedTensors    int                             `json:"mapped_tensors"`
	UnmappedTensors  []string                        `json:"unmapped_tensors,omitempty"`
	MissingTensors   []string                        `json:"missing_tensors,omitempty"`
	CompileMS        float64                         `json:"compile_ms"`
	TensorMapMS      float64                         `json:"tensor_map_ms"`
	TotalMS          float64                         `json:"total_ms"`
	ZeroGoEdits      bool                            `json:"zero_go_edits"`
}

func BringupAutoGraph(in AutoGraphBringupInput) (*AutoGraphBringupResult, error) {
	totalStart := time.Now()

	cfgJSON := in.ConfigJSON
	if len(cfgJSON) == 0 && strings.TrimSpace(in.ConfigPath) != "" {
		raw, err := os.ReadFile(in.ConfigPath)
		if err != nil {
			return nil, fmt.Errorf("newmodel autograph: read config %q: %w", in.ConfigPath, err)
		}
		cfgJSON = raw
	}
	if len(cfgJSON) == 0 {
		return nil, fmt.Errorf("newmodel autograph: config json or config path is required")
	}

	hdr := in.GGUFHeader
	if hdr == nil && strings.TrimSpace(in.GGUFPath) != "" {
		parsed, err := ParseGGUFHeader(in.GGUFPath)
		if err != nil {
			return nil, fmt.Errorf("newmodel autograph: parse gguf header %q: %w", in.GGUFPath, err)
		}
		hdr = parsed
	}
	if hdr == nil {
		return nil, fmt.Errorf("newmodel autograph: gguf header or gguf path is required")
	}

	compileStart := time.Now()
	compiled, err := modelgraph.CompileHFConfigToGraph(cfgJSON, in.FamilyOverride)
	if err != nil {
		return nil, fmt.Errorf("newmodel autograph: compile hf config: %w", err)
	}
	compileDur := time.Since(compileStart)

	g := compiled.Graph
	ggufArch := strings.TrimSpace(hdr.Arch)
	if ggufArch == "" {
		ggufArch = g.Family
	}

	attachGGUFGraphAliases(g)

	contracts, err := modelgraph.BindStateContracts(g)
	if err != nil {
		return nil, fmt.Errorf("newmodel autograph: bind state contracts: %w", err)
	}
	g.StateContracts = contracts

	digest, err := modelgraph.Digest(g)
	if err != nil {
		return nil, fmt.Errorf("newmodel autograph: digest graph: %w", err)
	}

	wpStart := time.Now()
	spec := BuildTensorSpecFromGraph(g, ggufArch)
	mapped, unmapped, missing, rankErrs := validateHeaderAgainstSpec(hdr, spec)
	wpDur := time.Since(wpStart)

	res := &AutoGraphBringupResult{
		Schema:           AutoGraphReceiptSchema,
		Family:           g.Family,
		ArchClass:        compiled.ArchClass,
		Traits:           compiled.Traits,
		Graph:            g,
		GraphDigest:      digest,
		TensorSpec:       spec,
		StateContracts:   contracts,
		GGUFArch:         ggufArch,
		TotalGGUFTensors: len(hdr.Tensors),
		MappedTensors:    mapped,
		UnmappedTensors:  unmapped,
		MissingTensors:   missing,
		CompileMS:        float64(compileDur.Microseconds()) / 1000.0,
		TensorMapMS:      float64(wpDur.Microseconds()) / 1000.0,
		TotalMS:          float64(time.Since(totalStart).Microseconds()) / 1000.0,
		ZeroGoEdits:      true,
	}

	if len(unmapped) > 0 || len(missing) > 0 || len(rankErrs) > 0 {
		var parts []string
		if len(unmapped) > 0 {
			parts = append(parts, fmt.Sprintf("unmapped(%d): %s", len(unmapped), strings.Join(unmapped, ", ")))
		}
		if len(missing) > 0 {
			parts = append(parts, fmt.Sprintf("missing(%d): %s", len(missing), strings.Join(missing, ", ")))
		}
		if len(rankErrs) > 0 {
			parts = append(parts, fmt.Sprintf("rank(%d): %s", len(rankErrs), strings.Join(rankErrs, "; ")))
		}
		return res, fmt.Errorf("newmodel autograph: fail-closed tensor check failed: %s", strings.Join(parts, " | "))
	}

	return res, nil
}

type layerRange struct {
	blockName string
	start     int
	end       int
}

func graphLayerRanges(g *modelgraph.Graph) []layerRange {
	steps, err := modelgraph.ExpandLayerSchedule(g)
	if err != nil || len(steps) == 0 {
		return nil
	}
	layerBlock := make(map[int]string, g.Dimensions.NumLayers)
	for _, st := range steps {
		if _, exists := layerBlock[st.LayerIndex]; !exists {
			layerBlock[st.LayerIndex] = st.BlockName
		}
	}
	var ranges []layerRange
	for l := 0; l < g.Dimensions.NumLayers; l++ {
		bn, ok := layerBlock[l]
		if !ok {
			continue
		}
		if len(ranges) > 0 && ranges[len(ranges)-1].blockName == bn && ranges[len(ranges)-1].end == l {
			ranges[len(ranges)-1].end = l + 1
		} else {
			ranges = append(ranges, layerRange{blockName: bn, start: l, end: l + 1})
		}
	}
	return ranges
}

func BuildTensorSpecFromGraph(g *modelgraph.Graph, ggufArch string) GenericWeightPlanSpec {
	arch := strings.TrimSpace(ggufArch)
	if arch == "" {
		arch = g.Family
	}
	hasLoop := g.Schedule.Mode == modelgraph.ScheduleLoop && g.Schedule.Loop != nil
	rules := []GenericTensorRuleSpec{
		{Name: "token_embd", Role: "embedding", Pattern: "token_embd.weight", MinRank: 2, MaxRank: 2, DTypeClass: "dense", Required: true},
		{Name: "output_norm", Role: "norm", Pattern: "output_norm.weight", MinRank: 1, MaxRank: 1, DTypeClass: "norm", Required: true},
		{Name: "output", Role: "output", Pattern: "output.weight", MinRank: 2, MaxRank: 2, DTypeClass: "dense", Required: !g.LMHead.TiedEmbeddings},
	}

	ranges := graphLayerRanges(g)
	for idx, lr := range ranges {
		blk, ok := g.Blocks[lr.blockName]
		if !ok {
			continue
		}
		prefix := fmt.Sprintf("r%d_%s_", idx, lr.blockName)
		addLayerRule := func(name, role, pat string, minRank, maxRank int, dtypeClass string, req bool) {
			rules = append(rules, GenericTensorRuleSpec{
				Name:        prefix + name,
				Role:        role,
				Pattern:     pat,
				LayerScoped: true,
				LayerStart:  lr.start,
				LayerEnd:    lr.end,
				MinRank:     minRank,
				MaxRank:     maxRank,
				DTypeClass:  dtypeClass,
				Required:    req,
			})
		}

		addLayerRule("attn_norm", "norm", "blk.{layer}.attn_norm.weight", 1, 1, "norm", true)
		addLayerRule("ffn_norm", "norm", "blk.{layer}.ffn_norm.weight", 1, 1, "norm", true)

		for _, op := range blk.Ops {
			switch op.Kind {
			case modelgraph.OpQKVProj:
				if op.QKV.FusedQKVRole != "" {
					addLayerRule("attn_qkv", "attention", "blk.{layer}.attn_qkv.weight", 2, 2, "dense", true)
				} else {
					addLayerRule("attn_q", "attention", "blk.{layer}.attn_q.weight", 2, 2, "dense", true)
					addLayerRule("attn_k", "attention", "blk.{layer}.attn_k.weight", 2, 2, "dense", true)
					addLayerRule("attn_v", "attention", "blk.{layer}.attn_v.weight", 2, 2, "dense", true)
				}
				addLayerRule("attn_output", "attention", "blk.{layer}.attn_output.weight", 2, 2, "dense", true)
				if op.QKV.QKNorm {
					addLayerRule("attn_q_norm", "norm", "blk.{layer}.attn_q_norm.weight", 1, 1, "norm", true)
					addLayerRule("attn_k_norm", "norm", "blk.{layer}.attn_k_norm.weight", 1, 1, "norm", true)
				}
				if op.QKV.HasBias {
					addLayerRule("q_bias", "attention", "blk.{layer}.attn_q.bias", 1, 1, "norm", false)
					addLayerRule("k_bias", "attention", "blk.{layer}.attn_k.bias", 1, 1, "norm", false)
					addLayerRule("v_bias", "attention", "blk.{layer}.attn_v.bias", 1, 1, "norm", false)
					addLayerRule("o_bias", "attention", "blk.{layer}.attn_output.bias", 1, 1, "norm", false)
				}

			case modelgraph.OpMLA:
				addLayerRule("attn_kv_a_mqa", "attention", "blk.{layer}.attn_kv_a_mqa.weight", 2, 2, "dense", true)
				addLayerRule("attn_kv_a_norm", "norm", "blk.{layer}.attn_kv_a_norm.weight", 1, 1, "norm", true)
				addLayerRule("attn_kv_b", "attention", "blk.{layer}.attn_kv_b.weight", 2, 2, "dense", true)
				addLayerRule("attn_output", "attention", "blk.{layer}.attn_output.weight", 2, 2, "dense", true)
				if op.MLA.QLoRARank > 0 {
					addLayerRule("attn_q_a", "attention", "blk.{layer}.attn_q_a.weight", 2, 2, "dense", true)
					addLayerRule("attn_q_a_norm", "norm", "blk.{layer}.attn_q_a_norm.weight", 1, 1, "norm", true)
					addLayerRule("attn_q_b", "attention", "blk.{layer}.attn_q_b.weight", 2, 2, "dense", true)
				} else {
					addLayerRule("attn_q", "attention", "blk.{layer}.attn_q.weight", 2, 2, "dense", true)
				}

			case modelgraph.OpGDN:
				addLayerRule("linear_q", "attention", "blk.{layer}.linear_attn.q_proj.weight", 2, 2, "dense", false)
				addLayerRule("linear_k", "attention", "blk.{layer}.linear_attn.k_proj.weight", 2, 2, "dense", false)
				addLayerRule("linear_v", "attention", "blk.{layer}.linear_attn.v_proj.weight", 2, 2, "dense", false)
				addLayerRule("linear_g", "attention", "blk.{layer}.linear_attn.g_proj.weight", 2, 2, "dense", false)
				addLayerRule("linear_b", "attention", "blk.{layer}.linear_attn.b_proj.weight", 2, 2, "dense", false)
				addLayerRule("linear_a", "attention", "blk.{layer}.linear_attn.a_proj.weight", 2, 2, "dense", false)
				addLayerRule("linear_o", "attention", "blk.{layer}.linear_attn.o_proj.weight", 2, 2, "dense", false)
				addLayerRule("linear_norm", "norm", "blk.{layer}.linear_attn.norm.weight", 1, 1, "norm", false)
				addLayerRule("ssm_out", "attention", "blk.{layer}.ssm_out.weight", 2, 2, "dense", false)
				addLayerRule("ssm_conv1d", "attention", "blk.{layer}.ssm_conv1d.weight", 1, 2, "norm", false)
				addLayerRule("ssm_alpha", "attention", "blk.{layer}.ssm_alpha.weight", 2, 2, "dense", false)
				addLayerRule("ssm_beta", "attention", "blk.{layer}.ssm_beta.weight", 2, 2, "dense", false)
				addLayerRule("ssm_norm", "norm", "blk.{layer}.ssm_norm.weight", 1, 1, "norm", false)
				addLayerRule("ssm_qkv", "attention", "blk.{layer}.attn_qkv.weight", 2, 2, "dense", false)
				addLayerRule("ssm_g", "attention", "blk.{layer}.attn_gate.weight", 2, 2, "dense", false)

			case modelgraph.OpDenseMLP:
				if op.MLP.GateRole != "" {
					addLayerRule("ffn_gate", "dense_ffn", "blk.{layer}.ffn_gate.weight", 2, 2, "dense", true)
				}
				addLayerRule("ffn_up", "dense_ffn", "blk.{layer}.ffn_up.weight", 2, 2, "dense", true)
				addLayerRule("ffn_down", "dense_ffn", "blk.{layer}.ffn_down.weight", 2, 2, "dense", true)

			case modelgraph.OpMoE:
				addLayerRule("ffn_router", "router", "blk.{layer}.ffn_gate_inp.weight", 2, 2, "dense", true)
				addLayerRule("ffn_gate_exps", "moe_expert", "blk.{layer}.ffn_gate_exps.weight", 3, 3, "moe", false)
				addLayerRule("ffn_up_exps", "moe_expert", "blk.{layer}.ffn_up_exps.weight", 3, 3, "moe", false)
				addLayerRule("ffn_down_exps", "moe_expert", "blk.{layer}.ffn_down_exps.weight", 3, 3, "moe", false)
				addLayerRule("ffn_g_exp_i", "moe_expert", "blk.{layer}.ffn_gate.*.weight", 2, 2, "moe", false)
				addLayerRule("ffn_up_exp_i", "moe_expert", "blk.{layer}.ffn_up.*.weight", 2, 2, "moe", false)
				addLayerRule("ffn_down_exp_i", "moe_expert", "blk.{layer}.ffn_down.*.weight", 2, 2, "moe", false)
				if op.MoE.SharedUpRole != "" {
					addLayerRule("ffn_gate_shexp", "dense_ffn", "blk.{layer}.ffn_gate_shexp.weight", 2, 2, "dense", false)
					addLayerRule("ffn_up_shexp", "dense_ffn", "blk.{layer}.ffn_up_shexp.weight", 2, 2, "dense", false)
					addLayerRule("ffn_down_shexp", "dense_ffn", "blk.{layer}.ffn_down_shexp.weight", 2, 2, "dense", false)
				}
			}
		}
	}

	if hasLoop {
		rules = append(rules,
			GenericTensorRuleSpec{Name: "recurrent_ctrl", Role: "loop_control", Pattern: "blk.{layer}.loop_*", LayerScoped: true, MinRank: 1, MaxRank: 2, DTypeClass: "dense", Required: false},
		)
	}

	return GenericWeightPlanSpec{
		Family:          g.Family,
		Arch:            arch,
		NumLayers:       g.Dimensions.NumLayers,
		Recurrent:       hasLoop,
		Rules:           rules,
		RejectUnmatched: true,
	}
}

func validateHeaderAgainstSpec(hdr *GGUFHeader, spec GenericWeightPlanSpec) (mapped int, unmapped []string, missing []string, rankErrs []string) {
	type ruleLayerKey struct {
		ruleIdx int
		layer   int
	}
	matchedHits := make(map[ruleLayerKey]int)

	for _, ti := range hdr.Tensors {
		idx, rule, layer, ok := matchRuleSpec(spec.Rules, ti.Name)
		if !ok {
			if spec.RejectUnmatched {
				unmapped = append(unmapped, ti.Name)
			}
			continue
		}
		rank := len(ti.Dims)
		if (rule.MinRank > 0 && rank < rule.MinRank) || (rule.MaxRank > 0 && rank > rule.MaxRank) {
			rankErrs = append(rankErrs, fmt.Sprintf("%s rank=%d want [%d,%d]", ti.Name, rank, rule.MinRank, rule.MaxRank))
			continue
		}
		matchedHits[ruleLayerKey{ruleIdx: idx, layer: layer}]++
		mapped++
	}

	for idx, r := range spec.Rules {
		if !r.Required {
			continue
		}
		isLayerScoped := r.LayerScoped || strings.Contains(r.Pattern, "{layer}")
		if !isLayerScoped {
			if matchedHits[ruleLayerKey{ruleIdx: idx, layer: -1}] == 0 {
				missing = append(missing, r.Pattern)
			}
			continue
		}
		start, end := 0, spec.NumLayers
		if r.LayerEnd > r.LayerStart {
			start, end = r.LayerStart, r.LayerEnd
		}
		for l := start; l < end; l++ {
			if matchedHits[ruleLayerKey{ruleIdx: idx, layer: l}] == 0 {
				missing = append(missing, strings.ReplaceAll(r.Pattern, "{layer}", strconv.Itoa(l)))
			}
		}
	}

	sort.Strings(unmapped)
	sort.Strings(missing)
	sort.Strings(rankErrs)
	return mapped, unmapped, missing, rankErrs
}

func parseGGUFLayerIndex(name string) int {
	if !strings.HasPrefix(name, "blk.") {
		return -1
	}
	rest := strings.TrimPrefix(name, "blk.")
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return -1
	}
	n, err := strconv.Atoi(rest[:dot])
	if err != nil || n < 0 {
		return -1
	}
	return n
}

func matchRuleSpec(rules []GenericTensorRuleSpec, tensorName string) (int, GenericTensorRuleSpec, int, bool) {
	layer := parseGGUFLayerIndex(tensorName)
	for i, r := range rules {
		isLayerScoped := r.LayerScoped || strings.Contains(r.Pattern, "{layer}")
		if isLayerScoped {
			if layer < 0 || (r.LayerEnd > r.LayerStart && (layer < r.LayerStart || layer >= r.LayerEnd)) {
				continue
			}
			expanded := strings.ReplaceAll(r.Pattern, "{layer}", strconv.Itoa(layer))
			if wildcardPatternMatch(expanded, tensorName) {
				return i, r, layer, true
			}
			continue
		}
		if wildcardPatternMatch(r.Pattern, tensorName) {
			return i, r, -1, true
		}
	}
	return -1, GenericTensorRuleSpec{}, -1, false
}

func wildcardPatternMatch(pattern, s string) bool {
	if !strings.Contains(pattern, "*") {
		return pattern == s
	}
	parts := strings.Split(pattern, "*")
	if !strings.HasPrefix(s, parts[0]) {
		return false
	}
	s = s[len(parts[0]):]
	last := parts[len(parts)-1]
	if !strings.HasSuffix(s, last) {
		return false
	}
	s = s[:len(s)-len(last)]
	for _, part := range parts[1 : len(parts)-1] {
		idx := strings.Index(s, part)
		if idx < 0 {
			return false
		}
		s = s[idx+len(part):]
	}
	return true
}

func attachGGUFGraphAliases(g *modelgraph.Graph) {
	roleToGGUF := map[string]string{
		"embed_tokens.weight":                   "token_embd.weight",
		"final_norm.weight":                     "output_norm.weight",
		"lm_head.weight":                        "output.weight",
		"input_layernorm.weight":                "blk.{layer}.attn_norm.weight",
		"post_attention_layernorm.weight":       "blk.{layer}.ffn_norm.weight",
		"self_attn.q_proj.weight":               "blk.{layer}.attn_q.weight",
		"self_attn.k_proj.weight":               "blk.{layer}.attn_k.weight",
		"self_attn.v_proj.weight":               "blk.{layer}.attn_v.weight",
		"self_attn.o_proj.weight":               "blk.{layer}.attn_output.weight",
		"self_attn.q_norm.weight":               "blk.{layer}.attn_q_norm.weight",
		"self_attn.k_norm.weight":               "blk.{layer}.attn_k_norm.weight",
		"self_attn.q_proj.bias":                 "blk.{layer}.attn_q.bias",
		"self_attn.k_proj.bias":                 "blk.{layer}.attn_k.bias",
		"self_attn.v_proj.bias":                 "blk.{layer}.attn_v.bias",
		"self_attn.o_proj.bias":                 "blk.{layer}.attn_output.bias",
		"self_attn.kv_a_proj_with_mqa.weight":   "blk.{layer}.attn_kv_a_mqa.weight",
		"self_attn.kv_a_layernorm.weight":       "blk.{layer}.attn_kv_a_norm.weight",
		"self_attn.kv_b_proj.weight":            "blk.{layer}.attn_kv_b.weight",
		"self_attn.q_a_proj.weight":             "blk.{layer}.attn_q_a.weight",
		"self_attn.q_a_layernorm.weight":        "blk.{layer}.attn_q_a_norm.weight",
		"self_attn.q_b_proj.weight":             "blk.{layer}.attn_q_b.weight",
		"mlp.gate_proj.weight":                  "blk.{layer}.ffn_gate.weight",
		"mlp.up_proj.weight":                    "blk.{layer}.ffn_up.weight",
		"mlp.down_proj.weight":                  "blk.{layer}.ffn_down.weight",
		"mlp.gate.weight":                       "blk.{layer}.ffn_gate_inp.weight",
		"mlp.experts.{expert}.gate_proj.weight": "blk.{layer}.ffn_gate.{expert}.weight",
		"mlp.experts.{expert}.up_proj.weight":   "blk.{layer}.ffn_up.{expert}.weight",
		"mlp.experts.{expert}.down_proj.weight": "blk.{layer}.ffn_down.{expert}.weight",
		"mlp.shared_expert.gate_proj.weight":    "blk.{layer}.ffn_gate_shexp.weight",
		"mlp.shared_expert.up_proj.weight":      "blk.{layer}.ffn_up_shexp.weight",
		"mlp.shared_expert.down_proj.weight":    "blk.{layer}.ffn_down_shexp.weight",
		"linear_attn.q_proj.weight":             "blk.{layer}.linear_attn.q_proj.weight",
		"linear_attn.k_proj.weight":             "blk.{layer}.linear_attn.k_proj.weight",
		"linear_attn.v_proj.weight":             "blk.{layer}.linear_attn.v_proj.weight",
		"linear_attn.g_proj.weight":             "blk.{layer}.linear_attn.g_proj.weight",
		"linear_attn.b_proj.weight":             "blk.{layer}.linear_attn.b_proj.weight",
		"linear_attn.a_proj.weight":             "blk.{layer}.linear_attn.a_proj.weight",
		"linear_attn.o_proj.weight":             "blk.{layer}.linear_attn.o_proj.weight",
		"linear_attn.norm.weight":               "blk.{layer}.linear_attn.norm.weight",
	}
	for i := range g.TensorBindings {
		b := &g.TensorBindings[i]
		if alias, ok := roleToGGUF[b.Role]; ok {
			b.Aliases = appendUnique(b.Aliases, alias)
		}
	}
}

func ParseGGUFHeader(path string) (*GGUFHeader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 64*1024)

	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return nil, fmt.Errorf("read magic: %w", err)
	}
	if string(magic[:]) != "GGUF" {
		return nil, fmt.Errorf("invalid GGUF magic %q", string(magic[:]))
	}
	var version uint32
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return nil, fmt.Errorf("read version: %w", err)
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("unsupported GGUF version %d", version)
	}
	var tensorCount, kvCount uint64
	if err := binary.Read(r, binary.LittleEndian, &tensorCount); err != nil {
		return nil, fmt.Errorf("read tensor count: %w", err)
	}
	if err := binary.Read(r, binary.LittleEndian, &kvCount); err != nil {
		return nil, fmt.Errorf("read kv count: %w", err)
	}

	hdr := &GGUFHeader{
		Version: version,
		Tensors: make([]GGUFHeaderTensor, 0, tensorCount),
	}

	for i := uint64(0); i < kvCount; i++ {
		key, err := readGGUFStr(r)
		if err != nil {
			return nil, fmt.Errorf("read kv[%d] key: %w", i, err)
		}
		var vtype uint32
		if err := binary.Read(r, binary.LittleEndian, &vtype); err != nil {
			return nil, fmt.Errorf("read kv[%d] type: %w", i, err)
		}
		if key == "general.architecture" && vtype == 8 {
			val, err := readGGUFStr(r)
			if err != nil {
				return nil, fmt.Errorf("read general.architecture: %w", err)
			}
			hdr.Arch = val
			continue
		}
		if err := skipGGUFValue(r, vtype); err != nil {
			return nil, fmt.Errorf("skip kv[%d] (%s): %w", i, key, err)
		}
	}

	for i := uint64(0); i < tensorCount; i++ {
		name, err := readGGUFStr(r)
		if err != nil {
			return nil, fmt.Errorf("read tensor[%d] name: %w", i, err)
		}
		var nDims uint32
		if err := binary.Read(r, binary.LittleEndian, &nDims); err != nil {
			return nil, fmt.Errorf("read tensor[%d] ndims: %w", i, err)
		}
		dims := make([]uint64, nDims)
		for d := uint32(0); d < nDims; d++ {
			if err := binary.Read(r, binary.LittleEndian, &dims[d]); err != nil {
				return nil, fmt.Errorf("read tensor[%d] dim[%d]: %w", i, d, err)
			}
		}
		var tid uint32
		if err := binary.Read(r, binary.LittleEndian, &tid); err != nil {
			return nil, fmt.Errorf("read tensor[%d] type: %w", i, err)
		}
		var offset uint64
		if err := binary.Read(r, binary.LittleEndian, &offset); err != nil {
			return nil, fmt.Errorf("read tensor[%d] offset: %w", i, err)
		}
		hdr.Tensors = append(hdr.Tensors, GGUFHeaderTensor{
			Name:   name,
			Dims:   dims,
			TypeID: tid,
		})
	}
	return hdr, nil
}

func readGGUFStr(r io.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<20 {
		return "", fmt.Errorf("gguf string too large (%d)", n)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r, b); err != nil {
		return "", err
	}
	return string(b), nil
}

func skipGGUFValue(r io.Reader, vtype uint32) error {
	switch vtype {
	case 0, 1, 7:
		_, err := io.CopyN(io.Discard, r, 1)
		return err
	case 2, 3:
		_, err := io.CopyN(io.Discard, r, 2)
		return err
	case 4, 5, 6:
		_, err := io.CopyN(io.Discard, r, 4)
		return err
	case 10, 11, 12:
		_, err := io.CopyN(io.Discard, r, 8)
		return err
	case 8:
		_, err := readGGUFStr(r)
		return err
	case 9:
		var elemType uint32
		var count uint64
		if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
			return err
		}
		if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
			return err
		}
		for i := uint64(0); i < count; i++ {
			if err := skipGGUFValue(r, elemType); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("unsupported gguf value type %d", vtype)
	}
}
