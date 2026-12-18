package modelgraph

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"

	"firstfoundation.si/trantor/internal/modeldescriptor"
)

const Schema = "trantor.model-graph/v1"

type OpKind string

const (
	OpEmbed    OpKind = "embed"
	OpNorm     OpKind = "norm"
	OpQKVProj  OpKind = "qkv_proj"
	OpRoPE     OpKind = "rope"
	OpAttn     OpKind = "attn"
	OpGDN      OpKind = "gdn"
	OpMLA      OpKind = "mla"
	OpMoE      OpKind = "moe"
	OpDenseMLP OpKind = "dense_mlp"
	OpResidual OpKind = "residual"
	OpLMHead   OpKind = "lm_head"
)

type ScheduleMode string

const (
	ScheduleUniform ScheduleMode = "uniform"
	SchedulePattern ScheduleMode = "pattern"
	ScheduleLoop    ScheduleMode = "loop"
)

type Dimensions struct {
	VocabSize                    int     `json:"vocab_size"`
	HiddenSize                   int     `json:"hidden_size"`
	NumLayers                    int     `json:"num_layers"`
	NumHeads                     int     `json:"num_heads"`
	NumKVHeads                   int     `json:"num_kv_heads"`
	HeadDim                      int     `json:"head_dim"`
	IntermediateSize             int     `json:"intermediate_size"`
	MoEIntermediateSize          int     `json:"moe_intermediate_size,omitempty"`
	NumExperts                   int     `json:"num_experts,omitempty"`
	NumExpertsPerTok             int     `json:"num_experts_per_tok,omitempty"`
	SharedExpertIntermediateSize int     `json:"shared_expert_intermediate_size,omitempty"`
	LinearNumKeyHeads            int     `json:"linear_num_key_heads,omitempty"`
	LinearNumValueHeads          int     `json:"linear_num_value_heads,omitempty"`
	LinearKeyHeadDim             int     `json:"linear_key_head_dim,omitempty"`
	LinearValueHeadDim           int     `json:"linear_value_head_dim,omitempty"`
	SlidingWindow                int     `json:"sliding_window,omitempty"`
	RoPETheta                    float64 `json:"rope_theta,omitempty"`
	PartialRotaryFactor          float64 `json:"partial_rotary_factor,omitempty"`
	RMSEps                       float64 `json:"rms_eps,omitempty"`
}

type EmbedSpec struct {
	WeightRole string  `json:"weight_role"`
	Scale      float64 `json:"scale,omitempty"`
}

type LMHeadSpec struct {
	WeightRole     string `json:"weight_role"`
	TiedEmbeddings bool   `json:"tied_embeddings,omitempty"`
}

type NormOp struct {
	Type       string  `json:"type"`
	Eps        float64 `json:"eps,omitempty"`
	WeightRole string  `json:"weight_role"`
	BiasRole   string  `json:"bias_role,omitempty"`
	UnitOffset bool    `json:"unit_offset,omitempty"`
}

type QKVProjOp struct {
	QRole        string `json:"q_role"`
	KRole        string `json:"k_role"`
	VRole        string `json:"v_role"`
	ORole        string `json:"o_role"`
	FusedQKVRole string `json:"fused_qkv_role,omitempty"`
	HasBias      bool   `json:"has_bias,omitempty"`
	QKNorm       bool   `json:"qk_norm,omitempty"`
	QNormRole    string `json:"q_norm_role,omitempty"`
	KNormRole    string `json:"k_norm_role,omitempty"`
}

type RoPEOp struct {
	Theta               float64 `json:"theta,omitempty"`
	PartialRotaryFactor float64 `json:"partial_rotary_factor,omitempty"`
	Interleaved         bool    `json:"interleaved,omitempty"`
}

type AttnOp struct {
	Causal        bool    `json:"causal"`
	SlidingWindow int     `json:"sliding_window,omitempty"`
	Scale         float64 `json:"scale,omitempty"`
	LogitCap      float64 `json:"logit_cap,omitempty"`
}

type GDNOp struct {
	QRole          string `json:"q_role"`
	KRole          string `json:"k_role"`
	VRole          string `json:"v_role"`
	GateRole       string `json:"gate_role"`
	BetaRole       string `json:"beta_role"`
	DecayRole      string `json:"decay_role"`
	ORole          string `json:"o_role"`
	NormRole       string `json:"norm_role,omitempty"`
	ConvKernelSize int    `json:"conv_kernel_size,omitempty"`
}

type MLAOp struct {
	KVLoRARank    int `json:"kv_lora_rank"`
	QLoRARank     int `json:"q_lora_rank,omitempty"`
	QKRopeHeadDim int `json:"qk_rope_head_dim"`
	QKNopeHeadDim int `json:"qk_nope_head_dim"`
	VHeadDim      int `json:"v_head_dim"`
}

type MoEOp struct {
	RouterRole     string `json:"router_role"`
	NumExperts     int    `json:"num_experts"`
	TopK           int    `json:"top_k"`
	GateRole       string `json:"gate_role"`
	UpRole         string `json:"up_role"`
	DownRole       string `json:"down_role"`
	Activation     string `json:"activation"`
	NormTopKProb   bool   `json:"norm_topk_prob,omitempty"`
	SharedGateRole string `json:"shared_gate_role,omitempty"`
	SharedUpRole   string `json:"shared_up_role,omitempty"`
	SharedDownRole string `json:"shared_down_role,omitempty"`
}

type DenseMLPOp struct {
	GateRole   string `json:"gate_role,omitempty"`
	UpRole     string `json:"up_role"`
	DownRole   string `json:"down_role"`
	Activation string `json:"activation"`
}

type ResidualOp struct {
	SaveAnchor string  `json:"save_anchor,omitempty"`
	AddFrom    string  `json:"add_from,omitempty"`
	Scale      float64 `json:"scale,omitempty"`
}

type OpSpec struct {
	Kind     OpKind      `json:"kind"`
	Name     string      `json:"name"`
	Norm     *NormOp     `json:"norm,omitempty"`
	QKV      *QKVProjOp  `json:"qkv,omitempty"`
	RoPE     *RoPEOp     `json:"rope,omitempty"`
	Attn     *AttnOp     `json:"attn,omitempty"`
	GDN      *GDNOp      `json:"gdn,omitempty"`
	MLA      *MLAOp      `json:"mla,omitempty"`
	MoE      *MoEOp      `json:"moe,omitempty"`
	MLP      *DenseMLPOp `json:"mlp,omitempty"`
	Residual *ResidualOp `json:"residual,omitempty"`
}

type BlockSpec struct {
	Ops []OpSpec `json:"ops"`
}

type LoopSchedule struct {
	PreludeLayers     []int   `json:"prelude_layers,omitempty"`
	CoreLayers        []int   `json:"core_layers"`
	CodaLayers        []int   `json:"coda_layers,omitempty"`
	RepeatCount       int     `json:"repeat_count"`
	PreludeBlock      string  `json:"prelude_block,omitempty"`
	CoreBlock         string  `json:"core_block"`
	CodaBlock         string  `json:"coda_block,omitempty"`
	LoopResidualScale float64 `json:"loop_residual_scale,omitempty"`
}

type LayerSchedule struct {
	Mode         ScheduleMode  `json:"mode"`
	DefaultBlock string        `json:"default_block,omitempty"`
	LayerBlocks  []string      `json:"layer_blocks,omitempty"`
	Loop         *LoopSchedule `json:"loop,omitempty"`
}

type ScheduledStep struct {
	StepIndex       int    `json:"step_index"`
	LayerIndex      int    `json:"layer_index"`
	LoopIter        int    `json:"loop_iter"`
	BlockName       string `json:"block_name"`
	StateProducerID string `json:"state_producer_id"`
}

type TensorBinding struct {
	Role        string   `json:"role"`
	Canonical   string   `json:"canonical"`
	Aliases     []string `json:"aliases,omitempty"`
	Scope       string   `json:"scope"`
	BlockFilter string   `json:"block_filter,omitempty"`
	Optional    bool     `json:"optional,omitempty"`
	FusedSplit  []int    `json:"fused_split,omitempty"`
}

type Graph struct {
	Schema         string                          `json:"schema"`
	ID             string                          `json:"id"`
	Family         string                          `json:"family"`
	Revision       string                          `json:"revision,omitempty"`
	Dimensions     Dimensions                      `json:"dimensions"`
	Embedding      EmbedSpec                       `json:"embedding"`
	Blocks         map[string]BlockSpec            `json:"blocks"`
	Schedule       LayerSchedule                   `json:"schedule"`
	FinalNorm      NormOp                          `json:"final_norm"`
	LMHead         LMHeadSpec                      `json:"lm_head"`
	TensorBindings []TensorBinding                 `json:"tensor_bindings"`
	StateContracts []modeldescriptor.StateContract `json:"state_contracts,omitempty"`
}

func ParseJSON(data []byte) (*Graph, error) {
	var g Graph
	if err := json.Unmarshal(data, &g); err != nil {
		return nil, fmt.Errorf("modelgraph: parse json: %w", err)
	}
	return &g, nil
}

func (g *Graph) MarshalJSONIndent() ([]byte, error) {
	return json.MarshalIndent(g, "", "  ")
}

func ExpandLayerSchedule(g *Graph) ([]ScheduledStep, error) {
	if g == nil {
		return nil, fmt.Errorf("modelgraph: nil graph")
	}
	var steps []ScheduledStep
	switch g.Schedule.Mode {
	case ScheduleUniform:
		if g.Schedule.DefaultBlock == "" {
			return nil, fmt.Errorf("modelgraph: uniform schedule requires default_block")
		}
		for l := 0; l < g.Dimensions.NumLayers; l++ {
			steps = append(steps, ScheduledStep{
				StepIndex:       l,
				LayerIndex:      l,
				LoopIter:        0,
				BlockName:       g.Schedule.DefaultBlock,
				StateProducerID: fmt.Sprintf("layer.%d", l),
			})
		}
	case SchedulePattern:
		if len(g.Schedule.LayerBlocks) != g.Dimensions.NumLayers {
			return nil, fmt.Errorf("modelgraph: pattern schedule length %d != num_layers %d", len(g.Schedule.LayerBlocks), g.Dimensions.NumLayers)
		}
		for l, blk := range g.Schedule.LayerBlocks {
			steps = append(steps, ScheduledStep{
				StepIndex:       l,
				LayerIndex:      l,
				LoopIter:        0,
				BlockName:       blk,
				StateProducerID: fmt.Sprintf("layer.%d", l),
			})
		}
	case ScheduleLoop:
		ls := g.Schedule.Loop
		if ls == nil {
			return nil, fmt.Errorf("modelgraph: loop schedule requires loop spec")
		}
		if ls.RepeatCount <= 0 {
			return nil, fmt.Errorf("modelgraph: loop repeat_count must be > 0, got %d", ls.RepeatCount)
		}
		if len(ls.CoreLayers) == 0 {
			return nil, fmt.Errorf("modelgraph: loop schedule requires non-empty core_layers")
		}
		stepIdx := 0
		for _, l := range ls.PreludeLayers {
			blk := ls.PreludeBlock
			if blk == "" {
				blk = ls.CoreBlock
			}
			steps = append(steps, ScheduledStep{
				StepIndex:       stepIdx,
				LayerIndex:      l,
				LoopIter:        0,
				BlockName:       blk,
				StateProducerID: fmt.Sprintf("layer.%d.prelude", l),
			})
			stepIdx++
		}
		for iter := 0; iter < ls.RepeatCount; iter++ {
			for _, l := range ls.CoreLayers {
				steps = append(steps, ScheduledStep{
					StepIndex:       stepIdx,
					LayerIndex:      l,
					LoopIter:        iter,
					BlockName:       ls.CoreBlock,
					StateProducerID: fmt.Sprintf("layer.%d.loop.%d", l, iter),
				})
				stepIdx++
			}
		}
		for _, l := range ls.CodaLayers {
			blk := ls.CodaBlock
			if blk == "" {
				blk = ls.CoreBlock
			}
			steps = append(steps, ScheduledStep{
				StepIndex:       stepIdx,
				LayerIndex:      l,
				LoopIter:        0,
				BlockName:       blk,
				StateProducerID: fmt.Sprintf("layer.%d.coda", l),
			})
			stepIdx++
		}
	default:
		return nil, fmt.Errorf("modelgraph: unknown schedule mode %q", g.Schedule.Mode)
	}
	return steps, nil
}

func Digest(g *Graph) (string, error) {
	if g == nil {
		return "", fmt.Errorf("modelgraph: nil graph")
	}
	cp := *g
	if len(cp.TensorBindings) > 0 {
		tb := make([]TensorBinding, len(cp.TensorBindings))
		for i, b := range cp.TensorBindings {
			b.Aliases = append([]string(nil), b.Aliases...)
			b.FusedSplit = append([]int(nil), b.FusedSplit...)
			tb[i] = b
		}
		sort.Slice(tb, func(i, j int) bool {
			if tb[i].Scope != tb[j].Scope {
				return tb[i].Scope < tb[j].Scope
			}
			if tb[i].BlockFilter != tb[j].BlockFilter {
				return tb[i].BlockFilter < tb[j].BlockFilter
			}
			if tb[i].Role != tb[j].Role {
				return tb[i].Role < tb[j].Role
			}
			return tb[i].Canonical < tb[j].Canonical
		})
		cp.TensorBindings = tb
	}
	if len(cp.StateContracts) > 0 {
		norm, err := modeldescriptor.NormalizeStateContracts(cp.StateContracts)
		if err != nil {
			return "", err
		}
		cp.StateContracts = norm
	}
	raw, err := json.Marshal(cp)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}
