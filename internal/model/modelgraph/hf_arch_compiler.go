package modelgraph

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"time"
)

type HFArchClass string

const (
	ArchClassLlamaGQA      HFArchClass = "llama_gqa"
	ArchClassQwenQKNorm    HFArchClass = "qwen_qknorm"
	ArchClassGemmaSWAGeGLU HFArchClass = "gemma_swa_geglu"
	ArchClassMoE           HFArchClass = "moe"
	ArchClassMLA           HFArchClass = "mla"
	ArchClassGDNRecurrent  HFArchClass = "gdn_recurrent"
)

type HFCompileResult struct {
	Graph          *Graph
	ArchClass      HFArchClass
	Traits         []string
	CompileLatency time.Duration
}

type hfRawConfig struct {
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
	NSharedExperts               int             `json:"n_shared_experts"`
	NormTopKProb                 *bool           `json:"norm_topk_prob"`
	HiddenAct                    string          `json:"hidden_act"`
	HiddenActivation             string          `json:"hidden_activation"`
	QKNorm                       bool            `json:"qk_norm"`
	UseQKNorm                    bool            `json:"use_qk_norm"`
	QKLayernorm                  bool            `json:"qk_layernorm"`
	AttentionBias                bool            `json:"attention_bias"`
	QKVBias                      bool            `json:"qkv_bias"`
	SlidingWindow                int             `json:"sliding_window"`
	LogitSoftcapping             float64         `json:"attn_logit_softcapping"`
	QueryPreAttnScalar           float64         `json:"query_pre_attn_scalar"`
	RMSNormUnitOffset            bool            `json:"rms_norm_unit_offset"`
	UnitOffsetNorm               bool            `json:"unit_offset_norm"`
	ScaleEmbeddings              bool            `json:"scale_embeddings"`
	EmbedScale                   float64         `json:"embed_scale"`
	KVLoRARank                   int             `json:"kv_lora_rank"`
	QLoRARank                    int             `json:"q_lora_rank"`
	QKRopeHeadDim                int             `json:"qk_rope_head_dim"`
	QKNopeHeadDim                int             `json:"qk_nope_head_dim"`
	VHeadDim                     int             `json:"v_head_dim"`
	LinearNumKeyHeads            int             `json:"linear_num_key_heads"`
	LinearNumValueHeads          int             `json:"linear_num_value_heads"`
	LinearKeyHeadDim             int             `json:"linear_key_head_dim"`
	LinearValueHeadDim           int             `json:"linear_value_head_dim"`
	LayerTypes                   []string        `json:"layer_types"`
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
	LoopResidualScale            float64         `json:"loop_residual_scale"`
	TextConfig                   json.RawMessage `json:"text_config"`
}

func parseHFRawConfig(cfgJSON []byte) (hfRawConfig, error) {
	if len(cfgJSON) == 0 {
		return hfRawConfig{}, fmt.Errorf("modelgraph: empty HF config")
	}
	var top hfRawConfig
	if err := json.Unmarshal(cfgJSON, &top); err != nil {
		return hfRawConfig{}, fmt.Errorf("modelgraph: parse HF config: %w", err)
	}
	if len(top.TextConfig) > 0 && string(top.TextConfig) != "null" {
		var sub hfRawConfig
		if err := json.Unmarshal(top.TextConfig, &sub); err != nil {
			return hfRawConfig{}, fmt.Errorf("modelgraph: parse text_config: %w", err)
		}
		mergeHFRawConfig(&top, &sub)
	}
	return top, nil
}

func mergeHFRawConfig(dst, sub *hfRawConfig) {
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
	if sub.NSharedExperts > 0 {
		dst.NSharedExperts = sub.NSharedExperts
	}
	if sub.NormTopKProb != nil {
		dst.NormTopKProb = sub.NormTopKProb
	}
	if sub.HiddenAct != "" {
		dst.HiddenAct = sub.HiddenAct
	}
	if sub.HiddenActivation != "" {
		dst.HiddenActivation = sub.HiddenActivation
	}
	if sub.QKNorm {
		dst.QKNorm = true
	}
	if sub.UseQKNorm {
		dst.UseQKNorm = true
	}
	if sub.QKLayernorm {
		dst.QKLayernorm = true
	}
	if sub.AttentionBias {
		dst.AttentionBias = true
	}
	if sub.QKVBias {
		dst.QKVBias = true
	}
	if sub.SlidingWindow > 0 {
		dst.SlidingWindow = sub.SlidingWindow
	}
	if sub.LogitSoftcapping > 0 {
		dst.LogitSoftcapping = sub.LogitSoftcapping
	}
	if sub.QueryPreAttnScalar > 0 {
		dst.QueryPreAttnScalar = sub.QueryPreAttnScalar
	}
	if sub.RMSNormUnitOffset {
		dst.RMSNormUnitOffset = true
	}
	if sub.UnitOffsetNorm {
		dst.UnitOffsetNorm = true
	}
	if sub.ScaleEmbeddings {
		dst.ScaleEmbeddings = true
	}
	if sub.EmbedScale > 0 {
		dst.EmbedScale = sub.EmbedScale
	}
	if sub.KVLoRARank > 0 {
		dst.KVLoRARank = sub.KVLoRARank
	}
	if sub.QLoRARank > 0 {
		dst.QLoRARank = sub.QLoRARank
	}
	if sub.QKRopeHeadDim > 0 {
		dst.QKRopeHeadDim = sub.QKRopeHeadDim
	}
	if sub.QKNopeHeadDim > 0 {
		dst.QKNopeHeadDim = sub.QKNopeHeadDim
	}
	if sub.VHeadDim > 0 {
		dst.VHeadDim = sub.VHeadDim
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
	if sub.LoopResidualScale > 0 {
		dst.LoopResidualScale = sub.LoopResidualScale
	}
}

func firstPos(vals ...int) int {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

func sanitizeFamilyName(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		}
	}
	out := strings.Trim(b.String(), "-_")
	if out == "" {
		return "unseen_model"
	}
	return out
}

func isLinearLayerKind(lt string) bool {
	s := strings.ToLower(strings.TrimSpace(lt))
	return strings.Contains(s, "linear") ||
		strings.Contains(s, "gdn") ||
		strings.Contains(s, "deltanet") ||
		strings.Contains(s, "mamba") ||
		strings.Contains(s, "ssm")
}

func isSlidingLayerKind(lt string) bool {
	s := strings.ToLower(strings.TrimSpace(lt))
	return strings.Contains(s, "sliding") || strings.Contains(s, "swa") || strings.Contains(s, "local")
}

func CompileHFConfigToGraph(cfgJSON []byte, familyOverride string) (*HFCompileResult, error) {
	start := time.Now()
	cfg, err := parseHFRawConfig(cfgJSON)
	if err != nil {
		return nil, err
	}

	numLayers := firstPos(cfg.NumHiddenLayers, cfg.NumLayers, cfg.NLayer)
	numHeads := firstPos(cfg.NumAttentionHeads, cfg.NHead)
	numKVHeads := firstPos(cfg.NumKeyValueHeads, numHeads)
	headDim := cfg.HeadDim
	if headDim <= 0 && cfg.HiddenSize > 0 && numHeads > 0 {
		headDim = cfg.HiddenSize / numHeads
	}
	if headDim <= 0 && cfg.VHeadDim > 0 {
		headDim = cfg.VHeadDim
	}

	numExperts := firstPos(cfg.NumExperts, cfg.NumLocalExperts, cfg.NRoutedExperts)
	numExpertsPerTok := cfg.NumExpertsPerTok
	if numExperts > 0 && numExpertsPerTok <= 0 {
		numExpertsPerTok = min(2, numExperts)
	}
	hasSharedExpert := cfg.SharedExpertIntermediateSize > 0 || cfg.NSharedExperts > 0

	eps := cfg.RMSNormEps
	if eps == 0 {
		eps = cfg.LayerNormEps
	}
	if eps == 0 {
		eps = 1e-6
	}
	theta := cfg.RoPETheta
	if theta == 0 {
		theta = 10000.0
	}
	inter := cfg.IntermediateSize
	if inter <= 0 && cfg.MoEIntermediateSize <= 0 && cfg.HiddenSize > 0 {
		inter = 4 * cfg.HiddenSize
	}

	rawAct := strings.ToLower(strings.TrimSpace(cfg.HiddenActivation))
	if rawAct == "" {
		rawAct = strings.ToLower(strings.TrimSpace(cfg.HiddenAct))
	}
	mlpAct := "swiglu"
	isGeGLU := false
	if strings.Contains(rawAct, "gelu") {
		mlpAct = "geglu"
		isGeGLU = true
	}

	isQKNorm := cfg.QKNorm || cfg.UseQKNorm || cfg.QKLayernorm
	hasQKVProjBias := cfg.AttentionBias || cfg.QKVBias
	unitOffset := cfg.RMSNormUnitOffset || cfg.UnitOffsetNorm
	isMLA := cfg.KVLoRARank > 0
	isMoE := numExperts > 0
	hasLinearLayers := cfg.LinearNumKeyHeads > 0
	hasSlidingTypes := false
	for _, lt := range cfg.LayerTypes {
		if isLinearLayerKind(lt) {
			hasLinearLayers = true
		}
		if isSlidingLayerKind(lt) {
			hasSlidingTypes = true
		}
	}
	isSWA := cfg.SlidingWindow > 0 || hasSlidingTypes
	repeatCount := max(cfg.NumLoops, max(cfg.LoopRepeatCount, cfg.RecurrentDepth))
	isLoop := repeatCount > 1

	var traits []string
	if isMLA {
		traits = append(traits, "mla")
	} else if hasLinearLayers {
		traits = append(traits, "gdn")
	} else {
		traits = append(traits, "gqa")
	}
	if isQKNorm {
		traits = append(traits, "qk_norm")
	}
	if hasQKVProjBias {
		traits = append(traits, "attn_bias")
	}
	if isSWA {
		traits = append(traits, "swa")
	}
	if isGeGLU {
		traits = append(traits, "geglu")
	} else {
		traits = append(traits, "swiglu")
	}
	if unitOffset {
		traits = append(traits, "unit_offset_norm")
	}
	if isMoE {
		traits = append(traits, "moe")
	}
	if isLoop {
		traits = append(traits, "loop")
	}

	archClass := ArchClassLlamaGQA
	switch {
	case hasLinearLayers || isLoop:
		archClass = ArchClassGDNRecurrent
	case isMLA:
		archClass = ArchClassMLA
	case isMoE:
		archClass = ArchClassMoE
	case isSWA || isGeGLU:
		archClass = ArchClassGemmaSWAGeGLU
	case isQKNorm:
		archClass = ArchClassQwenQKNorm
	}

	family := strings.TrimSpace(familyOverride)
	if family == "" {
		if cfg.ModelType != "" {
			family = sanitizeFamilyName(cfg.ModelType)
		} else if len(cfg.Architectures) > 0 {
			family = sanitizeFamilyName(cfg.Architectures[0])
		} else {
			family = string(archClass)
		}
	}

	dims := Dimensions{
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
		RoPETheta:                    theta,
		PartialRotaryFactor:          cfg.PartialRotaryFactor,
		RMSEps:                       eps,
	}

	embedScale := cfg.EmbedScale
	if embedScale == 0 && cfg.ScaleEmbeddings && cfg.HiddenSize > 0 {
		embedScale = math.Sqrt(float64(cfg.HiddenSize))
	}

	attnScale := 0.0
	if cfg.QueryPreAttnScalar > 0 {
		attnScale = 1.0 / math.Sqrt(cfg.QueryPreAttnScalar)
	}

	normTopK := true
	if cfg.NormTopKProb != nil {
		normTopK = *cfg.NormTopKProb
	}

	buildFFNOp := func() OpSpec {
		if isMoE {
			op := &MoEOp{
				RouterRole:   "mlp.gate.weight",
				NumExperts:   numExperts,
				TopK:         numExpertsPerTok,
				GateRole:     "mlp.experts.{expert}.gate_proj.weight",
				UpRole:       "mlp.experts.{expert}.up_proj.weight",
				DownRole:     "mlp.experts.{expert}.down_proj.weight",
				Activation:   mlpAct,
				NormTopKProb: normTopK,
			}
			if hasSharedExpert {
				op.SharedGateRole = "mlp.shared_expert.gate_proj.weight"
				op.SharedUpRole = "mlp.shared_expert.up_proj.weight"
				op.SharedDownRole = "mlp.shared_expert.down_proj.weight"
			}
			return OpSpec{Kind: OpMoE, Name: "moe", MoE: op}
		}
		return OpSpec{
			Kind: OpDenseMLP,
			Name: "mlp",
			MLP: &DenseMLPOp{
				GateRole:   "mlp.gate_proj.weight",
				UpRole:     "mlp.up_proj.weight",
				DownRole:   "mlp.down_proj.weight",
				Activation: mlpAct,
			},
		}
	}

	buildFFNBindings := func(blockFilter string) []TensorBinding {
		if isMoE {
			return moeBindings(blockFilter, hasSharedExpert)
		}
		return denseMLPBindings(blockFilter)
	}

	buildGQABlock := func(windowSize int) BlockSpec {
		qkv := &QKVProjOp{
			QRole:   "self_attn.q_proj.weight",
			KRole:   "self_attn.k_proj.weight",
			VRole:   "self_attn.v_proj.weight",
			ORole:   "self_attn.o_proj.weight",
			HasBias: hasQKVProjBias,
			QKNorm:  isQKNorm,
		}
		if isQKNorm {
			qkv.QNormRole = "self_attn.q_norm.weight"
			qkv.KNormRole = "self_attn.k_norm.weight"
		}
		ops := []OpSpec{
			{Kind: OpResidual, Name: "save_attn", Residual: &ResidualOp{SaveAnchor: "attn_in"}},
			{Kind: OpNorm, Name: "input_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "input_layernorm.weight", UnitOffset: unitOffset}},
			{Kind: OpQKVProj, Name: "qkv", QKV: qkv},
			{Kind: OpRoPE, Name: "rope", RoPE: &RoPEOp{Theta: theta, PartialRotaryFactor: dims.PartialRotaryFactor}},
			{Kind: OpAttn, Name: "attn", Attn: &AttnOp{Causal: true, SlidingWindow: windowSize, Scale: attnScale, LogitCap: cfg.LogitSoftcapping}},
			{Kind: OpResidual, Name: "add_attn", Residual: &ResidualOp{AddFrom: "attn_in", Scale: 1.0}},
			{Kind: OpResidual, Name: "save_ffn", Residual: &ResidualOp{SaveAnchor: "ffn_in"}},
			{Kind: OpNorm, Name: "post_attn_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "post_attention_layernorm.weight", UnitOffset: unitOffset}},
			buildFFNOp(),
			{Kind: OpResidual, Name: "add_ffn", Residual: &ResidualOp{AddFrom: "ffn_in", Scale: 1.0}},
		}
		return BlockSpec{Ops: ops}
	}

	buildGQABindings := func(blockFilter string) []TensorBinding {
		out := gqaLayerBindings(blockFilter)
		if isQKNorm {
			out = append(out,
				TensorBinding{Role: "self_attn.q_norm.weight", Canonical: "model.layers.{layer}.self_attn.q_norm.weight", Scope: "layer", BlockFilter: blockFilter},
				TensorBinding{Role: "self_attn.k_norm.weight", Canonical: "model.layers.{layer}.self_attn.k_norm.weight", Scope: "layer", BlockFilter: blockFilter},
			)
		}
		if hasQKVProjBias {
			out = append(out,
				TensorBinding{Role: "self_attn.q_proj.bias", Canonical: "model.layers.{layer}.self_attn.q_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
				TensorBinding{Role: "self_attn.k_proj.bias", Canonical: "model.layers.{layer}.self_attn.k_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
				TensorBinding{Role: "self_attn.v_proj.bias", Canonical: "model.layers.{layer}.self_attn.v_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
				TensorBinding{Role: "self_attn.o_proj.bias", Canonical: "model.layers.{layer}.self_attn.o_proj.bias", Scope: "layer", BlockFilter: blockFilter, Optional: true},
			)
		}
		return out
	}

	buildMLABlock := func() BlockSpec {
		qkNope := cfg.QKNopeHeadDim
		if qkNope <= 0 {
			qkNope = headDim
		}
		qkRope := cfg.QKRopeHeadDim
		if qkRope <= 0 {
			qkRope = max(2, headDim/2)
		}
		vHead := cfg.VHeadDim
		if vHead <= 0 {
			vHead = headDim
		}
		ops := []OpSpec{
			{Kind: OpResidual, Name: "save_mla", Residual: &ResidualOp{SaveAnchor: "mla_in"}},
			{Kind: OpNorm, Name: "input_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "input_layernorm.weight", UnitOffset: unitOffset}},
			{Kind: OpMLA, Name: "mla", MLA: &MLAOp{
				KVLoRARank:    cfg.KVLoRARank,
				QLoRARank:     cfg.QLoRARank,
				QKRopeHeadDim: qkRope,
				QKNopeHeadDim: qkNope,
				VHeadDim:      vHead,
			}},
			{Kind: OpResidual, Name: "add_mla", Residual: &ResidualOp{AddFrom: "mla_in", Scale: 1.0}},
			{Kind: OpResidual, Name: "save_ffn", Residual: &ResidualOp{SaveAnchor: "ffn_in"}},
			{Kind: OpNorm, Name: "post_attn_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "post_attention_layernorm.weight", UnitOffset: unitOffset}},
			buildFFNOp(),
			{Kind: OpResidual, Name: "add_ffn", Residual: &ResidualOp{AddFrom: "ffn_in", Scale: 1.0}},
		}
		return BlockSpec{Ops: ops}
	}

	buildMLABindings := func(blockFilter string) []TensorBinding {
		out := []TensorBinding{
			{Role: "input_layernorm.weight", Canonical: "model.layers.{layer}.input_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
			{Role: "self_attn.kv_a_proj_with_mqa.weight", Canonical: "model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight", Scope: "layer", BlockFilter: blockFilter},
			{Role: "self_attn.kv_a_layernorm.weight", Canonical: "model.layers.{layer}.self_attn.kv_a_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
			{Role: "self_attn.kv_b_proj.weight", Canonical: "model.layers.{layer}.self_attn.kv_b_proj.weight", Scope: "layer", BlockFilter: blockFilter},
			{Role: "self_attn.o_proj.weight", Canonical: "model.layers.{layer}.self_attn.o_proj.weight", Scope: "layer", BlockFilter: blockFilter},
			{Role: "post_attention_layernorm.weight", Canonical: "model.layers.{layer}.post_attention_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
		}
		if cfg.QLoRARank > 0 {
			out = append(out,
				TensorBinding{Role: "self_attn.q_a_proj.weight", Canonical: "model.layers.{layer}.self_attn.q_a_proj.weight", Scope: "layer", BlockFilter: blockFilter},
				TensorBinding{Role: "self_attn.q_a_layernorm.weight", Canonical: "model.layers.{layer}.self_attn.q_a_layernorm.weight", Scope: "layer", BlockFilter: blockFilter},
				TensorBinding{Role: "self_attn.q_b_proj.weight", Canonical: "model.layers.{layer}.self_attn.q_b_proj.weight", Scope: "layer", BlockFilter: blockFilter},
			)
		} else {
			out = append(out,
				TensorBinding{Role: "self_attn.q_proj.weight", Canonical: "model.layers.{layer}.self_attn.q_proj.weight", Scope: "layer", BlockFilter: blockFilter},
			)
		}
		return out
	}

	buildGDNBlock := func() BlockSpec {
		return BlockSpec{Ops: []OpSpec{
			{Kind: OpResidual, Name: "save_gdn", Residual: &ResidualOp{SaveAnchor: "gdn_in"}},
			{Kind: OpNorm, Name: "input_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "input_layernorm.weight", UnitOffset: unitOffset}},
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
			{Kind: OpNorm, Name: "post_attn_norm", Norm: &NormOp{Type: "rmsnorm", Eps: eps, WeightRole: "post_attention_layernorm.weight", UnitOffset: unitOffset}},
			buildFFNOp(),
			{Kind: OpResidual, Name: "add_ffn", Residual: &ResidualOp{AddFrom: "ffn_in", Scale: 1.0}},
		}}
	}

	buildGDNBindings := func(blockFilter string) []TensorBinding {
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

	blocks := make(map[string]BlockSpec)
	bindings := standardGlobalBindings(cfg.TieWordEmbeddings)
	var schedule LayerSchedule

	switch {
	case isLoop:
		preludeCount, coreCount, codaCount := resolveRecurrentPartition(numLayers, cfg.NumPreludeLayers, cfg.NumCoreLayers, cfg.NumCodaLayers)
		preludeLayers := make([]int, 0, preludeCount)
		coreLayers := make([]int, 0, coreCount)
		codaLayers := make([]int, 0, codaCount)
		idx := 0
		for i := 0; i < preludeCount && idx < numLayers; i++ {
			preludeLayers = append(preludeLayers, idx)
			idx++
		}
		for i := 0; i < coreCount && idx < numLayers; i++ {
			coreLayers = append(coreLayers, idx)
			idx++
		}
		for i := 0; i < codaCount && idx < numLayers; i++ {
			codaLayers = append(codaLayers, idx)
			idx++
		}
		coreBlockName := "core_stage"
		if hasLinearLayers {
			blocks[coreBlockName] = buildGDNBlock()
			bindings = append(bindings, buildGDNBindings(coreBlockName)...)
		} else {
			blocks[coreBlockName] = buildGQABlock(cfg.SlidingWindow)
			bindings = append(bindings, buildGQABindings(coreBlockName)...)
		}
		bindings = append(bindings, buildFFNBindings(coreBlockName)...)

		preludeBlockName := ""
		if len(preludeLayers) > 0 {
			preludeBlockName = "prelude_stage"
			blocks[preludeBlockName] = buildGQABlock(cfg.SlidingWindow)
			bindings = append(bindings, buildGQABindings(preludeBlockName)...)
			bindings = append(bindings, buildFFNBindings(preludeBlockName)...)
		}
		codaBlockName := ""
		if len(codaLayers) > 0 {
			codaBlockName = "coda_stage"
			blocks[codaBlockName] = buildGQABlock(cfg.SlidingWindow)
			bindings = append(bindings, buildGQABindings(codaBlockName)...)
			bindings = append(bindings, buildFFNBindings(codaBlockName)...)
		}
		loopScale := cfg.LoopResidualScale
		if loopScale == 0 {
			loopScale = 1.0
		}
		schedule = LayerSchedule{
			Mode: ScheduleLoop,
			Loop: &LoopSchedule{
				PreludeLayers:     preludeLayers,
				CoreLayers:        coreLayers,
				CodaLayers:        codaLayers,
				RepeatCount:       repeatCount,
				PreludeBlock:      preludeBlockName,
				CoreBlock:         coreBlockName,
				CodaBlock:         codaBlockName,
				LoopResidualScale: loopScale,
			},
		}

	case hasLinearLayers:
		blocks["gdn_block"] = buildGDNBlock()
		bindings = append(bindings, buildGDNBindings("gdn_block")...)
		bindings = append(bindings, buildFFNBindings("gdn_block")...)

		layerBlocks := make([]string, numLayers)
		usesFullGQA := false
		if len(cfg.LayerTypes) == numLayers && numLayers > 0 {
			for i, lt := range cfg.LayerTypes {
				if isLinearLayerKind(lt) {
					layerBlocks[i] = "gdn_block"
				} else {
					layerBlocks[i] = "gqa_block"
					usesFullGQA = true
				}
			}
		} else {
			for i := 0; i < numLayers; i++ {
				if (i+1)%4 == 0 {
					layerBlocks[i] = "gqa_block"
					usesFullGQA = true
				} else {
					layerBlocks[i] = "gdn_block"
				}
			}
		}
		if usesFullGQA {
			blocks["gqa_block"] = buildGQABlock(cfg.SlidingWindow)
			bindings = append(bindings, buildGQABindings("gqa_block")...)
			bindings = append(bindings, buildFFNBindings("gqa_block")...)
			schedule = LayerSchedule{Mode: SchedulePattern, LayerBlocks: layerBlocks}
		} else {
			schedule = LayerSchedule{Mode: ScheduleUniform, DefaultBlock: "gdn_block"}
		}

	case isMLA:
		blocks["mla_block"] = buildMLABlock()
		bindings = append(bindings, buildMLABindings("mla_block")...)
		bindings = append(bindings, buildFFNBindings("mla_block")...)
		schedule = LayerSchedule{Mode: ScheduleUniform, DefaultBlock: "mla_block"}

	case hasSlidingTypes && len(cfg.LayerTypes) == numLayers && numLayers > 0:
		win := cfg.SlidingWindow
		if win <= 0 {
			win = 512
		}
		layerBlocks := make([]string, numLayers)
		usesFull := false
		usesSWA := false
		for i, lt := range cfg.LayerTypes {
			if isSlidingLayerKind(lt) {
				layerBlocks[i] = "swa_block"
				usesSWA = true
			} else {
				layerBlocks[i] = "full_gqa_block"
				usesFull = true
			}
		}
		if usesSWA {
			blocks["swa_block"] = buildGQABlock(win)
			bindings = append(bindings, buildGQABindings("swa_block")...)
			bindings = append(bindings, buildFFNBindings("swa_block")...)
		}
		if usesFull {
			blocks["full_gqa_block"] = buildGQABlock(0)
			bindings = append(bindings, buildGQABindings("full_gqa_block")...)
			bindings = append(bindings, buildFFNBindings("full_gqa_block")...)
		}
		schedule = LayerSchedule{Mode: SchedulePattern, LayerBlocks: layerBlocks}

	default:
		blocks["decoder_block"] = buildGQABlock(cfg.SlidingWindow)
		bindings = append(bindings, buildGQABindings("decoder_block")...)
		bindings = append(bindings, buildFFNBindings("decoder_block")...)
		schedule = LayerSchedule{Mode: ScheduleUniform, DefaultBlock: "decoder_block"}
	}

	g := &Graph{
		Schema:     Schema,
		ID:         family,
		Family:     family,
		Dimensions: dims,
		Embedding: EmbedSpec{
			WeightRole: "embed_tokens.weight",
			Scale:      embedScale,
		},
		Blocks:   blocks,
		Schedule: schedule,
		FinalNorm: NormOp{
			Type:       "rmsnorm",
			Eps:        eps,
			WeightRole: "final_norm.weight",
			UnitOffset: unitOffset,
		},
		LMHead: LMHeadSpec{
			WeightRole:     "lm_head.weight",
			TiedEmbeddings: cfg.TieWordEmbeddings,
		},
		TensorBindings: bindings,
	}

	if err := Validate(g); err != nil {
		return nil, fmt.Errorf("modelgraph: compiled graph invalid: %w", err)
	}
	contracts, err := BindStateContracts(g)
	if err != nil {
		return nil, fmt.Errorf("modelgraph: bind state contracts: %w", err)
	}
	g.StateContracts = contracts

	return &HFCompileResult{
		Graph:          g,
		ArchClass:      archClass,
		Traits:         traits,
		CompileLatency: time.Since(start),
	}, nil
}

func resolveRecurrentPartition(numLayers, prelude, core, coda int) (int, int, int) {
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

type mlaLatentState struct {
	CKV [][]float32
	KPE [][]float32
}

func (m *mlaLatentState) reset() {
	m.CKV = nil
	m.KPE = nil
}

type CompiledRunner struct {
	session   *Session
	mlaStates map[string]*mlaLatentState
}

func NewCompiledRunner(g *Graph, weights map[string]Tensor) (*CompiledRunner, error) {
	sess, err := NewSession(g, weights)
	if err != nil {
		return nil, err
	}
	mlaStates := make(map[string]*mlaLatentState)
	for _, c := range sess.contracts {
		if c.Kind == "mla_latent_kv" {
			mlaStates[c.ProducerID] = &mlaLatentState{}
		}
	}
	return &CompiledRunner{
		session:   sess,
		mlaStates: mlaStates,
	}, nil
}

func (cs *CompiledRunner) Session() *Session {
	return cs.session
}

func (cs *CompiledRunner) Reset() {
	cs.session.Reset()
	for _, st := range cs.mlaStates {
		st.reset()
	}
}

func (cs *CompiledRunner) Prefill(tokenIDs []int) ([]float32, error) {
	if len(tokenIDs) == 0 {
		return nil, fmt.Errorf("modelgraph: prefill requires at least one token")
	}
	var logits []float32
	var err error
	for _, tok := range tokenIDs {
		logits, err = cs.ForwardToken(tok)
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

func (cs *CompiledRunner) ForwardToken(tokenID int) ([]float32, error) {
	if len(cs.mlaStates) == 0 {
		return cs.session.ForwardToken(tokenID)
	}
	s := cs.session
	hidden, err := s.runEmbed(tokenID)
	if err != nil {
		return nil, err
	}
	for _, step := range s.steps {
		hidden, err = cs.runCompiledBlock(step, hidden)
		if err != nil {
			return nil, fmt.Errorf("modelgraph: step %d (layer %d block %q): %w", step.StepIndex, step.LayerIndex, step.BlockName, err)
		}
	}
	hidden, err = s.runNorm(&s.graph.FinalNorm, "", -1, hidden)
	if err != nil {
		return nil, fmt.Errorf("modelgraph: final_norm: %w", err)
	}
	logits, err := s.runLMHead(hidden)
	if err != nil {
		return nil, fmt.Errorf("modelgraph: lm_head: %w", err)
	}
	s.pos++
	return logits, nil
}

func (cs *CompiledRunner) runCompiledBlock(step ScheduledStep, hidden []float32) ([]float32, error) {
	s := cs.session
	blk, ok := s.graph.Blocks[step.BlockName]
	if !ok {
		return nil, fmt.Errorf("unknown block %q", step.BlockName)
	}
	ctx := &blockExecContext{
		anchors: make(map[string][]float32),
	}
	var err error
	for _, op := range blk.Ops {
		switch op.Kind {
		case OpNorm:
			hidden, err = s.runNorm(op.Norm, step.BlockName, step.LayerIndex, hidden)
		case OpQKVProj:
			err = s.runQKVProj(op.QKV, step.BlockName, step.LayerIndex, hidden, ctx)
		case OpRoPE:
			err = s.runRoPE(op.RoPE, ctx)
		case OpAttn:
			pid := fmt.Sprintf("%s.%s", step.StateProducerID, op.Name)
			hidden, err = s.runAttn(op.Attn, pid, step.BlockName, step.LayerIndex, ctx)
		case OpGDN:
			pid := fmt.Sprintf("%s.%s", step.StateProducerID, op.Name)
			hidden, err = s.runGDN(op.GDN, pid, step.BlockName, step.LayerIndex, hidden)
		case OpMLA:
			pid := fmt.Sprintf("%s.%s", step.StateProducerID, op.Name)
			hidden, err = cs.runMLA(op.MLA, pid, step.BlockName, step.LayerIndex, hidden)
		case OpDenseMLP:
			hidden, err = s.runDenseMLP(op.MLP, step.BlockName, step.LayerIndex, hidden)
		case OpMoE:
			hidden, err = s.runMoE(op.MoE, step.BlockName, step.LayerIndex, hidden)
		case OpResidual:
			hidden, err = s.runResidual(op.Residual, hidden, ctx)
		default:
			err = fmt.Errorf("unsupported op kind %q in op %q", op.Kind, op.Name)
		}
		if err != nil {
			return nil, fmt.Errorf("op %q (%s): %w", op.Name, op.Kind, err)
		}
	}
	return hidden, nil
}

func (cs *CompiledRunner) runMLA(op *MLAOp, producerID, blockName string, layer int, hidden []float32) ([]float32, error) {
	s := cs.session
	st, ok := cs.mlaStates[producerID]
	if !ok {
		return nil, fmt.Errorf("missing mla latent state for producer %q", producerID)
	}
	dims := s.graph.Dimensions
	numHeads := dims.NumHeads
	kvRank := op.KVLoRARank
	qkNope := op.QKNopeHeadDim
	qkRope := op.QKRopeHeadDim
	vDim := op.VHeadDim
	qHeadDim := qkNope + qkRope
	eps := dims.RMSEps
	if eps == 0 {
		eps = 1e-6
	}
	theta := dims.RoPETheta
	if theta == 0 {
		theta = 10000.0
	}

	wKVA, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.kv_a_proj_with_mqa.weight", blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve kv_a_proj_with_mqa: %w", err)
	}
	wKVNorm, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.kv_a_layernorm.weight", blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve kv_a_layernorm: %w", err)
	}
	wKVB, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.kv_b_proj.weight", blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve kv_b_proj: %w", err)
	}
	wO, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.o_proj.weight", blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve o_proj: %w", err)
	}

	kvA, err := s.matVec(wKVA, hidden)
	if err != nil {
		return nil, err
	}
	if len(kvA) != kvRank+qkRope {
		return nil, fmt.Errorf("mla kv_a output len %d != kv_lora_rank(%d)+qk_rope_head_dim(%d)", len(kvA), kvRank, qkRope)
	}
	cKV := make([]float32, kvRank)
	s.backend.RMSNorm(cKV, kvA[:kvRank], wKVNorm.Data, eps, false)
	kPE := cloneSlice(kvA[kvRank:])
	s.backend.ApplyRoPE(kPE, 1, qkRope, s.pos, theta, 1.0, false)

	st.CKV = append(st.CKV, cKV)
	st.KPE = append(st.KPE, kPE)

	var qFull []float32
	if op.QLoRARank > 0 {
		wQA, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.q_a_proj.weight", blockName, layer, -1)
		if err != nil || !ok {
			return nil, fmt.Errorf("resolve q_a_proj: %w", err)
		}
		wQNorm, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.q_a_layernorm.weight", blockName, layer, -1)
		if err != nil || !ok {
			return nil, fmt.Errorf("resolve q_a_layernorm: %w", err)
		}
		wQB, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.q_b_proj.weight", blockName, layer, -1)
		if err != nil || !ok {
			return nil, fmt.Errorf("resolve q_b_proj: %w", err)
		}
		qLatent, err := s.matVec(wQA, hidden)
		if err != nil {
			return nil, err
		}
		qLatentNorm := make([]float32, len(qLatent))
		s.backend.RMSNorm(qLatentNorm, qLatent, wQNorm.Data, eps, false)
		qFull, err = s.matVec(wQB, qLatentNorm)
		if err != nil {
			return nil, err
		}
	} else {
		wQ, ok, err := s.weights.Resolve(s.graph.TensorBindings, "self_attn.q_proj.weight", blockName, layer, -1)
		if err != nil || !ok {
			return nil, fmt.Errorf("resolve q_proj: %w", err)
		}
		qFull, err = s.matVec(wQ, hidden)
		if err != nil {
			return nil, err
		}
	}
	if len(qFull) != numHeads*qHeadDim {
		return nil, fmt.Errorf("mla q output len %d != num_heads(%d)*q_head_dim(%d)", len(qFull), numHeads, qHeadDim)
	}

	qNope := make([][]float32, numHeads)
	qPE := make([]float32, numHeads*qkRope)
	for h := 0; h < numHeads; h++ {
		base := h * qHeadDim
		qNope[h] = cloneSlice(qFull[base : base+qkNope])
		copy(qPE[h*qkRope:(h+1)*qkRope], qFull[base+qkNope:base+qHeadDim])
	}
	s.backend.ApplyRoPE(qPE, numHeads, qkRope, s.pos, theta, 1.0, false)

	seqLen := len(st.CKV)
	scale := 1.0 / math.Sqrt(float64(qHeadDim))
	decompressed := make([][]float32, seqLen)
	for t := 0; t < seqLen; t++ {
		kvB, err := s.matVec(wKVB, st.CKV[t])
		if err != nil {
			return nil, err
		}
		if len(kvB) != numHeads*(qkNope+vDim) {
			return nil, fmt.Errorf("mla kv_b output len %d != num_heads(%d)*(qk_nope(%d)+v_dim(%d))", len(kvB), numHeads, qkNope, vDim)
		}
		decompressed[t] = kvB
	}

	attnOut := make([]float32, numHeads*vDim)
	scores := make([]float32, seqLen)
	for h := 0; h < numHeads; h++ {
		qPEHead := qPE[h*qkRope : (h+1)*qkRope]
		for t := 0; t < seqLen; t++ {
			hb := h * (qkNope + vDim)
			kNopeHead := decompressed[t][hb : hb+qkNope]
			dot := dotF64(qNope[h], kNopeHead) + dotF64(qPEHead, st.KPE[t])
			scores[t] = float32(dot * scale)
		}
		probs := softmax(scores)
		outHead := attnOut[h*vDim : (h+1)*vDim]
		for t := 0; t < seqLen; t++ {
			hb := h * (qkNope + vDim)
			vHead := decompressed[t][hb+qkNope : hb+qkNope+vDim]
			p := probs[t]
			for d := 0; d < vDim; d++ {
				outHead[d] += p * vHead[d]
			}
		}
	}

	return s.matVec(wO, attnOut)
}
