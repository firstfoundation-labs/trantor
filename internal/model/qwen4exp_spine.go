package model

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"strings"
)

const (
	qwen4ExpModelType    = "qwen4_exp_text"
	qwen4ExpEnvelopeType = "qwen4_exp"
	qwen4ExpArchitecture = "Qwen4ExpForConditionalGeneration"
	qwen4MoeModelType    = "qwen4_moe_text"
	qwen4MoeEnvelopeType = "qwen4_moe"
	qwen4MoeArchitecture = "Qwen4MoeForConditionalGeneration"
)

type qwen4FamilySpec struct {
	EnvelopeType          string
	ModelType             string
	Architecture          string
	NumHiddenLayers       int
	FullAttentionInterval int
	HiddenSize            int
	NumExperts            int
	NumExpertsPerToken    int
	MoEIntermediateSize   int
	SharedExpertSize      int
	HCCount               int
	HCLowRank             int
	HeadsPerNgram         int
	NgramSize             int
	SplitNgramParts       int
	BOSTokenID            int
	EOSTokenID            int
	IndexerBudget         int
	MambaSSMDType         string
	MaxPosEmbeddings      int
	SourcePrefix          string
}

var qwen4FamilySpecs = map[string]qwen4FamilySpec{
	qwen4ExpModelType: {
		EnvelopeType:          qwen4ExpEnvelopeType,
		ModelType:             qwen4ExpModelType,
		Architecture:          qwen4ExpArchitecture,
		NumHiddenLayers:       48,
		FullAttentionInterval: 4,
		HiddenSize:            2560,
		NumExperts:            512,
		NumExpertsPerToken:    10,
		MoEIntermediateSize:   640,
		SharedExpertSize:      640,
		HCCount:               4,
		HCLowRank:             320,
		HeadsPerNgram:         8,
		NgramSize:             3,
		SplitNgramParts:       128,
		BOSTokenID:            248044,
		EOSTokenID:            248044,
		IndexerBudget:         2048,
		MambaSSMDType:         "float32",
		MaxPosEmbeddings:      262144,
		SourcePrefix:          "Qwen/Qwen3.8-Flash-Next@f5d08274",
	},
	qwen4MoeModelType: {
		EnvelopeType:          qwen4MoeEnvelopeType,
		ModelType:             qwen4MoeModelType,
		Architecture:          qwen4MoeArchitecture,
		NumHiddenLayers:       40,
		FullAttentionInterval: 4,
		HiddenSize:            2048,
		NumExperts:            256,
		NumExpertsPerToken:    8,
		MoEIntermediateSize:   512,
		SharedExpertSize:      512,
		HCCount:               4,
		HCLowRank:             256,
		HeadsPerNgram:         8,
		NgramSize:             3,
		SplitNgramParts:       128,
		BOSTokenID:            248044,
		EOSTokenID:            248044,
		IndexerBudget:         2048,
		MambaSSMDType:         "float32",
		MaxPosEmbeddings:      1048576,
		SourcePrefix:          "Qwen/Qwen4-35B-A3B@849378c8",
	},
}

type Qwen4ExpMTPConfig struct {
	Hybrid          bool     `json:"hybrid"`
	LayerTypes      []string `json:"layer_types"`
	NumHiddenLayers int      `json:"num_hidden_layers"`
}

type Qwen4FamilyConfig struct {
	ModelType                    string
	Architecture                 string
	NumHiddenLayers              int
	FullAttentionInterval        int
	LayerTypes                   []string
	HiddenSize                   int
	NumExperts                   int
	NumExpertsPerToken           int
	MoEIntermediateSize          int
	SharedExpertIntermediateSize int
	HCCount                      int
	HCLowRank                    int
	HeadsPerNgram                int
	NgramSize                    int
	SplitNgramParts              int
	BOSTokenID                   int
	EOSTokenID                   int
	PLELayerIDs                  []int
	IndexerBudget                int
	MambaSSMDType                string
	MaxPositionEmbeddings        int
	MTP                          Qwen4ExpMTPConfig
}

type Qwen4ExpFlashNextConfig struct {
	ModelType                    string
	Architecture                 string
	NumHiddenLayers              int
	FullAttentionInterval        int
	LayerTypes                   []string
	NumExperts                   int
	NumExpertsPerToken           int
	SharedExpertIntermediateSize int
	IndexerBudget                int
	MambaSSMDType                string
	NgramSize                    int
	MaxPositionEmbeddings        int
	MTP                          Qwen4ExpMTPConfig
}

type qwen4ExpEnvelope struct {
	Architectures []string           `json:"architectures"`
	ModelType     string             `json:"model_type"`
	TextConfig    qwen4ExpTextConfig `json:"text_config"`
}

type qwen4ExpTextConfig struct {
	ModelType                    string            `json:"model_type"`
	NumHiddenLayers              int               `json:"num_hidden_layers"`
	FullAttentionInterval        int               `json:"full_attention_interval"`
	LayerTypes                   []string          `json:"layer_types"`
	HiddenSize                   int               `json:"hidden_size"`
	NumExperts                   int               `json:"num_experts"`
	NumExpertsPerToken           int               `json:"num_experts_per_tok"`
	MoEIntermediateSize          int               `json:"moe_intermediate_size"`
	SharedExpertIntermediateSize int               `json:"shared_expert_intermediate_size"`
	HCCount                      int               `json:"hc_count"`
	HCLowRank                    int               `json:"hc_lowrank"`
	HeadsPerNgram                int               `json:"heads_per_ngram"`
	NgramSize                    int               `json:"ngram_size"`
	SplitNgramParts              int               `json:"split_ngram_parts"`
	BOSTokenID                   int               `json:"bos_token_id"`
	EOSTokenID                   int               `json:"eos_token_id"`
	PLELayerIDs                  []int             `json:"ple_layer_ids"`
	IndexerBudget                int               `json:"indexer_budget"`
	MambaSSMDType                string            `json:"mamba_ssm_dtype"`
	MaxPositionEmbeddings        int               `json:"max_position_embeddings"`
	MTP                          Qwen4ExpMTPConfig `json:"mtp"`
}

func LoadQwen4FamilyConfig(path string) (Qwen4FamilyConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Qwen4FamilyConfig{}, err
	}
	var raw qwen4ExpEnvelope
	if err := json.Unmarshal(data, &raw); err != nil {
		return Qwen4FamilyConfig{}, fmt.Errorf("qwen4 config: %w", err)
	}
	if len(raw.Architectures) != 1 {
		return Qwen4FamilyConfig{}, fmt.Errorf("qwen4 config: require exactly one architecture")
	}
	spec, ok := qwen4FamilySpecs[raw.TextConfig.ModelType]
	if !ok || raw.ModelType != spec.EnvelopeType || raw.Architectures[0] != spec.Architecture {
		return Qwen4FamilyConfig{}, fmt.Errorf("qwen4 config: unsupported identity %q/%q/%q", raw.ModelType, raw.TextConfig.ModelType, raw.Architectures[0])
	}
	t := raw.TextConfig
	cfg := Qwen4FamilyConfig{
		ModelType:                    t.ModelType,
		Architecture:                 raw.Architectures[0],
		NumHiddenLayers:              t.NumHiddenLayers,
		FullAttentionInterval:        t.FullAttentionInterval,
		LayerTypes:                   t.LayerTypes,
		HiddenSize:                   t.HiddenSize,
		NumExperts:                   t.NumExperts,
		NumExpertsPerToken:           t.NumExpertsPerToken,
		MoEIntermediateSize:          t.MoEIntermediateSize,
		SharedExpertIntermediateSize: t.SharedExpertIntermediateSize,
		HCCount:                      t.HCCount,
		HCLowRank:                    t.HCLowRank,
		HeadsPerNgram:                t.HeadsPerNgram,
		NgramSize:                    t.NgramSize,
		SplitNgramParts:              t.SplitNgramParts,
		BOSTokenID:                   t.BOSTokenID,
		EOSTokenID:                   t.EOSTokenID,
		PLELayerIDs:                  t.PLELayerIDs,
		IndexerBudget:                t.IndexerBudget,
		MambaSSMDType:                t.MambaSSMDType,
		MaxPositionEmbeddings:        t.MaxPositionEmbeddings,
		MTP:                          t.MTP,
	}
	if os.Getenv("TRANTOR_MODEL_PLE_DTYPE") == "1" {
		_, _ = ResolvePLEDType(data, "bfloat16")
	}
	return cfg, cfg.Validate()
}

func (c Qwen4FamilyConfig) Validate() error {
	spec, ok := qwen4FamilySpecs[c.ModelType]
	if !ok || c.Architecture != spec.Architecture {
		return fmt.Errorf("qwen4 config: identity must be exact; got %q/%q", c.ModelType, c.Architecture)
	}
	if c.NumHiddenLayers != spec.NumHiddenLayers || c.FullAttentionInterval != spec.FullAttentionInterval || len(c.LayerTypes) != spec.NumHiddenLayers {
		return fmt.Errorf("qwen4 config: require %d-layer 3:1 cadence", spec.NumHiddenLayers)
	}
	for i, kind := range c.LayerTypes {
		want := "linear_attention"
		if (i+1)%spec.FullAttentionInterval == 0 {
			want = "full_attention"
		}
		if kind != want {
			return fmt.Errorf("qwen4 config: layer %d = %q, want %q", i, kind, want)
		}
	}
	if c.HiddenSize != spec.HiddenSize || c.NumExperts != spec.NumExperts || c.NumExpertsPerToken != spec.NumExpertsPerToken ||
		c.MoEIntermediateSize != spec.MoEIntermediateSize || c.SharedExpertIntermediateSize != spec.SharedExpertSize {
		return fmt.Errorf("qwen4 config: require hidden=%d %d/top-%d/moe-%d/shared-%d", spec.HiddenSize, spec.NumExperts, spec.NumExpertsPerToken, spec.MoEIntermediateSize, spec.SharedExpertSize)
	}
	if c.HCCount != spec.HCCount || c.HCLowRank != spec.HCLowRank || c.HeadsPerNgram != spec.HeadsPerNgram ||
		c.SplitNgramParts != spec.SplitNgramParts || c.BOSTokenID != spec.BOSTokenID || c.EOSTokenID != spec.EOSTokenID {
		return fmt.Errorf("qwen4 config: hc/ple/token field mismatch")
	}
	if c.IndexerBudget != spec.IndexerBudget || c.MambaSSMDType != spec.MambaSSMDType || c.NgramSize != spec.NgramSize || c.MaxPositionEmbeddings != spec.MaxPosEmbeddings {
		return fmt.Errorf("qwen4 config: architecture-defining field mismatch")
	}
	if !c.MTP.Hybrid || c.MTP.NumHiddenLayers != 1 || len(c.MTP.LayerTypes) != 1 || c.MTP.LayerTypes[0] != "full_attention" {
		return fmt.Errorf("qwen4 config: require hybrid one-layer full-attention MTP")
	}
	return nil
}

func LoadQwen4ExpFlashNextConfig(path string) (Qwen4ExpFlashNextConfig, error) {
	fc, err := LoadQwen4FamilyConfig(path)
	if err != nil {
		return Qwen4ExpFlashNextConfig{}, err
	}
	if fc.ModelType != qwen4ExpModelType {
		return Qwen4ExpFlashNextConfig{}, fmt.Errorf("qwen4exp config: unsupported identity %q/%q", fc.ModelType, fc.Architecture)
	}
	return Qwen4ExpFlashNextConfig{
		ModelType:                    fc.ModelType,
		Architecture:                 fc.Architecture,
		NumHiddenLayers:              fc.NumHiddenLayers,
		FullAttentionInterval:        fc.FullAttentionInterval,
		LayerTypes:                   fc.LayerTypes,
		NumExperts:                   fc.NumExperts,
		NumExpertsPerToken:           fc.NumExpertsPerToken,
		SharedExpertIntermediateSize: fc.SharedExpertIntermediateSize,
		IndexerBudget:                fc.IndexerBudget,
		MambaSSMDType:                fc.MambaSSMDType,
		NgramSize:                    fc.NgramSize,
		MaxPositionEmbeddings:        fc.MaxPositionEmbeddings,
		MTP:                          fc.MTP,
	}, nil
}

func (c Qwen4ExpFlashNextConfig) Validate() error {
	spec := qwen4FamilySpecs[qwen4ExpModelType]
	if c.ModelType != qwen4ExpModelType || c.Architecture != qwen4ExpArchitecture {
		return fmt.Errorf("qwen4exp config: identity must be exact; got %q/%q", c.ModelType, c.Architecture)
	}
	if c.NumHiddenLayers != spec.NumHiddenLayers || c.FullAttentionInterval != spec.FullAttentionInterval || len(c.LayerTypes) != spec.NumHiddenLayers {
		return fmt.Errorf("qwen4exp config: require 48-layer 3:1 cadence")
	}
	for i, kind := range c.LayerTypes {
		want := "linear_attention"
		if (i+1)%spec.FullAttentionInterval == 0 {
			want = "full_attention"
		}
		if kind != want {
			return fmt.Errorf("qwen4exp config: layer %d = %q, want %q", i, kind, want)
		}
	}
	if c.NumExperts != spec.NumExperts || c.NumExpertsPerToken != spec.NumExpertsPerToken || c.SharedExpertIntermediateSize != spec.SharedExpertSize {
		return fmt.Errorf("qwen4exp config: require 512/top-10/shared-640 MoE")
	}
	if c.IndexerBudget != spec.IndexerBudget || c.MambaSSMDType != spec.MambaSSMDType || c.NgramSize != spec.NgramSize || c.MaxPositionEmbeddings != spec.MaxPosEmbeddings {
		return fmt.Errorf("qwen4exp config: architecture-defining field mismatch")
	}
	if !c.MTP.Hybrid || c.MTP.NumHiddenLayers != 1 || len(c.MTP.LayerTypes) != 1 || c.MTP.LayerTypes[0] != "full_attention" {
		return fmt.Errorf("qwen4exp config: require hybrid one-layer full-attention MTP")
	}
	return nil
}

type Qwen4ExpTensor struct {
	Shape []int  `json:"shape"`
	Shard string `json:"shard"`
	DType string `json:"dtype"`
}
type Qwen4ExpTensorInventory struct {
	Source  string                    `json:"source"`
	Tensors map[string]Qwen4ExpTensor `json:"tensors"`
}

func LoadQwen4ExpTensorInventory(path string) (Qwen4ExpTensorInventory, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Qwen4ExpTensorInventory{}, err
	}
	var inventory Qwen4ExpTensorInventory
	if err := json.Unmarshal(data, &inventory); err != nil {
		return inventory, fmt.Errorf("qwen4exp tensor inventory: %w", err)
	}
	return inventory, nil
}

var qwen4ExpRequiredTensors = map[string][]int{
	"model.language_model.embed_tokens.weight": {248320, 2560},
	"lm_head.weight": {248320, 2560},
	"model.language_model.layers.0.linear_attn.A_log":                       {48},
	"model.language_model.layers.0.linear_attn.in_proj_qkv.weight":          {10240, 2560},
	"model.language_model.layers.0.mlp.gate.weight":                         {512, 2560},
	"model.language_model.layers.0.mlp.shared_expert.up_proj.weight":        {640, 2560},
	"model.language_model.layers.3.self_attn.q_proj.weight":                 {12288, 2560},
	"model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight":  {640, 2560},
	"model.language_model.layers.47.self_attn.indexer.index_qk_proj.weight": {640, 2560},
	"model.language_model.layers.47.mlp.experts.gate_up_proj":               {512, 1280, 2560},
	"model.language_model.layers.47.mlp.shared_expert.up_proj.weight":       {640, 2560},
	"mtp.layers.0.self_attn.q_proj.weight":                                  {12288, 2560},
	"mtp.layers.0.mlp.experts.gate_up_proj":                                 {512, 1280, 2560},
	"mtp.pre_fc_norm_hidden.weight":                                         {10240},
}

func ValidateQwen4FamilyTensorInventory(cfg Qwen4FamilyConfig, inventory Qwen4ExpTensorInventory) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	spec := qwen4FamilySpecs[cfg.ModelType]
	if !strings.Contains(inventory.Source, spec.SourcePrefix) {
		return fmt.Errorf("qwen4 tensor inventory: unpinned source %q", inventory.Source)
	}
	req := qwen4RequiredTensorsForSpec(spec)
	return validateTensorInventoryMap(req, inventory)
}

func qwen4RequiredTensorsForSpec(spec qwen4FamilySpec) map[string][]int {
	if spec.ModelType == qwen4ExpModelType {
		return qwen4ExpRequiredTensors
	}
	last := spec.NumHiddenLayers - 1
	return map[string][]int{
		"model.language_model.embed_tokens.weight": {248320, spec.HiddenSize},
		"lm_head.weight": {248320, spec.HiddenSize},
		"model.language_model.layers.0.linear_attn.A_log":                                    {32},
		"model.language_model.layers.0.mlp.gate.weight":                                      {spec.NumExperts, spec.HiddenSize},
		"model.language_model.layers.0.mlp.shared_expert.up_proj.weight":                     {spec.SharedExpertSize, spec.HiddenSize},
		fmt.Sprintf("model.language_model.layers.%d.mlp.experts.gate_up_proj", last):         {spec.NumExperts, 2 * spec.MoEIntermediateSize, spec.HiddenSize},
		fmt.Sprintf("model.language_model.layers.%d.mlp.shared_expert.up_proj.weight", last): {spec.SharedExpertSize, spec.HiddenSize},
		"mtp.layers.0.mlp.experts.gate_up_proj":                                              {spec.NumExperts, 2 * spec.MoEIntermediateSize, spec.HiddenSize},
	}
}

func validateTensorInventoryMap(required map[string][]int, inventory Qwen4ExpTensorInventory) error {
	for name, shape := range required {
		tensor, ok := inventory.Tensors[name]
		if !ok {
			return fmt.Errorf("qwen4exp tensor inventory: missing %q", name)
		}
		if !reflect.DeepEqual(tensor.Shape, shape) {
			return fmt.Errorf("qwen4exp tensor inventory: %q shape %v, want %v", name, tensor.Shape, shape)
		}
		if tensor.DType != "BF16" {
			return fmt.Errorf("qwen4exp tensor inventory: %q dtype %q, want BF16", name, tensor.DType)
		}
		if tensor.Shard == "" {
			return fmt.Errorf("qwen4exp tensor inventory: %q has no shard", name)
		}
	}
	return nil
}

func ValidateQwen4ExpTensorInventory(cfg Qwen4ExpFlashNextConfig, inventory Qwen4ExpTensorInventory) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	if !strings.Contains(inventory.Source, "Qwen/Qwen3.8-Flash-Next@f5d08274") {
		return fmt.Errorf("qwen4exp tensor inventory: unpinned source %q", inventory.Source)
	}
	return validateTensorInventoryMap(qwen4ExpRequiredTensors, inventory)
}

type UnsupportedQwen4ExpExecutionError struct{ Engine, ModelType, Architecture string }

func (e *UnsupportedQwen4ExpExecutionError) Error() string {
	return fmt.Sprintf("%s: unsupported execution for %s/%s: native Qwen4 layers are not implemented", e.Engine, e.ModelType, e.Architecture)
}
func (c Qwen4ExpFlashNextConfig) NativeExecution() error {
	if err := c.Validate(); err != nil {
		return err
	}
	return &UnsupportedQwen4ExpExecutionError{Engine: "trantor-native", ModelType: c.ModelType, Architecture: c.Architecture}
}
func (c Qwen4FamilyConfig) NativeExecution() error {
	if err := c.Validate(); err != nil {
		return err
	}
	return &UnsupportedQwen4ExpExecutionError{Engine: "trantor-native", ModelType: c.ModelType, Architecture: c.Architecture}
}
