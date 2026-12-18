package model

import (
	"fmt"
	"strings"
)

type Qwen4QuantFormat string

const (
	Qwen4FormatF32     Qwen4QuantFormat = "F32"
	Qwen4FormatF16     Qwen4QuantFormat = "F16"
	Qwen4FormatBF16    Qwen4QuantFormat = "BF16"
	Qwen4FormatQ8_0    Qwen4QuantFormat = "Q8_0"
	Qwen4FormatQ6_K    Qwen4QuantFormat = "Q6_K"
	Qwen4FormatQ5_1    Qwen4QuantFormat = "Q5_1"
	Qwen4FormatQ5_K    Qwen4QuantFormat = "Q5_K"
	Qwen4FormatQ5_0    Qwen4QuantFormat = "Q5_0"
	Qwen4FormatQ4_1    Qwen4QuantFormat = "Q4_1"
	Qwen4FormatQ4_K    Qwen4QuantFormat = "Q4_K"
	Qwen4FormatQ4_0    Qwen4QuantFormat = "Q4_0"
	Qwen4FormatIQ4_NL  Qwen4QuantFormat = "IQ4_NL"
	Qwen4FormatHQQ4    Qwen4QuantFormat = "HQQ4"
	Qwen4FormatIQ4_XS  Qwen4QuantFormat = "IQ4_XS"
	Qwen4FormatMXFP4   Qwen4QuantFormat = "MXFP4"
	Qwen4FormatQ3_K    Qwen4QuantFormat = "Q3_K"
	Qwen4FormatIQ3_S   Qwen4QuantFormat = "IQ3_S"
	Qwen4FormatIQ3_XXS Qwen4QuantFormat = "IQ3_XXS"
	Qwen4FormatQ2_K    Qwen4QuantFormat = "Q2_K"
	Qwen4FormatQ2_0    Qwen4QuantFormat = "Q2_0"
	Qwen4FormatPQ2_0   Qwen4QuantFormat = "PQ2_0"
	Qwen4FormatIQ2_S   Qwen4QuantFormat = "IQ2_S"
	Qwen4FormatIQ2_XS  Qwen4QuantFormat = "IQ2_XS"
	Qwen4FormatIQ2_XXS Qwen4QuantFormat = "IQ2_XXS"
	Qwen4FormatIQ1_M   Qwen4QuantFormat = "IQ1_M"
	Qwen4FormatIQ1_S   Qwen4QuantFormat = "IQ1_S"
	Qwen4FormatQ1_0    Qwen4QuantFormat = "Q1_0"
)

// Qwen4QuantFormatBits returns the effective bits-per-weight rank for a known
// GGML quantization tag. Unknown tags fail closed with (0, false).
func Qwen4QuantFormatBits(f Qwen4QuantFormat) (float64, bool) {
	switch f {
	case Qwen4FormatF32:
		return 32.0, true
	case Qwen4FormatF16, Qwen4FormatBF16:
		return 16.0, true
	case Qwen4FormatQ8_0:
		return 8.5, true
	case Qwen4FormatQ6_K:
		return 6.5625, true
	case Qwen4FormatQ5_1:
		return 6.0, true
	case Qwen4FormatQ5_K, Qwen4FormatQ5_0:
		return 5.5, true
	case Qwen4FormatQ4_1:
		return 5.0, true
	case Qwen4FormatQ4_K, Qwen4FormatQ4_0, Qwen4FormatIQ4_NL, Qwen4FormatHQQ4:
		return 4.5, true
	case Qwen4FormatIQ4_XS, Qwen4FormatMXFP4:
		return 4.25, true
	case Qwen4FormatQ3_K, Qwen4FormatIQ3_S:
		return 3.4375, true
	case Qwen4FormatIQ3_XXS:
		return 3.0625, true
	case Qwen4FormatQ2_K:
		return 2.5625, true
	case Qwen4FormatQ2_0, Qwen4FormatPQ2_0, Qwen4FormatIQ2_S:
		return 2.5, true
	case Qwen4FormatIQ2_XS:
		return 2.3125, true
	case Qwen4FormatIQ2_XXS:
		return 2.0625, true
	case Qwen4FormatIQ1_M:
		return 1.75, true
	case Qwen4FormatIQ1_S:
		return 1.5625, true
	case Qwen4FormatQ1_0:
		return 1.5, true
	}
	return 0, false
}

// IsQwen4OneBitFormat reports whether f is a 1-bit quantization tag (IQ1_* or Q1_*).
func IsQwen4OneBitFormat(f Qwen4QuantFormat) bool {
	switch f {
	case Qwen4FormatIQ1_M, Qwen4FormatIQ1_S, Qwen4FormatQ1_0:
		return true
	default:
		s := string(f)
		return strings.HasPrefix(s, "IQ1_") || strings.HasPrefix(s, "Q1_")
	}
}

type Qwen4SensitiveGroup string

const (
	Qwen4GroupRouter       Qwen4SensitiveGroup = "router"
	Qwen4GroupSharedExpert Qwen4SensitiveGroup = "shared_expert"
	Qwen4GroupAttention    Qwen4SensitiveGroup = "attention"
	Qwen4GroupHyperConn    Qwen4SensitiveGroup = "hyper_conn"
	Qwen4GroupNorm         Qwen4SensitiveGroup = "norm"
	Qwen4GroupRoutedExpert Qwen4SensitiveGroup = "routed_expert"
	Qwen4GroupEmbedding    Qwen4SensitiveGroup = "embedding"
	Qwen4GroupOutputHead   Qwen4SensitiveGroup = "output_head"
)

type qwen4Floor struct {
	Format Qwen4QuantFormat
	Why    string
}

var qwen4SensitivityFloors = map[Qwen4SensitiveGroup]qwen4Floor{
	Qwen4GroupRouter:       {Qwen4FormatF32, "MoE router/gate weight requires F32; routing flips corrupt active expert selection across all 256 experts"},
	Qwen4GroupSharedExpert: {Qwen4FormatQ8_0, "always-active shared expert runs on every token; sub-Q8_0 quantization degrades coding fidelity"},
	Qwen4GroupAttention:    {Qwen4FormatQ8_0, "hybrid Gated DeltaNet and QSA attention projections require Q8_0; IQ4_XS attention degrades multi-step coding"},
	Qwen4GroupHyperConn:    {Qwen4FormatQ8_0, "4-branch Gated Residual Hyper-Connections require Q8_0; low-bit breaks residual stream mixing"},
	Qwen4GroupNorm:         {Qwen4FormatQ8_0, "layer/RMS norms and small scale vectors must stay at or above Q8_0"},
	Qwen4GroupRoutedExpert: {Qwen4FormatIQ3_XXS, "routed MoE experts must be at least IQ3_XXS with zero 1-bit IQ1_* tensors to prevent coding collapse"},
	Qwen4GroupEmbedding:    {Qwen4FormatQ6_K, "token and n-gram PLE embeddings require at least Q6_K"},
	Qwen4GroupOutputHead:   {Qwen4FormatQ6_K, "LM output head requires at least Q6_K to preserve logit calibration"},
}

// ClassifyQwen4SensitivityGroup maps a Qwen4-35B-A3B tensor name (GGUF or HF
// naming) to its architectural sensitivity group. Unrecognized names fail closed.
func ClassifyQwen4SensitivityGroup(name string) (Qwen4SensitiveGroup, bool) {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" {
		return "", false
	}
	lower := strings.ToLower(trimmed)

	// Norms are matched first so attn_norm, ffn_norm, ssm_norm, and hc_norm
	// classify as norms rather than projection matrices.
	if strings.Contains(lower, "_norm") || strings.Contains(lower, ".norm") ||
		strings.Contains(lower, "layernorm") || strings.Contains(lower, "rmsnorm") ||
		strings.HasPrefix(lower, "norm.") || lower == "norm" {
		return Qwen4GroupNorm, true
	}

	// 4-branch Gated Residual Hyper-Connections (hc_attn_*, hc_ffn_*, .hc.*).
	if strings.Contains(lower, ".hc_") || strings.HasPrefix(lower, "hc_") ||
		strings.Contains(lower, ".hc.") || strings.Contains(lower, "hyper_conn") ||
		strings.Contains(lower, "hyperconnection") {
		return Qwen4GroupHyperConn, true
	}

	// Shared expert (including ffn_gate_inp_shexp before generic ffn_gate_inp).
	if strings.Contains(lower, "shexp") || strings.Contains(lower, "shared_expert") {
		return Qwen4GroupSharedExpert, true
	}

	// MoE router / gating weight.
	if strings.Contains(lower, "ffn_gate_inp") || strings.Contains(lower, "router") ||
		strings.HasSuffix(lower, ".mlp.gate.weight") || strings.HasSuffix(lower, ".moe.gate.weight") {
		return Qwen4GroupRouter, true
	}

	// Routed MoE experts (256 experts in Qwen4-35B-A3B).
	if strings.Contains(lower, "_exps") || strings.Contains(lower, ".experts.") {
		return Qwen4GroupRoutedExpert, true
	}

	// Hybrid Gated DeltaNet + Qwen Sparse Attention + indexer projections.
	if strings.Contains(lower, "attn_") || strings.Contains(lower, "ssm_") ||
		strings.Contains(lower, "self_attn") || strings.Contains(lower, "linear_attn") ||
		strings.Contains(lower, "indexer") {
		return Qwen4GroupAttention, true
	}

	// Output head.
	if lower == "output.weight" || lower == "output.bias" ||
		strings.HasPrefix(lower, "lm_head.") || lower == "lm_head" {
		return Qwen4GroupOutputHead, true
	}

	// Token embeddings and n-gram PLE tables.
	if strings.Contains(lower, "token_embd") || strings.Contains(lower, "embed_tokens") ||
		strings.Contains(lower, "ngram") || strings.Contains(lower, ".ple.") ||
		strings.Contains(lower, "_ple_") || strings.HasPrefix(lower, "ple_") {
		return Qwen4GroupEmbedding, true
	}

	return "", false
}

// Qwen4SensitivityFloor returns the minimum safe format and rationale for group.
func Qwen4SensitivityFloor(group Qwen4SensitiveGroup) (Qwen4QuantFormat, string, bool) {
	fl, ok := qwen4SensitivityFloors[group]
	if !ok {
		return "", "", false
	}
	return fl.Format, fl.Why, true
}

// Qwen4FloorForTensor classifies name and returns its sensitivity group, floor
// format, and rationale. Unknown tensors fail closed.
func Qwen4FloorForTensor(name string) (Qwen4SensitiveGroup, Qwen4QuantFormat, string, bool) {
	group, ok := ClassifyQwen4SensitivityGroup(name)
	if !ok {
		return "", "", "", false
	}
	fl, ok := qwen4SensitivityFloors[group]
	if !ok {
		return group, "", "", false
	}
	return group, fl.Format, fl.Why, true
}

// Qwen4FloorViolationError describes a fail-closed Qwen4-35B-A3B quantization
// floor refusal.
type Qwen4FloorViolationError struct {
	Tensor   string
	Group    Qwen4SensitiveGroup
	Floor    Qwen4QuantFormat
	Proposed Qwen4QuantFormat
	Why      string
}

func (e *Qwen4FloorViolationError) Error() string {
	group := string(e.Group)
	if group == "" {
		group = "<unclassified>"
	}
	if e.Floor == "" {
		return fmt.Sprintf("model: Qwen4-35B-A3B quant floor refused tensor %s (group %s, proposed %s): %s",
			e.Tensor, group, e.Proposed, e.Why)
	}
	return fmt.Sprintf("model: Qwen4-35B-A3B quant floor refused tensor %s (group %s, proposed %s, floor %s): %s",
		e.Tensor, group, e.Proposed, e.Floor, e.Why)
}

// Qwen4QuantVerdict is the per-tensor quantization admission verdict.
type Qwen4QuantVerdict struct {
	Name     string              `json:"name"`
	Group    Qwen4SensitiveGroup `json:"group,omitempty"`
	Floor    Qwen4QuantFormat    `json:"floor,omitempty"`
	Proposed Qwen4QuantFormat    `json:"proposed"`
	Admitted bool                `json:"admitted"`
	Reason   string              `json:"reason,omitempty"`
}

// AdmitQwen4QuantTensor evaluates a single tensor against Qwen4-35B-A3B
// sensitivity floors. Unknown formats, unrecognized tensors, 1-bit IQ1_*
// formats, and any format below the tensor's group floor fail closed.
func AdmitQwen4QuantTensor(name string, proposed Qwen4QuantFormat) (Qwen4QuantVerdict, *Qwen4FloorViolationError) {
	proposedBits, knownFormat := Qwen4QuantFormatBits(proposed)
	if !knownFormat {
		why := fmt.Sprintf("unknown quantization format %q", proposed)
		err := &Qwen4FloorViolationError{Tensor: name, Proposed: proposed, Why: why}
		return Qwen4QuantVerdict{Name: name, Proposed: proposed, Admitted: false, Reason: why}, err
	}
	group, floorFmt, floorWhy, ok := Qwen4FloorForTensor(name)
	if !ok {
		why := "unrecognized Qwen4 tensor class for sensitivity floor admission"
		err := &Qwen4FloorViolationError{Tensor: name, Proposed: proposed, Why: why}
		return Qwen4QuantVerdict{Name: name, Proposed: proposed, Admitted: false, Reason: why}, err
	}
	verdict := Qwen4QuantVerdict{
		Name:     name,
		Group:    group,
		Floor:    floorFmt,
		Proposed: proposed,
	}
	if IsQwen4OneBitFormat(proposed) {
		why := fmt.Sprintf("1-bit format %s is forbidden on Qwen4-35B-A3B (%s)", proposed, floorWhy)
		err := &Qwen4FloorViolationError{Tensor: name, Group: group, Floor: floorFmt, Proposed: proposed, Why: why}
		verdict.Reason = why
		return verdict, err
	}
	floorBits, _ := Qwen4QuantFormatBits(floorFmt)
	if proposedBits < floorBits {
		why := fmt.Sprintf("proposed %s (%.4f bpw) is below %s floor (%.4f bpw): %s", proposed, proposedBits, floorFmt, floorBits, floorWhy)
		err := &Qwen4FloorViolationError{Tensor: name, Group: group, Floor: floorFmt, Proposed: proposed, Why: why}
		verdict.Reason = why
		return verdict, err
	}
	verdict.Admitted = true
	return verdict, nil
}
