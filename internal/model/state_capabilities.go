package model

// FamilyForwardKind identifies a model family that requires a dedicated
// prefill/decode forward implementation rather than the standard path.
type FamilyForwardKind uint8

const (
	FamilyForwardStandard FamilyForwardKind = iota
	FamilyForwardQwen4
	FamilyForwardDeepSeekV41
	FamilyForwardErgo
	FamilyForwardMLAMoE
	FamilyForwardMiniMaxM4
	FamilyForwardMiniMaxSparseAttn
	FamilyForwardGemma4
)

func (k FamilyForwardKind) String() string {
	switch k {
	case FamilyForwardStandard:
		return "standard"
	case FamilyForwardQwen4:
		return "qwen4"
	case FamilyForwardDeepSeekV41:
		return "deepseek_v41"
	case FamilyForwardErgo:
		return "ergo"
	case FamilyForwardMLAMoE:
		return "mla_moe"
	case FamilyForwardMiniMaxM4:
		return "minimax_m4"
	case FamilyForwardMiniMaxSparseAttn:
		return "minimax_sparse_attn"
	case FamilyForwardGemma4:
		return "gemma4"
	default:
		return "unknown"
	}
}

// StateCapabilities describes declarative state, layout, and execution-path
// capabilities derived from a model Config so callers do not switch on raw
// model-family names.
type StateCapabilities struct {
	SupportsHostPrefixRollback      bool
	HasRecurrentState               bool
	HasCompressedKV                 bool
	HasHeterogeneousLayers          bool
	RequiresFamilyForward           bool
	FamilyForward                   FamilyForwardKind
	SupportsBatchedMoEPrefill       bool
	NeedsQ8TokenLoopPrefill         bool
	SupportsPackedQ4KRequestReserve bool
	SupportsHybridMetalSequence     bool
	SupportsQwen4WarmPrefillReceipt bool
	SupportsQwen4BatchCoalesce      bool
	SupportsHybridBatchCoalesce     bool
}

// StateCapabilities computes the declarative capability flags for c.
func (c Config) StateCapabilities() StateCapabilities {
	family := familyForwardKind(c)
	isHybrid := c.IsQwen35Hybrid()
	isQwen4 := c.IsQwen4Family()
	return StateCapabilities{
		SupportsHostPrefixRollback:      supportsHostPrefixRollback(c),
		HasRecurrentState:               hasRecurrentState(c, isHybrid),
		HasCompressedKV:                 hasCompressedKV(c),
		HasHeterogeneousLayers:          hasHeterogeneousLayers(c),
		RequiresFamilyForward:           family != FamilyForwardStandard,
		FamilyForward:                   family,
		SupportsBatchedMoEPrefill:       supportsBatchedMoEPrefill(c),
		NeedsQ8TokenLoopPrefill:         needsQ8TokenLoopPrefill(c),
		SupportsPackedQ4KRequestReserve: isHybrid && !c.IsMoE(),
		SupportsHybridMetalSequence:     isHybrid,
		SupportsQwen4WarmPrefillReceipt: isQwen4,
		SupportsQwen4BatchCoalesce:      isQwen4,
		SupportsHybridBatchCoalesce:     isHybrid,
	}
}

// StateCapabilities returns the declarative capability flags for s.
// It is nil-safe and returns a zero value when s or s.M is nil.
func (s *Session) StateCapabilities() StateCapabilities {
	if s == nil || s.M == nil {
		return StateCapabilities{}
	}
	return s.M.Cfg.StateCapabilities()
}

func familyForwardKind(c Config) FamilyForwardKind {
	switch {
	case c.IsQwen4Family():
		return FamilyForwardQwen4
	case c.IsDeepSeekV41():
		return FamilyForwardDeepSeekV41
	case c.IsErgo():
		return FamilyForwardErgo
	case c.usesMLAMoELayout():
		return FamilyForwardMLAMoE
	case c.isMiniMaxM4():
		return FamilyForwardMiniMaxM4
	case c.isMiniMaxSparseAttn():
		return FamilyForwardMiniMaxSparseAttn
	case c.isGemma4():
		return FamilyForwardGemma4
	default:
		return FamilyForwardStandard
	}
}

func supportsHostPrefixRollback(c Config) bool {
	if c.IsQwen35Hybrid() || c.IsDeepSeekV41() || c.Qwen4Exp != nil || c.GLM5Next ||
		c.KVLoraRank != 0 || c.QLoraRank != 0 || c.LinearConvKernelDim != 0 ||
		len(c.CompressRatios) != 0 || len(c.LayerTypes) != 0 {
		return false
	}
	switch c.ModelType {
	case "", "llama", "qwen2", "qwen3":
		return true
	default:
		return false
	}
}

func hasRecurrentState(c Config, isHybrid bool) bool {
	if isHybrid || c.LinearConvKernelDim != 0 || c.LinearNumKeyHeads > 0 ||
		c.LinearNumValueHeads > 0 || c.LinearKeyHeadDim > 0 || c.LinearValueHeadDim > 0 {
		return true
	}
	for _, t := range c.LayerTypes {
		if t == "linear_attention" {
			return true
		}
	}
	return false
}

func hasCompressedKV(c Config) bool {
	return c.KVLoraRank != 0 || c.QLoraRank != 0 || len(c.CompressRatios) != 0 ||
		c.CSACompressionRate > 1 || c.HCACompressionRate > 1 ||
		c.usesMLAMoELayout() || c.IsDeepSeekV4() || c.IsDeepSeekV41()
}

func hasHeterogeneousLayers(c Config) bool {
	return len(c.LayerTypes) != 0 || len(c.HeadDimPerLayer) != 0 ||
		len(c.NumKVHeadsPerLayer) != 0 || len(c.RopeDimPerLayer) != 0 ||
		len(c.Window) != 0 || c.hasLayerSpecificRopeTheta()
}

func needsQ8TokenLoopPrefill(c Config) bool {
	return c.IsMoE() || c.DenseMLP || c.Alibi || c.IsQwen35Hybrid() ||
		c.AttnOutputGate || c.BlockTopology != PreNorm || c.hasLayerSpecificRopeTheta()
}

func supportsBatchedMoEPrefill(c Config) bool {
	if !c.IsMoE() || c.DenseMLP || c.Alibi || c.IsQwen35Hybrid() || c.AttnOutputGate ||
		c.BlockTopology != PreNorm || c.hasLayerSpecificRopeTheta() {
		return false
	}
	if c.usesMLAMoELayout() || c.isMiniMaxSparseAttn() || c.isGemma4() || c.isGPTOSS() ||
		c.IsDeepSeekV4() || c.IsDeepSeekV41() {
		return false
	}
	return true
}
