package model

import (
	"fmt"
	"strings"
)

func (c *Config) deriveConfigAxes(h configJSONHints) error {
	family := c.archFamilyKey()
	matched := matchFamilyAxisResolvers(c, family)

	if err := c.deriveHeadAndLoopAxes(h, matched); err != nil {
		return err
	}
	if c.HiddenActivation == "" {
		c.HiddenActivation = h.HiddenActivation
	}
	if c.HiddenAct == "" {
		c.HiddenAct = h.HiddenAct
	}

	c.deriveKVHeadAndRopeAxes(h)
	c.deriveGenericNormActivationAxes(h)
	if err := c.deriveBlockTopologyAxis(h, family, matched); err != nil {
		return err
	}
	for _, r := range matched {
		if r.ApplyAxes != nil {
			r.ApplyAxes(c, h, family)
		}
	}
	c.deriveLayerAttentionAxes(family, h.SlidingWindow, h.UseSlidingWindow, matched)
	c.deriveMoEAxes(h, family, matched)
	c.deriveAltSpellingAxes(h)
	return nil
}

func (c *Config) deriveAltSpellingAxes(h configJSONHints) {
	if c.NumExpertsPerTok == 0 && h.NumExpertsPerTokAlt != nil {
		c.NumExpertsPerTok = *h.NumExpertsPerTokAlt
	}
	if c.NSharedExperts == 0 && h.NSharedExpertsAlt != nil {
		c.NSharedExperts = *h.NSharedExpertsAlt
	}
	if c.NGroup == 0 && h.NGroupAlt != nil {
		c.NGroup = *h.NGroupAlt
	}
	if h.NormTopKProb == nil && h.MoERenormalizeAlt != nil {
		c.NormTopKProb = *h.MoERenormalizeAlt
	}
	if c.ScoringFunc == "" && h.MoERouterActivationAlt != "" {
		c.ScoringFunc = h.MoERouterActivationAlt
	}
	if c.ImageTokenID == 0 && h.MediaPlaceholderTokenIDAlt != nil {
		c.ImageTokenID = *h.MediaPlaceholderTokenIDAlt
	}
}

func (c *Config) deriveHeadAndLoopAxes(h configJSONHints, matched []familyAxisResolver) error {
	if c.HeadDim == 0 && c.QKNopeHeadDim > 0 && c.QKRopeHeadDim > 0 {
		c.HeadDim = c.QKNopeHeadDim + c.QKRopeHeadDim
	}
	skipDefaultHeadDim := false
	for _, r := range matched {
		if r.SkipDefaultHeadDim {
			skipDefaultHeadDim = true
			break
		}
	}
	if !skipDefaultHeadDim && c.HeadDim == 0 && c.HiddenSize != 0 && c.NumHeads != 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if c.NumLoops == 0 && h.LoopsAlt != nil {
		c.NumLoops = *h.LoopsAlt
	}
	if c.NumLoops == 0 && h.RecurrentLoopsAlt != nil {
		c.NumLoops = *h.RecurrentLoopsAlt
	}
	for _, r := range matched {
		if r.ValidateHeadAndLoop != nil {
			if err := r.ValidateHeadAndLoop(c, h); err != nil {
				return err
			}
		}
	}
	return nil
}

func (c *Config) deriveKVHeadAndRopeAxes(h configJSONHints) {
	if c.RMSNormEps == 0 && h.LayerNormEps != nil {
		c.RMSNormEps = *h.LayerNormEps
	}
	if c.NumKVHeads == 0 {
		switch {
		case c.NumKVAttentionHeads > 0:
			c.NumKVHeads = c.NumKVAttentionHeads
		case h.MultiQuery != nil && *h.MultiQuery:
			c.NumKVHeads = 1
		case h.NumKVHeadsAlt != nil && *h.NumKVHeadsAlt > 0 && *h.NumKVHeadsAlt <= c.NumHeads:
			c.NumKVHeads = *h.NumKVHeadsAlt
		}
	}
	if c.NumKVHeads == 0 {
		c.NumKVHeads = c.NumHeads
	}
	c.promoteLongRope("linear")
	if c.promoteLongRope("llama3") {
		c.RopeLowFreqFactor = c.LongRope.LowFreqFactor
		c.RopeHighFreqFactor = c.LongRope.HighFreqFactor
	}
	if c.promoteLongRope("yarn") && c.RopeTheta == 0 {
		c.RopeTheta = c.LongRope.RopeTheta
	}
	if c.RopeScaling == "" {
		if rp, ok := c.RopeParameters["default"]; ok && (rp.kind() == "yarn" || rp.kind() == "linear") {
			c.RopeScaling = rp.kind()
			c.RopeFactor = rp.Factor
			c.RopeOrigContext = rp.OriginalMaxPositionEmbeddings
			if c.RopeTheta == 0 {
				c.RopeTheta = rp.RopeTheta
			}
		}
	}
	if c.PartialRotaryFactor == 0 {
		if rp, ok := c.RopeParameters["default"]; ok && rp.PartialRotaryFactor != 0 {
			c.PartialRotaryFactor = rp.PartialRotaryFactor
		}
	}
	if c.RopeTheta == 0 {
		if rp, ok := c.RopeParameters["default"]; ok && rp.RopeTheta != 0 {
			c.RopeTheta = rp.RopeTheta
		}
	}
}

func (c *Config) deriveGenericNormActivationAxes(h configJSONHints) {
	if h.UseQKNorm != nil && h.QKNorm == nil {
		c.QKNorm = *h.UseQKNorm
	}
	if act := strings.ToLower(c.activationName()); act == "gelu_pytorch_tanh" && h.ActGeluTanh == nil {
		c.ActGeluTanh = true
	} else if act == "gelu" && h.ActGeluErf == nil {
		c.ActGeluErf = true
	}
}

func (c *Config) deriveBlockTopologyAxis(h configJSONHints, family string, matched []familyAxisResolver) error {
	if h.BlockTopology != "" {
		topo, ok := parseBlockTopology(h.BlockTopology)
		if !ok {
			return fmt.Errorf("block_topology: unknown %q", h.BlockTopology)
		}
		c.BlockTopology = topo
		return nil
	}
	for _, r := range matched {
		if r.DefaultBlockTopology == nil {
			continue
		}
		if topo, ok := r.DefaultBlockTopology(c, family); ok {
			c.BlockTopology = topo
			return nil
		}
	}
	return nil
}

func (c *Config) deriveMoEAxes(h configJSONHints, family string, matched []familyAxisResolver) {
	if c.NumExperts == 0 && h.NumExpertsAlt != nil && *h.NumExpertsAlt > 0 {
		c.NumExperts = *h.NumExpertsAlt
	}
	if c.NumExperts == 0 && h.NumRoutedExpertsAlt != nil && *h.NumRoutedExpertsAlt > 0 {
		c.NumExperts = *h.NumRoutedExpertsAlt
	}
	if c.SharedIntermediateSize == 0 && h.SharedExpertIntermediateAlt != nil && *h.SharedExpertIntermediateAlt > 0 {
		c.SharedIntermediateSize = *h.SharedExpertIntermediateAlt
	}
	if c.FirstKDenseReplace == 0 && c.NumDenseBlocks > 0 {
		c.FirstKDenseReplace = c.NumDenseBlocks
	}
	if c.RoutedScalingFactor == 0 && c.MoERoutedScalingFactor != 0 {
		c.RoutedScalingFactor = c.MoERoutedScalingFactor
	}
	for _, r := range matched {
		if r.ApplyMoEAxes != nil {
			r.ApplyMoEAxes(c, h, family)
		}
	}
}

func (c *Config) deriveLayerAttentionAxes(family string, slidingWindow *int, useSlidingWindow *bool, matched []familyAxisResolver) {
	if c.NumLayers <= 0 {
		return
	}
	if defaultPattern := familySlidingWindowPattern(family); defaultPattern > 0 && len(c.LayerTypes) == 0 {
		pattern := c.SlidingWindowPattern
		if pattern == 0 && c.GlobalAttentionEveryNLayers > 0 {
			pattern = c.GlobalAttentionEveryNLayers
		}
		if pattern == 0 {
			pattern = defaultPattern
		}
		c.LayerTypes = make([]string, c.NumLayers)
		for l := range c.LayerTypes {
			if pattern > 0 && (l+1)%pattern == 0 {
				c.LayerTypes[l] = "full_attention"
			} else {
				c.LayerTypes[l] = "sliding_attention"
			}
		}
	}
	win := 0
	if slidingWindow != nil && *slidingWindow > 0 {
		win = *slidingWindow
	} else if c.LocalAttentionWindow > 0 {
		win = c.LocalAttentionWindow
	}
	if len(c.Window) == 0 && win > 0 && (useSlidingWindow == nil || *useSlidingWindow) {
		c.Window = make([]int, c.NumLayers)
		for l := range c.Window {
			if c.layerType(l) == "full_attention" {
				c.Window[l] = -1
			} else {
				c.Window[l] = win
			}
		}
	}
	for _, r := range matched {
		if r.ApplyLayerAttention != nil {
			r.ApplyLayerAttention(c, family)
		}
	}
	if len(c.RopeThetaPerLayer) == 0 {
		c.deriveRopeThetaPerLayer(family, matched)
	}
}

func (c *Config) deriveRopeThetaPerLayer(family string, matched []familyAxisResolver) {
	if c.NumLayers <= 0 || len(c.LayerTypes) == 0 {
		return
	}
	fullTheta := c.RopeTheta
	localTheta := c.RopeLocalBaseFreq
	if rp, ok := c.RopeParameters["full_attention"]; ok && rp.RopeTheta != 0 {
		fullTheta = rp.RopeTheta
	}
	if rp, ok := c.RopeParameters["sliding_attention"]; ok && rp.RopeTheta != 0 {
		localTheta = rp.RopeTheta
	}
	for _, r := range matched {
		if r.ResolveRopeThetas != nil {
			r.ResolveRopeThetas(c, family, &fullTheta, &localTheta)
		}
	}
	if fullTheta == 0 && localTheta == 0 {
		return
	}
	c.RopeThetaPerLayer = make([]float64, c.NumLayers)
	for l := range c.RopeThetaPerLayer {
		switch c.layerType(l) {
		case "sliding_attention":
			c.RopeThetaPerLayer[l] = localTheta
		case "full_attention":
			c.RopeThetaPerLayer[l] = fullTheta
		}
	}
}
