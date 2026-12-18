package model

import "strings"

var ergoAxisResolver = familyAxisResolver{
	Name: "ergo",
	Match: func(c *Config, family string) bool {
		return c.IsErgo() || strings.Contains(family, "ergo")
	},
	DefaultBlockTopology: func(_ *Config, family string) (BlockTopology, bool) {
		if strings.Contains(family, "ergo") {
			return SandwichNorm, true
		}
		return PreNorm, false
	},
	SlidingWindowPattern: func(family string) int {
		if strings.Contains(family, "ergo") {
			return 4
		}
		return 0
	},
	ApplyLayerAttention: func(c *Config, _ string) {
		if !c.IsErgo() {
			return
		}
		if len(c.LayerTypes) > 0 && len(c.RopeDimPerLayer) == 0 && c.HeadDim > 0 {
			// Ergo applies RoPE on sliding_attention layers and NoPE (0 rotary dims) on full_attention layers.
			c.RopeDimPerLayer = make([]int, c.NumLayers)
			for l := range c.RopeDimPerLayer {
				if c.layerType(l) == "sliding_attention" {
					c.RopeDimPerLayer[l] = c.HeadDim
				}
			}
		}
		if len(c.LayerTypes) > 0 && len(c.NoPELayers) == 0 {
			c.NoPELayers = ErgoNoPELayers(c.LayerTypes)
		}
		c.QKNorm = true
	},
	ResolveRopeThetas: func(c *Config, _ string, fullTheta, localTheta *float64) {
		if !c.IsErgo() {
			return
		}
		if *localTheta == 0 {
			*localTheta = c.RopeTheta
		}
		*fullTheta = 0
	},
}
