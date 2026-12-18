package model

import (
	"math"
	"strings"
)

var gemmaAxisResolver = familyAxisResolver{
	Name: "gemma",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "gemma")
	},
	DefaultBlockTopology: func(_ *Config, family string) (BlockTopology, bool) {
		if strings.Contains(family, "gemma2") || strings.Contains(family, "gemma3") {
			return SandwichNorm, true
		}
		return PreNorm, false
	},
	SlidingWindowPattern: gemmaSlidingWindowPattern,
	ApplyAxes: func(c *Config, h configJSONHints, family string) {
		if h.NormGain1p == nil {
			c.NormGain1p = true
		}
		if h.ActGeluTanh == nil {
			c.ActGeluTanh = true
		}
		if h.EmbedScale == nil && c.EmbedScale == 0 && c.HiddenSize > 0 {
			c.EmbedScale = math.Sqrt(float64(c.HiddenSize))
		}
		if strings.Contains(family, "gemma3") && h.QKNorm == nil && h.UseQKNorm == nil {
			c.QKNorm = true
		}
	},
	ResolveRopeThetas: func(_ *Config, family string, fullTheta, localTheta *float64) {
		if !strings.Contains(family, "gemma3") {
			return
		}
		if *fullTheta == 0 {
			*fullTheta = 1000000
		}
		if *localTheta == 0 {
			*localTheta = 10000
		}
	},
}

func gemmaSlidingWindowPattern(family string) int {
	switch {
	case strings.Contains(family, "gemma3"):
		return 6
	case strings.Contains(family, "gemma2"):
		return 2
	}
	return 0
}
