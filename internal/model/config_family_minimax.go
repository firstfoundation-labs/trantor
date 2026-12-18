package model

import "strings"

var minimaxAxisResolver = familyAxisResolver{
	Name: "minimax",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "minimax")
	},
	ApplyAxes: func(c *Config, h configJSONHints, _ string) {
		if h.QKNorm == nil && h.UseQKNorm == nil {
			c.QKNorm = true
		}
		if h.NormGain1p == nil {
			c.NormGain1p = true
		}
	},
	ApplyMoEAxes: func(c *Config, _ configJSONHints, _ string) {
		if c.NumExperts > 0 {
			if !c.NormTopKProb {
				c.NormTopKProb = true
			}
			if c.NSharedExperts == 0 {
				c.NSharedExperts = 1
			}
		}
	},
}
