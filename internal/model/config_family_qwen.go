package model

import "strings"

var qwenAxisResolver = familyAxisResolver{
	Name: "qwen",
	Match: func(c *Config, family string) bool {
		return strings.Contains(family, "qwen2") ||
			strings.Contains(family, "qwen3") ||
			c.IsQwen35Hybrid()
	},
	ApplyAxes: func(c *Config, h configJSONHints, family string) {
		if h.AttentionBias == nil && strings.Contains(family, "qwen2") {
			c.AttentionBias = true
		}
		if c.IsQwen35Hybrid() && h.NormGain1p == nil {
			c.NormGain1p = true
		}
		if strings.Contains(family, "qwen3") && h.QKNorm == nil && h.UseQKNorm == nil {
			c.QKNorm = true
		}
	},
	ApplyMoEAxes: func(c *Config, h configJSONHints, _ string) {
		if (c.ModelType == "qwen3_5_moe" || c.ModelType == "qwen3_5_moe_text") && c.NumExperts > 0 && h.NormTopKProb == nil {
			// Qwen3.5-MoE always renormalizes selected router weights; published Ornith configs omit this field.
			c.NormTopKProb = true
		}
	},
}
