package model

import "strings"

var olmo2AxisResolver = familyAxisResolver{
	Name: "olmo2",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "olmo2")
	},
	DefaultBlockTopology: func(_ *Config, _ string) (BlockTopology, bool) {
		return PostNorm, true
	},
	ApplyAxes: func(c *Config, h configJSONHints, _ string) {
		if h.QKNorm == nil && h.UseQKNorm == nil {
			c.QKNorm = true
		}
	},
}

var cohereAxisResolver = familyAxisResolver{
	Name: "cohere",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "cohere")
	},
	DefaultBlockTopology: func(_ *Config, _ string) (BlockTopology, bool) {
		return ParallelResidual, true
	},
	ApplyAxes: func(c *Config, h configJSONHints, family string) {
		if strings.Contains(family, "cohere2") && h.QKNorm == nil && h.UseQKNorm == nil {
			c.QKNorm = true
		}
		if h.LogitScale == nil && c.LogitScale == 0 {
			c.LogitScale = 0.0625
		}
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
		c.QKNormPerHeadWeight = true
	},
}

var gptneoxAxisResolver = familyAxisResolver{
	Name: "gptneox",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "gptneox")
	},
	DefaultBlockTopology: func(_ *Config, _ string) (BlockTopology, bool) {
		return ParallelResidual, true
	},
	ApplyAxes: func(c *Config, h configJSONHints, _ string) {
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
		if h.DenseMLP == nil {
			c.DenseMLP = true
		}
	},
}

var falconAxisResolver = familyAxisResolver{
	Name: "falcon",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "falcon")
	},
	DefaultBlockTopology: func(c *Config, _ string) (BlockTopology, bool) {
		if c.ParallelAttention {
			return ParallelResidual, true
		}
		return PreNorm, false
	},
	ApplyAxes: func(c *Config, h configJSONHints, _ string) {
		if c.IntermediateSize == 0 && c.HiddenSize > 0 {
			c.IntermediateSize = 4 * c.HiddenSize
		}
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
		if h.DenseMLP == nil {
			c.DenseMLP = true
		}
	},
}

var mptAxisResolver = familyAxisResolver{
	Name: "mpt",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "mpt")
	},
	ApplyAxes: func(c *Config, h configJSONHints, _ string) {
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
		if h.DenseMLP == nil {
			c.DenseMLP = true
		}
		if h.ActGeluErf == nil {
			c.ActGeluErf = true
		}
		if h.Alibi == nil {
			c.Alibi = true
		}
	},
}

var stablelmAxisResolver = familyAxisResolver{
	Name: "stablelm",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "stablelm")
	},
	ApplyAxes: func(c *Config, h configJSONHints, _ string) {
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
	},
}

var mixtralAxisResolver = familyAxisResolver{
	Name: "mixtral",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "mixtral")
	},
	ApplyMoEAxes: func(c *Config, h configJSONHints, _ string) {
		if c.NumExperts > 0 && h.NormTopKProb == nil {
			c.NormTopKProb = true
		}
	},
}

var gptossAxisResolver = familyAxisResolver{
	Name: "gptoss",
	Match: func(_ *Config, family string) bool {
		return strings.Contains(family, "gptoss")
	},
	SlidingWindowPattern: func(family string) int {
		if strings.Contains(family, "gptoss") {
			return 2
		}
		return 0
	},
}
