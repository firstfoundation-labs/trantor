package model

import "fmt"

var nanbeigeAxisResolver = familyAxisResolver{
	Name: "nanbeige",
	Match: func(c *Config, _ string) bool {
		return c.isNanbeige()
	},
	SkipDefaultHeadDim:  true,
	ValidateHeadAndLoop: (*Config).validateNanbeigeVariant,
}

func (c *Config) validateNanbeigeVariant(h configJSONHints) error {
	if c.NumLoops == 0 {
		c.NumLoops = 2
	}
	sharedCache := c.SharedCache || (h.SharedCache != nil && *h.SharedCache)
	if sharedCache {
		return &UnsupportedNanbeigeVariantError{
			Reason:      "shared_cache=true is not supported",
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: true,
		}
	}
	if h.LoopShareKV != nil && *h.LoopShareKV {
		return &UnsupportedNanbeigeVariantError{
			Reason:    "loop_share_kv=true is not supported",
			NumLayers: c.NumLayers,
			NumLoops:  c.NumLoops,
			HeadDim:   c.HeadDim,
		}
	}
	if h.SkipLoopFinalNorm != nil && *h.SkipLoopFinalNorm {
		return &UnsupportedNanbeigeVariantError{
			Reason:    "skip_loop_final_norm=true is not supported",
			NumLayers: c.NumLayers,
			NumLoops:  c.NumLoops,
			HeadDim:   c.HeadDim,
		}
	}
	if c.NumLayers != 22 {
		return &UnsupportedNanbeigeVariantError{
			Reason:      fmt.Sprintf("num_hidden_layers must be 22, got %d", c.NumLayers),
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: sharedCache,
		}
	}
	if c.NumLoops != 2 {
		return &UnsupportedNanbeigeVariantError{
			Reason:      fmt.Sprintf("num_loops must be 2, got %d", c.NumLoops),
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: sharedCache,
		}
	}
	if c.HeadDim != 128 {
		return &UnsupportedNanbeigeVariantError{
			Reason:      fmt.Sprintf("head_dim must be 128, got %d", c.HeadDim),
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: sharedCache,
		}
	}
	return nil
}
