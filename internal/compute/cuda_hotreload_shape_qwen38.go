package compute

import (
	"slices"
	"strings"
)

var qwen38HotReloadShapePresets = map[string]CUDAHotReloadShape{
	"qwen38-27b": {
		RMSNormRows:    16,
		RMSNormDim:     5120,
		ElementwiseLen: 17408,
		GEMVInDim:      5120,
		GEMVOutRows:    5120,
		AttnPositions:  512,
		AttnHeads:      24,
		AttnKVHeads:    4,
		AttnHeadDim:    256,
	},
	"qwen38-32b": {
		RMSNormRows:    16,
		RMSNormDim:     5120,
		ElementwiseLen: 25600,
		GEMVInDim:      5120,
		GEMVOutRows:    5120,
		AttnPositions:  512,
		AttnHeads:      64,
		AttnKVHeads:    8,
		AttnHeadDim:    128,
	},
	"qwen38-35b-a3b": {
		RMSNormRows:    16,
		RMSNormDim:     2048,
		ElementwiseLen: 8192,
		GEMVInDim:      2048,
		GEMVOutRows:    2048,
		AttnPositions:  512,
		AttnHeads:      16,
		AttnKVHeads:    2,
		AttnHeadDim:    256,
	},
	"qwen38-mini": {
		RMSNormRows:    16,
		RMSNormDim:     2304,
		ElementwiseLen: 9216,
		GEMVInDim:      2304,
		GEMVOutRows:    2304,
		AttnPositions:  512,
		AttnHeads:      24,
		AttnKVHeads:    8,
		AttnHeadDim:    128,
	},
}

func Qwen38HotReloadShapePresets() map[string]CUDAHotReloadShape {
	out := make(map[string]CUDAHotReloadShape, len(qwen38HotReloadShapePresets))
	for k, v := range qwen38HotReloadShapePresets {
		out[k] = v
	}
	return out
}

func Qwen38HotReloadShapePresetNames() []string {
	names := make([]string, 0, len(qwen38HotReloadShapePresets))
	for k := range qwen38HotReloadShapePresets {
		names = append(names, k)
	}
	slices.Sort(names)
	return names
}

func LookupQwen38HotReloadShapePreset(name string) (CUDAHotReloadShape, bool) {
	sh, ok := qwen38HotReloadShapePresets[strings.ToLower(strings.TrimSpace(name))]
	return sh, ok
}
