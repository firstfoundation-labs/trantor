package newmodel

import "fmt"

var prefixUnstableSemanticValues = map[string]map[string]string{
	"attention": {
		"bidirectional": "bidirectional attention violates causal prefix stability for incremental KV caching",
		"diffusion":     "diffusion block violates causal prefix stability for incremental KV caching",
		"non-causal":    "non-causal attention violates causal prefix stability for incremental KV caching",
	},
	"normalization": {
		"cross-sequence-norm": "cross-sequence normalization violates prefix stability for incremental caching",
		"sequence-layernorm":  "sequence-wide normalization violates prefix stability for incremental caching",
	},
	"quantization": {
		"per-tensor-dynamic-activation": "per-tensor dynamic activation quantization couples suffix statistics into cached prefix values",
	},
	"activation_quant": {
		"per-tensor-dynamic": "per-tensor dynamic activation quantization violates prefix stability for incremental caching",
	},
}

var nonShiftInvariantPositions = map[string]bool{
	"learned":  true,
	"absolute": true,
}

func CheckIncrementalAdmission(deltas []SemanticDelta) error {
	hasSlidingWindow := false
	posValue := ""
	for _, d := range deltas {
		if unstableByAxis, ok := prefixUnstableSemanticValues[d.Axis]; ok {
			if reason, bad := unstableByAxis[d.Value]; bad {
				return refuse(RefusalPrefixUnstableOp, d.Axis, fmt.Sprintf("%s (%q)", reason, d.Value))
			}
		}
		if d.Axis == "attention" && d.Value == "sliding-window" {
			hasSlidingWindow = true
		}
		if d.Axis == "position" {
			posValue = d.Value
		}
	}
	if hasSlidingWindow && nonShiftInvariantPositions[posValue] {
		return refuse(
			RefusalWindowPositionNotShiftInvariant,
			"position",
			fmt.Sprintf("sliding-window local renumbering is unsound with non-shift-invariant %q positional embeddings", posValue),
		)
	}
	return nil
}
