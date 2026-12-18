package ggufload

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// GenericTensorRole classifies the structural role of a tensor within a
// declarative GGUF weight plan.
type GenericTensorRole string

const (
	RoleEmbedding   GenericTensorRole = "embedding"
	RoleOutput      GenericTensorRole = "output"
	RoleNorm        GenericTensorRole = "norm"
	RoleAttention   GenericTensorRole = "attention"
	RoleDenseFFN    GenericTensorRole = "dense_ffn"
	RoleRouter      GenericTensorRole = "router"
	RoleMoEExpert   GenericTensorRole = "moe_expert"
	RoleNVFP4Scale  GenericTensorRole = "nvfp4_scale"
	RoleLoopControl GenericTensorRole = "loop_control"
	RoleAuxiliary   GenericTensorRole = "auxiliary"
)

// GenericPlanDiagnostic codes for structured, deterministic refusal reporting.
const (
	DiagInvalidSpec           = "INVALID_SPEC"
	DiagDuplicateTensor       = "DUPLICATE_TENSOR"
	DiagUnsupportedDType      = "UNSUPPORTED_DTYPE"
	DiagAmbiguousType43       = "AMBIGUOUS_TYPE43_DIALECT"
	DiagDisallowedDType       = "DISALLOWED_DTYPE"
	DiagUnalignedDims         = "UNALIGNED_DIMS"
	DiagInvalidRank           = "INVALID_RANK"
	DiagMissingRequiredTensor = "MISSING_REQUIRED_TENSOR"
	DiagMissingSidecarScale   = "MISSING_SIDECAR_SCALE"
	DiagInvalidSidecarScale   = "INVALID_SIDECAR_SCALE"
	DiagUnmatchedTensor       = "UNMATCHED_TENSOR"
)

// GenericDTypeInfo describes the exact on-disk block geometry and sidecar
// requirements for a GGUF TensorType.
type GenericDTypeInfo struct {
	Type                 TensorType
	Name                 string
	BlockElements        uint64
	BlockBytes           uint64
	IsQuantized          bool
	RequiresSidecarScale bool
	SidecarSuffix        string
}

var genericDTypeTable = map[TensorType]GenericDTypeInfo{
	TensorF32: {
		Type:          TensorF32,
		Name:          "F32",
		BlockElements: 1,
		BlockBytes:    4,
		IsQuantized:   false,
	},
	TensorF16: {
		Type:          TensorF16,
		Name:          "F16",
		BlockElements: 1,
		BlockBytes:    2,
		IsQuantized:   false,
	},
	TensorBF16: {
		Type:          TensorBF16,
		Name:          "BF16",
		BlockElements: 1,
		BlockBytes:    2,
		IsQuantized:   false,
	},
	TensorQ4_0: {
		Type:          TensorQ4_0,
		Name:          "Q4_0",
		BlockElements: qk4,
		BlockBytes:    blockQ4_0Bytes,
		IsQuantized:   true,
	},
	TensorQ4_1: {
		Type:          TensorQ4_1,
		Name:          "Q4_1",
		BlockElements: qk4,
		BlockBytes:    blockQ4_1Bytes,
		IsQuantized:   true,
	},
	TensorQ5_0: {
		Type:          TensorQ5_0,
		Name:          "Q5_0",
		BlockElements: qk5,
		BlockBytes:    blockQ5_0Bytes,
		IsQuantized:   true,
	},
	TensorQ5_1: {
		Type:          TensorQ5_1,
		Name:          "Q5_1",
		BlockElements: qk5,
		BlockBytes:    blockQ5_1Bytes,
		IsQuantized:   true,
	},
	TensorQ8_0: {
		Type:          TensorQ8_0,
		Name:          "Q8_0",
		BlockElements: qk8_0,
		BlockBytes:    blockQ8_0Bytes,
		IsQuantized:   true,
	},
	TensorQ2_K: {
		Type:          TensorQ2_K,
		Name:          "Q2_K",
		BlockElements: qkK,
		BlockBytes:    blockQ2KBytes,
		IsQuantized:   true,
	},
	TensorQ3_K: {
		Type:          TensorQ3_K,
		Name:          "Q3_K",
		BlockElements: qkK,
		BlockBytes:    blockQ3KBytes,
		IsQuantized:   true,
	},
	TensorQ4_K: {
		Type:          TensorQ4_K,
		Name:          "Q4_K",
		BlockElements: qkK,
		BlockBytes:    blockQ4KBytes,
		IsQuantized:   true,
	},
	TensorQ5_K: {
		Type:          TensorQ5_K,
		Name:          "Q5_K",
		BlockElements: qkK,
		BlockBytes:    blockQ5KBytes,
		IsQuantized:   true,
	},
	TensorQ6_K: {
		Type:          TensorQ6_K,
		Name:          "Q6_K",
		BlockElements: qkK,
		BlockBytes:    blockQ6KBytes,
		IsQuantized:   true,
	},
	TensorIQ2_XXS: {
		Type:          TensorIQ2_XXS,
		Name:          "IQ2_XXS",
		BlockElements: qkK,
		BlockBytes:    blockIQ2XXSBytes,
		IsQuantized:   true,
	},
	TensorIQ2_XS: {
		Type:          TensorIQ2_XS,
		Name:          "IQ2_XS",
		BlockElements: qkK,
		BlockBytes:    blockIQ2XSBytes,
		IsQuantized:   true,
	},
	TensorIQ3_XXS: {
		Type:          TensorIQ3_XXS,
		Name:          "IQ3_XXS",
		BlockElements: qkK,
		BlockBytes:    blockIQ3XXSBytes,
		IsQuantized:   true,
	},
	TensorIQ1_S: {
		Type:          TensorIQ1_S,
		Name:          "IQ1_S",
		BlockElements: qkK,
		BlockBytes:    blockIQ1SBytes,
		IsQuantized:   true,
	},
	TensorIQ4_NL: {
		Type:          TensorIQ4_NL,
		Name:          "IQ4_NL",
		BlockElements: qkIQ4NL,
		BlockBytes:    blockIQ4NLBytes,
		IsQuantized:   true,
	},
	TensorIQ3_S: {
		Type:          TensorIQ3_S,
		Name:          "IQ3_S",
		BlockElements: qkIQ3S,
		BlockBytes:    blockIQ3SBytes,
		IsQuantized:   true,
	},
	TensorIQ2_S: {
		Type:          TensorIQ2_S,
		Name:          "IQ2_S",
		BlockElements: qkK,
		BlockBytes:    blockIQ2SBytes,
		IsQuantized:   true,
	},
	TensorIQ4_XS: {
		Type:          TensorIQ4_XS,
		Name:          "IQ4_XS",
		BlockElements: qkK,
		BlockBytes:    blockIQ4XSBytes,
		IsQuantized:   true,
	},
	TensorIQ1_M: {
		Type:          TensorIQ1_M,
		Name:          "IQ1_M",
		BlockElements: qkK,
		BlockBytes:    blockIQ1MBytes,
		IsQuantized:   true,
	},
	TensorMXFP4: {
		Type:          TensorMXFP4,
		Name:          "MXFP4",
		BlockElements: qkMXFP4,
		BlockBytes:    blockMXFP4Bytes,
		IsQuantized:   true,
	},
	TensorNVFP4: {
		Type:                 TensorNVFP4,
		Name:                 "NVFP4",
		BlockElements:        qkNVFP4,
		BlockBytes:           blockNVFP4Bytes,
		IsQuantized:          true,
		RequiresSidecarScale: true,
		SidecarSuffix:        ".scale",
	},
	TensorQ2_0: {
		Type:          TensorQ2_0,
		Name:          "Q2_0",
		BlockElements: 128,
		BlockBytes:    blockQ2_0Bytes,
		IsQuantized:   true,
	},
	TensorPQ2_0: {
		Type:          TensorPQ2_0,
		Name:          "PQ2_0",
		BlockElements: 128,
		BlockBytes:    blockPQ2_0Bytes,
		IsQuantized:   true,
	},
	TensorQ2_0G64: {
		Type:          TensorQ2_0G64,
		Name:          "Q2_0_G64",
		BlockElements: 64,
		BlockBytes:    blockQ2_0G64Bytes,
		IsQuantized:   true,
	},
	TensorQ1_0: {
		Type:          TensorQ1_0,
		Name:          "Q1_0",
		BlockElements: 128,
		BlockBytes:    blockQ1_0Bytes,
		IsQuantized:   true,
	},
	TensorHQQ4: {
		Type:          TensorHQQ4,
		Name:          "HQQ4",
		BlockElements: qkHQQ4,
		BlockBytes:    blockHQQ4Bytes,
		IsQuantized:   true,
	},
}

// GenericDTypeTraits returns the exact block geometry and sidecar metadata for t.
// Unknown or unsupported TensorType values return false and are never silently dropped.
func GenericDTypeTraits(t TensorType) (GenericDTypeInfo, bool) {
	info, ok := genericDTypeTable[t]
	return info, ok
}

// GenericTensorPayloadBytes computes the exact on-disk payload byte length for
// a tensor of type t and GGUF dims (innermost dimension first).
func GenericTensorPayloadBytes(t TensorType, dims []uint64) (uint64, error) {
	info, ok := GenericDTypeTraits(t)
	if !ok {
		return 0, fmt.Errorf("gguf generic plan: unsupported tensor dtype %s", t)
	}
	if len(dims) == 0 {
		return 0, fmt.Errorf("gguf generic plan: %s tensor has empty dims", info.Name)
	}
	for i, d := range dims {
		if d == 0 {
			return 0, fmt.Errorf("gguf generic plan: %s tensor has zero dimension at axis %d (%v)", info.Name, i, dims)
		}
	}
	if dims[0]%info.BlockElements != 0 {
		return 0, fmt.Errorf("gguf generic plan: %s innermost dim %d is not divisible by block size %d", info.Name, dims[0], info.BlockElements)
	}
	rowBlocks := dims[0] / info.BlockElements
	total, ok := mulUint64Checked(rowBlocks, info.BlockBytes)
	if !ok {
		return 0, fmt.Errorf("gguf generic plan: %s row byte size overflows uint64 for dims %v", info.Name, dims)
	}
	for i := 1; i < len(dims); i++ {
		total, ok = mulUint64Checked(total, dims[i])
		if !ok {
			return 0, fmt.Errorf("gguf generic plan: %s payload byte size overflows uint64 for dims %v", info.Name, dims)
		}
	}
	return total, nil
}

func mulUint64Checked(a, b uint64) (uint64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxUint64/b {
		return 0, false
	}
	return a * b, true
}

// GenericTensorRule declares a tensor-name pattern, structural role, rank
// constraints, and allowed GGUF dtypes for a weight plan.
type GenericTensorRule struct {
	Name          string
	Role          GenericTensorRole
	Pattern       string
	LayerScoped   bool
	LayerStart    int
	LayerEnd      int
	LoopScoped    bool   // use the file's [loop.start, loop.end) instead of all layers
	Rows          uint64 // nonzero requires a matrix with this many rows
	MinRank       int
	MaxRank       int
	AllowedDTypes []TensorType
	Required      bool
}

// GenericWeightPlanSpec declares the complete tensor contract for a model family.
type GenericWeightPlanSpec struct {
	Family          string
	Arch            string
	NumLayers       int
	HasLoop         bool
	Rules           []GenericTensorRule
	RejectUnmatched bool
}

// BoundGenericTensor is a validated, role-bound GGUF tensor entry.
type BoundGenericTensor struct {
	Name          string
	CanonicalName string
	Role          GenericTensorRole
	RuleName      string
	Layer         int
	Type          TensorType
	DType         GenericDTypeInfo
	Dims          []uint64
	PayloadBytes  uint64
	Offset        uint64
	FileOffset    int64
	ScaleTensor   string
	ScaleDims     []uint64
}

// GenericPlanDiagnostic records a single structured validation failure.
type GenericPlanDiagnostic struct {
	Code   string
	Tensor string
	Rule   string
	Layer  int
	Detail string
}

// GenericPlanError aggregates all deterministic diagnostics produced while
// compiling a GenericWeightPlanSpec against a GGUF File.
type GenericPlanError struct {
	Family      string
	Diagnostics []GenericPlanDiagnostic
}

func (e *GenericPlanError) Error() string {
	if e == nil || len(e.Diagnostics) == 0 {
		return "gguf generic plan: unknown error"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "gguf generic plan (%s): %d diagnostic(s):", e.Family, len(e.Diagnostics))
	limit := len(e.Diagnostics)
	if limit > 8 {
		limit = 8
	}
	for i := 0; i < limit; i++ {
		d := e.Diagnostics[i]
		fmt.Fprintf(&b, "\n  [%s] tensor=%s rule=%s layer=%d: %s", d.Code, d.Tensor, d.Rule, d.Layer, d.Detail)
	}
	if len(e.Diagnostics) > limit {
		fmt.Fprintf(&b, "\n  ... and %d more", len(e.Diagnostics)-limit)
	}
	return b.String()
}

// BoundGenericWeightPlan is the compiled, validated tensor binding plan for a GGUF File.
type BoundGenericWeightPlan struct {
	Family            string
	Arch              string
	NumLayers         int
	Tensors           []BoundGenericTensor
	ByName            map[string]BoundGenericTensor
	ByRole            map[GenericTensorRole][]BoundGenericTensor
	DTypeCounts       map[string]int
	TotalPayloadBytes uint64
	Diagnostics       []GenericPlanDiagnostic
}

// OK reports whether the plan compiled with zero diagnostics.
func (p *BoundGenericWeightPlan) OK() bool {
	return p != nil && len(p.Diagnostics) == 0
}

// CompileGenericWeightPlan validates every tensor in f.Tensors against spec,
// checks required roles/layers, verifies dtype traits, type-43 dialect provenance,
// rank, block alignment, payload bytes, and NVFP4 .scale sidecars. It never
// silently drops an unknown, disallowed, or unmatched tensor.
func CompileGenericWeightPlan(f *File, spec GenericWeightPlanSpec) (*BoundGenericWeightPlan, error) {
	arch := strings.TrimSpace(spec.Arch)
	if arch == "" && f != nil {
		if a, ok := f.String("general.architecture"); ok {
			arch = strings.TrimSpace(a)
		}
	}
	family := strings.TrimSpace(spec.Family)
	if family == "" {
		family = arch
	}
	if arch == "" {
		arch = family
	}

	plan := &BoundGenericWeightPlan{
		Family:      family,
		Arch:        arch,
		NumLayers:   spec.NumLayers,
		ByName:      make(map[string]BoundGenericTensor),
		ByRole:      make(map[GenericTensorRole][]BoundGenericTensor),
		DTypeCounts: make(map[string]int),
	}

	addDiag := func(code, tensor, rule string, layer int, format string, args ...any) {
		plan.Diagnostics = append(plan.Diagnostics, GenericPlanDiagnostic{
			Code:   code,
			Tensor: tensor,
			Rule:   rule,
			Layer:  layer,
			Detail: fmt.Sprintf(format, args...),
		})
	}

	if f == nil {
		addDiag(DiagInvalidSpec, "", "", -1, "nil GGUF file")
		return finalizeGenericPlan(plan)
	}
	if spec.NumLayers < 0 {
		addDiag(DiagInvalidSpec, "", "", -1, "negative NumLayers=%d", spec.NumLayers)
		return finalizeGenericPlan(plan)
	}
	if len(spec.Rules) == 0 {
		addDiag(DiagInvalidSpec, "", "", -1, "weight plan spec has no rules")
		return finalizeGenericPlan(plan)
	}
	// Resolve the loop range on a private copy. One preset can be shared
	// across files with different prelude and coda lengths.
	var resolvedLoop bool
	var start, end uint64
	for i, r := range spec.Rules {
		if !r.LoopScoped {
			continue
		}
		if !resolvedLoop {
			var okStart, okEnd bool
			start, okStart = f.Uint64(arch + ".loop.start")
			end, okEnd = f.Uint64(arch + ".loop.end")
			if !spec.HasLoop || !okStart || !okEnd || start >= end || end > uint64(spec.NumLayers) {
				addDiag(DiagInvalidSpec, "", r.Name, -1, "expected 0 <= %s.loop.start < %s.loop.end <= %d, got [%d,%d) (present: %t,%t)", arch, arch, spec.NumLayers, start, end, okStart, okEnd)
				return finalizeGenericPlan(plan)
			}
			spec.Rules = append([]GenericTensorRule(nil), spec.Rules...)
			resolvedLoop = true
		}
		spec.Rules[i].LayerStart, spec.Rules[i].LayerEnd = int(start), int(end)
	}

	present := make(map[string]TensorInfo, len(f.Tensors))
	for _, t := range f.Tensors {
		if _, dup := present[t.Name]; dup {
			addDiag(DiagDuplicateTensor, t.Name, "", parseTensorLayer(t.Name), "duplicate tensor name in GGUF directory")
			continue
		}
		present[t.Name] = t
	}

	type ruleMatchKey struct {
		ruleIdx int
		layer   int
	}
	matchedRuleLayers := make(map[ruleMatchKey]int)

	for _, t := range f.Tensors {
		layer := parseTensorLayer(t.Name)

		if err := f.validateType43DialectForTensor(t); err != nil {
			plan.DTypeCounts["TensorType(43)"]++
			addDiag(DiagAmbiguousType43, t.Name, "", layer, "%v", err)
			continue
		}

		dtypeInfo, ok := GenericDTypeTraits(t.Type)
		if !ok {
			plan.DTypeCounts[t.Type.String()]++
			addDiag(DiagUnsupportedDType, t.Name, "", layer, "unsupported GGUF tensor dtype %s (zero silent drops)", t.Type)
			continue
		}
		plan.DTypeCounts[dtypeInfo.Name]++

		payloadBytes, err := GenericTensorPayloadBytes(t.Type, t.Dims)
		if err != nil {
			addDiag(DiagUnalignedDims, t.Name, "", layer, "%v", err)
			continue
		}

		ruleIdx, matchedRule, matchedLayer, matched := matchGenericRule(spec.Rules, t.Name)
		if !matched {
			if spec.RejectUnmatched {
				addDiag(DiagUnmatchedTensor, t.Name, "", layer, "tensor does not match any rule in %s plan", family)
			}
			continue
		}

		tensorValid := true
		rank := len(t.Dims)
		if matchedRule.Rows != 0 && (rank != 2 || t.Dims[1] != matchedRule.Rows) {
			addDiag(DiagInvalidRank, t.Name, matchedRule.Name, matchedLayer, "expected a matrix with %d rows, got dims=%v", matchedRule.Rows, t.Dims)
			tensorValid = false
		}
		if matchedRule.MinRank > 0 && rank < matchedRule.MinRank {
			addDiag(DiagInvalidRank, t.Name, matchedRule.Name, matchedLayer, "rank %d < min rank %d (dims=%v)", rank, matchedRule.MinRank, t.Dims)
			tensorValid = false
		}
		if matchedRule.MaxRank > 0 && rank > matchedRule.MaxRank {
			addDiag(DiagInvalidRank, t.Name, matchedRule.Name, matchedLayer, "rank %d > max rank %d (dims=%v)", rank, matchedRule.MaxRank, t.Dims)
			tensorValid = false
		}

		if len(matchedRule.AllowedDTypes) > 0 && !containsTensorType(matchedRule.AllowedDTypes, t.Type) {
			addDiag(DiagDisallowedDType, t.Name, matchedRule.Name, matchedLayer,
				"dtype %s is not permitted for role %s (allowed: %s)",
				dtypeInfo.Name, matchedRule.Role, formatAllowedDTypes(matchedRule.AllowedDTypes))
			tensorValid = false
		}

		var scaleName string
		var scaleDims []uint64
		if dtypeInfo.RequiresSidecarScale {
			wantScale := sidecarScaleName(t.Name, dtypeInfo.SidecarSuffix)
			scaleInfo, hasScale := present[wantScale]
			if !hasScale {
				addDiag(DiagMissingSidecarScale, t.Name, matchedRule.Name, matchedLayer,
					"%s tensor requires companion sidecar %s", dtypeInfo.Name, wantScale)
				tensorValid = false
			} else if err := validateNVFP4Sidecar(t, scaleInfo); err != nil {
				addDiag(DiagInvalidSidecarScale, t.Name, matchedRule.Name, matchedLayer, "%v", err)
				tensorValid = false
			} else {
				scaleName = scaleInfo.Name
				scaleDims = append([]uint64(nil), scaleInfo.Dims...)
			}
		}

		if !tensorValid {
			continue
		}

		matchedRuleLayers[ruleMatchKey{ruleIdx: ruleIdx, layer: matchedLayer}]++

		canonName, _ := CanonicalTensorNameArch(t.Name, arch)
		bound := BoundGenericTensor{
			Name:          t.Name,
			CanonicalName: canonName,
			Role:          matchedRule.Role,
			RuleName:      matchedRule.Name,
			Layer:         matchedLayer,
			Type:          t.Type,
			DType:         dtypeInfo,
			Dims:          append([]uint64(nil), t.Dims...),
			PayloadBytes:  payloadBytes,
			Offset:        t.Offset,
			FileOffset:    t.FileOffset,
			ScaleTensor:   scaleName,
			ScaleDims:     scaleDims,
		}
		plan.Tensors = append(plan.Tensors, bound)
		plan.ByName[bound.Name] = bound
		plan.ByRole[bound.Role] = append(plan.ByRole[bound.Role], bound)
		plan.TotalPayloadBytes += payloadBytes
	}

	for idx, r := range spec.Rules {
		if !r.Required {
			continue
		}
		isLayerScoped := r.LayerScoped || strings.Contains(r.Pattern, "{layer}")
		if !isLayerScoped {
			if matchedRuleLayers[ruleMatchKey{ruleIdx: idx, layer: -1}] == 0 {
				addDiag(DiagMissingRequiredTensor, r.Pattern, r.Name, -1, "required global tensor %q is missing", r.Pattern)
			}
			continue
		}
		start, end := 0, spec.NumLayers
		if r.LayerEnd > r.LayerStart {
			start, end = r.LayerStart, r.LayerEnd
		}
		for l := start; l < end; l++ {
			if matchedRuleLayers[ruleMatchKey{ruleIdx: idx, layer: l}] == 0 {
				want := strings.ReplaceAll(r.Pattern, "{layer}", strconv.Itoa(l))
				addDiag(DiagMissingRequiredTensor, want, r.Name, l, "required layer %d tensor %q is missing", l, want)
			}
		}
	}

	return finalizeGenericPlan(plan)
}

func finalizeGenericPlan(plan *BoundGenericWeightPlan) (*BoundGenericWeightPlan, error) {
	sort.Slice(plan.Tensors, func(i, j int) bool {
		return plan.Tensors[i].Name < plan.Tensors[j].Name
	})
	for role := range plan.ByRole {
		s := plan.ByRole[role]
		sort.Slice(s, func(i, j int) bool {
			return s[i].Name < s[j].Name
		})
	}
	sort.SliceStable(plan.Diagnostics, func(i, j int) bool {
		a, b := plan.Diagnostics[i], plan.Diagnostics[j]
		if a.Code != b.Code {
			return a.Code < b.Code
		}
		if a.Tensor != b.Tensor {
			return a.Tensor < b.Tensor
		}
		if a.Layer != b.Layer {
			return a.Layer < b.Layer
		}
		if a.Rule != b.Rule {
			return a.Rule < b.Rule
		}
		return a.Detail < b.Detail
	})
	if len(plan.Diagnostics) > 0 {
		return plan, &GenericPlanError{
			Family:      plan.Family,
			Diagnostics: plan.Diagnostics,
		}
	}
	return plan, nil
}

func sidecarScaleName(tensorName, suffix string) string {
	if suffix == "" {
		suffix = ".scale"
	}
	if strings.HasSuffix(tensorName, ".weight") {
		return strings.TrimSuffix(tensorName, ".weight") + suffix
	}
	return tensorName + suffix
}

func validateNVFP4Sidecar(weight, scale TensorInfo) error {
	if scale.Type != TensorF32 {
		return fmt.Errorf("NVFP4 sidecar %s has dtype %s, want F32", scale.Name, scale.Type)
	}
	if len(scale.Dims) != 1 || scale.Dims[0] == 0 {
		return fmt.Errorf("NVFP4 sidecar %s has invalid dims %v, want 1D non-empty vector", scale.Name, scale.Dims)
	}
	if len(weight.Dims) == 3 && scale.Dims[0] != weight.Dims[2] {
		return fmt.Errorf("NVFP4 sidecar %s len=%d does not match expert count %d of %s",
			scale.Name, scale.Dims[0], weight.Dims[2], weight.Name)
	}
	return nil
}

func parseTensorLayer(name string) int {
	if !strings.HasPrefix(name, "blk.") {
		return -1
	}
	rest := strings.TrimPrefix(name, "blk.")
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return -1
	}
	n, err := strconv.Atoi(rest[:dot])
	if err != nil || n < 0 {
		return -1
	}
	return n
}

func matchGenericRule(rules []GenericTensorRule, tensorName string) (int, GenericTensorRule, int, bool) {
	layer := parseTensorLayer(tensorName)
	for i, r := range rules {
		isLayerScoped := r.LayerScoped || strings.Contains(r.Pattern, "{layer}")
		if isLayerScoped {
			if layer < 0 || (r.LayerEnd > r.LayerStart && (layer < r.LayerStart || layer >= r.LayerEnd)) {
				continue
			}
			expanded := strings.ReplaceAll(r.Pattern, "{layer}", strconv.Itoa(layer))
			if wildcardMatch(expanded, tensorName) {
				return i, r, layer, true
			}
			continue
		}
		if wildcardMatch(r.Pattern, tensorName) {
			return i, r, -1, true
		}
	}
	return -1, GenericTensorRule{}, -1, false
}

// wildcardMatch matches s against pattern where '*' matches zero or more bytes.
func wildcardMatch(pattern, s string) bool {
	if !strings.Contains(pattern, "*") {
		return pattern == s
	}
	parts := strings.Split(pattern, "*")
	if !strings.HasPrefix(s, parts[0]) {
		return false
	}
	s = s[len(parts[0]):]
	last := parts[len(parts)-1]
	if !strings.HasSuffix(s, last) {
		return false
	}
	s = s[:len(s)-len(last)]
	for _, part := range parts[1 : len(parts)-1] {
		idx := strings.Index(s, part)
		if idx < 0 {
			return false
		}
		s = s[idx+len(part):]
	}
	return true
}

func containsTensorType(allowed []TensorType, target TensorType) bool {
	for _, a := range allowed {
		if a == target {
			return true
		}
	}
	return false
}

func formatAllowedDTypes(allowed []TensorType) string {
	names := make([]string, len(allowed))
	for i, t := range allowed {
		if info, ok := GenericDTypeTraits(t); ok {
			names[i] = info.Name
		} else {
			names[i] = t.String()
		}
	}
	return strings.Join(names, ",")
}

var (
	genericNormDTypes = []TensorType{
		TensorF32, TensorF16, TensorBF16,
	}
	genericDenseWeightDTypes = []TensorType{
		TensorF32, TensorF16, TensorBF16,
		TensorQ8_0, TensorQ6_K, TensorQ5_K, TensorQ5_1, TensorQ5_0, TensorQ4_K, TensorQ4_1, TensorQ3_K, TensorQ2_K,
		TensorQ4_0, TensorIQ4_XS, TensorIQ4_NL, TensorMXFP4,
	}
	genericMoEExpertDTypes = []TensorType{
		TensorF32, TensorF16, TensorBF16,
		TensorQ8_0, TensorQ6_K, TensorQ5_K, TensorQ5_1, TensorQ5_0, TensorQ4_K, TensorQ4_1, TensorQ3_K, TensorQ2_K,
		TensorQ4_0, TensorIQ4_XS, TensorIQ4_NL, TensorMXFP4, TensorNVFP4,
	}
)

// ManifestPreflightGenericPlan runs BuildManifestPreflight alongside
// CompileGenericWeightPlan without altering BuildManifestPreflight behavior.
func ManifestPreflightGenericPlan(f *File, spec GenericWeightPlanSpec) (ManifestPreflight, *BoundGenericWeightPlan, error) {
	preflight := BuildManifestPreflight(ManifestPreflightInput{File: f})
	plan, err := CompileGenericWeightPlan(f, spec)
	return preflight, plan, err
}
