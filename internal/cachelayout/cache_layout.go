package cachelayout

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
)

// Per-layer hybrid cache-type registry (#942). Hybrid token-mixer checkpoints
// (Qwen3.5/3.6 Gated-DeltaNet and later families) interleave full-attention layers
// (token-indexed, block-sliceable K/V) with linear-attention layers (an O(1)-per-
// sequence recurrent state). Consumers previously hard-coded this layout
// (qwen35_paged_swap.go, checkpoint.go); this registry derives it once at load from
// layer_types, dependency-free, avoiding an import cycle with internal/model.

// LayerKind names the token-mixer storage class of one decoder layer. It is the
// storage-granularity axis, orthogonal to which decode kernel the layer runs.
type LayerKind uint8

const (
	// LayerKindFullAttention is a full-causal-attention layer: token-indexed K/Kraw/V,
	// one row per position; block-sliceable, paged/evicted by token index.
	LayerKindFullAttention LayerKind = iota
	// LayerKindLinearAttention is a recurrent state-space layer (Gated-DeltaNet / Mamba):
	// an accumulated recurrent state plus a short causal-conv window, O(1) per sequence;
	// boundary-only, carried whole, never sliced by token index.
	LayerKindLinearAttention
	// LayerKindSlidingAttention is a sliding-window-attention layer: rotating window-capped
	// state rather than a token-indexed prefix, so it is boundary-only (not sliceable).
	LayerKindSlidingAttention
	// LayerKindUnknown is an unclassified/absent layer-type entry, treated conservatively
	// as boundary-only so an unrecognised hybrid cannot be sliced incorrectly.
	LayerKindUnknown
)

// String renders the kind for witnesses and operator readouts.
func (k LayerKind) String() string {
	switch k {
	case LayerKindFullAttention:
		return "full-attention"
	case LayerKindLinearAttention:
		return "linear-attention"
	case LayerKindSlidingAttention:
		return "sliding-attention"
	default:
		return "unknown"
	}
}

// SequenceAxis describes the token-indexed axis of a layer state, if it has one
// (a linear-attention layer has none).
type SequenceAxis struct {
	// TokenIndexed is true when this layer holds one state row per absolute position.
	TokenIndexed bool
	// Planes is the per-position plane count (K, Kraw, V => 3) for a token-indexed layer, 0 otherwise.
	Planes int
	// Stride is the per-position width in float32 for a token-indexed layer, else 0.
	Stride int
}

// StateAxis describes the recurrent/boundary-only state of a layer, if it has one
// (a full/sliding-attention layer has none).
type StateAxis struct {
	// Present is true when this layer carries an O(1) accumulated recurrent state.
	Present bool
	// ValueHeads, KeyHeadDim, ValueHeadDim, ConvKernel are the recurrent geometry; zero when absent.
	ValueHeads   int
	KeyHeadDim   int
	ValueHeadDim int
	ConvKernel   int
}

// WindowAxis describes the bounded rotating window state of a sliding-attention layer.
type WindowAxis struct {
	Present      bool
	WindowTokens int
	Planes       int
	Stride       int
}

// LayerCacheDescriptor is the per-layer storage descriptor the block-store/swap paths
// query instead of re-deriving a layout from constants.
type LayerCacheDescriptor struct {
	LayerIndex int       `json:"layer_index"`
	LayerType  string    `json:"layer_type"`
	Kind       LayerKind `json:"kind"`
	// Sliceable is true iff a token span of this layer state can be paged/evicted/swapped by token index.
	Sliceable bool `json:"sliceable"`
	// Sequence is the token-indexed axis metadata (empty for the linear class).
	Sequence SequenceAxis `json:"sequence"`
	// State is the recurrent/boundary-only axis metadata (empty for the attention classes).
	State  StateAxis  `json:"state"`
	Window WindowAxis `json:"window,omitzero"`
}

// ModelCacheLayout is the per-layer cache-type registry derived once at load from a
// config layer_types, plus the shared recurrent geometry; its Kind/Sliceable/axis
// fields are the single source of truth the swap and checkpoint seams route through.
type ModelCacheLayout struct {
	ModelID         string
	BlockSize       int
	ApproximateMode string
	// Layers is indexed by decoder layer; Layers[l].LayerIndex == l.
	Layers []LayerCacheDescriptor
	// Recurrent is the shared linear-attention geometry; zero when the model has no linear layers.
	Recurrent StateAxis
	// Stride is the token-indexed per-position width (NumKVHeads*HeadDim); 0 if unknown.
	Stride int
}

// CacheLayoutGeometry is the model geometry the registry needs; a plain struct (not a
// model.Config) so the registry stays dependency-free; callers adapt their config into it.
type CacheLayoutGeometry struct {
	ModelID             string
	BlockSize           int
	ApproximateMode     string
	NumKVHeads          int
	HeadDim             int
	SlidingWindow       int
	SlidingWindows      []int
	LinearNumValueHeads int
	LinearKeyHeadDim    int
	LinearValueHeadDim  int
	LinearConvKernelDim int
}

// LayoutSignatureSpec is the canonical JSON payload hashed by ModelCacheLayout.Signature.
type LayoutSignatureSpec struct {
	ModelID         string   `json:"model_id"`
	LayerCount      int      `json:"layer_count"`
	BlockSize       int      `json:"block_size"`
	Stride          int      `json:"stride,omitempty"`
	LayerKinds      []string `json:"layer_kinds"`
	LayerWindows    []int    `json:"layer_windows,omitempty"`
	ApproximateMode string   `json:"approximate_mode"`
}

// NewModelCacheLayout derives the per-layer registry from a config layer_types and
// geometry. Unknown/empty entries classify as LayerKindUnknown (boundary-only, not
// sliceable), so an unrecognised hybrid degrades per layer; same inputs yield an identical layout.
func NewModelCacheLayout(layerTypes []string, geom CacheLayoutGeometry) ModelCacheLayout {
	recurrent := StateAxis{
		Present:      false,
		ValueHeads:   geom.LinearNumValueHeads,
		KeyHeadDim:   geom.LinearKeyHeadDim,
		ValueHeadDim: geom.LinearValueHeadDim,
		ConvKernel:   geom.LinearConvKernelDim,
	}
	stride := geom.NumKVHeads * geom.HeadDim
	if stride < 0 {
		stride = 0
	}
	blockSize := geom.BlockSize
	if blockSize < 0 {
		blockSize = 0
	}

	layout := ModelCacheLayout{
		ModelID:         geom.ModelID,
		BlockSize:       blockSize,
		ApproximateMode: geom.ApproximateMode,
		Layers:          make([]LayerCacheDescriptor, len(layerTypes)),
		Recurrent:       recurrent,
		Stride:          stride,
	}
	for l, t := range layerTypes {
		d := LayerCacheDescriptor{LayerIndex: l, LayerType: t}
		switch t {
		case "full_attention":
			d.Kind = LayerKindFullAttention
			d.Sliceable = true
			d.Sequence = SequenceAxis{TokenIndexed: true, Planes: 3, Stride: stride}
		case "sliding_attention":
			win := geom.SlidingWindow
			if l < len(geom.SlidingWindows) && geom.SlidingWindows[l] > 0 {
				win = geom.SlidingWindows[l]
			}
			if win < 0 {
				win = 0
			}
			d.Kind = LayerKindSlidingAttention
			d.Sliceable = false
			d.Window = WindowAxis{Present: true, WindowTokens: win, Planes: 3, Stride: stride}
		case "linear_attention":
			d.Kind = LayerKindLinearAttention
			d.Sliceable = false
			d.State = recurrent
			d.State.Present = true
		default:
			d.Kind = LayerKindUnknown
			d.Sliceable = false
		}
		layout.Layers[l] = d
	}
	return layout
}

// WithBlockContext returns a copy of m stamped with persistence identity fields.
func (m ModelCacheLayout) WithBlockContext(modelID string, blockSize int, approximateMode string) ModelCacheLayout {
	if blockSize < 0 {
		blockSize = 0
	}
	m.ModelID = modelID
	m.BlockSize = blockSize
	m.ApproximateMode = approximateMode
	return m
}

// SignatureSpec builds the canonical layout descriptor serialized by SignatureJSON.
func (m ModelCacheLayout) SignatureSpec() LayoutSignatureSpec {
	kinds := make([]string, len(m.Layers))
	var windows []int
	hasWindow := false
	for _, d := range m.Layers {
		if d.Window.Present && d.Window.WindowTokens > 0 {
			hasWindow = true
			break
		}
	}
	if hasWindow {
		windows = make([]int, len(m.Layers))
	}
	for i, d := range m.Layers {
		kinds[i] = d.Kind.String()
		if hasWindow && d.Window.Present && d.Window.WindowTokens > 0 {
			windows[i] = d.Window.WindowTokens
		}
	}
	blockSize := m.BlockSize
	if blockSize < 0 {
		blockSize = 0
	}
	stride := m.Stride
	if stride < 0 {
		stride = 0
	}
	return LayoutSignatureSpec{
		ModelID:         m.ModelID,
		LayerCount:      len(m.Layers),
		BlockSize:       blockSize,
		Stride:          stride,
		LayerKinds:      kinds,
		LayerWindows:    windows,
		ApproximateMode: m.ApproximateMode,
	}
}

// SignatureJSON returns the deterministic canonical JSON representation of m's persisted identity.
func (m ModelCacheLayout) SignatureJSON() []byte {
	b, _ := json.Marshal(m.SignatureSpec())
	return b
}

// SignatureSum returns the SHA-256 digest of m.SignatureJSON().
func (m ModelCacheLayout) SignatureSum() [sha256.Size]byte {
	return sha256.Sum256(m.SignatureJSON())
}

// Signature returns the lowercase hex SHA-256 digest of m.SignatureJSON().
func (m ModelCacheLayout) Signature() string {
	sum := m.SignatureSum()
	return hex.EncodeToString(sum[:])
}

// Descriptor returns the storage descriptor for decoder layer l, or a zero-value
// boundary-only descriptor when l is out of range; an unknown layer is never
// reported sliceable.
func (m ModelCacheLayout) Descriptor(l int) LayerCacheDescriptor {
	if l < 0 || l >= len(m.Layers) {
		return LayerCacheDescriptor{LayerIndex: l, Kind: LayerKindUnknown, Sliceable: false}
	}
	return m.Layers[l]
}

// IsSliceable reports whether layer l state is token-indexed and block-sliceable.
func (m ModelCacheLayout) IsSliceable(l int) bool {
	return m.Descriptor(l).Sliceable
}

// KindOf returns layer l storage class (LayerKindUnknown when out of range).
func (m ModelCacheLayout) KindOf(l int) LayerKind {
	return m.Descriptor(l).Kind
}

// FullAttentionLayers returns the indices of the token-indexed full-attention layers in order.
func (m ModelCacheLayout) FullAttentionLayers() []int {
	var out []int
	for _, d := range m.Layers {
		if d.Kind == LayerKindFullAttention {
			out = append(out, d.LayerIndex)
		}
	}
	return out
}

// SlidingLayers returns the indices of the window-capped sliding-attention layers in order.
func (m ModelCacheLayout) SlidingLayers() []int {
	var out []int
	for _, d := range m.Layers {
		if d.Kind == LayerKindSlidingAttention {
			out = append(out, d.LayerIndex)
		}
	}
	return out
}

// SliceableLayers returns the indices of every token-indexed block-sliceable layer, in
// order.
func (m ModelCacheLayout) SliceableLayers() []int {
	var out []int
	for _, d := range m.Layers {
		if d.Sliceable {
			out = append(out, d.LayerIndex)
		}
	}
	return out
}

// RecurrentLayers returns the indices of the boundary-only linear-attention layers, in
// order.
func (m ModelCacheLayout) RecurrentLayers() []int {
	var out []int
	for _, d := range m.Layers {
		if d.Kind == LayerKindLinearAttention {
			out = append(out, d.LayerIndex)
		}
	}
	return out
}
