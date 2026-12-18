package compute

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
)

type OpID string
type OpDType string
type OpLayoutContract string
type OpBackend string

const (
	OpRMSNorm          OpID = "rmsnorm"
	OpSwiGLU           OpID = "swiglu"
	OpResidualAdd      OpID = "residual_add"
	OpArgmax           OpID = "argmax"
	OpRoPE             OpID = "rope"
	OpQ3KGEMV          OpID = "q3k_gemv"
	OpQ4KGEMV          OpID = "q4_k_gemv"
	OpQ6KGEMV          OpID = "q6_k_gemv"
	OpQ80GEMV          OpID = "q8_0_gemv"
	OpNVFP4GEMV        OpID = "nvfp4_gemv"
	OpNVFP4GEMM        OpID = "nvfp4_gemm"
	OpMXFP8GEMV        OpID = "mxfp8_gemv"
	OpDecodeAttnGQA    OpID = "decode_attn_gqa"
	OpFlashAttention   OpID = "flash_attention"
	OpPagedGQA         OpID = "paged_gqa"
	OpGDNDecode        OpID = "gdn_decode"
	OpGDNPrefill       OpID = "gdn_prefill"
	OpRoutedExpertGEMV OpID = "routed_expert_gemv"
	OpBF16GELULUT      OpID = "bf16_gelu_lut"
	OpKV6Bit           OpID = "kv_6bit"
	OpFP6FP8QMMA       OpID = "fp6_fp8_qmma"
)

const (
	OpDTypeFP32    OpDType = "fp32"
	OpDTypeFP16    OpDType = "fp16"
	OpDTypeBF16    OpDType = "bf16"
	OpDTypeQ3K     OpDType = "q3_k"
	OpDTypeQ4K     OpDType = "q4_k"
	OpDTypeQ6K     OpDType = "q6_k"
	OpDTypeQ80     OpDType = "q8_0"
	OpDTypeNVFP4   OpDType = "nvfp4"
	OpDTypeMXFP8   OpDType = "mxfp8"
	OpDTypeFP8E4M3 OpDType = "fp8_e4m3"
	OpDTypeFP6E2M3 OpDType = "fp6_e2m3"
	OpDTypeKV6     OpDType = "kv6"
	OpDTypeAny     OpDType = "*"
)

const (
	OpLayoutRowMajor          OpLayoutContract = "row-major"
	OpLayoutTileSwizzled      OpLayoutContract = "tile-swizzled"
	OpLayoutColumnInterleaved OpLayoutContract = "column-interleaved"
	OpLayoutAny               OpLayoutContract = "*"
)

const (
	OpBackendCUDA   OpBackend = "cuda"
	OpBackendMetal  OpBackend = "metal"
	OpBackendVulkan OpBackend = "vulkan"
	OpBackendROCm   OpBackend = "rocm"
	OpBackendCPU    OpBackend = "cpu"
	OpBackendAny    OpBackend = "*"
)

var (
	ErrOpDispatchInvalidKey        = errors.New("op dispatch: invalid key")
	ErrOpDispatchNilInvoke         = errors.New("op dispatch: nil invoke function")
	ErrOpDispatchNotFound          = errors.New("op dispatch: kernel not found")
	ErrOpDispatchNoRollback        = errors.New("op dispatch: no previous kernel to rollback")
	errOpDispatchGenerationChanged = errors.New("op dispatch: current kernel generation changed")
)

type OpDispatchKey struct {
	OpID    OpID             `json:"op_id"`
	DType   OpDType          `json:"dtype"`
	Layout  OpLayoutContract `json:"layout"`
	Backend OpBackend        `json:"backend"`
	Arch    string           `json:"arch"`
}

func (k OpDispatchKey) Normalized() OpDispatchKey {
	op := OpID(strings.ToLower(strings.TrimSpace(string(k.OpID))))
	dtype := OpDType(strings.ToLower(strings.TrimSpace(string(k.DType))))
	if dtype == "" {
		dtype = OpDTypeAny
	}
	layout := OpLayoutContract(strings.ToLower(strings.TrimSpace(string(k.Layout))))
	if layout == "" {
		layout = OpLayoutAny
	}
	backend := OpBackend(strings.ToLower(strings.TrimSpace(string(k.Backend))))
	if backend == "" {
		backend = OpBackendAny
	}
	arch := strings.ToLower(strings.TrimSpace(k.Arch))
	if arch == "" {
		arch = "*"
	}
	return OpDispatchKey{
		OpID:    op,
		DType:   dtype,
		Layout:  layout,
		Backend: backend,
		Arch:    arch,
	}
}

func (k OpDispatchKey) String() string {
	n := k.Normalized()
	return fmt.Sprintf("%s|%s|%s|%s|%s", n.OpID, n.DType, n.Layout, n.Backend, n.Arch)
}

func (k OpDispatchKey) valid() bool {
	return k.OpID != "" && k.OpID != "*"
}

type OpInvokeRequest struct {
	ModelFamily string         `json:"model_family,omitempty"`
	Key         OpDispatchKey  `json:"key"`
	Rows        int            `json:"rows,omitempty"`
	Cols        int            `json:"cols,omitempty"`
	Params      map[string]any `json:"params,omitempty"`
}

type OpInvokeResult struct {
	Backend       OpBackend `json:"backend"`
	Arch          string    `json:"arch"`
	Symbol        string    `json:"symbol"`
	Source        string    `json:"source"`
	Generation    uint64    `json:"generation"`
	FallbackDepth int       `json:"fallback_depth"`
	OutputDigest  string    `json:"output_digest,omitempty"`
}

type OpKernelInvokeFunc func(ctx context.Context, req OpInvokeRequest) (OpInvokeResult, error)

type OpKernelEntry struct {
	Key          OpDispatchKey      `json:"key"`
	Symbol       string             `json:"symbol"`
	Source       string             `json:"source"`
	BundleDigest string             `json:"bundle_digest,omitempty"`
	Priority     int                `json:"priority"`
	Generation   uint64             `json:"generation"`
	Invoke       OpKernelInvokeFunc `json:"-"`
}

type OpDispatchStats struct {
	RegisteredCount int    `json:"registered_count"`
	Generation      uint64 `json:"generation"`
	Dispatches      uint64 `json:"dispatches"`
	ExactHits       uint64 `json:"exact_hits"`
	FallbackHits    uint64 `json:"fallback_hits"`
	Rollbacks       uint64 `json:"rollbacks"`
}

type OpDispatchRegistry struct {
	mu           sync.RWMutex
	entries      map[OpDispatchKey]OpKernelEntry
	history      map[OpDispatchKey][]OpKernelEntry
	generation   uint64
	rollbacks    uint64
	dispatches   atomic.Uint64
	exactHits    atomic.Uint64
	fallbackHits atomic.Uint64
}

func NewOpDispatchRegistry() *OpDispatchRegistry {
	return &OpDispatchRegistry{
		entries: make(map[OpDispatchKey]OpKernelEntry),
		history: make(map[OpDispatchKey][]OpKernelEntry),
	}
}

func (r *OpDispatchRegistry) Register(entry OpKernelEntry) (uint64, error) {
	entry.Key = entry.Key.Normalized()
	if !entry.Key.valid() {
		return 0, ErrOpDispatchInvalidKey
	}
	if entry.Invoke == nil {
		return 0, ErrOpDispatchNilInvoke
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	r.generation++
	entry.Generation = r.generation
	if prev, ok := r.entries[entry.Key]; ok {
		r.history[entry.Key] = append(r.history[entry.Key], prev)
	}
	r.entries[entry.Key] = entry
	return entry.Generation, nil
}

func (r *OpDispatchRegistry) Unregister(key OpDispatchKey) bool {
	norm := key.Normalized()
	if !norm.valid() {
		return false
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if _, ok := r.entries[norm]; !ok {
		return false
	}
	delete(r.entries, norm)
	delete(r.history, norm)
	r.generation++
	return true
}

func (r *OpDispatchRegistry) Rollback(key OpDispatchKey) (OpKernelEntry, error) {
	return r.rollback(key, 0, false, nil)
}

// beforeRestore runs after the ownership check and before the registry changes.
// It must not call back into the registry.
func (r *OpDispatchRegistry) rollback(key OpDispatchKey, expectedGeneration uint64, allowRemoval bool, beforeRestore func(OpKernelEntry) error) (OpKernelEntry, error) {
	norm := key.Normalized()
	if !norm.valid() {
		return OpKernelEntry{}, ErrOpDispatchInvalidKey
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	current := r.entries[norm]
	if expectedGeneration != 0 && current.Generation != expectedGeneration {
		return OpKernelEntry{}, fmt.Errorf("%w: %s (expected %d, found %d)", errOpDispatchGenerationChanged, norm, expectedGeneration, current.Generation)
	}
	stack := r.history[norm]
	if len(stack) == 0 && !allowRemoval {
		return OpKernelEntry{}, ErrOpDispatchNoRollback
	}
	var prev OpKernelEntry
	if len(stack) > 0 {
		prev = stack[len(stack)-1]
		stack = stack[:len(stack)-1]
	}
	if beforeRestore != nil {
		if err := beforeRestore(prev); err != nil {
			return OpKernelEntry{}, err
		}
	}
	if len(stack) == 0 {
		delete(r.history, norm)
	} else {
		r.history[norm] = stack
	}

	r.generation++
	r.rollbacks++
	prev.Generation = r.generation
	if prev.Invoke == nil {
		delete(r.entries, norm)
	} else {
		r.entries[norm] = prev
	}
	return prev, nil
}

func (r *OpDispatchRegistry) Resolve(key OpDispatchKey) (OpKernelEntry, int, error) {
	norm := key.Normalized()
	if !norm.valid() {
		return OpKernelEntry{}, -1, ErrOpDispatchInvalidKey
	}

	candidates := [10]OpDispatchKey{
		{OpID: norm.OpID, DType: norm.DType, Layout: norm.Layout, Backend: norm.Backend, Arch: norm.Arch},
		{OpID: norm.OpID, DType: norm.DType, Layout: norm.Layout, Backend: norm.Backend, Arch: "*"},
		{OpID: norm.OpID, DType: norm.DType, Layout: OpLayoutAny, Backend: norm.Backend, Arch: norm.Arch},
		{OpID: norm.OpID, DType: norm.DType, Layout: OpLayoutAny, Backend: norm.Backend, Arch: "*"},
		{OpID: norm.OpID, DType: OpDTypeAny, Layout: norm.Layout, Backend: norm.Backend, Arch: "*"},
		{OpID: norm.OpID, DType: OpDTypeAny, Layout: OpLayoutAny, Backend: norm.Backend, Arch: "*"},
		{OpID: norm.OpID, DType: norm.DType, Layout: norm.Layout, Backend: OpBackendCPU, Arch: "*"},
		{OpID: norm.OpID, DType: norm.DType, Layout: OpLayoutAny, Backend: OpBackendCPU, Arch: "*"},
		{OpID: norm.OpID, DType: OpDTypeAny, Layout: OpLayoutAny, Backend: OpBackendCPU, Arch: "*"},
		{OpID: norm.OpID, DType: OpDTypeAny, Layout: OpLayoutAny, Backend: OpBackendAny, Arch: "*"},
	}

	r.mu.RLock()
	defer r.mu.RUnlock()

	for depth, cand := range candidates {
		if norm.Backend == OpBackendCPU && depth >= 6 && depth <= 8 {
			continue
		}
		if entry, ok := r.entries[cand]; ok {
			return entry, depth, nil
		}
	}
	return OpKernelEntry{}, -1, ErrOpDispatchNotFound
}

func (r *OpDispatchRegistry) Dispatch(ctx context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
	entry, depth, err := r.Resolve(req.Key)
	if err != nil {
		return OpInvokeResult{}, err
	}

	r.dispatches.Add(1)
	if depth == 0 {
		r.exactHits.Add(1)
	} else {
		r.fallbackHits.Add(1)
	}

	res, err := entry.Invoke(ctx, req)
	if err != nil {
		return res, err
	}

	res.FallbackDepth = depth
	if res.Generation == 0 {
		res.Generation = entry.Generation
	}
	if res.Symbol == "" {
		res.Symbol = entry.Symbol
	}
	if res.Source == "" {
		res.Source = entry.Source
	}
	if res.Backend == "" {
		res.Backend = entry.Key.Backend
	}
	if res.Arch == "" {
		res.Arch = entry.Key.Arch
	}
	return res, nil
}

func (r *OpDispatchRegistry) Snapshot() []OpKernelEntry {
	r.mu.RLock()
	out := make([]OpKernelEntry, 0, len(r.entries))
	for _, entry := range r.entries {
		out = append(out, entry)
	}
	r.mu.RUnlock()

	slices.SortFunc(out, func(a, b OpKernelEntry) int {
		return strings.Compare(a.Key.String(), b.Key.String())
	})
	return out
}

func (r *OpDispatchRegistry) Stats() OpDispatchStats {
	r.mu.RLock()
	regCount := len(r.entries)
	gen := r.generation
	rollbacks := r.rollbacks
	r.mu.RUnlock()

	return OpDispatchStats{
		RegisteredCount: regCount,
		Generation:      gen,
		Dispatches:      r.dispatches.Load(),
		ExactHits:       r.exactHits.Load(),
		FallbackHits:    r.fallbackHits.Load(),
		Rollbacks:       rollbacks,
	}
}

func (r *OpDispatchRegistry) LegacyHotReloadSlotFallback(op OpID) (HotReloadSlotSpec, bool) {
	return LegacyHotReloadSlotFallback(op)
}

func LegacyHotReloadSlotFallback(op OpID) (HotReloadSlotSpec, bool) {
	norm := strings.ToLower(strings.TrimSpace(string(op)))
	if norm == "" {
		return HotReloadSlotSpec{}, false
	}

	switch OpID(norm) {
	case OpRMSNorm:
		return hotReloadSlotSpec(cudaHRSlotRMSNorm)
	case OpSwiGLU:
		return hotReloadSlotSpec(cudaHRSlotSwiGLU)
	case OpResidualAdd:
		return hotReloadSlotSpec(cudaHRSlotAdd)
	case OpArgmax:
		return hotReloadSlotSpec(cudaHRSlotArgmax)
	case OpRoPE:
		return hotReloadSlotSpec(cudaHRSlotRoPE)
	case OpQ4KGEMV:
		return hotReloadSlotSpec(cudaHRSlotQ4KGEMV)
	case OpQ6KGEMV:
		return hotReloadSlotSpec(cudaHRSlotQ6KLMHead)
	case OpQ80GEMV:
		return hotReloadSlotSpec(cudaHRSlotQ80GEMV)
	case OpFlashAttention:
		return hotReloadSlotSpec(cudaHRSlotFlashAttention)
	case OpGDNDecode:
		return hotReloadSlotSpec(cudaHRSlotGDNDecode)
	case OpGDNPrefill:
		return hotReloadSlotSpec(cudaHRSlotQwen4GDNPrefill)
	case OpRoutedExpertGEMV:
		return hotReloadSlotSpec(cudaHRSlotRoutedExpertGEMV)
	}

	slot, _, err := parseCUDAHotReloadSlot(norm)
	if err != nil {
		return HotReloadSlotSpec{}, false
	}
	return hotReloadSlotSpec(slot)
}
