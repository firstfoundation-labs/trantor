package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"slices"
	"sort"
	"strings"
	"sync"

	"firstfoundation.si/trantor/internal/compute/graphswap"
)

const (
	TIRBundleSchemaRuntimeSlotV1 = "trantor.tir/runtime-slot/v1"
	TIRBundleSchemaNativeRowV1   = "trantor.tir/native-row/v1"
)

var (
	ErrGenericBridgeInvalidBundle  = errors.New("compute: invalid tir bundle artifact")
	ErrGenericBridgeDigestMismatch = errors.New("compute: tir bundle sha256 digest mismatch")
	ErrGenericBridgeLocalSpill     = errors.New("compute: tir bundle has non-zero local spill bytes")
	ErrGenericBridgeModelSiloOp    = errors.New("compute: tir bundle op_id uses forbidden model-silo prefix")
	ErrGenericBridgeNoRollback     = errors.New("compute: no previous generic bridge binding to roll back")
)

var genericBridgeModelSiloPrefixes = []string{
	"qwen4_",
	"qwen38_",
	"qwen35_",
	"inkling2_",
	"inkling_",
	"v41_",
	"glm5_",
	"minimax_",
	"kimi_",
	"gemma4_",
	"llama_",
}

type TIRBundleArtifact struct {
	Schema          string           `json:"schema"`
	OpID            OpID             `json:"op_id"`
	DType           OpDType          `json:"dtype"`
	Layout          OpLayoutContract `json:"layout"`
	Backend         OpBackend        `json:"backend"`
	Arch            string           `json:"arch"`
	Entry           string           `json:"entry"`
	Region          string           `json:"region,omitempty"`
	Layer           int32            `json:"layer,omitempty"`
	SubSlot         uint32           `json:"sub_slot,omitempty"`
	Image           []byte           `json:"image"`
	ImageSHA256     string           `json:"image_sha256"`
	Threads         uint32           `json:"threads,omitempty"`
	DynSmem         uint32           `json:"dyn_smem,omitempty"`
	LocalSpillBytes uint32           `json:"local_spill_bytes,omitempty"`
	Grid            [3]uint32        `json:"grid,omitempty"`
	Block           [3]uint32        `json:"block,omitempty"`
	ParityTol       float64          `json:"parity_tol,omitempty"`
}

type TIRBundleVerifier func(bundle TIRBundleArtifact) error

type TIRBundleInvokerFactory func(bundle TIRBundleArtifact) (OpKernelInvokeFunc, error)

type TIRBundlePostLoadProbe func(ctx context.Context, bundle TIRBundleArtifact, receipt HotReloadBridgeReceipt) error

type HotReloadGenericBridgeConfig struct {
	Registry       *OpDispatchRegistry
	Driver         *TIRGraphSwapDriver
	Verifier       TIRBundleVerifier
	InvokerFactory TIRBundleInvokerFactory
	PostLoadProbe  TIRBundlePostLoadProbe
	AllowModelSilo bool
	StrictSpill    bool
	DefaultBucket  int
	DefaultBank    int
}

type HotReloadBridgeReceipt struct {
	Key                OpDispatchKey          `json:"key"`
	Schema             string                 `json:"schema"`
	Entry              string                 `json:"entry"`
	ImageSHA256        string                 `json:"image_sha256"`
	Generation         uint64                 `json:"generation"`
	ModuleHandle       graphswap.ModuleHandle `json:"module_handle,omitempty"`
	GraphSwapApplied   bool                   `json:"graphswap_applied"`
	RolledBack         bool                   `json:"rolled_back,omitempty"`
	NewCEnumSlotsAdded int                    `json:"new_c_enum_slots_added"`
}

type HotReloadBridgeBinding struct {
	Key          OpDispatchKey          `json:"key"`
	Entry        string                 `json:"entry"`
	ImageSHA256  string                 `json:"image_sha256"`
	Generation   uint64                 `json:"generation"`
	ModuleHandle graphswap.ModuleHandle `json:"module_handle,omitempty"`
}

type bridgeBindingRecord struct {
	binding          HotReloadBridgeBinding
	schema           string
	resolvedOp       graphswap.ResolvedOp
	graphSwapApplied bool
	graphUndo        bridgeGraphUndo
}

type bridgeGraphUndo struct {
	displaced    graphswap.ResolvedOp
	hadDisplaced bool
	moved        graphswap.ResolvedOp
	movedIndex   int
}

type HotReloadGenericBridge struct {
	mu             sync.Mutex
	registry       *OpDispatchRegistry
	driver         *TIRGraphSwapDriver
	verifier       TIRBundleVerifier
	invokerFactory TIRBundleInvokerFactory
	postLoadProbe  TIRBundlePostLoadProbe
	allowModelSilo bool
	strictSpill    bool
	defaultBucket  int
	defaultBank    int
	history        map[OpDispatchKey][]bridgeBindingRecord
}

func VerifyTIRBundleArtifact(bundle TIRBundleArtifact, strictSpill bool) error {
	if bundle.Schema != TIRBundleSchemaRuntimeSlotV1 && bundle.Schema != TIRBundleSchemaNativeRowV1 {
		return fmt.Errorf("%w: unsupported schema %q", ErrGenericBridgeInvalidBundle, bundle.Schema)
	}
	if strings.TrimSpace(string(bundle.OpID)) == "" {
		return fmt.Errorf("%w: empty op_id", ErrGenericBridgeInvalidBundle)
	}
	if strings.TrimSpace(bundle.Entry) == "" {
		return fmt.Errorf("%w: empty entry", ErrGenericBridgeInvalidBundle)
	}
	if len(bundle.Image) == 0 {
		return fmt.Errorf("%w: empty image", ErrGenericBridgeInvalidBundle)
	}
	sum := sha256.Sum256(bundle.Image)
	actual := hex.EncodeToString(sum[:])
	if bundle.ImageSHA256 == "" || bundle.ImageSHA256 != actual {
		return fmt.Errorf("%w: expected %q got %q", ErrGenericBridgeDigestMismatch, bundle.ImageSHA256, actual)
	}
	if strictSpill && bundle.LocalSpillBytes != 0 {
		return fmt.Errorf("%w: local_spill_bytes=%d", ErrGenericBridgeLocalSpill, bundle.LocalSpillBytes)
	}
	return nil
}

func ParseTIRBundleJSON(raw []byte) (TIRBundleArtifact, error) {
	if len(raw) == 0 {
		return TIRBundleArtifact{}, fmt.Errorf("%w: empty json", ErrGenericBridgeInvalidBundle)
	}
	var bundle TIRBundleArtifact
	if err := json.Unmarshal(raw, &bundle); err != nil {
		return TIRBundleArtifact{}, fmt.Errorf("%w: %v", ErrGenericBridgeInvalidBundle, err)
	}
	return bundle, nil
}

func NewHotReloadGenericBridge(cfg HotReloadGenericBridgeConfig) *HotReloadGenericBridge {
	reg := cfg.Registry
	if reg == nil {
		reg = NewOpDispatchRegistry()
	}
	return &HotReloadGenericBridge{
		registry:       reg,
		driver:         cfg.Driver,
		verifier:       cfg.Verifier,
		invokerFactory: cfg.InvokerFactory,
		postLoadProbe:  cfg.PostLoadProbe,
		allowModelSilo: cfg.AllowModelSilo,
		strictSpill:    cfg.StrictSpill,
		defaultBucket:  cfg.DefaultBucket,
		defaultBank:    cfg.DefaultBank,
		history:        make(map[OpDispatchKey][]bridgeBindingRecord),
	}
}

func (b *HotReloadGenericBridge) Registry() *OpDispatchRegistry {
	return b.registry
}

func (b *HotReloadGenericBridge) HasInvokerFactory() bool {
	return b != nil && b.invokerFactory != nil
}

func (b *HotReloadGenericBridge) BuildInvoker(bundle TIRBundleArtifact) (OpKernelInvokeFunc, error) {
	if b == nil || b.invokerFactory == nil {
		return nil, nil
	}
	return b.invokerFactory(bundle)
}

func (b *HotReloadGenericBridge) HotReloadBundle(ctx context.Context, bundle TIRBundleArtifact, invoke OpKernelInvokeFunc) (HotReloadBridgeReceipt, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return HotReloadBridgeReceipt{}, err
		}
	}
	if err := VerifyTIRBundleArtifact(bundle, b.strictSpill); err != nil {
		return HotReloadBridgeReceipt{}, err
	}
	if b.verifier != nil {
		if err := b.verifier(bundle); err != nil {
			return HotReloadBridgeReceipt{}, err
		}
	}
	if !b.allowModelSilo && hasModelSiloOpPrefix(bundle.OpID) {
		return HotReloadBridgeReceipt{}, fmt.Errorf("%w: %s", ErrGenericBridgeModelSiloOp, bundle.OpID)
	}

	key := OpDispatchKey{
		OpID:    bundle.OpID,
		DType:   bundle.DType,
		Layout:  bundle.Layout,
		Backend: bundle.Backend,
		Arch:    bundle.Arch,
	}.Normalized()
	if !key.valid() {
		return HotReloadBridgeReceipt{}, ErrOpDispatchInvalidKey
	}
	entry := strings.TrimSpace(bundle.Entry)
	digest := bundle.ImageSHA256

	if invoke == nil && b.invokerFactory != nil {
		fn, err := b.invokerFactory(bundle)
		if err != nil {
			return HotReloadBridgeReceipt{}, err
		}
		invoke = fn
	}
	if invoke == nil {
		invoke = func(_ context.Context, _ OpInvokeRequest) (OpInvokeResult, error) {
			return OpInvokeResult{
				Backend:      key.Backend,
				Arch:         key.Arch,
				Symbol:       entry,
				Source:       "tir_bundle",
				OutputDigest: digest,
			}, nil
		}
	}

	receipt, err := b.installBundleLocked(bundle, key, entry, digest, invoke)
	if err != nil {
		return HotReloadBridgeReceipt{}, err
	}
	if b.postLoadProbe != nil {
		if probeErr := b.postLoadProbe(ctx, bundle, receipt); probeErr != nil {
			_, rbErr := b.rollbackTrial(key, receipt.Generation)
			return HotReloadBridgeReceipt{}, errors.Join(probeErr, rbErr)
		}
	}
	return receipt, nil
}

func (b *HotReloadGenericBridge) installBundleLocked(
	bundle TIRBundleArtifact,
	key OpDispatchKey,
	entry string,
	digest string,
	invoke OpKernelInvokeFunc,
) (HotReloadBridgeReceipt, error) {
	b.mu.Lock()
	defer b.mu.Unlock()

	var (
		modHandle        graphswap.ModuleHandle
		resolvedOp       graphswap.ResolvedOp
		graphSwapApplied bool
		graphUndo        bridgeGraphUndo
	)

	if b.driver != nil && key.Backend == OpBackendCUDA {
		h, fnPtr, err := b.driver.LoadModule(bundle.Image, entry, bundle.Threads, bundle.DynSmem)
		if err != nil {
			return HotReloadBridgeReceipt{}, err
		}
		resolvedOp = graphswap.ResolvedOp{
			RegionID:       genericBridgeRegionID(bundle.Region, string(key.OpID)),
			Layer:          bundle.Layer,
			SubSlot:        bundle.SubSlot,
			Enable:         true,
			Func:           fnPtr,
			Grid:           bundle.Grid,
			Block:          bundle.Block,
			SharedMemBytes: bundle.DynSmem,
			InRoute:        graphswap.RouteRegionIn,
			OutRoute:       graphswap.RouteRegionOut,
		}
		var previousOp graphswap.ResolvedOp
		if stack := b.history[key]; len(stack) > 0 {
			previousOp = stack[len(stack)-1].resolvedOp
		}
		graphUndo, err = b.applyGraphOp(resolvedOp, previousOp)
		if err != nil {
			return HotReloadBridgeReceipt{}, errors.Join(err, b.driver.UnloadModule(h))
		}
		modHandle = h
		graphSwapApplied = true
	}

	gen, err := b.registry.Register(OpKernelEntry{
		Key:          key,
		Symbol:       entry,
		Source:       "tir_bundle",
		BundleDigest: digest,
		Invoke:       invoke,
	})
	if err != nil {
		if graphSwapApplied {
			if restoreErr := b.restoreGraphOp(resolvedOp, graphUndo); restoreErr != nil {
				return HotReloadBridgeReceipt{}, errors.Join(err, restoreErr)
			}
			err = errors.Join(err, b.driver.UnloadModule(modHandle))
		}
		return HotReloadBridgeReceipt{}, err
	}

	binding := HotReloadBridgeBinding{
		Key:          key,
		Entry:        entry,
		ImageSHA256:  digest,
		Generation:   gen,
		ModuleHandle: modHandle,
	}
	b.history[key] = append(b.history[key], bridgeBindingRecord{
		binding:          binding,
		schema:           bundle.Schema,
		resolvedOp:       resolvedOp,
		graphSwapApplied: graphSwapApplied,
		graphUndo:        graphUndo,
	})

	return HotReloadBridgeReceipt{
		Key:                key,
		Schema:             bundle.Schema,
		Entry:              entry,
		ImageSHA256:        digest,
		Generation:         gen,
		ModuleHandle:       modHandle,
		GraphSwapApplied:   graphSwapApplied,
		RolledBack:         false,
		NewCEnumSlotsAdded: 0,
	}, nil
}

func (b *HotReloadGenericBridge) RollbackBundle(key OpDispatchKey) (HotReloadBridgeReceipt, error) {
	return b.rollbackBundle(key, 0, false)
}

func (b *HotReloadGenericBridge) rollbackTrial(key OpDispatchKey, expectedGeneration uint64) (HotReloadBridgeReceipt, error) {
	return b.rollbackBundle(key, expectedGeneration, true)
}

func (b *HotReloadGenericBridge) rollbackBundle(key OpDispatchKey, expectedGeneration uint64, trial bool) (HotReloadBridgeReceipt, error) {
	normKey := key.Normalized()
	b.mu.Lock()
	defer b.mu.Unlock()

	stack := b.history[normKey]
	if len(stack) == 0 {
		return HotReloadBridgeReceipt{}, fmt.Errorf("%w: %s", ErrGenericBridgeNoRollback, normKey.String())
	}

	current := stack[len(stack)-1]
	if trial && current.binding.Generation != expectedGeneration {
		return HotReloadBridgeReceipt{}, fmt.Errorf("%w: %s (expected %d, found %d)", errOpDispatchGenerationChanged, normKey, expectedGeneration, current.binding.Generation)
	}
	remaining := stack[:len(stack)-1]

	var previous *bridgeBindingRecord
	restored, err := b.registry.rollback(normKey, current.binding.Generation, trial, func(entry OpKernelEntry) error {
		if len(remaining) > 0 && remaining[len(remaining)-1].binding.Generation == entry.Generation {
			previous = &remaining[len(remaining)-1]
		}
		if current.graphSwapApplied {
			return b.restoreGraphOp(current.resolvedOp, current.graphUndo)
		}
		return nil
	})
	if errors.Is(err, ErrOpDispatchNoRollback) {
		return HotReloadBridgeReceipt{}, fmt.Errorf("%w: %s", ErrGenericBridgeNoRollback, normKey)
	}
	if err != nil {
		return HotReloadBridgeReceipt{}, err
	}
	if len(remaining) == 0 {
		delete(b.history, normKey)
	} else {
		b.history[normKey] = remaining
	}

	receipt := HotReloadBridgeReceipt{
		Key:         normKey,
		Entry:       restored.Symbol,
		ImageSHA256: restored.BundleDigest,
		Generation:  restored.Generation,
		RolledBack:  true,
	}
	if previous != nil {
		previous.binding.Generation = restored.Generation
		receipt.Schema = previous.schema
		receipt.ModuleHandle = previous.binding.ModuleHandle
		receipt.GraphSwapApplied = previous.graphSwapApplied
	}
	if current.binding.ModuleHandle != 0 {
		err = b.driver.UnloadModule(current.binding.ModuleHandle)
	}
	return receipt, err
}

func (b *HotReloadGenericBridge) applyGraphOp(op, previous graphswap.ResolvedOp) (bridgeGraphUndo, error) {
	d := b.driver
	d.mu.Lock()
	defer d.mu.Unlock()
	ops := slices.Clone(d.banks[b.defaultBank][b.defaultBucket])
	var undo bridgeGraphUndo
	if previous.Func != 0 {
		index := bridgeGraphSlotIndex(ops, previous)
		if index < 0 || ops[index] != previous {
			return undo, fmt.Errorf("compute: previous generic bridge graph binding changed for region %d layer %d sub-slot %d", previous.RegionID, previous.Layer, previous.SubSlot)
		}
		if bridgeGraphSlotIndex(ops, op) != index {
			undo.moved = previous
			undo.movedIndex = index
			ops = slices.Delete(ops, index, index+1)
		}
	}
	if index := bridgeGraphSlotIndex(ops, op); index >= 0 {
		undo.displaced, undo.hadDisplaced = ops[index], true
		ops[index] = op
	} else {
		ops = append(ops, op)
	}
	return undo, d.applyShadowLocked(b.defaultBucket, b.defaultBank, ops)
}

func (b *HotReloadGenericBridge) restoreGraphOp(op graphswap.ResolvedOp, undo bridgeGraphUndo) error {
	d := b.driver
	d.mu.Lock()
	defer d.mu.Unlock()
	ops := slices.Clone(d.banks[b.defaultBank][b.defaultBucket])
	index := bridgeGraphSlotIndex(ops, op)
	if index < 0 || ops[index] != op {
		return fmt.Errorf("compute: current generic bridge graph binding changed for region %d layer %d sub-slot %d", op.RegionID, op.Layer, op.SubSlot)
	}
	if undo.moved.Func != 0 && bridgeGraphSlotIndex(ops, undo.moved) >= 0 {
		return fmt.Errorf("compute: previous generic bridge graph slot occupied for region %d layer %d sub-slot %d", undo.moved.RegionID, undo.moved.Layer, undo.moved.SubSlot)
	}
	if undo.hadDisplaced {
		ops[index] = undo.displaced
	} else {
		ops = slices.Delete(ops, index, index+1)
	}
	if undo.moved.Func != 0 {
		ops = slices.Insert(ops, min(undo.movedIndex, len(ops)), undo.moved)
	}
	if err := d.applyShadowLocked(b.defaultBucket, b.defaultBank, ops); err != nil {
		return fmt.Errorf("compute: restore generic bridge graph binding: %w", err)
	}
	return nil
}

func bridgeGraphSlotIndex(ops []graphswap.ResolvedOp, target graphswap.ResolvedOp) int {
	for i, op := range ops {
		if op.RegionID == target.RegionID && op.Layer == target.Layer && op.SubSlot == target.SubSlot {
			return i
		}
	}
	return -1
}

func (b *HotReloadGenericBridge) ActiveBindings() []HotReloadBridgeBinding {
	b.mu.Lock()
	defer b.mu.Unlock()

	out := make([]HotReloadBridgeBinding, 0, len(b.history))
	for _, stack := range b.history {
		if len(stack) == 0 {
			continue
		}
		out = append(out, stack[len(stack)-1].binding)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Key.String() < out[j].Key.String()
	})
	return out
}

func hasModelSiloOpPrefix(op OpID) bool {
	lower := strings.ToLower(strings.TrimSpace(string(op)))
	for _, prefix := range genericBridgeModelSiloPrefixes {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	return false
}

func genericBridgeRegionID(region, fallback string) uint32 {
	name := strings.TrimSpace(region)
	if name == "" {
		name = strings.TrimSpace(fallback)
	}
	h := fnv.New32a()
	_, _ = h.Write([]byte(name))
	return h.Sum32()
}
