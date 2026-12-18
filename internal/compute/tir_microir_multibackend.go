package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
)

var (
	ErrTIRMicroIRMultiBackendNoRollback  = errors.New("compute: multibackend microir consumer has no rollback history")
	ErrTIRMicroIRMultiBackendInvalidCUDA = errors.New("compute: invalid tir microir cuda payload")
)

type CUDAComputeDispatchDescriptor struct {
	Key           OpDispatchKey `json:"key"`
	Entry         string        `json:"entry"`
	ImageSHA256   string        `json:"image_sha256"`
	ABISignature  string        `json:"abi_signature"`
	HasPTX        bool          `json:"has_ptx"`
	HasCUDASource bool          `json:"has_cuda_source"`
	LiveHWBound   bool          `json:"live_hw_bound"`
	Threads       uint32        `json:"threads"`
	DynSmem       uint32        `json:"dyn_smem"`
	Grid          [3]uint32     `json:"grid"`
	Block         [3]uint32     `json:"block"`
	Generation    uint64        `json:"generation"`
}

func ValidateMicroIRCUDABundle(bundle TIRMicroIRBundleV1) (CUDAComputeDispatchDescriptor, error) {
	ptx := strings.TrimSpace(bundle.PTX)
	src := strings.TrimSpace(bundle.CUDASource)
	if ptx == "" && src == "" {
		return CUDAComputeDispatchDescriptor{}, fmt.Errorf("%w: empty ptx and cuda_source", ErrTIRMicroIRMultiBackendInvalidCUDA)
	}
	if strings.IndexByte(bundle.PTX, 0) >= 0 || strings.IndexByte(bundle.CUDASource, 0) >= 0 {
		return CUDAComputeDispatchDescriptor{}, fmt.Errorf("%w: nul byte in cuda payload", ErrTIRMicroIRMultiBackendInvalidCUDA)
	}
	if src != "" && !hasBalancedMSLDelimiters(bundle.CUDASource) {
		return CUDAComputeDispatchDescriptor{}, fmt.Errorf("%w: unbalanced delimiters in cuda_source", ErrTIRMicroIRMultiBackendInvalidCUDA)
	}

	entry := resolveMicroIRCUDAEntry(bundle)
	if entry == "" {
		return CUDAComputeDispatchDescriptor{}, fmt.Errorf("%w: unable to resolve cuda entry", ErrTIRMicroIRMultiBackendInvalidCUDA)
	}

	payload := []byte(bundle.PTX)
	if ptx == "" {
		payload = []byte(bundle.CUDASource)
	}
	sum := sha256.Sum256(payload)

	key := OpDispatchKey{
		OpID:    bundle.OpID,
		DType:   bundle.DType,
		Layout:  bundle.Layout,
		Backend: OpBackendCUDA,
		Arch:    bundle.Arch,
	}.Normalized()

	return CUDAComputeDispatchDescriptor{
		Key:           key,
		Entry:         entry,
		ImageSHA256:   hex.EncodeToString(sum[:]),
		ABISignature:  strings.TrimSpace(bundle.ABISignature),
		HasPTX:        ptx != "",
		HasCUDASource: src != "",
		Threads:       bundle.Threads,
		DynSmem:       bundle.DynSmem,
		Grid:          bundle.Grid,
		Block:         bundle.Block,
	}, nil
}

type MultiBackendBundleKey struct {
	OpID   OpID             `json:"op_id"`
	DType  OpDType          `json:"dtype"`
	Layout OpLayoutContract `json:"layout"`
	Arch   string           `json:"arch"`
}

func (k MultiBackendBundleKey) Normalized() MultiBackendBundleKey {
	d := OpDispatchKey{
		OpID:    k.OpID,
		DType:   k.DType,
		Layout:  k.Layout,
		Backend: OpBackendAny,
		Arch:    k.Arch,
	}.Normalized()
	return MultiBackendBundleKey{
		OpID:   d.OpID,
		DType:  d.DType,
		Layout: d.Layout,
		Arch:   d.Arch,
	}
}

type MultiBackendBundleDeployment struct {
	Bundle             TIRMicroIRBundleV1                   `json:"bundle"`
	Backends           []OpBackend                          `json:"backends"`
	RegisteredKeys     map[OpBackend]OpDispatchKey          `json:"registered_keys"`
	BridgeReceipts     map[OpBackend]HotReloadBridgeReceipt `json:"bridge_receipts"`
	CUDA               *CUDAComputeDispatchDescriptor       `json:"cuda,omitempty"`
	Metal              *MetalComputeDispatchDescriptor      `json:"metal,omitempty"`
	Vulkan             *VulkanComputeDispatchDescriptor     `json:"vulkan,omitempty"`
	CPU                *CPUComputeDispatchDescriptor        `json:"cpu,omitempty"`
	Generation         uint64                               `json:"generation"`
	NewCEnumSlotsAdded int                                  `json:"new_c_enum_slots_added"`
}

type TIRMicroIRMultiBackendConsumer struct {
	mu          sync.Mutex
	registry    *OpDispatchRegistry
	bridge      *HotReloadGenericBridge
	metal       *TIRMicroIRMetalConsumer
	vulkan      *TIRMicroIRVulkanConsumer
	cpu         *TIRMicroIRCPUConsumer
	cudaActive  map[OpDispatchKey]CUDAComputeDispatchDescriptor
	cudaHistory map[OpDispatchKey][]CUDAComputeDispatchDescriptor
	history     map[MultiBackendBundleKey][]MultiBackendBundleDeployment
	generation  uint64
}

func NewTIRMicroIRMultiBackendConsumer(reg *OpDispatchRegistry, bridge *HotReloadGenericBridge) *TIRMicroIRMultiBackendConsumer {
	if reg == nil && bridge != nil {
		reg = bridge.Registry()
	}
	if reg == nil {
		reg = NewOpDispatchRegistry()
	}
	if bridge == nil {
		bridge = NewHotReloadGenericBridge(HotReloadGenericBridgeConfig{
			Registry:    reg,
			StrictSpill: true,
		})
	}
	return &TIRMicroIRMultiBackendConsumer{
		registry:    reg,
		bridge:      bridge,
		metal:       NewTIRMicroIRMetalConsumer(),
		vulkan:      NewTIRMicroIRVulkanConsumer(),
		cpu:         NewTIRMicroIRCPUConsumer(),
		cudaActive:  make(map[OpDispatchKey]CUDAComputeDispatchDescriptor),
		cudaHistory: make(map[OpDispatchKey][]CUDAComputeDispatchDescriptor),
		history:     make(map[MultiBackendBundleKey][]MultiBackendBundleDeployment),
	}
}

func (c *TIRMicroIRMultiBackendConsumer) Registry() *OpDispatchRegistry {
	return c.registry
}

func (c *TIRMicroIRMultiBackendConsumer) Bridge() *HotReloadGenericBridge {
	return c.bridge
}

func (c *TIRMicroIRMultiBackendConsumer) Metal() *TIRMicroIRMetalConsumer {
	return c.metal
}

func (c *TIRMicroIRMultiBackendConsumer) Vulkan() *TIRMicroIRVulkanConsumer {
	return c.vulkan
}

func (c *TIRMicroIRMultiBackendConsumer) CPU() *TIRMicroIRCPUConsumer {
	return c.cpu
}

func (c *TIRMicroIRMultiBackendConsumer) ActiveCUDA(key OpDispatchKey) (CUDAComputeDispatchDescriptor, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	key.Backend = OpBackendCUDA
	desc, ok := c.cudaActive[key.Normalized()]
	return desc, ok
}

func (c *TIRMicroIRMultiBackendConsumer) cudaInvoker(key OpDispatchKey, liveFn OpKernelInvokeFunc) OpKernelInvokeFunc {
	if liveFn != nil {
		return liveFn
	}
	key.Backend = OpBackendCUDA
	norm := key.Normalized()
	return func(ctx context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return OpInvokeResult{}, err
			}
		}
		desc, ok := c.ActiveCUDA(norm)
		if !ok {
			return OpInvokeResult{}, fmt.Errorf("%w: %s", ErrOpDispatchNotFound, norm)
		}
		h := sha256.New()
		_, _ = fmt.Fprintf(h, "%s|%s|%s|%d|%d",
			desc.ImageSHA256,
			desc.Entry,
			strings.TrimSpace(req.ModelFamily),
			req.Rows,
			req.Cols,
		)
		return OpInvokeResult{
			Backend:      OpBackendCUDA,
			Arch:         desc.Key.Arch,
			Symbol:       desc.Entry,
			Source:       TIRBundleSchemaMicroIRV1,
			Generation:   desc.Generation,
			OutputDigest: "sha256:" + hex.EncodeToString(h.Sum(nil)),
		}, nil
	}
}

func RegisterMultiBackendTIRMicroIRBundle(
	ctx context.Context,
	consumer *TIRMicroIRMultiBackendConsumer,
	raw []byte,
) (MultiBackendBundleDeployment, error) {
	if consumer == nil {
		return MultiBackendBundleDeployment{}, ErrTIRMicroIRInvalidBundle
	}
	return consumer.DeployBundleJSON(ctx, raw)
}

func (c *TIRMicroIRMultiBackendConsumer) DeployBundleJSON(ctx context.Context, raw []byte) (MultiBackendBundleDeployment, error) {
	bundle, err := ParseTIRMicroIRBundle(raw)
	if err != nil {
		return MultiBackendBundleDeployment{}, err
	}
	return c.DeployBundle(ctx, bundle)
}

func (c *TIRMicroIRMultiBackendConsumer) DeployBundle(ctx context.Context, bundle TIRMicroIRBundleV1) (MultiBackendBundleDeployment, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return MultiBackendBundleDeployment{}, err
		}
	}
	if err := ValidateTIRMicroIRBundle(bundle); err != nil {
		return MultiBackendBundleDeployment{}, err
	}

	present := bundle.PresentBackends()
	if len(present) == 0 {
		return MultiBackendBundleDeployment{}, fmt.Errorf("%w: no backends present", ErrTIRMicroIRInvalidBundle)
	}

	type preparedBackend struct {
		backend  OpBackend
		artifact TIRBundleArtifact
		key      OpDispatchKey
		cudaDesc *CUDAComputeDispatchDescriptor
	}

	prepared := make([]preparedBackend, 0, len(present))
	for _, be := range present {
		art, err := bundle.ToTIRBundleArtifact(be)
		if err != nil {
			return MultiBackendBundleDeployment{}, err
		}
		var cudaDesc *CUDAComputeDispatchDescriptor
		switch be {
		case OpBackendCUDA:
			d, err := ValidateMicroIRCUDABundle(bundle)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			art.Entry = d.Entry
			cudaDesc = &d
		case OpBackendMetal:
			d, err := ValidateMicroIRMetalBundle(bundle)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			art.Entry = d.Entry
		case OpBackendVulkan:
			d, err := ValidateMicroIRVulkanBundle(bundle)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			art.Entry = d.Entry
		case OpBackendCPU:
			d, err := ValidateMicroIRCPUBundle(bundle)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			art.Entry = d.Entry
		default:
			return MultiBackendBundleDeployment{}, fmt.Errorf("%w: %s", ErrTIRMicroIRUnsupportedBackend, be)
		}
		if err := VerifyTIRBundleArtifact(art, c.bridge.strictSpill); err != nil {
			return MultiBackendBundleDeployment{}, err
		}
		key := OpDispatchKey{
			OpID:    art.OpID,
			DType:   art.DType,
			Layout:  art.Layout,
			Backend: art.Backend,
			Arch:    art.Arch,
		}.Normalized()
		prepared = append(prepared, preparedBackend{
			backend:  be,
			artifact: art,
			key:      key,
			cudaDesc: cudaDesc,
		})
	}

	var liveCUDAFn OpKernelInvokeFunc
	if slices.Contains(present, OpBackendCUDA) && TIRMicroIRCUDAAvailable() && IsCanonicalMicroIROp(bundle.OpID) {
		if fn, err := NewTIRMicroIRCUDAInvoker(bundle); err == nil {
			liveCUDAFn = fn
		}
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	deployment := MultiBackendBundleDeployment{
		Bundle:         bundle,
		Backends:       append([]OpBackend(nil), present...),
		RegisteredKeys: make(map[OpBackend]OpDispatchKey, len(present)),
		BridgeReceipts: make(map[OpBackend]HotReloadBridgeReceipt, len(present)),
	}

	type committedStep struct {
		backend           OpBackend
		key               OpDispatchKey
		consumerBound     bool
		bridgeBound       bool
		separateRegBound  bool
		hadPriorBridgeRec bool
	}
	committed := make([]committedStep, 0, len(prepared))
	separateReg := c.registry != nil && c.bridge != nil && c.bridge.Registry() != c.registry

	undoCommitted := func() {
		for i := len(committed) - 1; i >= 0; i-- {
			st := committed[i]
			if st.separateRegBound {
				if _, err := c.registry.Rollback(st.key); err != nil {
					c.registry.Unregister(st.key)
				}
			}
			if st.bridgeBound {
				if st.hadPriorBridgeRec {
					_, _ = c.bridge.RollbackBundle(st.key)
				} else {
					c.bridge.Registry().Unregister(st.key)
					c.bridge.mu.Lock()
					delete(c.bridge.history, st.key)
					c.bridge.mu.Unlock()
				}
			}
			if st.consumerBound {
				switch st.backend {
				case OpBackendCUDA:
					c.rollbackOrRemoveCUDALocked(st.key)
				case OpBackendMetal:
					_, _, _ = c.metal.RollbackOrRemove(st.key)
				case OpBackendVulkan:
					_, _, _ = c.vulkan.RollbackOrRemove(st.key)
				case OpBackendCPU:
					_, _, _ = c.cpu.RollbackOrRemove(st.key)
				}
			}
		}
	}

	for _, p := range prepared {
		step := committedStep{
			backend: p.backend,
			key:     p.key,
		}
		if hasBridgeActiveBinding(c.bridge, p.key) {
			step.hadPriorBridgeRec = true
		}

		var invokeFn OpKernelInvokeFunc
		switch p.backend {
		case OpBackendCUDA:
			desc := *p.cudaDesc
			desc.LiveHWBound = liveCUDAFn != nil
			c.generation++
			desc.Generation = c.generation
			if prev, ok := c.cudaActive[p.key]; ok {
				c.cudaHistory[p.key] = append(c.cudaHistory[p.key], prev)
			}
			c.cudaActive[p.key] = desc
			deployment.CUDA = &desc
			step.consumerBound = true
			invokeFn = c.cudaInvoker(p.key, liveCUDAFn)
		case OpBackendMetal:
			desc, err := c.metal.Bind(bundle)
			if err != nil {
				undoCommitted()
				return MultiBackendBundleDeployment{}, err
			}
			deployment.Metal = &desc
			step.consumerBound = true
			invokeFn = c.metal.Invoker(p.key)
		case OpBackendVulkan:
			desc, err := c.vulkan.Bind(bundle)
			if err != nil {
				undoCommitted()
				return MultiBackendBundleDeployment{}, err
			}
			deployment.Vulkan = &desc
			step.consumerBound = true
			invokeFn = c.vulkan.Invoker(p.key)
		case OpBackendCPU:
			desc, err := c.cpu.Bind(bundle)
			if err != nil {
				undoCommitted()
				return MultiBackendBundleDeployment{}, err
			}
			deployment.CPU = &desc
			step.consumerBound = true
			invokeFn = c.cpu.Invoker(p.key)
		}

		receipt, err := c.bridge.HotReloadBundle(ctx, p.artifact, invokeFn)
		if err != nil {
			committed = append(committed, step)
			undoCommitted()
			return MultiBackendBundleDeployment{}, err
		}
		step.bridgeBound = true
		deployment.BridgeReceipts[p.backend] = receipt
		deployment.RegisteredKeys[p.backend] = receipt.Key
		deployment.NewCEnumSlotsAdded += receipt.NewCEnumSlotsAdded

		if separateReg {
			if _, err := c.registry.Register(OpKernelEntry{
				Key:          p.key,
				Symbol:       p.artifact.Entry,
				Source:       TIRBundleSchemaMicroIRV1,
				BundleDigest: p.artifact.ImageSHA256,
				Invoke:       invokeFn,
			}); err != nil {
				committed = append(committed, step)
				undoCommitted()
				return MultiBackendBundleDeployment{}, err
			}
			step.separateRegBound = true
		}

		committed = append(committed, step)
	}

	c.generation++
	deployment.Generation = c.generation
	bKey := MultiBackendBundleKey{
		OpID:   bundle.OpID,
		DType:  bundle.DType,
		Layout: bundle.Layout,
		Arch:   bundle.Arch,
	}.Normalized()
	c.history[bKey] = append(c.history[bKey], deployment)

	return deployment, nil
}

func (c *TIRMicroIRMultiBackendConsumer) RollbackBundle(
	opID OpID,
	dtype OpDType,
	layout OpLayoutContract,
	arch string,
) (MultiBackendBundleDeployment, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	bKey := MultiBackendBundleKey{
		OpID:   opID,
		DType:  dtype,
		Layout: layout,
		Arch:   arch,
	}.Normalized()

	stack := c.history[bKey]
	if len(stack) < 2 {
		return MultiBackendBundleDeployment{}, fmt.Errorf("%w: %s", ErrTIRMicroIRMultiBackendNoRollback, bKey.OpID)
	}

	current := stack[len(stack)-1]
	prev := stack[len(stack)-2]
	separateReg := c.registry != nil && c.bridge != nil && c.bridge.Registry() != c.registry

	restored := MultiBackendBundleDeployment{
		Bundle:         prev.Bundle,
		Backends:       append([]OpBackend(nil), prev.Backends...),
		RegisteredKeys: make(map[OpBackend]OpDispatchKey, len(prev.Backends)),
		BridgeReceipts: make(map[OpBackend]HotReloadBridgeReceipt, len(prev.Backends)),
	}

	for _, be := range current.Backends {
		key := current.RegisteredKeys[be]
		switch be {
		case OpBackendCUDA:
			desc, restoredOK := c.rollbackOrRemoveCUDALocked(key)
			if restoredOK {
				d := desc
				restored.CUDA = &d
			}
		case OpBackendMetal:
			desc, restoredOK, err := c.metal.RollbackOrRemove(key)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			if restoredOK {
				d := desc
				restored.Metal = &d
			}
		case OpBackendVulkan:
			desc, restoredOK, err := c.vulkan.RollbackOrRemove(key)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			if restoredOK {
				d := desc
				restored.Vulkan = &d
			}
		case OpBackendCPU:
			desc, restoredOK, err := c.cpu.RollbackOrRemove(key)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			if restoredOK {
				d := desc
				restored.CPU = &d
			}
		}

		if slices.Contains(prev.Backends, be) {
			rbReceipt, err := c.bridge.RollbackBundle(key)
			if err != nil {
				return MultiBackendBundleDeployment{}, err
			}
			restored.BridgeReceipts[be] = rbReceipt
			restored.RegisteredKeys[be] = rbReceipt.Key
			if separateReg {
				if _, err := c.registry.Rollback(key); err != nil {
					return MultiBackendBundleDeployment{}, err
				}
			}
		} else {
			c.bridge.Registry().Unregister(key)
			c.bridge.mu.Lock()
			delete(c.bridge.history, key)
			c.bridge.mu.Unlock()
			if separateReg {
				c.registry.Unregister(key)
			}
		}
	}

	c.history[bKey] = stack[:len(stack)-1]
	c.generation++
	restored.Generation = c.generation
	return restored, nil
}

func hasBridgeActiveBinding(bridge *HotReloadGenericBridge, key OpDispatchKey) bool {
	if bridge == nil {
		return false
	}
	norm := key.Normalized()
	for _, b := range bridge.ActiveBindings() {
		if b.Key == norm {
			return true
		}
	}
	return false
}

func (c *TIRMicroIRMultiBackendConsumer) rollbackOrRemoveCUDALocked(key OpDispatchKey) (CUDAComputeDispatchDescriptor, bool) {
	key.Backend = OpBackendCUDA
	norm := key.Normalized()
	stack := c.cudaHistory[norm]
	if len(stack) > 0 {
		prev := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if len(stack) == 0 {
			delete(c.cudaHistory, norm)
		} else {
			c.cudaHistory[norm] = stack
		}
		c.generation++
		prev.Generation = c.generation
		c.cudaActive[norm] = prev
		return prev, true
	}
	delete(c.cudaActive, norm)
	return CUDAComputeDispatchDescriptor{}, false
}
