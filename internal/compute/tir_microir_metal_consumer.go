package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"

	"firstfoundation.si/trantor/internal/compute/mslaudit"
)

var (
	ErrTIRMicroIRMetalInvalidMSL  = errors.New("compute: tir microir metal invalid msl source")
	ErrTIRMicroIRMetalAuditFailed = errors.New("compute: tir microir metal audit failed")
	ErrTIRMicroIRMetalNoRollback  = errors.New("compute: tir microir metal no rollback history")
)

type MetalComputeDispatchDescriptor struct {
	Key            OpDispatchKey         `json:"key"`
	Entry          string                `json:"entry"`
	SourceSHA256   string                `json:"source_sha256"`
	ABISignature   string                `json:"abi_signature"`
	ThreadsPerTG   uint32                `json:"threads_per_tg"`
	ThreadgroupMem uint32                `json:"threadgroup_mem"`
	Grid           [3]uint32             `json:"grid"`
	Block          [3]uint32             `json:"block"`
	KernelCount    int                   `json:"kernel_count"`
	AuditErrors    int                   `json:"audit_errors"`
	AuditWarnings  int                   `json:"audit_warnings"`
	Generation     uint64                `json:"generation"`
	AuditReport    *mslaudit.AuditReport `json:"audit_report,omitempty"`
}

func ValidateMicroIRMetalBundle(bundle TIRMicroIRBundleV1) (MetalComputeDispatchDescriptor, error) {
	src := bundle.MSLSource
	if strings.TrimSpace(src) == "" {
		return MetalComputeDispatchDescriptor{}, fmt.Errorf("%w: empty msl_source", ErrTIRMicroIRMetalInvalidMSL)
	}
	if strings.ContainsRune(src, 0) {
		return MetalComputeDispatchDescriptor{}, fmt.Errorf("%w: nul byte in msl_source", ErrTIRMicroIRMetalInvalidMSL)
	}
	if !hasBalancedMSLDelimiters(src) {
		return MetalComputeDispatchDescriptor{}, fmt.Errorf("%w: unbalanced delimiters in msl_source", ErrTIRMicroIRMetalInvalidMSL)
	}

	filename := strings.ToLower(strings.TrimSpace(string(bundle.OpID)))
	if filename == "" {
		filename = "microir"
	}
	filename += ".metal"

	parsed := mslaudit.ParseMSL(src, filename)
	report := mslaudit.AuditSource(src, filename, mslaudit.AuditConfig{})
	if report == nil || !report.Passed || report.ErrorCount != 0 {
		errCount := 0
		if report != nil {
			errCount = report.ErrorCount
		}
		return MetalComputeDispatchDescriptor{}, fmt.Errorf("%w: errors=%d", ErrTIRMicroIRMetalAuditFailed, errCount)
	}

	kernels := make([]mslaudit.ParsedUnit, 0, len(parsed.Units))
	for _, u := range parsed.Units {
		if u.IsKernel {
			kernels = append(kernels, u)
		}
	}
	if len(kernels) == 0 {
		return MetalComputeDispatchDescriptor{}, fmt.Errorf("%w: no kernel void unit found", ErrTIRMicroIRMetalInvalidMSL)
	}

	selected := kernels[0]
	if reqEntry := strings.TrimSpace(bundle.Entry); reqEntry != "" {
		for _, k := range kernels {
			if k.Name == reqEntry {
				selected = k
				break
			}
		}
	}

	threadsPerTG := bundle.Threads
	if threadsPerTG == 0 && selected.MaxThreadsPerTG > 0 {
		threadsPerTG = uint32(selected.MaxThreadsPerTG)
	}
	if threadsPerTG == 0 && (bundle.Block[0] > 0 || bundle.Block[1] > 0 || bundle.Block[2] > 0) {
		bx, by, bz := bundle.Block[0], bundle.Block[1], bundle.Block[2]
		if bx == 0 {
			bx = 1
		}
		if by == 0 {
			by = 1
		}
		if bz == 0 {
			bz = 1
		}
		threadsPerTG = bx * by * bz
	}

	block := bundle.Block
	if block == ([3]uint32{}) && threadsPerTG > 0 {
		block = [3]uint32{threadsPerTG, 1, 1}
	}

	tgMem := bundle.DynSmem
	if tgMem == 0 {
		for _, ks := range report.Kernels {
			if ks.Name == selected.Name && ks.StaticTGBytes > 0 {
				tgMem = uint32(ks.StaticTGBytes)
				break
			}
		}
	}

	key := OpDispatchKey{
		OpID:    bundle.OpID,
		DType:   bundle.DType,
		Layout:  bundle.Layout,
		Backend: OpBackendMetal,
		Arch:    bundle.Arch,
	}.Normalized()

	sum := sha256.Sum256([]byte(src))

	return MetalComputeDispatchDescriptor{
		Key:            key,
		Entry:          selected.Name,
		SourceSHA256:   hex.EncodeToString(sum[:]),
		ABISignature:   strings.TrimSpace(bundle.ABISignature),
		ThreadsPerTG:   threadsPerTG,
		ThreadgroupMem: tgMem,
		Grid:           bundle.Grid,
		Block:          block,
		KernelCount:    len(kernels),
		AuditErrors:    report.ErrorCount,
		AuditWarnings:  report.WarningCount,
		AuditReport:    report,
	}, nil
}

func hasBalancedMSLDelimiters(src string) bool {
	stack := make([]byte, 0, 32)
	n := len(src)
	for i := 0; i < n; i++ {
		c := src[i]
		if c == '/' && i+1 < n && src[i+1] == '/' {
			i += 2
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			closed := false
			for i+1 < n {
				if src[i] == '*' && src[i+1] == '/' {
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return false
			}
			continue
		}
		if c == '"' || c == '\'' {
			quote := c
			i++
			closed := false
			for i < n {
				if src[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if src[i] == quote {
					closed = true
					break
				}
				i++
			}
			if !closed {
				return false
			}
			continue
		}
		switch c {
		case '{', '(':
			stack = append(stack, c)
		case '}':
			if len(stack) == 0 || stack[len(stack)-1] != '{' {
				return false
			}
			stack = stack[:len(stack)-1]
		case ')':
			if len(stack) == 0 || stack[len(stack)-1] != '(' {
				return false
			}
			stack = stack[:len(stack)-1]
		}
	}
	return len(stack) == 0
}

type TIRMicroIRMetalConsumer struct {
	mu         sync.RWMutex
	active     map[OpDispatchKey]MetalComputeDispatchDescriptor
	history    map[OpDispatchKey][]MetalComputeDispatchDescriptor
	generation uint64
}

func NewTIRMicroIRMetalConsumer() *TIRMicroIRMetalConsumer {
	return &TIRMicroIRMetalConsumer{
		active:  make(map[OpDispatchKey]MetalComputeDispatchDescriptor),
		history: make(map[OpDispatchKey][]MetalComputeDispatchDescriptor),
	}
}

func normalizeMetalDispatchKey(key OpDispatchKey) OpDispatchKey {
	key.Backend = OpBackendMetal
	return key.Normalized()
}

func (c *TIRMicroIRMetalConsumer) Bind(bundle TIRMicroIRBundleV1) (MetalComputeDispatchDescriptor, error) {
	desc, err := ValidateMicroIRMetalBundle(bundle)
	if err != nil {
		return MetalComputeDispatchDescriptor{}, err
	}
	if !desc.Key.valid() {
		return MetalComputeDispatchDescriptor{}, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if prev, ok := c.active[desc.Key]; ok {
		c.history[desc.Key] = append(c.history[desc.Key], prev)
	}
	c.generation++
	desc.Generation = c.generation
	c.active[desc.Key] = desc
	return desc, nil
}

func (c *TIRMicroIRMetalConsumer) Rollback(key OpDispatchKey) (MetalComputeDispatchDescriptor, error) {
	norm := normalizeMetalDispatchKey(key)
	if !norm.valid() {
		return MetalComputeDispatchDescriptor{}, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	stack := c.history[norm]
	if len(stack) == 0 {
		return MetalComputeDispatchDescriptor{}, fmt.Errorf("%w: %s", ErrTIRMicroIRMetalNoRollback, norm)
	}
	prev := stack[len(stack)-1]
	stack = stack[:len(stack)-1]
	if len(stack) == 0 {
		delete(c.history, norm)
	} else {
		c.history[norm] = stack
	}

	c.generation++
	prev.Generation = c.generation
	c.active[norm] = prev
	return prev, nil
}

func (c *TIRMicroIRMetalConsumer) RollbackOrRemove(key OpDispatchKey) (MetalComputeDispatchDescriptor, bool, error) {
	norm := normalizeMetalDispatchKey(key)
	if !norm.valid() {
		return MetalComputeDispatchDescriptor{}, false, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if _, ok := c.active[norm]; !ok {
		return MetalComputeDispatchDescriptor{}, false, fmt.Errorf("%w: %s", ErrTIRMicroIRMetalNoRollback, norm)
	}

	stack := c.history[norm]
	if len(stack) == 0 {
		delete(c.active, norm)
		c.generation++
		return MetalComputeDispatchDescriptor{}, false, nil
	}

	prev := stack[len(stack)-1]
	stack = stack[:len(stack)-1]
	if len(stack) == 0 {
		delete(c.history, norm)
	} else {
		c.history[norm] = stack
	}

	c.generation++
	prev.Generation = c.generation
	c.active[norm] = prev
	return prev, true, nil
}

func (c *TIRMicroIRMetalConsumer) Active(key OpDispatchKey) (MetalComputeDispatchDescriptor, bool) {
	norm := normalizeMetalDispatchKey(key)
	if !norm.valid() {
		return MetalComputeDispatchDescriptor{}, false
	}

	c.mu.RLock()
	defer c.mu.RUnlock()

	desc, ok := c.active[norm]
	return desc, ok
}

func (c *TIRMicroIRMetalConsumer) Invoker(key OpDispatchKey) OpKernelInvokeFunc {
	norm := normalizeMetalDispatchKey(key)
	return func(ctx context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return OpInvokeResult{}, err
			}
		}
		desc, ok := c.Active(norm)
		if !ok {
			return OpInvokeResult{}, fmt.Errorf("%w: %s", ErrOpDispatchNotFound, norm)
		}

		h := sha256.New()
		_, _ = fmt.Fprintf(h, "metal|%s|%s|%s|%d|%d", desc.SourceSHA256, desc.Entry, strings.TrimSpace(req.ModelFamily), req.Rows, req.Cols)
		return OpInvokeResult{
			Backend:      OpBackendMetal,
			Arch:         desc.Key.Arch,
			Symbol:       desc.Entry,
			Source:       TIRBundleSchemaMicroIRV1,
			Generation:   desc.Generation,
			OutputDigest: "sha256:" + hex.EncodeToString(h.Sum(nil)),
		}, nil
	}
}
