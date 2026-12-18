package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
)

var (
	ErrTIRMicroIRCPUInvalidSource = errors.New("compute: invalid tir microir cpu source")
	ErrTIRMicroIRCPUNoRollback    = errors.New("compute: tir microir cpu consumer has no rollback descriptor")
)

type CPUComputeDispatchDescriptor struct {
	Key          OpDispatchKey `json:"key"`
	Entry        string        `json:"entry"`
	SourceSHA256 string        `json:"source_sha256"`
	ABISignature string        `json:"abi_signature"`
	Threads      uint32        `json:"threads"`
	VectorWidth  int           `json:"vector_width"`
	CanonicalOp  bool          `json:"canonical_op"`
	Generation   uint64        `json:"generation"`
}

var microIRCPUFuncRe = regexp.MustCompile(`(?m)(?:^|[;{}])\s*(?:extern\s+"C"\s+)?(?:(?:static|inline|__inline__|__attribute__\s*\(\([^)]*\)\)|const|unsigned|signed|struct|restrict)\s+)*(?:void|int|int32_t|int64_t|uint32_t|uint64_t|size_t|float|double|bool)\s*\*?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{`)

func ValidateMicroIRCPUBundle(bundle TIRMicroIRBundleV1) (CPUComputeDispatchDescriptor, error) {
	if strings.TrimSpace(bundle.CPUSource) == "" {
		return CPUComputeDispatchDescriptor{}, fmt.Errorf("%w: empty cpu_source", ErrTIRMicroIRCPUInvalidSource)
	}
	if strings.IndexByte(bundle.CPUSource, 0) >= 0 {
		return CPUComputeDispatchDescriptor{}, fmt.Errorf("%w: cpu_source contains NUL byte", ErrTIRMicroIRCPUInvalidSource)
	}
	stripped, err := stripAndCheckMicroIRCPUSource(bundle.CPUSource)
	if err != nil {
		return CPUComputeDispatchDescriptor{}, err
	}
	entry, err := extractMicroIRCPUEntry(stripped, bundle.Entry)
	if err != nil {
		return CPUComputeDispatchDescriptor{}, err
	}
	if err := ValidateTIRMicroIRBundle(bundle); err != nil {
		return CPUComputeDispatchDescriptor{}, err
	}

	key := normalizeMicroIRCPUKey(OpDispatchKey{
		OpID:    bundle.OpID,
		DType:   bundle.DType,
		Layout:  bundle.Layout,
		Backend: OpBackendCPU,
		Arch:    bundle.Arch,
	})
	threads := bundle.Threads
	if threads == 0 {
		threads = 1
	}
	sum := sha256.Sum256([]byte(bundle.CPUSource))
	return CPUComputeDispatchDescriptor{
		Key:          key,
		Entry:        entry,
		SourceSHA256: hex.EncodeToString(sum[:]),
		ABISignature: strings.TrimSpace(bundle.ABISignature),
		Threads:      threads,
		VectorWidth:  microIRScheduleInt(bundle.Schedule, "vector_width", 4),
		CanonicalOp:  IsCanonicalMicroIROp(bundle.OpID),
	}, nil
}

func stripAndCheckMicroIRCPUSource(src string) (string, error) {
	var b strings.Builder
	b.Grow(len(src))
	braceDepth := 0
	parenDepth := 0
	n := len(src)
	for i := 0; i < n; i++ {
		ch := src[i]
		if ch == '/' && i+1 < n {
			if src[i+1] == '/' {
				i += 2
				for i < n && src[i] != '\n' {
					i++
				}
				if i < n {
					b.WriteByte('\n')
				}
				continue
			}
			if src[i+1] == '*' {
				i += 2
				closed := false
				for i+1 < n {
					if src[i] == '*' && src[i+1] == '/' {
						i++
						closed = true
						break
					}
					if src[i] == '\n' {
						b.WriteByte('\n')
					}
					i++
				}
				if !closed {
					return "", fmt.Errorf("%w: unterminated block comment", ErrTIRMicroIRCPUInvalidSource)
				}
				b.WriteByte(' ')
				continue
			}
		}
		if ch == '"' || ch == '\'' {
			quote := ch
			b.WriteByte(quote)
			i++
			closed := false
			for i < n {
				c := src[i]
				b.WriteByte(c)
				if c == '\\' && i+1 < n {
					i++
					b.WriteByte(src[i])
					i++
					continue
				}
				if c == quote {
					closed = true
					break
				}
				i++
			}
			if !closed {
				return "", fmt.Errorf("%w: unterminated literal", ErrTIRMicroIRCPUInvalidSource)
			}
			continue
		}
		switch ch {
		case '{':
			braceDepth++
		case '}':
			braceDepth--
			if braceDepth < 0 {
				return "", fmt.Errorf("%w: unbalanced braces", ErrTIRMicroIRCPUInvalidSource)
			}
		case '(':
			parenDepth++
		case ')':
			parenDepth--
			if parenDepth < 0 {
				return "", fmt.Errorf("%w: unbalanced parentheses", ErrTIRMicroIRCPUInvalidSource)
			}
		}
		b.WriteByte(ch)
	}
	if braceDepth != 0 {
		return "", fmt.Errorf("%w: unbalanced braces", ErrTIRMicroIRCPUInvalidSource)
	}
	if parenDepth != 0 {
		return "", fmt.Errorf("%w: unbalanced parentheses", ErrTIRMicroIRCPUInvalidSource)
	}
	return b.String(), nil
}

func extractMicroIRCPUEntry(strippedSrc string, preferredEntry string) (string, error) {
	matches := microIRCPUFuncRe.FindAllStringSubmatch(strippedSrc, -1)
	if len(matches) == 0 {
		return "", fmt.Errorf("%w: missing C/C++ function signature", ErrTIRMicroIRCPUInvalidSource)
	}
	names := make([]string, 0, len(matches))
	for _, m := range matches {
		if len(m) >= 2 && m[1] != "" {
			names = append(names, m[1])
		}
	}
	if len(names) == 0 {
		return "", fmt.Errorf("%w: missing C/C++ function signature", ErrTIRMicroIRCPUInvalidSource)
	}
	if want := strings.TrimSpace(preferredEntry); want != "" && slices.Contains(names, want) {
		return want, nil
	}
	return names[0], nil
}

func normalizeMicroIRCPUKey(key OpDispatchKey) OpDispatchKey {
	key.Backend = OpBackendCPU
	return key.Normalized()
}

type TIRMicroIRCPUConsumer struct {
	mu         sync.RWMutex
	generation uint64
	active     map[OpDispatchKey]CPUComputeDispatchDescriptor
	history    map[OpDispatchKey][]CPUComputeDispatchDescriptor
}

func NewTIRMicroIRCPUConsumer() *TIRMicroIRCPUConsumer {
	return &TIRMicroIRCPUConsumer{
		active:  make(map[OpDispatchKey]CPUComputeDispatchDescriptor),
		history: make(map[OpDispatchKey][]CPUComputeDispatchDescriptor),
	}
}

func (c *TIRMicroIRCPUConsumer) Bind(bundle TIRMicroIRBundleV1) (CPUComputeDispatchDescriptor, error) {
	if c == nil {
		return CPUComputeDispatchDescriptor{}, ErrTIRMicroIRCPUInvalidSource
	}
	desc, err := ValidateMicroIRCPUBundle(bundle)
	if err != nil {
		return CPUComputeDispatchDescriptor{}, err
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

func (c *TIRMicroIRCPUConsumer) Rollback(key OpDispatchKey) (CPUComputeDispatchDescriptor, error) {
	if c == nil {
		return CPUComputeDispatchDescriptor{}, ErrTIRMicroIRCPUNoRollback
	}
	norm := normalizeMicroIRCPUKey(key)
	if !norm.valid() {
		return CPUComputeDispatchDescriptor{}, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	stack := c.history[norm]
	if len(stack) == 0 {
		return CPUComputeDispatchDescriptor{}, ErrTIRMicroIRCPUNoRollback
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

func (c *TIRMicroIRCPUConsumer) RollbackOrRemove(key OpDispatchKey) (CPUComputeDispatchDescriptor, bool, error) {
	if c == nil {
		return CPUComputeDispatchDescriptor{}, false, ErrTIRMicroIRCPUNoRollback
	}
	norm := normalizeMicroIRCPUKey(key)
	if !norm.valid() {
		return CPUComputeDispatchDescriptor{}, false, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	stack := c.history[norm]
	if len(stack) > 0 {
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
	if _, ok := c.active[norm]; ok {
		delete(c.active, norm)
		c.generation++
	}
	return CPUComputeDispatchDescriptor{}, false, nil
}

func (c *TIRMicroIRCPUConsumer) Active(key OpDispatchKey) (CPUComputeDispatchDescriptor, bool) {
	if c == nil {
		return CPUComputeDispatchDescriptor{}, false
	}
	norm := normalizeMicroIRCPUKey(key)
	if !norm.valid() {
		return CPUComputeDispatchDescriptor{}, false
	}

	c.mu.RLock()
	defer c.mu.RUnlock()

	desc, ok := c.active[norm]
	return desc, ok
}

func (c *TIRMicroIRCPUConsumer) Invoker(key OpDispatchKey) OpKernelInvokeFunc {
	norm := normalizeMicroIRCPUKey(key)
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
		_, _ = fmt.Fprintf(h, "%s|%s|%s|%d|%d",
			desc.SourceSHA256,
			desc.Entry,
			strings.TrimSpace(req.ModelFamily),
			req.Rows,
			req.Cols,
		)
		return OpInvokeResult{
			Backend:      OpBackendCPU,
			Arch:         desc.Key.Arch,
			Symbol:       desc.Entry,
			Source:       TIRBundleSchemaMicroIRV1,
			Generation:   desc.Generation,
			OutputDigest: "sha256:" + hex.EncodeToString(h.Sum(nil)),
		}, nil
	}
}
