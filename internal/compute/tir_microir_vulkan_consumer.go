package compute

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

const (
	SPIRVMagic                   uint32 = 0x07230203
	SPIRVOpEntryPoint            uint16 = 15
	SPIRVExecutionModelGLCompute uint32 = 5
)

const (
	spirvHeaderWords          = 5
	spirvVersion15            = 0x00010500
	spirvOpMemoryModel        = 14
	spirvOpExecutionMode      = 16
	spirvOpCapability         = 17
	spirvCapabilityShader     = 1
	spirvAddressingLogical    = 0
	spirvMemoryModelGLSL450   = 1
	spirvExecModeLocalSize    = 17
	spirvDefaultLocalSizeX    = 64
	spirvDefaultLocalSizeY    = 1
	spirvDefaultLocalSizeZ    = 1
	spirvMinimalIDBound       = 4
	spirvMinimalEntryPointID  = 1
	spirvMaxSupportedMinorVer = 6
)

var (
	ErrTIRMicroIRVulkanInvalidSPIRV      = errors.New("compute: invalid vulkan spir-v binary")
	ErrTIRMicroIRVulkanBadMagic          = errors.New("compute: invalid vulkan spir-v magic")
	ErrTIRMicroIRVulkanBadVersion        = errors.New("compute: invalid vulkan spir-v version")
	ErrTIRMicroIRVulkanBadAlignment      = errors.New("compute: invalid vulkan spir-v alignment")
	ErrTIRMicroIRVulkanMissingEntryPoint = errors.New("compute: vulkan spir-v missing GLCompute entry point")
	ErrTIRMicroIRVulkanNoRollback        = errors.New("compute: vulkan microir consumer has no rollback entry")
)

type VulkanComputeDispatchDescriptor struct {
	Key            OpDispatchKey `json:"key"`
	Entry          string        `json:"entry"`
	SPIRVSHA256    string        `json:"spirv_sha256"`
	ABISignature   string        `json:"abi_signature"`
	SPIRVVersion   string        `json:"spirv_version"`
	SPIRVMajor     uint8         `json:"spirv_major"`
	SPIRVMinor     uint8         `json:"spirv_minor"`
	GeneratorMagic uint32        `json:"generator_magic"`
	Bound          uint32        `json:"bound"`
	WordCount      int           `json:"word_count"`
	ByteCount      int           `json:"byte_count"`
	WorkgroupSize  [3]uint32     `json:"workgroup_size"`
	Grid           [3]uint32     `json:"grid"`
	SharedMemBytes uint32        `json:"shared_mem_bytes"`
	Generation     uint64        `json:"generation"`
}

func ValidateSPIRVBinary(raw []byte) (VulkanComputeDispatchDescriptor, error) {
	if len(raw) < spirvHeaderWords*4 || len(raw)%4 != 0 {
		return VulkanComputeDispatchDescriptor{}, fmt.Errorf("%w: byte_len=%d", ErrTIRMicroIRVulkanBadAlignment, len(raw))
	}

	wordCount := len(raw) / 4
	words := make([]uint32, wordCount)
	for i := 0; i < wordCount; i++ {
		words[i] = binary.LittleEndian.Uint32(raw[i*4 : (i+1)*4])
	}

	if words[0] != SPIRVMagic {
		return VulkanComputeDispatchDescriptor{}, fmt.Errorf("%w: got 0x%08x", ErrTIRMicroIRVulkanBadMagic, words[0])
	}

	versionWord := words[1]
	major := uint8((versionWord >> 16) & 0xFF)
	minor := uint8((versionWord >> 8) & 0xFF)
	if (versionWord&0xFF0000FF) != 0 || major != 1 || minor > spirvMaxSupportedMinorVer {
		return VulkanComputeDispatchDescriptor{}, fmt.Errorf("%w: 0x%08x", ErrTIRMicroIRVulkanBadVersion, versionWord)
	}

	generator := words[2]
	bound := words[3]
	schema := words[4]
	if bound == 0 || schema != 0 {
		return VulkanComputeDispatchDescriptor{}, fmt.Errorf("%w: bound=%d schema=%d", ErrTIRMicroIRVulkanInvalidSPIRV, bound, schema)
	}

	var entry string
	off := spirvHeaderWords
	for off < len(words) {
		inst := words[off]
		wc := int(inst >> 16)
		op := uint16(inst & 0xFFFF)
		if wc < 1 || off+wc > len(words) {
			return VulkanComputeDispatchDescriptor{}, fmt.Errorf("%w: invalid instruction at word %d (wc=%d total=%d)", ErrTIRMicroIRVulkanInvalidSPIRV, off, wc, len(words))
		}
		if entry == "" && op == SPIRVOpEntryPoint && wc >= 4 && words[off+1] == SPIRVExecutionModelGLCompute {
			if name, ok := decodeSPIRVLiteralString(words[off+3 : off+wc]); ok && isValidSPIRVIdentifier(name) {
				entry = name
			}
		}
		off += wc
	}

	if entry == "" {
		return VulkanComputeDispatchDescriptor{}, ErrTIRMicroIRVulkanMissingEntryPoint
	}

	sum := sha256.Sum256(raw)
	return VulkanComputeDispatchDescriptor{
		Entry:          entry,
		SPIRVSHA256:    hex.EncodeToString(sum[:]),
		SPIRVVersion:   fmt.Sprintf("%d.%d", major, minor),
		SPIRVMajor:     major,
		SPIRVMinor:     minor,
		GeneratorMagic: generator,
		Bound:          bound,
		WordCount:      wordCount,
		ByteCount:      len(raw),
	}, nil
}

func decodeSPIRVLiteralString(words []uint32) (string, bool) {
	if len(words) == 0 {
		return "", false
	}
	buf := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(buf[i*4:(i+1)*4], w)
	}
	nul := bytes.IndexByte(buf, 0)
	if nul <= 0 {
		return "", false
	}
	raw := buf[:nul]
	if !utf8.Valid(raw) {
		return "", false
	}
	return string(raw), true
}

func isValidSPIRVIdentifier(s string) bool {
	if s == "" || !utf8.ValidString(s) {
		return false
	}
	for i, r := range s {
		if r == '_' || unicode.IsLetter(r) {
			continue
		}
		if i > 0 && unicode.IsDigit(r) {
			continue
		}
		return false
	}
	return true
}

func ValidateMicroIRVulkanBundle(bundle TIRMicroIRBundleV1) (VulkanComputeDispatchDescriptor, error) {
	encoded := strings.TrimSpace(bundle.SPIRVB64)
	if encoded == "" {
		return VulkanComputeDispatchDescriptor{}, fmt.Errorf("%w: empty spirv_b64", ErrTIRMicroIRVulkanInvalidSPIRV)
	}
	decoded, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil || len(decoded) == 0 {
		return VulkanComputeDispatchDescriptor{}, fmt.Errorf("%w: invalid spirv_b64", ErrTIRMicroIRVulkanInvalidSPIRV)
	}

	desc, err := ValidateSPIRVBinary(decoded)
	if err != nil {
		return VulkanComputeDispatchDescriptor{}, err
	}

	desc.Key = OpDispatchKey{
		OpID:    bundle.OpID,
		DType:   bundle.DType,
		Layout:  bundle.Layout,
		Backend: OpBackendVulkan,
		Arch:    bundle.Arch,
	}.Normalized()
	desc.ABISignature = strings.TrimSpace(bundle.ABISignature)
	desc.WorkgroupSize = bundle.Block
	if desc.WorkgroupSize == ([3]uint32{}) && bundle.Threads > 0 {
		desc.WorkgroupSize = [3]uint32{bundle.Threads, 1, 1}
	}
	desc.Grid = bundle.Grid
	desc.SharedMemBytes = bundle.DynSmem
	return desc, nil
}

func EncodeMinimalComputeSPIRV(entry string) []byte {
	nameBytes := append([]byte(entry), 0)
	nameWordCount := (len(nameBytes) + 3) / 4
	padded := make([]byte, nameWordCount*4)
	copy(padded, nameBytes)

	words := make([]uint32, 0, spirvHeaderWords+2+3+3+nameWordCount+6)
	words = append(words,
		SPIRVMagic,
		spirvVersion15,
		0,
		spirvMinimalIDBound,
		0,
	)
	words = append(words,
		(2<<16)|spirvOpCapability,
		spirvCapabilityShader,
	)
	words = append(words,
		(3<<16)|spirvOpMemoryModel,
		spirvAddressingLogical,
		spirvMemoryModelGLSL450,
	)
	words = append(words,
		uint32((3+nameWordCount)<<16)|uint32(SPIRVOpEntryPoint),
		SPIRVExecutionModelGLCompute,
		spirvMinimalEntryPointID,
	)
	for i := 0; i < nameWordCount; i++ {
		words = append(words, binary.LittleEndian.Uint32(padded[i*4:(i+1)*4]))
	}
	words = append(words,
		(6<<16)|spirvOpExecutionMode,
		spirvMinimalEntryPointID,
		spirvExecModeLocalSize,
		spirvDefaultLocalSizeX,
		spirvDefaultLocalSizeY,
		spirvDefaultLocalSizeZ,
	)

	out := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(out[i*4:(i+1)*4], w)
	}
	return out
}

type TIRMicroIRVulkanConsumer struct {
	mu         sync.RWMutex
	active     map[OpDispatchKey]VulkanComputeDispatchDescriptor
	history    map[OpDispatchKey][]VulkanComputeDispatchDescriptor
	generation uint64
}

func NewTIRMicroIRVulkanConsumer() *TIRMicroIRVulkanConsumer {
	return &TIRMicroIRVulkanConsumer{
		active:  make(map[OpDispatchKey]VulkanComputeDispatchDescriptor),
		history: make(map[OpDispatchKey][]VulkanComputeDispatchDescriptor),
	}
}

func normalizeVulkanDispatchKey(key OpDispatchKey) OpDispatchKey {
	if strings.TrimSpace(string(key.Backend)) == "" {
		key.Backend = OpBackendVulkan
	}
	return key.Normalized()
}

func (c *TIRMicroIRVulkanConsumer) Bind(bundle TIRMicroIRBundleV1) (VulkanComputeDispatchDescriptor, error) {
	desc, err := ValidateMicroIRVulkanBundle(bundle)
	if err != nil {
		return VulkanComputeDispatchDescriptor{}, err
	}
	if !desc.Key.valid() {
		return VulkanComputeDispatchDescriptor{}, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	c.generation++
	desc.Generation = c.generation
	if prev, ok := c.active[desc.Key]; ok {
		c.history[desc.Key] = append(c.history[desc.Key], prev)
	}
	c.active[desc.Key] = desc
	return desc, nil
}

func (c *TIRMicroIRVulkanConsumer) Rollback(key OpDispatchKey) (VulkanComputeDispatchDescriptor, error) {
	norm := normalizeVulkanDispatchKey(key)
	if !norm.valid() {
		return VulkanComputeDispatchDescriptor{}, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	stack := c.history[norm]
	if len(stack) == 0 {
		return VulkanComputeDispatchDescriptor{}, ErrTIRMicroIRVulkanNoRollback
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

func (c *TIRMicroIRVulkanConsumer) RollbackOrRemove(key OpDispatchKey) (VulkanComputeDispatchDescriptor, bool, error) {
	norm := normalizeVulkanDispatchKey(key)
	if !norm.valid() {
		return VulkanComputeDispatchDescriptor{}, false, ErrOpDispatchInvalidKey
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if stack := c.history[norm]; len(stack) > 0 {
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

	if _, ok := c.active[norm]; !ok {
		return VulkanComputeDispatchDescriptor{}, false, ErrTIRMicroIRVulkanNoRollback
	}
	delete(c.active, norm)
	c.generation++
	return VulkanComputeDispatchDescriptor{}, false, nil
}

func (c *TIRMicroIRVulkanConsumer) Active(key OpDispatchKey) (VulkanComputeDispatchDescriptor, bool) {
	norm := normalizeVulkanDispatchKey(key)
	if !norm.valid() {
		return VulkanComputeDispatchDescriptor{}, false
	}

	c.mu.RLock()
	defer c.mu.RUnlock()

	desc, ok := c.active[norm]
	return desc, ok
}

func (c *TIRMicroIRVulkanConsumer) Invoker(key OpDispatchKey) OpKernelInvokeFunc {
	norm := normalizeVulkanDispatchKey(key)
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
		return OpInvokeResult{
			Backend:      OpBackendVulkan,
			Arch:         desc.Key.Arch,
			Symbol:       desc.Entry,
			Source:       TIRBundleSchemaMicroIRV1,
			Generation:   desc.Generation,
			OutputDigest: vulkanMicroIROutputDigest(desc, req),
		}, nil
	}
}

func vulkanMicroIROutputDigest(desc VulkanComputeDispatchDescriptor, req OpInvokeRequest) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(
		h,
		"vulkan|%s|%s|%s|%s|%d|%d|%s",
		desc.Key.String(),
		desc.Entry,
		desc.SPIRVSHA256,
		desc.ABISignature,
		req.Rows,
		req.Cols,
		strings.TrimSpace(req.ModelFamily),
	)
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}
