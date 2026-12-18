package compute

import (
	"errors"
	"fmt"
	"sync"
)

const VMMMinMacroSlabGranularity int64 = 2 * 1024 * 1024

type VMMMacroSlabKind string

const (
	MacroSlabWeightsRO       VMMMacroSlabKind = "WeightSlab[RO]"
	MacroSlabKVPool          VMMMacroSlabKind = "KVPoolSlab"
	MacroSlabShadowStepArena VMMMacroSlabKind = "ShadowStepArena"
)

type VMMProtection uint8

const (
	VMMProtNone      VMMProtection = 0
	VMMProtReadOnly  VMMProtection = 1
	VMMProtReadWrite VMMProtection = 3
)

var (
	ErrVMMGuardHoleFault     = errors.New("compute: vmm access hits unmapped 2 MiB guard hole")
	ErrVMMReadOnlyViolation  = errors.New("compute: write access denied on PROT_READ WeightSlab[RO]")
	ErrVMMOutOfRange         = errors.New("compute: vmm access outside reserved macro-slab VA range")
	ErrVMMInvalidGranularity = errors.New("compute: invalid VMM allocation granularity")
)

type VMMMacroSlabRegion struct {
	Kind       VMMMacroSlabKind `json:"kind"`
	BaseVA     uint64           `json:"base_va"`
	SizeBytes  int64            `json:"size_bytes"`
	Protection VMMProtection    `json:"protection"`
	GuardHole  bool             `json:"guard_hole"`
}

type VMMMacroSlabLayout struct {
	mu          sync.RWMutex
	Granularity int64                `json:"granularity"`
	BaseVA      uint64               `json:"base_va"`
	TotalBytes  int64                `json:"total_bytes"`
	Regions     []VMMMacroSlabRegion `json:"regions"`
}

func alignUpVMM(n, gran int64) int64 {
	if n <= 0 {
		return gran
	}
	return ((n + gran - 1) / gran) * gran
}

func EffectiveVMMGranularity(driverGranularity int64) int64 {
	if driverGranularity < VMMMinMacroSlabGranularity {
		return VMMMinMacroSlabGranularity
	}
	return alignUpVMM(driverGranularity, VMMMinMacroSlabGranularity)
}

func PlanVMMMacroSlabs(baseVA uint64, driverGranularity, weightBytes, kvBytes, shadowBytes int64) (*VMMMacroSlabLayout, error) {
	if driverGranularity < 0 {
		return nil, fmt.Errorf("%w: %d", ErrVMMInvalidGranularity, driverGranularity)
	}
	gran := EffectiveVMMGranularity(driverGranularity)
	if baseVA == 0 {
		baseVA = uint64(gran)
	}
	if baseVA%uint64(gran) != 0 {
		baseVA = ((baseVA + uint64(gran) - 1) / uint64(gran)) * uint64(gran)
	}

	wSize := alignUpVMM(weightBytes, gran)
	kvSize := alignUpVMM(kvBytes, gran)
	shSize := alignUpVMM(shadowBytes, gran)
	guardSize := gran

	cursor := baseVA
	addRegion := func(kind VMMMacroSlabKind, sz int64, prot VMMProtection, guard bool) VMMMacroSlabRegion {
		r := VMMMacroSlabRegion{
			Kind:       kind,
			BaseVA:     cursor,
			SizeBytes:  sz,
			Protection: prot,
			GuardHole:  guard,
		}
		cursor += uint64(sz)
		return r
	}

	regions := []VMMMacroSlabRegion{
		addRegion(MacroSlabWeightsRO, wSize, VMMProtReadWrite, false),
		addRegion("guard_weights_kv", guardSize, VMMProtNone, true),
		addRegion(MacroSlabKVPool, kvSize, VMMProtReadWrite, false),
		addRegion("guard_kv_shadow", guardSize, VMMProtNone, true),
		addRegion(MacroSlabShadowStepArena, shSize, VMMProtReadWrite, false),
	}

	return &VMMMacroSlabLayout{
		Granularity: gran,
		BaseVA:      baseVA,
		TotalBytes:  int64(cursor - baseVA),
		Regions:     regions,
	}, nil
}

func (l *VMMMacroSlabLayout) SealWeightsReadOnly() {
	l.mu.Lock()
	defer l.mu.Unlock()
	for i := range l.Regions {
		if l.Regions[i].Kind == MacroSlabWeightsRO {
			l.Regions[i].Protection = VMMProtReadOnly
		}
	}
}

func (l *VMMMacroSlabLayout) Region(kind VMMMacroSlabKind) (VMMMacroSlabRegion, bool) {
	l.mu.RLock()
	defer l.mu.RUnlock()
	for _, r := range l.Regions {
		if r.Kind == kind {
			return r, true
		}
	}
	return VMMMacroSlabRegion{}, false
}

func (l *VMMMacroSlabLayout) ValidateAddressAccess(addr, length uint64, write bool) error {
	if length == 0 {
		return nil
	}
	end := addr + length
	if end < addr {
		return ErrVMMOutOfRange
	}
	l.mu.RLock()
	defer l.mu.RUnlock()
	for _, r := range l.Regions {
		rEnd := r.BaseVA + uint64(r.SizeBytes)
		if end <= r.BaseVA || addr >= rEnd {
			continue
		}
		if r.GuardHole || r.Protection == VMMProtNone {
			return fmt.Errorf("%w: [0x%x, 0x%x) overlaps %s", ErrVMMGuardHoleFault, addr, end, r.Kind)
		}
		if write && r.Protection == VMMProtReadOnly {
			return fmt.Errorf("%w: [0x%x, 0x%x) targets %s", ErrVMMReadOnlyViolation, addr, end, r.Kind)
		}
		if addr >= r.BaseVA && end <= rEnd {
			return nil
		}
	}
	return fmt.Errorf("%w: [0x%x, 0x%x)", ErrVMMOutOfRange, addr, end)
}

// VMMReservation decouples logical virtual address space reservation from physical memory backing (#10720, epic #2236).
// At session initialization, virtual capacity matching the full context length (e.g. 128k tokens)
// is reserved; physical device pages are mapped dynamically as tokens arrive, eliminating reallocation copies.
type VMMReservation struct {
	mu            sync.Mutex
	MaxTokens     int
	Stride        int
	VirtualBytes  int64
	PhysicalBytes int64
	MappedPages   map[int]int64 // page index -> physical bytes mapped
	pageSize      int64
}

// NewVMMReservation creates a virtual memory reservation for up to maxTokens.
func NewVMMReservation(maxTokens, stride int, pageSize int64) *VMMReservation {
	if pageSize <= 0 {
		pageSize = 2 * 1024 * 1024 // 2MB standard huge page
	}
	virtualBytes := int64(maxTokens * stride * 4)
	return &VMMReservation{
		MaxTokens:    maxTokens,
		Stride:       stride,
		VirtualBytes: virtualBytes,
		pageSize:     pageSize,
		MappedPages:  make(map[int]int64),
	}
}

// MapPhysicalPage maps a physical page to cover the given token offset.
func (r *VMMReservation) MapPhysicalPage(tokenOffset int) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if tokenOffset < 0 || tokenOffset >= r.MaxTokens {
		return 0, fmt.Errorf("token offset %d outside reserved virtual bounds [0, %d)", tokenOffset, r.MaxTokens)
	}

	byteOffset := int64(tokenOffset * r.Stride * 4)
	pageIdx := int(byteOffset / r.pageSize)

	if _, exists := r.MappedPages[pageIdx]; !exists {
		r.MappedPages[pageIdx] = r.pageSize
		r.PhysicalBytes += r.pageSize
	}
	return pageIdx, nil
}

// UnmapPhysicalPage releases physical backing for a page while preserving the virtual address slot.
func (r *VMMReservation) UnmapPhysicalPage(pageIdx int) bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	bytes, ok := r.MappedPages[pageIdx]
	if !ok {
		return false
	}
	delete(r.MappedPages, pageIdx)
	r.PhysicalBytes -= bytes
	return true
}

// PageCount returns the number of physical pages currently mapped.
func (r *VMMReservation) PageCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.MappedPages)
}
