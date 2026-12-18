package radixkv

import (
	"errors"
	"fmt"
	"sort"
	"sync"
)

var (
	ErrInvalidRecoverabilityDesc = errors.New("radixkv: invalid state recoverability descriptor")
	ErrEmptyPrefixID             = errors.New("radixkv: empty prefix id")
)

type StateRecoverabilityKind uint8

const (
	StateRecoverabilityCompleteHistory StateRecoverabilityKind = iota
	StateRecoverabilitySnapshotOnly
	StateRecoverabilityClosedBlockBoundary
)

func (k StateRecoverabilityKind) String() string {
	switch k {
	case StateRecoverabilityCompleteHistory:
		return "complete_history"
	case StateRecoverabilitySnapshotOnly:
		return "snapshot_only"
	case StateRecoverabilityClosedBlockBoundary:
		return "closed_block_boundary"
	default:
		return "unknown"
	}
}

type StateRecoverabilityDesc struct {
	StateID     string
	Kind        StateRecoverabilityKind
	MaxLen      int
	Checkpoints []int
	BlockSize   int
}

type RecoverabilitySet struct {
	Positions []int
}

func (r RecoverabilitySet) Contains(pos int) bool {
	idx := sort.SearchInts(r.Positions, pos)
	return idx < len(r.Positions) && r.Positions[idx] == pos
}

func (r RecoverabilitySet) MaxRecoverableLE(target int) (int, bool) {
	if len(r.Positions) == 0 || target < r.Positions[0] {
		return 0, false
	}
	idx := sort.SearchInts(r.Positions, target)
	if idx < len(r.Positions) && r.Positions[idx] == target {
		return r.Positions[idx], true
	}
	if idx == 0 {
		return 0, false
	}
	return r.Positions[idx-1], true
}

func stateRecoverablePositions(d StateRecoverabilityDesc) ([]int, error) {
	if d.MaxLen < 0 {
		return nil, fmt.Errorf("%w: state %q negative max_len %d", ErrInvalidRecoverabilityDesc, d.StateID, d.MaxLen)
	}
	switch d.Kind {
	case StateRecoverabilityCompleteHistory:
		pos := make([]int, d.MaxLen+1)
		for i := 0; i <= d.MaxLen; i++ {
			pos[i] = i
		}
		return pos, nil
	case StateRecoverabilitySnapshotOnly:
		seen := make(map[int]struct{}, len(d.Checkpoints))
		pos := make([]int, 0, len(d.Checkpoints))
		for _, cp := range d.Checkpoints {
			if cp < 0 || cp > d.MaxLen {
				return nil, fmt.Errorf("%w: state %q checkpoint %d out of [0,%d]", ErrInvalidRecoverabilityDesc, d.StateID, cp, d.MaxLen)
			}
			if _, ok := seen[cp]; !ok {
				seen[cp] = struct{}{}
				pos = append(pos, cp)
			}
		}
		sort.Ints(pos)
		return pos, nil
	case StateRecoverabilityClosedBlockBoundary:
		if d.BlockSize <= 0 {
			return nil, fmt.Errorf("%w: state %q closed_block_boundary requires block_size > 0", ErrInvalidRecoverabilityDesc, d.StateID)
		}
		pos := make([]int, 0, d.MaxLen/d.BlockSize+1)
		for p := 0; p <= d.MaxLen; p += d.BlockSize {
			pos = append(pos, p)
		}
		return pos, nil
	default:
		return nil, fmt.Errorf("%w: state %q unknown kind %d", ErrInvalidRecoverabilityDesc, d.StateID, d.Kind)
	}
}

func intersectSortedInts(a, b []int) []int {
	out := make([]int, 0)
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		switch {
		case a[i] < b[j]:
			i++
		case a[i] > b[j]:
			j++
		default:
			out = append(out, a[i])
			i++
			j++
		}
	}
	return out
}

func ComputeJointRecoverability(states []StateRecoverabilityDesc) (RecoverabilitySet, error) {
	if len(states) == 0 {
		return RecoverabilitySet{}, nil
	}
	acc, err := stateRecoverablePositions(states[0])
	if err != nil {
		return RecoverabilitySet{}, err
	}
	for i := 1; i < len(states); i++ {
		next, err := stateRecoverablePositions(states[i])
		if err != nil {
			return RecoverabilitySet{}, err
		}
		acc = intersectSortedInts(acc, next)
	}
	return RecoverabilitySet{Positions: acc}, nil
}

type BoundaryMode string

const (
	BoundaryExactSavedOutput BoundaryMode = "exact_saved_output"
	BoundaryStepReplay       BoundaryMode = "step_replay"
	BoundaryFullPrefill      BoundaryMode = "full_prefill"
)

type BoundaryResolution struct {
	Mode        BoundaryMode
	RecoverPos  int
	ReplayFrom  int
	ReplayCount int
}

func ResolvePrefixBoundary(targetLen int, savedOutputAtTarget bool, r RecoverabilitySet) BoundaryResolution {
	if targetLen <= 0 {
		return BoundaryResolution{Mode: BoundaryFullPrefill}
	}
	if savedOutputAtTarget && r.Contains(targetLen) {
		return BoundaryResolution{
			Mode:        BoundaryExactSavedOutput,
			RecoverPos:  targetLen,
			ReplayFrom:  targetLen,
			ReplayCount: 0,
		}
	}
	if p, ok := r.MaxRecoverableLE(targetLen - 1); ok && p > 0 {
		return BoundaryResolution{
			Mode:        BoundaryStepReplay,
			RecoverPos:  p,
			ReplayFrom:  p,
			ReplayCount: targetLen - p,
		}
	}
	return BoundaryResolution{
		Mode:        BoundaryFullPrefill,
		RecoverPos:  0,
		ReplayFrom:  0,
		ReplayCount: targetLen,
	}
}

type coupledPrefixEntry struct {
	kvPages     map[int]struct{}
	checkpoints map[CheckpointID]struct{}
}

type CoupledPrefixResidency struct {
	mu           sync.RWMutex
	entries      map[string]*coupledPrefixEntry
	pageToPrefix map[int]map[string]struct{}
	cpToPrefix   map[CheckpointID]map[string]struct{}
}

func NewCoupledPrefixResidency() *CoupledPrefixResidency {
	return &CoupledPrefixResidency{
		entries:      make(map[string]*coupledPrefixEntry),
		pageToPrefix: make(map[int]map[string]struct{}),
		cpToPrefix:   make(map[CheckpointID]map[string]struct{}),
	}
}

func (c *CoupledPrefixResidency) Register(prefixID string, kvPages []int, checkpoints []CheckpointID) error {
	if prefixID == "" {
		return ErrEmptyPrefixID
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.invalidateLocked(prefixID)

	entry := &coupledPrefixEntry{
		kvPages:     make(map[int]struct{}, len(kvPages)),
		checkpoints: make(map[CheckpointID]struct{}, len(checkpoints)),
	}
	for _, p := range kvPages {
		entry.kvPages[p] = struct{}{}
		if c.pageToPrefix[p] == nil {
			c.pageToPrefix[p] = make(map[string]struct{})
		}
		c.pageToPrefix[p][prefixID] = struct{}{}
	}
	for _, cp := range checkpoints {
		entry.checkpoints[cp] = struct{}{}
		if c.cpToPrefix[cp] == nil {
			c.cpToPrefix[cp] = make(map[string]struct{})
		}
		c.cpToPrefix[cp][prefixID] = struct{}{}
	}
	c.entries[prefixID] = entry
	return nil
}

func (c *CoupledPrefixResidency) IsResident(prefixID string) bool {
	c.mu.RLock()
	defer c.mu.RUnlock()
	_, ok := c.entries[prefixID]
	return ok
}

func (c *CoupledPrefixResidency) InvalidateKVPage(pageID int) []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	affected := c.pageToPrefix[pageID]
	if len(affected) == 0 {
		return nil
	}
	ids := make([]string, 0, len(affected))
	for id := range affected {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		c.invalidateLocked(id)
	}
	return ids
}

func (c *CoupledPrefixResidency) InvalidateRecurrentCheckpoint(cpID CheckpointID) []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	affected := c.cpToPrefix[cpID]
	if len(affected) == 0 {
		return nil
	}
	ids := make([]string, 0, len(affected))
	for id := range affected {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		c.invalidateLocked(id)
	}
	return ids
}

func (c *CoupledPrefixResidency) invalidateLocked(prefixID string) {
	entry, ok := c.entries[prefixID]
	if !ok {
		return
	}
	for p := range entry.kvPages {
		if set := c.pageToPrefix[p]; set != nil {
			delete(set, prefixID)
			if len(set) == 0 {
				delete(c.pageToPrefix, p)
			}
		}
	}
	for cp := range entry.checkpoints {
		if set := c.cpToPrefix[cp]; set != nil {
			delete(set, prefixID)
			if len(set) == 0 {
				delete(c.cpToPrefix, cp)
			}
		}
	}
	delete(c.entries, prefixID)
}
