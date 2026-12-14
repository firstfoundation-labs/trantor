package compute

import (
	"fmt"
	"math"
	"sort"
	"sync"
)

// Tier3SlotState describes the current lending lifecycle state of a VRAM expert slot.
type Tier3SlotState uint8

const (
	// SlotStateResident indicates the slot holds an active expert in VRAM.
	SlotStateResident Tier3SlotState = iota
	// SlotStateLent indicates the slot's VRAM backing is currently lent as
	// prefill scratch and the expert's pointer-table entry points to pinned host RAM.
	SlotStateLent
)

// String returns a human-readable label for Tier3SlotState.
func (s Tier3SlotState) String() string {
	switch s {
	case SlotStateResident:
		return "resident"
	case SlotStateLent:
		return "lent"
	default:
		return "unknown"
	}
}

// Tier3LendPolicyConfig configures how VRAM expert slots may be temporarily
// lent as prefill scratch and later reclaimed.
type Tier3LendPolicyConfig struct {
	// SlotBytes is the size in bytes of each VRAM expert slot (required > 0).
	SlotBytes int64
	// MinResidentSlots is the minimum number of resident VRAM slots that must
	// remain unlent to preserve decode throughput floor.
	MinResidentSlots int
	// MaxLendRatio caps the fraction of total slots that may be lent at once
	// in (0, 1]. A zero or negative value defaults to 1.0.
	MaxLendRatio float64
	// ContiguousRequired restricts lend selection to a single contiguous run
	// of VRAM slot indices.
	ContiguousRequired bool
}

// Tier3LendSlot describes a VRAM expert slot tracked by Tier3LendPolicy.
type Tier3LendSlot struct {
	SlotID            int
	ExpertID          int
	State             Tier3SlotState
	VRAMAddr          uint64
	PinnedHostAddr    uint64
	HasPinnedHostCopy bool
	Locked            bool
	LastUsedStep      uint64
	AccessCount       uint64
}

// PointerTableRepoint describes a single VRAM pointer-table update performed
// when lending a slot to prefill scratch or reclaiming it back to VRAM.
type PointerTableRepoint struct {
	ExpertID     int
	SlotID       int
	OldAddr      uint64
	NewAddr      uint64
	ToPinnedHost bool
}

// Tier3LendPlan is the deterministic selection result for a prefill scratch lend request.
type Tier3LendPlan struct {
	Slots          []int
	Repoints       []PointerTableRepoint
	LentBytes      int64
	ShortfallBytes int64
	Contiguous     bool
}

// Tier3ReclaimPlan is the deterministic selection result for reclaiming lent slots.
type Tier3ReclaimPlan struct {
	Slots          []int
	Repoints       []PointerTableRepoint
	ReclaimedBytes int64
}

// Tier3LendStats tracks cumulative lending and reclamation activity.
type Tier3LendStats struct {
	LendOps                 int64
	ReclaimOps              int64
	SlotsLentTotal          int64
	SlotsReclaimedTotal     int64
	BytesLentCurrent        int64
	PeakBytesLent           int64
	SkippedNoPinnedHostCopy int64
	SkippedLocked           int64
}

// Tier3LendPolicy manages host-testable lend/reclaim selection and pointer-table
// repoint tracking for VRAM expert slots backed by pinned host RAM.
type Tier3LendPolicy struct {
	mu       sync.Mutex
	cfg      Tier3LendPolicyConfig
	slots    []Tier3LendSlot
	slotByID map[int]int
	ptrTable map[int]uint64
	stats    Tier3LendStats
}

// NewTier3LendPolicy constructs a lend/reclaim policy over the given VRAM slots.
func NewTier3LendPolicy(cfg Tier3LendPolicyConfig, slots []Tier3LendSlot) (*Tier3LendPolicy, error) {
	if cfg.SlotBytes <= 0 {
		return nil, fmt.Errorf("expert_tier3_lend_policy: SlotBytes must be > 0, got %d", cfg.SlotBytes)
	}
	if cfg.MinResidentSlots < 0 {
		return nil, fmt.Errorf("expert_tier3_lend_policy: MinResidentSlots must be >= 0, got %d", cfg.MinResidentSlots)
	}
	if cfg.MaxLendRatio > 1.0 {
		return nil, fmt.Errorf("expert_tier3_lend_policy: MaxLendRatio must be <= 1.0, got %v", cfg.MaxLendRatio)
	}
	if cfg.MaxLendRatio <= 0 {
		cfg.MaxLendRatio = 1.0
	}

	copied := make([]Tier3LendSlot, len(slots))
	copy(copied, slots)
	sort.Slice(copied, func(i, j int) bool {
		return copied[i].SlotID < copied[j].SlotID
	})

	slotByID := make(map[int]int, len(copied))
	ptrTable := make(map[int]uint64, len(copied))
	var currentLentBytes int64

	for i, s := range copied {
		if _, dup := slotByID[s.SlotID]; dup {
			return nil, fmt.Errorf("expert_tier3_lend_policy: duplicate SlotID %d", s.SlotID)
		}
		slotByID[s.SlotID] = i
		if s.State == SlotStateLent {
			ptrTable[s.ExpertID] = s.PinnedHostAddr
			currentLentBytes += cfg.SlotBytes
		} else {
			ptrTable[s.ExpertID] = s.VRAMAddr
		}
	}

	return &Tier3LendPolicy{
		cfg:      cfg,
		slots:    copied,
		slotByID: slotByID,
		ptrTable: ptrTable,
		stats: Tier3LendStats{
			BytesLentCurrent: currentLentBytes,
			PeakBytesLent:    currentLentBytes,
		},
	}, nil
}

// PointerFor returns the current active pointer-table address for expertID.
func (p *Tier3LendPolicy) PointerFor(expertID int) (uint64, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	addr, ok := p.ptrTable[expertID]
	return addr, ok
}

// ResidentSlotCount returns the number of slots currently resident in VRAM.
func (p *Tier3LendPolicy) ResidentSlotCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, s := range p.slots {
		if s.State == SlotStateResident {
			n++
		}
	}
	return n
}

// LentSlotCount returns the number of slots currently lent as prefill scratch.
func (p *Tier3LendPolicy) LentSlotCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, s := range p.slots {
		if s.State == SlotStateLent {
			n++
		}
	}
	return n
}

// Stats returns a snapshot of cumulative lending and reclamation counters.
func (p *Tier3LendPolicy) Stats() Tier3LendStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.stats
}

// SetSlotLocked updates the locked flag of a slot (e.g. when an expert is active
// in the current decode batch and must not be lent).
func (p *Tier3LendPolicy) SetSlotLocked(slotID int, locked bool) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	idx, ok := p.slotByID[slotID]
	if !ok {
		return fmt.Errorf("expert_tier3_lend_policy: unknown SlotID %d", slotID)
	}
	p.slots[idx].Locked = locked
	return nil
}

// RecordAccess updates the recency and access count of the slot holding expertID.
func (p *Tier3LendPolicy) RecordAccess(expertID int, step uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for i := range p.slots {
		if p.slots[i].ExpertID == expertID {
			if step > p.slots[i].LastUsedStep {
				p.slots[i].LastUsedStep = step
			}
			p.slots[i].AccessCount++
			return
		}
	}
}

// PlanLend computes a deterministic lend plan for neededBytes without mutating
// policy state. Only resident, unlocked slots with a valid pinned host copy are
// eligible. Coldest slots (lowest LastUsedStep, then lowest AccessCount, then
// lowest SlotID) are selected first.
func (p *Tier3LendPolicy) PlanLend(neededBytes int64) (Tier3LendPlan, error) {
	if neededBytes < 0 {
		return Tier3LendPlan{}, fmt.Errorf("expert_tier3_lend_policy: neededBytes must be >= 0, got %d", neededBytes)
	}
	if neededBytes == 0 {
		return Tier3LendPlan{Contiguous: true}, nil
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	return p.planLendLocked(neededBytes), nil
}

func (p *Tier3LendPolicy) planLendLocked(neededBytes int64) Tier3LendPlan {
	slotsNeeded := int((neededBytes + p.cfg.SlotBytes - 1) / p.cfg.SlotBytes)
	if slotsNeeded <= 0 {
		return Tier3LendPlan{Contiguous: true}
	}

	totalSlots := len(p.slots)
	residentCount := 0
	lentCount := 0
	for _, s := range p.slots {
		if s.State == SlotStateResident {
			residentCount++
		} else if s.State == SlotStateLent {
			lentCount++
		}
	}

	maxByFloor := residentCount - p.cfg.MinResidentSlots
	if maxByFloor < 0 {
		maxByFloor = 0
	}
	maxTotalLent := int(math.Floor(float64(totalSlots) * p.cfg.MaxLendRatio))
	maxByRatio := maxTotalLent - lentCount
	if maxByRatio < 0 {
		maxByRatio = 0
	}

	budget := slotsNeeded
	if budget > maxByFloor {
		budget = maxByFloor
	}
	if budget > maxByRatio {
		budget = maxByRatio
	}
	if budget <= 0 {
		return Tier3LendPlan{
			ShortfallBytes: neededBytes,
			Contiguous:     p.cfg.ContiguousRequired,
		}
	}

	var chosen []Tier3LendSlot
	if p.cfg.ContiguousRequired {
		chosen = p.selectContiguousLocked(budget)
	} else {
		chosen = p.selectColdestLocked(budget)
	}

	plan := Tier3LendPlan{
		Slots:      make([]int, 0, len(chosen)),
		Repoints:   make([]PointerTableRepoint, 0, len(chosen)),
		LentBytes:  int64(len(chosen)) * p.cfg.SlotBytes,
		Contiguous: isContiguousSlots(chosen),
	}
	for _, s := range chosen {
		plan.Slots = append(plan.Slots, s.SlotID)
		plan.Repoints = append(plan.Repoints, PointerTableRepoint{
			ExpertID:     s.ExpertID,
			SlotID:       s.SlotID,
			OldAddr:      s.VRAMAddr,
			NewAddr:      s.PinnedHostAddr,
			ToPinnedHost: true,
		})
	}
	if plan.LentBytes < neededBytes {
		plan.ShortfallBytes = neededBytes - plan.LentBytes
	}
	return plan
}

func (p *Tier3LendPolicy) isEligibleLocked(s Tier3LendSlot) bool {
	if s.State != SlotStateResident {
		return false
	}
	if s.Locked {
		return false
	}
	if !s.HasPinnedHostCopy || s.PinnedHostAddr == 0 {
		return false
	}
	return true
}

func (p *Tier3LendPolicy) selectColdestLocked(budget int) []Tier3LendSlot {
	eligible := make([]Tier3LendSlot, 0, len(p.slots))
	for _, s := range p.slots {
		if p.isEligibleLocked(s) {
			eligible = append(eligible, s)
		}
	}
	sort.Slice(eligible, func(i, j int) bool {
		if eligible[i].LastUsedStep != eligible[j].LastUsedStep {
			return eligible[i].LastUsedStep < eligible[j].LastUsedStep
		}
		if eligible[i].AccessCount != eligible[j].AccessCount {
			return eligible[i].AccessCount < eligible[j].AccessCount
		}
		return eligible[i].SlotID < eligible[j].SlotID
	})
	if len(eligible) > budget {
		eligible = eligible[:budget]
	}
	return eligible
}

func (p *Tier3LendPolicy) selectContiguousLocked(budget int) []Tier3LendSlot {
	// Collect maximal contiguous runs of eligible slots (by consecutive SlotID).
	type run struct {
		start  int // index in p.slots
		length int
	}
	var runs []run
	i := 0
	for i < len(p.slots) {
		if !p.isEligibleLocked(p.slots[i]) {
			i++
			continue
		}
		j := i + 1
		for j < len(p.slots) &&
			p.isEligibleLocked(p.slots[j]) &&
			p.slots[j].SlotID == p.slots[j-1].SlotID+1 {
			j++
		}
		runs = append(runs, run{start: i, length: j - i})
		i = j
	}
	if len(runs) == 0 {
		return nil
	}

	// Determine the largest achievable contiguous window size up to budget.
	bestLen := 0
	for _, r := range runs {
		l := r.length
		if l > budget {
			l = budget
		}
		if l > bestLen {
			bestLen = l
		}
	}
	if bestLen == 0 {
		return nil
	}

	// Among all contiguous windows of length bestLen, pick the coldest one.
	bestStart := -1
	var bestStepSum uint64
	var bestAccessSum uint64
	for _, r := range runs {
		if r.length < bestLen {
			continue
		}
		for off := 0; off <= r.length-bestLen; off++ {
			idx := r.start + off
			var stepSum, accessSum uint64
			for k := 0; k < bestLen; k++ {
				stepSum += p.slots[idx+k].LastUsedStep
				accessSum += p.slots[idx+k].AccessCount
			}
			if bestStart == -1 ||
				stepSum < bestStepSum ||
				(stepSum == bestStepSum && accessSum < bestAccessSum) ||
				(stepSum == bestStepSum && accessSum == bestAccessSum && p.slots[idx].SlotID < p.slots[bestStart].SlotID) {
				bestStart = idx
				bestStepSum = stepSum
				bestAccessSum = accessSum
			}
		}
	}

	out := make([]Tier3LendSlot, bestLen)
	copy(out, p.slots[bestStart:bestStart+bestLen])
	return out
}

func isContiguousSlots(slots []Tier3LendSlot) bool {
	if len(slots) <= 1 {
		return true
	}
	for i := 1; i < len(slots); i++ {
		if slots[i].SlotID != slots[i-1].SlotID+1 {
			return false
		}
	}
	return true
}

// CommitLend applies a previously computed Tier3LendPlan, transitioning selected
// slots to SlotStateLent and repointing their pointer-table entries to pinned host RAM.
func (p *Tier3LendPolicy) CommitLend(plan Tier3LendPlan) error {
	if len(plan.Slots) == 0 {
		return nil
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	// Validate all slots first so commit is atomic.
	for _, slotID := range plan.Slots {
		idx, ok := p.slotByID[slotID]
		if !ok {
			return fmt.Errorf("expert_tier3_lend_policy: commit lend unknown SlotID %d", slotID)
		}
		s := p.slots[idx]
		if s.State != SlotStateResident {
			return fmt.Errorf("expert_tier3_lend_policy: slot %d is %s, expected resident", slotID, s.State)
		}
		if s.Locked {
			p.stats.SkippedLocked++
			return fmt.Errorf("expert_tier3_lend_policy: slot %d is locked", slotID)
		}
		if !s.HasPinnedHostCopy || s.PinnedHostAddr == 0 {
			p.stats.SkippedNoPinnedHostCopy++
			return fmt.Errorf("expert_tier3_lend_policy: slot %d has no pinned host copy", slotID)
		}
	}

	for _, slotID := range plan.Slots {
		idx := p.slotByID[slotID]
		p.slots[idx].State = SlotStateLent
		p.ptrTable[p.slots[idx].ExpertID] = p.slots[idx].PinnedHostAddr
	}

	p.stats.LendOps++
	p.stats.SlotsLentTotal += int64(len(plan.Slots))
	p.stats.BytesLentCurrent += int64(len(plan.Slots)) * p.cfg.SlotBytes
	if p.stats.BytesLentCurrent > p.stats.PeakBytesLent {
		p.stats.PeakBytesLent = p.stats.BytesLentCurrent
	}
	return nil
}

// Lend plans and commits a lend for neededBytes in a single atomic operation.
func (p *Tier3LendPolicy) Lend(neededBytes int64) (Tier3LendPlan, error) {
	if neededBytes < 0 {
		return Tier3LendPlan{}, fmt.Errorf("expert_tier3_lend_policy: neededBytes must be >= 0, got %d", neededBytes)
	}
	if neededBytes == 0 {
		return Tier3LendPlan{Contiguous: true}, nil
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	plan := p.planLendLocked(neededBytes)
	if len(plan.Slots) == 0 {
		return plan, nil
	}
	for _, slotID := range plan.Slots {
		idx := p.slotByID[slotID]
		p.slots[idx].State = SlotStateLent
		p.ptrTable[p.slots[idx].ExpertID] = p.slots[idx].PinnedHostAddr
	}
	p.stats.LendOps++
	p.stats.SlotsLentTotal += int64(len(plan.Slots))
	p.stats.BytesLentCurrent += plan.LentBytes
	if p.stats.BytesLentCurrent > p.stats.PeakBytesLent {
		p.stats.PeakBytesLent = p.stats.BytesLentCurrent
	}
	return plan, nil
}

// PlanReclaim computes a deterministic reclaim plan for up to maxSlots lent slots.
// If maxSlots <= 0, all currently lent slots are selected. Hottest experts
// (highest AccessCount, then highest LastUsedStep, then lowest SlotID) are
// reclaimed first so high-value experts return to VRAM earliest.
func (p *Tier3LendPolicy) PlanReclaim(maxSlots int) Tier3ReclaimPlan {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.planReclaimLocked(maxSlots)
}

func (p *Tier3LendPolicy) planReclaimLocked(maxSlots int) Tier3ReclaimPlan {
	lent := make([]Tier3LendSlot, 0, len(p.slots))
	for _, s := range p.slots {
		if s.State == SlotStateLent {
			lent = append(lent, s)
		}
	}
	if len(lent) == 0 {
		return Tier3ReclaimPlan{}
	}

	sort.Slice(lent, func(i, j int) bool {
		if lent[i].AccessCount != lent[j].AccessCount {
			return lent[i].AccessCount > lent[j].AccessCount
		}
		if lent[i].LastUsedStep != lent[j].LastUsedStep {
			return lent[i].LastUsedStep > lent[j].LastUsedStep
		}
		return lent[i].SlotID < lent[j].SlotID
	})

	if maxSlots > 0 && len(lent) > maxSlots {
		lent = lent[:maxSlots]
	}

	plan := Tier3ReclaimPlan{
		Slots:          make([]int, 0, len(lent)),
		Repoints:       make([]PointerTableRepoint, 0, len(lent)),
		ReclaimedBytes: int64(len(lent)) * p.cfg.SlotBytes,
	}
	for _, s := range lent {
		plan.Slots = append(plan.Slots, s.SlotID)
		plan.Repoints = append(plan.Repoints, PointerTableRepoint{
			ExpertID:     s.ExpertID,
			SlotID:       s.SlotID,
			OldAddr:      s.PinnedHostAddr,
			NewAddr:      s.VRAMAddr,
			ToPinnedHost: false,
		})
	}
	return plan
}

// CommitReclaim applies a previously computed Tier3ReclaimPlan, transitioning
// slots back to SlotStateResident and repointing their pointer-table entries to VRAM.
func (p *Tier3LendPolicy) CommitReclaim(plan Tier3ReclaimPlan) error {
	if len(plan.Slots) == 0 {
		return nil
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	for _, slotID := range plan.Slots {
		idx, ok := p.slotByID[slotID]
		if !ok {
			return fmt.Errorf("expert_tier3_lend_policy: commit reclaim unknown SlotID %d", slotID)
		}
		if p.slots[idx].State != SlotStateLent {
			return fmt.Errorf("expert_tier3_lend_policy: slot %d is %s, expected lent", slotID, p.slots[idx].State)
		}
	}

	for _, slotID := range plan.Slots {
		idx := p.slotByID[slotID]
		p.slots[idx].State = SlotStateResident
		p.ptrTable[p.slots[idx].ExpertID] = p.slots[idx].VRAMAddr
	}

	p.stats.ReclaimOps++
	p.stats.SlotsReclaimedTotal += int64(len(plan.Slots))
	p.stats.BytesLentCurrent -= int64(len(plan.Slots)) * p.cfg.SlotBytes
	if p.stats.BytesLentCurrent < 0 {
		p.stats.BytesLentCurrent = 0
	}
	return nil
}

// Reclaim plans and commits reclamation of up to maxSlots lent slots (or all
// lent slots when maxSlots <= 0) in a single atomic operation.
func (p *Tier3LendPolicy) Reclaim(maxSlots int) (Tier3ReclaimPlan, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	plan := p.planReclaimLocked(maxSlots)
	if len(plan.Slots) == 0 {
		return plan, nil
	}
	for _, slotID := range plan.Slots {
		idx := p.slotByID[slotID]
		p.slots[idx].State = SlotStateResident
		p.ptrTable[p.slots[idx].ExpertID] = p.slots[idx].VRAMAddr
	}
	p.stats.ReclaimOps++
	p.stats.SlotsReclaimedTotal += int64(len(plan.Slots))
	p.stats.BytesLentCurrent -= plan.ReclaimedBytes
	if p.stats.BytesLentCurrent < 0 {
		p.stats.BytesLentCurrent = 0
	}
	return plan, nil
}
