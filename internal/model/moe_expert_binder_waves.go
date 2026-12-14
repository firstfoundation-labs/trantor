package model

import (
	"fmt"

	"firstfoundation.si/trantor/internal/compute"
)

type MoEPrefillWave struct {
	Experts []int32
	Pairs   []int
	IDs     []int32
}

func (b *MoEExpertBinder) PlanPrefillWaves(layer int, hostIDs []int32) ([]MoEPrefillWave, error) {
	return b.planPrefillWaves(layer, hostIDs, false)
}

func (b *MoEExpertBinder) PlanPingPongPrefillWaves(layer int, hostIDs []int32) ([]MoEPrefillWave, error) {
	return b.planPrefillWaves(layer, hostIDs, true)
}

func (b *MoEExpertBinder) planPrefillWaves(layer int, hostIDs []int32, halfPool bool) ([]MoEPrefillWave, error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return nil, fmt.Errorf("moe_expert_binder: binder is closed")
	}
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	if !lb.bound || lb.pool == nil {
		return nil, fmt.Errorf("moe_expert_binder: layer %d is not bound", layer)
	}

	slots := lb.pool.ExpertLimit()
	if slots <= 0 {
		return nil, fmt.Errorf("moe_expert_binder: layer %d has invalid slot limit %d", layer, slots)
	}
	waves, _ := PlanMoEPrefillWaves(lb.pool.NumExperts(), slots, func(eid int) bool {
		return lb.pool.SlotOf(eid) >= 0
	}, hostIDs, halfPool)
	return waves, nil
}

func PlanMoEPrefillWaves(nexp, slots int, isResident func(int) bool, hostIDs []int32, halfPool bool) ([]MoEPrefillWave, int) {
	if slots <= 0 || len(hostIDs) == 0 || nexp <= 0 {
		return nil, 0
	}
	width := slots
	if halfPool {
		width = max(1, slots/2)
	}
	seen := make(map[int32]struct{}, len(hostIDs))
	var resident, cold []int32
	for _, rawID := range hostIDs {
		eid := int(rawID)
		if eid < 0 || eid >= nexp {
			continue
		}
		if _, ok := seen[rawID]; ok {
			continue
		}
		seen[rawID] = struct{}{}
		if isResident != nil && isResident(eid) {
			resident = append(resident, rawID)
		} else {
			cold = append(cold, rawID)
		}
	}
	ordered := make([]int32, 0, len(resident)+len(cold))
	ordered = append(ordered, resident...)
	ordered = append(ordered, cold...)
	if len(ordered) == 0 {
		return nil, 0
	}
	nwaves := (len(ordered) + width - 1) / width
	waves := make([]MoEPrefillWave, nwaves)
	expToWave := make(map[int32]int, len(ordered))
	for i, eid := range ordered {
		w := i / width
		waves[w].Experts = append(waves[w].Experts, eid)
		expToWave[eid] = w
	}
	for pairIdx, rawID := range hostIDs {
		w, ok := expToWave[rawID]
		if !ok {
			continue
		}
		waves[w].Pairs = append(waves[w].Pairs, pairIdx)
		waves[w].IDs = append(waves[w].IDs, rawID)
	}
	maxWinPairs := 0
	for i := range waves {
		if len(waves[i].Pairs) > maxWinPairs {
			maxWinPairs = len(waves[i].Pairs)
		}
	}
	return waves, maxWinPairs
}

func PinWaveComputeSlots(pins *compute.ExpertSlotPinTable, experts []int32, slotOf func(int) int) ([]int, error) {
	seen := make(map[int]struct{}, len(experts))
	pinnedSlots := make([]int, 0, len(experts))
	for _, rawID := range experts {
		slot := slotOf(int(rawID))
		if slot < 0 {
			continue
		}
		if _, ok := seen[slot]; ok {
			continue
		}
		if _, err := pins.Pin(slot, compute.ExpertStreamCompute); err != nil {
			for _, s := range pinnedSlots {
				_, _ = pins.Unpin(s, compute.ExpertStreamCompute)
			}
			return nil, err
		}
		seen[slot] = struct{}{}
		pinnedSlots = append(pinnedSlots, slot)
	}
	return pinnedSlots, nil
}

func UnpinWaveSlots(pins *compute.ExpertSlotPinTable, slots []int) error {
	for _, s := range slots {
		if _, err := pins.Unpin(s, compute.ExpertStreamCompute); err != nil {
			return err
		}
	}
	return nil
}

type MoEPingPongPool struct {
	numExperts int
	slots      int
	pins       *compute.ExpertSlotPinTable
	slotOf     func(int) int
	isResident func(int) bool
	prepare    func(experts []int32, stream compute.ExpertRefillStream, canEvict func(slot int) bool) (int, error)
}

func NewMoEPingPongPool(
	numExperts, slots int,
	pins *compute.ExpertSlotPinTable,
	slotOf func(int) int,
	isResident func(int) bool,
	prepare func(experts []int32, stream compute.ExpertRefillStream, canEvict func(slot int) bool) (int, error),
) *MoEPingPongPool {
	if pins == nil {
		pins = compute.NewExpertSlotPinTable(slots)
	}
	return &MoEPingPongPool{
		numExperts: numExperts,
		slots:      slots,
		pins:       pins,
		slotOf:     slotOf,
		isResident: isResident,
		prepare:    prepare,
	}
}

func (p *MoEPingPongPool) PlanPingPongPrefillWaves(hostIDs []int32) ([]MoEPrefillWave, int, error) {
	if p == nil || p.slots <= 0 {
		return nil, 0, fmt.Errorf("moe_expert_binder: invalid ping-pong pool")
	}
	waves, maxPairs := PlanMoEPrefillWaves(p.numExperts, p.slots, p.isResident, hostIDs, true)
	return waves, maxPairs, nil
}

func (p *MoEPingPongPool) PreparePrefillWave(wave MoEPrefillWave, stream compute.ExpertRefillStream) ([]int32, int, error) {
	if p == nil {
		return nil, 0, fmt.Errorf("moe_expert_binder: nil ping-pong pool")
	}
	refills, err := p.prepare(wave.Experts, stream, p.pins.CanEvict)
	if err != nil {
		return nil, 0, err
	}
	slotIDs := make([]int32, len(wave.IDs))
	for i, rawID := range wave.IDs {
		slotIDs[i] = int32(p.slotOf(int(rawID)))
	}
	return slotIDs, refills, nil
}

func (p *MoEPingPongPool) PreparePrefillWavePinned(wave MoEPrefillWave, stream compute.ExpertRefillStream) ([]int32, []int, int, error) {
	if p == nil {
		return nil, nil, 0, fmt.Errorf("moe_expert_binder: nil ping-pong pool")
	}
	refills, err := p.prepare(wave.Experts, stream, p.pins.CanEvict)
	if err != nil {
		return nil, nil, 0, err
	}
	pinnedSlots, err := PinWaveComputeSlots(p.pins, wave.Experts, p.slotOf)
	if err != nil {
		return nil, nil, 0, err
	}
	slotIDs := make([]int32, len(wave.IDs))
	for i, rawID := range wave.IDs {
		slotIDs[i] = int32(p.slotOf(int(rawID)))
	}
	return slotIDs, pinnedSlots, refills, nil
}

func (p *MoEPingPongPool) ReleasePrefillWavePins(pinnedSlots []int) error {
	if p == nil || len(pinnedSlots) == 0 {
		return nil
	}
	return UnpinWaveSlots(p.pins, pinnedSlots)
}

func (b *MoEExpertBinder) PreparePrefillWave(layer int, wave MoEPrefillWave, stream compute.ExpertRefillStream) ([]int32, int, error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return nil, 0, fmt.Errorf("moe_expert_binder: binder is closed")
	}
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, 0, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	refills, err := b.prepareLocked(lb, wave.Experts, stream)
	if err != nil {
		return nil, 0, err
	}
	slotIDs := make([]int32, len(wave.IDs))
	for i, rawID := range wave.IDs {
		slotIDs[i] = int32(lb.pool.SlotOf(int(rawID)))
	}
	return slotIDs, refills, nil
}

func (b *MoEExpertBinder) PreparePrefillWavePinned(layer int, wave MoEPrefillWave, stream compute.ExpertRefillStream) (slotIDs []int32, pinnedSlots []int, refills int, err error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return nil, nil, 0, fmt.Errorf("moe_expert_binder: binder is closed")
	}
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, nil, 0, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	refills, err = b.prepareLocked(lb, wave.Experts, stream)
	if err != nil {
		return nil, nil, 0, err
	}

	pinnedSlots, err = PinWaveComputeSlots(lb.pins, wave.Experts, lb.pool.SlotOf)
	if err != nil {
		return nil, nil, 0, err
	}

	slotIDs = make([]int32, len(wave.IDs))
	for i, rawID := range wave.IDs {
		slotIDs[i] = int32(lb.pool.SlotOf(int(rawID)))
	}
	return slotIDs, pinnedSlots, refills, nil
}

func (b *MoEExpertBinder) ReleasePrefillWavePins(layer int, pinnedSlots []int) error {
	return b.UnpinLayerSlots(layer, pinnedSlots)
}
