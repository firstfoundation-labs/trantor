package ggufload

import (
	"container/list"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/compute/hostiq"
	"firstfoundation.si/trantor/internal/model"
)

const (
	inkling2ExpertLRUEnv           = "TRANTOR_INKLING2_EXPERT_LRU"
	inkling2ExpertLRUAdmitEnv      = "TRANTOR_INKLING2_EXPERT_LRU_ADMIT"
	inkling2ExpertLRUHeadroom      = "TRANTOR_INKLING2_LRU_RESERVE_BYTES"
	inkling2ExpertLRUFullEnv       = "TRANTOR_INKLING2_LRU_FULL_LAYERS"
	inkling2ExpertLRUDemandHostEnv = "TRANTOR_INKLING2_LRU_DEMAND_HOST"
	inkling2HostIQColdEnv          = "TRANTOR_INKLING2_HOSTIQ_COLD_LANE"
	defaultLRUHeadroomReserve      = int64(6) << 30   // 6 GiB cap reserved for KV cache + CUDA graph
	minLRUHeadroomReserve          = int64(512) << 20 // 512 MiB floor on small GPUs
	defaultLRUFullLayers           = 16
)

type inkling2ExpertLRUMode int

const (
	inkling2ExpertLRUOff inkling2ExpertLRUMode = iota
	inkling2ExpertLRUOn
	inkling2ExpertLRUAuto
)

func inkling2ExpertLRUModeFor(lookup func(string) (string, bool)) inkling2ExpertLRUMode {
	if lookup == nil {
		return inkling2ExpertLRUAuto
	}
	v, ok := lookup(inkling2ExpertLRUEnv)
	if !ok {
		return inkling2ExpertLRUAuto
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", "auto":
		return inkling2ExpertLRUAuto
	case "1", "true", "on":
		return inkling2ExpertLRUOn
	default:
		return inkling2ExpertLRUOff
	}
}

func inkling2ExpertLRUEnabled(lookup func(string) (string, bool)) bool {
	return inkling2ExpertLRUModeFor(lookup) != inkling2ExpertLRUOff
}

// Inkling2ExpertLRUExplicitOn reports whether TRANTOR_INKLING2_EXPERT_LRU is explicitly on; auto does not count.
func Inkling2ExpertLRUExplicitOn() bool {
	return inkling2ExpertLRUModeFor(os.LookupEnv) == inkling2ExpertLRUOn
}

func inkling2LRUDemandHostEnabled(lookup func(string) (string, bool)) bool {
	if lookup == nil {
		return true
	}
	v, ok := lookup(inkling2ExpertLRUDemandHostEnv)
	if !ok {
		return true
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "0", "false", "off", "no":
		return false
	default:
		return true
	}
}

func inkling2LRUDemandHostActive(lookup func(string) (string, bool), admitThreshold, slotsPerLayer, expertsUsed int) bool {
	if !inkling2LRUDemandHostEnabled(lookup) {
		return false
	}
	if admitThreshold != 1 {
		return false
	}
	if expertsUsed > 0 && slotsPerLayer < expertsUsed {
		return false
	}
	return slotsPerLayer >= 1
}

func inkling2ExpertLRUAdmitThreshold(lookup func(string) (string, bool)) int {
	v, ok := lookup(inkling2ExpertLRUAdmitEnv)
	if !ok || strings.TrimSpace(v) == "" {
		return 1
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n < 1 {
		return 1
	}
	return n
}

func inkling2LRUReserveBytesAuto(lookup func(string) (string, bool), freeVRAM, budget int64) int64 {
	if lookup != nil {
		if v, ok := lookup(inkling2ExpertLRUHeadroom); ok && strings.TrimSpace(v) != "" {
			if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil && n >= 0 {
				return n
			}
		}
	}
	ref := freeVRAM
	if ref <= 0 {
		ref = budget
	}
	if ref <= 0 {
		return defaultLRUHeadroomReserve
	}
	r := ref / 4
	if r < minLRUHeadroomReserve {
		r = minLRUHeadroomReserve
	}
	if r > defaultLRUHeadroomReserve {
		r = defaultLRUHeadroomReserve
	}
	if r > ref/2 {
		r = ref / 2
	}
	return r
}

func inkling2LRUFullLayers(lookup func(string) (string, bool), totalLayers int) int {
	n := defaultLRUFullLayers
	if lookup != nil {
		if v, ok := lookup(inkling2ExpertLRUFullEnv); ok && strings.TrimSpace(v) != "" {
			if parsed, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && parsed >= 0 {
				n = parsed
			}
		}
	}
	if n > totalLayers {
		n = totalLayers
	}
	return n
}

// inkling2LRUFullLayersAuto sizes fullLayers dynamically from availVRAM and
// hostUsableRAM (negative when unknown) unless TRANTOR_INKLING2_LRU_FULL_LAYERS is
// explicitly set.
func inkling2LRUFullLayersAuto(lookup func(string) (string, bool), totalLayers, numExperts, expertsUsed int, pairBytes, availVRAM, hostUsableRAM int64) int {
	if lookup != nil {
		if v, ok := lookup(inkling2ExpertLRUFullEnv); ok && strings.TrimSpace(v) != "" {
			if parsed, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && parsed >= 0 {
				if parsed > totalLayers {
					return totalLayers
				}
				return parsed
			}
		}
	}
	if totalLayers <= 0 || numExperts <= 0 || pairBytes <= 0 || availVRAM <= 0 {
		return 0
	}
	fullLayerBytes := int64(numExperts) * pairBytes

	minFull := 0
	if hostUsableRAM >= 0 {
		maxLRULayers := int(hostUsableRAM / fullLayerBytes)
		if maxLRULayers < totalLayers {
			minFull = totalLayers - maxLRULayers
		}
	}

	targetSlots := numExperts / 4
	if expertsUsed*2 > targetSlots {
		targetSlots = expertsUsed * 2
	}
	if targetSlots < 1 {
		targetSlots = 1
	}
	if targetSlots > numExperts {
		targetSlots = numExperts
	}

	for _, wantSlots := range []int{targetSlots, 1} {
		for f := totalLayers; f >= minFull; f-- {
			lruLayers := totalLayers - f
			rem := availVRAM - int64(f)*fullLayerBytes
			if rem < 0 {
				continue
			}
			if lruLayers == 0 {
				return f
			}
			if rem/int64(lruLayers)/pairBytes >= int64(wantSlots) {
				return f
			}
		}
	}
	return minFull
}

// ink2ExpertLRU manages a fixed-capacity per-layer LRU slot pool in VRAM.
// Slots 0..cap-1 live in a contiguous VRAM tensor; uncached experts fall back
// to their pinned mapped-host pointer so CUDA graph replay never breaks.
type ink2ExpertLRU struct {
	numExperts     int
	expertLimit    int
	admitThreshold int
	order          *list.List
	nodes          []*list.Element
	expertIdx      []int // expert id -> VRAM slot [0..expertLimit-1], or -1 if uncached
	slotOwner      []int // VRAM slot -> expert id
	missSeen       []int
	freeSlots      []int
	lent           []bool
	lentCount      int
	pins           *compute.ExpertSlotPinTable
	activeGen      int
	activeMark     []int

	hits    atomic.Int64
	misses  atomic.Int64
	refills atomic.Int64
}

func newInk2ExpertLRU(numExperts, expertLimit int) *ink2ExpertLRU {
	return newInk2ExpertLRUWithAdmit(numExperts, expertLimit, 1)
}

func newInk2ExpertLRUBase(numExperts, expertLimit, admitThreshold int) *ink2ExpertLRU {
	if expertLimit > numExperts {
		expertLimit = numExperts
	}
	if expertLimit < 0 {
		expertLimit = 0
	}
	if admitThreshold < 1 {
		admitThreshold = 1
	}
	l := &ink2ExpertLRU{
		numExperts:     numExperts,
		expertLimit:    expertLimit,
		admitThreshold: admitThreshold,
		order:          list.New(),
		nodes:          make([]*list.Element, numExperts),
		expertIdx:      make([]int, numExperts),
		slotOwner:      make([]int, expertLimit),
		missSeen:       make([]int, numExperts),
		lent:           make([]bool, expertLimit),
		activeMark:     make([]int, numExperts),
	}
	for i := range l.expertIdx {
		l.expertIdx[i] = -1
	}
	for s := range l.slotOwner {
		l.slotOwner[s] = -1
	}
	return l
}

func newInk2ExpertLRUWithAdmit(numExperts, expertLimit, admitThreshold int) *ink2ExpertLRU {
	l := newInk2ExpertLRUBase(numExperts, expertLimit, admitThreshold)
	for s := 0; s < l.expertLimit; s++ {
		l.expertIdx[s] = s
		l.slotOwner[s] = s
		l.nodes[s] = l.order.PushFront(s)
	}
	return l
}

func newInk2ExpertLRULazy(numExperts, expertLimit, admitThreshold int) *ink2ExpertLRU {
	l := newInk2ExpertLRUBase(numExperts, expertLimit, admitThreshold)
	if l.expertLimit > 0 {
		l.freeSlots = make([]int, l.expertLimit)
		for s := 0; s < l.expertLimit; s++ {
			l.freeSlots[s] = l.expertLimit - 1 - s
		}
	}
	return l
}

// access records a batch of routed expert IDs for one token and returns the
// (expertID, vramSlot, evictedExpertID) refills needed for misses.
type ink2SlotRefill struct {
	expertID int
	slot     int
	evicted  int
}

func (l *ink2ExpertLRU) access(ids []int32) []ink2SlotRefill {
	if l == nil || l.expertLimit <= 0 {
		return nil
	}
	l.activeGen++
	gen := l.activeGen
	for _, rawID := range ids {
		eid := int(rawID)
		if eid < 0 || eid >= l.numExperts {
			continue
		}
		l.activeMark[eid] = gen
		if l.expertIdx[eid] >= 0 {
			l.hits.Add(1)
			l.order.MoveToFront(l.nodes[eid])
		}
	}
	var refills []ink2SlotRefill
	for _, rawID := range ids {
		eid := int(rawID)
		if eid < 0 || eid >= l.numExperts || l.expertIdx[eid] >= 0 {
			continue
		}
		l.misses.Add(1)
		l.missSeen[eid]++
		if l.missSeen[eid] < l.admitThreshold {
			continue
		}
		l.missSeen[eid] = 0
		if len(l.freeSlots) == 0 {
			back := l.order.Back()
			if back == nil || l.activeMark[back.Value.(int)] == gen {
				continue
			}
		}
		refills = append(refills, l.admit(eid))
	}
	return refills
}

func (l *ink2ExpertLRU) admit(eid int) ink2SlotRefill {
	var slot int
	victim := -1
	if n := len(l.freeSlots); n > 0 {
		slot = l.freeSlots[n-1]
		l.freeSlots = l.freeSlots[:n-1]
	} else {
		back := l.order.Back()
		if back == nil {
			return ink2SlotRefill{expertID: eid, slot: -1, evicted: -1}
		}
		victim = back.Value.(int)
		slot = l.expertIdx[victim]
		l.order.Remove(back)
		l.nodes[victim] = nil
		l.expertIdx[victim] = -1
	}
	l.expertIdx[eid] = slot
	l.slotOwner[slot] = eid
	l.nodes[eid] = l.order.PushFront(eid)
	l.refills.Add(1)
	return ink2SlotRefill{
		expertID: eid,
		slot:     slot,
		evicted:  victim,
	}
}

func (l *ink2ExpertLRU) stats() (hits, misses, refills int64) {
	if l == nil {
		return 0, 0, 0
	}
	return l.hits.Load(), l.misses.Load(), l.refills.Load()
}

type ink2LayerLRUPool struct {
	be     compute.Backend
	lru    *ink2ExpertLRU
	ptrDev compute.Inkling2ExpertPtrDevice
	gateUp *ink2ExpertBufStack
	down   *ink2ExpertBufStack
}

type ink2ExpertBufStack struct {
	devPtrs     unsafe.Pointer
	hostPtrs    []unsafe.Pointer
	mappedBase  unsafe.Pointer
	hostRaw     []byte
	demandHost  bool
	vramBase    unsafe.Pointer
	vramStack   compute.Tensor
	expertBytes int
	roomCapable bool
	dtype       compute.Dtype
	numExperts  int
	rows        int
	cols        int
	hostScale   []float32
}

func (l *ink2ExpertLRU) borrowContiguousRun(needSlots int, allowEvict bool, canStart, isPinned func(int) bool) (int, []int, bool) {
	if l == nil || needSlots <= 0 || needSlots > l.expertLimit {
		return 0, nil, false
	}
	freeSet := make([]bool, l.expertLimit)
	for _, s := range l.freeSlots {
		if s >= 0 && s < l.expertLimit {
			freeSet[s] = true
		}
	}
	rank := make([]int, l.numExperts)
	if allowEvict {
		r := 1
		for el := l.order.Back(); el != nil; el = el.Prev() {
			eid := el.Value.(int)
			if eid >= 0 && eid < len(rank) {
				rank[eid] = r
				r++
			}
		}
	}
	bestStart := -1
	bestScore := -1
	for start := 0; start <= l.expertLimit-needSlots; start++ {
		if canStart != nil && !canStart(start) {
			continue
		}
		valid := true
		evictCnt := 0
		recencySum := 0
		for s := start; s < start+needSlots; s++ {
			if (s < len(l.lent) && l.lent[s]) || (isPinned != nil && isPinned(s)) {
				valid = false
				break
			}
			if !freeSet[s] {
				if !allowEvict {
					valid = false
					break
				}
				evictCnt++
				if owner := l.slotOwner[s]; owner >= 0 && owner < len(rank) {
					recencySum += rank[owner]
				}
			}
		}
		if !valid {
			continue
		}
		if !allowEvict {
			bestStart = start
			break
		}
		score := evictCnt*100000 + recencySum
		if bestStart < 0 || score < bestScore {
			bestStart = start
			bestScore = score
		}
	}
	if bestStart < 0 {
		return 0, nil, false
	}
	var evicted []int
	for s := bestStart; s < bestStart+needSlots; s++ {
		if victim := l.slotOwner[s]; victim >= 0 {
			if el := l.nodes[victim]; el != nil {
				l.order.Remove(el)
				l.nodes[victim] = nil
			}
			l.expertIdx[victim] = -1
			l.slotOwner[s] = -1
			evicted = append(evicted, victim)
		}
		l.lent[s] = true
	}
	l.lentCount += needSlots
	kept := l.freeSlots[:0]
	for _, fs := range l.freeSlots {
		if fs < bestStart || fs >= bestStart+needSlots {
			kept = append(kept, fs)
		}
	}
	l.freeSlots = kept
	return bestStart, evicted, true
}

func (l *ink2ExpertLRU) reclaimLentRange(startSlot, count int) {
	if l == nil || count <= 0 {
		return
	}
	end := startSlot + count
	if startSlot < 0 {
		startSlot = 0
	}
	if end > len(l.lent) {
		end = len(l.lent)
	}
	for s := startSlot; s < end; s++ {
		if l.lent[s] {
			l.lent[s] = false
			if l.lentCount > 0 {
				l.lentCount--
			}
			l.freeSlots = append(l.freeSlots, s)
		}
	}
}

func (l *ink2ExpertLRU) reclaimAllLent() {
	if l == nil || l.lentCount == 0 {
		return
	}
	l.reclaimLentRange(0, len(l.lent))
}

func (p *ink2LayerLRUPool) clearEvictedPtrs(evicted []int) error {
	if p == nil || len(evicted) == 0 || p.ptrDev == nil {
		return nil
	}
	for _, st := range []*ink2ExpertBufStack{p.gateUp, p.down} {
		if st == nil {
			continue
		}
		for _, victim := range evicted {
			if victim >= 0 && victim < len(st.hostPtrs) {
				st.hostPtrs[victim] = st.uncachedPtr(victim)
			}
		}
		if err := p.ptrDev.Ink2PtrTableWrite(st.devPtrs, st.hostPtrs); err != nil {
			return err
		}
	}
	return nil
}

func (l *ink2ExpertLRU) ensurePins() *compute.ExpertSlotPinTable {
	if l == nil {
		return nil
	}
	if l.pins == nil {
		l.pins = compute.NewExpertSlotPinTable(l.expertLimit)
	}
	return l.pins
}

func (l *ink2ExpertLRU) accessBatchGuarded(ids []int32, forceAdmit bool, canEvict func(slot int) bool) ([]ink2SlotRefill, error) {
	if l == nil || l.expertLimit <= 0 {
		return nil, fmt.Errorf("inkling2: LRU pool is uninitialized or has 0 slots")
	}
	valid := filterValidUniqueExpertIDs(ids, l.numExperts)
	if len(valid) == 0 {
		return nil, nil
	}
	if len(valid) > l.expertLimit {
		return nil, fmt.Errorf("inkling2: slotsPerLayer=%d < unique routed experts=%d", l.expertLimit, len(valid))
	}
	active := make([]bool, l.numExperts)
	for _, rawID := range valid {
		active[int(rawID)] = true
	}
	var misses []int
	for _, rawID := range valid {
		eid := int(rawID)
		if l.expertIdx[eid] < 0 {
			misses = append(misses, eid)
		}
	}
	needAdmit := 0
	for _, eid := range misses {
		if forceAdmit || l.missSeen[eid]+1 >= l.admitThreshold {
			needAdmit++
		}
	}
	availSlots := len(l.freeSlots)
	var victimOrder []*list.Element
	for el := l.order.Back(); el != nil && availSlots+len(victimOrder) < needAdmit; el = el.Prev() {
		v := el.Value.(int)
		if active[v] {
			continue
		}
		slot := l.expertIdx[v]
		if slot < 0 || (slot < len(l.lent) && l.lent[slot]) || (canEvict != nil && !canEvict(slot)) {
			continue
		}
		victimOrder = append(victimOrder, el)
	}
	if availSlots+len(victimOrder) < needAdmit {
		return nil, fmt.Errorf("inkling2: LRU slots pinned or lent: %w", compute.ErrSlotPinnedInFlight)
	}

	for _, rawID := range valid {
		eid := int(rawID)
		if l.expertIdx[eid] >= 0 {
			l.hits.Add(1)
			l.order.MoveToFront(l.nodes[eid])
		}
	}
	var refills []ink2SlotRefill
	vIdx := 0
	for _, eid := range misses {
		l.misses.Add(1)
		l.missSeen[eid]++
		if !forceAdmit && l.missSeen[eid] < l.admitThreshold {
			continue
		}
		l.missSeen[eid] = 0
		var slot int
		victim := -1
		if n := len(l.freeSlots); n > 0 {
			slot = l.freeSlots[n-1]
			l.freeSlots = l.freeSlots[:n-1]
		} else {
			el := victimOrder[vIdx]
			vIdx++
			victim = el.Value.(int)
			slot = l.expertIdx[victim]
			l.order.Remove(el)
			l.nodes[victim] = nil
			l.expertIdx[victim] = -1
		}
		l.expertIdx[eid] = slot
		l.slotOwner[slot] = eid
		l.nodes[eid] = l.order.PushFront(eid)
		l.refills.Add(1)
		refills = append(refills, ink2SlotRefill{
			expertID: eid,
			slot:     slot,
			evicted:  victim,
		})
	}
	return refills, nil
}

func (p *ink2LayerLRUPool) pingPongScheduler() *model.MoEPingPongPool {
	if p == nil || p.lru == nil || p.lru.expertLimit <= 0 {
		return nil
	}
	pins := p.lru.ensurePins()
	return model.NewMoEPingPongPool(
		p.lru.numExperts,
		p.lru.expertLimit,
		pins,
		func(eid int) int {
			if eid < 0 || eid >= len(p.lru.expertIdx) {
				return -1
			}
			return p.lru.expertIdx[eid]
		},
		func(eid int) bool {
			return eid >= 0 && eid < len(p.lru.expertIdx) && p.lru.expertIdx[eid] >= 0
		},
		func(experts []int32, stream compute.ExpertRefillStream, canEvict func(slot int) bool) (int, error) {
			refills, err := p.lru.accessBatchGuarded(experts, true, canEvict)
			if err != nil {
				return 0, err
			}
			if err := p.applyRefills(refills); err != nil {
				return 0, err
			}
			return len(refills), nil
		},
	)
}

var hostiqColdLaneCapFn = hostiq.HaveAVX512VNNI

func hostIQColdLaneEnabled(lookup func(string) (string, bool)) bool {
	if lookup != nil {
		if v, ok := lookup(inkling2HostIQColdEnv); ok {
			switch strings.ToLower(strings.TrimSpace(v)) {
			case "0", "false", "off", "no":
				return false
			case "1", "true", "on", "yes":
				return true
			}
		}
	}
	return hostiqColdLaneCapFn()
}

func hostIQFormatFor(dt compute.Dtype) (hostiq.Format, bool) {
	switch dt {
	case compute.IQ2_XXS:
		return hostiq.IQ2XXS, true
	case compute.IQ2_XS:
		return hostiq.IQ2XS, true
	case compute.IQ1_M:
		return hostiq.IQ1M, true
	default:
		return 0, false
	}
}

func (st *ink2ExpertBufStack) hostIQFormat() (hostiq.Format, bool) {
	if st == nil || st.expertBytes <= 0 || st.cols <= 0 || st.rows <= 0 || st.numExperts <= 0 {
		return 0, false
	}
	if st.cols%hostiq.BlockWeights != 0 {
		return 0, false
	}
	f, ok := hostIQFormatFor(st.dtype)
	if !ok {
		return 0, false
	}
	wantExpertBytes := st.rows * (st.cols / hostiq.BlockWeights) * f.BlockBytes()
	if st.expertBytes != wantExpertBytes || len(st.hostRaw) != st.numExperts*st.expertBytes {
		return 0, false
	}
	return f, true
}

func (p *ink2LayerLRUPool) canHostIQColdLane(lookup func(string) (string, bool)) bool {
	if p == nil || p.lru == nil || p.gateUp == nil || p.down == nil {
		return false
	}
	if !hostIQColdLaneEnabled(lookup) {
		return false
	}
	if _, ok := p.gateUp.hostIQFormat(); !ok {
		return false
	}
	if _, ok := p.down.hostIQFormat(); !ok {
		return false
	}
	return true
}

func (p *ink2LayerLRUPool) splitResidentHits(ids []int32) (hitIDs []int32, hitPos []int, missIDs []int32, missPos []int) {
	if p == nil || p.lru == nil {
		return nil, nil, nil, nil
	}
	for idx, rawID := range ids {
		eid := int(rawID)
		if eid >= 0 && eid < len(p.lru.expertIdx) && p.lru.expertIdx[eid] >= 0 {
			p.lru.hits.Add(1)
			if p.lru.nodes[eid] != nil {
				p.lru.order.MoveToFront(p.lru.nodes[eid])
			}
			hitIDs = append(hitIDs, rawID)
			hitPos = append(hitPos, idx)
			continue
		}
		p.lru.misses.Add(1)
		if eid >= 0 && eid < len(p.lru.missSeen) {
			p.lru.missSeen[eid]++
		}
		missIDs = append(missIDs, rawID)
		missPos = append(missPos, idx)
	}
	return hitIDs, hitPos, missIDs, missPos
}

func (p *ink2LayerLRUPool) evalHostIQColdExperts(
	x, guScale, dnScale []float32,
	missIDs []int32,
	width, padK, hidden int,
	beta, linearBeta float64,
) ([]float32, error) {
	guFmt, ok := p.gateUp.hostIQFormat()
	if !ok {
		return nil, fmt.Errorf("inkling2 hostiq cold lane: unsupported gate_up dtype %v (refusing precision widening)", p.gateUp.dtype)
	}
	dnFmt, ok := p.down.hostIQFormat()
	if !ok {
		return nil, fmt.Errorf("inkling2 hostiq cold lane: unsupported down dtype %v (refusing precision widening)", p.down.dtype)
	}
	mCount := len(missIDs)
	if mCount == 0 {
		return nil, nil
	}
	if len(x) < p.gateUp.cols {
		return nil, fmt.Errorf("inkling2 hostiq cold lane: x len=%d < cols=%d", len(x), p.gateUp.cols)
	}
	guMats := make([]hostiq.Matrix, mCount)
	dnMats := make([]hostiq.Matrix, mCount)
	localIDs := make([]int32, mCount)
	for i, rawID := range missIDs {
		eid := int(rawID)
		if eid < 0 || eid >= p.gateUp.numExperts || eid >= p.down.numExperts {
			return nil, fmt.Errorf("inkling2 hostiq cold lane: expert id %d out of range", eid)
		}
		guOff := eid * p.gateUp.expertBytes
		guMats[i] = hostiq.Matrix{
			Format: guFmt,
			Rows:   p.gateUp.rows,
			Cols:   p.gateUp.cols,
			Raw:    p.gateUp.hostRaw[guOff : guOff+p.gateUp.expertBytes],
		}
		dnOff := eid * p.down.expertBytes
		dnMats[i] = hostiq.Matrix{
			Format: dnFmt,
			Rows:   p.down.rows,
			Cols:   p.down.cols,
			Raw:    p.down.hostRaw[dnOff : dnOff+p.down.expertBytes],
		}
		localIDs[i] = int32(i)
	}

	guOut := make([]float32, mCount*p.gateUp.rows)
	if err := hostiq.MulMatID(nil, hostiq.ModeQ8K, guMats, localIDs, x[:p.gateUp.cols], 1, mCount, guOut); err != nil {
		return nil, err
	}

	actBuf := make([]float32, mCount*p.down.cols)
	guRowStride := p.gateUp.rows
	for i, rawID := range missIDs {
		eid := int(rawID)
		guRow := guOut[i*guRowStride : (i+1)*guRowStride]
		if guScale != nil && eid < len(guScale) {
			sc := guScale[eid]
			for j := range guRow {
				guRow[j] *= sc
			}
		}
		actRow := actBuf[i*p.down.cols : i*p.down.cols+width]
		for j := 0; j < width; j++ {
			g, u := float64(guRow[j]), float64(guRow[width+j])
			a := beta * math.Tanh(g/beta) * (1 / (1 + math.Exp(-g)))
			if linearBeta > 0 {
				u = linearBeta * math.Tanh(u/linearBeta)
			}
			actRow[j] = float32(a * u)
		}
	}

	dnOut := make([]float32, mCount*p.down.rows)
	if err := hostiq.MulMatID(nil, hostiq.ModeQ8K, dnMats, localIDs, actBuf, mCount, 1, dnOut); err != nil {
		return nil, err
	}
	if dnScale != nil {
		for i, rawID := range missIDs {
			eid := int(rawID)
			if eid < len(dnScale) {
				sc := dnScale[eid]
				row := dnOut[i*p.down.rows : (i+1)*p.down.rows]
				for j := range row {
					row[j] *= sc
				}
			}
		}
	}
	if p.down.rows == hidden {
		return dnOut, nil
	}
	trimmed := make([]float32, mCount*hidden)
	for i := 0; i < mCount; i++ {
		copy(trimmed[i*hidden:(i+1)*hidden], dnOut[i*p.down.rows:i*p.down.rows+hidden])
	}
	return trimmed, nil
}

func (p *ink2ExpertBufStack) mappedPtr(eid int) unsafe.Pointer {
	return unsafe.Add(p.mappedBase, eid*p.expertBytes)
}

func (p *ink2ExpertBufStack) uncachedPtr(eid int) unsafe.Pointer {
	if p.demandHost {
		return nil
	}
	return p.mappedPtr(eid)
}

func (p *ink2ExpertBufStack) vramPtr(slot int) unsafe.Pointer {
	return unsafe.Add(p.vramBase, slot*p.expertBytes)
}

func (p *ink2LayerLRUPool) apply(ids []int32) error {
	return p.applyRefills(p.lru.access(ids))
}

type inkling2LRULayout struct {
	fullLayers     int
	lruLayers      int
	fullLayerBytes int64
	fullTotalBytes int64
	lruAvailVRAM   int64
	slotsPerLayer  int
}

func inkling2PlanLRULayout(lookup func(string) (string, bool), layers, numExperts, expertsUsed int, pairBytes, availVRAM, hostUsableRAM int64) inkling2LRULayout {
	fullLayers := inkling2LRUFullLayersAuto(lookup, layers, numExperts, expertsUsed, pairBytes, availVRAM, hostUsableRAM)
	lruLayers := layers - fullLayers
	fullLayerBytes := int64(numExperts) * pairBytes
	fullTotalBytes := int64(fullLayers) * fullLayerBytes
	lruAvailVRAM := availVRAM - fullTotalBytes
	slotsPerLayer := 0
	if lruLayers > 0 && lruAvailVRAM > 0 {
		slotsPerLayer = int((lruAvailVRAM / int64(lruLayers)) / pairBytes)
		if slotsPerLayer > numExperts {
			slotsPerLayer = numExperts
		}
	}
	return inkling2LRULayout{
		fullLayers:     fullLayers,
		lruLayers:      lruLayers,
		fullLayerBytes: fullLayerBytes,
		fullTotalBytes: fullTotalBytes,
		lruAvailVRAM:   lruAvailVRAM,
		slotsPerLayer:  slotsPerLayer,
	}
}

func inkling2HostUsableRAM() int64 {
	if inkling2HostMemoryProbe == nil {
		return -1
	}
	total, avail, known := inkling2HostMemoryProbe()
	if !known || avail < 0 || avail == compute.FreeUnknown {
		return -1
	}
	return max(0, avail-inkling2RAMHeadroom(total))
}

// bindExpertLRUPool sets up a per-layer VRAM LRU expert slot pool across
// all MoE layers when TRANTOR_INKLING2_EXPERT_LRU is 1/true/on, or auto (default
// when unset/empty) when mapped-host experts are needed and the backend supports
// MappedHostWeightUploader + Inkling2ExpertPtrDevice.
func (s *inkling2DeviceSet) bindExpertLRUPool(m *Inkling2LoopModel, budget int64) (bool, error) {
	mode := inkling2ExpertLRUModeFor(os.LookupEnv)
	if mode == inkling2ExpertLRUOff {
		return false, nil
	}
	if mode == inkling2ExpertLRUAuto {
		if s.placement.ColdLayers == 0 || BackendSharesHostRAM(s.be) {
			return false, nil
		}
	}
	uploader, okMap := s.be.(compute.MappedHostWeightUploader)
	ptrDev, okPtr := s.be.(compute.Inkling2ExpertPtrDevice)
	if !okPtr || (!okMap && !inkling2LRUDemandHostEnabled(os.LookupEnv)) {
		if mode == inkling2ExpertLRUAuto {
			return false, nil
		}
		return false, fmt.Errorf("inkling2: %s requires mapped-host + expert-ptr backend support", inkling2ExpertLRUEnv)
	}
	layers := len(m.Weights.Layers)
	if layers == 0 {
		return false, nil
	}
	pairBytes, err := s.measureExpertLRUPairBytes(m)
	if err != nil || pairBytes <= 0 {
		return false, err
	}
	_, freeVRAM, vramKnown := compute.DeviceMemoryInfo(s.be)
	if !vramKnown || freeVRAM == compute.FreeUnknown || freeVRAM <= 0 {
		freeVRAM = 0
	}
	reserve := inkling2LRUReserveBytesAuto(os.LookupEnv, freeVRAM, budget)
	hostUsableRAM := inkling2HostUsableRAM()
	numExperts := m.HP.Experts
	if mode == inkling2ExpertLRUAuto {
		availVRAM := budget - s.placement.DenseBytes - reserve
		if availVRAM <= 0 {
			return false, nil
		}
		layout := inkling2PlanLRULayout(os.LookupEnv, layers, numExperts, m.HP.ExpertsUsed, pairBytes, availVRAM, hostUsableRAM)
		if layout.lruAvailVRAM < 0 || (layout.lruLayers > 0 && (layout.lruAvailVRAM == 0 || layout.slotsPerLayer < 1)) {
			return false, nil
		}
		if layout.lruLayers > 0 && hostUsableRAM >= 0 && int64(layout.lruLayers)*layout.fullLayerBytes > hostUsableRAM {
			return false, nil
		}
	}
	denseOnly := make([]bool, layers)
	if err := s.uploadStreamed(m, denseOnly, inkling2UploadReadaheadOn(s.be), 0, nil); err != nil {
		return false, err
	}
	availVRAM := budget - s.placement.DenseBytes - reserve
	if availVRAM <= 0 {
		return false, fmt.Errorf("inkling2: LRU pool has no VRAM after dense (%d) + reserve (%d) within budget (%d)", s.placement.DenseBytes, reserve, budget)
	}
	layout := inkling2PlanLRULayout(os.LookupEnv, layers, numExperts, m.HP.ExpertsUsed, pairBytes, availVRAM, hostUsableRAM)
	if layout.lruAvailVRAM < 0 || (layout.lruLayers > 0 && layout.lruAvailVRAM == 0) {
		return false, fmt.Errorf("inkling2: LRU pool has no VRAM for %d LRU layers after %d full layers (%d B) within %d B", layout.lruLayers, layout.fullLayers, layout.fullTotalBytes, availVRAM)
	}
	if layout.lruLayers > 0 && layout.slotsPerLayer < 1 {
		return false, fmt.Errorf("inkling2: LRU pool slotsPerLayer=%d (<1); reduce %s or %s", layout.slotsPerLayer, inkling2ExpertLRUFullEnv, inkling2ExpertLRUHeadroom)
	}
	admitThreshold := inkling2ExpertLRUAdmitThreshold(os.LookupEnv)
	demandHost := inkling2LRUDemandHostActive(os.LookupEnv, admitThreshold, layout.slotsPerLayer, m.HP.ExpertsUsed)
	if !demandHost && !okMap {
		return false, fmt.Errorf("inkling2: %s requires mapped-host + expert-ptr backend support", inkling2ExpertLRUEnv)
	}
	totalMappedBytes, totalVRAMSlotsBytes, err := s.bindAllExpertLRULayers(m, uploader, ptrDev, layout, numExperts, admitThreshold, okMap, demandHost)
	if err != nil {
		return false, err
	}
	s.placement.ResidentLayers = layers
	s.placement.ResidentBytes = totalVRAMSlotsBytes
	s.placement.ColdLayers = 0
	s.placement.ColdBytes = 0
	s.placement.MappedHostStacks = layout.lruLayers * 2
	s.placement.MappedHostBytes = totalMappedBytes
	s.placement.RAMBytes, s.placement.NVMeBytes = 0, 0
	s.placement.RAMLayers, s.placement.NVMeLayers = 0, 0
	if err := ptrDev.Ink2StreamSync(); err != nil {
		return false, err
	}
	hostKind := "mapped-host"
	if demandHost {
		hostKind = "demand-paged mmap"
	}
	fmt.Fprintf(os.Stderr, "inkling2 expert-lru: %d full VRAM layers + %d LRU layers x %d/%d slots/layer (%.2f GiB VRAM, %.2f GiB %s)\n",
		layout.fullLayers, layout.lruLayers, layout.slotsPerLayer, numExperts, inkling2GiB(totalVRAMSlotsBytes), inkling2GiB(totalMappedBytes), hostKind)
	return true, nil
}

func (s *inkling2DeviceSet) measureExpertLRUPairBytes(m *Inkling2LoopModel) (int64, error) {
	var pairBytes int64
	for _, e := range []model.Inkling2LoopExperts{m.Weights.Layers[0].GateUp, m.Weights.Layers[0].Down} {
		if q, ok := e.(*inkling2QuantExperts); ok {
			_, _, nbytes, err := inkling2MappedExpertSource(s.be, q)
			if err != nil {
				return 0, err
			}
			pairBytes += int64(nbytes / q.experts)
		}
	}
	return pairBytes, nil
}

func (s *inkling2DeviceSet) bindAllExpertLRULayers(
	m *Inkling2LoopModel,
	uploader compute.MappedHostWeightUploader,
	ptrDev compute.Inkling2ExpertPtrDevice,
	layout inkling2LRULayout,
	numExperts, admitThreshold int,
	okMap, demandHost bool,
) (int64, int64, error) {
	type preparedStack struct {
		il          int
		dst         *model.Inkling2LoopExperts
		pool        *ink2LayerLRUPool
		isGateUp    bool
		q           *inkling2QuantExperts
		source      compute.Tensor
		padK        int
		nbytes      int
		expertBytes int
		byteLen     int64
	}
	var stacks []preparedStack
	var slabItems []ink2LRUSlotSlabItem
	var totalMappedBytes, totalVRAMSlotsBytes int64
	for il := range m.Weights.Layers {
		lw := &m.Weights.Layers[il]
		if il < layout.fullLayers {
			var err error
			if lw.GateUp, err = s.experts(lw.GateUp); err != nil {
				return 0, 0, err
			}
			if lw.Down, err = s.experts(lw.Down); err != nil {
				return 0, 0, err
			}
			totalVRAMSlotsBytes += layout.fullLayerBytes
			continue
		}
		var lru *ink2ExpertLRU
		if demandHost {
			lru = newInk2ExpertLRULazy(numExperts, layout.slotsPerLayer, admitThreshold)
		} else {
			lru = newInk2ExpertLRUWithAdmit(numExperts, layout.slotsPerLayer, admitThreshold)
		}
		pool := &ink2LayerLRUPool{be: s.be, lru: lru, ptrDev: ptrDev}
		s.lruPools = append(s.lruPools, pool)
		for _, target := range []struct {
			dst      *model.Inkling2LoopExperts
			isGateUp bool
		}{
			{&lw.GateUp, true},
			{&lw.Down, false},
		} {
			q, ok := (*target.dst).(*inkling2QuantExperts)
			if !ok {
				return 0, 0, fmt.Errorf("inkling2: LRU pool expects packed experts, got %T", *target.dst)
			}
			source, padK, nbytes, err := inkling2MappedExpertSource(s.be, q)
			if err != nil {
				return 0, 0, err
			}
			expertBytes := nbytes / q.experts
			byteLen := int64(layout.slotsPerLayer * expertBytes)
			stacks = append(stacks, preparedStack{
				il:          il,
				dst:         target.dst,
				pool:        pool,
				isGateUp:    target.isGateUp,
				q:           q,
				source:      source,
				padK:        padK,
				nbytes:      nbytes,
				expertBytes: expertBytes,
				byteLen:     byteLen,
			})
			slabItems = append(slabItems, ink2LRUSlotSlabItem{
				slotShape: []int{layout.slotsPerLayer * q.rows, padK},
				dtype:     source.Dtype,
				quant:     source.Quant,
				byteLen:   byteLen,
			})
		}
	}
	slotSlab, err := allocInkling2LRUSlotSlab(s.be, ptrDev, true, slabItems)
	if err != nil {
		return 0, 0, err
	}
	if slotSlab != nil && slotSlab.cleanup != nil {
		s.cleanup = append(s.cleanup, slotSlab.cleanup)
	}
	for idx, ps := range stacks {
		var preVRAM compute.Tensor
		var preBase unsafe.Pointer
		if slotSlab != nil {
			preVRAM = slotSlab.tensors[idx]
			preBase = slotSlab.bases[idx]
		}
		mapped, vram, err := s.bindExpertLRUStackPrepared(uploader, ptrDev, ps.pool, ps.dst, ps.q, ps.source, ps.padK, ps.nbytes, ps.expertBytes, ps.il, layout.slotsPerLayer, okMap, demandHost, ps.isGateUp, preVRAM, preBase)
		if err != nil {
			return 0, 0, err
		}
		totalMappedBytes += mapped
		totalVRAMSlotsBytes += vram
	}
	return totalMappedBytes, totalVRAMSlotsBytes, nil
}

func (s *inkling2DeviceSet) bindExpertLRUStackPrepared(
	uploader compute.MappedHostWeightUploader,
	ptrDev compute.Inkling2ExpertPtrDevice,
	pool *ink2LayerLRUPool,
	dst *model.Inkling2LoopExperts,
	q *inkling2QuantExperts,
	source compute.Tensor,
	padK, nbytes, expertBytes, il, slotsPerLayer int,
	okMap, demandHost, isGateUp bool,
	preVRAM compute.Tensor,
	preVRAMBase unsafe.Pointer,
) (int64, int64, error) {
	useDemand := demandHost && len(q.raw) == nbytes && len(q.raw) > 0
	var mappedRoot compute.Tensor
	var mappedBase unsafe.Pointer
	var hostRaw []byte
	if len(q.raw) == nbytes && len(q.raw) > 0 {
		hostRaw = q.raw
	}
	if useDemand {
		mappedBase = unsafe.Pointer(&hostRaw[0])
	} else {
		if !okMap {
			return 0, 0, fmt.Errorf("inkling2: mapped-host backend required for layer %d format %v", il, q.typ)
		}
		var mapped bool
		var err error
		mappedRoot, mapped, err = uploader.UploadMappedHostWeight(source, source.Dtype, int64(nbytes))
		if err != nil {
			return 0, 0, err
		}
		if !mapped {
			return 0, 0, fmt.Errorf("inkling2: mapped-host allocation declined layer %d (%d bytes)", il, nbytes)
		}
		s.keep(mappedRoot)
		mappedBase = ptrDev.Ink2TensorBasePtr(mappedRoot)
	}

	vramPool := preVRAM
	vramBase := preVRAMBase
	if vramBase == nil {
		slotShape := []int{slotsPerLayer * q.rows, padK}
		zeroRaw := make([]byte, slotsPerLayer*expertBytes)
		slotHost := emptyQuantExpertSlotTensor(s.be, q.typ, source.Dtype, slotShape, zeroRaw)
		vramPool = s.be.Upload(slotHost, source.Dtype)
		s.keep(vramPool)
		vramBase = ptrDev.Ink2TensorBasePtr(vramPool)
	}

	devPtrs, err := ptrDev.Ink2PtrTableAlloc(q.experts)
	if err != nil {
		return 0, 0, err
	}
	s.cleanup = append(s.cleanup, func() { ptrDev.Ink2PtrTableFree(devPtrs) })

	roomCapable := preVRAMBase != nil || (s.be != nil && s.be.Name() == "cuda")
	st := &ink2ExpertBufStack{
		devPtrs:     devPtrs,
		hostPtrs:    make([]unsafe.Pointer, q.experts),
		mappedBase:  mappedBase,
		hostRaw:     hostRaw,
		demandHost:  useDemand,
		vramBase:    vramBase,
		vramStack:   vramPool,
		expertBytes: expertBytes,
		roomCapable: roomCapable,
		dtype:       source.Dtype,
		numExperts:  q.experts,
		rows:        q.rows,
		cols:        padK,
	}
	if !demandHost {
		for e := 0; e < q.experts; e++ {
			if e < slotsPerLayer {
				dstPtr := st.vramPtr(e)
				srcPtr := st.mappedPtr(e)
				if err := ptrDev.Ink2CopyExpertAsync(dstPtr, srcPtr, expertBytes); err != nil {
					return 0, 0, err
				}
				st.hostPtrs[e] = dstPtr
			} else {
				st.hostPtrs[e] = st.uncachedPtr(e)
			}
		}
	} else if !useDemand {
		for e := 0; e < q.experts; e++ {
			st.hostPtrs[e] = st.uncachedPtr(e)
		}
	}
	if err := ptrDev.Ink2PtrTableWrite(devPtrs, st.hostPtrs); err != nil {
		return 0, 0, err
	}
	if isGateUp {
		pool.gateUp = st
	} else {
		pool.down = st
	}
	stackTensor := mappedRoot
	if useDemand {
		stackTensor = vramPool
		stackTensor.Shape = []int{q.experts * q.rows, padK}
	}
	*dst = &inkling2DeviceExperts{
		be:          s.be,
		stack:       stackTensor,
		devPtrs:     devPtrs,
		pool:        pool,
		demandPaged: useDemand,
		rows:        q.rows,
		cols:        q.cols,
		padK:        padK,
	}
	return int64(nbytes), int64(slotsPerLayer * expertBytes), nil
}
