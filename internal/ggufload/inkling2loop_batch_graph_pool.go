package ggufload

import (
	"os"
	"slices"
	"sync"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	inkling2BatchMaxBucket        = 64
	inkling2BatchBucketSlotBase   = 24
	inkling2BatchSubgraphSlotBase = 31
	inkling2BatchSubgraphStride   = 9
	inkling2BatchMaxGraphSlots    = 128
)

var inkling2BatchGraphBuckets = [7]int{1, 2, 4, 8, 16, 32, 64}

type ink2BatchGraphSlotDevice interface {
	Ink2GraphEndSlot(slot int) error
	Ink2GraphLaunchSlot(slot int) error
}

type inkling2BatchBucketKey struct {
	bucket      int
	ctx         int
	scoreStride int
	fewRows     bool
	grouped     bool
	cascadeOn   bool
	prefLen     int
	sufCap      int
	graphGen    uint64
}

type inkling2BatchBucketEntry struct {
	key        inkling2BatchBucketKey
	caps       []int
	slot       int
	warm       bool
	ready      bool
	subgraphs  map[int]*inkling2ResidentSubgraph
	nextSubIdx int
}

type inkling2ResidentSubgraph struct {
	slot       int
	warm       bool
	ready      bool
	endCur     ink2Ref
	endBlocks  []ink2Ref
	endKeepOff int
}

type inkling2BatchGraphPool struct {
	mu               sync.Mutex
	slotDev          ink2BatchGraphSlotDevice
	fixedScoreStride int
	capC             int
	activeC          int
	bucket           int
	activeMask       [inkling2BatchMaxBucket]bool
	buckets          map[int]*inkling2BatchBucketEntry
	hits             int
	builds           int
	rebuilds         int
	subgraphCaptures int
	subgraphLaunches int
}

func inkling2BatchGraphBucket(active, maxCap int) int {
	if active < 1 {
		active = 1
	}
	bucket := active
	for _, b := range inkling2BatchGraphBuckets {
		if active <= b {
			bucket = b
			break
		}
	}
	if maxCap > 0 && bucket > maxCap {
		return maxCap
	}
	return bucket
}

func inkling2BatchBucketIndex(bucket int) int {
	for i, b := range inkling2BatchGraphBuckets {
		if bucket <= b {
			return i
		}
	}
	return len(inkling2BatchGraphBuckets) - 1
}

func inkling2BatchGraphPoolAllowed(s *inkling2Resident, lookup func(string) (string, bool)) bool {
	if s == nil || s.hostRouting {
		return false
	}
	if lookup == nil {
		lookup = os.LookupEnv
	}
	if v, _ := lookup("TRANTOR_INKLING2_BATCH_GRAPH"); v == "0" {
		return false
	}
	return inkling2DefaultOn(s.be, "TRANTOR_INKLING2_GRAPH", lookup)
}

func newInkling2BatchGraphPool(be compute.Backend, dev compute.Inkling2Device, fixedScoreStride, capC int) *inkling2BatchGraphPool {
	var sd ink2BatchGraphSlotDevice
	if v, ok := dev.(ink2BatchGraphSlotDevice); ok {
		sd = v
	} else if v, ok := be.(ink2BatchGraphSlotDevice); ok {
		sd = v
	}
	pool := &inkling2BatchGraphPool{
		slotDev:          sd,
		fixedScoreStride: fixedScoreStride,
		capC:             capC,
		buckets:          make(map[int]*inkling2BatchBucketEntry),
	}
	for i := 0; i < min(capC, inkling2BatchMaxBucket); i++ {
		pool.activeMask[i] = true
	}
	return pool
}

func (p *inkling2BatchGraphPool) enabled() bool {
	return p != nil && p.slotDev != nil
}

func (p *inkling2BatchGraphPool) hasReady() bool {
	if p == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, ent := range p.buckets {
		if ent.ready {
			return true
		}
		for _, sub := range ent.subgraphs {
			if sub.ready {
				return true
			}
		}
	}
	return false
}

func (p *inkling2BatchGraphPool) reset() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	clear(p.buckets)
}

func (p *inkling2BatchGraphPool) selectCohort(activeC, maxCap int, mask []bool) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	if maxCap > 0 {
		p.capC = maxCap
	}
	if len(mask) > 0 {
		activeSpan := 0
		activeCount := 0
		for i := 0; i < min(len(mask), len(p.activeMask)); i++ {
			p.activeMask[i] = mask[i]
			if mask[i] {
				activeSpan = i + 1
				activeCount++
			}
		}
		for i := len(mask); i < len(p.activeMask); i++ {
			p.activeMask[i] = false
		}
		p.activeC = activeCount
		p.bucket = inkling2BatchGraphBucket(max(activeSpan, 1), p.capC)
		return p.bucket
	}
	p.activeC = activeC
	for i := range p.activeMask {
		p.activeMask[i] = i < activeC
	}
	p.bucket = inkling2BatchGraphBucket(activeC, p.capC)
	return p.bucket
}

func (p *inkling2BatchGraphPool) entryFor(b *inkling2Batch) (*inkling2BatchBucketEntry, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	bucket := b.C
	key := inkling2BatchBucketKey{
		bucket:      bucket,
		ctx:         b.ctx,
		scoreStride: b.scoreStride,
		fewRows:     b.p.fewRows,
		grouped:     b.p.grouped,
		cascadeOn:   b.cascadeOn,
		prefLen:     b.prefLen,
		sufCap:      b.sufCap,
		graphGen:    compute.CUDAHotReloadGraphGeneration(),
	}
	ent, ok := p.buckets[bucket]
	if ok && ent.key == key && slices.Equal(ent.caps, b.caps) {
		if ent.ready {
			p.hits++
		}
		return ent, true
	}
	if ok && ent.ready {
		p.rebuilds++
	}
	slot := inkling2BatchBucketSlotBase + inkling2BatchBucketIndex(bucket)
	ent = &inkling2BatchBucketEntry{
		key:       key,
		caps:      slices.Clone(b.caps),
		slot:      slot,
		subgraphs: make(map[int]*inkling2ResidentSubgraph),
	}
	p.buckets[bucket] = ent
	return ent, false
}

func (p *inkling2BatchGraphPool) activeRowMaskCopy(n int) []bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	limit := min(n, len(p.activeMask))
	out := make([]bool, limit)
	copy(out, p.activeMask[:limit])
	return out
}

func (p *inkling2BatchGraphPool) subSlot(bucket, segID int) (int, bool) {
	if p == nil || segID < 0 || segID >= inkling2BatchSubgraphStride {
		return 0, false
	}
	bIdx := inkling2BatchBucketIndex(bucket)
	slot := inkling2BatchSubgraphSlotBase + bIdx*inkling2BatchSubgraphStride + segID
	if slot < inkling2BatchSubgraphSlotBase || slot >= inkling2BatchMaxGraphSlots {
		return 0, false
	}
	return slot, true
}

func (p *inkling2BatchGraphPool) stepFull(b *inkling2Batch, ent *inkling2BatchBucketEntry) bool {
	s := b.s
	if ent.ready {
		err := p.slotDev.Ink2GraphLaunchSlot(ent.slot)
		s.fail(err)
		return true
	}
	if !ent.warm {
		b.forward()
		ent.warm = s.err == nil
		return true
	}
	if err := s.dev.Ink2GraphBegin(); err != nil {
		b.graph = false
		return false
	}
	b.forward()
	if err := p.slotDev.Ink2GraphEndSlot(ent.slot); err != nil || s.err != nil {
		if err != nil {
			s.fail(err)
		}
		b.graph = false
		ent.ready = false
		return true
	}
	ent.ready = true
	p.mu.Lock()
	p.builds++
	p.mu.Unlock()
	s.fail(p.slotDev.Ink2GraphLaunchSlot(ent.slot))
	return true
}

func (b *inkling2Batch) layerHasLRUPool(ip int) bool {
	if b == nil || b.s == nil {
		return false
	}
	if ip >= 0 && ip < len(b.s.layers) {
		l := &b.s.layers[ip]
		if l.gateUp.pool != nil || l.down.pool != nil {
			return true
		}
	}
	if ip >= 0 && ip < len(b.s.layerPools) && b.s.layerPools[ip] != nil {
		return true
	}
	return false
}

func (b *inkling2Batch) setActiveRowMask(mask []bool) {
	if b == nil || b.graphPool == nil {
		return
	}
	bucket := b.graphPool.selectCohort(b.C, b.capC, mask)
	for len(b.pos) < max(b.C, bucket) {
		b.pos = append(b.pos, 0)
	}
}

func (b *inkling2Batch) runResidentSubgraph(ent *inkling2BatchBucketEntry, segID int, cur *ink2Ref, blocks *[]ink2Ref, fn func()) {
	s := b.s
	if s.err != nil {
		return
	}
	if b.graphPool == nil || !b.graphPool.enabled() || ent == nil {
		fn()
		return
	}
	sub := ent.subgraphs[segID]
	if sub == nil {
		slot, ok := b.graphPool.subSlot(ent.key.bucket, segID)
		if !ok {
			fn()
			return
		}
		sub = &inkling2ResidentSubgraph{slot: slot}
		ent.subgraphs[segID] = sub
	}
	if sub.ready {
		if err := b.graphPool.slotDev.Ink2GraphLaunchSlot(sub.slot); err != nil {
			s.fail(err)
			return
		}
		b.graphPool.mu.Lock()
		b.graphPool.subgraphLaunches++
		b.graphPool.mu.Unlock()
		*cur = sub.endCur
		*blocks = append((*blocks)[:0], sub.endBlocks...)
		b.p.keepOff = sub.endKeepOff
		return
	}
	if !sub.warm {
		fn()
		if s.err == nil {
			sub.warm = true
		}
		return
	}
	if err := s.dev.Ink2GraphBegin(); err != nil {
		fn()
		return
	}
	fn()
	if err := b.graphPool.slotDev.Ink2GraphEndSlot(sub.slot); err != nil || s.err != nil {
		if err != nil {
			s.fail(err)
		}
		sub.ready = false
		return
	}
	sub.ready = true
	sub.endCur = *cur
	sub.endBlocks = slices.Clone(*blocks)
	sub.endKeepOff = b.p.keepOff
	b.graphPool.mu.Lock()
	b.graphPool.subgraphCaptures++
	b.graphPool.mu.Unlock()
	if err := b.graphPool.slotDev.Ink2GraphLaunchSlot(sub.slot); err != nil {
		s.fail(err)
	} else {
		b.graphPool.mu.Lock()
		b.graphPool.subgraphLaunches++
		b.graphPool.mu.Unlock()
	}
}
