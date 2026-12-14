package ggufload

import (
	"fmt"

	"firstfoundation.si/trantor/internal/compute"
)

type ink2PrefillRoomLease struct {
	pool      *ink2LayerLRUPool
	startSlot int
	count     int
}

type ink2PrefillRoom struct {
	pools  []*ink2LayerLRUPool
	ptrDev compute.Inkling2ExpertPtrDevice
	leases []ink2PrefillRoomLease
}

func newInk2PrefillRoom(pools []*ink2LayerLRUPool, ptrDev compute.Inkling2ExpertPtrDevice) *ink2PrefillRoom {
	if len(pools) == 0 {
		return nil
	}
	if ptrDev == nil {
		for _, p := range pools {
			if p != nil && p.ptrDev != nil {
				ptrDev = p.ptrDev
				break
			}
		}
	}
	return &ink2PrefillRoom{
		pools:  pools,
		ptrDev: ptrDev,
	}
}

func (r *ink2PrefillRoom) borrow(floats int, exclude *ink2LayerLRUPool, reserveExcludeSlots int) (ink2Ref, bool) {
	if r == nil || floats <= 0 {
		return ink2Ref{}, false
	}
	tryPool := func(p *ink2LayerLRUPool, allowEvict bool, minReserve int) (ink2Ref, bool) {
		if p == nil || p.lru == nil {
			return ink2Ref{}, false
		}
		for _, st := range []*ink2ExpertBufStack{p.gateUp, p.down} {
			if st == nil || !st.roomCapable || st.vramStack.Buf() == nil || st.expertBytes <= 0 {
				continue
			}
			needBytes := floats * 4
			needSlots := (needBytes + st.expertBytes - 1) / st.expertBytes
			if needSlots <= 0 || p.lru.expertLimit-p.lru.lentCount-needSlots < minReserve {
				continue
			}
			var isPinned func(int) bool
			if p.lru.pins != nil {
				pins := p.lru.pins
				isPinned = func(slot int) bool {
					return pins.RefCount(slot) > 0
				}
			}
			aligned := func(slot int) bool {
				return (slot*st.expertBytes)%4 == 0
			}
			startSlot, evicted, ok := p.lru.borrowContiguousRun(needSlots, allowEvict, aligned, isPinned)
			if !ok {
				continue
			}
			if len(evicted) > 0 {
				if err := p.clearEvictedPtrs(evicted); err != nil {
					p.lru.reclaimLentRange(startSlot, needSlots)
					continue
				}
			}
			r.leases = append(r.leases, ink2PrefillRoomLease{
				pool:      p,
				startSlot: startSlot,
				count:     needSlots,
			})
			return ink2Ref{
				T:   st.vramStack,
				Off: (startSlot * st.expertBytes) / 4,
			}, true
		}
		return ink2Ref{}, false
	}

	for _, allowEvict := range []bool{false, true} {
		for _, p := range r.pools {
			if p == exclude {
				continue
			}
			if ref, ok := tryPool(p, allowEvict, 0); ok {
				return ref, true
			}
		}
		if exclude != nil {
			if ref, ok := tryPool(exclude, allowEvict, reserveExcludeSlots); ok {
				return ref, true
			}
		}
	}
	return ink2Ref{}, false
}

func (r *ink2PrefillRoom) activeBorrowedSlots() int {
	if r == nil {
		return 0
	}
	total := 0
	for _, l := range r.leases {
		total += l.count
	}
	return total
}

func (r *ink2PrefillRoom) reclaimAll() error {
	if r == nil || len(r.leases) == 0 {
		return nil
	}
	ptrDev := r.ptrDev
	if ptrDev != nil {
		if err := ptrDev.Ink2StreamSync(); err != nil {
			return fmt.Errorf("inkling2 prefill room sync: %w", err)
		}
	}
	for i := len(r.leases) - 1; i >= 0; i-- {
		l := r.leases[i]
		if l.pool != nil && l.pool.lru != nil {
			l.pool.lru.reclaimLentRange(l.startSlot, l.count)
		}
	}
	r.leases = r.leases[:0]
	return nil
}

func reclaimInkling2LRUPools(pools []*ink2LayerLRUPool, ptrDev compute.Inkling2ExpertPtrDevice) error {
	if len(pools) == 0 {
		return nil
	}
	anyLent := false
	for _, p := range pools {
		if p != nil && p.lru != nil && p.lru.lentCount > 0 {
			anyLent = true
			if ptrDev == nil {
				ptrDev = p.ptrDev
			}
		}
	}
	if !anyLent {
		return nil
	}
	if ptrDev != nil {
		if err := ptrDev.Ink2StreamSync(); err != nil {
			return fmt.Errorf("inkling2 prefill room reclaim sync: %w", err)
		}
	}
	for _, p := range pools {
		if p != nil && p.lru != nil && p.lru.lentCount > 0 {
			p.lru.reclaimAllLent()
		}
	}
	return nil
}
