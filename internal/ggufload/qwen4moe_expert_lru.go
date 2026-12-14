package ggufload

import (
	"fmt"
	"os"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

type Qwen4MoeExpertLRULayout struct {
	FullLayers     int
	LRULayers      int
	FullLayerBytes int64
	FullTotalBytes int64
	LRUAvailVRAM   int64
	SlotsPerLayer  int
	NumExperts     int
	TopK           int
}

func PlanQwen4MoeExpertLRULayout(layers, numExperts, topK int, pairBytes, availVRAM, hostUsableRAM int64) Qwen4MoeExpertLRULayout {
	base := inkling2PlanLRULayout(os.LookupEnv, layers, numExperts, topK, pairBytes, availVRAM, hostUsableRAM)
	return Qwen4MoeExpertLRULayout{
		FullLayers:     base.fullLayers,
		LRULayers:      base.lruLayers,
		FullLayerBytes: base.fullLayerBytes,
		FullTotalBytes: base.fullTotalBytes,
		LRUAvailVRAM:   base.lruAvailVRAM,
		SlotsPerLayer:  base.slotsPerLayer,
		NumExperts:     numExperts,
		TopK:           topK,
	}
}

type Qwen4MoeLayerExpertPool struct {
	lru    *ink2ExpertLRU
	ptrDev compute.Inkling2ExpertPtrDevice
	gateUp *ink2ExpertBufStack
	down   *ink2ExpertBufStack
}

func NewQwen4MoeLayerExpertPool(
	numExperts, slotsPerLayer, admitThreshold int,
	ptrDev compute.Inkling2ExpertPtrDevice,
	gateUpMappedBase, gateUpVRAMBase unsafe.Pointer, gateUpDevPtrs unsafe.Pointer, gateUpExpertBytes int,
	downMappedBase, downVRAMBase unsafe.Pointer, downDevPtrs unsafe.Pointer, downExpertBytes int,
) *Qwen4MoeLayerExpertPool {
	lru := newInk2ExpertLRULazy(numExperts, slotsPerLayer, admitThreshold)
	mkStack := func(mappedBase, vramBase, devPtrs unsafe.Pointer, expertBytes int) *ink2ExpertBufStack {
		st := &ink2ExpertBufStack{
			devPtrs:     devPtrs,
			hostPtrs:    make([]unsafe.Pointer, numExperts),
			mappedBase:  mappedBase,
			vramBase:    vramBase,
			expertBytes: expertBytes,
		}
		for e := 0; e < numExperts; e++ {
			st.hostPtrs[e] = st.mappedPtr(e)
		}
		return st
	}
	return &Qwen4MoeLayerExpertPool{
		lru:    lru,
		ptrDev: ptrDev,
		gateUp: mkStack(gateUpMappedBase, gateUpVRAMBase, gateUpDevPtrs, gateUpExpertBytes),
		down:   mkStack(downMappedBase, downVRAMBase, downDevPtrs, downExpertBytes),
	}
}

func (p *Qwen4MoeLayerExpertPool) AccessAndRefill(ids []int32) ([]ink2SlotRefill, error) {
	if p == nil || p.lru == nil {
		return nil, nil
	}
	refills := p.lru.access(ids)
	if len(refills) == 0 {
		return nil, nil
	}
	for _, st := range []*ink2ExpertBufStack{p.gateUp, p.down} {
		if st == nil {
			continue
		}
		for _, r := range refills {
			if r.evicted >= 0 && r.evicted < len(st.hostPtrs) {
				st.hostPtrs[r.evicted] = st.uncachedPtr(r.evicted)
			}
			dstPtr := st.vramPtr(r.slot)
			srcPtr := st.mappedPtr(r.expertID)
			if p.ptrDev != nil {
				if err := p.ptrDev.Ink2CopyExpertAsync(dstPtr, srcPtr, st.expertBytes); err != nil {
					return refills, fmt.Errorf("qwen4moe expert-lru: async dma copy expert %d -> slot %d: %w", r.expertID, r.slot, err)
				}
			}
			st.hostPtrs[r.expertID] = dstPtr
		}
		if p.ptrDev != nil && st.devPtrs != nil {
			if err := p.ptrDev.Ink2PtrTableWrite(st.devPtrs, st.hostPtrs); err != nil {
				return refills, fmt.Errorf("qwen4moe expert-lru: write ptr table: %w", err)
			}
		}
	}
	return refills, nil
}

func (p *Qwen4MoeLayerExpertPool) SlotFor(expertID int) int {
	if p == nil || p.lru == nil || expertID < 0 || expertID >= len(p.lru.expertIdx) {
		return -1
	}
	return p.lru.expertIdx[expertID]
}

func (p *Qwen4MoeLayerExpertPool) Stats() (hits, misses, refills int64) {
	if p == nil || p.lru == nil {
		return 0, 0, 0
	}
	return p.lru.stats()
}
