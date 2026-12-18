package cachelayout

import (
	"errors"
	"sync"
	"sync/atomic"
)

type GDNStateHandle uint64

const InvalidGDNStateHandle GDNStateHandle = 0

func (h GDNStateHandle) IsValid() bool {
	return uint32(h) != 0
}

func (h GDNStateHandle) SlotIndex() uint32 {
	raw := uint32(h)
	if raw == 0 {
		return 0
	}
	return raw - 1
}

func (h GDNStateHandle) Generation() uint32 {
	return uint32(h >> 32)
}

func makeGDNStateHandle(slotIdx, gen uint32) GDNStateHandle {
	return GDNStateHandle(uint64(gen)<<32 | uint64(slotIdx+1))
}

var (
	ErrInvalidGDNHandle  = errors.New("cachelayout: invalid GDN state handle")
	ErrGDNHandleReleased = errors.New("cachelayout: GDN state handle has been released")
	ErrGDNLayerNotFound  = errors.New("cachelayout: GDN layer not found in state slot")
)

type GDNLayerView struct {
	Layer     int
	Conv      []float32
	Recurrent []float32
}

type gdnLayerSpan struct {
	layer   int
	convOff int
	convLen int
	recOff  int
	recLen  int
}

type gdnStateSlot struct {
	refCount  atomic.Int32
	gen       uint32
	active    bool
	byteSize  int64
	data      []float32
	spans     []gdnLayerSpan
	layerMap  map[int]int
	readViews []GDNLayerView
}

type GDNStatePoolStats struct {
	ActiveSlots         int   `json:"active_slots"`
	FreeSlots           int   `json:"free_slots"`
	TotalSlots          int   `json:"total_slots"`
	TotalPhysicalBytes  int64 `json:"total_physical_bytes"`
	TotalLogicalBytes   int64 `json:"total_logical_bytes"`
	Forks               int64 `json:"forks"`
	ZeroCopyBytesSaved  int64 `json:"zero_copy_bytes_saved"`
	COWMaterializations int64 `json:"cow_materializations"`
	COWBytesCopied      int64 `json:"cow_bytes_copied"`
	Releases            int64 `json:"releases"`
}

type GDNStatePool struct {
	mu                 sync.RWMutex
	slots              []*gdnStateSlot
	freeList           []uint32
	activeSlots        int
	totalPhysicalBytes int64
	totalLogicalBytes  atomic.Int64

	forks               atomic.Int64
	zeroCopyBytesSaved  atomic.Int64
	cowMaterializations atomic.Int64
	cowBytesCopied      atomic.Int64
	releases            atomic.Int64
}

func NewGDNStatePool() *GDNStatePool {
	return &GDNStatePool{}
}

func (p *GDNStatePool) resolveLocked(h GDNStateHandle) (*gdnStateSlot, uint32, error) {
	if !h.IsValid() {
		return nil, 0, ErrInvalidGDNHandle
	}
	idx := h.SlotIndex()
	if int(idx) >= len(p.slots) {
		return nil, 0, ErrInvalidGDNHandle
	}
	slot := p.slots[idx]
	if slot == nil || !slot.active || slot.gen != h.Generation() {
		return nil, 0, ErrGDNHandleReleased
	}
	return slot, idx, nil
}

func (p *GDNStatePool) allocSlotLocked() (*gdnStateSlot, uint32) {
	if n := len(p.freeList); n > 0 {
		idx := p.freeList[n-1]
		p.freeList = p.freeList[:n-1]
		slot := p.slots[idx]
		slot.gen++
		if slot.gen == 0 {
			slot.gen = 1
		}
		slot.active = true
		slot.refCount.Store(1)
		p.activeSlots++
		return slot, idx
	}
	idx := uint32(len(p.slots))
	slot := &gdnStateSlot{
		gen:    1,
		active: true,
	}
	slot.refCount.Store(1)
	p.slots = append(p.slots, slot)
	p.activeSlots++
	return slot, idx
}

func populateSlotFromLayers(slot *gdnStateSlot, layers []GDNLayerView) {
	totalFloats := 0
	for _, l := range layers {
		totalFloats += len(l.Conv) + len(l.Recurrent)
	}
	if cap(slot.data) < totalFloats {
		slot.data = make([]float32, totalFloats)
	} else {
		slot.data = slot.data[:totalFloats]
	}
	if cap(slot.spans) < len(layers) {
		slot.spans = make([]gdnLayerSpan, len(layers))
	} else {
		slot.spans = slot.spans[:len(layers)]
	}
	if cap(slot.readViews) < len(layers) {
		slot.readViews = make([]GDNLayerView, len(layers))
	} else {
		slot.readViews = slot.readViews[:len(layers)]
	}
	if len(layers) > 8 {
		if slot.layerMap == nil {
			slot.layerMap = make(map[int]int, len(layers))
		} else {
			clear(slot.layerMap)
		}
	} else if slot.layerMap != nil {
		clear(slot.layerMap)
	}

	off := 0
	for i, l := range layers {
		cLen := len(l.Conv)
		rLen := len(l.Recurrent)
		cOff := off
		if cLen > 0 {
			copy(slot.data[cOff:cOff+cLen], l.Conv)
			off += cLen
		}
		rOff := off
		if rLen > 0 {
			copy(slot.data[rOff:rOff+rLen], l.Recurrent)
			off += rLen
		}
		slot.spans[i] = gdnLayerSpan{
			layer:   l.Layer,
			convOff: cOff,
			convLen: cLen,
			recOff:  rOff,
			recLen:  rLen,
		}
		var convSlice, recSlice []float32
		if cLen > 0 {
			convSlice = slot.data[cOff : cOff+cLen : cOff+cLen]
		}
		if rLen > 0 {
			recSlice = slot.data[rOff : rOff+rLen : rOff+rLen]
		}
		slot.readViews[i] = GDNLayerView{
			Layer:     l.Layer,
			Conv:      convSlice,
			Recurrent: recSlice,
		}
		if slot.layerMap != nil && len(layers) > 8 {
			slot.layerMap[l.Layer] = i
		}
	}
	slot.byteSize = int64(totalFloats * 4)
}

func cloneSlotContents(dst, src *gdnStateSlot) {
	nData := len(src.data)
	if cap(dst.data) < nData {
		dst.data = make([]float32, nData)
	} else {
		dst.data = dst.data[:nData]
	}
	copy(dst.data, src.data)

	nSpans := len(src.spans)
	if cap(dst.spans) < nSpans {
		dst.spans = make([]gdnLayerSpan, nSpans)
	} else {
		dst.spans = dst.spans[:nSpans]
	}
	copy(dst.spans, src.spans)

	if cap(dst.readViews) < nSpans {
		dst.readViews = make([]GDNLayerView, nSpans)
	} else {
		dst.readViews = dst.readViews[:nSpans]
	}
	if nSpans > 8 {
		if dst.layerMap == nil {
			dst.layerMap = make(map[int]int, nSpans)
		} else {
			clear(dst.layerMap)
		}
	} else if dst.layerMap != nil {
		clear(dst.layerMap)
	}
	for i, sp := range dst.spans {
		var convSlice, recSlice []float32
		if sp.convLen > 0 {
			convSlice = dst.data[sp.convOff : sp.convOff+sp.convLen : sp.convOff+sp.convLen]
		}
		if sp.recLen > 0 {
			recSlice = dst.data[sp.recOff : sp.recOff+sp.recLen : sp.recOff+sp.recLen]
		}
		dst.readViews[i] = GDNLayerView{
			Layer:     sp.layer,
			Conv:      convSlice,
			Recurrent: recSlice,
		}
		if dst.layerMap != nil && nSpans > 8 {
			dst.layerMap[sp.layer] = i
		}
	}
	dst.byteSize = src.byteSize
}

func (s *gdnStateSlot) findLayerIdx(layer int) int {
	if s.layerMap != nil && len(s.spans) > 8 {
		if idx, ok := s.layerMap[layer]; ok {
			return idx
		}
		return -1
	}
	for i, sp := range s.spans {
		if sp.layer == layer {
			return i
		}
	}
	return -1
}

func (p *GDNStatePool) Alloc(layers []GDNLayerView) GDNStateHandle {
	p.mu.Lock()
	slot, idx := p.allocSlotLocked()
	populateSlotFromLayers(slot, layers)
	p.totalPhysicalBytes += slot.byteSize
	p.totalLogicalBytes.Add(slot.byteSize)
	h := makeGDNStateHandle(idx, slot.gen)
	p.mu.Unlock()
	return h
}

func (p *GDNStatePool) Fork(h GDNStateHandle) (GDNStateHandle, error) {
	p.mu.RLock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		p.mu.RUnlock()
		return InvalidGDNStateHandle, err
	}
	for {
		cur := slot.refCount.Load()
		if cur <= 0 {
			p.mu.RUnlock()
			return InvalidGDNStateHandle, ErrGDNHandleReleased
		}
		if slot.refCount.CompareAndSwap(cur, cur+1) {
			break
		}
	}
	byteSize := slot.byteSize
	p.mu.RUnlock()

	p.forks.Add(1)
	p.zeroCopyBytesSaved.Add(byteSize)
	p.totalLogicalBytes.Add(byteSize)
	return h, nil
}

func (p *GDNStatePool) EnsureWritable(h GDNStateHandle) (GDNStateHandle, bool, error) {
	p.mu.RLock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		p.mu.RUnlock()
		return InvalidGDNStateHandle, false, err
	}
	if slot.refCount.Load() == 1 {
		p.mu.RUnlock()
		return h, false, nil
	}
	p.mu.RUnlock()

	p.mu.Lock()
	defer p.mu.Unlock()

	slot, _, err = p.resolveLocked(h)
	if err != nil {
		return InvalidGDNStateHandle, false, err
	}
	if slot.refCount.Load() == 1 {
		return h, false, nil
	}

	dst, dstIdx := p.allocSlotLocked()
	cloneSlotContents(dst, slot)
	p.totalPhysicalBytes += dst.byteSize

	slot.refCount.Add(-1)
	p.cowMaterializations.Add(1)
	p.cowBytesCopied.Add(dst.byteSize)

	return makeGDNStateHandle(dstIdx, dst.gen), true, nil
}

func (p *GDNStatePool) MutateLayer(h GDNStateHandle, layer int, fn func(conv, recurrent []float32)) (GDNStateHandle, bool, error) {
	p.mu.RLock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		p.mu.RUnlock()
		return InvalidGDNStateHandle, false, err
	}
	if slot.findLayerIdx(layer) < 0 {
		p.mu.RUnlock()
		return h, false, ErrGDNLayerNotFound
	}
	p.mu.RUnlock()

	writable, copied, err := p.EnsureWritable(h)
	if err != nil {
		return InvalidGDNStateHandle, false, err
	}

	p.mu.RLock()
	slot, _, err = p.resolveLocked(writable)
	if err != nil {
		p.mu.RUnlock()
		return InvalidGDNStateHandle, copied, err
	}
	layerIdx := slot.findLayerIdx(layer)
	if layerIdx < 0 {
		p.mu.RUnlock()
		return writable, copied, ErrGDNLayerNotFound
	}
	view := slot.readViews[layerIdx]
	p.mu.RUnlock()

	if fn != nil {
		fn(view.Conv, view.Recurrent)
	}
	return writable, copied, nil
}

func (p *GDNStatePool) WriteLayers(h GDNStateHandle, layers []GDNLayerView) (GDNStateHandle, bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	slot, _, err := p.resolveLocked(h)
	if err != nil {
		return InvalidGDNStateHandle, false, err
	}
	if slot.refCount.Load() == 1 {
		oldBytes := slot.byteSize
		populateSlotFromLayers(slot, layers)
		delta := slot.byteSize - oldBytes
		p.totalPhysicalBytes += delta
		p.totalLogicalBytes.Add(delta)
		return h, false, nil
	}

	oldBytes := slot.byteSize
	dst, dstIdx := p.allocSlotLocked()
	populateSlotFromLayers(dst, layers)
	p.totalPhysicalBytes += dst.byteSize
	p.totalLogicalBytes.Add(dst.byteSize - oldBytes)

	slot.refCount.Add(-1)
	p.cowMaterializations.Add(1)
	p.cowBytesCopied.Add(dst.byteSize)

	return makeGDNStateHandle(dstIdx, dst.gen), true, nil
}

func (p *GDNStatePool) ReadView(h GDNStateHandle) ([]GDNLayerView, error) {
	p.mu.RLock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		p.mu.RUnlock()
		return nil, err
	}
	views := slot.readViews
	p.mu.RUnlock()
	return views, nil
}

func (p *GDNStatePool) ReadLayer(h GDNStateHandle, layer int) (GDNLayerView, bool, error) {
	p.mu.RLock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		p.mu.RUnlock()
		return GDNLayerView{}, false, err
	}
	idx := slot.findLayerIdx(layer)
	if idx < 0 {
		p.mu.RUnlock()
		return GDNLayerView{}, false, nil
	}
	view := slot.readViews[idx]
	p.mu.RUnlock()
	return view, true, nil
}

func (p *GDNStatePool) CloneLayers(h GDNStateHandle) ([]GDNLayerView, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()

	slot, _, err := p.resolveLocked(h)
	if err != nil {
		return nil, err
	}
	if len(slot.spans) == 0 {
		return nil, nil
	}
	backing := make([]float32, len(slot.data))
	copy(backing, slot.data)

	out := make([]GDNLayerView, len(slot.spans))
	for i, sp := range slot.spans {
		var conv, rec []float32
		if sp.convLen > 0 {
			conv = backing[sp.convOff : sp.convOff+sp.convLen : sp.convOff+sp.convLen]
		}
		if sp.recLen > 0 {
			rec = backing[sp.recOff : sp.recOff+sp.recLen : sp.recOff+sp.recLen]
		}
		out[i] = GDNLayerView{
			Layer:     sp.layer,
			Conv:      conv,
			Recurrent: rec,
		}
	}
	return out, nil
}

func (p *GDNStatePool) Release(h GDNStateHandle) (bool, error) {
	p.mu.RLock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		p.mu.RUnlock()
		return false, err
	}
	for {
		cur := slot.refCount.Load()
		if cur <= 1 {
			break
		}
		if slot.refCount.CompareAndSwap(cur, cur-1) {
			byteSize := slot.byteSize
			p.mu.RUnlock()
			p.totalLogicalBytes.Add(-byteSize)
			p.releases.Add(1)
			return false, nil
		}
	}
	p.mu.RUnlock()

	p.mu.Lock()
	defer p.mu.Unlock()

	slot, idx, err := p.resolveLocked(h)
	if err != nil {
		return false, err
	}
	newRef := slot.refCount.Add(-1)
	p.totalLogicalBytes.Add(-slot.byteSize)
	p.releases.Add(1)
	if newRef > 0 {
		return false, nil
	}

	slot.refCount.Store(0)
	slot.active = false
	slot.gen++
	if slot.gen == 0 {
		slot.gen = 1
	}
	p.totalPhysicalBytes -= slot.byteSize
	slot.byteSize = 0
	slot.data = slot.data[:0]
	slot.spans = slot.spans[:0]
	slot.readViews = slot.readViews[:0]
	if slot.layerMap != nil {
		clear(slot.layerMap)
	}
	p.activeSlots--
	p.freeList = append(p.freeList, idx)
	return true, nil
}

func (p *GDNStatePool) RefCount(h GDNStateHandle) int32 {
	p.mu.RLock()
	defer p.mu.RUnlock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		return 0
	}
	return slot.refCount.Load()
}

func (p *GDNStatePool) LayerCount(h GDNStateHandle) int {
	p.mu.RLock()
	defer p.mu.RUnlock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		return 0
	}
	return len(slot.spans)
}

func (p *GDNStatePool) ByteSize(h GDNStateHandle) int64 {
	p.mu.RLock()
	defer p.mu.RUnlock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		return 0
	}
	return slot.byteSize
}

func (p *GDNStatePool) Stats() GDNStatePoolStats {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return GDNStatePoolStats{
		ActiveSlots:         p.activeSlots,
		FreeSlots:           len(p.freeList),
		TotalSlots:          len(p.slots),
		TotalPhysicalBytes:  p.totalPhysicalBytes,
		TotalLogicalBytes:   p.totalLogicalBytes.Load(),
		Forks:               p.forks.Load(),
		ZeroCopyBytesSaved:  p.zeroCopyBytesSaved.Load(),
		COWMaterializations: p.cowMaterializations.Load(),
		COWBytesCopied:      p.cowBytesCopied.Load(),
		Releases:            p.releases.Load(),
	}
}

func (p *GDNStatePool) Clear() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.freeList = p.freeList[:0]
	for idx, slot := range p.slots {
		if slot == nil {
			continue
		}
		if slot.active {
			slot.active = false
			slot.refCount.Store(0)
			slot.gen++
			if slot.gen == 0 {
				slot.gen = 1
			}
			slot.byteSize = 0
			slot.data = slot.data[:0]
			slot.spans = slot.spans[:0]
			slot.readViews = slot.readViews[:0]
			if slot.layerMap != nil {
				clear(slot.layerMap)
			}
		}
		p.freeList = append(p.freeList, uint32(idx))
	}
	p.activeSlots = 0
	p.totalPhysicalBytes = 0
	p.totalLogicalBytes.Store(0)
}
