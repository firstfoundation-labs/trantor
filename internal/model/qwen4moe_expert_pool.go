package model

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

type qwen4ExpertAssign struct {
	tok int
	w   float32
}

type qwen4ActBufPool struct {
	mu   sync.Mutex
	be   compute.Backend
	bufs map[uint64]compute.Tensor
}

func newQwen4ActBufPool(be compute.Backend) *qwen4ActBufPool {
	if be == nil {
		return nil
	}
	return &qwen4ActBufPool{
		be:   be,
		bufs: make(map[uint64]compute.Tensor, 32),
	}
}

func (p *qwen4ActBufPool) upload(rows, cols int, data []float32) compute.Tensor {
	key := (uint64(uint32(rows)) << 32) | uint64(uint32(cols))
	p.mu.Lock()
	dst, ok := p.bufs[key]
	if !ok {
		shape := []int{cols}
		if rows > 1 {
			shape = []int{rows, cols}
		}
		zeros := make([]float32, rows*cols)
		dst = uploadHostF32Class(p.be, shape, zeros, compute.MemoryActivation, "qwen4-act-pool")
		p.bufs[key] = dst
	}
	p.mu.Unlock()
	compute.UploadConstantParam(dst, data, 0, nil)
	return dst
}

func (p *qwen4ActBufPool) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, t := range p.bufs {
		p.be.Free(t)
	}
	p.bufs = nil
}

type qwen4LRUSlot struct {
	key     uint64
	pinned  bool
	gate    compute.Tensor
	up      compute.Tensor
	down    compute.Tensor
	gatePtr unsafe.Pointer
	upPtr   unsafe.Pointer
	downPtr unsafe.Pointer
	prev    *qwen4LRUSlot
	next    *qwen4LRUSlot
}

type qwen4HostTriple struct {
	g []byte
	u []byte
	d []byte
}

type qwen4ExpertVRAMLRU struct {
	mu           sync.Mutex
	be           compute.Backend
	ptrDev       compute.Inkling2ExpertPtrDevice
	actPool      *qwen4ActBufPool
	maxSlots     int
	numLayers    int
	numExperts   int
	pinnedLayers int
	tripleBytes  int64
	byKey        map[uint64]*qwen4LRUSlot
	slots        []*qwen4LRUSlot
	head         *qwen4LRUSlot
	tail         *qwen4LRUSlot
	hostCache    map[uint64]qwen4HostTriple
	hostCacheCap int
	hits         int64
	misses       int64
	evictions    int64
	uploads      int64
	dmaCopies    int64
	dmaSyncs     int64
}

func qwen4ExpertKey(layer, expertID int) uint64 {
	return (uint64(uint32(layer)) << 32) | uint64(uint32(expertID))
}

func qwen4ResolveExpertLRUBudget(be compute.Backend, numLayers, numExperts int, tripleBytes, denseBytes int64) int {
	if be == nil || tripleBytes <= 0 || numLayers <= 0 || numExperts <= 0 {
		return 0
	}
	totalExperts := numLayers * numExperts
	if raw := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_EXPERT_LRU_BYTES")); raw != "" {
		v, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || v <= 0 {
			return 0
		}
		slots := int(v / tripleBytes)
		if slots > totalExperts {
			slots = totalExperts
		}
		return slots
	}
	total, free, ok := compute.DeviceMemoryInfo(be)
	if !ok || total <= 0 {
		return 0
	}
	avail := free
	if avail <= 0 {
		avail = total
	}
	headroom := int64(qwen4PolicyDefaultReserveMB) << 20
	if capH := total * 30 / 100; capH > 0 && headroom > capH {
		headroom = capH
	}
	if lp := LiveQwen4Policy(); lp.LRUReserveMiB >= qwen4PolicyLRUReserveMinMiB {
		headroom = int64(lp.LRUReserveMiB) << 20
	}
	reserve := denseBytes + headroom
	budget := avail - reserve
	if budget < tripleBytes {
		return 0
	}
	slots := int(budget / tripleBytes)
	if slots > totalExperts {
		slots = totalExperts
	}
	return slots
}

func newQwen4ExpertVRAMLRU(be compute.Backend, numLayers, numExperts int, tripleBytes, denseBytes int64) *qwen4ExpertVRAMLRU {
	ptrDev, ok := be.(compute.Inkling2ExpertPtrDevice)
	if !ok || ptrDev == nil {
		return nil
	}
	maxSlots := qwen4ResolveExpertLRUBudget(be, numLayers, numExperts, tripleBytes, denseBytes)
	if maxSlots <= 0 {
		return nil
	}
	p := newQwen4ExpertVRAMLRUWithSlots(be, ptrDev, maxSlots, tripleBytes)
	if p == nil {
		return nil
	}
	p.numLayers = numLayers
	p.numExperts = numExperts
	p.hostCacheCap = 4096
	p.hostCache = make(map[uint64]qwen4HostTriple, 256)
	totalExperts := numLayers * numExperts
	if maxSlots >= totalExperts {
		p.pinnedLayers = numLayers
	} else if raw := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_PINNED_LAYERS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 && numExperts > 0 {
			minDynamic := numExperts
			if minDynamic < 256 {
				minDynamic = 256
			}
			maxPin := 0
			if maxSlots > minDynamic {
				maxPin = (maxSlots - minDynamic) / numExperts
			}
			if n > maxPin {
				n = maxPin
			}
			if n > numLayers {
				n = numLayers
			}
			p.pinnedLayers = n
		}
	}
	return p
}

func newQwen4ExpertVRAMLRUWithSlots(be compute.Backend, ptrDev compute.Inkling2ExpertPtrDevice, maxSlots int, tripleBytes int64) *qwen4ExpertVRAMLRU {
	if be == nil || ptrDev == nil || maxSlots <= 0 {
		return nil
	}
	return &qwen4ExpertVRAMLRU{
		be:          be,
		ptrDev:      ptrDev,
		actPool:     newQwen4ActBufPool(be),
		maxSlots:    maxSlots,
		tripleBytes: tripleBytes,
		byKey:       make(map[uint64]*qwen4LRUSlot, maxSlots),
		slots:       make([]*qwen4LRUSlot, 0, maxSlots),
	}
}

func (p *qwen4ExpertVRAMLRU) unlink(sl *qwen4LRUSlot) {
	if sl.prev != nil {
		sl.prev.next = sl.next
	} else if p.head == sl {
		p.head = sl.next
	}
	if sl.next != nil {
		sl.next.prev = sl.prev
	} else if p.tail == sl {
		p.tail = sl.prev
	}
	sl.prev = nil
	sl.next = nil
}

func (p *qwen4ExpertVRAMLRU) pushFront(sl *qwen4LRUSlot) {
	sl.prev = nil
	sl.next = p.head
	if p.head != nil {
		p.head.prev = sl
	} else {
		p.tail = sl
	}
	p.head = sl
}

func (p *qwen4ExpertVRAMLRU) moveFront(sl *qwen4LRUSlot) {
	if sl.pinned || p.head == sl {
		return
	}
	p.unlink(sl)
	p.pushFront(sl)
}

func (p *qwen4ExpertVRAMLRU) uploadUniqueQ4K(shape []int, raw []byte) compute.Tensor {
	dup := make([]byte, len(raw))
	copy(dup, raw)
	host := compute.NewQ4K(compute.Default(), shape, dup)
	return p.be.Upload(host, compute.Q4_K)
}

func (p *qwen4ExpertVRAMLRU) stageMissNoSync(layer, eid int, gQt, uQt, dQt *q4kTensor, keepAlive *[][]byte) (*qwen4LRUSlot, bool, error) {
	gRaw, err := gQt.materializeRaw()
	if err != nil {
		return nil, false, err
	}
	uRaw, err := uQt.materializeRaw()
	if err != nil {
		return nil, false, err
	}
	dRaw, err := dQt.materializeRaw()
	if err != nil {
		return nil, false, err
	}
	key := qwen4ExpertKey(layer, eid)
	p.misses++
	if len(p.slots) < p.maxSlots {
		gT := p.uploadUniqueQ4K([]int{gQt.out, gQt.in}, gRaw)
		uT := p.uploadUniqueQ4K([]int{uQt.out, uQt.in}, uRaw)
		dT := p.uploadUniqueQ4K([]int{dQt.out, dQt.in}, dRaw)
		sl := &qwen4LRUSlot{
			key:     key,
			gate:    gT,
			up:      uT,
			down:    dT,
			gatePtr: p.ptrDev.Ink2TensorBasePtr(gT),
			upPtr:   p.ptrDev.Ink2TensorBasePtr(uT),
			downPtr: p.ptrDev.Ink2TensorBasePtr(dT),
		}
		p.slots = append(p.slots, sl)
		p.byKey[key] = sl
		p.pushFront(sl)
		p.uploads += 3
		return sl, false, nil
	}
	victim := p.tail
	delete(p.byKey, victim.key)
	p.evictions++
	if err := p.ptrDev.Ink2CopyExpertAsync(victim.gatePtr, unsafe.Pointer(&gRaw[0]), len(gRaw)); err != nil {
		return nil, false, fmt.Errorf("qwen4moe lru copy gate: %w", err)
	}
	if err := p.ptrDev.Ink2CopyExpertAsync(victim.upPtr, unsafe.Pointer(&uRaw[0]), len(uRaw)); err != nil {
		return nil, false, fmt.Errorf("qwen4moe lru copy up: %w", err)
	}
	if err := p.ptrDev.Ink2CopyExpertAsync(victim.downPtr, unsafe.Pointer(&dRaw[0]), len(dRaw)); err != nil {
		return nil, false, fmt.Errorf("qwen4moe lru copy down: %w", err)
	}
	*keepAlive = append(*keepAlive, gRaw, uRaw, dRaw)
	p.dmaCopies += 3
	victim.key = key
	p.byKey[key] = victim
	p.moveFront(victim)
	return victim, true, nil
}

func (p *qwen4ExpertVRAMLRU) acquireQ4K(layer, eid int, gQt, uQt, dQt *q4kTensor) (*qwen4LRUSlot, error) {
	key := qwen4ExpertKey(layer, eid)
	if sl, ok := p.byKey[key]; ok {
		p.moveFront(sl)
		p.hits++
		return sl, nil
	}
	var keepAlive [][]byte
	sl, copied, err := p.stageMissNoSync(layer, eid, gQt, uQt, dQt, &keepAlive)
	if err != nil {
		return nil, err
	}
	if copied {
		if err := p.ptrDev.Ink2StreamSync(); err != nil {
			return nil, fmt.Errorf("qwen4moe lru sync: %w", err)
		}
		p.dmaSyncs++
		runtime.KeepAlive(keepAlive)
	}
	return sl, nil
}

func (p *qwen4ExpertVRAMLRU) prepareLayerBatchLocked(m *Model, layer int, eids []int) (map[int]*qwen4LRUSlot, error) {
	out := make(map[int]*qwen4LRUSlot, len(eids))
	if len(eids) == 0 || len(eids) > p.maxSlots {
		return nil, nil
	}
	var missed []int
	for _, eid := range eids {
		if _, dup := out[eid]; dup {
			continue
		}
		key := qwen4ExpertKey(layer, eid)
		if sl, ok := p.byKey[key]; ok {
			p.moveFront(sl)
			p.hits++
			out[eid] = sl
		} else {
			missed = append(missed, eid)
		}
	}
	if len(missed) == 0 {
		return out, nil
	}
	var keepAlive [][]byte
	anyCopied := false
	lp := fmt.Sprintf("layers.%d.", layer)
	for _, eid := range missed {
		if _, dup := out[eid]; dup {
			continue
		}
		ep := fmt.Sprintf("%smlp.experts.%d.", lp, eid)
		gQt := m.q4kw[qwen4MoeResolveName(m, ep+"gate_proj.weight")]
		uQt := m.q4kw[qwen4MoeResolveName(m, ep+"up_proj.weight")]
		dQt := m.q4kw[qwen4MoeResolveName(m, ep+"down_proj.weight")]
		if gQt == nil || uQt == nil || dQt == nil {
			return nil, nil
		}
		sl, copied, err := p.stageMissNoSync(layer, eid, gQt, uQt, dQt, &keepAlive)
		if err != nil {
			return nil, err
		}
		if copied {
			anyCopied = true
		}
		out[eid] = sl
	}
	if anyCopied {
		if err := p.ptrDev.Ink2StreamSync(); err != nil {
			return nil, fmt.Errorf("qwen4moe lru batch sync: %w", err)
		}
		p.dmaSyncs++
		runtime.KeepAlive(keepAlive)
	}
	return out, nil
}

func (p *qwen4ExpertVRAMLRU) runSlotFFN(sl *qwen4LRUSlot, xt compute.Tensor, rows int) compute.Tensor {
	var gt, ut compute.Tensor
	if rows == 1 {
		gt = p.be.MatMul(sl.gate, xt)
		ut = p.be.MatMul(sl.up, xt)
	} else {
		gt = p.be.BatchedMatMul(sl.gate, xt, rows)
		ut = p.be.BatchedMatMul(sl.up, xt, rows)
	}
	mt := p.be.SwiGLU(gt, ut)
	p.be.Free(gt)
	p.be.Free(ut)
	var dt compute.Tensor
	if rows == 1 {
		dt = p.be.MatMul(sl.down, mt)
	} else {
		dt = p.be.BatchedMatMul(sl.down, mt, rows)
	}
	p.be.Free(mt)
	return dt
}

func (p *qwen4ExpertVRAMLRU) runExpertBatch(m *Model, layer, eid int, gName, uName, dName string, x []float32, rows, inter, hidden int) ([]float32, bool) {
	if p == nil || m == nil || rows <= 0 {
		return nil, false
	}
	gQt, uQt, dQt := m.q4kw[gName], m.q4kw[uName], m.q4kw[dName]
	if gQt == nil || uQt == nil || dQt == nil {
		return nil, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	sl, err := p.acquireQ4K(layer, eid, gQt, uQt, dQt)
	if err != nil {
		return nil, false
	}
	xt := p.actPool.upload(rows, hidden, x)
	dt := p.runSlotFFN(sl, xt, rows)
	out := p.be.Read(dt)
	p.be.Free(dt)
	return out, true
}

func (p *qwen4ExpertVRAMLRU) resolveHostTripleLocked(key uint64, gQt, uQt, dQt *q4kTensor) ([]byte, []byte, []byte, error) {
	if p.hostCache != nil {
		if ht, ok := p.hostCache[key]; ok {
			return ht.g, ht.u, ht.d, nil
		}
	}
	gRaw, err := gQt.materializeRaw()
	if err != nil {
		return nil, nil, nil, err
	}
	uRaw, err := uQt.materializeRaw()
	if err != nil {
		return nil, nil, nil, err
	}
	dRaw, err := dQt.materializeRaw()
	if err != nil {
		return nil, nil, nil, err
	}
	if p.hostCache != nil && p.hostCacheCap > 0 && len(gQt.raw) == 0 {
		if _, _, mapped := gQt.mappedRaw(); !mapped && len(p.hostCache) < p.hostCacheCap {
			p.hostCache[key] = qwen4HostTriple{g: gRaw, u: uRaw, d: dRaw}
		}
	}
	return gRaw, uRaw, dRaw, nil
}

func (p *qwen4ExpertVRAMLRU) stageMissAsyncLocked(layer, eid int, gQt, uQt, dQt *q4kTensor, dstPtrs, srcPtrs *[]unsafe.Pointer, sizes *[]int, keepAlive *[][]byte) (*qwen4LRUSlot, error) {
	key := qwen4ExpertKey(layer, eid)
	gRaw, uRaw, dRaw, err := p.resolveHostTripleLocked(key, gQt, uQt, dQt)
	if err != nil {
		return nil, err
	}
	wantPin := layer < p.pinnedLayers
	p.misses++
	if len(p.slots) < p.maxSlots {
		gT := p.uploadUniqueQ4K([]int{gQt.out, gQt.in}, gRaw)
		uT := p.uploadUniqueQ4K([]int{uQt.out, uQt.in}, uRaw)
		dT := p.uploadUniqueQ4K([]int{dQt.out, dQt.in}, dRaw)
		sl := &qwen4LRUSlot{
			key:     key,
			pinned:  wantPin,
			gate:    gT,
			up:      uT,
			down:    dT,
			gatePtr: p.ptrDev.Ink2TensorBasePtr(gT),
			upPtr:   p.ptrDev.Ink2TensorBasePtr(uT),
			downPtr: p.ptrDev.Ink2TensorBasePtr(dT),
		}
		p.slots = append(p.slots, sl)
		p.byKey[key] = sl
		if !wantPin {
			p.pushFront(sl)
		}
		p.uploads += 3
		return sl, nil
	}
	victim := p.tail
	if victim == nil {
		return nil, fmt.Errorf("qwen4moe lru: no evictable slot available")
	}
	delete(p.byKey, victim.key)
	p.evictions++
	*dstPtrs = append(*dstPtrs, victim.gatePtr, victim.upPtr, victim.downPtr)
	*srcPtrs = append(*srcPtrs, unsafe.Pointer(&gRaw[0]), unsafe.Pointer(&uRaw[0]), unsafe.Pointer(&dRaw[0]))
	*sizes = append(*sizes, len(gRaw), len(uRaw), len(dRaw))
	*keepAlive = append(*keepAlive, gRaw, uRaw, dRaw)
	p.dmaCopies += 3
	victim.key = key
	p.byKey[key] = victim
	if wantPin {
		p.unlink(victim)
		victim.pinned = true
	} else {
		p.moveFront(victim)
	}
	return victim, nil
}

func (p *qwen4ExpertVRAMLRU) stageLayerExpertsAsync(m *Model, ops compute.Qwen4MoeKernelOps, layer int, eids []int) (map[int]*qwen4LRUSlot, bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make(map[int]*qwen4LRUSlot, len(eids))
	if len(eids) == 0 || len(eids) > p.maxSlots {
		return nil, false, nil
	}
	var missed []int
	for _, eid := range eids {
		if _, dup := out[eid]; dup {
			continue
		}
		key := qwen4ExpertKey(layer, eid)
		if sl, ok := p.byKey[key]; ok {
			p.moveFront(sl)
			p.hits++
			out[eid] = sl
		} else {
			missed = append(missed, eid)
		}
	}
	if len(missed) == 0 {
		return out, false, nil
	}
	var dstPtrs, srcPtrs []unsafe.Pointer
	var sizes []int
	var keepAlive [][]byte
	lp := fmt.Sprintf("layers.%d.", layer)
	for _, eid := range missed {
		if _, dup := out[eid]; dup {
			continue
		}
		ep := fmt.Sprintf("%smlp.experts.%d.", lp, eid)
		gQt := m.q4kw[qwen4MoeResolveName(m, ep+"gate_proj.weight")]
		uQt := m.q4kw[qwen4MoeResolveName(m, ep+"up_proj.weight")]
		dQt := m.q4kw[qwen4MoeResolveName(m, ep+"down_proj.weight")]
		if gQt == nil || uQt == nil || dQt == nil {
			return nil, false, nil
		}
		sl, err := p.stageMissAsyncLocked(layer, eid, gQt, uQt, dQt, &dstPtrs, &srcPtrs, &sizes, &keepAlive)
		if err != nil {
			return nil, false, err
		}
		out[eid] = sl
	}
	if len(dstPtrs) > 0 {
		if err := ops.Qwen4MoeStageExpertsAsync(dstPtrs, srcPtrs, sizes); err != nil {
			return nil, false, err
		}
		runtime.KeepAlive(keepAlive)
		return out, true, nil
	}
	return out, false, nil
}

func (p *qwen4ExpertVRAMLRU) runLayerPrefillExpertsGPU(
	m *Model, ops compute.Qwen4MoeKernelOps, layer int,
	eids []int, byExpert map[int][]qwen4ExpertAssign,
	dX, dMoEOut, dGatherX, dExpG, dExpU, dExpMid, dExpDown, dDevRowIDs, dDevWeights compute.Tensor,
	rows, inter, hidden int,
) bool {
	if p == nil || m == nil || ops == nil || len(eids) == 0 {
		return false
	}
	if err := ops.Qwen4MoeZero(dMoEOut, rows*hidden); err != nil {
		return false
	}
	step := p.maxSlots
	if p.pinnedLayers > 0 && layer >= p.pinnedLayers {
		dyn := p.maxSlots - p.pinnedLayers*p.numExperts
		if dyn > 0 && dyn < step {
			step = dyn
		}
	}
	if step > 32 {
		step = 32
	}
	if step <= 0 {
		return false
	}
	rowIDs := make([]int32, 0, rows)
	wts := make([]float32, 0, rows)
	var noQ8 compute.Tensor
	for off := 0; off < len(eids); off += step {
		end := off + step
		if end > len(eids) {
			end = len(eids)
		}
		sub := eids[off:end]
		slots, staged, err := p.stageLayerExpertsAsync(m, ops, layer, sub)
		if err != nil || slots == nil {
			return false
		}
		if staged {
			if err := ops.Qwen4MoeWaitStage(); err != nil {
				return false
			}
		}
		for _, eid := range sub {
			list := byExpert[eid]
			k := len(list)
			if k == 0 {
				continue
			}
			rowIDs = rowIDs[:0]
			wts = wts[:0]
			for _, a := range list {
				rowIDs = append(rowIDs, int32(a.tok))
				wts = append(wts, a.w)
			}
			if err := ops.Qwen4MoeGatherRows(dX, dGatherX, rowIDs, dDevRowIDs, hidden); err != nil {
				return false
			}
			sl := slots[eid]
			if err := ops.Qwen4MoeMatMulInto(sl.gate, dGatherX, dExpG, noQ8, k, false); err != nil {
				return false
			}
			if err := ops.Qwen4MoeMatMulInto(sl.up, dGatherX, dExpU, noQ8, k, false); err != nil {
				return false
			}
			if err := ops.Qwen4MoeSwiGLUInto(dExpG, dExpU, dExpMid, k*inter); err != nil {
				return false
			}
			if err := ops.Qwen4MoeMatMulInto(sl.down, dExpMid, dExpDown, noQ8, k, false); err != nil {
				return false
			}
			if err := ops.Qwen4MoeScatterAddWeighted(dMoEOut, dExpDown, rowIDs, wts, dDevRowIDs, dDevWeights, hidden); err != nil {
				return false
			}
		}
	}
	return true
}

func (p *qwen4ExpertVRAMLRU) runLayerDecodeExpertsGPU(m *Model, ops compute.Qwen4MoeKernelOps, layer int, route Qwen4MoeRouteDecision, xt, dMoEOut compute.Tensor, hidden int) bool {
	if p == nil || m == nil || ops == nil || len(route.ExpertIDs) == 0 {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	slots, err := p.prepareLayerBatchLocked(m, layer, route.ExpertIDs)
	if err != nil || slots == nil {
		return false
	}
	for i, eid := range route.ExpertIDs {
		dt := p.runSlotFFN(slots[eid], xt, 1)
		if err := ops.Qwen4MoeAXPY(dMoEOut, dt, route.Weights[i], hidden, i == 0); err != nil {
			p.be.Free(dt)
			return false
		}
		p.be.Free(dt)
	}
	return true
}

func (p *qwen4ExpertVRAMLRU) runLayerDecodeExperts(m *Model, layer int, route Qwen4MoeRouteDecision, x []float32, hidden int) ([]float32, bool) {
	if p == nil || m == nil || len(route.ExpertIDs) == 0 {
		return nil, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	slots, err := p.prepareLayerBatchLocked(m, layer, route.ExpertIDs)
	if err != nil || slots == nil {
		return nil, false
	}
	xt := p.actPool.upload(1, hidden, x)
	dts := make([]compute.Tensor, len(route.ExpertIDs))
	for i, eid := range route.ExpertIDs {
		dts[i] = p.runSlotFFN(slots[eid], xt, 1)
	}
	out := make([]float32, hidden)
	for i, dt := range dts {
		eo := p.be.Read(dt)
		p.be.Free(dt)
		w := route.Weights[i]
		for d := 0; d < hidden; d++ {
			out[d] += w * eo[d]
		}
	}
	return out, true
}

func (p *qwen4ExpertVRAMLRU) runLayerPrefillExperts(m *Model, layer int, eids []int, byExpert map[int][]qwen4ExpertAssign, x []float32, rows, hidden int) ([]float32, bool) {
	if p == nil || m == nil || len(eids) == 0 {
		return nil, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]float32, rows*hidden)
	step := p.maxSlots
	if step <= 0 {
		return nil, false
	}
	for off := 0; off < len(eids); off += step {
		end := off + step
		if end > len(eids) {
			end = len(eids)
		}
		sub := eids[off:end]
		slots, err := p.prepareLayerBatchLocked(m, layer, sub)
		if err != nil || slots == nil {
			return nil, false
		}
		for _, eid := range sub {
			list := byExpert[eid]
			k := len(list)
			xBatch := make([]float32, k*hidden)
			for i, a := range list {
				copy(xBatch[i*hidden:(i+1)*hidden], x[a.tok*hidden:(a.tok+1)*hidden])
			}
			xt := p.actPool.upload(k, hidden, xBatch)
			dt := p.runSlotFFN(slots[eid], xt, k)
			yBatch := p.be.Read(dt)
			p.be.Free(dt)
			for i, a := range list {
				dst := out[a.tok*hidden : (a.tok+1)*hidden]
				src := yBatch[i*hidden : (i+1)*hidden]
				for d := 0; d < hidden; d++ {
					dst[d] += a.w * src[d]
				}
			}
		}
	}
	return out, true
}

func (p *qwen4ExpertVRAMLRU) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, sl := range p.slots {
		p.be.Free(sl.gate)
		p.be.Free(sl.up)
		p.be.Free(sl.down)
	}
	if p.actPool != nil {
		p.actPool.Close()
		p.actPool = nil
	}
	p.slots = nil
	p.byKey = nil
	p.hostCache = nil
	p.head = nil
	p.tail = nil
}

func (p *qwen4ExpertVRAMLRU) stats() (hits, misses, evictions, uploads, dmaCopies, dmaSyncs int64) {
	if p == nil {
		return 0, 0, 0, 0, 0, 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.hits, p.misses, p.evictions, p.uploads, p.dmaCopies, p.dmaSyncs
}

func (m *Model) qwen4ExpertLock() *sync.Mutex {
	if p := atomic.LoadPointer(&m.qwen4ExpertMu); p != nil {
		return (*sync.Mutex)(p)
	}
	mu := new(sync.Mutex)
	if atomic.CompareAndSwapPointer(&m.qwen4ExpertMu, nil, unsafe.Pointer(mu)) {
		return mu
	}
	return (*sync.Mutex)(atomic.LoadPointer(&m.qwen4ExpertMu))
}

func (m *Model) ensureQwen4ExpertPool(be compute.Backend) *qwen4ExpertVRAMLRU {
	if m == nil || be == nil {
		return nil
	}
	mu := m.qwen4ExpertLock()
	mu.Lock()
	defer mu.Unlock()
	if m.qwen4ExpertPool != nil && m.qwen4ExpertPool.be == be {
		return m.qwen4ExpertPool
	}
	sampleG := qwen4MoeResolveName(m, "layers.0.mlp.experts.0.gate_proj.weight")
	sampleU := qwen4MoeResolveName(m, "layers.0.mlp.experts.0.up_proj.weight")
	sampleD := qwen4MoeResolveName(m, "layers.0.mlp.experts.0.down_proj.weight")
	gQt, uQt, dQt := m.q4kw[sampleG], m.q4kw[sampleU], m.q4kw[sampleD]
	if gQt == nil || uQt == nil || dQt == nil {
		return nil
	}
	tripleBytes := int64(len(gQt.raw) + len(uQt.raw) + len(dQt.raw))
	if tripleBytes <= 0 {
		tripleBytes = int64(3) * int64(m.Cfg.HiddenSize*m.Cfg.MoEIntermediateSize/256) * 144
	}
	var denseBytes int64
	for name, qt := range m.q8w {
		if !isRoutedExpertWeight(name) {
			denseBytes += int64(len(qt.q)) + int64(len(qt.d))*4
		}
	}
	if denseBytes < int64(3)<<30 && m.Cfg.NumLayers >= 32 {
		denseBytes = int64(3100) << 20
	}
	pool := newQwen4ExpertVRAMLRU(be, m.Cfg.NumLayers, m.Cfg.NumExperts, tripleBytes, denseBytes)
	if pool == nil {
		return nil
	}
	if m.qwen4ExpertPool != nil {
		m.qwen4ExpertPool.Close()
	}
	m.qwen4ExpertPool = pool
	return pool
}
