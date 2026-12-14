package model

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

const qwen4AllVRAMThresholdBytes = int64(48) << 30

type qwen4VRAMLayerSlab struct {
	gate       compute.Tensor
	up         compute.Tensor
	down       compute.Tensor
	gatePtr    unsafe.Pointer
	upPtr      unsafe.Pointer
	downPtr    unsafe.Pointer
	gateStride int
	upStride   int
	downStride int
	isMapped   bool
}

type qwen4CPUExpert struct {
	gate     []byte
	up       []byte
	down     []byte
	inter    int
	hidden   int
	nblkIn   int
	nblkDown int
}

type qwen4CPULayer struct {
	experts []qwen4CPUExpert
}

type qwen4HybridMoE struct {
	mu           sync.Mutex
	be           compute.Backend
	numLayers    int
	numExperts   int
	pinnedLayers int
	inter        int
	hidden       int

	vramLayers     []qwen4VRAMLayerSlab
	mappedHostPtrs []unsafe.Pointer
	cpuLayers      []qwen4CPULayer

	allVRAM       bool
	flatGatePtrs  []unsafe.Pointer
	flatUpPtrs    []unsafe.Pointer
	flatDownPtrs  []unsafe.Pointer
	dGatePtrs     unsafe.Pointer
	dUpPtrs       unsafe.Pointer
	dDownPtrs     unsafe.Pointer
	layerGatePtrs []unsafe.Pointer
	layerUpPtrs   []unsafe.Pointer
	layerDownPtrs []unsafe.Pointer

	decQV   q8Vec
	decQMid []q8Vec
	decGate []float32
	decUp   []float32
	decMid  []float32
	decDown []float32
	decOut  []float32
	decMaxK int
	workers int
}

func resolveQwen4HybridPinnedLayers(be compute.Backend, numLayers, numExperts int, tripleBytes, denseBytes int64) int {
	if numLayers <= 0 || numExperts <= 0 || tripleBytes <= 0 {
		return 0
	}
	if raw := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_PINNED_LAYERS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil {
			if n < 0 {
				return 0
			}
			if n > numLayers {
				return numLayers
			}
			return n
		}
	}
	total, free, ok := compute.DeviceMemoryInfo(be)
	if !ok || total < qwen4AllVRAMThresholdBytes {
		return 0
	}
	avail := free
	if avail <= 0 {
		avail = total
	}
	headroom := int64(2816) << 20
	if capH := total * 20 / 100; capH > 0 && headroom > capH {
		headroom = capH
	}
	reserve := denseBytes + headroom
	budget := avail - reserve
	layerBytes := int64(numExperts) * tripleBytes
	if budget < layerBytes {
		return 0
	}
	if budget >= int64(numLayers)*layerBytes {
		return numLayers
	}
	pinned := int(budget / layerBytes)
	if pinned > numLayers {
		pinned = numLayers
	}
	if pinned < numLayers && pinned > 2 && budget-int64(pinned)*layerBytes < 2*layerBytes {
		pinned -= 2
	}
	return pinned
}

func newQwen4HybridMoE(m *Model, be compute.Backend, denseBytes int64) (*qwen4HybridMoE, error) {
	if m == nil || be == nil {
		return nil, nil
	}
	ptrDev, ok := be.(compute.Inkling2ExpertPtrDevice)
	if !ok || ptrDev == nil {
		return nil, nil
	}
	numLayers := m.Cfg.NumLayers
	numExperts := m.Cfg.NumExperts
	if numLayers <= 0 || numExperts <= 0 {
		return nil, nil
	}
	sG := m.q4kw[qwen4MoeResolveName(m, "layers.0.mlp.experts.0.gate_proj.weight")]
	sU := m.q4kw[qwen4MoeResolveName(m, "layers.0.mlp.experts.0.up_proj.weight")]
	sD := m.q4kw[qwen4MoeResolveName(m, "layers.0.mlp.experts.0.down_proj.weight")]
	if sG == nil || sU == nil || sD == nil {
		return nil, nil
	}
	gRaw0, err := sG.materializeRaw()
	if err != nil {
		return nil, err
	}
	uRaw0, err := sU.materializeRaw()
	if err != nil {
		return nil, err
	}
	dRaw0, err := sD.materializeRaw()
	if err != nil {
		return nil, err
	}
	gateStride := len(gRaw0)
	upStride := len(uRaw0)
	downStride := len(dRaw0)
	tripleBytes := int64(gateStride + upStride + downStride)
	pinnedLayers := resolveQwen4HybridPinnedLayers(be, numLayers, numExperts, tripleBytes, denseBytes)

	workers := currentWorkerCount()
	if workers < 1 {
		workers = 1
	}
	h := &qwen4HybridMoE{
		be:           be,
		numLayers:    numLayers,
		numExperts:   numExperts,
		pinnedLayers: pinnedLayers,
		inter:        sG.out,
		hidden:       sG.in,
		vramLayers:   make([]qwen4VRAMLayerSlab, numLayers),
		cpuLayers:    make([]qwen4CPULayer, numLayers),
		workers:      workers,
	}

	cleanup := func() {
		h.Close()
	}

	for l := 0; l < pinnedLayers; l++ {
		lp := fmt.Sprintf("layers.%d.", l)
		gBuf := make([]byte, numExperts*gateStride)
		uBuf := make([]byte, numExperts*upStride)
		dBuf := make([]byte, numExperts*downStride)
		var firstErr error
		var errMu sync.Mutex
		parFor(numExperts, workers, func(lo, hi int) {
			for e := lo; e < hi; e++ {
				ep := fmt.Sprintf("%smlp.experts.%d.", lp, e)
				gQt := m.q4kw[qwen4MoeResolveName(m, ep+"gate_proj.weight")]
				uQt := m.q4kw[qwen4MoeResolveName(m, ep+"up_proj.weight")]
				dQt := m.q4kw[qwen4MoeResolveName(m, ep+"down_proj.weight")]
				if gQt == nil || uQt == nil || dQt == nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("qwen4moe hybrid: missing expert layer=%d eid=%d", l, e)
					}
					errMu.Unlock()
					return
				}
				gr, e1 := gQt.materializeRaw()
				ur, e2 := uQt.materializeRaw()
				dr, e3 := dQt.materializeRaw()
				if e1 != nil || e2 != nil || e3 != nil || len(gr) != gateStride || len(ur) != upStride || len(dr) != downStride {
					errMu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("qwen4moe hybrid: materialize layer=%d eid=%d failed: %v %v %v", l, e, e1, e2, e3)
					}
					errMu.Unlock()
					return
				}
				copy(gBuf[e*gateStride:(e+1)*gateStride], gr)
				copy(uBuf[e*upStride:(e+1)*upStride], ur)
				copy(dBuf[e*downStride:(e+1)*downStride], dr)
			}
		})
		if firstErr != nil {
			cleanup()
			return nil, firstErr
		}
		gT := be.Upload(compute.NewQ4K(compute.Default(), []int{numExperts * sG.out, sG.in}, gBuf), compute.Q4_K)
		uT := be.Upload(compute.NewQ4K(compute.Default(), []int{numExperts * sU.out, sU.in}, uBuf), compute.Q4_K)
		dT := be.Upload(compute.NewQ4K(compute.Default(), []int{numExperts * sD.out, sD.in}, dBuf), compute.Q4_K)
		h.vramLayers[l] = qwen4VRAMLayerSlab{
			gate:       gT,
			up:         uT,
			down:       dT,
			gatePtr:    ptrDev.Ink2TensorBasePtr(gT),
			upPtr:      ptrDev.Ink2TensorBasePtr(uT),
			downPtr:    ptrDev.Ink2TensorBasePtr(dT),
			gateStride: gateStride,
			upStride:   upStride,
			downStride: downStride,
		}
	}

	mappedOps, _ := be.(compute.Qwen4MoeKernelOps)
	for l := pinnedLayers; l < numLayers; l++ {
		lp := fmt.Sprintf("layers.%d.", l)
		if mappedOps != nil {
			gHost, gDev, e1 := mappedOps.Qwen4MoeAllocMappedHost(numExperts * gateStride)
			uHost, uDev, e2 := mappedOps.Qwen4MoeAllocMappedHost(numExperts * upStride)
			dHost, dDev, e3 := mappedOps.Qwen4MoeAllocMappedHost(numExperts * downStride)
			if e1 == nil && e2 == nil && e3 == nil {
				h.mappedHostPtrs = append(h.mappedHostPtrs, gHost, uHost, dHost)
				gSlice := unsafe.Slice((*byte)(gHost), numExperts*gateStride)
				uSlice := unsafe.Slice((*byte)(uHost), numExperts*upStride)
				dSlice := unsafe.Slice((*byte)(dHost), numExperts*downStride)
				var firstErr error
				var errMu sync.Mutex
				parFor(numExperts, workers, func(lo, hi int) {
					for e := lo; e < hi; e++ {
						ep := fmt.Sprintf("%smlp.experts.%d.", lp, e)
						gQt := m.q4kw[qwen4MoeResolveName(m, ep+"gate_proj.weight")]
						uQt := m.q4kw[qwen4MoeResolveName(m, ep+"up_proj.weight")]
						dQt := m.q4kw[qwen4MoeResolveName(m, ep+"down_proj.weight")]
						if gQt == nil || uQt == nil || dQt == nil {
							errMu.Lock()
							if firstErr == nil {
								firstErr = fmt.Errorf("qwen4moe hybrid: missing mapped expert layer=%d eid=%d", l, e)
							}
							errMu.Unlock()
							return
						}
						gr, re1 := gQt.materializeRaw()
						ur, re2 := uQt.materializeRaw()
						dr, re3 := dQt.materializeRaw()
						if re1 != nil || re2 != nil || re3 != nil || len(gr) != gateStride || len(ur) != upStride || len(dr) != downStride {
							errMu.Lock()
							if firstErr == nil {
								firstErr = fmt.Errorf("qwen4moe hybrid: mapped materialize layer=%d eid=%d failed: %v %v %v", l, e, re1, re2, re3)
							}
							errMu.Unlock()
							return
						}
						copy(gSlice[e*gateStride:(e+1)*gateStride], gr)
						copy(uSlice[e*upStride:(e+1)*upStride], ur)
						copy(dSlice[e*downStride:(e+1)*downStride], dr)
					}
				})
				if firstErr != nil {
					cleanup()
					return nil, firstErr
				}
				h.vramLayers[l] = qwen4VRAMLayerSlab{
					gatePtr:    gDev,
					upPtr:      uDev,
					downPtr:    dDev,
					gateStride: gateStride,
					upStride:   upStride,
					downStride: downStride,
					isMapped:   true,
				}
				continue
			}
			mappedOps.Qwen4MoeFreeMappedHost(gHost)
			mappedOps.Qwen4MoeFreeMappedHost(uHost)
			mappedOps.Qwen4MoeFreeMappedHost(dHost)
		}
		exps := make([]qwen4CPUExpert, numExperts)
		var firstErr error
		var errMu sync.Mutex
		parFor(numExperts, workers, func(lo, hi int) {
			for e := lo; e < hi; e++ {
				ep := fmt.Sprintf("%smlp.experts.%d.", lp, e)
				gQt := m.q4kw[qwen4MoeResolveName(m, ep+"gate_proj.weight")]
				uQt := m.q4kw[qwen4MoeResolveName(m, ep+"up_proj.weight")]
				dQt := m.q4kw[qwen4MoeResolveName(m, ep+"down_proj.weight")]
				if gQt == nil || uQt == nil || dQt == nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("qwen4moe hybrid: missing cpu expert layer=%d eid=%d", l, e)
					}
					errMu.Unlock()
					return
				}
				gr, e1 := gQt.materializeRaw()
				ur, e2 := uQt.materializeRaw()
				dr, e3 := dQt.materializeRaw()
				if e1 != nil || e2 != nil || e3 != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("qwen4moe hybrid: cpu materialize layer=%d eid=%d: %v %v %v", l, e, e1, e2, e3)
					}
					errMu.Unlock()
					return
				}
				exps[e] = qwen4CPUExpert{
					gate:     gr,
					up:       ur,
					down:     dr,
					inter:    gQt.out,
					hidden:   gQt.in,
					nblkIn:   gQt.nblk,
					nblkDown: dQt.nblk,
				}
			}
		})
		if firstErr != nil {
			cleanup()
			return nil, firstErr
		}
		h.cpuLayers[l] = qwen4CPULayer{experts: exps}
	}

	if pinnedLayers == numLayers {
		if err := h.buildAllVRAMPtrTables(); err != nil {
			cleanup()
			return nil, err
		}
	}

	return h, nil
}

func (h *qwen4HybridMoE) buildAllVRAMPtrTables() error {
	if h == nil || h.pinnedLayers != h.numLayers || h.numLayers <= 0 || h.numExperts <= 0 {
		return nil
	}
	total := h.numLayers * h.numExperts
	gFlat := make([]unsafe.Pointer, total)
	uFlat := make([]unsafe.Pointer, total)
	dFlat := make([]unsafe.Pointer, total)
	for l := 0; l < h.numLayers; l++ {
		sl := &h.vramLayers[l]
		if sl.isMapped || sl.gatePtr == nil || sl.upPtr == nil || sl.downPtr == nil {
			return nil
		}
		rowBase := l * h.numExperts
		for e := 0; e < h.numExperts; e++ {
			gFlat[rowBase+e] = unsafe.Add(sl.gatePtr, e*sl.gateStride)
			uFlat[rowBase+e] = unsafe.Add(sl.upPtr, e*sl.upStride)
			dFlat[rowBase+e] = unsafe.Add(sl.downPtr, e*sl.downStride)
		}
	}
	h.flatGatePtrs = gFlat
	h.flatUpPtrs = uFlat
	h.flatDownPtrs = dFlat
	h.allVRAM = true

	fastOps, ok := h.be.(compute.Qwen4MoeDecodeFastOps)
	if !ok || fastOps == nil {
		return nil
	}
	dG, err := fastOps.Qwen4MoeAllocPtrTable(gFlat)
	if err != nil {
		return err
	}
	dU, err := fastOps.Qwen4MoeAllocPtrTable(uFlat)
	if err != nil {
		fastOps.Qwen4MoeFreePtrTable(dG)
		return err
	}
	dD, err := fastOps.Qwen4MoeAllocPtrTable(dFlat)
	if err != nil {
		fastOps.Qwen4MoeFreePtrTable(dG)
		fastOps.Qwen4MoeFreePtrTable(dU)
		return err
	}
	h.dGatePtrs = dG
	h.dUpPtrs = dU
	h.dDownPtrs = dD
	ptrBytes := int(unsafe.Sizeof(unsafe.Pointer(nil)))
	layerBytes := h.numExperts * ptrBytes
	h.layerGatePtrs = make([]unsafe.Pointer, h.numLayers)
	h.layerUpPtrs = make([]unsafe.Pointer, h.numLayers)
	h.layerDownPtrs = make([]unsafe.Pointer, h.numLayers)
	for l := 0; l < h.numLayers; l++ {
		off := l * layerBytes
		h.layerGatePtrs[l] = unsafe.Add(dG, off)
		h.layerUpPtrs[l] = unsafe.Add(dU, off)
		h.layerDownPtrs[l] = unsafe.Add(dD, off)
	}
	return nil
}

func (h *qwen4HybridMoE) isAllVRAM() bool {
	return h != nil && h.allVRAM && h.pinnedLayers == h.numLayers
}

func (h *qwen4HybridMoE) hasDevicePtrTables() bool {
	return h.isAllVRAM() && h.dGatePtrs != nil && h.dUpPtrs != nil && h.dDownPtrs != nil && len(h.layerGatePtrs) == h.numLayers
}

func (h *qwen4HybridMoE) allVRAMPtrTables(layer int) (gate, up, down unsafe.Pointer, ok bool) {
	if !h.hasDevicePtrTables() || layer < 0 || layer >= h.numLayers {
		return nil, nil, nil, false
	}
	return h.layerGatePtrs[layer], h.layerUpPtrs[layer], h.layerDownPtrs[layer], true
}

func (h *qwen4HybridMoE) Close() {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if fastOps, ok := h.be.(compute.Qwen4MoeDecodeFastOps); ok && fastOps != nil {
		if h.dGatePtrs != nil {
			fastOps.Qwen4MoeFreePtrTable(h.dGatePtrs)
		}
		if h.dUpPtrs != nil {
			fastOps.Qwen4MoeFreePtrTable(h.dUpPtrs)
		}
		if h.dDownPtrs != nil {
			fastOps.Qwen4MoeFreePtrTable(h.dDownPtrs)
		}
	}
	h.dGatePtrs = nil
	h.dUpPtrs = nil
	h.dDownPtrs = nil
	h.layerGatePtrs = nil
	h.layerUpPtrs = nil
	h.layerDownPtrs = nil
	h.flatGatePtrs = nil
	h.flatUpPtrs = nil
	h.flatDownPtrs = nil
	h.allVRAM = false
	for i := range h.vramLayers {
		sl := &h.vramLayers[i]
		if sl.gatePtr != nil {
			if !sl.isMapped {
				h.be.Free(sl.gate)
				h.be.Free(sl.up)
				h.be.Free(sl.down)
			}
			sl.gatePtr = nil
			sl.upPtr = nil
			sl.downPtr = nil
		}
	}
	if mappedOps, ok := h.be.(compute.Qwen4MoeKernelOps); ok && mappedOps != nil {
		if len(h.mappedHostPtrs) > 0 {
			mappedOps.Qwen4MoeLRUClose()
		}
		for _, p := range h.mappedHostPtrs {
			mappedOps.Qwen4MoeFreeMappedHost(p)
		}
	}
	h.mappedHostPtrs = nil
	h.vramLayers = nil
	h.cpuLayers = nil
}

func (h *qwen4HybridMoE) isVRAMLayer(layer int) bool {
	return h != nil && layer >= 0 && layer < len(h.vramLayers) && h.vramLayers[layer].gatePtr != nil
}

func (h *qwen4HybridMoE) ensureDecodeScratch(k int) {
	if k <= h.decMaxK {
		return
	}
	h.decMaxK = k
	h.decQMid = make([]q8Vec, k)
	h.decGate = make([]float32, k*h.inter)
	h.decUp = make([]float32, k*h.inter)
	h.decMid = make([]float32, k*h.inter)
	h.decDown = make([]float32, k*h.hidden)
	h.decOut = make([]float32, h.hidden)
}

func qwen4CPUQ4KDotRange(raw []byte, nblk int, qv q8Vec, x []float32, y []float32, lo, hi int, useInt8 bool, IS, SS []int32, fbuf []float32) {
	rowBytes := nblk * q4kBlockBytes
	if useInt8 {
		for o := lo; o < hi; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			q4kReduceRow(row, nblk, qv.q, IS, SS)
			y[o] = q4kCombineRow(row, nblk, qv.d, IS, SS)
		}
		return
	}
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes : (o+1)*rowBytes]
		var sum float32
		for b := 0; b < nblk; b++ {
			q4kDequantSuperBlock(fbuf, row[b*q4kBlockBytes:(b+1)*q4kBlockBytes])
			xb := x[b*qkK : (b+1)*qkK]
			for i := 0; i < qkK; i++ {
				sum += fbuf[i] * xb[i]
			}
		}
		y[o] = sum
	}
}

func (h *qwen4HybridMoE) runOffloadedDecodeCPU(layer int, route Qwen4MoeRouteDecision, x []float32) []float32 {
	k := len(route.ExpertIDs)
	if k == 0 || layer < 0 || layer >= len(h.cpuLayers) || len(h.cpuLayers[layer].experts) == 0 {
		return make([]float32, h.hidden)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.ensureDecodeScratch(k)
	exps := h.cpuLayers[layer].experts
	inter := h.inter
	hidden := h.hidden
	useInt8 := q4kSDOTEnabled() && hidden%qBlk == 0 && inter%qBlk == 0
	var qv q8Vec
	if useInt8 {
		qv = quantizeVecQ8Into(&h.decQV, x[:hidden])
	}

	totalGU := k * inter
	parFor(totalGU, h.workers, func(lo, hi int) {
		var IS, SS []int32
		var fbuf []float32
		if useInt8 {
			IS = make([]int32, (hidden/qkK)*8)
			SS = make([]int32, (hidden/qkK)*8)
		} else {
			fbuf = make([]float32, qkK)
		}
		for pos := lo; pos < hi; {
			slot := pos / inter
			rowLo := pos % inter
			rowHi := inter
			if rem := hi - pos; rowLo+rem < rowHi {
				rowHi = rowLo + rem
			}
			exp := &exps[route.ExpertIDs[slot]]
			gDst := h.decGate[slot*inter : (slot+1)*inter]
			uDst := h.decUp[slot*inter : (slot+1)*inter]
			mDst := h.decMid[slot*inter : (slot+1)*inter]
			qwen4CPUQ4KDotRange(exp.gate, exp.nblkIn, qv, x, gDst, rowLo, rowHi, useInt8, IS, SS, fbuf)
			qwen4CPUQ4KDotRange(exp.up, exp.nblkIn, qv, x, uDst, rowLo, rowHi, useInt8, IS, SS, fbuf)
			for r := rowLo; r < rowHi; r++ {
				mDst[r] = silu(gDst[r]) * uDst[r]
			}
			pos += rowHi - rowLo
		}
	})

	if useInt8 {
		for slot := 0; slot < k; slot++ {
			h.decQMid[slot] = quantizeVecQ8Into(&h.decQMid[slot], h.decMid[slot*inter:(slot+1)*inter])
		}
	}

	totalDown := k * hidden
	parFor(totalDown, h.workers, func(lo, hi int) {
		var IS, SS []int32
		var fbuf []float32
		if useInt8 {
			IS = make([]int32, (inter/qkK)*8)
			SS = make([]int32, (inter/qkK)*8)
		} else {
			fbuf = make([]float32, qkK)
		}
		for pos := lo; pos < hi; {
			slot := pos / hidden
			rowLo := pos % hidden
			rowHi := hidden
			if rem := hi - pos; rowLo+rem < rowHi {
				rowHi = rowLo + rem
			}
			exp := &exps[route.ExpertIDs[slot]]
			dDst := h.decDown[slot*hidden : (slot+1)*hidden]
			var qm q8Vec
			if useInt8 {
				qm = h.decQMid[slot]
			}
			qwen4CPUQ4KDotRange(exp.down, exp.nblkDown, qm, h.decMid[slot*inter:(slot+1)*inter], dDst, rowLo, rowHi, useInt8, IS, SS, fbuf)
			pos += rowHi - rowLo
		}
	})

	out := h.decOut[:hidden]
	for d := 0; d < hidden; d++ {
		var acc float32
		for slot := 0; slot < k; slot++ {
			acc += route.Weights[slot] * h.decDown[slot*hidden+d]
		}
		out[d] = acc
	}
	return out
}

func (h *qwen4HybridMoE) runOffloadedPrefillCPU(layer int, eids []int, byExpert map[int][]qwen4ExpertAssign, X []float32, P int) []float32 {
	out := make([]float32, P*h.hidden)
	if len(eids) == 0 || layer < 0 || layer >= len(h.cpuLayers) || len(h.cpuLayers[layer].experts) == 0 {
		return out
	}
	exps := h.cpuLayers[layer].experts
	inter := h.inter
	hidden := h.hidden
	useInt8 := q4kSDOTEnabled() && hidden%qBlk == 0 && inter%qBlk == 0

	var qvs []q8Vec
	if useInt8 {
		qvs = make([]q8Vec, P)
		parFor(P, h.workers, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				qvs[t] = quantizeVecQ8(X[t*hidden : (t+1)*hidden])
			}
		})
	}

	nw := h.workers
	if nw > len(eids) {
		nw = len(eids)
	}
	if nw < 1 {
		nw = 1
	}
	partials := make([][]float32, nw)
	var wg sync.WaitGroup
	wg.Add(nw)
	for w := 0; w < nw; w++ {
		wid := w
		lo := (wid * len(eids)) / nw
		hi := ((wid + 1) * len(eids)) / nw
		go func() {
			defer wg.Done()
			localOut := make([]float32, P*hidden)
			partials[wid] = localOut
			var ISIn, SSIn, ISDown, SSDown []int32
			var fbuf []float32
			if useInt8 {
				ISIn = make([]int32, (hidden/qkK)*8)
				SSIn = make([]int32, (hidden/qkK)*8)
				ISDown = make([]int32, (inter/qkK)*8)
				SSDown = make([]int32, (inter/qkK)*8)
			} else {
				fbuf = make([]float32, qkK)
			}
			var gBuf, uBuf, mBuf, dBuf []float32
			var qmBuf []q8Vec
			for idx := lo; idx < hi; idx++ {
				eid := eids[idx]
				list := byExpert[eid]
				k := len(list)
				if k == 0 {
					continue
				}
				exp := &exps[eid]
				if cap(gBuf) < k*inter {
					gBuf = make([]float32, k*inter)
					uBuf = make([]float32, k*inter)
					mBuf = make([]float32, k*inter)
					dBuf = make([]float32, k*hidden)
					qmBuf = make([]q8Vec, k)
				}
				gSl := gBuf[:k*inter]
				uSl := uBuf[:k*inter]
				mSl := mBuf[:k*inter]
				dSl := dBuf[:k*hidden]

				inRowBytes := exp.nblkIn * q4kBlockBytes
				if useInt8 {
					for o := 0; o < inter; o++ {
						gRow := exp.gate[o*inRowBytes : (o+1)*inRowBytes]
						uRow := exp.up[o*inRowBytes : (o+1)*inRowBytes]
						for j, a := range list {
							qv := qvs[a.tok]
							q4kReduceRow(gRow, exp.nblkIn, qv.q, ISIn, SSIn)
							gVal := q4kCombineRow(gRow, exp.nblkIn, qv.d, ISIn, SSIn)
							q4kReduceRow(uRow, exp.nblkIn, qv.q, ISIn, SSIn)
							uVal := q4kCombineRow(uRow, exp.nblkIn, qv.d, ISIn, SSIn)
							mSl[j*inter+o] = silu(gVal) * uVal
						}
					}
					for j := 0; j < k; j++ {
						qmBuf[j] = quantizeVecQ8Into(&qmBuf[j], mSl[j*inter:(j+1)*inter])
					}
					downRowBytes := exp.nblkDown * q4kBlockBytes
					for o := 0; o < hidden; o++ {
						dRow := exp.down[o*downRowBytes : (o+1)*downRowBytes]
						for j, a := range list {
							qm := qmBuf[j]
							q4kReduceRow(dRow, exp.nblkDown, qm.q, ISDown, SSDown)
							v := q4kCombineRow(dRow, exp.nblkDown, qm.d, ISDown, SSDown)
							localOut[a.tok*hidden+o] += a.w * v
						}
					}
				} else {
					for j, a := range list {
						xt := X[a.tok*hidden : (a.tok+1)*hidden]
						gRowOut := gSl[j*inter : (j+1)*inter]
						uRowOut := uSl[j*inter : (j+1)*inter]
						mRowOut := mSl[j*inter : (j+1)*inter]
						dRowOut := dSl[j*hidden : (j+1)*hidden]
						qwen4CPUQ4KDotRange(exp.gate, exp.nblkIn, q8Vec{}, xt, gRowOut, 0, inter, false, nil, nil, fbuf)
						qwen4CPUQ4KDotRange(exp.up, exp.nblkIn, q8Vec{}, xt, uRowOut, 0, inter, false, nil, nil, fbuf)
						for o := 0; o < inter; o++ {
							mRowOut[o] = silu(gRowOut[o]) * uRowOut[o]
						}
						qwen4CPUQ4KDotRange(exp.down, exp.nblkDown, q8Vec{}, mRowOut, dRowOut, 0, hidden, false, nil, nil, fbuf)
						dst := localOut[a.tok*hidden : (a.tok+1)*hidden]
						for o := 0; o < hidden; o++ {
							dst[o] += a.w * dRowOut[o]
						}
					}
				}
			}
		}()
	}
	wg.Wait()
	for _, pOut := range partials {
		for i, v := range pOut {
			out[i] += v
		}
	}
	return out
}

func (m *Model) ensureQwen4HybridMoE(be compute.Backend) *qwen4HybridMoE {
	if m == nil || be == nil {
		return nil
	}
	mu := m.qwen4ExpertLock()
	mu.Lock()
	defer mu.Unlock()
	if m.qwen4HybridMoE != nil && m.qwen4HybridMoE.be == be {
		return m.qwen4HybridMoE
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
	h, err := newQwen4HybridMoE(m, be, denseBytes)
	if err != nil || h == nil {
		return nil
	}
	if m.qwen4HybridMoE != nil {
		m.qwen4HybridMoE.Close()
	}
	m.qwen4HybridMoE = h
	return h
}
