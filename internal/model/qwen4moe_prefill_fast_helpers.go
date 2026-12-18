package model

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

type qwen4QSAIndexerGPUState struct {
	enabled      bool
	ratio        int
	budget       int
	idxNHeads    int
	idxHDim      int
	hasFusedQK   bool
	qkW          compute.Tensor
	qW           compute.Tensor
	kW           compute.Tensor
	qNormW       compute.Tensor
	kNormW       compute.Tensor
	rawIdxKCache compute.Tensor
	poolKCache   compute.Tensor
	dIdxKBatch   compute.Tensor
	dIdxQBatch   compute.Tensor
	dIdxQKBatch  compute.Tensor
	capPos       int
	capBatchP    int
	indexedPos   int
}

type qwen4FastPrefillState struct {
	capP               int
	pQBufBatch         compute.Tensor
	pGateBufBatch      compute.Tensor
	pActF16            compute.Tensor
	pTopIDs            compute.Tensor
	pExpW              compute.Tensor
	capTopPairs        int
	indexers           []qwen4QSAIndexerGPUState
	layerPrefetchTried bool
	layerPrefetchReady bool
}

var qwen4FastPrefillMap sync.Map

func qwen4GetFastPrefillState(g *qwen4MoeGPUSession) *qwen4FastPrefillState {
	if g == nil {
		return nil
	}
	if v, ok := qwen4FastPrefillMap.Load(g); ok {
		return v.(*qwen4FastPrefillState)
	}
	st := &qwen4FastPrefillState{
		indexers: make([]qwen4QSAIndexerGPUState, len(g.layers)),
	}
	actual, _ := qwen4FastPrefillMap.LoadOrStore(g, st)
	return actual.(*qwen4FastPrefillState)
}

func qwen4ReleaseFastPrefillState(g *qwen4MoeGPUSession) {
	if g == nil {
		return
	}
	qwen4FastPrefillMap.Delete(g)
}

type qwen4PrefillArenaKey struct {
	m  *Model
	be compute.Backend
}

type qwen4PrefillArena struct {
	bufs          *qwen4GPUPrefillBufs
	fastCapP      int
	pQBufBatch    compute.Tensor
	pGateBufBatch compute.Tensor
	pActF16       compute.Tensor
	owned         []compute.Tensor
	embedHost     []float32
}

type qwen4PrefillPoolEntry struct {
	mu     sync.Mutex
	warmed bool
	free   []*qwen4PrefillArena
}

var qwen4PrefillArenaPools sync.Map

func qwen4GetPrefillPool(m *Model, be compute.Backend) *qwen4PrefillPoolEntry {
	if m == nil || be == nil {
		return nil
	}
	key := qwen4PrefillArenaKey{m: m, be: be}
	if v, ok := qwen4PrefillArenaPools.Load(key); ok {
		return v.(*qwen4PrefillPoolEntry)
	}
	entry := &qwen4PrefillPoolEntry{}
	actual, _ := qwen4PrefillArenaPools.LoadOrStore(key, entry)
	return actual.(*qwen4PrefillPoolEntry)
}

func (a *qwen4PrefillArena) replaceOwnedTensor(be compute.Backend, oldT, newT compute.Tensor) {
	if a == nil {
		return
	}
	if oldT.Buf() != nil && be != nil {
		for i, t := range a.owned {
			if t.Buf() == oldT.Buf() {
				be.Free(t)
				a.owned[i] = newT
				return
			}
		}
		be.Free(oldT)
	}
	a.owned = append(a.owned, newT)
}

func (a *qwen4PrefillArena) freeAll(be compute.Backend) {
	if a == nil || be == nil {
		return
	}
	for _, t := range a.owned {
		if t.Buf() != nil {
			be.Free(t)
		}
	}
	a.owned = nil
	a.bufs = nil
	a.fastCapP = 0
	a.pQBufBatch = compute.Tensor{}
	a.pGateBufBatch = compute.Tensor{}
	a.pActF16 = compute.Tensor{}
}

func (g *qwen4MoeGPUSession) acquirePrefillArena() *qwen4PrefillArena {
	if g.prefillArena != nil {
		return g.prefillArena
	}
	if g.s != nil && g.s.M != nil {
		if pool := qwen4GetPrefillPool(g.s.M, g.be); pool != nil {
			pool.mu.Lock()
			if n := len(pool.free); n > 0 {
				a := pool.free[n-1]
				pool.free = pool.free[:n-1]
				pool.mu.Unlock()
				g.prefillArena = a
				g.prefillBufs = a.bufs
				return a
			}
			pool.mu.Unlock()
		}
	}
	a := &qwen4PrefillArena{}
	g.prefillArena = a
	return a
}

func ReclaimIdleQwen4PrefillArenas(m *Model, be compute.Backend) int {
	pool := qwen4GetPrefillPool(m, be)
	if pool == nil {
		return 0
	}
	pool.mu.Lock()
	idle := pool.free
	pool.free = nil
	pool.mu.Unlock()
	for _, a := range idle {
		a.freeAll(be)
	}
	return len(idle)
}

func (g *qwen4MoeGPUSession) releasePrefillArenaIfConstrained() {
	if g == nil || g.prefillArena == nil {
		return
	}
	if total, _, ok := compute.DeviceMemoryInfo(g.be); ok && total > 0 && total < qwen4AllVRAMThresholdBytes {
		g.releasePrefillArena()
	}
}

func (g *qwen4MoeGPUSession) releasePrefillArena() {
	a := g.prefillArena
	if a == nil {
		return
	}
	g.prefillArena = nil
	g.prefillBufs = nil
	forceReclaim := false
	forceRetain := false
	if lp := LiveQwen4Policy(); lp.PrefillArenaReclaimIdle != nil {
		if *lp.PrefillArenaReclaimIdle {
			forceReclaim = true
		} else {
			forceRetain = true
		}
	}
	constrainedVRAM := false
	if !forceRetain {
		if forceReclaim {
			constrainedVRAM = true
		} else if total, _, ok := compute.DeviceMemoryInfo(g.be); ok && total > 0 && total < qwen4AllVRAMThresholdBytes {
			constrainedVRAM = true
		}
	}
	if !constrainedVRAM && g.s != nil && g.s.M != nil {
		if pool := qwen4GetPrefillPool(g.s.M, g.be); pool != nil {
			pool.mu.Lock()
			if len(pool.free) < 2 {
				pool.free = append(pool.free, a)
				pool.mu.Unlock()
				return
			}
			pool.mu.Unlock()
		}
	}
	a.freeAll(g.be)
	if fastOps, ok := g.be.(compute.Qwen4MoePrefillFastOps); ok && fastOps != nil {
		fastOps.Qwen4MoeLayerPrefillPrefetchClose()
		if st := qwen4GetFastPrefillState(g); st != nil {
			st.layerPrefetchTried = false
			st.layerPrefetchReady = false
		}
	}
	if forceReclaim && g.s != nil && g.s.M != nil {
		ReclaimIdleQwen4PrefillArenas(g.s.M, g.be)
	}
}

var qwen4SparseQSAPrefillMode atomic.Int32

func SetQwen4SparseQSAPrefillMode(enabled *bool) {
	if enabled == nil {
		qwen4SparseQSAPrefillMode.Store(0)
	} else if *enabled {
		qwen4SparseQSAPrefillMode.Store(1)
	} else {
		qwen4SparseQSAPrefillMode.Store(-1)
	}
}

func resolveQwen4SparseQSAPrefill(totalSeqLen int) bool {
	if raw := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_QSA_SPARSE")); raw != "" {
		switch strings.ToLower(raw) {
		case "0", "false", "off":
			return false
		case "1", "true", "on":
			return true
		}
	}
	switch qwen4SparseQSAPrefillMode.Load() {
	case 1:
		return true
	case -1:
		return false
	}
	return totalSeqLen > 32768
}

func shouldUseQwen4WeightStationaryPrefill(totalTokens, panelCap int, isAllVRAM ...bool) bool {
	if totalTokens <= panelCap || panelCap <= 0 {
		return false
	}
	raw := strings.TrimSpace(strings.ToLower(os.Getenv("TRANTOR_QWEN4_WEIGHT_STATIONARY")))
	if raw == "1" || raw == "true" || raw == "on" {
		return true
	}
	if raw == "0" || raw == "false" || raw == "off" {
		return false
	}
	if len(isAllVRAM) > 0 && isAllVRAM[0] {
		return false
	}
	return true
}

func (g *qwen4MoeGPUSession) allocArenaZeroChecked(a *qwen4PrefillArena, shape []int, label string) (compute.Tensor, error) {
	t, err := g.allocZeroDetached(shape, label)
	if err != nil {
		return compute.Tensor{}, err
	}
	a.owned = append(a.owned, t)
	return t, nil
}

func (g *qwen4MoeGPUSession) allocArenaZero(a *qwen4PrefillArena, shape []int, label string) compute.Tensor {
	t, err := g.allocArenaZeroChecked(a, shape, label)
	if err != nil {
		panic(err)
	}
	return t
}

func qwen4CanReusePrefillAct(prev, cur compute.Dtype) bool {
	return (prev == compute.F16 && cur == compute.F16) || (prev == compute.Q8_0 && cur == compute.Q8_0)
}

func qwen4SafePrefillPanelCap(be compute.Backend) int {
	safeCap := qwen4GPUPrefillMaxPanelCap
	if be != nil {
		if total, free, ok := compute.DeviceMemoryInfo(be); ok {
			if total > 0 && total < qwen4AllVRAMThresholdBytes {
				if free >= (3072 << 20) {
					safeCap = qwen4GPUPrefillMaxPanelCap
				} else if free >= (2200 << 20) {
					safeCap = qwen4GPUPrefillFastPanelCap
				} else {
					safeCap = qwen4GPUPrefillPanelCap
				}
			} else if free < (2048 << 20) {
				safeCap = qwen4GPUPrefillFastPanelCap
			}
		}
	}
	return safeCap
}

func resolveQwen4FastPanelCap(be compute.Backend, totalTokens int) int {
	safeCap := qwen4SafePrefillPanelCap(be)
	if lp := LiveQwen4Policy(); lp.PrefillPanelCap > 0 {
		n := lp.PrefillPanelCap
		if n < 64 {
			n = 64
		}
		if n > safeCap {
			n = safeCap
		}
		return n
	}
	if raw := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_PREFILL_PANEL_CAP")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			if n < 64 {
				n = 64
			}
			if n > safeCap {
				n = safeCap
			}
			return n
		}
	}
	panelCap := qwen4GPUPrefillFastPanelCap
	if be != nil {
		if total, free, ok := compute.DeviceMemoryInfo(be); ok {
			if total > 0 && total < qwen4AllVRAMThresholdBytes {
				panelCap = safeCap
				if totalTokens > 0 && totalTokens < panelCap {
					bucket := 64
					for bucket < totalTokens && bucket < panelCap {
						bucket <<= 1
					}
					if bucket > panelCap {
						bucket = panelCap
					}
					panelCap = bucket
				}
				return panelCap
			}
			if totalTokens > panelCap && free >= (2048<<20) {
				panelCap = qwen4GPUPrefillMaxPanelCap
			}
		}
	}
	return panelCap
}

func (g *qwen4MoeGPUSession) replaceOwnedTensor(oldT, newT compute.Tensor) {
	if oldT.Buf() != nil {
		for i := range g.owned {
			if g.owned[i].Buf() == oldT.Buf() {
				g.be.Free(oldT)
				g.owned[i] = newT
				return
			}
		}
		g.be.Free(oldT)
	}
	g.owned = append(g.owned, newT)
}

func (g *qwen4MoeGPUSession) ensureQSACapacity(needPos int) error {
	if needPos <= g.maxPos {
		return nil
	}
	limit := g.maxPosLimit
	if limit <= 0 && g.s != nil && g.s.M != nil && g.s.M.Cfg.MaxPositionEmbeddings > 0 {
		limit = g.s.M.Cfg.MaxPositionEmbeddings
	}
	if limit > 0 && needPos > limit {
		return fmt.Errorf("qwen4moe gpu: QSA needPos %d exceeds maxPos limit %d", needPos, limit)
	}
	newMax := qwen4NextQSAMaxPos(g.maxPos, needPos, limit, g.be)
	var growBytes int64
	for l := range g.layers {
		if g.layers[l].kind != "full_attention" {
			continue
		}
		lp := &g.params.Layers[l]
		kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
		growBytes += int64(newMax) * int64(kvDim) * 2 * 4
	}
	if g.s != nil {
		qwen4EnsureHeadroomOrShrinkLRU(g.s.M, g.be, g.ops, g.hybrid, growBytes)
	}
	st := qwen4GetFastPrefillState(g)
	for l := range g.layers {
		gl := &g.layers[l]
		if gl.kind != "full_attention" {
			continue
		}
		lp := &g.params.Layers[l]
		kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
		newCount := newMax * kvDim
		newK, err := g.allocZeroDetached([]int{newCount}, "qwen4-qsa-kcache-grow")
		if err != nil {
			return err
		}
		newV, err := g.allocZeroDetached([]int{newCount}, "qwen4-qsa-vcache-grow")
		if err != nil {
			g.be.Free(newK)
			return err
		}
		if gl.qsaCurPos > 0 {
			if err := g.ops.Qwen4MoeCopySlice(gl.qsaKCache, 0, newK, 0, gl.qsaCurPos*kvDim); err != nil {
				g.be.Free(newK)
				g.be.Free(newV)
				return err
			}
			if err := g.ops.Qwen4MoeCopySlice(gl.qsaVCache, 0, newV, 0, gl.qsaCurPos*kvDim); err != nil {
				g.be.Free(newK)
				g.be.Free(newV)
				return err
			}
		}
		oldK, oldV := gl.qsaKCache, gl.qsaVCache
		gl.qsaKCache = newK
		gl.qsaVCache = newV
		g.replaceOwnedTensor(oldK, newK)
		g.replaceOwnedTensor(oldV, newV)
		if st != nil && l < len(st.indexers) && st.indexers[l].enabled {
			if err := g.growIndexerLayer(st, l, newMax); err != nil {
				return err
			}
		}
	}
	g.maxPos = newMax
	if qwen4GraphOwner == g {
		g.ops.Qwen4MoeGraphReset()
		qwen4GraphOwner = nil
	}
	g.graphReady = false
	return nil
}

func (g *qwen4MoeGPUSession) ensureIndexerLayer(st *qwen4FastPrefillState, l int) *qwen4QSAIndexerGPUState {
	if st == nil || l < 0 || l >= len(st.indexers) {
		return nil
	}
	idx := &st.indexers[l]
	if idx.capPos > 0 {
		return idx
	}
	lp := &g.params.Layers[l]
	if lp.QSA == nil {
		return nil
	}
	ip := lp.QSA.Indexer
	if ip.IndexNHeads <= 0 || ip.IndexHeadDim <= 0 {
		return nil
	}
	hasFused := ip.QKProjName != ""
	hasSplit := ip.QProjName != "" && ip.KProjName != ""
	if !hasFused && !hasSplit {
		return nil
	}
	ratio := ip.CompressRatio
	if ratio <= 0 {
		ratio = 4
	}
	budget := ip.Budget
	if budget <= 0 {
		budget = qwen4DefaultQSABudget
	}
	qDim := ip.IndexNHeads * ip.IndexHeadDim
	kDim := ip.IndexHeadDim
	idx.enabled = true
	idx.ratio = ratio
	idx.budget = budget
	idx.idxNHeads = ip.IndexNHeads
	idx.idxHDim = ip.IndexHeadDim
	idx.hasFusedQK = hasFused
	if hasFused {
		idx.qkW = g.s.glmDsaWeightHAL(ip.QKProjName, qDim+kDim, g.hidden)
	} else {
		idx.qW = g.s.glmDsaWeightHAL(ip.QProjName, qDim, g.hidden)
		idx.kW = g.s.glmDsaWeightHAL(ip.KProjName, kDim, g.hidden)
	}
	if len(ip.QNorm) > 0 {
		idx.qNormW = g.uploadSmallF32(ip.QNorm, []int{len(ip.QNorm)}, "qwen4-idx-qn")
	}
	if len(ip.KNorm) > 0 {
		idx.kNormW = g.uploadSmallF32(ip.KNorm, []int{len(ip.KNorm)}, "qwen4-idx-kn")
	}
	maxPools := (g.maxPos + ratio - 1) / ratio
	if maxPools < 1 {
		maxPools = 1
	}
	idx.rawIdxKCache = g.allocZero([]int{g.maxPos * kDim}, "qwen4-idx-rawk")
	idx.poolKCache = g.allocZero([]int{maxPools * kDim}, "qwen4-idx-poolk")
	idx.capPos = g.maxPos
	return idx
}

func (g *qwen4MoeGPUSession) growIndexerLayer(st *qwen4FastPrefillState, l, newMax int) error {
	idx := &st.indexers[l]
	if !idx.enabled || newMax <= idx.capPos {
		return nil
	}
	gl := &g.layers[l]
	kDim := idx.idxHDim
	ratio := idx.ratio
	newRaw, err := g.allocZeroDetached([]int{newMax * kDim}, "qwen4-idx-rawk-grow")
	if err != nil {
		return err
	}
	if gl.qsaCurPos > 0 {
		if err := g.ops.Qwen4MoeCopySlice(idx.rawIdxKCache, 0, newRaw, 0, gl.qsaCurPos*kDim); err != nil {
			g.be.Free(newRaw)
			return err
		}
	}
	newPools := (newMax + ratio - 1) / ratio
	newPoolK, err := g.allocZeroDetached([]int{newPools * kDim}, "qwen4-idx-poolk-grow")
	if err != nil {
		g.be.Free(newRaw)
		return err
	}
	oldPools := gl.qsaCurPos / ratio
	if oldPools > 0 {
		if err := g.ops.Qwen4MoeCopySlice(idx.poolKCache, 0, newPoolK, 0, oldPools*kDim); err != nil {
			g.be.Free(newRaw)
			g.be.Free(newPoolK)
			return err
		}
	}
	oldRaw, oldPool := idx.rawIdxKCache, idx.poolKCache
	idx.rawIdxKCache = newRaw
	idx.poolKCache = newPoolK
	g.replaceOwnedTensor(oldRaw, newRaw)
	g.replaceOwnedTensor(oldPool, newPoolK)
	idx.capPos = newMax
	return nil
}

func (g *qwen4MoeGPUSession) estimatePrefillArenaBytes(capP int) int64 {
	if g == nil || capP <= 0 {
		return 0
	}
	elems := int64(capP) * int64(
		3*g.hcDim+(g.hcRank+g.hcCount)+g.hcRank+5*g.hidden+g.maxNumExperts+3*g.maxMoEInter+2,
	)
	if g.maxConvDim > 0 {
		elems += int64(capP) * int64((g.maxConvDim+g.maxVDim)+2*g.maxNVHeads+g.maxVDim)
	}
	if g.maxQDim > 0 {
		elems += int64(capP) * int64(g.maxQProj+2*g.maxKVDim+3*g.maxQDim)
	}
	if g.maxShInter > 0 {
		elems += int64(capP) * int64(3*g.maxShInter+g.hidden)
	}
	if g.hasPLE {
		elems += int64(capP) * int64(2*g.hidden+5*g.hcDim)
	}
	maxActIn := g.hcDim
	if g.maxVDim > maxActIn {
		maxActIn = g.maxVDim
	}
	if g.maxQDim > maxActIn {
		maxActIn = g.maxQDim
	}
	if g.hidden > maxActIn {
		maxActIn = g.hidden
	}
	if g.maxShInter > maxActIn {
		maxActIn = g.maxShInter
	}
	elems += int64((capP*maxActIn + 1) / 2)
	return elems * 4
}

func (g *qwen4MoeGPUSession) ensurePrefillBufsFast(capP int) (*qwen4GPUPrefillBufs, *qwen4FastPrefillState, error) {
	if capP < 1 {
		capP = 1
	}
	st := qwen4GetFastPrefillState(g)
	a := g.acquirePrefillArena()
	if (a.bufs == nil || a.bufs.capP < capP || a.fastCapP < capP) && g.hybrid != nil {
		var m *Model
		if g.s != nil {
			m = g.s.M
		}
		qwen4EnsureHeadroomOrShrinkLRU(m, g.be, g.ops, g.hybrid, g.estimatePrefillArenaBytes(capP))
	}
	var allocErr error
	alloc := func(shape []int, label string) compute.Tensor {
		if allocErr != nil {
			return compute.Tensor{}
		}
		t, err := g.allocArenaZeroChecked(a, shape, label)
		if err != nil {
			allocErr = err
			return compute.Tensor{}
		}
		return t
	}
	if a.bufs == nil || a.bufs.capP < capP {
		a.freeAll(g.be)
		b := &qwen4GPUPrefillBufs{
			capP:        capP,
			pStreams:    alloc([]int{capP * g.hcDim}, "qwen4-pf-streams"),
			pNormed:     alloc([]int{capP * g.hcDim}, "qwen4-pf-normed"),
			pDownInj:    alloc([]int{capP * (g.hcRank + g.hcCount)}, "qwen4-pf-downinj"),
			pDown:       alloc([]int{capP * g.hcRank}, "qwen4-pf-down"),
			pUp:         alloc([]int{capP * g.hcDim}, "qwen4-pf-up"),
			pCollapsed:  alloc([]int{capP * g.hidden}, "qwen4-pf-collapsed"),
			pAttnOut:    alloc([]int{capP * g.hidden}, "qwen4-pf-attnout"),
			pGateLogits: alloc([]int{capP * g.maxNumExperts}, "qwen4-pf-gatelogits"),
			pMoEOut:     alloc([]int{capP * g.hidden}, "qwen4-pf-moeout"),
			pGatherX:    alloc([]int{capP * g.hidden}, "qwen4-pf-gatherx"),
			pExpG:       alloc([]int{capP * g.maxMoEInter}, "qwen4-pf-expg"),
			pExpU:       alloc([]int{capP * g.maxMoEInter}, "qwen4-pf-expu"),
			pExpMid:     alloc([]int{capP * g.maxMoEInter}, "qwen4-pf-expmid"),
			pExpDown:    alloc([]int{capP * g.hidden}, "qwen4-pf-expdown"),
			pDevRowIDs:  alloc([]int{capP}, "qwen4-pf-rowids"),
			pDevWeights: alloc([]int{capP}, "qwen4-pf-weights"),
		}
		if g.maxConvDim > 0 {
			b.pGDNQKVZ = alloc([]int{capP * (g.maxConvDim + g.maxVDim)}, "qwen4-pf-qkvz")
			b.pGDNBA = alloc([]int{capP * 2 * g.maxNVHeads}, "qwen4-pf-ba")
			b.pGDNCore = alloc([]int{capP * g.maxVDim}, "qwen4-pf-gdncore")
		}
		if g.maxQDim > 0 {
			b.pQRaw = alloc([]int{capP * g.maxQProj}, "qwen4-pf-qraw")
			b.pKIn = alloc([]int{capP * g.maxKVDim}, "qwen4-pf-kin")
			b.pVIn = alloc([]int{capP * g.maxKVDim}, "qwen4-pf-vin")
			b.pQSACore = alloc([]int{capP * g.maxQDim}, "qwen4-pf-qsacore")
		}
		if g.maxShInter > 0 {
			b.pShGate = alloc([]int{capP * g.maxShInter}, "qwen4-pf-shgate")
			b.pShUp = alloc([]int{capP * g.maxShInter}, "qwen4-pf-shup")
			b.pShMid = alloc([]int{capP * g.maxShInter}, "qwen4-pf-shmid")
			b.pShDown = alloc([]int{capP * g.hidden}, "qwen4-pf-shdown")
		}
		if g.hasPLE {
			b.pPLEGathered = alloc([]int{capP * g.hidden}, "qwen4-pf-ple-gathered")
			b.pPLEKey = alloc([]int{capP * g.hcDim}, "qwen4-pf-ple-key")
			b.pPLEVal = alloc([]int{capP * g.hidden}, "qwen4-pf-ple-val")
			b.pPLEKeyNorm = alloc([]int{capP * g.hcDim}, "qwen4-pf-ple-knorm")
			b.pPLEQNorm = alloc([]int{capP * g.hcDim}, "qwen4-pf-ple-qnorm")
			b.pPLEGV = alloc([]int{capP * g.hcDim}, "qwen4-pf-ple-gv")
			b.pPLEConvIn = alloc([]int{capP * g.hcDim}, "qwen4-pf-ple-convin")
			if allocErr == nil {
				b.pleHostBuf = make([]float32, capP*g.hidden)
			}
		}
		if allocErr != nil {
			a.freeAll(g.be)
			g.prefillBufs = nil
			return nil, st, allocErr
		}
		a.bufs = b
		g.prefillBufs = b
	} else {
		g.prefillBufs = a.bufs
	}
	if a.fastCapP < capP {
		if g.maxQDim > 0 {
			a.pQBufBatch = alloc([]int{capP * g.maxQDim}, "qwen4-pf-qbuf")
			a.pGateBufBatch = alloc([]int{capP * g.maxQDim}, "qwen4-pf-gatebuf")
		}
		maxActIn := g.hcDim
		if g.maxVDim > maxActIn {
			maxActIn = g.maxVDim
		}
		if g.maxQDim > maxActIn {
			maxActIn = g.maxQDim
		}
		if g.hidden > maxActIn {
			maxActIn = g.hidden
		}
		if g.maxShInter > maxActIn {
			maxActIn = g.maxShInter
		}
		f16Words := (capP*maxActIn + 1) / 2
		a.pActF16 = alloc([]int{f16Words}, "qwen4-pf-act-f16")
		if allocErr != nil {
			a.freeAll(g.be)
			g.prefillBufs = nil
			return nil, st, allocErr
		}
		a.fastCapP = capP
	}
	st.pQBufBatch = a.pQBufBatch
	st.pGateBufBatch = a.pGateBufBatch
	st.pActF16 = a.pActF16
	st.capP = a.fastCapP
	return g.prefillBufs, st, nil
}

func qwen4GDNChunkedWYRef(
	st *Qwen4MoeGDNLayerState,
	p *Qwen4MoeGDNLayerParams,
	qkvz, ba []float32,
	P int,
) []float32 {
	kDim := p.NumKHeads * p.KHeadDim
	vDim := p.NumVHeads * p.VHeadDim
	convDim := 2*kDim + vDim
	qkvzStride := convDim + vDim
	convK := p.ConvKernel
	if convK <= 0 {
		convK = 4
	}
	eps := p.Eps
	if eps <= 0 {
		eps = 1e-6
	}
	repeat := p.NumVHeads / p.NumKHeads
	if repeat < 1 {
		repeat = 1
	}
	qScale := float32(1.0 / math.Sqrt(float64(p.KHeadDim)))

	convOutAll := make([]float32, P*convDim)
	for r := 0; r < P; r++ {
		mixed := qkvz[r*qkvzStride : r*qkvzStride+convDim]
		dst := convOutAll[r*convDim : (r+1)*convDim]
		for c := 0; c < convDim; c++ {
			var acc float64
			wOff := c * convK
			histNeeded := convK - 1
			for j := 0; j < histNeeded; j++ {
				histPos := len(st.Conv) - histNeeded + j
				if histPos >= 0 && histPos < len(st.Conv) {
					acc += float64(p.Conv1d[wOff+j]) * float64(st.Conv[histPos][c])
				}
			}
			acc += float64(p.Conv1d[wOff+convK-1]) * float64(mixed[c])
			dst[c] = silu(float32(acc))
		}
		if convK > 1 {
			saved := append([]float32(nil), mixed...)
			if len(st.Conv) < convK-1 {
				st.Conv = append(st.Conv, saved)
			} else {
				copy(st.Conv, st.Conv[1:])
				st.Conv[convK-2] = saved
			}
		}
	}

	qNormAll := make([]float32, P*kDim)
	kNormAll := make([]float32, P*kDim)
	for r := 0; r < P; r++ {
		co := convOutAll[r*convDim : (r+1)*convDim]
		for h := 0; h < p.NumKHeads; h++ {
			l2normInto(qNormAll[r*kDim+h*p.KHeadDim:r*kDim+(h+1)*p.KHeadDim], co[h*p.KHeadDim:(h+1)*p.KHeadDim], eps)
			l2normInto(kNormAll[r*kDim+h*p.KHeadDim:r*kDim+(h+1)*p.KHeadDim], co[kDim+h*p.KHeadDim:kDim+(h+1)*p.KHeadDim], eps)
			for d := 0; d < p.KHeadDim; d++ {
				qNormAll[r*kDim+h*p.KHeadDim+d] *= qScale
			}
		}
	}

	coreAll := make([]float32, P*vDim)
	K := p.KHeadDim
	V := p.VHeadDim

	for vh := 0; vh < p.NumVHeads; vh++ {
		kh := vh / repeat
		if p.TiledVHeads && p.NumKHeads > 0 {
			kh = vh % p.NumKHeads
		}
		aa := float32(math.Exp(float64(p.ALog[vh])))
		S := st.Recurrent[vh]

		for cs := 0; cs < P; cs += qwen4GDNChunkSize {
			cnt := P - cs
			if cnt > qwen4GDNChunkSize {
				cnt = qwen4GDNChunkSize
			}
			gpref := make([]float32, cnt)
			betas := make([]float32, cnt)
			var gsum float32
			for t := 0; t < cnt; t++ {
				r := cs + t
				bVal := ba[r*2*p.NumVHeads+vh]
				aVal := ba[r*2*p.NumVHeads+p.NumVHeads+vh]
				betas[t] = sigmoidf(bVal)
				dt := softplus(aVal + p.DtBias[vh])
				gsum += -aa * dt
				gpref[t] = gsum
			}

			Tmat := make([]float32, cnt*cnt)
			for i := 0; i < cnt; i++ {
				Tmat[i*cnt+i] = betas[i]
				ki := kNormAll[(cs+i)*kDim+kh*K : (cs+i)*kDim+(kh+1)*K]
				for j := 0; j < i; j++ {
					kj := kNormAll[(cs+j)*kDim+kh*K : (cs+j)*kDim+(kh+1)*K]
					var dot float32
					for d := 0; d < K; d++ {
						dot += ki[d] * kj[d]
					}
					Tmat[i*cnt+j] = -betas[i] * float32(math.Exp(float64(gpref[i]-gpref[j]))) * dot
				}
			}
			for i := 1; i < cnt; i++ {
				for j := 0; j < i; j++ {
					var acc float32
					for m := j + 1; m < i; m++ {
						acc += Tmat[i*cnt+m] * Tmat[m*cnt+j]
					}
					Tmat[i*cnt+j] = Tmat[i*cnt+j]*betas[j] + acc
				}
			}

			W := make([]float32, cnt*K)
			U := make([]float32, cnt*V)
			for i := 0; i < cnt; i++ {
				for j := 0; j <= i; j++ {
					tij := Tmat[i*cnt+j]
					eg := float32(math.Exp(float64(gpref[j])))
					kj := kNormAll[(cs+j)*kDim+kh*K : (cs+j)*kDim+(kh+1)*K]
					for d := 0; d < K; d++ {
						W[i*K+d] += tij * eg * kj[d]
					}
					vj := convOutAll[(cs+j)*convDim+2*kDim+vh*V : (cs+j)*convDim+2*kDim+(vh+1)*V]
					for d := 0; d < V; d++ {
						U[i*V+d] += tij * vj[d]
					}
				}
			}

			QK := make([]float32, cnt*cnt)
			for i := 0; i < cnt; i++ {
				qi := qNormAll[(cs+i)*kDim+kh*K : (cs+i)*kDim+(kh+1)*K]
				for j := 0; j <= i; j++ {
					kj := kNormAll[(cs+j)*kDim+kh*K : (cs+j)*kDim+(kh+1)*K]
					var dot float32
					for d := 0; d < K; d++ {
						dot += qi[d] * kj[d]
					}
					QK[i*cnt+j] = dot * float32(math.Exp(float64(gpref[i]-gpref[j])))
				}
			}

			Ucorr := make([]float32, cnt*V)
			for i := 0; i < cnt; i++ {
				for d := 0; d < V; d++ {
					var ws float32
					for k := 0; k < K; k++ {
						ws += W[i*K+k] * S[k*V+d]
					}
					Ucorr[i*V+d] = U[i*V+d] - ws
				}
			}

			for i := 0; i < cnt; i++ {
				r := cs + i
				qi := qNormAll[r*kDim+kh*K : r*kDim+(kh+1)*K]
				eg := float32(math.Exp(float64(gpref[i])))
				headOut := coreAll[r*vDim+vh*V : r*vDim+(vh+1)*V]
				for d := 0; d < V; d++ {
					var qs float32
					for k := 0; k < K; k++ {
						qs += qi[k] * S[k*V+d]
					}
					var intra float32
					for j := 0; j <= i; j++ {
						intra += QK[i*cnt+j] * Ucorr[j*V+d]
					}
					headOut[d] = qs*eg + intra
				}
				zRow := qkvz[r*qkvzStride+convDim+vh*V : r*qkvzStride+convDim+(vh+1)*V]
				qwen4RMSNormSigmoidGatedInPlace(headOut, p.Norm, zRow, eps)
			}

			gLast := gpref[cnt-1]
			decayChunk := float32(math.Exp(float64(gLast)))
			for k := 0; k < K; k++ {
				for d := 0; d < V; d++ {
					var upd float32
					for i := 0; i < cnt; i++ {
						kt := kNormAll[(cs+i)*kDim+kh*K+k] * float32(math.Exp(float64(gLast-gpref[i])))
						upd += kt * Ucorr[i*V+d]
					}
					S[k*V+d] = S[k*V+d]*decayChunk + upd
				}
			}
		}
	}
	return coreAll
}

func qwen4RouteTopKParityTieBreak(logits []float32, numExperts, topK int, normTopK bool) ([]int, []float32) {
	if len(logits) < numExperts || numExperts <= 0 || topK <= 0 {
		return nil, nil
	}
	if topK > numExperts {
		topK = numExperts
	}
	maxL := logits[0]
	for i := 1; i < numExperts; i++ {
		if logits[i] > maxL {
			maxL = logits[i]
		}
	}
	probs := make([]float32, numExperts)
	var sum float32
	for i := 0; i < numExperts; i++ {
		e := float32(math.Exp(float64(logits[i] - maxL)))
		probs[i] = e
		sum += e
	}
	inv := float32(1.0) / sum
	for i := range probs {
		probs[i] *= inv
	}
	ids := make([]int, topK)
	ws := make([]float32, topK)
	var wsum float32
	for k := 0; k < topK; k++ {
		bestP := float32(-1.0)
		bestID := numExperts
		for i := 0; i < numExperts; i++ {
			p := probs[i]
			if p > bestP || (p == bestP && i < bestID) {
				bestP = p
				bestID = i
			}
		}
		ids[k] = bestID
		ws[k] = bestP
		wsum += bestP
		probs[bestID] = -2.0
	}
	if normTopK && wsum > 0 {
		invW := float32(1.0) / wsum
		for k := 0; k < topK; k++ {
			ws[k] *= invW
		}
	}
	return ids, ws
}

func qwen4VerifyPrefillInvariants(g *qwen4MoeGPUSession) error {
	if g == nil {
		return fmt.Errorf("qwen4moe prefill: nil session")
	}
	q8Req := g.hcDim
	if g.maxVDim > q8Req {
		q8Req = g.maxVDim
	}
	if g.maxQDim > q8Req {
		q8Req = g.maxQDim
	}
	if g.hidden > q8Req {
		q8Req = g.hidden
	}
	if g.dQ8Scratch.Numel() < q8Req*2 {
		return fmt.Errorf("qwen4moe prefill: dQ8Scratch numel %d < required %d", g.dQ8Scratch.Numel(), q8Req*2)
	}
	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if gl.kind == "linear_attention" {
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if convK > 1 && gl.gdnRingLen > convK-1 {
				return fmt.Errorf("qwen4moe prefill: layer %d gdnRingLen %d > convK-1 (%d)", l, gl.gdnRingLen, convK-1)
			}
		} else if gl.qsaCurPos > g.maxPos {
			return fmt.Errorf("qwen4moe prefill: layer %d qsaCurPos %d > maxPos %d", l, gl.qsaCurPos, g.maxPos)
		}
	}
	return nil
}

var _ = unsafe.Pointer(nil)
