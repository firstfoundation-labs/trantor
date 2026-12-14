package ggufload

import (
	"errors"
	"fmt"
	"math"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/model"
)

type ink2Bucket struct {
	nexp    int
	scratch ink2Ref
	filled  bool
}

func (p *ink2Prefill) experts(e *ink2Experts, ids, x ink2Ref, xDiv, xStride int, y ink2Ref, rows int, b *ink2Bucket) {
	s := p.s
	if s.err != nil {
		return
	}
	npairs := p.T * s.hp.ExpertsUsed
	if p.grouped && e.pool != nil && inkling2PrefillLRUStage(e.demandPaged) {
		if p.expertsLRUStaged(e, ids, x, xDiv, xStride, y, rows) {
			return
		}
	}
	if e.demandPaged {
		p.fail(fmt.Errorf("inkling2 prefill: demand-paged experts require staged LRU execution"))
		return
	}
	nexp := e.stack.Shape[0] / rows
	if b.nexp != nexp {
		*b = ink2Bucket{nexp: nexp, scratch: p.tmp(compute.Ink2PGroupScratch(npairs, nexp))}
	}
	scratch := b.scratch
	if p.grouped {
		ok, err := p.pd.Ink2PExpertGrouped(e.stack, rows, nexp, ids, x, xDiv, xStride, y, npairs, e.scale, scratch, b.filled)
		if err != nil || ok {
			b.filled = err == nil
			p.fail(err)
			return
		}
		noteExpertUngrouped(e.stack.Dtype)
	}
	b.filled = false
	ok, err := p.pd.Ink2PExpertSorted(e.stack, rows, nexp, ids, x, xDiv, xStride, y, npairs, e.scale, scratch,
		p.tmp(npairs), p.tmp(npairs*xStride), p.tmp(npairs*rows))
	if err != nil || ok {
		p.fail(err)
		return
	}
	div := max(xDiv, 1)
	var scaleFn func() error
	if e.scale.T.Buf() != nil {
		scaleFn = func() error { return s.dev.Ink2ExpertScale(y, ids, e.scale, npairs, rows) }
	}
	p.fail(runHostRoutedExpertPairs(
		e.stack.Dtype,
		len(e.views),
		e.demandPaged,
		func() ([]int32, error) { return s.dev.Ink2ReadInts(ids, npairs) },
		func(eid, pairIdx int) error {
			return s.dev.Ink2MatVec(e.views[eid], at(x, (pairIdx/div)*xStride), at(y, pairIdx*rows))
		},
		scaleFn,
	))
}

func (p *ink2Prefill) moe(l *ink2Layer, x ink2Ref) ink2Ref {
	down, wts := p.moeRows(l, x)
	out := p.tmp(p.T * p.s.hp.Hidden)
	if p.s.err == nil {
		p.fail(p.pd.Ink2PCombine(down, wts, out, p.s.hp.ExpertsUsed, p.s.hp.Hidden, p.T))
	}
	return out
}

func (p *ink2Prefill) moeRows(l *ink2Layer, x ink2Ref) (ink2Ref, ink2Ref) {
	s := p.s
	hp := s.hp
	k, width := hp.ExpertsUsed, hp.ExpertWidth
	logits := p.mm(l.router, x)
	ids, wts := p.tmp(p.T*k), p.tmp(p.T*k)
	if s.err == nil {
		p.fail(p.pd.Ink2PRoute(logits, l.probsBias, ids, wts, l.router.rows, k, hp.ExpertWeightsScale, p.T))
	}
	npairs := p.T * k
	pairwise := (p.verify || p.fewRows) && !p.grouped
	demandPaged := l.gateUp.demandPaged || l.down.demandPaged
	if !pairwise && p.grouped && inkling2PrefillLRUStage(demandPaged) {
		if down, ok := p.moeRowsLRUStaged(l, x, ids); ok {
			return down, wts
		}
		if demandPaged {
			if hostIDs, rerr := s.dev.Ink2ReadInts(ids, npairs); rerr != nil {
				p.fail(rerr)
				return p.tmp(npairs * hp.Hidden), wts
			} else if down, ok := p.moeRowsPairwiseLRUStaged(l, x, hostIDs); ok {
				return down, wts
			}
		}
	}
	usePairwiseLRU := false
	var batchErr error
	if pairwise && s.err == nil && s.ptrDev != nil && l.gateUp.pool != nil && l.gateUp.devPtrs != nil && l.down.devPtrs != nil && inkling2PrefillLRUStage(demandPaged) {
		if hostIDs, rerr := s.dev.Ink2ReadInts(ids, npairs); rerr != nil {
			p.fail(rerr)
		} else if waves, werr := planExpertWaves(l.gateUp.pool.lru, hostIDs); werr != nil {
			batchErr = werr
			p.fail(werr)
		} else if len(waves) > 1 {
			if down, ok := p.moeRowsPairwiseLRUStaged(l, x, hostIDs); ok {
				return down, wts
			}
		} else if len(waves) == 0 {
			usePairwiseLRU = true
		} else if batchErr = l.gateUp.pool.applyWave(waves[0]); batchErr != nil {
			p.fail(batchErr)
		} else {
			usePairwiseLRU = true
		}
	}
	if pairwise && !usePairwiseLRU && demandPaged {
		if batchErr != nil {
			p.fail(fmt.Errorf("inkling2 prefill: demand-paged pairwise MoE requires pointer-table LRU: %w", batchErr))
		} else {
			p.fail(fmt.Errorf("inkling2 prefill: demand-paged pairwise MoE requires pointer-table LRU"))
		}
		return p.tmp(npairs * hp.Hidden), wts
	}
	gu := p.tmp(npairs * 2 * width)
	var bucket ink2Bucket
	switch {
	case pairwise && !usePairwiseLRU && p.verifyExperts(&l.gateUp, ids, x, k, hp.Hidden, gu, 2*width, npairs):
	case pairwise:
		xr := p.tmp(npairs * hp.Hidden)
		if s.err == nil {
			p.fail(p.vd.Ink2VRepeatRows(x, xr, hp.Hidden, p.T, k))
		}
		p.pairExperts(&l.gateUp, ids, xr, hp.Hidden, gu, 2*width, npairs, usePairwiseLRU)
	default:
		p.experts(&l.gateUp, ids, x, k, hp.Hidden, gu, 2*width, &bucket)
	}
	padK := l.down.padK
	act := p.tmp(npairs * padK)
	switch {
	case s.err != nil:
	case p.verify:
		p.fail(s.dev.Ink2Situ(gu, act, npairs, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
	default:
		p.fail(p.pd.Ink2PSitu(gu, act, npairs, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
	}
	if p.fp8Arena != nil && !p.verify && s.err == nil && padK > 0 {
		actCodes := p.tmp((npairs*padK + 3) / 4)
		actScales := p.tmp(npairs)
		p.fail(p.fp8Arena.Ink2PQuantizeFP8(act, actCodes, actScales, npairs, padK))
		actFP32 := p.tmp(npairs * padK)
		p.fail(p.fp8Arena.Ink2PDequantFP8(actCodes, actScales, actFP32, npairs, padK))
		act = actFP32
	}
	down := p.tmp(npairs * hp.Hidden)
	switch {
	case pairwise && !usePairwiseLRU && p.verifyExperts(&l.down, ids, act, 1, padK, down, hp.Hidden, npairs):
	case pairwise:
		p.pairExperts(&l.down, ids, act, padK, down, hp.Hidden, npairs, usePairwiseLRU)
	default:
		p.experts(&l.down, ids, act, 1, padK, down, hp.Hidden, &bucket)
	}
	return down, wts
}

type ink2LRUWave struct {
	experts []int32
	pairs   []int
	ids     []int32
}

func partitionLRUExpertWaves(hostIDs []int32, nexp, slots int, isResident func(int) bool) ([]ink2LRUWave, int) {
	planned, maxWinPairs := model.PlanMoEPrefillWaves(nexp, slots, isResident, hostIDs, false)
	if len(planned) == 0 {
		return nil, 0
	}
	waves := make([]ink2LRUWave, len(planned))
	for i, w := range planned {
		waves[i] = ink2LRUWave{
			experts: w.Experts,
			pairs:   w.Pairs,
			ids:     w.IDs,
		}
	}
	return waves, maxWinPairs
}

func (p *ink2Prefill) allocPrefillScratch(room *ink2PrefillRoom, floats int, exclude *ink2LayerLRUPool, reserve int) ink2Ref {
	if room != nil && p.T > 1 && p.s != nil && p.s.err == nil {
		if ref, ok := room.borrow(floats, exclude, reserve); ok {
			return ref
		}
	}
	return p.tmp(floats)
}

func lruExpertBufStack(pool *ink2LayerLRUPool, e *ink2Experts) *ink2ExpertBufStack {
	if pool == nil {
		return nil
	}
	if e != nil && e.devPtrs != nil {
		if pool.gateUp != nil && pool.gateUp.devPtrs == e.devPtrs {
			return pool.gateUp
		}
		if pool.down != nil && pool.down.devPtrs == e.devPtrs {
			return pool.down
		}
	}
	if pool.gateUp != nil {
		return pool.gateUp
	}
	return pool.down
}

func canStageExpertStack(pool *ink2LayerLRUPool, e *ink2Experts) (*ink2ExpertBufStack, bool) {
	if pool == nil || pool.lru == nil || pool.lru.expertLimit <= 0 || pool.ptrDev == nil {
		return nil, false
	}
	st := lruExpertBufStack(pool, e)
	if st == nil || st.vramStack.Buf() == nil || st.vramStack.Dtype == compute.NVFP4 {
		return nil, false
	}
	return st, true
}

func fillWaveScale(dst []float32, hostScale []float32, slotOwner []int) {
	for s, owner := range slotOwner {
		if owner >= 0 && owner < len(hostScale) {
			dst[s] = hostScale[owner]
		} else {
			dst[s] = 1
		}
	}
}

func (p *ink2Prefill) moeRowsLRUStaged(l *ink2Layer, x, ids ink2Ref) (ink2Ref, bool) {
	s := p.s
	if s.err != nil {
		return ink2Ref{}, false
	}
	pool := l.gateUp.pool
	if pool == nil || pool != l.down.pool {
		return ink2Ref{}, false
	}
	guStack, ok := canStageExpertStack(pool, &l.gateUp)
	if !ok {
		return ink2Ref{}, false
	}
	dnStack, ok := canStageExpertStack(pool, &l.down)
	if !ok {
		return ink2Ref{}, false
	}

	hp := s.hp
	k, width, padK := hp.ExpertsUsed, hp.ExpertWidth, l.down.padK
	npairs := p.T * k
	nexp := l.gateUp.stack.Shape[0] / (2 * width)
	slots := pool.lru.expertLimit

	hostIDs, err := s.dev.Ink2ReadInts(ids, npairs)
	if err != nil {
		p.fail(err)
		return ink2Ref{}, true
	}
	uniqueCount := len(filterValidUniqueExpertIDs(hostIDs, nexp))
	usePingPong := slots >= 2 && uniqueCount > slots
	var waves []ink2LRUWave
	var ppWaves []model.MoEPrefillWave
	var sched *model.MoEPingPongPool
	var maxWinPairs int
	if usePingPong {
		sched = pool.pingPongScheduler()
		var perr error
		ppWaves, maxWinPairs, perr = sched.PlanPingPongPrefillWaves(hostIDs)
		if perr != nil {
			p.fail(perr)
			return ink2Ref{}, true
		}
	} else {
		waves, maxWinPairs = partitionLRUExpertWaves(hostIDs, nexp, slots, func(eid int) bool {
			return pool.lru.expertIdx[eid] >= 0
		})
	}
	down := p.tmp(npairs * hp.Hidden)
	numWaves := len(waves)
	if usePingPong {
		numWaves = len(ppWaves)
	}
	if s.err != nil || numWaves == 0 || maxWinPairs == 0 {
		return down, true
	}

	hostX, err := s.dev.Ink2Read(x, p.T*hp.Hidden)
	if err != nil {
		p.fail(err)
		return down, true
	}
	var hostGateScale, hostDownScale []float32
	if l.gateUp.scale.T.Buf() != nil {
		hostGateScale, err = s.dev.Ink2Read(l.gateUp.scale, nexp)
		if err != nil {
			p.fail(err)
			return down, true
		}
	}
	if l.down.scale.T.Buf() != nil {
		hostDownScale, err = s.dev.Ink2Read(l.down.scale, nexp)
		if err != nil {
			p.fail(err)
			return down, true
		}
	}

	room := newInk2PrefillRoom(s.layerPools, s.ptrDev)
	defer func() {
		if rerr := room.reclaimAll(); rerr != nil {
			p.fail(rerr)
		}
	}()

	winIDsRef := p.tmp(maxWinPairs)
	winXRef := p.tmp(maxWinPairs * hp.Hidden)
	winGU := p.allocPrefillScratch(room, maxWinPairs*2*width, pool, slots)
	winAct := p.allocPrefillScratch(room, maxWinPairs*padK, pool, slots)
	winDown := p.allocPrefillScratch(room, maxWinPairs*hp.Hidden, pool, slots)
	winScratch := p.allocPrefillScratch(room, compute.Ink2PGroupScratch(maxWinPairs, slots), pool, slots)
	var winGateScaleRef, winDownScaleRef ink2Ref
	if hostGateScale != nil {
		winGateScaleRef = p.tmp(slots)
	}
	if hostDownScale != nil {
		winDownScaleRef = p.tmp(slots)
	}
	var actCodes, actScales, actFP32 ink2Ref
	if p.fp8Arena != nil && !p.verify && padK > 0 {
		actCodes = p.tmp((maxWinPairs*padK + 3) / 4)
		actScales = p.tmp(maxWinPairs)
		actFP32 = p.allocPrefillScratch(room, maxWinPairs*padK, pool, slots)
	}
	if s.err != nil {
		return down, true
	}

	hostDown := make([]float32, npairs*hp.Hidden)
	winX := make([]float32, maxWinPairs*hp.Hidden)
	winIDBits := make([]float32, maxWinPairs)
	winScaleBuf := make([]float32, slots)

	runWindow := func(pairs []int, waveIDs, slotIDs []int32, afterEnqueue func() error) bool {
		winNpairs := len(pairs)
		for j := range waveIDs {
			winIDBits[j] = math.Float32frombits(uint32(slotIDs[j]))
			srcRow := (pairs[j] / k) * hp.Hidden
			copy(winX[j*hp.Hidden:(j+1)*hp.Hidden], hostX[srcRow:srcRow+hp.Hidden])
		}
		if err := s.dev.Ink2Write(winIDsRef, winIDBits[:winNpairs]); err != nil {
			p.fail(err)
			return true
		}
		if err := s.dev.Ink2Write(winXRef, winX[:winNpairs*hp.Hidden]); err != nil {
			p.fail(err)
			return true
		}
		if hostGateScale != nil {
			fillWaveScale(winScaleBuf, hostGateScale, pool.lru.slotOwner)
			if err := s.dev.Ink2Write(winGateScaleRef, winScaleBuf); err != nil {
				p.fail(err)
				return true
			}
		}
		ok, err := p.pd.Ink2PExpertGrouped(guStack.vramStack, 2*width, slots, winIDsRef, winXRef, 1, hp.Hidden, winGU, winNpairs, winGateScaleRef, winScratch, false)
		if err != nil {
			p.fail(err)
			return true
		}
		if !ok {
			return false
		}
		if p.verify {
			p.fail(s.dev.Ink2Situ(winGU, winAct, winNpairs, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
		} else {
			p.fail(p.pd.Ink2PSitu(winGU, winAct, winNpairs, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
		}
		if s.err != nil {
			return true
		}
		winActIn := winAct
		if p.fp8Arena != nil && !p.verify && padK > 0 {
			p.fail(p.fp8Arena.Ink2PQuantizeFP8(winAct, actCodes, actScales, winNpairs, padK))
			p.fail(p.fp8Arena.Ink2PDequantFP8(actCodes, actScales, actFP32, winNpairs, padK))
			if s.err != nil {
				return true
			}
			winActIn = actFP32
		}
		if hostDownScale != nil {
			fillWaveScale(winScaleBuf, hostDownScale, pool.lru.slotOwner)
			if err := s.dev.Ink2Write(winDownScaleRef, winScaleBuf); err != nil {
				p.fail(err)
				return true
			}
		}
		ok, err = p.pd.Ink2PExpertGrouped(dnStack.vramStack, hp.Hidden, slots, winIDsRef, winActIn, 1, padK, winDown, winNpairs, winDownScaleRef, winScratch, true)
		if err != nil {
			p.fail(err)
			return true
		}
		if !ok {
			return false
		}
		if afterEnqueue != nil {
			if err := afterEnqueue(); err != nil {
				p.fail(err)
				return true
			}
		}
		winOut, err := s.dev.Ink2Read(winDown, winNpairs*hp.Hidden)
		if err != nil {
			p.fail(err)
			return true
		}
		for j, pairIdx := range pairs {
			copy(hostDown[pairIdx*hp.Hidden:(pairIdx+1)*hp.Hidden], winOut[j*hp.Hidden:(j+1)*hp.Hidden])
		}
		return true
	}

	if usePingPong {
		slotIDs, activePinned, _, perr := sched.PreparePrefillWavePinned(ppWaves[0], compute.ExpertStreamCompute)
		if perr != nil {
			p.fail(perr)
			return down, true
		}
		defer func() {
			if len(activePinned) > 0 {
				_ = sched.ReleasePrefillWavePins(activePinned)
			}
		}()
		for wIdx := 0; wIdx < len(ppWaves); wIdx++ {
			var afterEnqueue func() error
			if wIdx+1 < len(ppWaves) {
				nextWave := ppWaves[wIdx+1]
				afterEnqueue = func() error {
					_, _, prefErr := sched.PreparePrefillWave(nextWave, compute.ExpertStreamPrefetch)
					if prefErr != nil && !errors.Is(prefErr, compute.ErrSlotPinnedInFlight) {
						return prefErr
					}
					return nil
				}
			}
			if !runWindow(ppWaves[wIdx].Pairs, ppWaves[wIdx].IDs, slotIDs, afterEnqueue) {
				return ink2Ref{}, false
			}
			if s.err != nil {
				return down, true
			}
			if err := sched.ReleasePrefillWavePins(activePinned); err != nil {
				p.fail(err)
				return down, true
			}
			activePinned = nil
			if wIdx+1 < len(ppWaves) {
				slotIDs, activePinned, _, perr = sched.PreparePrefillWavePinned(ppWaves[wIdx+1], compute.ExpertStreamCompute)
				if perr != nil {
					p.fail(perr)
					return down, true
				}
			}
		}
		p.fail(s.dev.Ink2Write(down, hostDown))
		return down, true
	}

	for _, w := range waves {
		if err := pool.applyWave(w.experts); err != nil {
			p.fail(err)
			return down, true
		}
		slotIDs := make([]int32, len(w.ids))
		for j, eid := range w.ids {
			slotIDs[j] = int32(pool.lru.expertIdx[eid])
		}
		if !runWindow(w.pairs, w.ids, slotIDs, nil) {
			return ink2Ref{}, false
		}
		if s.err != nil {
			return down, true
		}
	}
	p.fail(s.dev.Ink2Write(down, hostDown))
	return down, true
}

func (p *ink2Prefill) moeRowsPairwiseLRUStaged(l *ink2Layer, x ink2Ref, hostIDs []int32) (ink2Ref, bool) {
	s := p.s
	if s.err != nil {
		return ink2Ref{}, false
	}
	pool := l.gateUp.pool
	if pool == nil || pool != l.down.pool || pool.lru == nil || pool.lru.expertLimit <= 0 || s.ptrDev == nil || l.gateUp.devPtrs == nil || l.down.devPtrs == nil {
		return ink2Ref{}, false
	}
	hp := s.hp
	k, width, padK := hp.ExpertsUsed, hp.ExpertWidth, l.down.padK
	npairs := p.T * k
	nexp := l.gateUp.stack.Shape[0] / (2 * width)
	slots := pool.lru.expertLimit
	waves, maxWinPairs := partitionLRUExpertWaves(hostIDs, nexp, slots, func(eid int) bool {
		return pool.lru.expertIdx[eid] >= 0
	})
	down := p.tmp(npairs * hp.Hidden)
	if s.err != nil || len(waves) == 0 || maxWinPairs == 0 {
		return down, true
	}
	hostX, err := s.dev.Ink2Read(x, p.T*hp.Hidden)
	if err != nil {
		p.fail(err)
		return down, true
	}
	room := newInk2PrefillRoom(s.layerPools, s.ptrDev)
	defer func() {
		if rerr := room.reclaimAll(); rerr != nil {
			p.fail(rerr)
		}
	}()
	winIDsRef := p.tmp(maxWinPairs)
	winXRef := p.tmp(maxWinPairs * hp.Hidden)
	winGU := p.allocPrefillScratch(room, maxWinPairs*2*width, pool, slots)
	winAct := p.allocPrefillScratch(room, maxWinPairs*padK, pool, slots)
	winDown := p.allocPrefillScratch(room, maxWinPairs*hp.Hidden, pool, slots)
	var actCodes, actScales, actFP32 ink2Ref
	if p.fp8Arena != nil && !p.verify && padK > 0 {
		actCodes = p.tmp((maxWinPairs*padK + 3) / 4)
		actScales = p.tmp(maxWinPairs)
		actFP32 = p.allocPrefillScratch(room, maxWinPairs*padK, pool, slots)
	}
	if s.err != nil {
		return down, true
	}
	hostDown := make([]float32, npairs*hp.Hidden)
	winX := make([]float32, maxWinPairs*hp.Hidden)
	winIDBits := make([]float32, maxWinPairs)
	for _, w := range waves {
		if err := pool.applyWave(w.experts); err != nil {
			p.fail(err)
			return down, true
		}
		winNpairs := len(w.pairs)
		for j, eid := range w.ids {
			winIDBits[j] = math.Float32frombits(uint32(eid))
			srcRow := (w.pairs[j] / k) * hp.Hidden
			copy(winX[j*hp.Hidden:(j+1)*hp.Hidden], hostX[srcRow:srcRow+hp.Hidden])
		}
		if err := s.dev.Ink2Write(winIDsRef, winIDBits[:winNpairs]); err != nil {
			p.fail(err)
			return down, true
		}
		if err := s.dev.Ink2Write(winXRef, winX[:winNpairs*hp.Hidden]); err != nil {
			p.fail(err)
			return down, true
		}
		p.pairExperts(&l.gateUp, winIDsRef, winXRef, hp.Hidden, winGU, 2*width, winNpairs, true)
		if s.err != nil {
			return down, true
		}
		if p.verify {
			p.fail(s.dev.Ink2Situ(winGU, winAct, winNpairs, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
		} else {
			p.fail(p.pd.Ink2PSitu(winGU, winAct, winNpairs, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
		}
		if s.err != nil {
			return down, true
		}
		winActIn := winAct
		if p.fp8Arena != nil && !p.verify && padK > 0 {
			p.fail(p.fp8Arena.Ink2PQuantizeFP8(winAct, actCodes, actScales, winNpairs, padK))
			p.fail(p.fp8Arena.Ink2PDequantFP8(actCodes, actScales, actFP32, winNpairs, padK))
			if s.err != nil {
				return down, true
			}
			winActIn = actFP32
		}
		p.pairExperts(&l.down, winIDsRef, winActIn, padK, winDown, hp.Hidden, winNpairs, true)
		if s.err != nil {
			return down, true
		}
		winOut, err := s.dev.Ink2Read(winDown, winNpairs*hp.Hidden)
		if err != nil {
			p.fail(err)
			return down, true
		}
		for j, pairIdx := range w.pairs {
			copy(hostDown[pairIdx*hp.Hidden:(pairIdx+1)*hp.Hidden], winOut[j*hp.Hidden:(j+1)*hp.Hidden])
		}
	}
	p.fail(s.dev.Ink2Write(down, hostDown))
	return down, true
}

func (p *ink2Prefill) expertsLRUStaged(e *ink2Experts, ids, x ink2Ref, xDiv, xStride int, y ink2Ref, rows int) bool {
	s := p.s
	if s.err != nil {
		return true
	}
	st, ok := canStageExpertStack(e.pool, e)
	if !ok {
		return false
	}
	npairs := p.T * s.hp.ExpertsUsed
	nexp := e.stack.Shape[0] / rows
	slots := e.pool.lru.expertLimit

	hostIDs, err := s.dev.Ink2ReadInts(ids, npairs)
	if err != nil {
		p.fail(err)
		return true
	}
	waves, maxWinPairs := partitionLRUExpertWaves(hostIDs, nexp, slots, func(eid int) bool {
		return e.pool.lru.expertIdx[eid] >= 0
	})
	if len(waves) == 0 || maxWinPairs == 0 {
		return true
	}

	numXRows := (npairs + xDiv - 1) / xDiv
	hostX, err := s.dev.Ink2Read(x, numXRows*xStride)
	if err != nil {
		p.fail(err)
		return true
	}
	var hostScale []float32
	if e.scale.T.Buf() != nil {
		hostScale, err = s.dev.Ink2Read(e.scale, nexp)
		if err != nil {
			p.fail(err)
			return true
		}
	}

	room := newInk2PrefillRoom(s.layerPools, s.ptrDev)
	defer func() {
		if rerr := room.reclaimAll(); rerr != nil {
			p.fail(rerr)
		}
	}()
	winIDsRef := p.tmp(maxWinPairs)
	winXRef := p.tmp(maxWinPairs * xStride)
	winYRef := p.allocPrefillScratch(room, maxWinPairs*rows, e.pool, slots)
	winScratch := p.allocPrefillScratch(room, compute.Ink2PGroupScratch(maxWinPairs, slots), e.pool, slots)
	var winScaleRef ink2Ref
	if hostScale != nil {
		winScaleRef = p.tmp(slots)
	}
	if s.err != nil {
		return true
	}

	hostY := make([]float32, npairs*rows)
	winX := make([]float32, maxWinPairs*xStride)
	winIDBits := make([]float32, maxWinPairs)
	winScaleBuf := make([]float32, slots)

	for _, w := range waves {
		if err := e.pool.applyWave(w.experts); err != nil {
			p.fail(err)
			return true
		}
		winNpairs := len(w.pairs)
		for j, eid := range w.ids {
			slot := e.pool.lru.expertIdx[eid]
			winIDBits[j] = math.Float32frombits(uint32(slot))
			srcRow := (w.pairs[j] / xDiv) * xStride
			copy(winX[j*xStride:(j+1)*xStride], hostX[srcRow:srcRow+xStride])
		}
		if err := s.dev.Ink2Write(winIDsRef, winIDBits[:winNpairs]); err != nil {
			p.fail(err)
			return true
		}
		if err := s.dev.Ink2Write(winXRef, winX[:winNpairs*xStride]); err != nil {
			p.fail(err)
			return true
		}
		if hostScale != nil {
			fillWaveScale(winScaleBuf, hostScale, e.pool.lru.slotOwner)
			if err := s.dev.Ink2Write(winScaleRef, winScaleBuf); err != nil {
				p.fail(err)
				return true
			}
		}
		ok, err := p.pd.Ink2PExpertGrouped(st.vramStack, rows, slots, winIDsRef, winXRef, 1, xStride, winYRef, winNpairs, winScaleRef, winScratch, false)
		if err != nil {
			p.fail(err)
			return true
		}
		if !ok {
			return false
		}
		winOut, err := s.dev.Ink2Read(winYRef, winNpairs*rows)
		if err != nil {
			p.fail(err)
			return true
		}
		for j, pairIdx := range w.pairs {
			copy(hostY[pairIdx*rows:(pairIdx+1)*rows], winOut[j*rows:(j+1)*rows])
		}
	}
	p.fail(s.dev.Ink2Write(y, hostY))
	return true
}

func (p *ink2Prefill) verifyExperts(e *ink2Experts, ids, x ink2Ref, xDiv, xStride int, y ink2Ref, rows, npairs int) bool {
	if e.demandPaged {
		return false
	}
	s := p.s
	ve, ok := s.be.(compute.Inkling2VerifyMoE)
	if !ok || s.err != nil {
		return s.err != nil
	}
	ok, err := ve.Ink2VExperts(e.stack, rows, ids, x, xDiv, xStride, y, npairs, e.scale)
	p.fail(err)
	return ok || err != nil
}

func (p *ink2Prefill) pairExperts(e *ink2Experts, ids, x ink2Ref, xStride int, y ink2Ref, rows, npairs int, usePtrs bool) {
	s := p.s
	if s.err != nil {
		return
	}
	var (
		ok  bool
		err error
	)
	if usePtrs && s.ptrDev != nil && e.devPtrs != nil {
		ok, err = s.ptrDev.Ink2ExpertMatVecPtrs(e.stack, e.devPtrs, rows, ids, x, xStride, y, npairs, e.scale, nil)
	} else if !e.demandPaged {
		ok, err = s.dev.Ink2ExpertMatVec(e.stack, rows, ids, x, xStride, y, npairs, e.scale, nil)
	}
	if err == nil && !ok {
		if e.demandPaged {
			p.fail(fmt.Errorf("inkling2 verify: demand-paged experts require pointer-table kernel"))
			return
		}
		if len(e.views) > 0 {
			var scaleFn func() error
			if e.scale.T.Buf() != nil {
				scaleFn = func() error { return s.dev.Ink2ExpertScale(y, ids, e.scale, npairs, rows) }
			}
			p.fail(runHostRoutedExpertPairs(
				e.stack.Dtype,
				len(e.views),
				e.demandPaged,
				func() ([]int32, error) { return s.dev.Ink2ReadInts(ids, npairs) },
				func(eid, pairIdx int) error {
					return s.dev.Ink2MatVec(e.views[eid], at(x, pairIdx*xStride), at(y, pairIdx*rows))
				},
				scaleFn,
			))
			return
		}
		err = fmt.Errorf("inkling2 verify: expert dtype %s has no indexed kernel", e.stack.Dtype)
	}
	p.fail(err)
}

func (p *ink2Prefill) forward(last bool) {
	s := p.s
	if s != nil {
		defer func() {
			if rerr := reclaimInkling2LRUPools(s.layerPools, s.ptrDev); rerr != nil {
				p.fail(rerr)
			}
		}()
	}
	hp := s.hp
	h := hp.Hidden
	in := p.in
	if in.T.Buf() == nil {
		in = s.prefillIn
	}
	var cur ink2Ref
	if p.fp8Arena != nil && !p.verify {
		tmpCur := p.tmp(p.T * h)
		p.rmsInto(in, s.tokNorm, tmpCur, h, hp.NormEps)
		cur = p.quantizeKeep(tmpCur, p.T, h)
	} else {
		cur = p.hold(p.T * h)
		p.rmsInto(in, s.tokNorm, cur, h, hp.NormEps)
	}
	var taps []ink2Ref
	nv := 0
	visit := func() {
		p.scrOff = 0
		clear(p.q8)
		clear(p.q8MMQ)
		if s.draft != nil {
			for _, v := range s.draft.tapVisits() {
				if v == nv {
					taps = append(taps, cur)
				}
			}
		}
		nv++
	}
	var blocks []ink2Ref
	for il := 0; il < hp.CoreStart; il++ {
		visit()
		cur = p.layer(il, il, cur, &blocks, nil, nil)
	}
	prelude := cur
	preludeBlocks := append([]ink2Ref(nil), blocks...)
	core := hp.CoreEnd - hp.CoreStart
	for pass := 0; pass < hp.Passes; pass++ {
		var bank []ink2Ref
		var bankOut ink2Ref
		if pass > 0 {
			bank = append(bank, blocks[len(preludeBlocks)+1:]...)
			bankOut = cur
			cur = prelude
			blocks = append([]ink2Ref(nil), preludeBlocks...)
		}
		for ip := hp.CoreStart; ip < hp.CoreEnd; ip++ {
			visit()
			if pass == 0 {
				cur = p.layer(ip, ip, cur, &blocks, nil, nil)
				continue
			}
			slot := hp.Layers + (pass-1)*core + (ip - hp.CoreStart)
			c := &s.ctrls[ip-hp.CoreStart]
			msgs := p.mix(with(bank, bankOut), c.msgQ, 4)
			cur = p.layer(slot, ip, cur, &blocks, msgs, c)
		}
	}
	for il := hp.CoreEnd; il < hp.Layers; il++ {
		visit()
		cur = p.layer(il, il, cur, &blocks, nil, nil)
	}
	p.scrOff = 0
	if p.verify {
		final := p.headRows(blocks, cur)
		if s.draft != nil {
			s.draft.commitTaps(p, append(taps, final))
		}
		return
	}
	if s.draft != nil {
		x := p.mixNorm(with(blocks, cur), s.outResQ, 1, []ink2Ref{s.outNorm})[0]
		s.draft.commitTaps(p, append(taps, x))
	}
	if p.cohort != nil {
		p.cohort.head(p, blocks, cur)
		return
	}
	if !last {
		return
	}
	p.scrOff = 0
	lastRow := func(r ink2Ref) ink2Ref {
		if p.fp8Arena != nil && r.T.Buf() == p.keep.T.Buf() {
			if scales, ok := p.keepScales[r.Off]; ok && h%4 == 0 {
				dst := p.tmp(h)
				if s.err == nil {
					p.fail(p.fp8Arena.Ink2PDequantFP8(at(r, (p.T-1)*h/4), at(scales, p.T-1), dst, 1, h))
				}
				return dst
			}
			return at(p.readKeep(r), (p.T-1)*h)
		}
		return at(r, (p.T-1)*h)
	}
	states := make([]ink2Ref, 0, len(blocks)+1)
	for _, b := range blocks {
		states = append(states, lastRow(b))
	}
	states = append(states, lastRow(cur))
	x := p.tmp(h)
	if s.err == nil {
		p.fail(s.dev.Ink2Mix(states, s.outResQ, 1, nil, 0, x, h))
	}
	xn := p.tmp(h)
	if s.err == nil {
		p.fail(s.dev.Ink2RMS(x, s.outNorm, xn, 1, h, hp.NormEps))
	}
	logits := p.tmp(s.output.rows)
	s.logits = logits
	if s.err == nil {
		p.fail(s.dev.Ink2MatVec(s.output.t, xn, logits))
	}
	if s.err == nil {
		p.fail(s.dev.Ink2SoftcapArgmax(logits, hp.VocabUnpadded, hp.FinalLogitSoftcap, s.argIdx))
	}
}

func (s *inkling2Resident) ensurePrefillArenas(T int) {
	if s.prefillKeep.T.Buf() != nil && T <= s.prefillCap {
		return
	}
	T = max(T, s.prefillCap)
	if s.prefillKeep.T.Buf() != nil {
		s.dropCaptures()
		s.release(s.prefillKeep, s.prefillScr, s.prefillIn)
		inkling2TrimIdle(s.be)
	}
	keep, scr := s.prefillArenas(T)
	s.prefillKeep, s.prefillScr = s.alloc(keep), s.alloc(scr)
	s.prefillIn = s.alloc(T * s.hp.Hidden)
	s.prefillCap = T
	if s.err != nil {
		s.prefillKeep, s.prefillScr, s.prefillIn, s.prefillCap = ink2Ref{}, ink2Ref{}, ink2Ref{}, 0
	}
}

func (p *ink2Prefill) headRows(blocks []ink2Ref, cur ink2Ref) ink2Ref {
	s := p.s
	hp := s.hp
	xn := p.mixNorm(with(blocks, cur), s.outResQ, 1, []ink2Ref{s.outNorm})[0]
	rows := s.output.rows
	if s.err == nil {
		ok, err := p.vd.Ink2VRows(s.output.t, xn, s.verifyLogits, p.T)
		if err == nil && !ok {
			err = p.pd.Ink2PMatMul(s.output.t, xn, s.verifyLogits, p.T)
		}
		p.fail(err)
	}
	for t := 0; t < p.T && s.err == nil; t++ {
		p.fail(s.dev.Ink2SoftcapArgmax(at(s.verifyLogits, t*rows), hp.VocabUnpadded, hp.FinalLogitSoftcap, at(s.verifyIdx, 4*t)))
	}
	return xn
}
