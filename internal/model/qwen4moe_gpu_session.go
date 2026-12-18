package model

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	qwen4GPUPrefillPanelCap = 512
	qwen4QSAKVFlagFP16      = 1 << 16
	qwen4QSAKVFlagBF16      = 2 << 16
)

var (
	qwen4GraphMu    sync.Mutex
	qwen4GraphOwner *qwen4MoeGPUSession
	qwen4BatchGraph = newQwen4BatchGraphTracker()
)

type qwen4BatchGraphState uint8

const (
	qwen4BatchGraphEmpty qwen4BatchGraphState = iota
	qwen4BatchGraphArmed
	qwen4BatchGraphInvalidated
)

type qwen4BatchGraphAction uint8

const (
	qwen4BatchGraphActionEager qwen4BatchGraphAction = iota
	qwen4BatchGraphActionCapture
	qwen4BatchGraphActionReplay
)

type qwen4BatchGraphEligibility struct {
	Enabled          bool
	SteadyState      bool
	StaticPointers   bool
	NoKVGrowth       bool
	LanesFingerprint uint64
}

func (e qwen4BatchGraphEligibility) Safe() bool {
	return e.Enabled && e.SteadyState && e.StaticPointers && e.NoKVGrowth
}

func (e qwen4BatchGraphEligibility) Eligible() bool {
	return e.Safe()
}

type qwen4BatchGraphBucket struct {
	BatchSize        int
	owner            *BatchSession
	LanesFingerprint uint64
	TIREpoch         uint64
	PolicyGen        uint64
	State            qwen4BatchGraphState
	Captured         bool
	CaptureFailed    bool
	Invalidations    uint64
	Recaptures       uint64
	Captures         uint64
	Replays          uint64
	SteadySteps      uint64
}

type qwen4BatchGraphTracker struct {
	buckets     map[int]*qwen4BatchGraphBucket
	activeBatch int
}

func newQwen4BatchGraphTracker() *qwen4BatchGraphTracker {
	return &qwen4BatchGraphTracker{
		buckets: make(map[int]*qwen4BatchGraphBucket),
	}
}

func qwen4BatchGraphEnabled() bool {
	if os.Getenv("TRANTOR_QWEN4_NO_GRAPH") == "1" {
		return false
	}
	if v := os.Getenv("TRANTOR_QWEN4_BATCH_GRAPH"); v == "0" {
		return false
	}
	return true
}

func (g *qwen4BatchGraphTracker) beginStep(
	batchSize int,
	owner *BatchSession,
	elig qwen4BatchGraphEligibility,
	tirEpoch, policyGen uint64,
	resetFn func(),
) (qwen4BatchGraphBucket, bool) {
	qwen4GraphMu.Lock()
	defer qwen4GraphMu.Unlock()

	if qwen4GraphOwner != nil && (qwen4GraphOwner.graphGen != tirEpoch || qwen4GraphOwner.policyGen != policyGen) {
		qwen4GraphOwner.graphReady = false
		if qwen4GraphOwner.ops != nil {
			qwen4GraphOwner.ops.Qwen4MoeGraphReset()
		}
		qwen4GraphOwner = nil
	}

	calledReset := false
	doReset := func() {
		if !calledReset && resetFn != nil {
			resetFn()
			calledReset = true
		}
	}

	if g.activeBatch != 0 && g.activeBatch != batchSize {
		if prev, ok := g.buckets[g.activeBatch]; ok && prev.State == qwen4BatchGraphArmed {
			prev.State = qwen4BatchGraphInvalidated
			prev.Captured = false
			prev.CaptureFailed = false
			prev.SteadySteps = 0
			prev.Invalidations++
			doReset()
		}
		g.activeBatch = 0
	}

	b, ok := g.buckets[batchSize]
	if !ok {
		b = &qwen4BatchGraphBucket{BatchSize: batchSize}
		g.buckets[batchSize] = b
	}

	invalidated := false
	if b.State == qwen4BatchGraphArmed {
		if b.TIREpoch != tirEpoch || b.PolicyGen != policyGen || b.owner != owner || b.LanesFingerprint != elig.LanesFingerprint || !elig.Safe() {
			b.State = qwen4BatchGraphInvalidated
			b.Captured = false
			b.CaptureFailed = false
			b.SteadySteps = 0
			b.Invalidations++
			invalidated = true
			if g.activeBatch == batchSize {
				g.activeBatch = 0
			}
			doReset()
		}
	}

	if elig.Safe() {
		if b.State != qwen4BatchGraphArmed {
			b.owner = owner
			b.LanesFingerprint = elig.LanesFingerprint
			b.TIREpoch = tirEpoch
			b.PolicyGen = policyGen
			b.State = qwen4BatchGraphArmed
			b.Captured = false
			b.CaptureFailed = false
			b.SteadySteps = 0
			b.Recaptures++
		}
		b.SteadySteps++
		g.activeBatch = batchSize
	}
	return *b, invalidated
}

func (g *qwen4BatchGraphTracker) actionForStep(batchSize int, elig qwen4BatchGraphEligibility) qwen4BatchGraphAction {
	if !elig.Eligible() {
		return qwen4BatchGraphActionEager
	}
	qwen4GraphMu.Lock()
	defer qwen4GraphMu.Unlock()
	b, ok := g.buckets[batchSize]
	if !ok || b.State != qwen4BatchGraphArmed || b.CaptureFailed {
		return qwen4BatchGraphActionEager
	}
	if b.Captured {
		return qwen4BatchGraphActionReplay
	}
	if b.SteadySteps >= 2 {
		return qwen4BatchGraphActionCapture
	}
	return qwen4BatchGraphActionEager
}

func (g *qwen4BatchGraphTracker) markCaptured(batchSize int) {
	qwen4GraphMu.Lock()
	defer qwen4GraphMu.Unlock()
	if b, ok := g.buckets[batchSize]; ok && b.State == qwen4BatchGraphArmed {
		b.Captured = true
		b.Captures++
	}
}

func (g *qwen4BatchGraphTracker) markReplayed(batchSize int) {
	qwen4GraphMu.Lock()
	defer qwen4GraphMu.Unlock()
	if b, ok := g.buckets[batchSize]; ok && b.State == qwen4BatchGraphArmed && b.Captured {
		b.Replays++
	}
}

func (g *qwen4BatchGraphTracker) markCaptureFailed(batchSize int, resetFn func()) {
	qwen4GraphMu.Lock()
	defer qwen4GraphMu.Unlock()
	if b, ok := g.buckets[batchSize]; ok {
		b.Captured = false
		b.CaptureFailed = true
		b.Invalidations++
	}
	if g.activeBatch == batchSize {
		g.activeBatch = 0
	}
	if resetFn != nil {
		resetFn()
	}
}

func (g *qwen4BatchGraphTracker) invalidateAllLocked(resetFn func()) {
	calledReset := false
	for _, b := range g.buckets {
		if b.State == qwen4BatchGraphArmed {
			b.State = qwen4BatchGraphInvalidated
			b.Captured = false
			b.CaptureFailed = false
			b.SteadySteps = 0
			b.Invalidations++
			if !calledReset && resetFn != nil {
				resetFn()
				calledReset = true
			}
		}
	}
	g.activeBatch = 0
}

func (g *qwen4BatchGraphTracker) snapshot(batchSize int) (qwen4BatchGraphBucket, bool) {
	qwen4GraphMu.Lock()
	defer qwen4GraphMu.Unlock()
	b, ok := g.buckets[batchSize]
	if !ok {
		return qwen4BatchGraphBucket{}, false
	}
	return *b, true
}

type qwen4GPULayer struct {
	kind          string
	hcAttnNorm    compute.Tensor
	hcAttnDownInj compute.Tensor
	hcAttnUp      compute.Tensor
	hcFFNNorm     compute.Tensor
	hcFFNDownInj  compute.Tensor
	hcFFNUp       compute.Tensor

	gdnQKVGate compute.Tensor
	gdnBA      compute.Tensor
	gdnConvW   compute.Tensor
	gdnALog    compute.Tensor
	gdnDtBias  compute.Tensor
	gdnNormW   compute.Tensor
	gdnOutProj compute.Tensor
	gdnConv    compute.Tensor
	gdnRec     compute.Tensor
	gdnRingLen int

	qsaQ      compute.Tensor
	qsaK      compute.Tensor
	qsaV      compute.Tensor
	qsaO      compute.Tensor
	qsaQNorm  compute.Tensor
	qsaKNorm  compute.Tensor
	qsaKCache compute.Tensor
	qsaVCache compute.Tensor
	qsaCurPos int

	moeGate      compute.Tensor
	shGate       compute.Tensor
	shUp         compute.Tensor
	shDown       compute.Tensor
	shGateInp    compute.Tensor
	hasShared    bool
	hasShGateInp bool
}

type qwen4BatchMoEScratch struct {
	rtIDs      []int32
	rtW        []float32
	bucketHead []int32
	bucketNext []int32
	bucketTok  []int32
	bucketW    []float32
	hEIDs      []int32
	hOffsets   []int32
	hRowIDs    []int32
	hTokM      []int32
	hTokW      []float32
	tokSlot    []int
}

func (sc *qwen4BatchMoEScratch) ensure(B, nExp, topK int) {
	totalM := B * topK
	if cap(sc.rtIDs) < totalM {
		sc.rtIDs = make([]int32, totalM)
	} else {
		sc.rtIDs = sc.rtIDs[:totalM]
	}
	if cap(sc.rtW) < totalM {
		sc.rtW = make([]float32, totalM)
	} else {
		sc.rtW = sc.rtW[:totalM]
	}
	if cap(sc.bucketHead) < nExp {
		sc.bucketHead = make([]int32, nExp)
	} else {
		sc.bucketHead = sc.bucketHead[:nExp]
	}
	for i := range sc.bucketHead {
		sc.bucketHead[i] = -1
	}
	if cap(sc.bucketNext) < totalM {
		sc.bucketNext = make([]int32, totalM)
		sc.bucketTok = make([]int32, totalM)
		sc.bucketW = make([]float32, totalM)
	} else {
		sc.bucketNext = sc.bucketNext[:totalM]
		sc.bucketTok = sc.bucketTok[:totalM]
		sc.bucketW = sc.bucketW[:totalM]
	}
	if cap(sc.hEIDs) < totalM {
		sc.hEIDs = make([]int32, 0, totalM)
	} else {
		sc.hEIDs = sc.hEIDs[:0]
	}
	if cap(sc.hOffsets) < totalM+1 {
		sc.hOffsets = make([]int32, 0, totalM+1)
	} else {
		sc.hOffsets = sc.hOffsets[:0]
	}
	if cap(sc.hRowIDs) < totalM {
		sc.hRowIDs = make([]int32, 0, totalM)
	} else {
		sc.hRowIDs = sc.hRowIDs[:0]
	}
	if cap(sc.hTokM) < totalM {
		sc.hTokM = make([]int32, totalM)
		sc.hTokW = make([]float32, totalM)
	} else {
		sc.hTokM = sc.hTokM[:totalM]
		sc.hTokW = sc.hTokW[:totalM]
	}
	if cap(sc.tokSlot) < B {
		sc.tokSlot = make([]int, B)
	} else {
		sc.tokSlot = sc.tokSlot[:B]
		clear(sc.tokSlot)
	}
}

func (sc *qwen4BatchMoEScratch) packFromRoute(B, nExp, topK int) {
	totalM := B * topK
	for b := B - 1; b >= 0; b-- {
		base := b * topK
		for i := topK - 1; i >= 0; i-- {
			idx := base + i
			eid := int(sc.rtIDs[idx])
			if eid < 0 || eid >= nExp {
				continue
			}
			sc.bucketTok[idx] = int32(b)
			sc.bucketW[idx] = sc.rtW[idx]
			sc.bucketNext[idx] = sc.bucketHead[eid]
			sc.bucketHead[eid] = int32(idx)
		}
	}
	for eid := 0; eid < nExp; eid++ {
		node := sc.bucketHead[eid]
		if node < 0 {
			continue
		}
		sc.hEIDs = append(sc.hEIDs, int32(eid))
		sc.hOffsets = append(sc.hOffsets, int32(len(sc.hRowIDs)))
		for node >= 0 {
			tok := int(sc.bucketTok[node])
			mIdx := len(sc.hRowIDs)
			sc.hRowIDs = append(sc.hRowIDs, int32(tok))
			kIdx := sc.tokSlot[tok]
			sc.tokSlot[tok] = kIdx + 1
			if tok*topK+kIdx < totalM {
				sc.hTokM[tok*topK+kIdx] = int32(mIdx)
				sc.hTokW[tok*topK+kIdx] = sc.bucketW[node]
			}
			node = sc.bucketNext[node]
		}
	}
	sc.hOffsets = append(sc.hOffsets, int32(len(sc.hRowIDs)))
}

type qwen4BatchStepScratch struct {
	posT        []int
	posH        []int
	posW        []int
	hostStreams []float32
	convRings   []compute.Tensor
	recStates   []compute.Tensor
	kCaches     []compute.Tensor
	vCaches     []compute.Tensor
	ringLens    []int32
	curPos32    []int32
	posT32      []int32
	posH32      []int32
	posW32      []int32
	pleStates   []*Qwen4MoePLEState
}

func (sc *qwen4BatchStepScratch) ensure(B, hcDim int, needFastPtrs, needPLE, needHostStreams bool) {
	if cap(sc.posT) < B {
		sc.posT = make([]int, B)
		sc.posH = make([]int, B)
		sc.posW = make([]int, B)
	} else {
		sc.posT = sc.posT[:B]
		sc.posH = sc.posH[:B]
		sc.posW = sc.posW[:B]
	}
	if needHostStreams {
		need := B * hcDim
		if cap(sc.hostStreams) < need {
			sc.hostStreams = make([]float32, need)
		} else {
			sc.hostStreams = sc.hostStreams[:need]
		}
	}
	if needFastPtrs {
		if cap(sc.convRings) < B {
			sc.convRings = make([]compute.Tensor, B)
			sc.recStates = make([]compute.Tensor, B)
			sc.kCaches = make([]compute.Tensor, B)
			sc.vCaches = make([]compute.Tensor, B)
			sc.ringLens = make([]int32, B)
			sc.curPos32 = make([]int32, B)
			sc.posT32 = make([]int32, B)
			sc.posH32 = make([]int32, B)
			sc.posW32 = make([]int32, B)
		} else {
			sc.convRings = sc.convRings[:B]
			sc.recStates = sc.recStates[:B]
			sc.kCaches = sc.kCaches[:B]
			sc.vCaches = sc.vCaches[:B]
			sc.ringLens = sc.ringLens[:B]
			sc.curPos32 = sc.curPos32[:B]
			sc.posT32 = sc.posT32[:B]
			sc.posH32 = sc.posH32[:B]
			sc.posW32 = sc.posW32[:B]
		}
	}
	if needPLE {
		if cap(sc.pleStates) < B {
			sc.pleStates = make([]*Qwen4MoePLEState, B)
		} else {
			sc.pleStates = sc.pleStates[:B]
		}
	}
}

type qwen4GPUPrefillBufs struct {
	capP         int
	moeScratch   qwen4BatchMoEScratch
	batchScratch qwen4BatchStepScratch
	pStreams     compute.Tensor
	pNormed      compute.Tensor
	pDownInj     compute.Tensor
	pDown        compute.Tensor
	pUp          compute.Tensor
	pCollapsed   compute.Tensor
	pAttnOut     compute.Tensor
	pGDNQKVZ     compute.Tensor
	pGDNBA       compute.Tensor
	pGDNCore     compute.Tensor
	pQRaw        compute.Tensor
	pKIn         compute.Tensor
	pVIn         compute.Tensor
	pQSACore     compute.Tensor
	pGateLogits  compute.Tensor
	pMoEOut      compute.Tensor
	pShGate      compute.Tensor
	pShUp        compute.Tensor
	pShMid       compute.Tensor
	pShDown      compute.Tensor
	pGatherX     compute.Tensor
	pExpG        compute.Tensor
	pExpU        compute.Tensor
	pExpMid      compute.Tensor
	pExpDown     compute.Tensor
	pDevRowIDs   compute.Tensor
	pDevWeights  compute.Tensor
	pPLEGathered compute.Tensor
	pPLEKey      compute.Tensor
	pPLEVal      compute.Tensor
	pPLEKeyNorm  compute.Tensor
	pPLEQNorm    compute.Tensor
	pPLEGV       compute.Tensor
	pPLEConvIn   compute.Tensor
	pleHostBuf   []float32
	pBatchLogits compute.Tensor
	pBatchLogCap int
}

type qwen4MoeGPUSession struct {
	s           *Session
	be          compute.Backend
	ops         compute.Qwen4MoeKernelOps
	fastOps     compute.Qwen4MoeDecodeFastOps
	hybrid      *qwen4HybridMoE
	pool        *qwen4ExpertVRAMLRU
	params      *Qwen4MoeForwardParams
	cursor      *MRoPECursor
	maxPos      int
	maxPosLimit int
	hcCount     int
	hcRank      int
	hidden      int
	hcDim       int
	eps         float32
	gain1p      bool

	maxConvDim    int
	maxVDim       int
	maxNVHeads    int
	maxQProj      int
	maxQDim       int
	maxKVDim      int
	maxNumExperts int
	maxTopK       int
	maxMoEInter   int
	maxShInter    int

	dStreams       compute.Tensor
	dNormed        compute.Tensor
	dDownInj       compute.Tensor
	dDown          compute.Tensor
	dUp            compute.Tensor
	dCollapsed     compute.Tensor
	dAttnOut       compute.Tensor
	dGDNQKVZ       compute.Tensor
	dGDNBA         compute.Tensor
	dGDNConv       compute.Tensor
	dGDNCore       compute.Tensor
	dQRaw          compute.Tensor
	dKIn           compute.Tensor
	dVIn           compute.Tensor
	dQBuf          compute.Tensor
	dGateBuf       compute.Tensor
	dQSACore       compute.Tensor
	dGateLogits    compute.Tensor
	dMoEOut        compute.Tensor
	dShGate        compute.Tensor
	dShUp          compute.Tensor
	dShMid         compute.Tensor
	dShDown        compute.Tensor
	dExpG          compute.Tensor
	dExpU          compute.Tensor
	dExpMid        compute.Tensor
	dExpDown       compute.Tensor
	dTopIDs        compute.Tensor
	dExpW          compute.Tensor
	dLogits        compute.Tensor
	dArgmaxIdx     compute.Tensor
	greedyRetained bool
	graphReady     bool
	graphGen       uint64
	policyGen      uint64
	graphEagerWarm bool
	graphDisabled  bool
	graphStart     int
	graphEnd       int
	graphHasHead   bool
	dQ8Scratch     compute.Tensor

	hasPLE       bool
	pleLayerIdx  int
	pleAdvised   bool
	pleState     *Qwen4MoePLEState
	devPLE       *qwen4DevicePLE
	qsaKVDtype   string
	pleRingLen   int
	pleRingCap   int
	dPLEGathered compute.Tensor
	dPLEKey      compute.Tensor
	dPLEVal      compute.Tensor
	dPLEKeyNorm  compute.Tensor
	dPLEQNorm    compute.Tensor
	dPLEGV       compute.Tensor
	dPLEConvIn   compute.Tensor
	dPLERing     compute.Tensor
	pleKeyW      compute.Tensor
	pleValW      compute.Tensor
	pleNormKeyW  compute.Tensor
	pleNormQryW  compute.Tensor
	pleNormConvW compute.Tensor
	pleConvW     compute.Tensor

	outHCNorm compute.Tensor
	outHCDown compute.Tensor
	outHCUp   compute.Tensor
	lmHeadW   compute.Tensor

	prefillBufs  *qwen4GPUPrefillBufs
	prefillArena *qwen4PrefillArena

	layers   []qwen4GPULayer
	owned    []compute.Tensor
	embedBuf []float32
	pleBuf   []float32
	gatePtrs []unsafe.Pointer
	upPtrs   []unsafe.Pointer
	downPtrs []unsafe.Pointer
}

type qwen4SmallWeightKey struct {
	m   *Model
	be  compute.Backend
	key string
}

var qwen4SmallWeightCache sync.Map

func qwen4DecodeFastEnabled() bool {
	return os.Getenv("TRANTOR_QWEN4_DECODE_FAST") != "0"
}

func (g *qwen4MoeGPUSession) qsaKVHalf() bool {
	return g != nil && (g.qsaKVDtype == "fp16" || g.qsaKVDtype == "bf16")
}

func (g *qwen4MoeGPUSession) qsaKVCacheElems(positions, kvDim int) int {
	n := positions * kvDim
	if g.qsaKVHalf() {
		return (n + 1) / 2
	}
	return n
}

func (g *qwen4MoeGPUSession) encodeQSASecH(secH int) int {
	switch g.qsaKVDtype {
	case "fp16":
		return (secH & 0xFFFF) | qwen4QSAKVFlagFP16
	case "bf16":
		return (secH & 0xFFFF) | qwen4QSAKVFlagBF16
	default:
		return secH
	}
}

func (g *qwen4MoeGPUSession) encodeQSAHeadDim(headDim int) int {
	switch g.qsaKVDtype {
	case "fp16":
		return (headDim & 0xFFFF) | qwen4QSAKVFlagFP16
	case "bf16":
		return (headDim & 0xFFFF) | qwen4QSAKVFlagBF16
	default:
		return headDim
	}
}

func (g *qwen4MoeGPUSession) ensureQSACapacityKV(needPos int) error {
	if !g.qsaKVHalf() {
		return g.ensureQSACapacity(needPos)
	}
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
		growBytes += int64(g.qsaKVCacheElems(newMax, kvDim)) * 2 * 4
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
		newCount := g.qsaKVCacheElems(newMax, kvDim)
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
			copyElems := g.qsaKVCacheElems(gl.qsaCurPos, kvDim)
			if err := g.ops.Qwen4MoeCopySlice(gl.qsaKCache, 0, newK, 0, copyElems); err != nil {
				g.be.Free(newK)
				g.be.Free(newV)
				return err
			}
			if err := g.ops.Qwen4MoeCopySlice(gl.qsaVCache, 0, newV, 0, copyElems); err != nil {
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

func (g *qwen4MoeGPUSession) advisePLEHugepage() {
	if g == nil || g.pleAdvised || g.s == nil || g.s.M == nil {
		return
	}
	g.pleAdvised = true
	if table := qwen4MoeTensor(g.s.M, "ple_embedding.weight"); len(table) > 0 {
		raw := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(table))), len(table)*4)
		_ = adviseMmapHugepage(raw)
	} else if table := qwen4MoeTensor(g.s.M, "per_layer_token_embd.weight"); len(table) > 0 {
		raw := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(table))), len(table)*4)
		_ = adviseMmapHugepage(raw)
	}
	if f, ok := g.s.M.qwen4PLECloser.(*os.File); ok && f != nil {
		if info, err := f.Stat(); err == nil && info.Size() > 0 {
			_ = fadviseWillNeed(f, 0, info.Size())
		}
	}
}

func qwen4InitialAllocMaxPos(resolvedInitial int, be compute.Backend) int {
	if resolvedInitial <= 0 {
		return 1
	}
	if os.Getenv("TRANTOR_QWEN4_MAX_POS") != "" {
		return resolvedInitial
	}
	capInit := 1024
	if total, free, ok := compute.DeviceMemoryInfo(be); ok {
		if total >= qwen4AllVRAMThresholdBytes {
			capInit = 2048
		} else if total > 0 && free > 0 {
			if free < (2560 << 20) {
				capInit = 256
			} else if free < (4096 << 20) {
				capInit = 512
			}
		}
	}
	if resolvedInitial < capInit {
		return resolvedInitial
	}
	return capInit
}

func qwen4NextQSAMaxPos(curMax, needPos, limit int, be compute.Backend) int {
	var newMax int
	if total, free, ok := compute.DeviceMemoryInfo(be); ok && total > 0 && total < qwen4AllVRAMThresholdBytes {
		if free > 0 && free < (3072<<20) {
			newMax = ((needPos + 64 + 255) / 256) * 256
		} else {
			newMax = ((needPos + 512 + 1023) / 1024) * 1024
		}
	} else {
		newMax = curMax * 2
		if newMax < needPos+256 {
			newMax = needPos + 256
		}
	}
	if limit > 0 && newMax > limit {
		newMax = limit
	}
	if newMax < needPos {
		newMax = needPos
	}
	return newMax
}

func (g *qwen4MoeGPUSession) allocZeroDetached(shape []int, label string) (compute.Tensor, error) {
	if zOps, ok := g.be.(compute.Qwen4MoeZeroAllocOps); ok && zOps != nil {
		t, err := zOps.Qwen4MoeAllocZeroF32(shape, compute.MemoryActivation, label)
		if err != nil {
			return compute.Tensor{}, err
		}
		if t.Buf() == nil {
			return compute.Tensor{}, fmt.Errorf("qwen4moe gpu: zero alloc %s returned nil buffer", label)
		}
		return t, nil
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	t := uploadHostF32Class(g.be, shape, make([]float32, n), compute.MemoryActivation, label)
	if t.Buf() == nil {
		return compute.Tensor{}, fmt.Errorf("qwen4moe gpu: upload zero %s returned nil buffer", label)
	}
	return t, nil
}

func (g *qwen4MoeGPUSession) allocZero(shape []int, label string) compute.Tensor {
	t, err := g.allocZeroDetached(shape, label)
	if err != nil {
		panic(err)
	}
	g.owned = append(g.owned, t)
	return t
}

func (g *qwen4MoeGPUSession) uploadSmallF32(data []float32, shape []int, label string) compute.Tensor {
	if len(data) == 0 {
		return compute.Tensor{}
	}
	t := uploadHostF32Class(g.be, shape, data, compute.MemoryWeights, label)
	g.owned = append(g.owned, t)
	return t
}

func (g *qwen4MoeGPUSession) uploadSmallWeightCached(cacheKey string, data []float32, shape []int, label string) compute.Tensor {
	if len(data) == 0 {
		return compute.Tensor{}
	}
	if g.s == nil || g.s.M == nil {
		return g.uploadSmallF32(data, shape, label)
	}
	k := qwen4SmallWeightKey{m: g.s.M, be: g.be, key: cacheKey}
	if v, ok := qwen4SmallWeightCache.Load(k); ok {
		return v.(compute.Tensor)
	}
	t := uploadHostF32Class(g.be, shape, data, compute.MemoryWeights, label)
	if actual, loaded := qwen4SmallWeightCache.LoadOrStore(k, t); loaded {
		g.be.Free(t)
		return actual.(compute.Tensor)
	}
	return t
}

type qwen4GPUSessionPoolKey struct {
	m  *Model
	be compute.Backend
}

type qwen4GPUSessionPoolEntry struct {
	mu   sync.Mutex
	free []*qwen4MoeGPUSession
}

var qwen4GPUSessionPools sync.Map

func qwen4GetSessionPool(m *Model, be compute.Backend) *qwen4GPUSessionPoolEntry {
	if m == nil || be == nil {
		return nil
	}
	key := qwen4GPUSessionPoolKey{m: m, be: be}
	if v, ok := qwen4GPUSessionPools.Load(key); ok {
		return v.(*qwen4GPUSessionPoolEntry)
	}
	entry := &qwen4GPUSessionPoolEntry{}
	actual, _ := qwen4GPUSessionPools.LoadOrStore(key, entry)
	return actual.(*qwen4GPUSessionPoolEntry)
}

const qwen4MinFreeHeadroomBytes = int64(512) << 20

var (
	qwen4LRUMu               sync.Mutex
	qwen4SharedDecodeScratch sync.Map
)

type qwen4DecodeScratchBufs struct {
	hcDim         int
	hcRank        int
	hcCount       int
	hidden        int
	vocab         int
	maxConvDim    int
	maxVDim       int
	maxNVHeads    int
	maxQProj      int
	maxQDim       int
	maxKVDim      int
	maxNumExperts int
	maxTopK       int
	maxMoEInter   int
	maxShInter    int
	q8MaxIn       int
	hasPLE        bool

	dNormed      compute.Tensor
	dDownInj     compute.Tensor
	dDown        compute.Tensor
	dUp          compute.Tensor
	dCollapsed   compute.Tensor
	dAttnOut     compute.Tensor
	dMoEOut      compute.Tensor
	dLogits      compute.Tensor
	dArgmaxIdx   compute.Tensor
	dGDNQKVZ     compute.Tensor
	dGDNBA       compute.Tensor
	dGDNConv     compute.Tensor
	dGDNCore     compute.Tensor
	dQRaw        compute.Tensor
	dKIn         compute.Tensor
	dVIn         compute.Tensor
	dQBuf        compute.Tensor
	dGateBuf     compute.Tensor
	dQSACore     compute.Tensor
	dGateLogits  compute.Tensor
	dShGate      compute.Tensor
	dShUp        compute.Tensor
	dShMid       compute.Tensor
	dShDown      compute.Tensor
	dExpG        compute.Tensor
	dExpU        compute.Tensor
	dExpMid      compute.Tensor
	dExpDown     compute.Tensor
	dTopIDs      compute.Tensor
	dExpW        compute.Tensor
	dQ8Scratch   compute.Tensor
	dPLEGathered compute.Tensor
	dPLEKey      compute.Tensor
	dPLEVal      compute.Tensor
	dPLEKeyNorm  compute.Tensor
	dPLEQNorm    compute.Tensor
	dPLEGV       compute.Tensor
	dPLEConvIn   compute.Tensor
	owned        []compute.Tensor
}

func (p *qwen4DecodeScratchBufs) matches(g *qwen4MoeGPUSession, q8MaxIn int) bool {
	return p != nil &&
		p.hcDim == g.hcDim &&
		p.hcRank == g.hcRank &&
		p.hcCount == g.hcCount &&
		p.hidden == g.hidden &&
		p.vocab == g.params.VocabSize &&
		p.maxConvDim == g.maxConvDim &&
		p.maxVDim == g.maxVDim &&
		p.maxNVHeads == g.maxNVHeads &&
		p.maxQProj == g.maxQProj &&
		p.maxQDim == g.maxQDim &&
		p.maxKVDim == g.maxKVDim &&
		p.maxNumExperts == g.maxNumExperts &&
		p.maxTopK == g.maxTopK &&
		p.maxMoEInter == g.maxMoEInter &&
		p.maxShInter == g.maxShInter &&
		p.q8MaxIn == q8MaxIn &&
		p.hasPLE == g.hasPLE
}

func (p *qwen4DecodeScratchBufs) bindTo(g *qwen4MoeGPUSession) {
	g.dNormed = p.dNormed
	g.dDownInj = p.dDownInj
	g.dDown = p.dDown
	g.dUp = p.dUp
	g.dCollapsed = p.dCollapsed
	g.dAttnOut = p.dAttnOut
	g.dMoEOut = p.dMoEOut
	g.dLogits = p.dLogits
	g.dArgmaxIdx = p.dArgmaxIdx
	g.dGDNQKVZ = p.dGDNQKVZ
	g.dGDNBA = p.dGDNBA
	g.dGDNConv = p.dGDNConv
	g.dGDNCore = p.dGDNCore
	g.dQRaw = p.dQRaw
	g.dKIn = p.dKIn
	g.dVIn = p.dVIn
	g.dQBuf = p.dQBuf
	g.dGateBuf = p.dGateBuf
	g.dQSACore = p.dQSACore
	g.dGateLogits = p.dGateLogits
	g.dShGate = p.dShGate
	g.dShUp = p.dShUp
	g.dShMid = p.dShMid
	g.dShDown = p.dShDown
	g.dExpG = p.dExpG
	g.dExpU = p.dExpU
	g.dExpMid = p.dExpMid
	g.dExpDown = p.dExpDown
	g.dTopIDs = p.dTopIDs
	g.dExpW = p.dExpW
	g.dQ8Scratch = p.dQ8Scratch
	g.dPLEGathered = p.dPLEGathered
	g.dPLEKey = p.dPLEKey
	g.dPLEVal = p.dPLEVal
	g.dPLEKeyNorm = p.dPLEKeyNorm
	g.dPLEQNorm = p.dPLEQNorm
	g.dPLEGV = p.dPLEGV
	g.dPLEConvIn = p.dPLEConvIn
}

func (g *qwen4MoeGPUSession) allocDecodeScratchBufs(q8MaxIn int) *qwen4DecodeScratchBufs {
	p := &qwen4DecodeScratchBufs{
		hcDim:         g.hcDim,
		hcRank:        g.hcRank,
		hcCount:       g.hcCount,
		hidden:        g.hidden,
		vocab:         g.params.VocabSize,
		maxConvDim:    g.maxConvDim,
		maxVDim:       g.maxVDim,
		maxNVHeads:    g.maxNVHeads,
		maxQProj:      g.maxQProj,
		maxQDim:       g.maxQDim,
		maxKVDim:      g.maxKVDim,
		maxNumExperts: g.maxNumExperts,
		maxTopK:       g.maxTopK,
		maxMoEInter:   g.maxMoEInter,
		maxShInter:    g.maxShInter,
		q8MaxIn:       q8MaxIn,
		hasPLE:        g.hasPLE,
	}
	alloc := func(shape []int, label string) compute.Tensor {
		t, err := g.allocZeroDetached(shape, label)
		if err != nil {
			for _, o := range p.owned {
				g.be.Free(o)
			}
			panic(err)
		}
		p.owned = append(p.owned, t)
		return t
	}
	p.dNormed = alloc([]int{g.hcDim}, "qwen4-gpu-normed")
	p.dDownInj = alloc([]int{g.hcRank + g.hcCount}, "qwen4-gpu-downinj")
	p.dDown = alloc([]int{g.hcRank}, "qwen4-gpu-down")
	p.dUp = alloc([]int{g.hcDim}, "qwen4-gpu-up")
	p.dCollapsed = alloc([]int{g.hidden}, "qwen4-gpu-collapsed")
	p.dAttnOut = alloc([]int{g.hidden}, "qwen4-gpu-attnout")
	p.dMoEOut = alloc([]int{g.hidden}, "qwen4-gpu-moe-out")
	p.dLogits = alloc([]int{g.params.VocabSize}, "qwen4-gpu-logits")
	p.dArgmaxIdx = alloc([]int{1}, "qwen4-gpu-argmax-idx")
	if g.maxConvDim > 0 {
		p.dGDNQKVZ = alloc([]int{g.maxConvDim + g.maxVDim}, "qwen4-gpu-gdn-qkvz")
		p.dGDNBA = alloc([]int{2 * g.maxNVHeads}, "qwen4-gpu-gdn-ba")
		p.dGDNConv = alloc([]int{g.maxConvDim}, "qwen4-gpu-gdn-convout")
		p.dGDNCore = alloc([]int{g.maxVDim}, "qwen4-gpu-gdn-core")
	}
	if g.maxQDim > 0 {
		p.dQRaw = alloc([]int{g.maxQProj}, "qwen4-gpu-qraw")
		p.dKIn = alloc([]int{g.maxKVDim}, "qwen4-gpu-kin")
		p.dVIn = alloc([]int{g.maxKVDim}, "qwen4-gpu-vin")
		p.dQBuf = alloc([]int{g.maxQDim}, "qwen4-gpu-qbuf")
		p.dGateBuf = alloc([]int{g.maxQDim}, "qwen4-gpu-gatebuf")
		p.dQSACore = alloc([]int{g.maxQDim}, "qwen4-gpu-qsacore")
	}
	if g.maxNumExperts > 0 {
		p.dGateLogits = alloc([]int{g.maxNumExperts}, "qwen4-gpu-gatelogits")
	}
	if g.maxShInter > 0 {
		p.dShGate = alloc([]int{g.maxShInter}, "qwen4-gpu-shgate")
		p.dShUp = alloc([]int{g.maxShInter}, "qwen4-gpu-shup")
		p.dShMid = alloc([]int{g.maxShInter}, "qwen4-gpu-shmid")
		p.dShDown = alloc([]int{g.hidden}, "qwen4-gpu-shdown")
	}
	if g.maxTopK > 0 && g.maxMoEInter > 0 {
		p.dExpG = alloc([]int{g.maxTopK * g.maxMoEInter}, "qwen4-gpu-expg")
		p.dExpU = alloc([]int{g.maxTopK * g.maxMoEInter}, "qwen4-gpu-expu")
		p.dExpMid = alloc([]int{g.maxTopK * g.maxMoEInter}, "qwen4-gpu-expmid")
		p.dExpDown = alloc([]int{g.maxTopK * g.hidden}, "qwen4-gpu-expdown")
		p.dTopIDs = alloc([]int{g.maxTopK}, "qwen4-gpu-topids")
		p.dExpW = alloc([]int{g.maxTopK}, "qwen4-gpu-expw")
	}
	p.dQ8Scratch = alloc([]int{q8MaxIn * 2}, "qwen4-gpu-q8scratch")
	if g.hasPLE {
		p.dPLEGathered = alloc([]int{g.hidden}, "qwen4-ple-gathered")
		p.dPLEKey = alloc([]int{g.hcDim}, "qwen4-ple-key")
		p.dPLEVal = alloc([]int{g.hidden}, "qwen4-ple-val")
		p.dPLEKeyNorm = alloc([]int{g.hcDim}, "qwen4-ple-knorm")
		p.dPLEQNorm = alloc([]int{g.hcDim}, "qwen4-ple-qnorm")
		p.dPLEGV = alloc([]int{g.hcDim}, "qwen4-ple-gv")
		p.dPLEConvIn = alloc([]int{g.hcDim}, "qwen4-ple-convin")
	}
	return p
}

func (g *qwen4MoeGPUSession) attachDecodeScratch(q8MaxIn int) {
	if g.s != nil && g.s.M != nil && g.be != nil && os.Getenv("TRANTOR_QWEN4_SHARED_DECODE_SCRATCH") != "0" {
		key := qwen4GPUSessionPoolKey{m: g.s.M, be: g.be}
		if v, ok := qwen4SharedDecodeScratch.Load(key); ok {
			if p := v.(*qwen4DecodeScratchBufs); p.matches(g, q8MaxIn) {
				p.bindTo(g)
				return
			}
		}
		p := g.allocDecodeScratchBufs(q8MaxIn)
		if actual, loaded := qwen4SharedDecodeScratch.LoadOrStore(key, p); loaded {
			if ap := actual.(*qwen4DecodeScratchBufs); ap.matches(g, q8MaxIn) {
				for _, o := range p.owned {
					g.be.Free(o)
				}
				ap.bindTo(g)
				return
			}
		}
		p.bindTo(g)
		return
	}
	p := g.allocDecodeScratchBufs(q8MaxIn)
	g.owned = append(g.owned, p.owned...)
	p.bindTo(g)
}

func ReclaimQwen4SharedDecodeScratch(m *Model, be compute.Backend) bool {
	if m == nil || be == nil {
		return false
	}
	key := qwen4GPUSessionPoolKey{m: m, be: be}
	v, ok := qwen4SharedDecodeScratch.LoadAndDelete(key)
	if !ok {
		return false
	}
	p := v.(*qwen4DecodeScratchBufs)
	for _, o := range p.owned {
		be.Free(o)
	}
	p.owned = nil
	return true
}

func qwen4EstimateStateBytes(params *Qwen4MoeForwardParams, maxPos int, qsaKVHalf bool) int64 {
	if params == nil {
		return 0
	}
	hc := params.HCCount
	if hc <= 0 {
		hc = 4
	}
	hcDim := hc * params.HiddenSize
	total := int64(hcDim) * 4
	for _, lp := range params.Layers {
		if lp.Kind == "linear_attention" && lp.GDN != nil {
			kDim := lp.GDN.NumKHeads * lp.GDN.KHeadDim
			vDim := lp.GDN.NumVHeads * lp.GDN.VHeadDim
			convDim := 2*kDim + vDim
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if convK > 1 {
				total += int64((convK-1)*convDim) * 4
			}
			total += int64(lp.GDN.NumVHeads*lp.GDN.KHeadDim*lp.GDN.VHeadDim) * 4
		} else if lp.Kind == "full_attention" && lp.QSA != nil {
			kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
			elems := int64(maxPos) * int64(kvDim)
			if qsaKVHalf {
				elems = (elems + 1) / 2
			}
			total += elems * 2 * 4
		}
	}
	if params.PLE != nil && params.PLE.LookupRow != nil {
		convK := params.PLE.ConvKernel
		if convK <= 0 {
			convK = 4
		}
		dil := params.PLE.ConvDilation
		if dil <= 0 {
			dil = 3
		}
		ringCap := (convK - 1) * dil
		if ringCap > 0 {
			total += int64(ringCap*hcDim) * 4
		}
	}
	return total
}

func qwen4EnsureHeadroomOrShrinkLRU(m *Model, be compute.Backend, ops compute.Qwen4MoeKernelOps, hybrid *qwen4HybridMoE, needBytes int64) bool {
	if be == nil || ops == nil || hybrid == nil || hybrid.isAllVRAM() || needBytes <= 0 {
		return false
	}
	total, free, ok := compute.DeviceMemoryInfo(be)
	if !ok || total <= 0 || total >= qwen4AllVRAMThresholdBytes {
		return false
	}
	targetFree := needBytes + qwen4MinFreeHeadroomBytes
	if free >= targetFree {
		return false
	}
	qwen4LRUMu.Lock()
	defer qwen4LRUMu.Unlock()

	if m != nil {
		ReclaimIdleQwen4GPUSessions(m, be)
		ReclaimIdleQwen4PrefillArenas(m, be)
		if _, free2, ok2 := compute.DeviceMemoryInfo(be); ok2 && free2 >= targetFree {
			return true
		} else if ok2 {
			free = free2
		}
	}
	if globalQwen4ExpertLRU.slots.Load() <= 0 {
		return false
	}
	gStride, uStride, dStride := 0, 0, 0
	pinnedLayers, mappedLayers := 0, 0
	for l := range hybrid.vramLayers {
		if hybrid.vramLayers[l].isMapped {
			mappedLayers++
			if gStride == 0 {
				gStride = hybrid.vramLayers[l].gateStride
				uStride = hybrid.vramLayers[l].upStride
				dStride = hybrid.vramLayers[l].downStride
			}
		} else if hybrid.vramLayers[l].gatePtr != nil {
			pinnedLayers++
		}
	}
	if gStride <= 0 {
		return false
	}
	qwen4GraphMu.Lock()
	if qwen4GraphOwner != nil && qwen4GraphOwner.ops != nil {
		qwen4GraphOwner.graphReady = false
		qwen4GraphOwner.ops.Qwen4MoeGraphReset()
		qwen4GraphOwner = nil
	}
	qwen4BatchGraph.invalidateAllLocked(func() {
		ops.Qwen4MoeGraphReset()
		if bgOps, ok := be.(compute.Qwen4MoeBatchGraphOps); ok && bgOps != nil {
			bgOps.Qwen4MoeBatchGraphReset()
		}
	})
	qwen4GraphMu.Unlock()

	deficitMB := int(((targetFree - free) + (1 << 20) - 1) >> 20)
	if deficitMB < 512 {
		deficitMB = 512
	}
	curReserveMB := int(globalQwen4ExpertLRU.reserveMiB.Load())
	if curReserveMB < qwen4PolicyDefaultReserveMB {
		curReserveMB = qwen4PolicyDefaultReserveMB
	}
	newReserveMB := curReserveMB + deficitMB
	if newReserveMB > qwen4PolicyLRUReserveMaxMiB {
		newReserveMB = qwen4PolicyLRUReserveMaxMiB
	}
	ops.Qwen4MoeLRUClose()
	slots := 0
	if _, freeAfter, okAfter := compute.DeviceMemoryInfo(be); !okAfter || freeAfter > int64(newReserveMB)<<20 {
		slots = ops.Qwen4MoeLRUInit(hybrid.numLayers, hybrid.numExperts, gStride, uStride, dStride, newReserveMB)
		if slots > 0 {
			for l := range hybrid.vramLayers {
				if hybrid.vramLayers[l].isMapped {
					ops.Qwen4MoeLRURegisterLayer(l, hybrid.vramLayers[l].gatePtr, hybrid.vramLayers[l].upPtr, hybrid.vramLayers[l].downPtr)
				}
			}
		}
	}
	recordQwen4ExpertLRUInit(slots, hybrid.numLayers*hybrid.numExperts, pinnedLayers, mappedLayers, newReserveMB)
	return true
}

func ReclaimIdleQwen4GPUSessions(m *Model, be compute.Backend) int {
	pool := qwen4GetSessionPool(m, be)
	if pool == nil {
		return 0
	}
	pool.mu.Lock()
	idle := pool.free
	pool.free = nil
	pool.mu.Unlock()
	for _, g := range idle {
		g.forceClose()
	}
	return len(idle)
}

func (s *Session) tryInitQwen4MoeGPUSession() *qwen4MoeGPUSession {
	if s == nil || s.M == nil || s.Backend == nil {
		return nil
	}
	if s.qwen4GPU != nil {
		return s.qwen4GPU
	}
	ops, ok := s.Backend.(compute.Qwen4MoeKernelOps)
	if !ok || ops == nil {
		return nil
	}
	hybrid := s.M.ensureQwen4HybridMoE(s.Backend)
	var pool *qwen4ExpertVRAMLRU
	if hybrid == nil {
		pool = s.M.ensureQwen4ExpertPool(s.Backend)
		if pool == nil {
			return nil
		}
	}
	qsaKVDtype := resolveQwen4QSAKVDtype(s.Backend, LiveQwen4Policy())
	if hybrid != nil && hybrid.isAllVRAM() && os.Getenv("TRANTOR_QWEN4_SESSION_POOL") != "0" {
		if sp := qwen4GetSessionPool(s.M, s.Backend); sp != nil {
			sp.mu.Lock()
			for i := len(sp.free) - 1; i >= 0; i-- {
				cand := sp.free[i]
				if cand != nil && cand.qsaKVDtype == qsaKVDtype {
					sp.free = append(sp.free[:i], sp.free[i+1:]...)
					sp.mu.Unlock()
					cand.s = s
					cand.greedyRetained = false
					if err := cand.ResetState(); err == nil {
						s.qwen4GPU = cand
						return cand
					}
					cand.forceClose()
					sp.mu.Lock()
				}
			}
			sp.mu.Unlock()
		}
	}
	params, err := s.M.buildQwen4MoeForwardParams()
	if err != nil {
		return nil
	}
	for _, lp := range params.Layers {
		if lp.HCAttn.DownInjectName == "" || lp.HCFFN.DownInjectName == "" {
			return nil
		}
		if lp.Kind == "linear_attention" {
			if lp.GDN == nil || lp.GDN.InProjQKVGateName == "" || lp.GDN.InProjBAName == "" || lp.GDN.OutProjName == "" {
				return nil
			}
			if lp.GDN.KHeadDim > 256 || lp.GDN.VHeadDim > 256 {
				return nil
			}
		} else if lp.Kind == "full_attention" {
			if lp.QSA == nil || lp.QSA.QProjName == "" || lp.QSA.KProjName == "" || lp.QSA.VProjName == "" || lp.QSA.OProjName == "" {
				return nil
			}
			if lp.QSA.HeadDim > 256 {
				return nil
			}
		} else {
			return nil
		}
		if lp.MoE == nil || lp.MoE.GateName == "" {
			return nil
		}
	}
	if params.LMHeadName == "" || params.OutputHC.DownName == "" || params.OutputHC.UpName == "" {
		return nil
	}

	maxPos, maxPosLimit := resolveQwen4GPUMaxPos(s.M.Cfg, s.Backend, s.ContextTokens)
	maxPos = qwen4InitialAllocMaxPos(maxPos, s.Backend)
	qsaKVHalf := qsaKVDtype == "fp16" || qsaKVDtype == "bf16"
	needStateBytes := qwen4EstimateStateBytes(params, maxPos, qsaKVHalf)
	qwen4EnsureHeadroomOrShrinkLRU(s.M, s.Backend, ops, hybrid, needStateBytes)
	hc := params.HCCount
	if hc <= 0 {
		hc = 4
	}
	hcRank := params.HCLowRank
	if hcRank <= 0 {
		hcRank = 256
	}
	h := params.HiddenSize
	hcDim := hc * h

	var fastOps compute.Qwen4MoeDecodeFastOps
	if qwen4DecodeFastEnabled() {
		fastOps, _ = s.Backend.(compute.Qwen4MoeDecodeFastOps)
	}
	g := &qwen4MoeGPUSession{
		s:           s,
		be:          s.Backend,
		ops:         ops,
		fastOps:     fastOps,
		hybrid:      hybrid,
		pool:        pool,
		params:      params,
		cursor:      NewMRoPECursor(true),
		maxPos:      maxPos,
		maxPosLimit: maxPosLimit,
		hcCount:     hc,
		hcRank:      hcRank,
		hidden:      h,
		hcDim:       hcDim,
		eps:         params.Eps,
		gain1p:      params.NormGain1p,
		layers:      make([]qwen4GPULayer, len(params.Layers)),
		embedBuf:    make([]float32, hcDim),
		pleBuf:      make([]float32, h),
		qsaKVDtype:  qsaKVDtype,
	}

	g.dStreams = g.allocZero([]int{hcDim}, "qwen4-gpu-streams")

	for l, lp := range params.Layers {
		gl := &g.layers[l]
		gl.kind = lp.Kind
		gl.hcAttnNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:hc-attn-norm", l), lp.HCAttn.Norm, []int{hcDim}, "qwen4-hc-attn-norm")
		gl.hcAttnDownInj = s.glmDsaWeightHAL(lp.HCAttn.DownInjectName, hcRank+hc, hcDim)
		gl.hcAttnUp = s.glmDsaWeightHAL(lp.HCAttn.UpName, hcDim, hcRank)
		gl.hcFFNNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:hc-ffn-norm", l), lp.HCFFN.Norm, []int{hcDim}, "qwen4-hc-ffn-norm")
		gl.hcFFNDownInj = s.glmDsaWeightHAL(lp.HCFFN.DownInjectName, hcRank+hc, hcDim)
		gl.hcFFNUp = s.glmDsaWeightHAL(lp.HCFFN.UpName, hcDim, hcRank)

		if lp.Kind == "linear_attention" {
			kDim := lp.GDN.NumKHeads * lp.GDN.KHeadDim
			vDim := lp.GDN.NumVHeads * lp.GDN.VHeadDim
			convDim := 2*kDim + vDim
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if convDim > g.maxConvDim {
				g.maxConvDim = convDim
			}
			if vDim > g.maxVDim {
				g.maxVDim = vDim
			}
			if lp.GDN.NumVHeads > g.maxNVHeads {
				g.maxNVHeads = lp.GDN.NumVHeads
			}
			gl.gdnQKVGate = s.glmDsaWeightHAL(lp.GDN.InProjQKVGateName, convDim+vDim, h)
			gl.gdnBA = s.glmDsaWeightHAL(lp.GDN.InProjBAName, 2*lp.GDN.NumVHeads, h)
			gl.gdnConvW = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-convw", l), lp.GDN.Conv1d, []int{convDim * convK}, "qwen4-gdn-convw")
			gl.gdnALog = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-alog", l), lp.GDN.ALog, []int{lp.GDN.NumVHeads}, "qwen4-gdn-alog")
			gl.gdnDtBias = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-dtbias", l), lp.GDN.DtBias, []int{lp.GDN.NumVHeads}, "qwen4-gdn-dtbias")
			gl.gdnNormW = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-normw", l), lp.GDN.Norm, []int{lp.GDN.VHeadDim}, "qwen4-gdn-normw")
			gl.gdnOutProj = s.glmDsaWeightHAL(lp.GDN.OutProjName, h, vDim)
			if convK > 1 {
				gl.gdnConv = g.allocZero([]int{(convK - 1) * convDim}, "qwen4-gdn-conv-ring")
			}
			gl.gdnRec = g.allocZero([]int{lp.GDN.NumVHeads * lp.GDN.KHeadDim * lp.GDN.VHeadDim}, "qwen4-gdn-rec")
		} else {
			qFull := lp.QSA.NumHeads * lp.QSA.HeadDim
			qProj := qFull
			if lp.QSA.OutputGateSigmoid {
				qProj = 2 * qFull
			}
			kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
			if qProj > g.maxQProj {
				g.maxQProj = qProj
			}
			if qFull > g.maxQDim {
				g.maxQDim = qFull
			}
			if kvDim > g.maxKVDim {
				g.maxKVDim = kvDim
			}
			gl.qsaQ = s.glmDsaWeightHAL(lp.QSA.QProjName, qProj, h)
			gl.qsaK = s.glmDsaWeightHAL(lp.QSA.KProjName, kvDim, h)
			gl.qsaV = s.glmDsaWeightHAL(lp.QSA.VProjName, kvDim, h)
			gl.qsaO = s.glmDsaWeightHAL(lp.QSA.OProjName, h, qFull)
			gl.qsaQNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:qsa-qnorm", l), lp.QSA.QNorm, []int{lp.QSA.HeadDim}, "qwen4-qsa-qnorm")
			gl.qsaKNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:qsa-knorm", l), lp.QSA.KNorm, []int{lp.QSA.HeadDim}, "qwen4-qsa-knorm")
			kvElems := g.qsaKVCacheElems(maxPos, kvDim)
			gl.qsaKCache = g.allocZero([]int{kvElems}, "qwen4-qsa-kcache")
			gl.qsaVCache = g.allocZero([]int{kvElems}, "qwen4-qsa-vcache")
		}

		if lp.MoE.NumExperts > g.maxNumExperts {
			g.maxNumExperts = lp.MoE.NumExperts
		}
		if lp.MoE.TopK > g.maxTopK {
			g.maxTopK = lp.MoE.TopK
		}
		if lp.MoE.MoEInter > g.maxMoEInter {
			g.maxMoEInter = lp.MoE.MoEInter
		}
		gl.moeGate = s.glmDsaWeightHAL(lp.MoE.GateName, lp.MoE.NumExperts, h)
		if lp.MoE.SharedInter > 0 && lp.MoE.SharedGateName != "" && lp.MoE.SharedUpName != "" && lp.MoE.SharedDownName != "" {
			gl.hasShared = true
			if lp.MoE.SharedInter > g.maxShInter {
				g.maxShInter = lp.MoE.SharedInter
			}
			gl.shGate = s.glmDsaWeightHAL(lp.MoE.SharedGateName, lp.MoE.SharedInter, h)
			gl.shUp = s.glmDsaWeightHAL(lp.MoE.SharedUpName, lp.MoE.SharedInter, h)
			gl.shDown = s.glmDsaWeightHAL(lp.MoE.SharedDownName, h, lp.MoE.SharedInter)
			if len(lp.MoE.SharedGateInp) >= h {
				gl.hasShGateInp = true
				gl.shGateInp = g.uploadSmallWeightCached(fmt.Sprintf("L%d:sh-gate-inp", l), lp.MoE.SharedGateInp[:h], []int{h}, "qwen4-sh-gate-inp")
			}
		}
	}

	if g.maxTopK > 0 && g.maxMoEInter > 0 {
		g.gatePtrs = make([]unsafe.Pointer, g.maxTopK)
		g.upPtrs = make([]unsafe.Pointer, g.maxTopK)
		g.downPtrs = make([]unsafe.Pointer, g.maxTopK)
	}
	q8MaxIn := hcDim
	if g.maxVDim > q8MaxIn {
		q8MaxIn = g.maxVDim
	}
	if g.maxQDim > q8MaxIn {
		q8MaxIn = g.maxQDim
	}
	if g.maxShInter > q8MaxIn {
		q8MaxIn = g.maxShInter
	}
	if h > q8MaxIn {
		q8MaxIn = h
	}
	if params.PLE != nil && params.PLE.LookupRow != nil && params.PLE.KeyProjName != "" && params.PLE.ValueProjName != "" {
		ple := params.PLE
		g.hasPLE = true
		g.pleLayerIdx = ple.LayerIdx
		g.pleState = NewQwen4MoePLEState(ple)
		convK := ple.ConvKernel
		if convK <= 0 {
			convK = 4
		}
		dil := ple.ConvDilation
		if dil <= 0 {
			dil = 3
		}
		g.pleRingCap = (convK - 1) * dil
		if g.pleRingCap > 0 {
			g.dPLERing = g.allocZero([]int{g.pleRingCap * hcDim}, "qwen4-ple-ring")
		}
		g.pleKeyW = s.glmDsaWeightHAL(ple.KeyProjName, hcDim, h)
		g.pleValW = s.glmDsaWeightHAL(ple.ValueProjName, h, h)
		g.pleNormKeyW = g.uploadSmallWeightCached("ple:nkw", ple.NormKey, []int{hcDim}, "qwen4-ple-nkw")
		g.pleNormQryW = g.uploadSmallWeightCached("ple:nqw", ple.NormQuery, []int{hcDim}, "qwen4-ple-nqw")
		g.pleNormConvW = g.uploadSmallWeightCached("ple:ncw", ple.NormConv, []int{hcDim}, "qwen4-ple-ncw")
		g.pleConvW = g.uploadSmallWeightCached("ple:cw", ple.Conv1d, []int{hcDim * convK}, "qwen4-ple-cw")
	}
	g.attachDecodeScratch(q8MaxIn)
	if g.fastOps != nil {
		_ = g.fastOps.Qwen4MoeEnsureDecodeScratchFast(q8MaxIn, g.maxMoEInter, g.maxTopK)
	}

	g.outHCNorm = g.uploadSmallWeightCached("out:hc-norm", params.OutputHC.Norm, []int{hcDim}, "qwen4-out-hc-norm")
	g.outHCDown = s.glmDsaWeightHAL(params.OutputHC.DownName, hcRank, hcDim)
	g.outHCUp = s.glmDsaWeightHAL(params.OutputHC.UpName, hcDim, hcRank)
	g.lmHeadW = s.glmDsaWeightHAL(params.LMHeadName, params.VocabSize, h)

	if g.hasPLE {
		g.devPLE = tryInitQwen4DevicePLE(s.M, s.Backend, params.PLE, g.pleState)
		if g.devPLE == nil {
			g.advisePLEHugepage()
		}
	}
	if hybrid != nil && hybrid.isAllVRAM() {
		if pool := qwen4GetPrefillPool(s.M, s.Backend); pool != nil {
			pool.mu.Lock()
			needWarm := !pool.warmed
			pool.warmed = true
			pool.mu.Unlock()
			if needWarm {
				g.warmPrefillArena()
			}
		} else {
			g.warmPrefillArena()
		}
	}
	if hybrid != nil && !hybrid.isAllVRAM() {
		gStride, uStride, dStride := 0, 0, 0
		for l := range hybrid.vramLayers {
			if hybrid.vramLayers[l].isMapped {
				gStride = hybrid.vramLayers[l].gateStride
				uStride = hybrid.vramLayers[l].upStride
				dStride = hybrid.vramLayers[l].downStride
				break
			}
		}
		if gStride > 0 {
			reserveMB := resolveQwen4GPULRUReserveMiB(os.Getenv("TRANTOR_QWEN4_PREFILL_FAST") != "0", LiveQwen4Policy())
			slots := ops.Qwen4MoeLRUInit(hybrid.numLayers, hybrid.numExperts, gStride, uStride, dStride, reserveMB)
			pinnedLayers, mappedLayers := 0, 0
			for l := range hybrid.vramLayers {
				if hybrid.vramLayers[l].isMapped {
					mappedLayers++
					if slots > 0 {
						ops.Qwen4MoeLRURegisterLayer(l, hybrid.vramLayers[l].gatePtr, hybrid.vramLayers[l].upPtr, hybrid.vramLayers[l].downPtr)
					}
				} else if hybrid.vramLayers[l].gatePtr != nil {
					pinnedLayers++
				}
			}
			recordQwen4ExpertLRUInit(slots, hybrid.numLayers*hybrid.numExperts, pinnedLayers, mappedLayers, reserveMB)
		}
	}
	g.graphStart = 0
	if g.hybrid != nil {
		g.graphEnd = g.graphStart
		for g.graphEnd < len(g.layers) && g.hybrid.isVRAMLayer(g.graphEnd) {
			g.graphEnd++
		}
	}
	g.graphHasHead = g.graphEnd == len(g.layers)
	if g.hybrid == nil || g.graphEnd <= g.graphStart || os.Getenv("TRANTOR_QWEN4_NO_GRAPH") == "1" {
		g.graphDisabled = true
	}
	s.qwen4GPU = g
	return g
}

func resolveQwen4GPUMaxPos(cfg Config, be compute.Backend, sessionContextTokens int) (int, int) {
	limit := cfg.MaxPositionEmbeddings
	if limit <= 0 {
		limit = 32768
	}
	if sessionContextTokens > 0 {
		limit = sessionContextTokens
		if cfg.MaxPositionEmbeddings > 0 && limit > cfg.MaxPositionEmbeddings {
			limit = cfg.MaxPositionEmbeddings
		}
	}
	if v := os.Getenv("TRANTOR_QWEN4_MAX_POS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			limit = n
			if cfg.MaxPositionEmbeddings > 0 && limit > cfg.MaxPositionEmbeddings {
				limit = cfg.MaxPositionEmbeddings
			}
		}
	}
	initial := 4096
	if total, _, ok := compute.DeviceMemoryInfo(be); ok && total >= qwen4AllVRAMThresholdBytes {
		initial = 32768
	}
	if limit > 0 && initial > limit {
		initial = limit
	}
	if initial < 1 {
		initial = 1
	}
	return initial, limit
}

func (g *qwen4MoeGPUSession) ensurePrefillBufs(capP int) *qwen4GPUPrefillBufs {
	if capP > qwen4GPUPrefillPanelCap {
		capP = qwen4GPUPrefillPanelCap
	}
	a := g.acquirePrefillArena()
	if a.bufs != nil && a.bufs.capP >= capP {
		g.prefillBufs = a.bufs
		return a.bufs
	}
	a.freeAll(g.be)
	b := &qwen4GPUPrefillBufs{
		capP:        capP,
		pStreams:    g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-streams"),
		pNormed:     g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-normed"),
		pDownInj:    g.allocArenaZero(a, []int{capP * (g.hcRank + g.hcCount)}, "qwen4-p-downinj"),
		pDown:       g.allocArenaZero(a, []int{capP * g.hcRank}, "qwen4-p-down"),
		pUp:         g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-up"),
		pCollapsed:  g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-collapsed"),
		pAttnOut:    g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-attnout"),
		pGateLogits: g.allocArenaZero(a, []int{capP * g.maxNumExperts}, "qwen4-p-gatelogits"),
		pMoEOut:     g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-moeout"),
		pGatherX:    g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-gatherx"),
		pExpG:       g.allocArenaZero(a, []int{capP * g.maxMoEInter}, "qwen4-p-expg"),
		pExpU:       g.allocArenaZero(a, []int{capP * g.maxMoEInter}, "qwen4-p-expu"),
		pExpMid:     g.allocArenaZero(a, []int{capP * g.maxMoEInter}, "qwen4-p-expmid"),
		pExpDown:    g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-expdown"),
		pDevRowIDs:  g.allocArenaZero(a, []int{capP}, "qwen4-p-rowids"),
		pDevWeights: g.allocArenaZero(a, []int{capP}, "qwen4-p-weights"),
	}
	if g.maxConvDim > 0 {
		b.pGDNQKVZ = g.allocArenaZero(a, []int{capP * (g.maxConvDim + g.maxVDim)}, "qwen4-p-qkvz")
		b.pGDNBA = g.allocArenaZero(a, []int{capP * 2 * g.maxNVHeads}, "qwen4-p-ba")
		b.pGDNCore = g.allocArenaZero(a, []int{capP * g.maxVDim}, "qwen4-p-gdncore")
	}
	if g.maxQDim > 0 {
		b.pQRaw = g.allocArenaZero(a, []int{capP * g.maxQProj}, "qwen4-p-qraw")
		b.pKIn = g.allocArenaZero(a, []int{capP * g.maxKVDim}, "qwen4-p-kin")
		b.pVIn = g.allocArenaZero(a, []int{capP * g.maxKVDim}, "qwen4-p-vin")
		b.pQSACore = g.allocArenaZero(a, []int{capP * g.maxQDim}, "qwen4-p-qsacore")
	}
	if g.maxShInter > 0 {
		b.pShGate = g.allocArenaZero(a, []int{capP * g.maxShInter}, "qwen4-p-shgate")
		b.pShUp = g.allocArenaZero(a, []int{capP * g.maxShInter}, "qwen4-p-shup")
		b.pShMid = g.allocArenaZero(a, []int{capP * g.maxShInter}, "qwen4-p-shmid")
		b.pShDown = g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-shdown")
	}
	if g.hasPLE {
		b.pPLEGathered = g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-ple-gathered")
		b.pPLEKey = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-key")
		b.pPLEVal = g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-ple-val")
		b.pPLEKeyNorm = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-knorm")
		b.pPLEQNorm = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-qnorm")
		b.pPLEGV = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-gv")
		b.pPLEConvIn = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-convin")
		b.pleHostBuf = make([]float32, capP*g.hidden)
	}
	a.bufs = b
	g.prefillBufs = b
	return b
}

func (g *qwen4MoeGPUSession) Close() {
	if g == nil {
		return
	}
	if g.hybrid != nil && g.hybrid.isAllVRAM() && g.be != nil && g.s != nil && g.s.M != nil && len(g.owned) > 0 && os.Getenv("TRANTOR_QWEN4_SESSION_POOL") != "0" {
		if _, free, ok := compute.DeviceMemoryInfo(g.be); ok && free >= (4<<30) {
			qwen4GraphMu.Lock()
			if g.ops != nil && qwen4GraphOwner == g {
				g.ops.Qwen4MoeGraphReset()
				qwen4GraphOwner = nil
			}
			g.graphReady = false
			qwen4GraphMu.Unlock()
			g.releasePrefillArena()
			g.greedyRetained = false
			if sp := qwen4GetSessionPool(g.s.M, g.be); sp != nil {
				g.s = nil
				sp.mu.Lock()
				if len(sp.free) < 8 {
					sp.free = append(sp.free, g)
					sp.mu.Unlock()
					return
				}
				sp.mu.Unlock()
			}
		}
	}
	g.forceClose()
}

func (g *qwen4MoeGPUSession) forceClose() {
	if g == nil {
		return
	}
	qwen4GraphMu.Lock()
	if g.ops != nil && qwen4GraphOwner == g {
		g.ops.Qwen4MoeGraphReset()
		qwen4GraphOwner = nil
	}
	g.graphReady = false
	qwen4GraphMu.Unlock()
	if g.devPLE != nil {
		g.devPLE.Close()
		g.devPLE = nil
	}
	qwen4ReleaseFastPrefillState(g)
	g.releasePrefillArena()
	for _, t := range g.owned {
		g.be.Free(t)
	}
	g.owned = nil
	g.prefillBufs = nil
}

func (s *Session) closeQwen4MoeGPU() {
	if s != nil && s.qwen4GPU != nil {
		s.qwen4GPU.Close()
		s.qwen4GPU = nil
	}
}
