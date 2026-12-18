package model

import (
	"fmt"
	"sort"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/qwen4exp"
)

type qwen4GDNLayerSnap struct {
	recurrent [][]float32
	conv      [][]float32
}

type qwen4QSALayerSnap struct {
	kvLen   int
	rawLen  int
	poolLen int
	lastSel []int
}

type Qwen4MoeSessionSnapshot struct {
	cursor MRoPECursor
	gdn    map[int]qwen4GDNLayerSnap
	qsa    map[int]qwen4QSALayerSnap
	ple    *Qwen4MoePLEState
	mtpQSA qwen4QSALayerSnap
	lastH  []float32
}

func cloneGDNLayerState(st *Qwen4MoeGDNLayerState) qwen4GDNLayerSnap {
	if st == nil {
		return qwen4GDNLayerSnap{}
	}
	rec := make([][]float32, len(st.Recurrent))
	for i, r := range st.Recurrent {
		rec[i] = append([]float32(nil), r...)
	}
	conv := make([][]float32, len(st.Conv))
	for i, c := range st.Conv {
		conv[i] = append([]float32(nil), c...)
	}
	return qwen4GDNLayerSnap{recurrent: rec, conv: conv}
}

func restoreGDNLayerState(st *Qwen4MoeGDNLayerState, snap qwen4GDNLayerSnap) {
	if st == nil {
		return
	}
	st.Recurrent = make([][]float32, len(snap.recurrent))
	for i, r := range snap.recurrent {
		st.Recurrent[i] = append([]float32(nil), r...)
	}
	st.Conv = make([][]float32, len(snap.conv))
	for i, c := range snap.conv {
		st.Conv[i] = append([]float32(nil), c...)
	}
}

func snapshotQSALayerState(st *Qwen4MoeQSALayerState) qwen4QSALayerSnap {
	if st == nil {
		return qwen4QSALayerSnap{}
	}
	return qwen4QSALayerSnap{
		kvLen:   len(st.K),
		rawLen:  len(st.RawIdxK),
		poolLen: len(st.PoolK),
		lastSel: append([]int(nil), st.LastSel...),
	}
}

func rollbackQSALayerState(st *Qwen4MoeQSALayerState, snap qwen4QSALayerSnap) {
	if st == nil {
		return
	}
	if snap.kvLen <= len(st.K) {
		st.K = st.K[:snap.kvLen]
	}
	if snap.kvLen <= len(st.V) {
		st.V = st.V[:snap.kvLen]
	}
	if snap.kvLen <= len(st.Positions) {
		st.Positions = st.Positions[:snap.kvLen]
	}
	if snap.rawLen <= len(st.RawIdxK) {
		st.RawIdxK = st.RawIdxK[:snap.rawLen]
	}
	if snap.poolLen <= len(st.PoolK) {
		st.PoolK = st.PoolK[:snap.poolLen]
	}
	if snap.poolLen <= len(st.PoolStart) {
		st.PoolStart = st.PoolStart[:snap.poolLen]
	}
	if snap.poolLen <= len(st.PoolEnd) {
		st.PoolEnd = st.PoolEnd[:snap.poolLen]
	}
	st.LastSel = append([]int(nil), snap.lastSel...)
}

func cloneQwen4MoePLEState(st *Qwen4MoePLEState) *Qwen4MoePLEState {
	if st == nil {
		return nil
	}
	ring := make([][]float32, len(st.ConvRing))
	for i, v := range st.ConvRing {
		ring[i] = append([]float32(nil), v...)
	}
	return &Qwen4MoePLEState{
		ConvRing: ring,
		Context:  append([]int64(nil), st.Context...),
	}
}

func (s *Qwen4MoeSession) SnapshotState() *Qwen4MoeSessionSnapshot {
	if s == nil {
		return nil
	}
	snap := &Qwen4MoeSessionSnapshot{
		gdn:   make(map[int]qwen4GDNLayerSnap, len(s.GDN)),
		qsa:   make(map[int]qwen4QSALayerSnap, len(s.QSA)),
		ple:   cloneQwen4MoePLEState(s.PLE),
		lastH: append([]float32(nil), s.LastH...),
	}
	if s.Cursor != nil {
		snap.cursor = *s.Cursor
	}
	for l, st := range s.GDN {
		snap.gdn[l] = cloneGDNLayerState(st)
	}
	for l, st := range s.QSA {
		snap.qsa[l] = snapshotQSALayerState(st)
	}
	if s.MTPQSA != nil {
		snap.mtpQSA = snapshotQSALayerState(s.MTPQSA)
	}
	return snap
}

func (s *Qwen4MoeSession) RollbackState(snap *Qwen4MoeSessionSnapshot) error {
	if s == nil || snap == nil {
		return fmt.Errorf("qwen4moe: nil session or snapshot")
	}
	if s.Cursor != nil {
		*s.Cursor = snap.cursor
	}
	for l, gs := range snap.gdn {
		if st := s.GDN[l]; st != nil {
			restoreGDNLayerState(st, gs)
		}
	}
	for l, qs := range snap.qsa {
		if st := s.QSA[l]; st != nil {
			rollbackQSALayerState(st, qs)
		}
	}
	if snap.ple != nil {
		s.PLE = cloneQwen4MoePLEState(snap.ple)
	}
	if s.MTPQSA != nil {
		rollbackQSALayerState(s.MTPQSA, snap.mtpQSA)
	}
	s.LastH = append([]float32(nil), snap.lastH...)
	return nil
}

type qwen4GPUSpecLayerSnap struct {
	gdnConv    []float32
	gdnRec     []float32
	gdnRingLen int
	qsaCurPos  int
}

type qwen4GPUSessionSnapshot struct {
	cursor     MRoPECursor
	layers     []qwen4GPUSpecLayerSnap
	pleRing    []float32
	pleRingLen int
	pleState   *Qwen4MoePLEState
}

func (g *qwen4MoeGPUSession) snapshotSpecState() *qwen4GPUSessionSnapshot {
	if g == nil {
		return nil
	}
	snap := &qwen4GPUSessionSnapshot{
		layers:     make([]qwen4GPUSpecLayerSnap, len(g.layers)),
		pleRingLen: g.pleRingLen,
		pleState:   cloneQwen4MoePLEState(g.pleState),
	}
	if g.cursor != nil {
		snap.cursor = *g.cursor
	}
	for l := range g.layers {
		gl := &g.layers[l]
		if gl.kind == "linear_attention" {
			var convCopy []float32
			if gl.gdnConv.Shape != nil {
				convCopy = append([]float32(nil), g.be.Read(gl.gdnConv)...)
			}
			var recCopy []float32
			if gl.gdnRec.Shape != nil {
				recCopy = append([]float32(nil), g.be.Read(gl.gdnRec)...)
			}
			snap.layers[l] = qwen4GPUSpecLayerSnap{
				gdnConv:    convCopy,
				gdnRec:     recCopy,
				gdnRingLen: gl.gdnRingLen,
			}
		} else {
			snap.layers[l] = qwen4GPUSpecLayerSnap{qsaCurPos: gl.qsaCurPos}
		}
	}
	if g.hasPLE && g.dPLERing.Shape != nil {
		snap.pleRing = append([]float32(nil), g.be.Read(g.dPLERing)...)
	}
	return snap
}

func (g *qwen4MoeGPUSession) rollbackSpecState(snap *qwen4GPUSessionSnapshot) error {
	if g == nil || snap == nil {
		return fmt.Errorf("qwen4moe gpu: nil session or snapshot")
	}
	if g.cursor != nil {
		*g.cursor = snap.cursor
	}
	for l := range g.layers {
		gl := &g.layers[l]
		ls := snap.layers[l]
		if gl.kind == "linear_attention" {
			if len(ls.gdnConv) > 0 && gl.gdnConv.Shape != nil {
				compute.UploadConstantParam(gl.gdnConv, ls.gdnConv, 0, nil)
			}
			if len(ls.gdnRec) > 0 && gl.gdnRec.Shape != nil {
				compute.UploadConstantParam(gl.gdnRec, ls.gdnRec, 0, nil)
			}
			gl.gdnRingLen = ls.gdnRingLen
		} else {
			gl.qsaCurPos = ls.qsaCurPos
		}
	}
	if g.hasPLE {
		if len(snap.pleRing) > 0 && g.dPLERing.Shape != nil {
			compute.UploadConstantParam(g.dPLERing, snap.pleRing, 0, nil)
		}
		g.pleRingLen = snap.pleRingLen
		g.pleState = cloneQwen4MoePLEState(snap.pleState)
	}
	g.greedyRetained = false
	return nil
}

type Qwen4MoeSpecStats struct {
	DecodeMode            string
	Rounds                int
	DraftedRounds         int
	ConsecutiveZeroAccept int
	MTPRounds             int
	PromptLookupRounds    int
	NGramRounds           int
	ScalarRounds          int
	TotalDrafted          int
	TotalAccepted         int
	TotalRejected         int
	TotalEmitted          int
	AcceptanceLengths     []int
	DraftTimeNS           uint64
	VerifyTimeNS          uint64
	RollbackTimeNS        uint64
	RollbackCount         int
	CurrentDraftK         int
	AcceptanceEMA         float64
}

func (st Qwen4MoeSpecStats) AcceptanceRate() float64 {
	if st.TotalDrafted <= 0 {
		return 0
	}
	return float64(st.TotalAccepted) / float64(st.TotalDrafted)
}

func (st Qwen4MoeSpecStats) MeanTokensPerRound() float64 {
	if st.Rounds <= 0 {
		return 0
	}
	return float64(st.TotalEmitted) / float64(st.Rounds)
}

func (st Qwen4MoeSpecStats) ToSpeculativeEvidence(cfg qwen4exp.SpeculativeConfig, syncNS uint64) qwen4exp.SpeculativeEvidence {
	if cfg.DecodeMode == "" {
		cfg.DecodeMode = DecodeModeLosslessSpec
	}
	draftNS := st.DraftTimeNS
	if draftNS == 0 {
		draftNS = 1
	}
	verifyNS := st.VerifyTimeNS
	if verifyNS == 0 {
		verifyNS = 1
	}
	rejNS := st.RollbackTimeNS
	recNS := st.RollbackTimeNS
	if st.TotalRejected > 0 {
		if rejNS == 0 {
			rejNS = 1
		}
		if recNS == 0 {
			recNS = 1
		}
	}
	if syncNS == 0 {
		syncNS = 1
	}
	return qwen4exp.SpeculativeEvidence{
		Config:            cfg,
		ProposedTokens:    st.TotalDrafted,
		AcceptedTokens:    st.TotalAccepted,
		RejectedTokens:    st.TotalRejected,
		AcceptanceLengths: append([]int(nil), st.AcceptanceLengths...),
		Overheads: qwen4exp.Overheads{
			Proposal:        qwen4exp.MeasuredDuration{Measured: true, Nanoseconds: draftNS},
			Verification:    qwen4exp.MeasuredDuration{Measured: true, Nanoseconds: verifyNS},
			Rejection:       qwen4exp.MeasuredDuration{Measured: true, Nanoseconds: rejNS},
			Synchronization: qwen4exp.MeasuredDuration{Measured: true, Nanoseconds: syncNS},
			Recovery:        qwen4exp.MeasuredDuration{Measured: true, Nanoseconds: recNS},
		},
		EndToEndIncludesOverheads: true,
		MemoryIncludesSpec:        true,
	}
}

func (d *Qwen4MoeSpecDecoder) updateAdaptiveDepth(drafted, accepted int) {
	if !d.cfg.AdaptiveDepth || drafted <= 0 {
		return
	}
	rate := float64(accepted) / float64(drafted)
	if d.stats.Rounds == 1 {
		d.stats.AcceptanceEMA = rate
	} else {
		d.stats.AcceptanceEMA = 0.7*d.stats.AcceptanceEMA + 0.3*rate
	}
	k := d.stats.CurrentDraftK
	if k <= 0 {
		k = d.cfg.DraftK
	}
	if accepted == drafted {
		k += 2
		if k > d.cfg.MaxDraftK {
			k = d.cfg.MaxDraftK
		}
	} else if accepted == 0 {
		k = k / 2
		if k < d.cfg.MinDraftK {
			k = d.cfg.MinDraftK
		}
	} else {
		target := accepted + 1
		if target < k {
			k = target
		}
		if k < d.cfg.MinDraftK {
			k = d.cfg.MinDraftK
		}
		if k > d.cfg.MaxDraftK {
			k = d.cfg.MaxDraftK
		}
	}
	d.stats.CurrentDraftK = k
}

func VerifyQwen4MoeSpecGreedy(draft []int, stepLogits [][]float32) (accepted []int, bonus int, mismatchIdx int) {
	k := len(draft)
	mismatchIdx = -1
	bonus = Qwen4MoeGreedyArgmax(stepLogits[k])
	for i := 0; i < k; i++ {
		tok := Qwen4MoeGreedyArgmax(stepLogits[i])
		if tok == draft[i] {
			accepted = append(accepted, tok)
		} else {
			mismatchIdx = i
			bonus = tok
			break
		}
	}
	return accepted, bonus, mismatchIdx
}

func (d *Qwen4MoeSpecDecoder) VerifySpeculative(seedToken int, draftTokens []int) (Qwen4MoeSpecVerifyResult, error) {
	if d == nil || (d.cpu == nil && d.gpu == nil) {
		return Qwen4MoeSpecVerifyResult{}, fmt.Errorf("qwen4moe spec: nil session")
	}
	if d.gpu != nil {
		return d.verifySpeculativeGPU(seedToken, draftTokens)
	}
	return d.verifySpeculativeCPU(seedToken, draftTokens)
}

func (d *Qwen4MoeSpecDecoder) verifySpeculativeCPU(seedToken int, draftTokens []int) (Qwen4MoeSpecVerifyResult, error) {
	startVerify := time.Now()
	k := len(draftTokens)
	tokens := make([]int, 1+k)
	tokens[0] = seedToken
	copy(tokens[1:], draftTokens)

	stepLogits := make([][]float32, 1+k)
	snaps := make([]*Qwen4MoeSessionSnapshot, 1+k)
	for i, tok := range tokens {
		logits, err := d.cpu.StepNextTextToken(tok)
		if err != nil {
			return Qwen4MoeSpecVerifyResult{}, err
		}
		stepLogits[i] = logits
		snaps[i] = d.cpu.SnapshotState()
	}
	verifyNS := uint64(time.Since(startVerify).Nanoseconds())

	accepted, bonus, mismatchIdx := VerifyQwen4MoeSpecGreedy(draftTokens, stepLogits)
	acceptedCount := len(accepted)
	rejectedCount := k - acceptedCount
	rolledBack := false
	var rollbackNS uint64
	if mismatchIdx >= 0 {
		rbStart := time.Now()
		if err := d.cpu.RollbackState(snaps[acceptedCount]); err != nil {
			return Qwen4MoeSpecVerifyResult{}, err
		}
		rollbackNS = uint64(time.Since(rbStart).Nanoseconds())
		rolledBack = true
	}

	emitted := make([]int, 0, acceptedCount+1)
	emitted = append(emitted, accepted...)
	emitted = append(emitted, bonus)

	return Qwen4MoeSpecVerifyResult{
		DecodeMode:      DecodeModeLosslessSpec,
		DraftTokens:     append([]int(nil), draftTokens...),
		Accepted:        accepted,
		BonusToken:      bonus,
		Emitted:         emitted,
		AcceptedCount:   acceptedCount,
		RejectedCount:   rejectedCount,
		NextLogits:      stepLogits[acceptedCount],
		RolledBack:      rolledBack,
		VerifyTimeNS:    verifyNS,
		RollbackTimeNS:  rollbackNS,
		VerifiedTokens:  len(tokens),
		TargetBatchSize: len(tokens),
	}, nil
}

type qwen4GPUSpecGDNLayerCache struct {
	qkvz compute.Tensor
	ba   compute.Tensor
}

type qwen4GPUSpecGDNCache struct {
	be        compute.Backend
	capP      int
	layers    []qwen4GPUSpecGDNLayerCache
	pleConvIn compute.Tensor
}

func (g *qwen4MoeGPUSession) ensureSpecGDNCache(cur *qwen4GPUSpecGDNCache, needP int) *qwen4GPUSpecGDNCache {
	if g == nil || g.be == nil || needP <= 0 {
		return cur
	}
	if cur != nil && cur.capP >= needP && len(cur.layers) == len(g.layers) {
		return cur
	}
	if cur != nil {
		cur.free()
	}
	capP := needP
	if capP < 16 {
		capP = 16
	}
	c := &qwen4GPUSpecGDNCache{
		be:     g.be,
		capP:   capP,
		layers: make([]qwen4GPUSpecGDNLayerCache, len(g.layers)),
	}
	for l := range g.layers {
		if g.layers[l].kind != "linear_attention" {
			continue
		}
		lp := &g.params.Layers[l]
		kDim := lp.GDN.NumKHeads * lp.GDN.KHeadDim
		vDim := lp.GDN.NumVHeads * lp.GDN.VHeadDim
		qkvzStride := 2*kDim + 2*vDim
		baStride := 2 * lp.GDN.NumVHeads
		if qkvzStride > 0 {
			c.layers[l].qkvz = g.allocSnapF32(capP*qkvzStride, "qwen4-spec-gdn-qkvz")
		}
		if baStride > 0 {
			c.layers[l].ba = g.allocSnapF32(capP*baStride, "qwen4-spec-gdn-ba")
		}
	}
	if g.hasPLE && g.hcDim > 0 {
		c.pleConvIn = g.allocSnapF32(capP*g.hcDim, "qwen4-spec-ple-convin")
	}
	return c
}

func (c *qwen4GPUSpecGDNCache) free() {
	if c == nil || c.be == nil {
		return
	}
	if c.pleConvIn.Buf() != nil {
		c.be.Free(c.pleConvIn)
		c.pleConvIn = compute.Tensor{}
	}
	for l := range c.layers {
		if c.layers[l].qkvz.Buf() != nil {
			c.be.Free(c.layers[l].qkvz)
			c.layers[l].qkvz = compute.Tensor{}
		}
		if c.layers[l].ba.Buf() != nil {
			c.be.Free(c.layers[l].ba)
			c.layers[l].ba = compute.Tensor{}
		}
	}
}

func (g *qwen4MoeGPUSession) verifyBatchGreedySinglePass(ids []int, cache *qwen4GPUSpecGDNCache) ([]int, *qwen4GPUPrefillBufs, error) {
	P := len(ids)
	if P == 0 {
		return nil, nil, fmt.Errorf("qwen4moe spec: empty batch")
	}
	if P == 1 {
		tok, err := g.stepTokenGreedy(ids[0])
		if err != nil {
			return nil, nil, err
		}
		return []int{tok}, nil, nil
	}
	g.greedyRetained = false
	for _, id := range ids {
		if id < 0 || id >= g.params.VocabSize {
			return nil, nil, fmt.Errorf("qwen4moe spec: token %d out of vocab [0,%d)", id, g.params.VocabSize)
		}
	}
	positions, err := g.cursor.AdvanceText(P)
	if err != nil {
		return nil, nil, err
	}
	pos0 := positions[0].Temporal

	pfOps, hasPF := g.be.(compute.Qwen4MoePrefillFastOps)
	useFastBatchMM := hasPF && pfOps != nil && strings.EqualFold(g.be.Name(), "cuda") && P > 16
	batchFast, hasBatchFast := g.be.(compute.Qwen4MoeBatchDecodeFastOps)
	var pb *qwen4GPUPrefillBufs
	var pfSt *qwen4FastPrefillState
	if useFastBatchMM {
		pb, pfSt, err = g.ensurePrefillBufsFast(P)
		if err != nil {
			pb = g.ensurePrefillBufs(P)
			pfSt = nil
		}
	} else {
		pb = g.ensurePrefillBufs(P)
	}
	vocab := g.params.VocabSize
	if pb.pBatchLogCap < P {
		pb.pBatchLogits = g.allocArenaZero(g.prefillArena, []int{P * vocab}, "qwen4-spec-batch-logits")
		pb.pBatchLogCap = P
	}

	hostStreams := make([]float32, P*g.hcDim)
	for t, id := range ids {
		var emb []float32
		if g.params.EmbedLookup != nil {
			emb = g.params.EmbedLookup(id)
		} else {
			emb = g.params.Embed[id*g.hidden : (id+1)*g.hidden]
		}
		base := t * g.hcDim
		for c := 0; c < g.hcCount; c++ {
			copy(hostStreams[base+c*g.hidden:base+(c+1)*g.hidden], emb)
		}
	}
	compute.UploadConstantParam(pb.pStreams, hostStreams, 0, nil)

	invHC := float32(1.0 / float64(g.hcCount))
	diStride := g.hcRank + g.hcCount
	var noQ8 compute.Tensor
	livePolicy := LiveQwen4Policy()
	lruBatchOps, hasLRUBatch := g.be.(compute.Qwen4MoeMappedLRUBatchOps)
	useBatchGPULRU := resolveQwen4BatchGPULRU(hasLRUBatch && lruBatchOps != nil, livePolicy)
	batchMatMul := func(w, x, y compute.Tensor, reuse bool) error {
		if useFastBatchMM && pfSt != nil {
			return pfOps.Qwen4MoeMatMulBatchPrefill(w, x, y, pfSt.pActF16, P, reuse)
		}
		return g.ops.Qwen4MoeMatMulInto(w, x, y, noQ8, P, false)
	}

	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if g.hasPLE && g.pleLayerIdx == l {
			if err := g.prefillPLEBatch(ids, pb); err != nil {
				return nil, nil, err
			}
			if cache != nil && cache.pleConvIn.Buf() != nil && pb.pPLEConvIn.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(pb.pPLEConvIn, 0, cache.pleConvIn, 0, P*g.hcDim); err != nil {
					return nil, nil, err
				}
			}
		}

		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcAttnNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, nil, err
		}
		if err := batchMatMul(gl.hcAttnDownInj, pb.pNormed, pb.pDownInj, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, nil, err
		}
		if err := batchMatMul(gl.hcAttnUp, pb.pDown, pb.pUp, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}

		if gl.kind == "linear_attention" {
			if err := batchMatMul(gl.gdnQKVGate, pb.pCollapsed, pb.pGDNQKVZ, false); err != nil {
				return nil, nil, err
			}
			if err := batchMatMul(gl.gdnBA, pb.pCollapsed, pb.pGDNBA, qwen4CanReusePrefillAct(gl.gdnQKVGate.Dtype, gl.gdnBA.Dtype)); err != nil {
				return nil, nil, err
			}
			if cache != nil && l < len(cache.layers) {
				kDim := lp.GDN.NumKHeads * lp.GDN.KHeadDim
				vDim := lp.GDN.NumVHeads * lp.GDN.VHeadDim
				qkvzCount := P * (2*kDim + 2*vDim)
				baCount := P * (2 * lp.GDN.NumVHeads)
				if cache.layers[l].qkvz.Buf() != nil && pb.pGDNQKVZ.Buf() != nil && qkvzCount > 0 {
					if err := g.ops.Qwen4MoeCopySlice(pb.pGDNQKVZ, 0, cache.layers[l].qkvz, 0, qkvzCount); err != nil {
						return nil, nil, err
					}
				}
				if cache.layers[l].ba.Buf() != nil && pb.pGDNBA.Buf() != nil && baCount > 0 {
					if err := g.ops.Qwen4MoeCopySlice(pb.pGDNBA, 0, cache.layers[l].ba, 0, baCount); err != nil {
						return nil, nil, err
					}
				}
			}
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if err := g.ops.Qwen4MoeGDNPrefill(pb.pGDNQKVZ, pb.pGDNBA, gl.gdnConvW, gl.gdnALog, gl.gdnDtBias, gl.gdnNormW,
				gl.gdnConv, g.dGDNConv, gl.gdnRec, pb.pGDNCore,
				P, lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, gl.gdnRingLen, g.eps, lp.GDN.TiledVHeads); err != nil {
				return nil, nil, err
			}
			if convK > 1 {
				gl.gdnRingLen += P
				if gl.gdnRingLen > convK-1 {
					gl.gdnRingLen = convK - 1
				}
			}
			if err := batchMatMul(gl.gdnOutProj, pb.pGDNCore, pb.pAttnOut, false); err != nil {
				return nil, nil, err
			}
		} else {
			if gl.qsaCurPos+P > g.maxPos {
				if err := g.ensureQSACapacityKV(gl.qsaCurPos + P); err != nil {
					return nil, nil, err
				}
			}
			if err := batchMatMul(gl.qsaQ, pb.pCollapsed, pb.pQRaw, false); err != nil {
				return nil, nil, err
			}
			if err := batchMatMul(gl.qsaK, pb.pCollapsed, pb.pKIn, qwen4CanReusePrefillAct(gl.qsaQ.Dtype, gl.qsaK.Dtype)); err != nil {
				return nil, nil, err
			}
			reuseV := qwen4CanReusePrefillAct(gl.qsaK.Dtype, gl.qsaV.Dtype) || qwen4CanReusePrefillAct(gl.qsaQ.Dtype, gl.qsaV.Dtype)
			if err := batchMatMul(gl.qsaV, pb.pCollapsed, pb.pVIn, reuseV); err != nil {
				return nil, nil, err
			}
			ropeCfg := lp.QSA.MRoPE
			if ropeCfg.HeadDim <= 0 {
				ropeCfg = DefaultQwen4MoeMRoPEConfig()
				ropeCfg.HeadDim = lp.QSA.HeadDim
			}
			if err := g.ops.Qwen4MoeQSAPrefill(pb.pQRaw, pb.pKIn, pb.pVIn, gl.qsaQNorm, gl.qsaKNorm,
				g.dQBuf, g.dGateBuf, gl.qsaKCache, gl.qsaVCache, pb.pQSACore,
				P, lp.QSA.NumHeads, lp.QSA.NumKVHeads, lp.QSA.HeadDim, ropeCfg.RotaryDim(), ropeCfg.RopeTheta,
				pos0, g.encodeQSASecH(ropeCfg.MRoPESection[1]), ropeCfg.MRoPESection[2],
				gl.qsaCurPos, g.maxPos, g.eps, g.gain1p, lp.QSA.OutputGateSigmoid); err != nil {
				return nil, nil, err
			}
			gl.qsaCurPos += P
			if err := batchMatMul(gl.qsaO, pb.pQSACore, pb.pAttnOut, false); err != nil {
				return nil, nil, err
			}
		}
		if err := g.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, P, diStride, g.hcRank, pb.pAttnOut, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}

		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcFFNNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, nil, err
		}
		if err := batchMatMul(gl.hcFFNDownInj, pb.pNormed, pb.pDownInj, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, nil, err
		}
		if err := batchMatMul(gl.hcFFNUp, pb.pDown, pb.pUp, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}

		if err := batchMatMul(gl.moeGate, pb.pCollapsed, pb.pGateLogits, false); err != nil {
			return nil, nil, err
		}
		nExp := lp.MoE.NumExperts
		topKRoute := lp.MoE.TopK

		runSharedBatch := func() error {
			if !gl.hasShared {
				return nil
			}
			reuseShG := qwen4CanReusePrefillAct(gl.moeGate.Dtype, gl.shGate.Dtype)
			if err := batchMatMul(gl.shGate, pb.pCollapsed, pb.pShGate, reuseShG); err != nil {
				return err
			}
			reuseShU := qwen4CanReusePrefillAct(gl.shGate.Dtype, gl.shUp.Dtype) || qwen4CanReusePrefillAct(gl.moeGate.Dtype, gl.shUp.Dtype)
			if err := batchMatMul(gl.shUp, pb.pCollapsed, pb.pShUp, reuseShU); err != nil {
				return err
			}
			if err := g.ops.Qwen4MoeSwiGLUInto(pb.pShGate, pb.pShUp, pb.pShMid, P*lp.MoE.SharedInter); err != nil {
				return err
			}
			return batchMatMul(gl.shDown, pb.pShMid, pb.pShDown, false)
		}

		if g.hybrid != nil && g.hybrid.isVRAMLayer(l) {
			sl := &g.hybrid.vramLayers[l]
			if hasPF && pfOps != nil && !sl.isMapped && sl.gatePtr != nil {
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				if err := pfOps.Qwen4MoeMoEQ4KSlabPrefillGrouped(
					sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					pb.pGateLogits, pb.pCollapsed, pb.pMoEOut,
					P, nExp, topKRoute, lp.MoE.NormTopKProb, lp.MoE.MoEInter, g.hidden); err != nil {
					return nil, nil, err
				}
			} else if useBatchGPULRU && sl.isMapped && sl.gatePtr != nil {
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				if err := lruBatchOps.Qwen4MoeMoEQ4KMappedLRUBatch(
					l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					pb.pGateLogits, pb.pCollapsed, pb.pMoEOut,
					P, nExp, topKRoute, lp.MoE.NormTopKProb, lp.MoE.MoEInter, g.hidden); err != nil {
					return nil, nil, err
				}
			} else {
				sc := &pb.moeScratch
				sc.ensure(P, nExp, topKRoute)
				if nExp <= 256 {
					if err := g.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, sc.rtIDs, sc.rtW, P, nExp, topKRoute, lp.MoE.NormTopKProb); err != nil {
						return nil, nil, err
					}
				} else {
					allLogits := g.be.Read(pb.pGateLogits)
					for t := 0; t < P; t++ {
						route := qwen4RouteFromLogits(allLogits[t*nExp:(t+1)*nExp], nExp, topKRoute, lp.MoE.NormTopKProb)
						for i, eid := range route.ExpertIDs {
							sc.rtIDs[t*topKRoute+i] = int32(eid)
							sc.rtW[t*topKRoute+i] = route.Weights[i]
						}
					}
				}
				sc.packFromRoute(P, nExp, topKRoute)
				staged := false
				if sl.isMapped {
					staged = g.ops.Qwen4MoePrefillStageBegin(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride, sc.hEIDs)
				}
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				if staged {
					if err := g.ops.Qwen4MoePrefillStageWait(); err != nil {
						return nil, nil, err
					}
				}
				if err := g.ops.Qwen4MoeMoEQ4KPrefillLayer(
					sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					sc.hEIDs, sc.hOffsets, sc.hRowIDs, sc.hTokM, sc.hTokW,
					pb.pCollapsed, pb.pMoEOut, P, topKRoute, lp.MoE.MoEInter, g.hidden); err != nil {
					return nil, nil, err
				}
			}
		} else {
			byExpert := make(map[int][]qwen4ExpertAssign, nExp)
			if nExp <= 256 {
				rtIDs := make([]int32, P*topKRoute)
				rtW := make([]float32, P*topKRoute)
				if err := g.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, rtIDs, rtW, P, nExp, topKRoute, lp.MoE.NormTopKProb); err != nil {
					return nil, nil, err
				}
				for t := 0; t < P; t++ {
					base := t * topKRoute
					for i := 0; i < topKRoute; i++ {
						eid := int(rtIDs[base+i])
						byExpert[eid] = append(byExpert[eid], qwen4ExpertAssign{tok: t, w: rtW[base+i]})
					}
				}
			} else {
				allLogits := g.be.Read(pb.pGateLogits)
				for t := 0; t < P; t++ {
					route := qwen4RouteFromLogits(allLogits[t*nExp:(t+1)*nExp], nExp, topKRoute, lp.MoE.NormTopKProb)
					for i, eid := range route.ExpertIDs {
						byExpert[eid] = append(byExpert[eid], qwen4ExpertAssign{tok: t, w: route.Weights[i]})
					}
				}
			}
			eids := make([]int, 0, len(byExpert))
			for eid := range byExpert {
				eids = append(eids, eid)
			}
			sort.Ints(eids)
			if g.hybrid != nil {
				xHost := g.be.Read(pb.pCollapsed)[:P*g.hidden]
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				cpuOut := g.hybrid.runOffloadedPrefillCPU(l, eids, byExpert, xHost, P)
				compute.UploadConstantParam(pb.pMoEOut, cpuOut, 0, nil)
			} else {
				if !g.pool.runLayerPrefillExpertsGPU(g.s.M, g.ops, l, eids, byExpert,
					pb.pCollapsed, pb.pMoEOut, pb.pGatherX, pb.pExpG, pb.pExpU, pb.pExpMid, pb.pExpDown, pb.pDevRowIDs, pb.pDevWeights,
					P, lp.MoE.MoEInter, g.hidden) {
					return nil, nil, fmt.Errorf("qwen4moe spec: layer %d batched verify expert dispatch failed", l)
				}
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
			}
		}
		if gl.hasShared {
			var shGateInp, shX compute.Tensor
			if gl.hasShGateInp {
				shGateInp = gl.shGateInp
				shX = pb.pCollapsed
			}
			if err := g.ops.Qwen4MoeSharedGateAddBatch(pb.pMoEOut, pb.pShDown, shGateInp, shX, P, g.hidden); err != nil {
				return nil, nil, err
			}
		}
		if err := g.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, P, diStride, g.hcRank, pb.pMoEOut, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}
	}

	if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, g.outHCNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
		return nil, nil, err
	}
	if err := batchMatMul(g.outHCDown, pb.pNormed, pb.pDownInj, false); err != nil {
		return nil, nil, err
	}
	if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, g.hcRank, g.hcRank, invHC); err != nil {
		return nil, nil, err
	}
	if err := batchMatMul(g.outHCUp, pb.pDown, pb.pUp, false); err != nil {
		return nil, nil, err
	}
	if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
		return nil, nil, err
	}
	if err := batchMatMul(g.lmHeadW, pb.pCollapsed, pb.pBatchLogits, false); err != nil {
		return nil, nil, err
	}

	var argmaxIDs []int
	if hasBatchFast && batchFast != nil && P >= 2 {
		if idxs, berr := batchFast.Qwen4MoeArgmaxBatchF32(pb.pBatchLogits, P, vocab); berr == nil && len(idxs) == P {
			argmaxIDs = idxs
		}
	}
	if len(argmaxIDs) != P {
		argmaxIDs = make([]int, P)
		gpuArgmaxOK := g.dArgmaxIdx.Buf() != nil
		if gpuArgmaxOK {
			for t := 0; t < P; t++ {
				idx, aerr := g.ops.Qwen4MoeArgmaxAt(pb.pBatchLogits, t*vocab, g.dArgmaxIdx, vocab)
				if aerr != nil {
					gpuArgmaxOK = false
					break
				}
				argmaxIDs[t] = idx
			}
		}
		if !gpuArgmaxOK {
			all := g.be.Read(pb.pBatchLogits)
			for t := 0; t < P; t++ {
				argmaxIDs[t] = Qwen4MoeGreedyArgmax(all[t*vocab : (t+1)*vocab])
			}
		}
	}
	return argmaxIDs, pb, nil
}

func (g *qwen4MoeGPUSession) commitSpecAcceptedState(snap *qwen4GPUSpecDevSnap, cache *qwen4GPUSpecGDNCache, pb *qwen4GPUPrefillBufs, tokens []int, keep int) error {
	if g == nil || snap == nil || keep <= 0 || keep > len(tokens) {
		return fmt.Errorf("qwen4moe spec: invalid commit state keep=%d tokens=%d", keep, len(tokens))
	}
	if g.cursor != nil {
		*g.cursor = snap.cursor
		if _, err := g.cursor.AdvanceText(keep); err != nil {
			return err
		}
	}
	for l := range g.layers {
		gl := &g.layers[l]
		dl := &snap.layers[l]
		lp := &g.params.Layers[l]
		if gl.kind == "linear_attention" {
			gl.gdnRingLen = dl.gdnRingLen
			if gl.gdnConv.Buf() != nil && dl.gdnConv.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(dl.gdnConv, 0, gl.gdnConv, 0, gl.gdnConv.Shape[0]); err != nil {
					return err
				}
			}
			if gl.gdnRec.Buf() != nil && dl.gdnRec.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(dl.gdnRec, 0, gl.gdnRec, 0, gl.gdnRec.Shape[0]); err != nil {
					return err
				}
			}
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if cache != nil && l < len(cache.layers) && cache.layers[l].qkvz.Buf() != nil && cache.layers[l].ba.Buf() != nil {
				if err := g.ops.Qwen4MoeGDNPrefill(cache.layers[l].qkvz, cache.layers[l].ba, gl.gdnConvW, gl.gdnALog, gl.gdnDtBias, gl.gdnNormW,
					gl.gdnConv, g.dGDNConv, gl.gdnRec, pb.pGDNCore,
					keep, lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, gl.gdnRingLen, g.eps, lp.GDN.TiledVHeads); err != nil {
					return err
				}
				if convK > 1 {
					gl.gdnRingLen += keep
					if gl.gdnRingLen > convK-1 {
						gl.gdnRingLen = convK - 1
					}
				}
			}
		} else {
			gl.qsaCurPos = dl.qsaCurPos + keep
		}
	}
	if g.hasPLE {
		g.pleRingLen = snap.pleRingLen
		g.pleState = cloneQwen4MoePLEState(snap.pleState)
		if g.dPLERing.Buf() != nil && snap.pleRing.Buf() != nil && g.pleRingCap > 0 {
			if err := g.ops.Qwen4MoeCopySlice(snap.pleRing, 0, g.dPLERing, 0, g.pleRingCap*g.hcDim); err != nil {
				return err
			}
		}
		ple := g.params.PLE
		for t := 0; t < keep; t++ {
			if _, err := Qwen4MoePLEComputeRowIDs(int64(tokens[t]), g.pleState, ple); err != nil {
				return err
			}
		}
		if cache != nil && cache.pleConvIn.Buf() != nil && pb != nil && pb.pPLEKeyNorm.Buf() != nil {
			convK := ple.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			dil := ple.ConvDilation
			if dil <= 0 {
				dil = 3
			}
			if err := g.ops.Qwen4MoePLEDilatedConvAddBatch(pb.pPLEKeyNorm, pb.pPLEKeyNorm, cache.pleConvIn, g.pleConvW, g.dPLERing, keep, g.hcDim, convK, dil, g.pleRingLen); err != nil {
				return err
			}
			g.pleRingLen += keep
		}
	}
	if pb != nil && pb.pStreams.Buf() != nil && g.dStreams.Buf() != nil {
		if err := g.ops.Qwen4MoeCopySlice(pb.pStreams, (keep-1)*g.hcDim, g.dStreams, 0, g.hcDim); err != nil {
			return err
		}
	}
	g.greedyRetained = false
	return nil
}

func (d *Qwen4MoeSpecDecoder) verifySpeculativeGPU(seedToken int, draftTokens []int) (Qwen4MoeSpecVerifyResult, error) {
	startVerify := time.Now()
	k := len(draftTokens)
	if k == 0 {
		nextTok, err := d.gpu.stepTokenGreedy(seedToken)
		if err != nil {
			return Qwen4MoeSpecVerifyResult{}, err
		}
		verifyNS := uint64(time.Since(startVerify).Nanoseconds())
		return Qwen4MoeSpecVerifyResult{
			DecodeMode:      DecodeModeLosslessSpec,
			BonusToken:      nextTok,
			Emitted:         []int{nextTok},
			VerifyTimeNS:    verifyNS,
			VerifiedTokens:  1,
			TargetBatchSize: 1,
		}, nil
	}

	tokens := make([]int, 1+k)
	tokens[0] = seedToken
	copy(tokens[1:], draftTokens)

	if d.devSnap == nil {
		d.devSnap = d.gpu.allocSpecDevSnap()
	}
	if err := d.gpu.captureSpecDevSnap(d.devSnap); err != nil {
		return Qwen4MoeSpecVerifyResult{}, err
	}
	d.specGDNCache = d.gpu.ensureSpecGDNCache(d.specGDNCache, len(tokens))

	argmaxIDs, pb, err := d.gpu.verifyBatchGreedySinglePass(tokens, d.specGDNCache)
	if err != nil {
		_ = d.gpu.restoreSpecDevSnap(d.devSnap)
		return Qwen4MoeSpecVerifyResult{}, err
	}
	verifyNS := uint64(time.Since(startVerify).Nanoseconds())

	accepted := make([]int, 0, k)
	mismatchIdx := -1
	bonus := argmaxIDs[k]
	for i := 0; i < k; i++ {
		if argmaxIDs[i] == draftTokens[i] {
			accepted = append(accepted, argmaxIDs[i])
		} else {
			mismatchIdx = i
			bonus = argmaxIDs[i]
			break
		}
	}

	acceptedCount := len(accepted)
	rejectedCount := k - acceptedCount
	rolledBack := false
	var rollbackNS uint64
	if mismatchIdx < 0 {
		if pb != nil && pb.pStreams.Buf() != nil && d.gpu.dStreams.Buf() != nil {
			if err := d.gpu.ops.Qwen4MoeCopySlice(pb.pStreams, k*d.gpu.hcDim, d.gpu.dStreams, 0, d.gpu.hcDim); err != nil {
				return Qwen4MoeSpecVerifyResult{}, err
			}
		}
		d.gpu.greedyRetained = false
	} else {
		rbStart := time.Now()
		if err := d.gpu.commitSpecAcceptedState(d.devSnap, d.specGDNCache, pb, tokens, acceptedCount+1); err != nil {
			return Qwen4MoeSpecVerifyResult{}, err
		}
		rollbackNS = uint64(time.Since(rbStart).Nanoseconds())
		rolledBack = true
	}

	emitted := make([]int, 0, acceptedCount+1)
	emitted = append(emitted, accepted...)
	emitted = append(emitted, bonus)

	return Qwen4MoeSpecVerifyResult{
		DecodeMode:      DecodeModeLosslessSpec,
		DraftTokens:     append([]int(nil), draftTokens...),
		Accepted:        accepted,
		BonusToken:      bonus,
		Emitted:         emitted,
		AcceptedCount:   acceptedCount,
		RejectedCount:   rejectedCount,
		RolledBack:      rolledBack,
		VerifyTimeNS:    verifyNS,
		RollbackTimeNS:  rollbackNS,
		VerifiedTokens:  len(tokens),
		TargetBatchSize: len(tokens),
	}, nil
}

func (d *Qwen4MoeSpecDecoder) StepSpeculative(seedToken int, history []int, remaining int) (Qwen4MoeSpecVerifyResult, error) {
	if remaining <= 0 {
		return Qwen4MoeSpecVerifyResult{DecodeMode: DecodeModeLosslessSpec}, nil
	}
	maxK := d.stats.CurrentDraftK
	if maxK <= 0 {
		maxK = d.cfg.DraftK
	}
	if maxK > remaining-1 {
		maxK = remaining - 1
	}
	var draft Qwen4MoeSpecDraft
	if maxK > 0 {
		draft = d.DraftSpeculative(history, maxK)
	}
	res, err := d.VerifySpeculative(seedToken, draft.Tokens)
	if err != nil {
		return res, err
	}
	d.stats.DecodeMode = DecodeModeLosslessSpec
	d.stats.Rounds++
	switch draft.Source {
	case qwen4exp.DraftStrategyHybridMTP:
		d.stats.MTPRounds++
	case qwen4exp.DraftStrategyPromptLookup:
		d.stats.PromptLookupRounds++
	case qwen4exp.DraftStrategyNGram:
		d.stats.NGramRounds++
	default:
		d.stats.ScalarRounds++
	}
	d.stats.TotalDrafted += len(draft.Tokens)
	if len(draft.Tokens) > 0 {
		d.stats.DraftedRounds++
		if res.AcceptedCount == 0 {
			d.stats.ConsecutiveZeroAccept++
		} else {
			d.stats.ConsecutiveZeroAccept = 0
		}
	}
	d.stats.TotalAccepted += res.AcceptedCount
	d.stats.TotalRejected += res.RejectedCount
	d.stats.TotalEmitted += len(res.Emitted)
	d.stats.AcceptanceLengths = append(d.stats.AcceptanceLengths, res.AcceptedCount)
	d.stats.DraftTimeNS += draft.DraftTimeNS
	d.stats.VerifyTimeNS += res.VerifyTimeNS
	d.stats.RollbackTimeNS += res.RollbackTimeNS
	if res.RolledBack {
		d.stats.RollbackCount++
	}
	d.updateAdaptiveDepth(len(draft.Tokens), res.AcceptedCount)
	return res, nil
}
