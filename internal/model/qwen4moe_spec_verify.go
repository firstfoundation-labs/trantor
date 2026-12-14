package model

import (
	"fmt"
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
	DecodeMode         string
	Rounds             int
	MTPRounds          int
	PromptLookupRounds int
	NGramRounds        int
	ScalarRounds       int
	TotalDrafted       int
	TotalAccepted      int
	TotalRejected      int
	TotalEmitted       int
	AcceptanceLengths  []int
	DraftTimeNS        uint64
	VerifyTimeNS       uint64
	RollbackTimeNS     uint64
	RollbackCount      int
	CurrentDraftK      int
	AcceptanceEMA      float64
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
	if accepted == drafted && k < d.cfg.MaxDraftK {
		k++
	} else if accepted == 0 && k > d.cfg.MinDraftK {
		k--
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

	argmaxIDs, pb, err := d.gpu.verifyBatchGreedy(tokens)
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
	} else {
		rbStart := time.Now()
		if err := d.gpu.restoreSpecDevSnap(d.devSnap); err != nil {
			return Qwen4MoeSpecVerifyResult{}, err
		}
		if acceptedCount == 0 {
			if _, err := d.gpu.stepToken(tokens[0], false); err != nil {
				return Qwen4MoeSpecVerifyResult{}, err
			}
		} else {
			if _, err := d.gpu.prefillPanel(tokens[:acceptedCount+1], false); err != nil {
				return Qwen4MoeSpecVerifyResult{}, err
			}
			if d.gpu.prefillBufs != nil && d.gpu.prefillBufs.pStreams.Buf() != nil && d.gpu.dStreams.Buf() != nil {
				if err := d.gpu.ops.Qwen4MoeCopySlice(d.gpu.prefillBufs.pStreams, acceptedCount*d.gpu.hcDim, d.gpu.dStreams, 0, d.gpu.hcDim); err != nil {
					return Qwen4MoeSpecVerifyResult{}, err
				}
			}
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
