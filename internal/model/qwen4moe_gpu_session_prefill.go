package model

import (
	"fmt"
	"os"
	"sort"
	"sync"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

func (g *qwen4MoeGPUSession) prefillPLEBatch(ids []int, pb *qwen4GPUPrefillBufs) error {
	P := len(ids)
	ple := g.params.PLE
	usedDevBatch := false
	if g.devPLE != nil && g.devPLE.canBatchDevice() {
		var err error
		usedDevBatch, err = g.devPLE.gatherBatchDevice(ids, g.pleState, ple, pb.pPLEGathered)
		if err != nil {
			return err
		}
	}
	if !usedDevBatch {
		headDim := ple.HeadDim
		if headDim <= 0 {
			headDim = 128
		}
		need := P * g.hidden
		hostBuf := pb.pleHostBuf[:need]
		clear(hostBuf)
		allRowIDs := make([][]int64, P)
		for t, id := range ids {
			rids, err := Qwen4MoePLEComputeRowIDs(int64(id), g.pleState, ple)
			if err != nil {
				return err
			}
			allRowIDs[t] = rids
		}
		var wg sync.WaitGroup
		var firstErr error
		var errOnce sync.Once
		workers := 8
		if P < workers {
			workers = P
		}
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			wid := w
			go func() {
				defer wg.Done()
				for t := wid; t < P; t += workers {
					base := t * g.hidden
					for i, rid := range allRowIDs[t] {
						row, rerr := ple.LookupRow(rid)
						if rerr != nil {
							errOnce.Do(func() { firstErr = rerr })
							return
						}
						off := i * headDim
						if off+headDim <= g.hidden {
							copy(hostBuf[base+off:base+off+headDim], row[:headDim])
						}
					}
				}
			}()
		}
		wg.Wait()
		if firstErr != nil {
			return firstErr
		}
		compute.UploadConstantParam(pb.pPLEGathered, hostBuf, 0, nil)
	}
	var noQ8 compute.Tensor
	if err := g.ops.Qwen4MoeMatMulInto(g.pleKeyW, pb.pPLEGathered, pb.pPLEKey, noQ8, P, false); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoeMatMulInto(g.pleValW, pb.pPLEGathered, pb.pPLEVal, noQ8, P, false); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pPLEKey, g.pleNormKeyW, pb.pPLEKeyNorm, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, g.pleNormQryW, pb.pPLEQNorm, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoePLEGateBatch(pb.pPLEKeyNorm, pb.pPLEQNorm, pb.pPLEVal, pb.pPLEGV, P, g.hcCount, g.hidden); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pPLEGV, g.pleNormConvW, pb.pPLEConvIn, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
		return err
	}
	convK := ple.ConvKernel
	if convK <= 0 {
		convK = 4
	}
	dil := ple.ConvDilation
	if dil <= 0 {
		dil = 3
	}
	if err := g.ops.Qwen4MoePLEDilatedConvAddBatch(pb.pStreams, pb.pPLEGV, pb.pPLEConvIn, g.pleConvW, g.dPLERing, P, g.hcDim, convK, dil, g.pleRingLen); err != nil {
		return err
	}
	g.pleRingLen += P
	return nil
}

func (g *qwen4MoeGPUSession) prefillPanel(ids []int, wantLogits bool) ([]float32, error) {
	P := len(ids)
	if P == 1 {
		return g.stepToken(ids[0], wantLogits)
	}
	for _, id := range ids {
		if id < 0 || id >= g.params.VocabSize {
			return nil, fmt.Errorf("qwen4moe gpu: token %d out of vocab [0,%d)", id, g.params.VocabSize)
		}
	}
	positions, err := g.cursor.AdvanceText(P)
	if err != nil {
		return nil, err
	}
	pos0 := positions[0].Temporal

	pb := g.ensurePrefillBufs(P)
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

	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if g.hasPLE && g.pleLayerIdx == l {
			if err := g.prefillPLEBatch(ids, pb); err != nil {
				return nil, err
			}
		}

		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcAttnNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcAttnDownInj, pb.pNormed, pb.pDownInj, noQ8, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcAttnUp, pb.pDown, pb.pUp, noQ8, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, err
		}

		if gl.kind == "linear_attention" {
			if err := g.ops.Qwen4MoeMatMulInto(gl.gdnQKVGate, pb.pCollapsed, pb.pGDNQKVZ, noQ8, P, false); err != nil {
				return nil, err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.gdnBA, pb.pCollapsed, pb.pGDNBA, noQ8, P, false); err != nil {
				return nil, err
			}
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if err := g.ops.Qwen4MoeGDNPrefill(pb.pGDNQKVZ, pb.pGDNBA, gl.gdnConvW, gl.gdnALog, gl.gdnDtBias, gl.gdnNormW,
				gl.gdnConv, g.dGDNConv, gl.gdnRec, pb.pGDNCore,
				P, lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, gl.gdnRingLen, g.eps, lp.GDN.TiledVHeads); err != nil {
				return nil, err
			}
			if convK > 1 {
				gl.gdnRingLen += P
				if gl.gdnRingLen > convK-1 {
					gl.gdnRingLen = convK - 1
				}
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.gdnOutProj, pb.pGDNCore, pb.pAttnOut, noQ8, P, false); err != nil {
				return nil, err
			}
		} else {
			if gl.qsaCurPos+P > g.maxPos {
				if err := g.ensureQSACapacityKV(gl.qsaCurPos + P); err != nil {
					return nil, err
				}
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaQ, pb.pCollapsed, pb.pQRaw, noQ8, P, false); err != nil {
				return nil, err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaK, pb.pCollapsed, pb.pKIn, noQ8, P, false); err != nil {
				return nil, err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaV, pb.pCollapsed, pb.pVIn, noQ8, P, false); err != nil {
				return nil, err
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
				return nil, err
			}
			gl.qsaCurPos += P
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaO, pb.pQSACore, pb.pAttnOut, noQ8, P, false); err != nil {
				return nil, err
			}
		}
		if err := g.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, P, diStride, g.hcRank, pb.pAttnOut, g.hcCount, g.hidden); err != nil {
			return nil, err
		}

		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcFFNNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcFFNDownInj, pb.pNormed, pb.pDownInj, noQ8, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcFFNUp, pb.pDown, pb.pUp, noQ8, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, err
		}

		if err := g.ops.Qwen4MoeMatMulInto(gl.moeGate, pb.pCollapsed, pb.pGateLogits, noQ8, P, false); err != nil {
			return nil, err
		}
		nExp := lp.MoE.NumExperts
		topKRoute := lp.MoE.TopK
		byExpert := make(map[int][]qwen4ExpertAssign, nExp)
		if nExp <= 256 {
			rtIDs := make([]int32, P*topKRoute)
			rtW := make([]float32, P*topKRoute)
			if err := g.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, rtIDs, rtW, P, nExp, topKRoute, lp.MoE.NormTopKProb); err != nil {
				return nil, err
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

		runSharedBatch := func() error {
			if !gl.hasShared {
				return nil
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.shGate, pb.pCollapsed, pb.pShGate, noQ8, P, false); err != nil {
				return err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.shUp, pb.pCollapsed, pb.pShUp, noQ8, P, false); err != nil {
				return err
			}
			if err := g.ops.Qwen4MoeSwiGLUInto(pb.pShGate, pb.pShUp, pb.pShMid, P*lp.MoE.SharedInter); err != nil {
				return err
			}
			return g.ops.Qwen4MoeMatMulInto(gl.shDown, pb.pShMid, pb.pShDown, noQ8, P, false)
		}

		if g.hybrid != nil && g.hybrid.isVRAMLayer(l) {
			sl := &g.hybrid.vramLayers[l]
			staged := false
			if sl.isMapped {
				eid32 := make([]int32, len(eids))
				for i, eid := range eids {
					eid32[i] = int32(eid)
				}
				staged = g.ops.Qwen4MoePrefillStageBegin(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride, eid32)
			}
			if err := runSharedBatch(); err != nil {
				return nil, err
			}
			if staged {
				if err := g.ops.Qwen4MoePrefillStageWait(); err != nil {
					return nil, err
				}
			}
			topK := lp.MoE.TopK
			totalM := P * topK
			hEIDs := make([]int32, len(eids))
			hOffsets := make([]int32, len(eids)+1)
			hRowIDs := make([]int32, 0, totalM)
			hTokM := make([]int32, totalM)
			hTokW := make([]float32, totalM)
			tokSlot := make([]int, P)
			for i, eid := range eids {
				hEIDs[i] = int32(eid)
				hOffsets[i] = int32(len(hRowIDs))
				for _, a := range byExpert[eid] {
					mIdx := len(hRowIDs)
					hRowIDs = append(hRowIDs, int32(a.tok))
					kIdx := tokSlot[a.tok]
					tokSlot[a.tok] = kIdx + 1
					hTokM[a.tok*topK+kIdx] = int32(mIdx)
					hTokW[a.tok*topK+kIdx] = a.w
				}
			}
			hOffsets[len(eids)] = int32(len(hRowIDs))
			if err := g.ops.Qwen4MoeMoEQ4KPrefillLayer(
				sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
				hEIDs, hOffsets, hRowIDs, hTokM, hTokW,
				pb.pCollapsed, pb.pMoEOut, P, topK, lp.MoE.MoEInter, g.hidden); err != nil {
				return nil, err
			}
		} else if g.hybrid != nil {
			xHost := g.be.Read(pb.pCollapsed)[:P*g.hidden]
			if err := runSharedBatch(); err != nil {
				return nil, err
			}
			cpuOut := g.hybrid.runOffloadedPrefillCPU(l, eids, byExpert, xHost, P)
			compute.UploadConstantParam(pb.pMoEOut, cpuOut, 0, nil)
		} else {
			if !g.pool.runLayerPrefillExpertsGPU(g.s.M, g.ops, l, eids, byExpert,
				pb.pCollapsed, pb.pMoEOut, pb.pGatherX, pb.pExpG, pb.pExpU, pb.pExpMid, pb.pExpDown, pb.pDevRowIDs, pb.pDevWeights,
				P, lp.MoE.MoEInter, g.hidden) {
				return nil, fmt.Errorf("qwen4moe gpu: layer %d batched prefill expert dispatch failed", l)
			}
			if err := runSharedBatch(); err != nil {
				return nil, err
			}
		}
		if gl.hasShared {
			var shGateInp, shX compute.Tensor
			if gl.hasShGateInp {
				shGateInp = gl.shGateInp
				shX = pb.pCollapsed
			}
			if err := g.ops.Qwen4MoeSharedGateAddBatch(pb.pMoEOut, pb.pShDown, shGateInp, shX, P, g.hidden); err != nil {
				return nil, err
			}
		}
		if err := g.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, P, diStride, g.hcRank, pb.pMoEOut, g.hcCount, g.hidden); err != nil {
			return nil, err
		}
	}

	if !wantLogits {
		return nil, nil
	}
	if err := g.ops.Qwen4MoeCopySlice(pb.pStreams, (P-1)*g.hcDim, g.dStreams, 0, g.hcDim); err != nil {
		return nil, err
	}
	return g.emitLogitsFromDStreams()
}

func (g *qwen4MoeGPUSession) prefillNoLogits(ids []int) error {
	if len(ids) == 0 {
		return nil
	}
	if _, ok := g.be.(compute.Qwen4MoePrefillFastOps); ok && os.Getenv("TRANTOR_QWEN4_PREFILL_FAST") != "0" {
		_, err := g.prefillFastWithLogits(ids, false)
		return err
	}
	for off := 0; off < len(ids); off += qwen4GPUPrefillPanelCap {
		end := off + qwen4GPUPrefillPanelCap
		if end > len(ids) {
			end = len(ids)
		}
		if _, err := g.prefillPanel(ids[off:end], false); err != nil {
			return err
		}
	}
	return nil
}

func (g *qwen4MoeGPUSession) prefill(ids []int) ([]float32, error) {
	if len(ids) == 0 {
		return nil, fmt.Errorf("qwen4moe gpu: empty prefill")
	}
	if _, ok := g.be.(compute.Qwen4MoePrefillFastOps); ok && os.Getenv("TRANTOR_QWEN4_PREFILL_FAST") != "0" {
		return g.prefillFast(ids)
	}
	var logits []float32
	for off := 0; off < len(ids); off += qwen4GPUPrefillPanelCap {
		end := off + qwen4GPUPrefillPanelCap
		if end > len(ids) {
			end = len(ids)
		}
		var err error
		logits, err = g.prefillPanel(ids[off:end], end == len(ids))
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

func (bs *BatchSession) qwen4MoeGPUBatchOK(batch int) bool {
	if bs == nil || bs.M == nil || batch < 2 || batch > 128 || !bs.M.Cfg.IsQwen4Family() {
		return false
	}
	for _, s := range bs.Seqs {
		if s == nil || s.qwen4GPU == nil || s.qwen4GPU.hybrid == nil {
			return false
		}
	}
	return true
}

func qwen4BatchQSASplitsBucket(B, nHeads, maxCurPos int) int {
	if maxCurPos < 1024 || B <= 0 || nHeads <= 0 {
		return 1
	}
	const targetBlocks = 256
	baseBlocks := B * nHeads
	s := (targetBlocks + baseBlocks - 1) / baseBlocks
	if s < 4 && baseBlocks < 128 {
		s = 4
	}
	maxByLen := (maxCurPos + 1) / 64
	if s > maxByLen {
		s = maxByLen
	}
	if s > 32 {
		s = 32
	}
	if s < 1 {
		s = 1
	}
	return s
}

func (bs *BatchSession) qwen4BatchGraphEligibility(B int, useFastPtrs, useBatchGPULRU, profActive bool) qwen4BatchGraphEligibility {
	elig := qwen4BatchGraphEligibility{
		Enabled:        qwen4BatchGraphEnabled(),
		SteadyState:    true,
		StaticPointers: false,
		NoKVGrowth:     true,
	}
	if !elig.Enabled || B < 2 || B > 128 || len(bs.Seqs) < B || profActive {
		elig.SteadyState = false
		return elig
	}
	g0 := bs.Seqs[0].qwen4GPU
	if g0 == nil || g0.hybrid == nil {
		elig.SteadyState = false
		return elig
	}
	elig.StaticPointers = useFastPtrs && !g0.hasPLE && (g0.hybrid.isAllVRAM() || useBatchGPULRU)

	const (
		fnvOffset64 uint64 = 14695981039346656037
		fnvPrime64  uint64 = 1099511628211
	)
	mix := func(h, v uint64) uint64 {
		h ^= v
		return h * fnvPrime64
	}
	fp := mix(fnvOffset64, uint64(B))
	maxQSAPos := 0
	qsaHeads := 0
	for b := 0; b < B; b++ {
		gb := bs.Seqs[b].qwen4GPU
		if gb == nil {
			elig.SteadyState = false
			elig.StaticPointers = false
			return elig
		}
		fp = mix(fp, uint64(uintptr(unsafe.Pointer(gb))))
		fp = mix(fp, uint64(gb.maxPos))
		laneQSAPos := -1
		for l := range gb.layers {
			glb := &gb.layers[l]
			lp := &gb.params.Layers[l]
			if glb.kind == "linear_attention" {
				convK := lp.GDN.ConvKernel
				if convK <= 0 {
					convK = 4
				}
				if lp.GDN.KHeadDim > 128 || lp.GDN.VHeadDim > 128 {
					elig.StaticPointers = false
				}
				if convK > 1 && glb.gdnRingLen != convK-1 {
					elig.SteadyState = false
				}
			} else {
				if lp.QSA != nil {
					if lp.QSA.HeadDim > 0 && lp.QSA.HeadDim != 256 {
						elig.StaticPointers = false
					}
					if lp.QSA.NumHeads > qsaHeads {
						qsaHeads = lp.QSA.NumHeads
					}
				}
				if glb.qsaCurPos >= gb.maxPos {
					elig.NoKVGrowth = false
				}
				if laneQSAPos < 0 {
					laneQSAPos = glb.qsaCurPos
				} else if glb.qsaCurPos != laneQSAPos {
					elig.SteadyState = false
				}
				if glb.qsaCurPos > maxQSAPos {
					maxQSAPos = glb.qsaCurPos
				}
			}
		}
	}
	fp = mix(fp, uint64(qwen4BatchQSASplitsBucket(B, qsaHeads, maxQSAPos)))
	elig.LanesFingerprint = fp
	return elig
}

func (bs *BatchSession) reclaimQwen4BatchPrefillArenas(B int) {
	if bs == nil || B <= 0 || len(bs.Seqs) < B {
		return
	}
	// stepBatchQwen4MoeGPU only uses g0's arena; release peer arenas so B-1 slots don't pin dead VRAM.
	for b := 1; b < B; b++ {
		if gb := bs.Seqs[b].qwen4GPU; gb != nil && gb.prefillArena != nil {
			gb.releasePrefillArena()
		}
	}
	g0 := bs.Seqs[0].qwen4GPU
	if g0 != nil && g0.prefillArena != nil && g0.prefillArena.bufs != nil {
		if total, _, ok := compute.DeviceMemoryInfo(g0.be); ok && total > 0 && total < qwen4AllVRAMThresholdBytes {
			shrinkThresh := B * 2
			if shrinkThresh < 64 {
				shrinkThresh = 64
			}
			if g0.prefillArena.bufs.capP > shrinkThresh {
				g0.releasePrefillArena()
			}
		}
	}
}

func (bs *BatchSession) stepBatchQwen4MoeGPU(ids []int) [][]float32 {
	B := len(ids)
	g0 := bs.Seqs[0].qwen4GPU
	prof := beginQwen4StageTimer(g0.be)
	pfOps, hasPF := g0.be.(compute.Qwen4MoePrefillFastOps)
	batchFast, hasBatchFast := g0.be.(compute.Qwen4MoeBatchDecodeFastOps)
	batchGraphOps, hasBatchGraphOps := g0.be.(compute.Qwen4MoeBatchGraphOps)
	livePolicy := LiveQwen4Policy()
	lruBatchOps, hasLRUBatch := g0.be.(compute.Qwen4MoeMappedLRUBatchOps)
	useBatchGPULRU := resolveQwen4BatchGPULRU(hasLRUBatch && lruBatchOps != nil, livePolicy)
	useFastPtrs := hasBatchFast && batchFast != nil
	batchElig := bs.qwen4BatchGraphEligibility(B, useFastPtrs, useBatchGPULRU, prof.active)
	if g0.hybrid != nil && g0.hybrid.isAllVRAM() && (!hasPF || pfOps == nil) {
		batchElig.StaticPointers = false
	}
	resetBatchGraph := func() {
		if hasBatchGraphOps && batchGraphOps != nil {
			batchGraphOps.Qwen4MoeBatchGraphReset()
		} else if g0.ops != nil {
			g0.ops.Qwen4MoeGraphReset()
		}
	}
	qwen4BatchGraph.beginStep(
		B,
		bs,
		batchElig,
		compute.TIREffectiveGraphEpoch(),
		LiveQwen4PolicyGeneration(),
		resetBatchGraph,
	)
	graphAction := qwen4BatchGraph.actionForStep(B, batchElig)
	if !hasBatchGraphOps || batchGraphOps == nil {
		graphAction = qwen4BatchGraphActionEager
	}
	bs.reclaimQwen4BatchPrefillArenas(B)
	var pb *qwen4GPUPrefillBufs
	var pfSt *qwen4FastPrefillState
	if hasPF && pfOps != nil {
		var err error
		pb, pfSt, err = g0.ensurePrefillBufsFast(B)
		if err != nil {
			panic(err)
		}
	} else {
		pb = g0.ensurePrefillBufs(B)
	}
	vocab := g0.params.VocabSize
	if pb.pBatchLogCap < B {
		if g0.hybrid != nil {
			var m *Model
			if g0.s != nil {
				m = g0.s.M
			}
			qwen4EnsureHeadroomOrShrinkLRU(m, g0.be, g0.ops, g0.hybrid, int64(B)*int64(vocab)*4)
		}
		newLogits, err := g0.allocZeroDetached([]int{B * vocab}, "qwen4-p-batch-logits")
		if err != nil {
			panic(err)
		}
		g0.prefillArena.replaceOwnedTensor(g0.be, pb.pBatchLogits, newLogits)
		pb.pBatchLogits = newLogits
		pb.pBatchLogCap = B
	}

	bcastOps, hasBcast := g0.be.(compute.Qwen4MoePrefillBroadcastOps)
	useBcast := hasBcast && bcastOps != nil
	usePLEBatch := useFastPtrs && g0.hasPLE && g0.devPLE != nil && g0.devPLE.canBatchDevice()
	bsc := &pb.batchScratch
	bsc.ensure(B, g0.hcDim, useFastPtrs, usePLEBatch, !useBcast)
	posT, posH, posW := bsc.posT, bsc.posH, bsc.posW
	if useBcast {
		needEmb := B * g0.hidden
		if len(g0.prefillArena.embedHost) < needEmb {
			g0.prefillArena.embedHost = make([]float32, needEmb)
		}
		hostEmb := g0.prefillArena.embedHost[:needEmb]
		for b, id := range ids {
			gb := bs.Seqs[b].qwen4GPU
			pos, err := gb.cursor.AdvanceText(1)
			if err != nil {
				panic(err)
			}
			posT[b], posH[b], posW[b] = pos[0].Temporal, pos[0].Height, pos[0].Width
			var emb []float32
			if g0.params.EmbedLookup != nil {
				emb = g0.params.EmbedLookup(id)
			} else {
				emb = g0.params.Embed[id*g0.hidden : (id+1)*g0.hidden]
			}
			copy(hostEmb[b*g0.hidden:(b+1)*g0.hidden], emb)
		}
		compute.UploadConstantParam(pb.pCollapsed, hostEmb, 0, nil)
		if err := bcastOps.Qwen4MoeBroadcastStreamsBatch(pb.pCollapsed, pb.pStreams, B, g0.hcCount, g0.hidden); err != nil {
			panic(err)
		}
	} else {
		hostStreams := bsc.hostStreams
		for b, id := range ids {
			gb := bs.Seqs[b].qwen4GPU
			pos, err := gb.cursor.AdvanceText(1)
			if err != nil {
				panic(err)
			}
			posT[b], posH[b], posW[b] = pos[0].Temporal, pos[0].Height, pos[0].Width
			var emb []float32
			if g0.params.EmbedLookup != nil {
				emb = g0.params.EmbedLookup(id)
			} else {
				emb = g0.params.Embed[id*g0.hidden : (id+1)*g0.hidden]
			}
			base := b * g0.hcDim
			for c := 0; c < g0.hcCount; c++ {
				copy(hostStreams[base+c*g0.hidden:base+(c+1)*g0.hidden], emb)
			}
		}
		compute.UploadConstantParam(pb.pStreams, hostStreams, 0, nil)
	}

	invHC := float32(1.0 / float64(g0.hcCount))
	diStride := g0.hcRank + g0.hcCount
	var noQ8 compute.Tensor
	batchMatMul := func(w, x, y compute.Tensor, reuse bool) error {
		if hasPF && pfOps != nil && pfSt != nil {
			return pfOps.Qwen4MoeMatMulBatchPrefill(w, x, y, pfSt.pActF16, B, reuse)
		}
		return g0.ops.Qwen4MoeMatMulInto(w, x, y, noQ8, B, false)
	}

	var convRings, recStates, kCaches, vCaches []compute.Tensor
	var ringLens, curPos32, posT32, posH32, posW32 []int32
	if useFastPtrs {
		convRings = bsc.convRings
		recStates = bsc.recStates
		kCaches = bsc.kCaches
		vCaches = bsc.vCaches
		ringLens = bsc.ringLens
		curPos32 = bsc.curPos32
		posT32 = bsc.posT32
		posH32 = bsc.posH32
		posW32 = bsc.posW32
		firstQSALayer := -1
		for l := range g0.layers {
			if g0.layers[l].kind != "linear_attention" {
				firstQSALayer = l
				break
			}
		}
		for b := 0; b < B; b++ {
			posT32[b] = int32(posT[b])
			posH32[b] = int32(posH[b])
			posW32[b] = int32(posW[b])
			if firstQSALayer >= 0 {
				curPos32[b] = int32(bs.Seqs[b].qwen4GPU.layers[firstQSALayer].qsaCurPos)
			} else {
				curPos32[b] = 0
			}
		}
	}
	if prof.active {
		prof.markOther()
	}

	advanceBatchQSACurPos := func() {
		for l := range g0.layers {
			if g0.layers[l].kind != "linear_attention" {
				for b := 0; b < B; b++ {
					bs.Seqs[b].qwen4GPU.layers[l].qsaCurPos++
				}
			}
		}
	}

	runLayersAndHead := func(advanceHostPos bool) {
		for l := range g0.layers {
			gl0 := &g0.layers[l]
			lp := &g0.params.Layers[l]
			if g0.hasPLE && g0.pleLayerIdx == l {
				if usePLEBatch {
					ple := g0.params.PLE
					pleStates := bsc.pleStates
					for b := 0; b < B; b++ {
						gb := bs.Seqs[b].qwen4GPU
						pleStates[b] = gb.pleState
						convRings[b] = gb.dPLERing
						ringLens[b] = int32(gb.pleRingLen)
					}
					if used, err := g0.devPLE.gatherBatchStatesDevice(ids, pleStates, ple, pb.pPLEGathered); err != nil {
						panic(err)
					} else if used {
						if err := batchMatMul(g0.pleKeyW, pb.pPLEGathered, pb.pPLEKey, false); err != nil {
							panic(err)
						}
						if err := batchMatMul(g0.pleValW, pb.pPLEGathered, pb.pPLEVal, qwen4CanReusePrefillAct(g0.pleKeyW.Dtype, g0.pleValW.Dtype)); err != nil {
							panic(err)
						}
						if err := g0.ops.Qwen4MoeGroupedRMSNormBatch(pb.pPLEKey, g0.pleNormKeyW, pb.pPLEKeyNorm, B, g0.hcCount, g0.hidden, g0.eps, g0.gain1p); err != nil {
							panic(err)
						}
						if err := g0.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, g0.pleNormQryW, pb.pPLEQNorm, B, g0.hcCount, g0.hidden, g0.eps, g0.gain1p); err != nil {
							panic(err)
						}
						if err := g0.ops.Qwen4MoePLEGateBatch(pb.pPLEKeyNorm, pb.pPLEQNorm, pb.pPLEVal, pb.pPLEGV, B, g0.hcCount, g0.hidden); err != nil {
							panic(err)
						}
						if err := g0.ops.Qwen4MoeGroupedRMSNormBatch(pb.pPLEGV, g0.pleNormConvW, pb.pPLEConvIn, B, g0.hcCount, g0.hidden, g0.eps, g0.gain1p); err != nil {
							panic(err)
						}
						convK := ple.ConvKernel
						if convK <= 0 {
							convK = 4
						}
						dil := ple.ConvDilation
						if dil <= 0 {
							dil = 3
						}
						if err := batchFast.Qwen4MoePLEDilatedConvAddBatchPtrs(pb.pStreams, pb.pPLEGV, pb.pPLEConvIn, g0.pleConvW, convRings, ringLens, B, g0.hcDim, convK, dil); err != nil {
							panic(err)
						}
						for b := 0; b < B; b++ {
							bs.Seqs[b].qwen4GPU.pleRingLen++
						}
					}
				} else {
					for b, id := range ids {
						gb := bs.Seqs[b].qwen4GPU
						if err := g0.ops.Qwen4MoeCopySlice(pb.pStreams, b*g0.hcDim, gb.dStreams, 0, g0.hcDim); err != nil {
							panic(err)
						}
						if err := gb.stepPLE(id); err != nil {
							panic(err)
						}
						if err := g0.ops.Qwen4MoeCopySlice(gb.dStreams, 0, pb.pStreams, b*g0.hcDim, g0.hcDim); err != nil {
							panic(err)
						}
					}
				}
				if prof.active {
					prof.markOther()
				}
			}

			if err := g0.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl0.hcAttnNorm, pb.pNormed, B, g0.hcCount, g0.hidden, g0.eps, g0.gain1p); err != nil {
				panic(err)
			}
			if err := batchMatMul(gl0.hcAttnDownInj, pb.pNormed, pb.pDownInj, false); err != nil {
				panic(err)
			}
			if err := g0.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, B, diStride, g0.hcRank, invHC); err != nil {
				panic(err)
			}
			if err := batchMatMul(gl0.hcAttnUp, pb.pDown, pb.pUp, false); err != nil {
				panic(err)
			}
			if err := g0.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, B, g0.hcCount, g0.hidden); err != nil {
				panic(err)
			}
			if prof.active {
				prof.markMHC()
			}

			if gl0.kind == "linear_attention" {
				if err := batchMatMul(gl0.gdnQKVGate, pb.pCollapsed, pb.pGDNQKVZ, false); err != nil {
					panic(err)
				}
				if err := batchMatMul(gl0.gdnBA, pb.pCollapsed, pb.pGDNBA, qwen4CanReusePrefillAct(gl0.gdnQKVGate.Dtype, gl0.gdnBA.Dtype)); err != nil {
					panic(err)
				}
				convK := lp.GDN.ConvKernel
				if convK <= 0 {
					convK = 4
				}
				if hasBatchFast && batchFast != nil && lp.GDN.KHeadDim <= 128 && lp.GDN.VHeadDim <= 128 {
					for b := 0; b < B; b++ {
						glb := &bs.Seqs[b].qwen4GPU.layers[l]
						convRings[b] = glb.gdnConv
						recStates[b] = glb.gdnRec
						ringLens[b] = int32(glb.gdnRingLen)
					}
					if err := batchFast.Qwen4MoeGDNStepBatchPtrs(
						pb.pGDNQKVZ, pb.pGDNBA, gl0.gdnConvW, gl0.gdnALog, gl0.gdnDtBias, gl0.gdnNormW,
						convRings, recStates, ringLens, pb.pGDNCore, B,
						lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, g0.eps, lp.GDN.TiledVHeads); err != nil {
						panic(err)
					}
					if advanceHostPos && convK > 1 {
						for b := 0; b < B; b++ {
							glb := &bs.Seqs[b].qwen4GPU.layers[l]
							if glb.gdnRingLen < convK-1 {
								glb.gdnRingLen++
							}
						}
					}
				} else {
					vTotal := lp.GDN.NumVHeads * lp.GDN.VHeadDim
					convDim := 2*lp.GDN.NumKHeads*lp.GDN.KHeadDim + vTotal
					qkvzStride := convDim + vTotal
					baStride := 2 * lp.GDN.NumVHeads
					for b := 0; b < B; b++ {
						gb := bs.Seqs[b].qwen4GPU
						glb := &gb.layers[l]
						if err := g0.ops.Qwen4MoeGDNStepAt(pb.pGDNQKVZ, pb.pGDNBA, b*qkvzStride, b*baStride,
							gl0.gdnConvW, gl0.gdnALog, gl0.gdnDtBias, gl0.gdnNormW,
							glb.gdnConv, g0.dGDNConv, glb.gdnRec, pb.pGDNCore, b*vTotal,
							lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, glb.gdnRingLen, g0.eps, lp.GDN.TiledVHeads); err != nil {
							panic(err)
						}
						if convK > 1 && glb.gdnRingLen < convK-1 {
							glb.gdnRingLen++
						}
					}
				}
				if err := batchMatMul(gl0.gdnOutProj, pb.pGDNCore, pb.pAttnOut, false); err != nil {
					panic(err)
				}
				if prof.active {
					prof.markGDN()
				}
			} else {
				if err := batchMatMul(gl0.qsaQ, pb.pCollapsed, pb.pQRaw, false); err != nil {
					panic(err)
				}
				if err := batchMatMul(gl0.qsaK, pb.pCollapsed, pb.pKIn, qwen4CanReusePrefillAct(gl0.qsaQ.Dtype, gl0.qsaK.Dtype)); err != nil {
					panic(err)
				}
				reuseV := qwen4CanReusePrefillAct(gl0.qsaK.Dtype, gl0.qsaV.Dtype) || qwen4CanReusePrefillAct(gl0.qsaQ.Dtype, gl0.qsaV.Dtype)
				if err := batchMatMul(gl0.qsaV, pb.pCollapsed, pb.pVIn, reuseV); err != nil {
					panic(err)
				}
				ropeCfg := lp.QSA.MRoPE
				if ropeCfg.HeadDim <= 0 {
					ropeCfg = DefaultQwen4MoeMRoPEConfig()
					ropeCfg.HeadDim = lp.QSA.HeadDim
				}
				for b := 0; b < B; b++ {
					gb := bs.Seqs[b].qwen4GPU
					glb := &gb.layers[l]
					if glb.qsaCurPos >= gb.maxPos {
						if err := gb.ensureQSACapacityKV(glb.qsaCurPos + 1); err != nil {
							panic(err)
						}
					}
				}
				if hasBatchFast && batchFast != nil && lp.QSA.HeadDim == 256 {
					for b := 0; b < B; b++ {
						glb := &bs.Seqs[b].qwen4GPU.layers[l]
						kCaches[b] = glb.qsaKCache
						vCaches[b] = glb.qsaVCache
						curPos32[b] = int32(glb.qsaCurPos)
					}
					if err := batchFast.Qwen4MoeQSAStepBatchPtrs(
						pb.pQRaw, pb.pKIn, pb.pVIn, gl0.qsaQNorm, gl0.qsaKNorm,
						kCaches, vCaches, curPos32, posT32, posH32, posW32, pb.pQSACore, B,
						lp.QSA.NumHeads, lp.QSA.NumKVHeads, lp.QSA.HeadDim, ropeCfg.RotaryDim(), ropeCfg.RopeTheta,
						g0.encodeQSASecH(ropeCfg.MRoPESection[1]), ropeCfg.MRoPESection[2], g0.eps, g0.gain1p, lp.QSA.OutputGateSigmoid); err != nil {
						panic(err)
					}
					if advanceHostPos {
						for b := 0; b < B; b++ {
							bs.Seqs[b].qwen4GPU.layers[l].qsaCurPos++
						}
					}
				} else {
					qStride := lp.QSA.NumHeads * lp.QSA.HeadDim
					if lp.QSA.OutputGateSigmoid {
						qStride *= 2
					}
					kvStride := lp.QSA.NumKVHeads * lp.QSA.HeadDim
					oStride := lp.QSA.NumHeads * lp.QSA.HeadDim
					for b := 0; b < B; b++ {
						gb := bs.Seqs[b].qwen4GPU
						glb := &gb.layers[l]
						if err := g0.ops.Qwen4MoeQSAStepAt(pb.pQRaw, pb.pKIn, pb.pVIn, b*qStride, b*kvStride,
							gl0.qsaQNorm, gl0.qsaKNorm, g0.dQBuf, g0.dGateBuf, glb.qsaKCache, glb.qsaVCache, pb.pQSACore, b*oStride,
							lp.QSA.NumHeads, lp.QSA.NumKVHeads, lp.QSA.HeadDim, ropeCfg.RotaryDim(), ropeCfg.RopeTheta,
							posT[b], posH[b], posW[b], gb.encodeQSASecH(ropeCfg.MRoPESection[1]), ropeCfg.MRoPESection[2],
							glb.qsaCurPos, gb.maxPos, g0.eps, g0.gain1p, lp.QSA.OutputGateSigmoid); err != nil {
							panic(err)
						}
						glb.qsaCurPos++
					}
				}
				if err := batchMatMul(gl0.qsaO, pb.pQSACore, pb.pAttnOut, false); err != nil {
					panic(err)
				}
				if prof.active {
					prof.markQSA()
				}
			}

			if err := g0.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, B, diStride, g0.hcRank, pb.pAttnOut, g0.hcCount, g0.hidden); err != nil {
				panic(err)
			}
			if err := g0.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl0.hcFFNNorm, pb.pNormed, B, g0.hcCount, g0.hidden, g0.eps, g0.gain1p); err != nil {
				panic(err)
			}
			if err := batchMatMul(gl0.hcFFNDownInj, pb.pNormed, pb.pDownInj, false); err != nil {
				panic(err)
			}
			if err := g0.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, B, diStride, g0.hcRank, invHC); err != nil {
				panic(err)
			}
			if err := batchMatMul(gl0.hcFFNUp, pb.pDown, pb.pUp, false); err != nil {
				panic(err)
			}
			if err := g0.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, B, g0.hcCount, g0.hidden); err != nil {
				panic(err)
			}
			if prof.active {
				prof.markMHC()
			}

			if err := batchMatMul(gl0.moeGate, pb.pCollapsed, pb.pGateLogits, false); err != nil {
				panic(err)
			}
			if prof.active {
				prof.markRoutedMoE()
			}
			nExp := lp.MoE.NumExperts
			topK := lp.MoE.TopK
			sl := &g0.hybrid.vramLayers[l]
			runSharedBatch := func() {
				if !gl0.hasShared {
					return
				}
				reuseShG := qwen4CanReusePrefillAct(gl0.moeGate.Dtype, gl0.shGate.Dtype)
				if err := batchMatMul(gl0.shGate, pb.pCollapsed, pb.pShGate, reuseShG); err != nil {
					panic(err)
				}
				reuseShU := qwen4CanReusePrefillAct(gl0.shGate.Dtype, gl0.shUp.Dtype) || qwen4CanReusePrefillAct(gl0.moeGate.Dtype, gl0.shUp.Dtype)
				if err := batchMatMul(gl0.shUp, pb.pCollapsed, pb.pShUp, reuseShU); err != nil {
					panic(err)
				}
				if err := g0.ops.Qwen4MoeSwiGLUInto(pb.pShGate, pb.pShUp, pb.pShMid, B*lp.MoE.SharedInter); err != nil {
					panic(err)
				}
				if err := batchMatMul(gl0.shDown, pb.pShMid, pb.pShDown, false); err != nil {
					panic(err)
				}
				if prof.active {
					prof.markSharedMoE()
				}
			}
			if hasPF && pfOps != nil && !sl.isMapped && sl.gatePtr != nil {
				runSharedBatch()
				if err := pfOps.Qwen4MoeMoEQ4KSlabPrefillGrouped(
					sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					pb.pGateLogits, pb.pCollapsed, pb.pMoEOut,
					B, nExp, topK, lp.MoE.NormTopKProb, lp.MoE.MoEInter, g0.hidden); err != nil {
					panic(err)
				}
				if prof.active {
					prof.markRoutedMoE()
				}
			} else if useBatchGPULRU && sl.isMapped && sl.gatePtr != nil {
				runSharedBatch()
				if err := lruBatchOps.Qwen4MoeMoEQ4KMappedLRUBatch(
					l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					pb.pGateLogits, pb.pCollapsed, pb.pMoEOut,
					B, nExp, topK, lp.MoE.NormTopKProb, lp.MoE.MoEInter, g0.hidden); err != nil {
					panic(err)
				}
				if prof.active {
					prof.markRoutedMoE()
				}
			} else {
				sc := &pb.moeScratch
				sc.ensure(B, nExp, topK)
				if err := g0.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, sc.rtIDs, sc.rtW, B, nExp, topK, lp.MoE.NormTopKProb); err != nil {
					panic(err)
				}
				sc.packFromRoute(B, nExp, topK)

				stageOverlap := true
				if livePolicy.BatchMoEStagingOverlap != nil {
					stageOverlap = *livePolicy.BatchMoEStagingOverlap
				}
				staged := false
				if sl.isMapped && stageOverlap {
					staged = g0.ops.Qwen4MoePrefillStageBegin(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride, sc.hEIDs)
				}
				if prof.active {
					prof.markRoutedMoE()
				}
				runSharedBatch()
				if sl.isMapped && !stageOverlap {
					staged = g0.ops.Qwen4MoePrefillStageBegin(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride, sc.hEIDs)
				}
				if staged {
					if err := g0.ops.Qwen4MoePrefillStageWait(); err != nil {
						panic(err)
					}
				}
				if err := g0.ops.Qwen4MoeMoEQ4KPrefillLayer(
					sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					sc.hEIDs, sc.hOffsets, sc.hRowIDs, sc.hTokM, sc.hTokW,
					pb.pCollapsed, pb.pMoEOut, B, topK, lp.MoE.MoEInter, g0.hidden); err != nil {
					panic(err)
				}
				if prof.active {
					prof.markRoutedMoE()
				}
			}
			if gl0.hasShared {
				var shGateInp, shX compute.Tensor
				if gl0.hasShGateInp {
					shGateInp = gl0.shGateInp
					shX = pb.pCollapsed
				}
				if err := g0.ops.Qwen4MoeSharedGateAddBatch(pb.pMoEOut, pb.pShDown, shGateInp, shX, B, g0.hidden); err != nil {
					panic(err)
				}
				if prof.active {
					prof.markSharedMoE()
				}
			}
			if err := g0.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, B, diStride, g0.hcRank, pb.pMoEOut, g0.hcCount, g0.hidden); err != nil {
				panic(err)
			}
			if prof.active {
				prof.markMHC()
			}
		}

		if err := g0.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, g0.outHCNorm, pb.pNormed, B, g0.hcCount, g0.hidden, g0.eps, g0.gain1p); err != nil {
			panic(err)
		}
		if err := batchMatMul(g0.outHCDown, pb.pNormed, pb.pDownInj, false); err != nil {
			panic(err)
		}
		if err := g0.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, B, g0.hcRank, g0.hcRank, invHC); err != nil {
			panic(err)
		}
		if err := batchMatMul(g0.outHCUp, pb.pDown, pb.pUp, false); err != nil {
			panic(err)
		}
		if err := g0.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, B, g0.hcCount, g0.hidden); err != nil {
			panic(err)
		}
		if prof.active {
			prof.markMHC()
		}
		if err := batchMatMul(g0.lmHeadW, pb.pCollapsed, pb.pBatchLogits, false); err != nil {
			panic(err)
		}
		if prof.active {
			prof.markLMHead()
		}
	}

	switch graphAction {
	case qwen4BatchGraphActionReplay:
		if err := batchGraphOps.Qwen4MoeBatchGraphLaunch(B, curPos32, posT32, posH32, posW32); err == nil {
			qwen4BatchGraph.markReplayed(B)
			advanceBatchQSACurPos()
		} else {
			qwen4BatchGraph.markCaptureFailed(B, resetBatchGraph)
			runLayersAndHead(true)
		}
	case qwen4BatchGraphActionCapture:
		if err := batchGraphOps.Qwen4MoeBatchGraphBeginCapture(B, curPos32, posT32, posH32, posW32); err == nil {
			runLayersAndHead(false)
			if endErr := batchGraphOps.Qwen4MoeBatchGraphEndCapture(); endErr == nil {
				qwen4BatchGraph.markCaptured(B)
				advanceBatchQSACurPos()
			} else {
				qwen4BatchGraph.markCaptureFailed(B, resetBatchGraph)
				runLayersAndHead(true)
			}
		} else {
			qwen4BatchGraph.markCaptureFailed(B, resetBatchGraph)
			runLayersAndHead(true)
		}
	default:
		runLayersAndHead(true)
	}

	out := make([][]float32, B)
	greedyCount := 0
	needHost := false
	for b := 0; b < B; b++ {
		if bs.greedy != nil && b < len(bs.greedy) && bs.greedy[b] {
			greedyCount++
		} else {
			needHost = true
		}
	}
	if greedyCount > 0 {
		if hasBatchFast && batchFast != nil && greedyCount >= 2 {
			idxs, err := batchFast.Qwen4MoeArgmaxBatchF32(pb.pBatchLogits, B, vocab)
			if err != nil {
				panic(err)
			}
			for b := 0; b < B; b++ {
				if bs.greedy != nil && b < len(bs.greedy) && bs.greedy[b] {
					bs.greedyNext[b] = idxs[b]
					bs.Seqs[b].lastLogits = nil
				}
			}
		} else {
			for b := 0; b < B; b++ {
				if bs.greedy != nil && b < len(bs.greedy) && bs.greedy[b] {
					idx, err := g0.ops.Qwen4MoeArgmaxAt(pb.pBatchLogits, b*vocab, g0.dArgmaxIdx, vocab)
					if err != nil {
						panic(err)
					}
					bs.greedyNext[b] = idx
					bs.Seqs[b].lastLogits = nil
				}
			}
		}
	}
	if needHost {
		all := g0.be.Read(pb.pBatchLogits)
		for b := 0; b < B; b++ {
			if bs.greedy == nil || b >= len(bs.greedy) || !bs.greedy[b] {
				row := make([]float32, vocab)
				copy(row, all[b*vocab:(b+1)*vocab])
				out[b] = row
				bs.Seqs[b].lastLogits = row
			}
		}
	}
	if g0.hybrid == nil || !g0.hybrid.isAllVRAM() {
		promoted := g0.ops.Qwen4MoeLRUPromotePending(livePolicy.LRUPromoteBudget)
		recordQwen4ExpertLRUStep(B*int(globalQwen4ExpertLRU.mappedLayers.Load())*g0.maxTopK, promoted)
	}
	bs.lastStepSharedPanels = 1
	bs.recordStepMACs(B)
	if prof.active {
		prof.finish(B)
	}
	return out
}
