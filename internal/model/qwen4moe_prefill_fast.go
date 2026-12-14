package model

import (
	"fmt"
	"os"
	"sort"
	"sync"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	qwen4DefaultQSABudget       = 2048
	qwen4GPUPrefillFastPanelCap = 1024
	qwen4GPUPrefillMaxPanelCap  = 2048
	qwen4GDNChunkSize           = 64
)

type qwen4PLEAsyncPrep struct {
	gathered []float32
	devT     compute.Tensor
	fence    compute.Fence
	usedDev  bool
	err      error
}

func (g *qwen4MoeGPUSession) startPLEBatchPrepAsync(ids []int) <-chan qwen4PLEAsyncPrep {
	ch := make(chan qwen4PLEAsyncPrep, 1)
	go func() {
		P := len(ids)
		ple := g.params.PLE
		headDim := ple.HeadDim
		if headDim <= 0 {
			headDim = 128
		}
		allRowIDs := make([][]int64, P)
		for t, tid := range ids {
			rids, err := Qwen4MoePLEComputeRowIDs(int64(tid), g.pleState, ple)
			if err != nil {
				ch <- qwen4PLEAsyncPrep{err: err}
				return
			}
			allRowIDs[t] = rids
		}
		gathered := make([]float32, P*g.hidden)
		workers := 16
		if workers > P {
			workers = P
		}
		var wg sync.WaitGroup
		errs := make([]error, workers)
		for w := 0; w < workers; w++ {
			wid := w
			wg.Add(1)
			go func() {
				defer wg.Done()
				for t := wid; t < P; t += workers {
					dst := gathered[t*g.hidden : (t+1)*g.hidden]
					for i, rid := range allRowIDs[t] {
						row, err := ple.LookupRow(rid)
						if err != nil {
							errs[wid] = err
							return
						}
						off := i * headDim
						if off+headDim <= g.hidden {
							copy(dst[off:off+headDim], row[:headDim])
						}
					}
				}
			}()
		}
		wg.Wait()
		for _, err := range errs {
			if err != nil {
				ch <- qwen4PLEAsyncPrep{err: err}
				return
			}
		}
		if au, ok := g.be.(compute.AsyncUploader); ok && au != nil {
			hostT := compute.NewF32(g.be, []int{P, g.hidden}, gathered)
			devT, fence := au.UploadAsync(hostT, compute.F32)
			g.be.Free(hostT)
			ch <- qwen4PLEAsyncPrep{devT: devT, fence: fence, usedDev: true}
			return
		}
		ch <- qwen4PLEAsyncPrep{gathered: gathered}
	}()
	return ch
}

func (g *qwen4MoeGPUSession) stepPLEBatchFast(ids []int, pb *qwen4GPUPrefillBufs, st *qwen4FastPrefillState, fastOps compute.Qwen4MoePrefillFastOps, prepCh <-chan qwen4PLEAsyncPrep) error {
	P := len(ids)
	ple := g.params.PLE
	var pleInput compute.Tensor
	var cleanupDev compute.Tensor
	usedDevBatch := false
	if prepCh == nil && g.devPLE != nil && g.devPLE.canBatchDevice() {
		var err error
		usedDevBatch, err = g.devPLE.gatherBatchDevice(ids, g.pleState, ple, pb.pPLEGathered)
		if err != nil {
			return err
		}
		if usedDevBatch {
			pleInput = pb.pPLEGathered
		}
	}
	if !usedDevBatch {
		var res qwen4PLEAsyncPrep
		if prepCh != nil {
			res = <-prepCh
		} else {
			res = <-g.startPLEBatchPrepAsync(ids)
		}
		if res.err != nil {
			return res.err
		}
		if res.usedDev {
			if res.fence != nil {
				res.fence.Wait()
			}
			pleInput = res.devT
			cleanupDev = res.devT
		} else {
			compute.UploadConstantParam(pb.pPLEGathered, res.gathered, 0, nil)
			pleInput = pb.pPLEGathered
		}
		if cleanupDev.Numel() > 0 {
			defer g.be.Free(cleanupDev)
		}
	}
	if err := fastOps.Qwen4MoeMatMulBatchPrefill(g.pleKeyW, pleInput, pb.pPLEKey, st.pActF16, P, false); err != nil {
		return err
	}
	reuseVal := qwen4CanReusePrefillAct(g.pleKeyW.Dtype, g.pleValW.Dtype)
	if err := fastOps.Qwen4MoeMatMulBatchPrefill(g.pleValW, pleInput, pb.pPLEVal, st.pActF16, P, reuseVal); err != nil {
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

func (g *qwen4MoeGPUSession) ensureLayerPrefetch(st *qwen4FastPrefillState, fastOps compute.Qwen4MoePrefillFastOps) bool {
	if st == nil || g.hybrid == nil || os.Getenv("TRANTOR_QWEN4_LAYER_PREFETCH") == "0" {
		return false
	}
	if st.layerPrefetchTried {
		return st.layerPrefetchReady
	}
	st.layerPrefetchTried = true
	for l := range g.hybrid.vramLayers {
		sl := &g.hybrid.vramLayers[l]
		if sl.isMapped && sl.gateStride > 0 {
			if err := fastOps.Qwen4MoeLayerPrefillPrefetchInit(g.hybrid.numExperts, sl.gateStride, sl.upStride, sl.downStride); err == nil {
				st.layerPrefetchReady = true
			}
			break
		}
	}
	return st.layerPrefetchReady
}

func (g *qwen4MoeGPUSession) nextMappedVRAMLayer(after int) int {
	if g.hybrid == nil {
		return -1
	}
	for l := after + 1; l < len(g.layers); l++ {
		if g.hybrid.isVRAMLayer(l) && g.hybrid.vramLayers[l].isMapped {
			return l
		}
	}
	return -1
}

func (g *qwen4MoeGPUSession) prefillPanelFastWithPLE(
	ids []int, wantLogits bool,
	prestartedPLE <-chan qwen4PLEAsyncPrep,
	nextIDs []int, nextPLEOut *<-chan qwen4PLEAsyncPrep,
) ([]float32, error) {
	P := len(ids)
	if P == 1 {
		return g.stepToken(ids[0], wantLogits)
	}
	fastOps, hasFast := g.be.(compute.Qwen4MoePrefillFastOps)
	if !hasFast || fastOps == nil {
		return g.prefillPanel(ids, wantLogits)
	}
	for _, id := range ids {
		if id < 0 || id >= g.params.VocabSize {
			return nil, fmt.Errorf("qwen4moe gpu: token %d out of vocab [0,%d)", id, g.params.VocabSize)
		}
	}
	if qwen4GraphOwner == g {
		g.ops.Qwen4MoeGraphReset()
		qwen4GraphOwner = nil
	}
	g.graphReady = false

	positions, err := g.cursor.AdvanceText(P)
	if err != nil {
		return nil, err
	}
	pos0 := positions[0].Temporal

	maxQHeads, maxQHeadDim := 0, 0
	for l := range g.layers {
		if g.layers[l].kind == "full_attention" {
			if g.layers[l].qsaCurPos+P > g.maxPos {
				if err := g.ensureQSACapacity(g.layers[l].qsaCurPos + P); err != nil {
					return nil, err
				}
			}
			lp := &g.params.Layers[l]
			if lp.QSA != nil {
				if lp.QSA.NumHeads > maxQHeads {
					maxQHeads = lp.QSA.NumHeads
				}
				if lp.QSA.HeadDim > maxQHeadDim {
					maxQHeadDim = lp.QSA.HeadDim
				}
			}
		}
	}
	if maxQHeads > 0 && maxQHeadDim > 0 {
		if err := fastOps.Qwen4MoeQSAEnsureFlashScratch(maxQHeads, maxQHeadDim, P, g.maxPos); err != nil {
			return nil, err
		}
	}

	pb, st, err := g.ensurePrefillBufsFast(P)
	if err != nil {
		return nil, err
	}
	if bcastOps, ok := g.be.(compute.Qwen4MoePrefillBroadcastOps); ok && bcastOps != nil {
		needEmb := P * g.hidden
		if len(g.prefillArena.embedHost) < needEmb {
			g.prefillArena.embedHost = make([]float32, needEmb)
		}
		hostEmb := g.prefillArena.embedHost[:needEmb]
		for t, id := range ids {
			var emb []float32
			if g.params.EmbedLookup != nil {
				emb = g.params.EmbedLookup(id)
			} else {
				emb = g.params.Embed[id*g.hidden : (id+1)*g.hidden]
			}
			copy(hostEmb[t*g.hidden:(t+1)*g.hidden], emb)
		}
		compute.UploadConstantParam(pb.pCollapsed, hostEmb, 0, nil)
		if err := bcastOps.Qwen4MoeBroadcastStreamsBatch(pb.pCollapsed, pb.pStreams, P, g.hcCount, g.hidden); err != nil {
			return nil, err
		}
	} else {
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
	}

	useDevBatchPLE := g.devPLE != nil && g.devPLE.canBatchDevice()
	plePrepCh := prestartedPLE
	if g.hasPLE && !useDevBatchPLE && plePrepCh == nil {
		plePrepCh = g.startPLEBatchPrepAsync(ids)
	}

	useLayerPrefetch := (P >= 128 || (g.hybrid != nil && g.hybrid.numExperts <= 16) || os.Getenv("TRANTOR_QWEN4_LAYER_PREFETCH") == "1") && g.ensureLayerPrefetch(st, fastOps)
	pfBuf := 0
	pfQueuedLayer := -1
	if useLayerPrefetch {
		firstMapped := g.nextMappedVRAMLayer(-1)
		if firstMapped >= 0 {
			sl := &g.hybrid.vramLayers[firstMapped]
			if err := fastOps.Qwen4MoeLayerPrefillPrefetchBegin(pfBuf, sl.gatePtr, sl.upPtr, sl.downPtr); err == nil {
				pfQueuedLayer = firstMapped
			} else {
				useLayerPrefetch = false
			}
		}
	}

	useSparseQSA := os.Getenv("TRANTOR_QWEN4_QSA_SPARSE") == "1"
	invHC := float32(1.0 / float64(g.hcCount))
	diStride := g.hcRank + g.hcCount

	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if g.hasPLE && g.pleLayerIdx == l {
			if err := g.stepPLEBatchFast(ids, pb, st, fastOps, plePrepCh); err != nil {
				return nil, err
			}
			if !useDevBatchPLE && nextPLEOut != nil && len(nextIDs) > 1 {
				*nextPLEOut = g.startPLEBatchPrepAsync(nextIDs)
			}
		}

		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcAttnNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, err
		}
		if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.hcAttnDownInj, pb.pNormed, pb.pDownInj, st.pActF16, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, err
		}
		if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.hcAttnUp, pb.pDown, pb.pUp, st.pActF16, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, err
		}

		if gl.kind == "linear_attention" {
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.gdnQKVGate, pb.pCollapsed, pb.pGDNQKVZ, st.pActF16, P, false); err != nil {
				return nil, err
			}
			reuseBA := qwen4CanReusePrefillAct(gl.gdnQKVGate.Dtype, gl.gdnBA.Dtype)
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.gdnBA, pb.pCollapsed, pb.pGDNBA, st.pActF16, P, reuseBA); err != nil {
				return nil, err
			}
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if err := fastOps.Qwen4MoeGDNPrefillChunked(pb.pGDNQKVZ, pb.pGDNBA, gl.gdnConvW, gl.gdnALog, gl.gdnDtBias, gl.gdnNormW,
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
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.gdnOutProj, pb.pGDNCore, pb.pAttnOut, st.pActF16, P, false); err != nil {
				return nil, err
			}
		} else {
			if gl.qsaCurPos+P > g.maxPos {
				return nil, fmt.Errorf("qwen4moe gpu: QSA pos %d+%d exceeds maxPos %d", gl.qsaCurPos, P, g.maxPos)
			}
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.qsaQ, pb.pCollapsed, pb.pQRaw, st.pActF16, P, false); err != nil {
				return nil, err
			}
			reuseK := qwen4CanReusePrefillAct(gl.qsaQ.Dtype, gl.qsaK.Dtype)
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.qsaK, pb.pCollapsed, pb.pKIn, st.pActF16, P, reuseK); err != nil {
				return nil, err
			}
			reuseV := qwen4CanReusePrefillAct(gl.qsaK.Dtype, gl.qsaV.Dtype) || qwen4CanReusePrefillAct(gl.qsaQ.Dtype, gl.qsaV.Dtype)
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.qsaV, pb.pCollapsed, pb.pVIn, st.pActF16, P, reuseV); err != nil {
				return nil, err
			}
			ropeCfg := lp.QSA.MRoPE
			if ropeCfg.HeadDim <= 0 {
				ropeCfg = DefaultQwen4MoeMRoPEConfig()
				ropeCfg.HeadDim = lp.QSA.HeadDim
			}
			ranSparse := false
			if useSparseQSA {
				if idx := g.ensureIndexerLayer(st, l); idx != nil && idx.enabled {
					if idx.capBatchP < P {
						idx.dIdxKBatch = g.allocZero([]int{P * idx.idxHDim}, "qwen4-idx-kbatch")
						idx.dIdxQBatch = g.allocZero([]int{P * idx.idxNHeads * idx.idxHDim}, "qwen4-idx-qbatch")
						if idx.hasFusedQK {
							idx.dIdxQKBatch = g.allocZero([]int{P * (idx.idxNHeads + 1) * idx.idxHDim}, "qwen4-idx-qkbatch")
						}
						idx.capBatchP = P
					}
					if idx.hasFusedQK {
						if err := fastOps.Qwen4MoeMatMulBatchPrefill(idx.qkW, pb.pCollapsed, idx.dIdxQKBatch, st.pActF16, P, false); err != nil {
							return nil, err
						}
						if err := fastOps.Qwen4MoeQSAIndexerSplitQK(idx.dIdxQKBatch, idx.dIdxQBatch, idx.dIdxKBatch, P, idx.idxNHeads*idx.idxHDim, idx.idxHDim); err != nil {
							return nil, err
						}
					} else {
						if err := fastOps.Qwen4MoeMatMulBatchPrefill(idx.qW, pb.pCollapsed, idx.dIdxQBatch, st.pActF16, P, false); err != nil {
							return nil, err
						}
						if err := fastOps.Qwen4MoeMatMulBatchPrefill(idx.kW, pb.pCollapsed, idx.dIdxKBatch, st.pActF16, P, false); err != nil {
							return nil, err
						}
					}
					idxRope := lp.QSA.Indexer.MRoPE
					if idxRope.HeadDim <= 0 {
						idxRope = DefaultQwen4MoeMRoPEConfig()
						idxRope.HeadDim = idx.idxHDim
					}
					if err := fastOps.Qwen4MoeQSAIndexerPrefill(idx.dIdxKBatch, idx.kNormW, idx.rawIdxKCache, idx.poolKCache,
						P, gl.qsaCurPos, idx.ratio, idx.idxHDim, idxRope.RotaryDim(), idxRope.RopeTheta, g.eps, g.gain1p); err != nil {
						return nil, err
					}
					if err := fastOps.Qwen4MoeQSAPrefillSparseMMAF32(
						pb.pQRaw, pb.pKIn, pb.pVIn, gl.qsaQNorm, gl.qsaKNorm,
						st.pQBufBatch, st.pGateBufBatch, gl.qsaKCache, gl.qsaVCache, pb.pQSACore,
						idx.dIdxQBatch, idx.qNormW, idx.poolKCache,
						P, lp.QSA.NumHeads, lp.QSA.NumKVHeads, lp.QSA.HeadDim, ropeCfg.RotaryDim(), ropeCfg.RopeTheta,
						pos0, gl.qsaCurPos, g.maxPos, g.eps, g.gain1p, lp.QSA.OutputGateSigmoid,
						idx.idxNHeads, idx.idxHDim, idxRope.RotaryDim(), idxRope.RopeTheta, idx.ratio, idx.budget); err != nil {
						return nil, err
					}
					ranSparse = true
				}
			}
			if !ranSparse {
				if err := fastOps.Qwen4MoeQSAPrefillFlashF32(
					pb.pQRaw, pb.pKIn, pb.pVIn, gl.qsaQNorm, gl.qsaKNorm,
					st.pQBufBatch, st.pGateBufBatch, gl.qsaKCache, gl.qsaVCache, pb.pQSACore,
					P, lp.QSA.NumHeads, lp.QSA.NumKVHeads, lp.QSA.HeadDim, ropeCfg.RotaryDim(), ropeCfg.RopeTheta,
					pos0, gl.qsaCurPos, g.maxPos, g.eps, g.gain1p, lp.QSA.OutputGateSigmoid); err != nil {
					return nil, err
				}
			}
			gl.qsaCurPos += P
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.qsaO, pb.pQSACore, pb.pAttnOut, st.pActF16, P, false); err != nil {
				return nil, err
			}
		}

		if err := g.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, P, diStride, g.hcRank, pb.pAttnOut, g.hcCount, g.hidden); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcFFNNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, err
		}
		if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.hcFFNDownInj, pb.pNormed, pb.pDownInj, st.pActF16, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, err
		}
		if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.hcFFNUp, pb.pDown, pb.pUp, st.pActF16, P, false); err != nil {
			return nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, err
		}

		if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.moeGate, pb.pCollapsed, pb.pGateLogits, st.pActF16, P, false); err != nil {
			return nil, err
		}

		runSharedBatch := func() error {
			if !gl.hasShared {
				return nil
			}
			reuseShG := qwen4CanReusePrefillAct(gl.moeGate.Dtype, gl.shGate.Dtype)
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.shGate, pb.pCollapsed, pb.pShGate, st.pActF16, P, reuseShG); err != nil {
				return err
			}
			reuseShU := qwen4CanReusePrefillAct(gl.shGate.Dtype, gl.shUp.Dtype) || qwen4CanReusePrefillAct(gl.moeGate.Dtype, gl.shUp.Dtype)
			if err := fastOps.Qwen4MoeMatMulBatchPrefill(gl.shUp, pb.pCollapsed, pb.pShUp, st.pActF16, P, reuseShU); err != nil {
				return err
			}
			if err := g.ops.Qwen4MoeSwiGLUInto(pb.pShGate, pb.pShUp, pb.pShMid, P*lp.MoE.SharedInter); err != nil {
				return err
			}
			return fastOps.Qwen4MoeMatMulBatchPrefill(gl.shDown, pb.pShMid, pb.pShDown, st.pActF16, P, false)
		}

		if g.hybrid != nil && g.hybrid.isVRAMLayer(l) {
			sl := &g.hybrid.vramLayers[l]
			if sl.isMapped && !useLayerPrefetch && P < 64 && lp.MoE.NumExperts > 16 {
				nExp := lp.MoE.NumExperts
				topK := lp.MoE.TopK
				rtIDs := make([]int32, P*topK)
				rtW := make([]float32, P*topK)
				if err := g.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, rtIDs, rtW, P, nExp, topK, lp.MoE.NormTopKProb); err != nil {
					return nil, err
				}
				byExpert := make(map[int][]qwen4ExpertAssign, P*topK)
				for t := 0; t < P; t++ {
					base := t * topK
					for i := 0; i < topK; i++ {
						eid := int(rtIDs[base+i])
						byExpert[eid] = append(byExpert[eid], qwen4ExpertAssign{tok: t, w: rtW[base+i]})
					}
				}
				eids := make([]int, 0, len(byExpert))
				for eid := range byExpert {
					eids = append(eids, eid)
				}
				sort.Ints(eids)
				eid32 := make([]int32, len(eids))
				for i, eid := range eids {
					eid32[i] = int32(eid)
				}
				staged := g.ops.Qwen4MoePrefillStageBegin(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride, eid32)
				if err := runSharedBatch(); err != nil {
					return nil, err
				}
				if staged {
					if err := g.ops.Qwen4MoePrefillStageWait(); err != nil {
						return nil, err
					}
				}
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
			} else {
				if err := runSharedBatch(); err != nil {
					return nil, err
				}
				gPtr, uPtr, dPtr := sl.gatePtr, sl.upPtr, sl.downPtr
				usedPrefetchBuf := -1
				if useLayerPrefetch && sl.isMapped && pfQueuedLayer == l {
					curBuf := pfBuf
					if err := fastOps.Qwen4MoeLayerPrefillPrefetchWait(curBuf); err != nil {
						return nil, err
					}
					var err error
					gPtr, uPtr, dPtr, err = fastOps.Qwen4MoeLayerPrefillPrefetchSlabs(curBuf)
					if err != nil {
						return nil, err
					}
					usedPrefetchBuf = curBuf
					nextBuf := 1 - curBuf
					nextMapped := g.nextMappedVRAMLayer(l)
					if nextMapped >= 0 {
						nsl := &g.hybrid.vramLayers[nextMapped]
						if err := fastOps.Qwen4MoeLayerPrefillPrefetchBegin(nextBuf, nsl.gatePtr, nsl.upPtr, nsl.downPtr); err == nil {
							pfBuf = nextBuf
							pfQueuedLayer = nextMapped
						} else {
							pfQueuedLayer = -1
						}
					} else {
						pfQueuedLayer = -1
					}
				}
				if err := fastOps.Qwen4MoeMoEQ4KSlabPrefillGrouped(
					gPtr, uPtr, dPtr, sl.gateStride, sl.upStride, sl.downStride,
					pb.pGateLogits, pb.pCollapsed, pb.pMoEOut,
					P, lp.MoE.NumExperts, lp.MoE.TopK, lp.MoE.NormTopKProb, lp.MoE.MoEInter, g.hidden); err != nil {
					return nil, err
				}
				if usedPrefetchBuf >= 0 {
					if err := fastOps.Qwen4MoeLayerPrefillPrefetchMarkDone(usedPrefetchBuf); err != nil {
						return nil, err
					}
				}
			}
		} else {
			nExp := lp.MoE.NumExperts
			topK := lp.MoE.TopK
			byExpert := make(map[int][]qwen4ExpertAssign, nExp)
			if nExp <= 512 {
				rtIDs := make([]int32, P*topK)
				rtW := make([]float32, P*topK)
				if err := g.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, rtIDs, rtW, P, nExp, topK, lp.MoE.NormTopKProb); err != nil {
					return nil, err
				}
				for t := 0; t < P; t++ {
					base := t * topK
					for i := 0; i < topK; i++ {
						eid := int(rtIDs[base+i])
						byExpert[eid] = append(byExpert[eid], qwen4ExpertAssign{tok: t, w: rtW[base+i]})
					}
				}
			} else {
				allLogits := g.be.Read(pb.pGateLogits)
				for t := 0; t < P; t++ {
					route := qwen4RouteFromLogits(allLogits[t*nExp:(t+1)*nExp], nExp, topK, lp.MoE.NormTopKProb)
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

func (g *qwen4MoeGPUSession) warmPrefillArena() {
	if g == nil || os.Getenv("TRANTOR_QWEN4_PREFILL_FAST") == "0" || os.Getenv("TRANTOR_QWEN4_PREALLOC_ARENA") == "0" {
		return
	}
	fastOps, ok := g.be.(compute.Qwen4MoePrefillFastOps)
	if !ok || fastOps == nil {
		return
	}
	capP := resolveQwen4FastPanelCap(g.be, qwen4GPUPrefillFastPanelCap)
	if g.maxPos > 0 && capP > g.maxPos {
		capP = g.maxPos
	}
	if _, _, err := g.ensurePrefillBufsFast(capP); err != nil {
		return
	}
	maxQHeads, maxQHeadDim := 0, 0
	if g.params != nil {
		for l := range g.params.Layers {
			lp := &g.params.Layers[l]
			if lp.Kind == "full_attention" && lp.QSA != nil {
				if lp.QSA.NumHeads > maxQHeads {
					maxQHeads = lp.QSA.NumHeads
				}
				if lp.QSA.HeadDim > maxQHeadDim {
					maxQHeadDim = lp.QSA.HeadDim
				}
			}
		}
	}
	if maxQHeads > 0 && maxQHeadDim > 0 {
		_ = fastOps.Qwen4MoeQSAEnsureFlashScratch(maxQHeads, maxQHeadDim, capP, g.maxPos)
	}
}

func (g *qwen4MoeGPUSession) prefillFast(ids []int) ([]float32, error) {
	return g.prefillFastWithLogits(ids, true)
}

func (g *qwen4MoeGPUSession) prefillFastWithLogits(ids []int, wantFinalLogits bool) ([]float32, error) {
	if len(ids) == 0 {
		return nil, fmt.Errorf("qwen4moe gpu: empty prefill")
	}
	maxCurQSA := 0
	for l := range g.layers {
		if g.layers[l].kind == "full_attention" && g.layers[l].qsaCurPos > maxCurQSA {
			maxCurQSA = g.layers[l].qsaCurPos
		}
	}
	if maxCurQSA+len(ids) > g.maxPos {
		if err := g.ensureQSACapacity(maxCurQSA + len(ids)); err != nil {
			return nil, err
		}
	}
	panelCap := resolveQwen4FastPanelCap(g.be, len(ids))
	var logits []float32
	var curPLE <-chan qwen4PLEAsyncPrep
	for off := 0; off < len(ids); off += panelCap {
		end := off + panelCap
		if end > len(ids) {
			end = len(ids)
		}
		var nextIDs []int
		if end < len(ids) {
			nextEnd := end + panelCap
			if nextEnd > len(ids) {
				nextEnd = len(ids)
			}
			nextIDs = ids[end:nextEnd]
		}
		var nextPLE <-chan qwen4PLEAsyncPrep
		var err error
		logits, err = g.prefillPanelFastWithPLE(ids[off:end], wantFinalLogits && end == len(ids), curPLE, nextIDs, &nextPLE)
		if err != nil {
			return nil, err
		}
		curPLE = nextPLE
	}
	return logits, nil
}
