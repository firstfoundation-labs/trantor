package model

import (
	"fmt"
	"os"
	"runtime"
	"sync"

	"firstfoundation.si/trantor/internal/compute"
)

func (g *qwen4MoeGPUSession) projectLMHeadHost(hidden []float32) []float32 {
	if g == nil || g.params == nil || len(hidden) < g.hidden || g.lmHeadW.Buf() == nil {
		return nil
	}
	compute.UploadConstantParam(g.dCollapsed, hidden[:g.hidden], 0, nil)
	if err := g.decodeMatMul(g.lmHeadW, g.dCollapsed, g.dLogits, false); err != nil {
		return nil
	}
	raw := g.be.Read(g.dLogits)
	if len(raw) < g.params.VocabSize {
		return nil
	}
	out := make([]float32, g.params.VocabSize)
	copy(out, raw[:g.params.VocabSize])
	return out
}

func (g *qwen4MoeGPUSession) gatherPLERowsParallel(tokenID int) error {
	ple := g.params.PLE
	rowIDs, err := Qwen4MoePLEComputeRowIDs(int64(tokenID), g.pleState, ple)
	if err != nil {
		return err
	}
	headDim := ple.HeadDim
	if headDim <= 0 {
		headDim = 128
	}
	clear(g.pleBuf)
	if len(rowIDs) >= 8 {
		const workers = 4
		var wg sync.WaitGroup
		var firstErr error
		var errOnce sync.Once
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			wid := w
			go func() {
				defer wg.Done()
				for i := wid; i < len(rowIDs); i += workers {
					row, rerr := ple.LookupRow(rowIDs[i])
					if rerr != nil {
						errOnce.Do(func() { firstErr = rerr })
						return
					}
					off := i * headDim
					if off+headDim <= g.hidden {
						copy(g.pleBuf[off:off+headDim], row[:headDim])
					}
				}
			}()
		}
		wg.Wait()
		return firstErr
	}
	for i, rid := range rowIDs {
		row, rerr := ple.LookupRow(rid)
		if rerr != nil {
			return rerr
		}
		off := i * headDim
		if off+headDim <= g.hidden {
			copy(g.pleBuf[off:off+headDim], row[:headDim])
		}
	}
	return nil
}

func (g *qwen4MoeGPUSession) stepPLEFromGathered() error {
	compute.UploadConstantParam(g.dPLEGathered, g.pleBuf, 0, nil)
	return g.stepPLEDeviceOnly()
}

func qwen4IsKQuant(dt compute.Dtype) bool {
	return dt == compute.Q4_K || dt == compute.Q5_K || dt == compute.Q6_K
}

func qwen4SameQuantScratch(a, b compute.Dtype) bool {
	if a == compute.Q8_0 && b == compute.Q8_0 {
		return true
	}
	return qwen4IsKQuant(a) && qwen4IsKQuant(b)
}

func (g *qwen4MoeGPUSession) decodeMatMul(w, x, y compute.Tensor, reuseQ8 bool) error {
	if g.fastOps != nil {
		return g.fastOps.Qwen4MoeDecodeMatMulFast(w, x, y, g.dQ8Scratch, reuseQ8)
	}
	return g.ops.Qwen4MoeMatMulInto(w, x, y, g.dQ8Scratch, 1, reuseQ8 && w.Dtype == compute.Q8_0)
}

func (g *qwen4MoeGPUSession) stepPLEDeviceOnly() error {
	ple := g.params.PLE
	if err := g.decodeMatMul(g.pleKeyW, g.dPLEGathered, g.dPLEKey, false); err != nil {
		return err
	}
	reuseVal := qwen4SameQuantScratch(g.pleKeyW.Dtype, g.pleValW.Dtype)
	if err := g.decodeMatMul(g.pleValW, g.dPLEGathered, g.dPLEVal, reuseVal); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoeGroupedRMSNorm(g.dPLEKey, g.pleNormKeyW, g.dPLEKeyNorm, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoeGroupedRMSNorm(g.dStreams, g.pleNormQryW, g.dPLEQNorm, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoePLEGate(g.dPLEKeyNorm, g.dPLEQNorm, g.dPLEVal, g.dPLEGV, g.hcCount, g.hidden); err != nil {
		return err
	}
	if err := g.ops.Qwen4MoeGroupedRMSNorm(g.dPLEGV, g.pleNormConvW, g.dPLEConvIn, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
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
	if err := g.ops.Qwen4MoePLEDilatedConvAdd(g.dStreams, g.dPLEGV, g.dPLEConvIn, g.pleConvW, g.dPLERing, g.hcDim, convK, dil, g.pleRingLen); err != nil {
		return err
	}
	g.pleRingLen++
	return nil
}

func (g *qwen4MoeGPUSession) stepPLE(tokenID int) error {
	if g.devPLE != nil {
		if err := g.devPLE.gatherTokenDevice(int64(tokenID), g.pleState, g.dPLEGathered); err != nil {
			return err
		}
		return g.stepPLEDeviceOnly()
	}
	if err := g.gatherPLERowsParallel(tokenID); err != nil {
		return err
	}
	return g.stepPLEFromGathered()
}

func (g *qwen4MoeGPUSession) emitLogitsDevice() error {
	return g.emitLogitsDevicePreNormed(false, false)
}

func (g *qwen4MoeGPUSession) emitLogitsDevicePreNormed(preNormed, preNormedQ8 bool) error {
	invHC := float32(1.0 / float64(g.hcCount))
	if !preNormed {
		if g.outHCDown.Dtype == compute.Q8_0 {
			if err := g.ops.Qwen4MoeGroupedRMSNormQ8(g.dStreams, g.outHCNorm, g.dNormed, g.dQ8Scratch, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
				return err
			}
			preNormedQ8 = true
		} else {
			if err := g.ops.Qwen4MoeGroupedRMSNorm(g.dStreams, g.outHCNorm, g.dNormed, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
				return err
			}
		}
	}
	if err := g.decodeMatMul(g.outHCDown, g.dNormed, g.dDownInj, preNormedQ8 && g.outHCDown.Dtype == compute.Q8_0); err != nil {
		return err
	}
	fused := false
	lmQ8 := false
	if g.fastOps != nil {
		var err error
		if g.lmHeadW.Dtype == compute.Q8_0 && g.outHCUp.Dtype == compute.Q8_0 {
			if q8Ops, ok := g.be.(compute.Qwen4MoeDecodeFastQ8Ops); ok && q8Ops != nil {
				fused, err = q8Ops.Qwen4MoeMHCSiLUUpCollapseQ8(g.dDownInj, g.outHCUp, g.dNormed, g.dCollapsed, g.dQ8Scratch, g.hcCount, g.hidden, g.hcRank)
				if err != nil {
					return err
				}
				lmQ8 = fused
			}
		}
		if !fused {
			fused, err = g.fastOps.Qwen4MoeMHCSiLUUpCollapse(g.dDownInj, g.outHCUp, g.dNormed, g.dCollapsed, g.hcCount, g.hidden, g.hcRank)
			if err != nil {
				return err
			}
		}
	}
	if !fused {
		if err := g.ops.Qwen4MoeSiLUScaleSlice(g.dDownInj, g.dDown, g.hcRank, invHC); err != nil {
			return err
		}
		if err := g.decodeMatMul(g.outHCUp, g.dDown, g.dUp, false); err != nil {
			return err
		}
		if g.lmHeadW.Dtype == compute.Q8_0 {
			if err := g.ops.Qwen4MoeMHCCollapseQ8(g.dNormed, g.dUp, g.dCollapsed, g.dQ8Scratch, g.hcCount, g.hidden); err != nil {
				return err
			}
			lmQ8 = true
		} else if err := g.ops.Qwen4MoeMHCCollapse(g.dNormed, g.dUp, g.dCollapsed, g.hcCount, g.hidden); err != nil {
			return err
		}
	}
	return g.decodeMatMul(g.lmHeadW, g.dCollapsed, g.dLogits, lmQ8 && g.lmHeadW.Dtype == compute.Q8_0)
}

func (g *qwen4MoeGPUSession) emitLogitsFromDStreams() ([]float32, error) {
	return g.emitLogitsFromDStreamsPreNormed(false, false)
}

func (g *qwen4MoeGPUSession) emitLogitsFromDStreamsPreNormed(preNormed, preNormedQ8 bool) ([]float32, error) {
	g.greedyRetained = false
	if err := g.emitLogitsDevicePreNormed(preNormed, preNormedQ8); err != nil {
		return nil, err
	}
	return g.be.Read(g.dLogits), nil
}

func (g *qwen4MoeGPUSession) emitArgmaxFromDStreamsPreNormed(preNormed, preNormedQ8 bool) (int, error) {
	if err := g.emitLogitsDevicePreNormed(preNormed, preNormedQ8); err != nil {
		return 0, err
	}
	idx, err := g.ops.Qwen4MoeArgmaxF32(g.dLogits, g.dArgmaxIdx, g.params.VocabSize)
	if err != nil {
		return 0, err
	}
	if g.hybrid == nil || !g.hybrid.isAllVRAM() {
		promoted := g.ops.Qwen4MoeLRUPromotePending(LiveQwen4Policy().LRUPromoteBudget)
		recordQwen4ExpertLRUStep(int(globalQwen4ExpertLRU.mappedLayers.Load())*g.maxTopK, promoted)
	}
	g.greedyRetained = true
	return idx, nil
}

func (g *qwen4MoeGPUSession) emitArgmaxFromDStreams() (int, error) {
	return g.emitArgmaxFromDStreamsPreNormed(false, false)
}

func (g *qwen4MoeGPUSession) graphCaptureSafe(greedy, wantLogits bool) (bool, int, error) {
	canGraph := greedy && wantLogits && !g.graphDisabled && g.hybrid != nil &&
		g.graphStart == 0 && g.graphEnd == len(g.layers) && g.graphHasHead &&
		os.Getenv("TRANTOR_QWEN4_CUDA_GRAPH") != "0"
	curQSA := -1
	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if gl.kind != "linear_attention" && gl.qsaCurPos >= g.maxPos {
			if err := g.ensureQSACapacityKV(gl.qsaCurPos + 1); err != nil {
				return false, 0, err
			}
			canGraph = false
		}
		if !canGraph {
			continue
		}
		if !g.hybrid.isVRAMLayer(l) {
			canGraph = false
			continue
		}
		if gl.kind == "linear_attention" {
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if convK > 1 && gl.gdnRingLen != convK-1 {
				canGraph = false
			}
		} else {
			if curQSA < 0 {
				curQSA = gl.qsaCurPos
			} else if gl.qsaCurPos != curQSA {
				canGraph = false
			}
		}
	}
	if curQSA < 0 {
		curQSA = 0
	}
	return canGraph, curQSA, nil
}

func (g *qwen4MoeGPUSession) stepToken(tokenID int, wantLogits bool) ([]float32, error) {
	logits, _, err := g.stepTokenMode(tokenID, wantLogits, false)
	return logits, err
}

func (g *qwen4MoeGPUSession) stepTokenGreedy(tokenID int) (int, error) {
	_, next, err := g.stepTokenMode(tokenID, true, true)
	return next, err
}

func (g *qwen4MoeGPUSession) stepTokenMode(tokenID int, wantLogits bool, greedy bool) ([]float32, int, error) {
	if tokenID < 0 || tokenID >= g.params.VocabSize {
		return nil, 0, fmt.Errorf("qwen4moe gpu: token %d out of vocab [0,%d)", tokenID, g.params.VocabSize)
	}
	pos, err := g.cursor.DecodeStep()
	if err != nil {
		return nil, 0, err
	}
	var emb []float32
	if g.params.EmbedLookup != nil {
		emb = g.params.EmbedLookup(tokenID)
	} else {
		emb = g.params.Embed[tokenID*g.hidden : (tokenID+1)*g.hidden]
	}
	for c := 0; c < g.hcCount; c++ {
		copy(g.embedBuf[c*g.hidden:(c+1)*g.hidden], emb)
	}
	compute.UploadConstantParam(g.dStreams, g.embedBuf, 0, nil)
	canGraph, curQSA, err := g.graphCaptureSafe(greedy, wantLogits)
	if err != nil {
		return nil, 0, err
	}
	curPLE := g.pleRingLen

	pleOverlapped := false
	var pleErrCh chan error
	if g.hasPLE {
		if g.devPLE != nil {
			if err := g.devPLE.gatherTokenDevice(int64(tokenID), g.pleState, g.dPLEGathered); err != nil {
				return nil, 0, err
			}
		} else if !canGraph && g.pleLayerIdx > 0 {
			pleOverlapped = true
			pleErrCh = make(chan error, 1)
			go func() {
				pleErrCh <- g.gatherPLERowsParallel(tokenID)
			}()
		} else {
			if err := g.gatherPLERowsParallel(tokenID); err != nil {
				return nil, 0, err
			}
			compute.UploadConstantParam(g.dPLEGathered, g.pleBuf, 0, nil)
		}
	}

	if canGraph {
		curGraphGen := compute.CUDAHotReloadGraphGeneration()
		curPolicyGen := LiveQwen4PolicyGeneration()
		qwen4GraphMu.Lock()
		if g.graphReady && (g.graphGen != curGraphGen || g.policyGen != curPolicyGen) {
			g.graphReady = false
			if qwen4GraphOwner == g {
				g.ops.Qwen4MoeGraphReset()
				qwen4GraphOwner = nil
			}
		}
		ready := g.graphReady && qwen4GraphOwner == g
		if ready {
			next, rerr := g.ops.Qwen4MoeGraphReplay(curQSA, pos.Temporal, pos.Height, pos.Width, curPLE, g.dArgmaxIdx)
			if rerr == nil {
				qwen4GraphMu.Unlock()
				for l := range g.layers {
					if g.layers[l].kind != "linear_attention" {
						g.layers[l].qsaCurPos++
					}
				}
				if g.hasPLE {
					g.pleRingLen++
				}
				if g.hybrid == nil || !g.hybrid.isAllVRAM() {
					promoted := g.ops.Qwen4MoeLRUPromotePending(LiveQwen4Policy().LRUPromoteBudget)
					recordQwen4ExpertLRUStep(int(globalQwen4ExpertLRU.mappedLayers.Load())*g.maxTopK, promoted)
				}
				g.greedyRetained = true
				return nil, next, nil
			}
			g.graphReady = false
			g.graphDisabled = true
			if qwen4GraphOwner == g {
				qwen4GraphOwner = nil
			}
		}
		qwen4GraphMu.Unlock()
	}

	capturing := false
	var captureGraphGen, capturePolicyGen uint64
	if canGraph && g.graphEagerWarm {
		qwen4GraphMu.Lock()
		if !g.graphReady || qwen4GraphOwner != g {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			if qwen4GraphOwner != nil && qwen4GraphOwner != g {
				qwen4GraphOwner.graphReady = false
				g.ops.Qwen4MoeGraphReset()
				qwen4GraphOwner = nil
			}
			captureGraphGen = compute.CUDAHotReloadGraphGeneration()
			capturePolicyGen = LiveQwen4PolicyGeneration()
			if cerr := g.ops.Qwen4MoeGraphBeginCapture(); cerr == nil {
				capturing = true
			} else {
				g.graphDisabled = true
			}
		}
		qwen4GraphMu.Unlock()
	}

	abortCapture := func() {
		if pleOverlapped && pleErrCh != nil {
			<-pleErrCh
			pleOverlapped = false
		}
		if capturing {
			qwen4GraphMu.Lock()
			g.ops.Qwen4MoeGraphReset()
			g.graphReady = false
			if qwen4GraphOwner == g {
				qwen4GraphOwner = nil
			}
			qwen4GraphMu.Unlock()
		}
	}

	invHC := float32(1.0 / float64(g.hcCount))
	preNormed := false
	preNormedQ8 := false
	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if g.hasPLE && g.pleLayerIdx == l {
			if pleOverlapped && pleErrCh != nil {
				pleErr := <-pleErrCh
				pleOverlapped = false
				if pleErr != nil {
					abortCapture()
					return nil, 0, pleErr
				}
				compute.UploadConstantParam(g.dPLEGathered, g.pleBuf, 0, nil)
			}
			if err := g.stepPLEDeviceOnly(); err != nil {
				abortCapture()
				return nil, 0, err
			}
			preNormed = false
			preNormedQ8 = false
		}

		if !preNormed {
			if gl.hcAttnDownInj.Dtype == compute.Q8_0 {
				if err := g.ops.Qwen4MoeGroupedRMSNormQ8(g.dStreams, gl.hcAttnNorm, g.dNormed, g.dQ8Scratch, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
					abortCapture()
					return nil, 0, err
				}
				preNormedQ8 = true
			} else {
				if err := g.ops.Qwen4MoeGroupedRMSNorm(g.dStreams, gl.hcAttnNorm, g.dNormed, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
					abortCapture()
					return nil, 0, err
				}
				preNormedQ8 = false
			}
		}
		if err := g.decodeMatMul(gl.hcAttnDownInj, g.dNormed, g.dDownInj, preNormedQ8 && gl.hcAttnDownInj.Dtype == compute.Q8_0); err != nil {
			abortCapture()
			return nil, 0, err
		}
		fusedAttn := false
		collapsedQ8 := false
		wantColQ8 := (gl.kind == "linear_attention" && gl.gdnQKVGate.Dtype == compute.Q8_0) ||
			(gl.kind != "linear_attention" && gl.qsaQ.Dtype == compute.Q8_0)
		if g.fastOps != nil {
			var ferr error
			if wantColQ8 && gl.hcAttnUp.Dtype == compute.Q8_0 {
				if q8Ops, ok := g.be.(compute.Qwen4MoeDecodeFastQ8Ops); ok && q8Ops != nil {
					fusedAttn, ferr = q8Ops.Qwen4MoeMHCSiLUUpCollapseQ8(g.dDownInj, gl.hcAttnUp, g.dNormed, g.dCollapsed, g.dQ8Scratch, g.hcCount, g.hidden, g.hcRank)
					if ferr != nil {
						abortCapture()
						return nil, 0, ferr
					}
					collapsedQ8 = fusedAttn
				}
			}
			if !fusedAttn {
				fusedAttn, ferr = g.fastOps.Qwen4MoeMHCSiLUUpCollapse(g.dDownInj, gl.hcAttnUp, g.dNormed, g.dCollapsed, g.hcCount, g.hidden, g.hcRank)
				if ferr != nil {
					abortCapture()
					return nil, 0, ferr
				}
			}
		}
		if !fusedAttn {
			if gl.hcAttnUp.Dtype == compute.Q8_0 {
				if err := g.ops.Qwen4MoeSiLUScaleSliceQ8(g.dDownInj, g.dDown, g.dQ8Scratch, g.hcRank, invHC); err != nil {
					abortCapture()
					return nil, 0, err
				}
			} else {
				if err := g.ops.Qwen4MoeSiLUScaleSlice(g.dDownInj, g.dDown, g.hcRank, invHC); err != nil {
					abortCapture()
					return nil, 0, err
				}
			}
			if err := g.decodeMatMul(gl.hcAttnUp, g.dDown, g.dUp, gl.hcAttnUp.Dtype == compute.Q8_0); err != nil {
				abortCapture()
				return nil, 0, err
			}
			if wantColQ8 {
				if err := g.ops.Qwen4MoeMHCCollapseQ8(g.dNormed, g.dUp, g.dCollapsed, g.dQ8Scratch, g.hcCount, g.hidden); err != nil {
					abortCapture()
					return nil, 0, err
				}
				collapsedQ8 = true
			} else {
				if err := g.ops.Qwen4MoeMHCCollapse(g.dNormed, g.dUp, g.dCollapsed, g.hcCount, g.hidden); err != nil {
					abortCapture()
					return nil, 0, err
				}
			}
		}

		if gl.kind == "linear_attention" {
			if err := g.decodeMatMul(gl.gdnQKVGate, g.dCollapsed, g.dGDNQKVZ, collapsedQ8 && gl.gdnQKVGate.Dtype == compute.Q8_0); err != nil {
				abortCapture()
				return nil, 0, err
			}
			reuseBA := qwen4SameQuantScratch(gl.gdnQKVGate.Dtype, gl.gdnBA.Dtype)
			if err := g.decodeMatMul(gl.gdnBA, g.dCollapsed, g.dGDNBA, reuseBA); err != nil {
				abortCapture()
				return nil, 0, err
			}
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if g.fastOps != nil {
				if err := g.fastOps.Qwen4MoeGDNStepFast(g.dGDNQKVZ, g.dGDNBA, gl.gdnConvW, gl.gdnALog, gl.gdnDtBias, gl.gdnNormW,
					gl.gdnConv, g.dGDNConv, gl.gdnRec, g.dGDNCore,
					lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, gl.gdnRingLen, g.eps, lp.GDN.TiledVHeads); err != nil {
					abortCapture()
					return nil, 0, err
				}
			} else if err := g.ops.Qwen4MoeGDNStep(g.dGDNQKVZ, g.dGDNBA, gl.gdnConvW, gl.gdnALog, gl.gdnDtBias, gl.gdnNormW,
				gl.gdnConv, g.dGDNConv, gl.gdnRec, g.dGDNCore,
				lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, gl.gdnRingLen, g.eps, lp.GDN.TiledVHeads); err != nil {
				abortCapture()
				return nil, 0, err
			}
			if convK > 1 && gl.gdnRingLen < convK-1 {
				gl.gdnRingLen++
			}
			if err := g.decodeMatMul(gl.gdnOutProj, g.dGDNCore, g.dAttnOut, false); err != nil {
				abortCapture()
				return nil, 0, err
			}
		} else {
			if gl.qsaCurPos >= g.maxPos {
				if capturing {
					abortCapture()
					return nil, 0, fmt.Errorf("qwen4moe gpu: QSA pos %d exceeds maxPos %d", gl.qsaCurPos, g.maxPos)
				}
				if err := g.ensureQSACapacityKV(gl.qsaCurPos + 1); err != nil {
					return nil, 0, err
				}
			}
			if err := g.decodeMatMul(gl.qsaQ, g.dCollapsed, g.dQRaw, collapsedQ8 && gl.qsaQ.Dtype == compute.Q8_0); err != nil {
				abortCapture()
				return nil, 0, err
			}
			reuseK := qwen4SameQuantScratch(gl.qsaQ.Dtype, gl.qsaK.Dtype)
			if err := g.decodeMatMul(gl.qsaK, g.dCollapsed, g.dKIn, reuseK); err != nil {
				abortCapture()
				return nil, 0, err
			}
			reuseV := qwen4SameQuantScratch(gl.qsaK.Dtype, gl.qsaV.Dtype) || qwen4SameQuantScratch(gl.qsaQ.Dtype, gl.qsaV.Dtype)
			if err := g.decodeMatMul(gl.qsaV, g.dCollapsed, g.dVIn, reuseV); err != nil {
				abortCapture()
				return nil, 0, err
			}
			ropeCfg := lp.QSA.MRoPE
			if ropeCfg.HeadDim <= 0 {
				ropeCfg = DefaultQwen4MoeMRoPEConfig()
				ropeCfg.HeadDim = lp.QSA.HeadDim
			}
			if err := g.ops.Qwen4MoeQSAStep(g.dQRaw, g.dKIn, g.dVIn, gl.qsaQNorm, gl.qsaKNorm,
				g.dQBuf, g.dGateBuf, gl.qsaKCache, gl.qsaVCache, g.dQSACore,
				lp.QSA.NumHeads, lp.QSA.NumKVHeads, lp.QSA.HeadDim, ropeCfg.RotaryDim(), ropeCfg.RopeTheta,
				pos.Temporal, pos.Height, pos.Width, g.encodeQSASecH(ropeCfg.MRoPESection[1]), ropeCfg.MRoPESection[2],
				gl.qsaCurPos, g.maxPos, g.eps, g.gain1p, lp.QSA.OutputGateSigmoid); err != nil {
				abortCapture()
				return nil, 0, err
			}
			gl.qsaCurPos++
			if err := g.decodeMatMul(gl.qsaO, g.dQSACore, g.dAttnOut, false); err != nil {
				abortCapture()
				return nil, 0, err
			}
		}

		ffnNormQ8 := false
		if g.fastOps != nil {
			var qScratch compute.Tensor
			if gl.hcFFNDownInj.Dtype == compute.Q8_0 {
				qScratch = g.dQ8Scratch
				ffnNormQ8 = true
			}
			if err := g.fastOps.Qwen4MoeMHCInjectRMSNorm(g.dStreams, g.dDownInj, g.hcRank, g.dAttnOut, gl.hcFFNNorm, g.dNormed, qScratch, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
				abortCapture()
				return nil, 0, err
			}
		} else {
			if err := g.ops.Qwen4MoeMHCInjectOffset(g.dStreams, g.dDownInj, g.hcRank, g.dAttnOut, g.hcCount, g.hidden); err != nil {
				abortCapture()
				return nil, 0, err
			}
			if gl.hcFFNDownInj.Dtype == compute.Q8_0 {
				if err := g.ops.Qwen4MoeGroupedRMSNormQ8(g.dStreams, gl.hcFFNNorm, g.dNormed, g.dQ8Scratch, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
					abortCapture()
					return nil, 0, err
				}
				ffnNormQ8 = true
			} else if err := g.ops.Qwen4MoeGroupedRMSNorm(g.dStreams, gl.hcFFNNorm, g.dNormed, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
				abortCapture()
				return nil, 0, err
			}
		}

		if err := g.decodeMatMul(gl.hcFFNDownInj, g.dNormed, g.dDownInj, ffnNormQ8 && gl.hcFFNDownInj.Dtype == compute.Q8_0); err != nil {
			abortCapture()
			return nil, 0, err
		}
		fusedFFN := false
		ffnColQ8 := false
		if g.fastOps != nil {
			var ferr error
			if gl.moeGate.Dtype == compute.Q8_0 && gl.hcFFNUp.Dtype == compute.Q8_0 {
				if q8Ops, ok := g.be.(compute.Qwen4MoeDecodeFastQ8Ops); ok && q8Ops != nil {
					fusedFFN, ferr = q8Ops.Qwen4MoeMHCSiLUUpCollapseQ8(g.dDownInj, gl.hcFFNUp, g.dNormed, g.dCollapsed, g.dQ8Scratch, g.hcCount, g.hidden, g.hcRank)
					if ferr != nil {
						abortCapture()
						return nil, 0, ferr
					}
					ffnColQ8 = fusedFFN
				}
			}
			if !fusedFFN {
				fusedFFN, ferr = g.fastOps.Qwen4MoeMHCSiLUUpCollapse(g.dDownInj, gl.hcFFNUp, g.dNormed, g.dCollapsed, g.hcCount, g.hidden, g.hcRank)
				if ferr != nil {
					abortCapture()
					return nil, 0, ferr
				}
			}
		}
		if !fusedFFN {
			if gl.hcFFNUp.Dtype == compute.Q8_0 {
				if err := g.ops.Qwen4MoeSiLUScaleSliceQ8(g.dDownInj, g.dDown, g.dQ8Scratch, g.hcRank, invHC); err != nil {
					abortCapture()
					return nil, 0, err
				}
			} else {
				if err := g.ops.Qwen4MoeSiLUScaleSlice(g.dDownInj, g.dDown, g.hcRank, invHC); err != nil {
					abortCapture()
					return nil, 0, err
				}
			}
			if err := g.decodeMatMul(gl.hcFFNUp, g.dDown, g.dUp, gl.hcFFNUp.Dtype == compute.Q8_0); err != nil {
				abortCapture()
				return nil, 0, err
			}
			if gl.moeGate.Dtype == compute.Q8_0 {
				if err := g.ops.Qwen4MoeMHCCollapseQ8(g.dNormed, g.dUp, g.dCollapsed, g.dQ8Scratch, g.hcCount, g.hidden); err != nil {
					abortCapture()
					return nil, 0, err
				}
				ffnColQ8 = true
			} else if err := g.ops.Qwen4MoeMHCCollapse(g.dNormed, g.dUp, g.dCollapsed, g.hcCount, g.hidden); err != nil {
				abortCapture()
				return nil, 0, err
			}
		}

		if err := g.decodeMatMul(gl.moeGate, g.dCollapsed, g.dGateLogits, ffnColQ8 && gl.moeGate.Dtype == compute.Q8_0); err != nil {
			abortCapture()
			return nil, 0, err
		}
		runSharedGateUp := func() (bool, error) {
			if !gl.hasShared {
				return qwen4IsKQuant(gl.moeGate.Dtype), nil
			}
			if g.fastOps != nil && gl.shGate.Dtype == compute.Q4_K && gl.shUp.Dtype == compute.Q4_K && g.hidden%256 == 0 {
				reuseSh := qwen4SameQuantScratch(gl.moeGate.Dtype, compute.Q4_K)
				if err := g.fastOps.Qwen4MoeQ4KGateUpSwiGLU(gl.shGate, gl.shUp, g.dCollapsed, g.dShMid, lp.MoE.SharedInter, g.hidden, reuseSh); err != nil {
					return false, err
				}
				return true, nil
			}
			reuseShG := qwen4SameQuantScratch(gl.moeGate.Dtype, gl.shGate.Dtype)
			if err := g.decodeMatMul(gl.shGate, g.dCollapsed, g.dShGate, reuseShG); err != nil {
				return false, err
			}
			reuseShU := qwen4SameQuantScratch(gl.shGate.Dtype, gl.shUp.Dtype) || qwen4SameQuantScratch(gl.moeGate.Dtype, gl.shUp.Dtype)
			if err := g.decodeMatMul(gl.shUp, g.dCollapsed, g.dShUp, reuseShU); err != nil {
				return false, err
			}
			if err := g.ops.Qwen4MoeSwiGLUInto(g.dShGate, g.dShUp, g.dShMid, lp.MoE.SharedInter); err != nil {
				return false, err
			}
			return qwen4IsKQuant(gl.shGate.Dtype) || qwen4IsKQuant(gl.shUp.Dtype) || qwen4IsKQuant(gl.moeGate.Dtype), nil
		}
		runSharedDown := func() error {
			if !gl.hasShared {
				return nil
			}
			return g.decodeMatMul(gl.shDown, g.dShMid, g.dShDown, false)
		}
		runShared := func() error {
			if _, err := runSharedGateUp(); err != nil {
				return err
			}
			return runSharedDown()
		}

		if g.hybrid != nil && g.hybrid.isVRAMLayer(l) {
			if err := g.ops.Qwen4MoeRouteTopK(g.dGateLogits, g.dTopIDs, g.dExpW, lp.MoE.NumExperts, lp.MoE.TopK, lp.MoE.NormTopKProb); err != nil {
				abortCapture()
				return nil, 0, err
			}
			if dG, dU, dD, okPtrs := g.hybrid.allVRAMPtrTables(l); okPtrs && g.fastOps != nil && g.hidden%256 == 0 && lp.MoE.MoEInter%256 == 0 {
				q8ReadyForMoE, err := runSharedGateUp()
				if err != nil {
					abortCapture()
					return nil, 0, err
				}
				if err := g.fastOps.Qwen4MoeMoEQ4KAllVRAMPtrsStep(dG, dU, dD,
					g.dTopIDs, g.dExpW, lp.MoE.TopK, g.dCollapsed, g.dMoEOut, g.dExpMid,
					lp.MoE.MoEInter, g.hidden, q8ReadyForMoE); err != nil {
					abortCapture()
					return nil, 0, err
				}
				if err := runSharedDown(); err != nil {
					abortCapture()
					return nil, 0, err
				}
			} else {
				sl := &g.hybrid.vramLayers[l]
				if sl.isMapped {
					q8ReadyForMoE, err := runSharedGateUp()
					if err != nil {
						abortCapture()
						return nil, 0, err
					}
					reuseQ8 := q8ReadyForMoE && g.fastOps != nil && g.hidden%256 == 0 && lp.MoE.MoEInter%256 == 0
					forceScalar := LiveQwen4Policy().DecodeMoEKernel == "scalar"
					if lruFast, ok := g.be.(compute.Qwen4MoeMappedLRUFastOps); ok && lruFast != nil {
						err = lruFast.Qwen4MoeMoEQ4KMappedLRUStepMode(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
							g.dTopIDs, g.dExpW, lp.MoE.TopK, g.dCollapsed, g.dMoEOut, g.dExpMid, g.dExpDown,
							lp.MoE.MoEInter, g.hidden, reuseQ8, forceScalar)
					} else {
						err = g.ops.Qwen4MoeMoEQ4KMappedLRUStep(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
							g.dTopIDs, g.dExpW, lp.MoE.TopK, g.dCollapsed, g.dMoEOut, g.dExpMid, g.dExpDown,
							lp.MoE.MoEInter, g.hidden)
					}
					if err != nil {
						abortCapture()
						return nil, 0, err
					}
					if err := runSharedDown(); err != nil {
						abortCapture()
						return nil, 0, err
					}
				} else {
					if err := runShared(); err != nil {
						abortCapture()
						return nil, 0, err
					}
					if err := g.ops.Qwen4MoeMoEQ4KSlabStep(sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
						g.dTopIDs, g.dExpW, lp.MoE.TopK, g.dCollapsed, g.dMoEOut, g.dExpMid, g.dExpDown,
						lp.MoE.MoEInter, g.hidden); err != nil {
						abortCapture()
						return nil, 0, err
					}
				}
			}
		} else if g.hybrid != nil {
			gateLogits := g.be.Read(g.dGateLogits)
			xHost := g.be.Read(g.dCollapsed)
			if err := runShared(); err != nil {
				abortCapture()
				return nil, 0, err
			}
			route := qwen4RouteFromLogits(gateLogits[:lp.MoE.NumExperts], lp.MoE.NumExperts, lp.MoE.TopK, lp.MoE.NormTopKProb)
			cpuOut := g.hybrid.runOffloadedDecodeCPU(l, route, xHost[:g.hidden])
			compute.UploadConstantParam(g.dMoEOut, cpuOut, 0, nil)
		} else {
			gateLogits := g.be.Read(g.dGateLogits)
			route := qwen4RouteFromLogits(gateLogits[:lp.MoE.NumExperts], lp.MoE.NumExperts, lp.MoE.TopK, lp.MoE.NormTopKProb)
			slots, staged, err := g.pool.stageLayerExpertsAsync(g.s.M, g.ops, l, route.ExpertIDs)
			if err != nil || slots == nil {
				abortCapture()
				return nil, 0, fmt.Errorf("qwen4moe gpu: layer %d expert staging failed: %v", l, err)
			}
			if err := runShared(); err != nil {
				abortCapture()
				return nil, 0, err
			}
			if staged {
				if err := g.ops.Qwen4MoeWaitStage(); err != nil {
					abortCapture()
					return nil, 0, err
				}
			}
			k := len(route.ExpertIDs)
			gPtrs := g.gatePtrs[:k]
			uPtrs := g.upPtrs[:k]
			dPtrs := g.downPtrs[:k]
			for i, eid := range route.ExpertIDs {
				sl := slots[eid]
				gPtrs[i] = sl.gatePtr
				uPtrs[i] = sl.upPtr
				dPtrs[i] = sl.downPtr
			}
			if err := g.ops.Qwen4MoeMoEQ4KStep(gPtrs, uPtrs, dPtrs, route.Weights,
				g.dCollapsed, g.dMoEOut, g.dExpG, g.dExpU, g.dExpMid, g.dExpDown, g.dExpW,
				lp.MoE.MoEInter, g.hidden); err != nil {
				abortCapture()
				return nil, 0, err
			}
		}
		if gl.hasShared {
			var shGateInp, shX compute.Tensor
			if gl.hasShGateInp {
				shGateInp = gl.shGateInp
				shX = g.dCollapsed
			}
			if err := g.ops.Qwen4MoeSharedGateAdd(g.dMoEOut, g.dShDown, shGateInp, shX, g.hidden); err != nil {
				abortCapture()
				return nil, 0, err
			}
		}

		canFuseNext := false
		var nextNormW compute.Tensor
		var nextDownDtype compute.Dtype
		if g.fastOps != nil {
			if l+1 < len(g.layers) {
				if !g.hasPLE || g.pleLayerIdx != l+1 {
					canFuseNext = true
					nextNormW = g.layers[l+1].hcAttnNorm
					nextDownDtype = g.layers[l+1].hcAttnDownInj.Dtype
				}
			} else if wantLogits {
				canFuseNext = true
				nextNormW = g.outHCNorm
				nextDownDtype = g.outHCDown.Dtype
			}
		}
		if canFuseNext {
			var qScratch compute.Tensor
			preNormedQ8 = false
			if nextDownDtype == compute.Q8_0 {
				qScratch = g.dQ8Scratch
				preNormedQ8 = true
			}
			if err := g.fastOps.Qwen4MoeMHCInjectRMSNorm(g.dStreams, g.dDownInj, g.hcRank, g.dMoEOut, nextNormW, g.dNormed, qScratch, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
				abortCapture()
				return nil, 0, err
			}
			preNormed = true
		} else {
			if err := g.ops.Qwen4MoeMHCInjectOffset(g.dStreams, g.dDownInj, g.hcRank, g.dMoEOut, g.hcCount, g.hidden); err != nil {
				abortCapture()
				return nil, 0, err
			}
			preNormed = false
			preNormedQ8 = false
		}
	}

	if !wantLogits {
		return nil, 0, nil
	}
	if greedy {
		if capturing {
			if err := g.emitLogitsDevicePreNormed(preNormed, preNormedQ8); err != nil {
				abortCapture()
				return nil, 0, err
			}
			if _, err := g.ops.Qwen4MoeArgmaxF32(g.dLogits, g.dArgmaxIdx, g.params.VocabSize); err != nil {
				abortCapture()
				return nil, 0, err
			}
			qwen4GraphMu.Lock()
			if err := g.ops.Qwen4MoeGraphEndCapture(); err != nil {
				g.graphDisabled = true
				qwen4GraphMu.Unlock()
				return nil, 0, err
			}
			g.graphGen = captureGraphGen
			g.policyGen = capturePolicyGen
			g.graphReady = true
			qwen4GraphOwner = g
			next, err := g.ops.Qwen4MoeGraphReplay(curQSA, pos.Temporal, pos.Height, pos.Width, curPLE, g.dArgmaxIdx)
			if err != nil {
				g.graphReady = false
				g.graphDisabled = true
				qwen4GraphOwner = nil
				qwen4GraphMu.Unlock()
				return nil, 0, err
			}
			qwen4GraphMu.Unlock()
			if g.hybrid == nil || !g.hybrid.isAllVRAM() {
				promoted := g.ops.Qwen4MoeLRUPromotePending(LiveQwen4Policy().LRUPromoteBudget)
				recordQwen4ExpertLRUStep(int(globalQwen4ExpertLRU.mappedLayers.Load())*g.maxTopK, promoted)
			}
			g.greedyRetained = true
			return nil, next, nil
		}
		next, err := g.emitArgmaxFromDStreamsPreNormed(preNormed, preNormedQ8)
		if err == nil && canGraph {
			g.graphEagerWarm = true
		}
		return nil, next, err
	}
	logits, err := g.emitLogitsFromDStreamsPreNormed(preNormed, preNormedQ8)
	return logits, 0, err
}
