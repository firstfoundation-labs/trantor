package compute

import "unsafe"

type Qwen4MoeKernelOps interface {
	Qwen4MoeGroupedRMSNorm(x, w, y Tensor, hcCount, hidden int, eps float32, gain1p bool) error
	Qwen4MoeMHCCollapse(normed, upOut, collapsed Tensor, hcCount, hidden int) error
	Qwen4MoeMHCInject(streams, injectRaw, blockOut Tensor, hcCount, hidden int) error
	Qwen4MoeMHCInjectOffset(streams, downInject Tensor, injectOff int, blockOut Tensor, hcCount, hidden int) error
	Qwen4MoeSiLUScaleSlice(src, dst Tensor, n int, scale float32) error
	Qwen4MoeAXPY(dst, src Tensor, alpha float32, n int, zeroFirst bool) error
	Qwen4MoeSharedGateAdd(moeOut, shOut, shGateInp, x Tensor, hidden int) error
	Qwen4MoeGDNStep(qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error
	Qwen4MoeQSAStep(qRaw, kIn, vIn, qNormW, kNormW, qBuf, gateBuf, kCache, vCache, attnOut Tensor, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, posT, posH, posW, secH, secW, curPos, maxPos int, eps float32, gain1p, outputGate bool) error
	Qwen4MoePLEGate(kNorm, qNorm, vProj, gv Tensor, hcCount, hidden int) error
	Qwen4MoePLEDilatedConvAdd(streams, gv, convIn, convW, convRing Tensor, hcDim, convK, dilation, ringLen int) error
	Qwen4MoeInterleavedMRoPE(heads Tensor, nHeads, headDim, rotaryDim int, theta float64, posT, posH, posW, secH, secW int) error
	Qwen4MoeQSAIndexerScore(idxQ, poolK, scores Tensor, nHeads, nPools, headDim int, scale float32) error
	Qwen4MoeMatMulInto(w, x, y, qScratch Tensor, P int, reuseQ8 bool) error
	Qwen4MoeSwiGLUInto(g, u, y Tensor, n int) error
	Qwen4MoeMoEQ4KStep(gatePtrs, upPtrs, downPtrs []unsafe.Pointer, weights []float32, x, out, scratchG, scratchU, scratchM, scratchD, dWeights Tensor, inter, hidden int) error
	Qwen4MoeStageExpertsAsync(dstPtrs, srcPtrs []unsafe.Pointer, sizes []int) error
	Qwen4MoeWaitStage() error
	Qwen4MoeGroupedRMSNormBatch(x, w, y Tensor, P, hcCount, hidden int, eps float32, gain1p bool) error
	Qwen4MoeMHCCollapseBatch(normed, upOut, collapsed Tensor, P, hcCount, hidden int) error
	Qwen4MoeSiLUScaleSliceBatch(src, dst Tensor, P, srcStride, dstN int, scale float32) error
	Qwen4MoeMHCInjectOffsetBatch(streams, downInject Tensor, P, diStride, injectOff int, blockOut Tensor, hcCount, hidden int) error
	Qwen4MoeSharedGateAddBatch(moeOut, shOut, shGateInp, x Tensor, P, hidden int) error
	Qwen4MoeGDNPrefill(qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, P, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error
	Qwen4MoeQSAPrefill(qRaw, kIn, vIn, qNormW, kNormW, qBuf, gateBuf, kCache, vCache, attnOut Tensor, P, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, pos0, secH, secW, curPos0, maxPos int, eps float32, gain1p, outputGate bool) error
	Qwen4MoeGatherRows(src, dst Tensor, hostRowIDs []int32, devRowIDs Tensor, width int) error
	Qwen4MoeScatterAddWeighted(dst, src Tensor, hostRowIDs []int32, hostWeights []float32, devRowIDs, devWeights Tensor, width int) error
	Qwen4MoeZero(dst Tensor, count int) error
	Qwen4MoeCopySlice(src Tensor, srcOff int, dst Tensor, dstOff, count int) error
	Qwen4MoeRouteTopK(logits, outIDs, outWeights Tensor, numExperts, topK int, normTopK bool) error
	Qwen4MoeMoEQ4KSlabStep(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int) error
	Qwen4MoeMoEQ4KSlabPrefillExpert(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride, eid int, dX, dMoEOut, dGatherX, dExpG, dExpU, dExpMid, dExpDown Tensor, hostRowIDs []int32, hostWeights []float32, devRowIDs, devWeights Tensor, inter, hidden int) error
	Qwen4MoeArgmaxF32(logits, dOutIdx Tensor, n int) (int, error)
	Qwen4MoePLEGateBatch(kNorm, qNorm, vProj, gv Tensor, P, hcCount, hidden int) error
	Qwen4MoePLEDilatedConvAddBatch(streams, gv, convIn, convW, convRing Tensor, P, hcDim, convK, dilation, ringLen int) error
	Qwen4MoeAllocMappedHost(bytes int) (hostPtr, devPtr unsafe.Pointer, err error)
	Qwen4MoeFreeMappedHost(hostPtr unsafe.Pointer)
	Qwen4MoeLRUInit(numLayers, numExperts, gateStride, upStride, downStride, headroomMiB int) int
	Qwen4MoeLRUClose()
	Qwen4MoeLRURegisterLayer(layer int, gMapped, uMapped, dMapped unsafe.Pointer)
	Qwen4MoeLRUPromotePending(maxPerStep int) int
	Qwen4MoeMoEQ4KMappedLRUStep(layer int, gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int) error
	Qwen4MoePrefillStageBegin(layer int, gMapped, uMapped, dMapped unsafe.Pointer, gStride, uStride, dStride int, hEIDs []int32) bool
	Qwen4MoePrefillStageWait() error
	Qwen4MoeGDNStepAt(qkvz, ba Tensor, qkvzOff, baOff int, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, coreOff int, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error
	Qwen4MoeQSAStepAt(qRaw, kIn, vIn Tensor, qOff, kvOff int, qNormW, kNormW, qBuf, gateBuf, kCache, vCache, attnOut Tensor, outOff int, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, posT, posH, posW, secH, secW, curPos, maxPos int, eps float32, gain1p, outputGate bool) error
	Qwen4MoeArgmaxAt(logits Tensor, off int, dOutIdx Tensor, n int) (int, error)
	Qwen4MoeRouteTopKBatch(dLogits Tensor, hOutIDs []int32, hOutW []float32, P, nExperts, topK int, normTopK bool) error
	Qwen4MoeMoEQ4KPrefillLayer(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride int, hEIDs, hOffsets, hRowIDs, hTokM []int32, hTokW []float32, dX, dMoEOut Tensor, P, topK, inter, hidden int) error
	Qwen4MoeMoEQ4KPrefillStagedExpert(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride, eid int, dX, dMoEOut, dGatherX, dExpG, dExpU, dExpMid, dExpDown Tensor, hostRowIDs []int32, hostWeights []float32, devRowIDs, devWeights Tensor, inter, hidden int) error
	Qwen4MoeGraphReset()
	Qwen4MoeGraphBeginCapture() error
	Qwen4MoeGraphEndCapture() error
	Qwen4MoeGraphReplay(curPos, posT, posH, posW, plePos int, dOutIdx Tensor) (int, error)
	Qwen4MoeGroupedRMSNormQ8(x, w, y, qScratch Tensor, hcCount, hidden int, eps float32, gain1p bool) error
	Qwen4MoeMHCCollapseQ8(normed, upOut, collapsed, qScratch Tensor, hcCount, hidden int) error
	Qwen4MoeSiLUScaleSliceQ8(src, dst, qScratch Tensor, n int, scale float32) error
}

type Qwen4MoeZeroAllocOps interface {
	Qwen4MoeAllocZeroF32(shape []int, class MemoryClass, site string) (Tensor, error)
}

type Qwen4MoeMappedLRUFastOps interface {
	Qwen4MoeMoEQ4KMappedLRUStepReuseQ8(layer int, gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int, reuseQ8 bool) error
	Qwen4MoeMoEQ4KMappedLRUStepMode(layer int, gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int, reuseQ8, forceScalar bool) error
}
