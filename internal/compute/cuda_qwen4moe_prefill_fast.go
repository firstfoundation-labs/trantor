package compute

import "unsafe"

type Qwen4MoePrefillFastOps interface {
	Qwen4MoeQSAEnsureFlashScratch(nHeads, headDim, maxPanel, maxPos int) error
	Qwen4MoeQSAPrefillFlashF32(
		qRaw, kIn, vIn, qNormW, kNormW, qBufBatch, gateBufBatch, kCache, vCache, attnOut Tensor,
		P, nHeads, nKVHeads, headDim, rotaryDim int, theta float64,
		pos0, curPos0, maxPos int, eps float32, gain1p, outputGate bool) error
	Qwen4MoeQSAIndexerSplitQK(qkBatch, qOut, kOut Tensor, P, qDim, kDim int) error
	Qwen4MoeQSAIndexerPrefill(
		idxKBatch, kNormW, rawIdxKCache, poolKCache Tensor,
		P, curPos0, ratio, idxHDim, rotaryDim int, theta float64, eps float32, gain1p bool) error
	Qwen4MoeQSAPrefillSparseMMAF32(
		qRaw, kIn, vIn, qNormW, kNormW, qBufBatch, gateBufBatch, kCache, vCache, attnOut,
		idxQBatch, idxQNormW, poolKCache Tensor,
		P, nHeads, nKVHeads, headDim, rotaryDim int, theta float64,
		pos0, curPos0, maxPos int, eps float32, gain1p, outputGate bool,
		idxNHeads, idxHDim, idxRotaryDim int, idxTheta float64, ratio, budget int) error
	Qwen4MoeGDNPrefillChunked(
		qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor,
		P, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error
	Qwen4MoeMoEQ4KSlabPrefillGrouped(
		gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride int,
		dGateLogits, dX, dMoEOut Tensor,
		P, numExperts, topK int, normTopK bool, inter, hidden int) error
	Qwen4MoeMoEQ4KPtrsPrefillGrouped(
		dGatePtrs, dUpPtrs, dDownPtrs unsafe.Pointer,
		dGateLogits, dX, dMoEOut Tensor,
		P, numExperts, topK int, normTopK bool, inter, hidden int) error
	Qwen4MoeLayerPrefillPrefetchInit(numExperts, gateStride, upStride, downStride int) error
	Qwen4MoeLayerPrefillPrefetchClose()
	Qwen4MoeLayerPrefillPrefetchBegin(bufIdx int, gMapped, uMapped, dMapped unsafe.Pointer) error
	Qwen4MoeLayerPrefillPrefetchWait(bufIdx int) error
	Qwen4MoeLayerPrefillPrefetchMarkDone(bufIdx int) error
	Qwen4MoeLayerPrefillPrefetchSlabs(bufIdx int) (gSlab, uSlab, dSlab unsafe.Pointer, err error)
	Qwen4MoeRouteTopKDevBatch(dLogits, dOutIDs, dOutW Tensor, P, numExperts, topK int, normTopK bool) error
	Qwen4MoeMatMulBatchPrefill(w, x, y, actF16Scratch Tensor, P int, reuseF16 bool) error
}

type Qwen4MoePrefillBroadcastOps interface {
	Qwen4MoeBroadcastStreamsBatch(embed, streams Tensor, P, hcCount, hidden int) error
}

type Qwen4MoeMappedLRUBatchOps interface {
	Qwen4MoeMoEQ4KMappedLRUBatch(
		layer int,
		gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int,
		dGateLogits, dX, dMoEOut Tensor,
		P, numExperts, topK int, normTopK bool, inter, hidden int) error
}

type Qwen4MoeLayerPrefetchLRUOps interface {
	Qwen4MoeLayerPrefillPrefetchBeginLRU(bufIdx, layer int, gMapped, uMapped, dMapped unsafe.Pointer) (bool, error)
	Qwen4MoeLayerPrefillPrefetchPtrs(bufIdx int) (gPtrs, uPtrs, dPtrs unsafe.Pointer, err error)
}

func Qwen4HotReloadSlotOps() []string {
	return []string{
		cudaHROpNames[cudaHRSlotQwen4GDNPrefill],
		cudaHROpNames[cudaHRSlotQwen4QSAPrefill],
		cudaHROpNames[cudaHRSlotQwen4MoEPrefill],
	}
}
