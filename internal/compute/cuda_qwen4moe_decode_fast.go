package compute

import "unsafe"

const (
	Qwen4PLEFormatF32   = 0
	Qwen4PLEFormatBF16  = 1
	Qwen4PLEFormatIQ4NL = 2
	Qwen4PLEFormatF16   = 3
)

type Qwen4MoeDecodeFastOps interface {
	Qwen4MoeEnsureDecodeScratchFast(maxIn, inter, topK int) error
	Qwen4MoeDecodeMatMulFast(w, x, y, qScratch Tensor, reuseQ8 bool) error
	Qwen4MoeQ4KGateUpSwiGLU(wGate, wUp, x, y Tensor, out, in int, reuseQ8 bool) error
	Qwen4MoeGDNStepFast(qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error
	Qwen4MoeMHCInjectRMSNorm(streams, downInject Tensor, injectOff int, blockOut, nextNormW, nextNormed, qScratch Tensor, hcCount, hidden int, eps float32, gain1p bool) error
	Qwen4MoeMHCSiLUUpCollapse(downInj, wUp, normed, collapsed Tensor, hcCount, hidden, hcRank int) (bool, error)
	Qwen4MoeAllocPtrTable(hostPtrs []unsafe.Pointer) (unsafe.Pointer, error)
	Qwen4MoeFreePtrTable(devPtr unsafe.Pointer)
	Qwen4MoeMoEQ4KAllVRAMPtrsStep(dGatePtrs, dUpPtrs, dDownPtrs unsafe.Pointer, dIDs, dWeights Tensor, k int, x, out, scratchMid Tensor, inter, hidden int, reuseQ8 bool) error
	Qwen4MoePLETableAlloc(totalBytes int64) (unsafe.Pointer, error)
	Qwen4MoePLETableCopyChunk(devTable unsafe.Pointer, dstOffset int64, hostChunk []byte) error
	Qwen4MoePLETableFree(devTable unsafe.Pointer)
	Qwen4MoePLEDeviceGatherFromPlan(devTable unsafe.Pointer, numRows int64, rowDim, rowBytes, format int, plan Qwen4ExpPLEHashPlan, tokenID int64, ngramContext []int64, dOut Tensor) error
}

type Qwen4MoeDecodeFastQ8Ops interface {
	Qwen4MoeMHCSiLUUpCollapseQ8(downInj, wUp, normed, collapsed, qScratch Tensor, hcCount, hidden, hcRank int) (bool, error)
}

type Qwen4MoePLEBatchDeviceOps interface {
	Qwen4MoePLEDeviceGatherBatch(devTable unsafe.Pointer, numRows int64, rowDim, rowBytes, format int, hostRows []int64, P, numHeads int, dOut Tensor) error
}

type Qwen4MoeBatchDecodeFastOps interface {
	Qwen4MoeArgmaxBatchF32(logits Tensor, B, vocab int) ([]int, error)
	Qwen4MoeGDNStepBatchPtrs(qkvz, ba, convW, aLog, dtBias, normW Tensor, convRings, recStates []Tensor, ringLens []int32, coreOut Tensor, B, nKHeads, nVHeads, kDim, vDim, convK int, eps float32, tiledVHeads bool) error
	Qwen4MoeQSAStepBatchPtrs(qRaw, kIn, vIn, qNormW, kNormW Tensor, kCaches, vCaches []Tensor, curPos, posT, posH, posW []int32, attnOut Tensor, B, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, secH, secW int, eps float32, gain1p, outputGate bool) error
	Qwen4MoePLEDilatedConvAddBatchPtrs(streams, gv, convIn, convW Tensor, convRings []Tensor, ringLens []int32, B, hcDim, convK, dilation int) error
}

type Qwen4MoeBatchGraphOps interface {
	Qwen4MoeBatchGraphReset()
	Qwen4MoeBatchGraphBeginCapture(B int, curPos, posT, posH, posW []int32) error
	Qwen4MoeBatchGraphEndCapture() error
	Qwen4MoeBatchGraphLaunch(B int, curPos, posT, posH, posW []int32) error
}
