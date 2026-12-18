//go:build cuda && cgo

package compute

/* #include "cuda_backend.h" */
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

func (c *cudaBackend) Qwen4MoeEnsureDecodeScratchFast(maxIn, inter, topK int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := int(C.fcuda_qwen4moe_ensure_decode_scratch_fast(C.int(maxIn), C.int(inter), C.int(topK))); rc != 0 {
		return fmt.Errorf("cuda qwen4moe ensure_decode_scratch_fast: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeDecodeMatMulFast(w, x, y, qScratch Tensor, reuseQ8 bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	out, in := w.Shape[0], w.Shape[1]
	rq := C.int(0)
	if reuseQ8 {
		rq = 1
	}
	switch w.Dtype {
	case Q4_K:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_qwen4moe_q4k_matmul_fast_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1, rq))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q4k_matmul_fast: status %d", rc)
		}
		return nil
	case Q5_K:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_qwen4moe_q5k_matmul_fast_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1, rq))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q5k_matmul_fast: status %d", rc)
		}
		return nil
	case Q6_K:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_qwen4moe_q6k_matmul_fast_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1, rq))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q6k_matmul_fast: status %d", rc)
		}
		return nil
	case Q8_0:
		wb := c.cudaBufForSubmit(w)
		if qScratch.buf != nil && w.Quant.Block == 32 && in%32 == 0 {
			quantize := C.int(1)
			if reuseQ8 {
				quantize = 0
			}
			rc := int(C.fcuda_qwen4moe_q8_gemv_fast_f32(
				(*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x),
				unsafe.Pointer(c.cf(qScratch)), quantize, c.cf(y), C.int(out), C.int(in), C.int(w.Quant.Block)))
			if rc != 0 {
				return fmt.Errorf("cuda qwen4moe q8_gemv_fast: status %d", rc)
			}
			return nil
		}
		rc := int(C.fcuda_q8_matmul_f32((*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x), c.cf(y),
			C.int(out), C.int(in), 1, C.int(w.Quant.Block)))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q8_matmul: status %d", rc)
		}
		return nil
	case F32:
		rc := int(C.fcuda_qwen4moe_f32_gemv_f32(c.cf(w), c.cf(x), c.cf(y), C.int(out), C.int(in)))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe f32_gemv: status %d", rc)
		}
		return nil
	case F16:
		rc := int(C.fcuda_qwen4moe_f16_gemv_f32(c.cptr(w), c.cf(x), c.cf(y), C.int(out), C.int(in), colMajorFlag(w)))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe f16_gemv: status %d", rc)
		}
		return nil
	case IQ4_XS:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_iq4xs_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe iq4xs_matmul: status %d", rc)
		}
		return nil
	default:
		return fmt.Errorf("cuda qwen4moe decode_matmul_fast unsupported dtype %s", w.Dtype)
	}
}

func (c *cudaBackend) Qwen4MoeQ4KGateUpSwiGLU(wGate, wUp, x, y Tensor, out, in int, reuseQ8 bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	gb := c.cudaBufForSubmit(wGate)
	ub := c.cudaBufForSubmit(wUp)
	rq := C.int(0)
	if reuseQ8 {
		rq = 1
	}
	rc := int(C.fcuda_qwen4moe_q4k_gate_up_swiglu_f32(
		(*C.uint8_t)(gb.ptr), (*C.uint8_t)(ub.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), rq))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe q4k_gate_up_swiglu: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGDNStepFast(qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var cr *C.float
	if convRing.buf != nil {
		cr = c.cf(convRing)
	}
	tv := C.int(0)
	if tiledVHeads {
		tv = 1
	}
	rc := int(C.fcuda_qwen4moe_gdn_step_fast_f32(
		c.cf(qkvz), c.cf(ba), c.cf(convW), c.cf(aLog), c.cf(dtBias), c.cf(normW),
		cr, c.cf(convOut), c.cf(recState), c.cf(coreOut),
		C.int(nKHeads), C.int(nVHeads), C.int(kDim), C.int(vDim), C.int(convK), C.int(ringLen), C.float(eps), tv))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe gdn_step_fast: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCInjectRMSNorm(streams, downInject Tensor, injectOff int, blockOut, nextNormW, nextNormed, qScratch Tensor, hcCount, hidden int, eps float32, gain1p bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var nwp *C.float
	if nextNormW.buf != nil {
		nwp = c.cf(nextNormW)
	}
	var qs unsafe.Pointer
	if qScratch.buf != nil {
		qs = unsafe.Pointer(c.cf(qScratch))
	}
	g1 := C.int(0)
	if gain1p {
		g1 = 1
	}
	rc := int(C.fcuda_qwen4moe_mhc_inject_rmsnorm_f32(
		c.cf(streams), c.cf(downInject), C.int(injectOff), c.cf(blockOut), nwp, c.cf(nextNormed), qs,
		C.int(hcCount), C.int(hidden), C.float(eps), g1))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe mhc_inject_rmsnorm: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCSiLUUpCollapse(downInj, wUp, normed, collapsed Tensor, hcCount, hidden, hcRank int) (bool, error) {
	dtype := C.int(-1)
	var wPtr unsafe.Pointer
	var wScale *C.float
	switch wUp.Dtype {
	case F32:
		dtype = 0
		wPtr = unsafe.Pointer(c.cf(wUp))
	case F16:
		dtype = 1
		wPtr = c.cptr(wUp)
	case Q8_0:
		if wUp.Quant.Block != 32 {
			return false, nil
		}
		wb := c.cudaBufForSubmit(wUp)
		dtype = 2
		wPtr = wb.ptr
		wScale = (*C.float)(wb.scales)
	default:
		return false, nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_mhc_silu_up_collapse_f32(
		c.cf(downInj), wPtr, wScale, dtype,
		c.cf(normed), c.cf(collapsed), C.int(hcCount), C.int(hidden), C.int(hcRank)))
	if rc == -2 {
		return false, nil
	}
	if rc != 0 {
		return true, fmt.Errorf("cuda qwen4moe mhc_silu_up_collapse: status %d", rc)
	}
	return true, nil
}

func (c *cudaBackend) Qwen4MoeAllocPtrTable(hostPtrs []unsafe.Pointer) (unsafe.Pointer, error) {
	if len(hostPtrs) == 0 {
		return nil, fmt.Errorf("cuda qwen4moe alloc_ptr_table: empty pointer slice")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var dev unsafe.Pointer
	rc := int(C.fcuda_qwen4moe_alloc_ptr_table((*unsafe.Pointer)(unsafe.SliceData(hostPtrs)), C.int(len(hostPtrs)), &dev))
	runtime.KeepAlive(hostPtrs)
	if rc != 0 {
		return nil, fmt.Errorf("cuda qwen4moe alloc_ptr_table: status %d", rc)
	}
	return dev, nil
}

func (c *cudaBackend) Qwen4MoeFreePtrTable(devPtr unsafe.Pointer) {
	if devPtr == nil {
		return
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_free_ptr_table(devPtr)
}

func (c *cudaBackend) Qwen4MoeMoEQ4KAllVRAMPtrsStep(dGatePtrs, dUpPtrs, dDownPtrs unsafe.Pointer, dIDs, dWeights Tensor, k int, x, out, scratchMid Tensor, inter, hidden int, reuseQ8 bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rq := C.int(0)
	if reuseQ8 {
		rq = 1
	}
	rc := int(C.fcuda_qwen4moe_moe_q4k_allvram_ptrs_step_f32(
		(*unsafe.Pointer)(dGatePtrs), (*unsafe.Pointer)(dUpPtrs), (*unsafe.Pointer)(dDownPtrs),
		(*C.int)(unsafe.Pointer(c.cf(dIDs))), c.cf(dWeights), C.int(k),
		c.cf(x), c.cf(out), c.cf(scratchMid), C.int(inter), C.int(hidden), rq))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_allvram_ptrs_step: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoePLETableAlloc(totalBytes int64) (unsafe.Pointer, error) {
	if totalBytes <= 0 {
		return nil, fmt.Errorf("cuda qwen4moe ple_table_alloc: invalid size %d", totalBytes)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var dev unsafe.Pointer
	rc := int(C.fcuda_qwen4moe_ple_table_alloc(C.size_t(totalBytes), &dev))
	if rc != 0 {
		return nil, fmt.Errorf("cuda qwen4moe ple_table_alloc (%d bytes): status %d", totalBytes, rc)
	}
	return dev, nil
}

func (c *cudaBackend) Qwen4MoePLETableCopyChunk(devTable unsafe.Pointer, dstOffset int64, hostChunk []byte) error {
	if devTable == nil || len(hostChunk) == 0 {
		return fmt.Errorf("cuda qwen4moe ple_table_copy_chunk: invalid arguments")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_ple_table_copy_chunk(
		devTable, C.size_t(dstOffset), unsafe.Pointer(unsafe.SliceData(hostChunk)), C.size_t(len(hostChunk))))
	runtime.KeepAlive(hostChunk)
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_table_copy_chunk: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoePLETableFree(devTable unsafe.Pointer) {
	if devTable == nil {
		return
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_ple_table_free(devTable)
}

func (c *cudaBackend) Qwen4MoePLEDeviceGatherFromPlan(devTable unsafe.Pointer, numRows int64, rowDim, rowBytes, format int, plan Qwen4ExpPLEHashPlan, tokenID int64, ngramContext []int64, dOut Tensor) error {
	cp, ok := plan.(*cudaQwen4ExpPLEHashPlan)
	if !ok || cp == nil {
		return fmt.Errorf("cuda qwen4moe ple_device_gather: plan is not a prepared CUDA PLE hash plan")
	}
	cp.mu.Lock()
	if cp.closed {
		cp.mu.Unlock()
		return fmt.Errorf("cuda qwen4moe ple_device_gather: plan is closed")
	}
	if cp.tokens != 1 || cp.contextLen != len(ngramContext) {
		cp.mu.Unlock()
		return fmt.Errorf("cuda qwen4moe ple_device_gather: plan geometry tokens=%d ctx=%d mismatch len(ctx)=%d", cp.tokens, cp.contextLen, len(ngramContext))
	}
	inPtr := cp.inputIDs
	ctxPtr := cp.context
	rowsPtr := cp.rows
	numHeads := cp.heads
	cp.mu.Unlock()

	cudaMu.Lock()
	var hCtx *C.int64_t
	if len(ngramContext) > 0 {
		hCtx = (*C.int64_t)(unsafe.SliceData(ngramContext))
	}
	rc := int(C.fcuda_qwen4moe_ple_hash_update_token_async(
		(*C.int64_t)(inPtr), (*C.int64_t)(ctxPtr), C.int64_t(tokenID), hCtx, C.int(len(ngramContext))))
	runtime.KeepAlive(ngramContext)
	cudaMu.Unlock()
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_hash_update_token: status %d", rc)
	}

	if _, err := plan.Dispatch(); err != nil {
		return err
	}

	hidden := 1
	for _, dim := range dOut.Shape {
		hidden *= dim
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc = int(C.fcuda_qwen4moe_ple_device_gather_f32(
		devTable, C.int64_t(numRows), C.int(rowDim), C.int(rowBytes), C.int(format),
		(*C.int64_t)(rowsPtr), C.int(numHeads), c.cf(dOut), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_device_gather: status %d", rc)
	}
	return nil
}

var _ Qwen4MoeDecodeFastOps = (*cudaBackend)(nil)
var _ Qwen4MoeDecodeFastQ8Ops = (*cudaBackend)(nil)
var _ Qwen4MoePLEBatchDeviceOps = (*cudaBackend)(nil)
var _ Qwen4MoeBatchDecodeFastOps = (*cudaBackend)(nil)

func (c *cudaBackend) Qwen4MoeMHCSiLUUpCollapseQ8(downInj, wUp, normed, collapsed, qScratch Tensor, hcCount, hidden, hcRank int) (bool, error) {
	if wUp.Dtype != Q8_0 || wUp.Quant.Block != 32 || qScratch.buf == nil {
		return false, nil
	}
	wb := c.cudaBufForSubmit(wUp)
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_mhc_silu_up_collapse_q8_f32(
		c.cf(downInj), wb.ptr, (*C.float)(wb.scales), 2,
		c.cf(normed), c.cf(collapsed), unsafe.Pointer(c.cf(qScratch)),
		C.int(hcCount), C.int(hidden), C.int(hcRank)))
	if rc == -2 {
		return false, nil
	}
	if rc != 0 {
		return true, fmt.Errorf("cuda qwen4moe mhc_silu_up_collapse_q8: status %d", rc)
	}
	return true, nil
}

func (c *cudaBackend) Qwen4MoePLEDeviceGatherBatch(devTable unsafe.Pointer, numRows int64, rowDim, rowBytes, format int, hostRows []int64, P, numHeads int, dOut Tensor) error {
	if devTable == nil || P <= 0 || numHeads <= 0 || len(hostRows) < P*numHeads {
		return fmt.Errorf("cuda qwen4moe ple_device_gather_batch: invalid arguments")
	}
	hidden := dOut.Numel() / P
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_ple_device_gather_batch_f32(
		devTable, C.int64_t(numRows), C.int(rowDim), C.int(rowBytes), C.int(format),
		(*C.int64_t)(unsafe.Pointer(unsafe.SliceData(hostRows))), C.int(P), C.int(numHeads),
		c.cf(dOut), C.int(hidden)))
	runtime.KeepAlive(hostRows)
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_device_gather_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeArgmaxBatchF32(logits Tensor, B, vocab int) ([]int, error) {
	if B <= 0 || vocab <= 0 {
		return nil, fmt.Errorf("cuda qwen4moe argmax_batch: invalid B=%d vocab=%d", B, vocab)
	}
	cOut := make([]C.int, B)
	cudaMu.Lock()
	rc := int(C.fcuda_qwen4moe_argmax_batch_f32(c.cf(logits), C.int(B), C.int(vocab), (*C.int)(unsafe.SliceData(cOut))))
	runtime.KeepAlive(cOut)
	cudaMu.Unlock()
	if rc != 0 {
		return nil, fmt.Errorf("cuda qwen4moe argmax_batch: status %d", rc)
	}
	out := make([]int, B)
	for i := 0; i < B; i++ {
		out[i] = int(cOut[i])
	}
	return out, nil
}

func (c *cudaBackend) Qwen4MoeGDNStepBatchPtrs(qkvz, ba, convW, aLog, dtBias, normW Tensor, convRings, recStates []Tensor, ringLens []int32, coreOut Tensor, B, nKHeads, nVHeads, kDim, vDim, convK int, eps float32, tiledVHeads bool) error {
	if B <= 0 || len(convRings) < B || len(recStates) < B || len(ringLens) < B {
		return fmt.Errorf("cuda qwen4moe gdn_step_batch_ptrs: invalid batch B=%d", B)
	}
	crPtrs := make([]uintptr, B)
	rsPtrs := make([]uintptr, B)
	for i := 0; i < B; i++ {
		if convRings[i].buf != nil {
			crPtrs[i] = uintptr(unsafe.Pointer(c.cf(convRings[i])))
		}
		rsPtrs[i] = uintptr(unsafe.Pointer(c.cf(recStates[i])))
	}
	tv := C.int(0)
	if tiledVHeads {
		tv = 1
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_gdn_step_batch_ptrs_f32(
		c.cf(qkvz), c.cf(ba), c.cf(convW), c.cf(aLog), c.cf(dtBias), c.cf(normW),
		(*unsafe.Pointer)(unsafe.Pointer(unsafe.SliceData(crPtrs))),
		(*unsafe.Pointer)(unsafe.Pointer(unsafe.SliceData(rsPtrs))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(ringLens))),
		c.cf(coreOut), C.int(B), C.int(nKHeads), C.int(nVHeads), C.int(kDim), C.int(vDim),
		C.int(convK), C.float(eps), tv))
	runtime.KeepAlive(crPtrs)
	runtime.KeepAlive(rsPtrs)
	runtime.KeepAlive(ringLens)
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe gdn_step_batch_ptrs: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAStepBatchPtrs(qRaw, kIn, vIn, qNormW, kNormW Tensor, kCaches, vCaches []Tensor, curPos, posT, posH, posW []int32, attnOut Tensor, B, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, secH, secW int, eps float32, gain1p, outputGate bool) error {
	if B <= 0 || len(kCaches) < B || len(vCaches) < B || len(curPos) < B || len(posT) < B || len(posH) < B || len(posW) < B {
		return fmt.Errorf("cuda qwen4moe qsa_step_batch_ptrs: invalid batch B=%d", B)
	}
	kcPtrs := make([]uintptr, B)
	vcPtrs := make([]uintptr, B)
	for i := 0; i < B; i++ {
		kcPtrs[i] = uintptr(unsafe.Pointer(c.cf(kCaches[i])))
		vcPtrs[i] = uintptr(unsafe.Pointer(c.cf(vCaches[i])))
	}
	var qnp, knp *C.float
	if qNormW.buf != nil {
		qnp = c.cf(qNormW)
	}
	if kNormW.buf != nil {
		knp = c.cf(kNormW)
	}
	gp, og := C.int(0), C.int(0)
	if gain1p {
		gp = 1
	}
	if outputGate {
		og = 1
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_qsa_step_batch_ptrs_f32(
		c.cf(qRaw), c.cf(kIn), c.cf(vIn), qnp, knp,
		(*unsafe.Pointer)(unsafe.Pointer(unsafe.SliceData(kcPtrs))),
		(*unsafe.Pointer)(unsafe.Pointer(unsafe.SliceData(vcPtrs))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(curPos))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posT))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posH))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posW))),
		c.cf(attnOut), C.int(B), C.int(nHeads), C.int(nKVHeads), C.int(headDim), C.int(rotaryDim),
		C.double(theta), C.int(secH), C.int(secW), C.float(eps), gp, og))
	runtime.KeepAlive(kcPtrs)
	runtime.KeepAlive(vcPtrs)
	runtime.KeepAlive(curPos)
	runtime.KeepAlive(posT)
	runtime.KeepAlive(posH)
	runtime.KeepAlive(posW)
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_step_batch_ptrs: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoePLEDilatedConvAddBatchPtrs(streams, gv, convIn, convW Tensor, convRings []Tensor, ringLens []int32, B, hcDim, convK, dilation int) error {
	if B <= 0 || len(convRings) < B || len(ringLens) < B {
		return fmt.Errorf("cuda qwen4moe ple_dilated_conv_add_batch_ptrs: invalid batch B=%d", B)
	}
	crPtrs := make([]uintptr, B)
	for i := 0; i < B; i++ {
		if convRings[i].buf != nil {
			crPtrs[i] = uintptr(unsafe.Pointer(c.cf(convRings[i])))
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_ple_dilated_conv_add_batch_ptrs_f32(
		c.cf(streams), c.cf(gv), c.cf(convIn), c.cf(convW),
		(*unsafe.Pointer)(unsafe.Pointer(unsafe.SliceData(crPtrs))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(ringLens))),
		C.int(B), C.int(hcDim), C.int(convK), C.int(dilation)))
	runtime.KeepAlive(crPtrs)
	runtime.KeepAlive(ringLens)
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_dilated_conv_add_batch_ptrs: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeBatchGraphReset() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_batch_graph_reset()
}

func (c *cudaBackend) Qwen4MoeBatchGraphBeginCapture(B int, curPos, posT, posH, posW []int32) error {
	if B < 2 || len(curPos) < B || len(posT) < B || len(posH) < B || len(posW) < B {
		return fmt.Errorf("cuda qwen4moe batch_graph_begin_capture: invalid batch B=%d", B)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_batch_graph_begin_capture(
		C.int(B),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(curPos))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posT))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posH))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posW))),
	))
	runtime.KeepAlive(curPos)
	runtime.KeepAlive(posT)
	runtime.KeepAlive(posH)
	runtime.KeepAlive(posW)
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe batch_graph_begin_capture: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeBatchGraphEndCapture() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_batch_graph_end_capture())
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe batch_graph_end_capture: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeBatchGraphLaunch(B int, curPos, posT, posH, posW []int32) error {
	if B < 2 || len(curPos) < B || len(posT) < B || len(posH) < B || len(posW) < B {
		return fmt.Errorf("cuda qwen4moe batch_graph_launch: invalid batch B=%d", B)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_batch_graph_launch(
		C.int(B),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(curPos))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posT))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posH))),
		(*C.int)(unsafe.Pointer(unsafe.SliceData(posW))),
	))
	runtime.KeepAlive(curPos)
	runtime.KeepAlive(posT)
	runtime.KeepAlive(posH)
	runtime.KeepAlive(posW)
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe batch_graph_launch: status %d", rc)
	}
	return nil
}
