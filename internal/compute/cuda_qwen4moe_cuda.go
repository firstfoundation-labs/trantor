//go:build cuda && cgo

package compute

/* #include "cuda_backend.h" */
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

func (c *cudaBackend) Qwen4MoeGroupedRMSNorm(x, w, y Tensor, hcCount, hidden int, eps float32, gain1p bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	g := C.int(0)
	if gain1p {
		g = 1
	}
	var wp *C.float
	if w.buf != nil {
		wp = c.cf(w)
	}
	rc := int(C.fcuda_qwen4moe_grouped_rmsnorm_f32(c.cf(x), wp, c.cf(y), C.int(hcCount), C.int(hidden), C.float(eps), g))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe grouped_rmsnorm: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCCollapse(normed, upOut, collapsed Tensor, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_mhc_collapse_f32(c.cf(normed), c.cf(upOut), c.cf(collapsed), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe mhc_collapse: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCInject(streams, injectRaw, blockOut Tensor, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_mhc_inject_f32(c.cf(streams), c.cf(injectRaw), c.cf(blockOut), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe mhc_inject: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoePLEGate(kNorm, qNorm, vProj, gv Tensor, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_ple_gate_f32(c.cf(kNorm), c.cf(qNorm), c.cf(vProj), c.cf(gv), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_gate: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoePLEDilatedConvAdd(streams, gv, convIn, convW, convRing Tensor, hcDim, convK, dilation, ringLen int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var ringPtr *C.float
	if convRing.buf != nil {
		ringPtr = c.cf(convRing)
	}
	rc := int(C.fcuda_qwen4moe_ple_dilated_conv_add_f32(
		c.cf(streams), c.cf(gv), c.cf(convIn), c.cf(convW), ringPtr,
		C.int(hcDim), C.int(convK), C.int(dilation), C.int(ringLen)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_dilated_conv_add: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeInterleavedMRoPE(heads Tensor, nHeads, headDim, rotaryDim int, theta float64, posT, posH, posW, secH, secW int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_interleaved_mrope_f32(
		c.cf(heads), C.int(nHeads), C.int(headDim), C.int(rotaryDim),
		C.double(theta), C.int(posT), C.int(posH), C.int(posW), C.int(secH), C.int(secW)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe interleaved_mrope: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAIndexerScore(idxQ, poolK, scores Tensor, nHeads, nPools, headDim int, scale float32) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_qsa_indexer_score_f32(
		c.cf(idxQ), c.cf(poolK), c.cf(scores), C.int(nHeads), C.int(nPools), C.int(headDim), C.float(scale)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_indexer_score: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCInjectOffset(streams, downInject Tensor, injectOff int, blockOut Tensor, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_mhc_inject_offset_f32(c.cf(streams), c.cf(downInject), C.int(injectOff), c.cf(blockOut), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe mhc_inject_offset: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeSiLUScaleSlice(src, dst Tensor, n int, scale float32) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_silu_scale_slice_f32(c.cf(src), c.cf(dst), C.int(n), C.float(scale)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe silu_scale_slice: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeAXPY(dst, src Tensor, alpha float32, n int, zeroFirst bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	zf := C.int(0)
	if zeroFirst {
		zf = 1
	}
	rc := int(C.fcuda_qwen4moe_axpy_f32(c.cf(dst), c.cf(src), C.float(alpha), C.int(n), zf))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe axpy: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeSharedGateAdd(moeOut, shOut, shGateInp, x Tensor, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var gp, xp *C.float
	if shGateInp.buf != nil {
		gp = c.cf(shGateInp)
	}
	if x.buf != nil {
		xp = c.cf(x)
	}
	rc := int(C.fcuda_qwen4moe_shared_gate_add_f32(c.cf(moeOut), c.cf(shOut), gp, xp, C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe shared_gate_add: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGDNStep(qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	tv := C.int(0)
	if tiledVHeads {
		tv = 1
	}
	rc := int(C.fcuda_qwen4moe_gdn_step_f32(
		c.cf(qkvz), c.cf(ba), c.cf(convW), c.cf(aLog), c.cf(dtBias), c.cf(normW),
		c.cf(convRing), c.cf(convOut), c.cf(recState), c.cf(coreOut),
		C.int(nKHeads), C.int(nVHeads), C.int(kDim), C.int(vDim), C.int(convK), C.int(ringLen), C.float(eps), tv))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe gdn_step: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAStep(qRaw, kIn, vIn, qNormW, kNormW, qBuf, gateBuf, kCache, vCache, attnOut Tensor, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, posT, posH, posW, secH, secW, curPos, maxPos int, eps float32, gain1p, outputGate bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var qnp, knp, gbp *C.float
	if qNormW.buf != nil {
		qnp = c.cf(qNormW)
	}
	if kNormW.buf != nil {
		knp = c.cf(kNormW)
	}
	if gateBuf.buf != nil {
		gbp = c.cf(gateBuf)
	}
	g1 := C.int(0)
	if gain1p {
		g1 = 1
	}
	og := C.int(0)
	if outputGate {
		og = 1
	}
	rc := int(C.fcuda_qwen4moe_qsa_step_f32(
		c.cf(qRaw), c.cf(kIn), c.cf(vIn), qnp, knp,
		c.cf(qBuf), gbp, c.cf(kCache), c.cf(vCache), c.cf(attnOut),
		C.int(nHeads), C.int(nKVHeads), C.int(headDim), C.int(rotaryDim),
		C.double(theta), C.int(posT), C.int(posH), C.int(posW), C.int(secH), C.int(secW),
		C.int(curPos), C.int(maxPos), C.float(eps), g1, og))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_step: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMatMulInto(w, x, y, qScratch Tensor, P int, reuseQ8 bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	out, in := w.Shape[0], w.Shape[1]
	switch w.Dtype {
	case Q8_0:
		wb := c.cudaBufForSubmit(w)
		if P == 1 && qScratch.buf != nil && w.Quant.Block > 0 && in%w.Quant.Block == 0 && (in&3) == 0 {
			quantize := C.int(1)
			if reuseQ8 {
				quantize = 0
			}
			rc := int(C.fcuda_ink2_q8_matvec(
				(*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x), nil,
				unsafe.Pointer(c.cf(qScratch)), quantize, c.cf(y), C.int(out), C.int(in), C.int(w.Quant.Block)))
			if rc != 0 {
				return fmt.Errorf("cuda qwen4moe q8_matvec: status %d", rc)
			}
			return nil
		}
		var rc int
		if P >= 2 && P < 128 {
			rc = int(C.fcuda_q8_matmul_rows_f32((*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x), c.cf(y),
				C.int(out), C.int(in), C.int(P), C.int(w.Quant.Block)))
		} else {
			rc = int(C.fcuda_q8_matmul_f32((*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x), c.cf(y),
				C.int(out), C.int(in), C.int(P), C.int(w.Quant.Block)))
		}
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q8_matmul: status %d", rc)
		}
		return nil
	case Q4_K:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_q4k_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P)))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q4k_matmul: status %d", rc)
		}
		return nil
	case Q5_K:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_q5k_matmul_checked_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P)))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q5k_matmul: status %d", rc)
		}
		return nil
	case Q6_K:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_q6k_matmul_checked_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P)))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q6k_matmul: status %d", rc)
		}
		return nil
	case F32:
		C.fcuda_matmul_f32(c.cf(w), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P))
		return nil
	case F16:
		C.fcuda_matmul_f16(c.cptr(w), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P), colMajorFlag(w))
		return nil
	case IQ4_XS:
		wb := c.cudaBufForSubmit(w)
		rc := int(C.fcuda_iq4xs_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P)))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe iq4xs_matmul: status %d", rc)
		}
		return nil
	default:
		return fmt.Errorf("cuda qwen4moe matmul_into unsupported dtype %s", w.Dtype)
	}
}

func (c *cudaBackend) Qwen4MoeSwiGLUInto(g, u, y Tensor, n int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_swiglu_f32(c.cf(g), c.cf(u), c.cf(y), C.int(n))
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KStep(gatePtrs, upPtrs, downPtrs []unsafe.Pointer, weights []float32, x, out, scratchG, scratchU, scratchM, scratchD, dWeights Tensor, inter, hidden int) error {
	k := len(gatePtrs)
	if k == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	gp := make([]*C.uint8_t, k)
	up := make([]*C.uint8_t, k)
	dp := make([]*C.uint8_t, k)
	for i := 0; i < k; i++ {
		gp[i] = (*C.uint8_t)(gatePtrs[i])
		up[i] = (*C.uint8_t)(upPtrs[i])
		dp[i] = (*C.uint8_t)(downPtrs[i])
	}
	rc := int(C.fcuda_qwen4moe_moe_q4k_step_f32(
		&gp[0], &up[0], &dp[0], (*C.float)(&weights[0]), C.int(k),
		c.cf(x), c.cf(out), c.cf(scratchG), c.cf(scratchU), c.cf(scratchM), c.cf(scratchD), c.cf(dWeights),
		C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_step: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeStageExpertsAsync(dstPtrs, srcPtrs []unsafe.Pointer, sizes []int) error {
	n := len(dstPtrs)
	if n == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	ptrSize := unsafe.Sizeof(unsafe.Pointer(nil))
	szSize := unsafe.Sizeof(C.size_t(0))
	cDsts := C.malloc(C.size_t(n) * C.size_t(ptrSize))
	cSrcs := C.malloc(C.size_t(n) * C.size_t(ptrSize))
	cSizes := C.malloc(C.size_t(n) * C.size_t(szSize))
	defer C.free(cDsts)
	defer C.free(cSrcs)
	defer C.free(cSizes)
	var pinner runtime.Pinner
	defer pinner.Unpin()
	dstSlice := unsafe.Slice((*unsafe.Pointer)(cDsts), n)
	srcSlice := unsafe.Slice((*unsafe.Pointer)(cSrcs), n)
	sizeSlice := unsafe.Slice((*C.size_t)(cSizes), n)
	for i := 0; i < n; i++ {
		if srcPtrs[i] != nil {
			pinner.Pin(srcPtrs[i])
		}
		dstSlice[i] = dstPtrs[i]
		srcSlice[i] = srcPtrs[i]
		sizeSlice[i] = C.size_t(sizes[i])
	}
	rc := int(C.fcuda_qwen4moe_stage_experts_async(
		(*unsafe.Pointer)(cDsts), (*unsafe.Pointer)(cSrcs), (*C.size_t)(cSizes), C.int(n)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe stage_experts_async: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeWaitStage() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_wait_stage())
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe wait_stage: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGroupedRMSNormBatch(x, w, y Tensor, P, hcCount, hidden int, eps float32, gain1p bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	g := C.int(0)
	if gain1p {
		g = 1
	}
	var wp *C.float
	if w.buf != nil {
		wp = c.cf(w)
	}
	rc := int(C.fcuda_qwen4moe_grouped_rmsnorm_batch_f32(c.cf(x), wp, c.cf(y), C.int(P), C.int(hcCount), C.int(hidden), C.float(eps), g))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe grouped_rmsnorm_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCCollapseBatch(normed, upOut, collapsed Tensor, P, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_mhc_collapse_batch_f32(c.cf(normed), c.cf(upOut), c.cf(collapsed), C.int(P), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe mhc_collapse_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeSiLUScaleSliceBatch(src, dst Tensor, P, srcStride, dstN int, scale float32) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_silu_scale_slice_batch_f32(c.cf(src), c.cf(dst), C.int(P), C.int(srcStride), C.int(dstN), C.float(scale)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe silu_scale_slice_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCInjectOffsetBatch(streams, downInject Tensor, P, diStride, injectOff int, blockOut Tensor, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_mhc_inject_offset_batch_f32(c.cf(streams), c.cf(downInject), C.int(P), C.int(diStride), C.int(injectOff), c.cf(blockOut), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe mhc_inject_offset_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeSharedGateAddBatch(moeOut, shOut, shGateInp, x Tensor, P, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var gp, xp *C.float
	if shGateInp.buf != nil {
		gp = c.cf(shGateInp)
	}
	if x.buf != nil {
		xp = c.cf(x)
	}
	rc := int(C.fcuda_qwen4moe_shared_gate_add_batch_f32(c.cf(moeOut), c.cf(shOut), gp, xp, C.int(P), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe shared_gate_add_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGDNPrefill(qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, P, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	tv := C.int(0)
	if tiledVHeads {
		tv = 1
	}
	rc := int(C.fcuda_qwen4moe_gdn_prefill_f32(
		c.cf(qkvz), c.cf(ba), c.cf(convW), c.cf(aLog), c.cf(dtBias), c.cf(normW),
		c.cf(convRing), c.cf(convOut), c.cf(recState), c.cf(coreOut),
		C.int(P), C.int(nKHeads), C.int(nVHeads), C.int(kDim), C.int(vDim), C.int(convK), C.int(ringLen), C.float(eps), tv))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe gdn_prefill: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAPrefill(qRaw, kIn, vIn, qNormW, kNormW, qBuf, gateBuf, kCache, vCache, attnOut Tensor, P, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, pos0, secH, secW, curPos0, maxPos int, eps float32, gain1p, outputGate bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var qnp, knp, gbp *C.float
	if qNormW.buf != nil {
		qnp = c.cf(qNormW)
	}
	if kNormW.buf != nil {
		knp = c.cf(kNormW)
	}
	if gateBuf.buf != nil {
		gbp = c.cf(gateBuf)
	}
	g1 := C.int(0)
	if gain1p {
		g1 = 1
	}
	og := C.int(0)
	if outputGate {
		og = 1
	}
	rc := int(C.fcuda_qwen4moe_qsa_prefill_f32(
		c.cf(qRaw), c.cf(kIn), c.cf(vIn), qnp, knp,
		c.cf(qBuf), gbp, c.cf(kCache), c.cf(vCache), c.cf(attnOut),
		C.int(P), C.int(nHeads), C.int(nKVHeads), C.int(headDim), C.int(rotaryDim),
		C.double(theta), C.int(pos0), C.int(secH), C.int(secW),
		C.int(curPos0), C.int(maxPos), C.float(eps), g1, og))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_prefill: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGatherRows(src, dst Tensor, hostRowIDs []int32, devRowIDs Tensor, width int) error {
	if len(hostRowIDs) == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_gather_rows_f32(c.cf(src), c.cf(dst), (*C.int)(&hostRowIDs[0]), (*C.int)(unsafe.Pointer(c.cf(devRowIDs))), C.int(len(hostRowIDs)), C.int(width)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe gather_rows: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeScatterAddWeighted(dst, src Tensor, hostRowIDs []int32, hostWeights []float32, devRowIDs, devWeights Tensor, width int) error {
	if len(hostRowIDs) == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_scatter_add_weighted_f32(c.cf(dst), c.cf(src), (*C.int)(&hostRowIDs[0]), (*C.float)(&hostWeights[0]), (*C.int)(unsafe.Pointer(c.cf(devRowIDs))), c.cf(devWeights), C.int(len(hostRowIDs)), C.int(width)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe scatter_add_weighted: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeZero(dst Tensor, count int) error {
	if count <= 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_zero_f32(c.cf(dst), C.size_t(count)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe zero: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeCopySlice(src Tensor, srcOff int, dst Tensor, dstOff, count int) error {
	if count <= 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_copy_slice_f32(c.cf(src), C.size_t(srcOff), c.cf(dst), C.size_t(dstOff), C.size_t(count)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe copy_slice: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeRouteTopK(logits, outIDs, outWeights Tensor, numExperts, topK int, normTopK bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	nt := C.int(0)
	if normTopK {
		nt = 1
	}
	rc := int(C.fcuda_qwen4moe_route_topk_f32(
		c.cf(logits), (*C.int)(unsafe.Pointer(c.cf(outIDs))), c.cf(outWeights),
		C.int(numExperts), C.int(topK), nt))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe route_topk: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KSlabStep(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_moe_q4k_slab_step_f32(
		(*C.uint8_t)(gateSlab), (*C.uint8_t)(upSlab), (*C.uint8_t)(downSlab),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride),
		(*C.int)(unsafe.Pointer(c.cf(dIDs))), c.cf(dWeights), C.int(k),
		c.cf(x), c.cf(out), c.cf(scratchMid), c.cf(scratchDown),
		C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_slab_step: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KSlabPrefillExpert(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride, eid int, dX, dMoEOut, dGatherX, dExpG, dExpU, dExpMid, dExpDown Tensor, hostRowIDs []int32, hostWeights []float32, devRowIDs, devWeights Tensor, inter, hidden int) error {
	k := len(hostRowIDs)
	if k == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_moe_q4k_slab_prefill_expert_f32(
		(*C.uint8_t)(gateSlab), (*C.uint8_t)(upSlab), (*C.uint8_t)(downSlab),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride), C.int(eid),
		c.cf(dX), c.cf(dMoEOut), c.cf(dGatherX),
		c.cf(dExpG), c.cf(dExpU), c.cf(dExpMid), c.cf(dExpDown),
		(*C.int)(&hostRowIDs[0]), (*C.float)(&hostWeights[0]),
		(*C.int)(unsafe.Pointer(c.cf(devRowIDs))), c.cf(devWeights),
		C.int(k), C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_slab_prefill_expert: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeArgmaxF32(logits, dOutIdx Tensor, n int) (int, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var outIdx C.int
	rc := int(C.fcuda_qwen4moe_argmax_f32(c.cf(logits), C.int(n), (*C.int)(unsafe.Pointer(c.cf(dOutIdx))), &outIdx))
	if rc != 0 {
		return 0, fmt.Errorf("cuda qwen4moe argmax: status %d", rc)
	}
	return int(outIdx), nil
}

func (c *cudaBackend) Qwen4MoePLEGateBatch(kNorm, qNorm, vProj, gv Tensor, P, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_ple_gate_batch_f32(c.cf(kNorm), c.cf(qNorm), c.cf(vProj), c.cf(gv), C.int(P), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_gate_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoePLEDilatedConvAddBatch(streams, gv, convIn, convW, convRing Tensor, P, hcDim, convK, dilation, ringLen int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_ple_dilated_conv_add_batch_f32(c.cf(streams), c.cf(gv), c.cf(convIn), c.cf(convW), c.cf(convRing), C.int(P), C.int(hcDim), C.int(convK), C.int(dilation), C.int(ringLen)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe ple_dilated_conv_add_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeAllocMappedHost(bytes int) (unsafe.Pointer, unsafe.Pointer, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var hPtr, dPtr unsafe.Pointer
	rc := int(C.fcuda_qwen4moe_alloc_mapped_host(C.size_t(bytes), &hPtr, &dPtr))
	if rc != 0 {
		return nil, nil, fmt.Errorf("cuda qwen4moe alloc_mapped_host(%d): status %d", bytes, rc)
	}
	return hPtr, dPtr, nil
}

func (c *cudaBackend) Qwen4MoeFreeMappedHost(hostPtr unsafe.Pointer) {
	if hostPtr == nil {
		return
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_free_mapped_host(hostPtr)
}

func (c *cudaBackend) Qwen4MoeLRUInit(numLayers, numExperts, gateStride, upStride, downStride, headroomMiB int) int {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return int(C.fcuda_qwen4moe_lru_init(C.int(numLayers), C.int(numExperts), C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride), C.int(headroomMiB)))
}

func (c *cudaBackend) Qwen4MoeLRUClose() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_lru_close()
}

func (c *cudaBackend) Qwen4MoeLRURegisterLayer(layer int, gMapped, uMapped, dMapped unsafe.Pointer) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_lru_register_layer(C.int(layer), (*C.uint8_t)(gMapped), (*C.uint8_t)(uMapped), (*C.uint8_t)(dMapped))
}

func (c *cudaBackend) Qwen4MoeLRUPromotePending(maxPerStep int) int {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return int(C.fcuda_qwen4moe_lru_promote_pending(C.int(maxPerStep)))
}

func (c *cudaBackend) Qwen4MoeMoEQ4KMappedLRUStep(layer int, gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_moe_q4k_mapped_lru_step_f32(
		C.int(layer),
		(*C.uint8_t)(gateMapped), (*C.uint8_t)(upMapped), (*C.uint8_t)(downMapped),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride),
		(*C.int)(unsafe.Pointer(c.cf(dIDs))), c.cf(dWeights), C.int(k),
		c.cf(x), c.cf(out), c.cf(scratchMid), c.cf(scratchDown),
		C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_mapped_lru_step: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KMappedLRUStepReuseQ8(layer int, gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int, reuseQ8 bool) error {
	return c.Qwen4MoeMoEQ4KMappedLRUStepMode(layer, gateMapped, upMapped, downMapped, gateStride, upStride, downStride, dIDs, dWeights, k, x, out, scratchMid, scratchDown, inter, hidden, reuseQ8, false)
}

func (c *cudaBackend) Qwen4MoeMoEQ4KMappedLRUStepMode(layer int, gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int, dIDs, dWeights Tensor, k int, x, out, scratchMid, scratchDown Tensor, inter, hidden int, reuseQ8, forceScalar bool) error {
	if k <= 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	flags := C.int(0)
	if reuseQ8 {
		flags |= 1
	}
	if forceScalar {
		flags |= 2
	}
	rc := int(C.fcuda_qwen4moe_moe_q4k_mapped_lru_step_ex_f32(
		C.int(layer),
		(*C.uint8_t)(gateMapped), (*C.uint8_t)(upMapped), (*C.uint8_t)(downMapped),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride),
		(*C.int)(unsafe.Pointer(c.cf(dIDs))), c.cf(dWeights), C.int(k),
		c.cf(x), c.cf(out), c.cf(scratchMid), c.cf(scratchDown),
		C.int(inter), C.int(hidden), flags))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_mapped_lru_step_ex: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoePrefillStageBegin(layer int, gMapped, uMapped, dMapped unsafe.Pointer, gStride, uStride, dStride int, hEIDs []int32) bool {
	if len(hEIDs) == 0 {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_prefill_stage_begin(
		C.int(layer), (*C.uint8_t)(gMapped), (*C.uint8_t)(uMapped), (*C.uint8_t)(dMapped),
		C.size_t(gStride), C.size_t(uStride), C.size_t(dStride),
		(*C.int)(&hEIDs[0]), C.int(len(hEIDs))))
	return rc != 0
}

func (c *cudaBackend) Qwen4MoePrefillStageWait() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_prefill_stage_wait())
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe prefill_stage_wait: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) cfOff(t Tensor, elemOff int) *C.float {
	return (*C.float)(unsafe.Pointer(uintptr(unsafe.Pointer(c.cf(t))) + uintptr(elemOff)*4))
}

func (c *cudaBackend) Qwen4MoeGDNStepAt(qkvz, ba Tensor, qkvzOff, baOff int, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor, coreOff int, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	tv := C.int(0)
	if tiledVHeads {
		tv = 1
	}
	rc := int(C.fcuda_qwen4moe_gdn_step_f32(
		c.cfOff(qkvz, qkvzOff), c.cfOff(ba, baOff), c.cf(convW), c.cf(aLog), c.cf(dtBias), c.cf(normW),
		c.cf(convRing), c.cf(convOut), c.cf(recState), c.cfOff(coreOut, coreOff),
		C.int(nKHeads), C.int(nVHeads), C.int(kDim), C.int(vDim), C.int(convK), C.int(ringLen), C.float(eps), tv))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe gdn_step_at: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAStepAt(qRaw, kIn, vIn Tensor, qOff, kvOff int, qNormW, kNormW, qBuf, gateBuf, kCache, vCache, attnOut Tensor, outOff int, nHeads, nKVHeads, headDim, rotaryDim int, theta float64, posT, posH, posW, secH, secW, curPos, maxPos int, eps float32, gain1p, outputGate bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var qnp, knp, gbp *C.float
	if qNormW.buf != nil {
		qnp = c.cf(qNormW)
	}
	if kNormW.buf != nil {
		knp = c.cf(kNormW)
	}
	if gateBuf.buf != nil {
		gbp = c.cf(gateBuf)
	}
	g1 := C.int(0)
	if gain1p {
		g1 = 1
	}
	og := C.int(0)
	if outputGate {
		og = 1
	}
	rc := int(C.fcuda_qwen4moe_qsa_step_f32(
		c.cfOff(qRaw, qOff), c.cfOff(kIn, kvOff), c.cfOff(vIn, kvOff), qnp, knp,
		c.cf(qBuf), gbp, c.cf(kCache), c.cf(vCache), c.cfOff(attnOut, outOff),
		C.int(nHeads), C.int(nKVHeads), C.int(headDim), C.int(rotaryDim), C.double(theta),
		C.int(posT), C.int(posH), C.int(posW), C.int(secH), C.int(secW),
		C.int(curPos), C.int(maxPos), C.float(eps), g1, og))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_step_at: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeArgmaxAt(logits Tensor, off int, dOutIdx Tensor, n int) (int, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var outIdx C.int
	rc := int(C.fcuda_qwen4moe_argmax_f32(c.cfOff(logits, off), C.int(n), (*C.int)(unsafe.Pointer(c.cf(dOutIdx))), &outIdx))
	if rc != 0 {
		return 0, fmt.Errorf("cuda qwen4moe argmax_at: status %d", rc)
	}
	return int(outIdx), nil
}

func (c *cudaBackend) Qwen4MoeRouteTopKBatch(dLogits Tensor, hOutIDs []int32, hOutW []float32, P, nExperts, topK int, normTopK bool) error {
	if P <= 0 || topK <= 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	nt := C.int(0)
	if normTopK {
		nt = 1
	}
	rc := int(C.fcuda_qwen4moe_route_topk_batch_f32(
		c.cf(dLogits), (*C.int)(&hOutIDs[0]), (*C.float)(&hOutW[0]),
		C.int(P), C.int(nExperts), C.int(topK), nt))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe route_topk_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KPrefillLayer(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride int, hEIDs, hOffsets, hRowIDs, hTokM []int32, hTokW []float32, dX, dMoEOut Tensor, P, topK, inter, hidden int) error {
	if len(hEIDs) == 0 || len(hRowIDs) == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_moe_q4k_prefill_layer_f32(
		(*C.uint8_t)(gateSlab), (*C.uint8_t)(upSlab), (*C.uint8_t)(downSlab),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride),
		(*C.int)(&hEIDs[0]), C.int(len(hEIDs)),
		(*C.int)(&hOffsets[0]), (*C.int)(&hRowIDs[0]),
		(*C.int)(&hTokM[0]), (*C.float)(&hTokW[0]),
		c.cf(dX), c.cf(dMoEOut),
		C.int(P), C.int(topK), C.int(len(hRowIDs)), C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_prefill_layer: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KPrefillStagedExpert(gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride, eid int, dX, dMoEOut, dGatherX, dExpG, dExpU, dExpMid, dExpDown Tensor, hostRowIDs []int32, hostWeights []float32, devRowIDs, devWeights Tensor, inter, hidden int) error {
	if len(hostRowIDs) == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_moe_q4k_prefill_staged_expert_f32(
		(*C.uint8_t)(gateSlab), (*C.uint8_t)(upSlab), (*C.uint8_t)(downSlab),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride), C.int(eid),
		c.cf(dX), c.cf(dMoEOut), c.cf(dGatherX),
		c.cf(dExpG), c.cf(dExpU), c.cf(dExpMid), c.cf(dExpDown),
		(*C.int)(&hostRowIDs[0]), (*C.float)(&hostWeights[0]),
		(*C.int)(unsafe.Pointer(c.cf(devRowIDs))), c.cf(devWeights),
		C.int(len(hostRowIDs)), C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_prefill_staged_expert: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGraphReset() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_graph_reset()
}

func (c *cudaBackend) Qwen4MoeGraphBeginCapture() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := int(C.fcuda_qwen4moe_graph_begin_capture()); rc != 0 {
		return fmt.Errorf("cuda qwen4moe graph_begin_capture: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGraphEndCapture() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := int(C.fcuda_qwen4moe_graph_end_capture()); rc != 0 {
		return fmt.Errorf("cuda qwen4moe graph_end_capture: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGraphReplay(curPos, posT, posH, posW, plePos int, dOutIdx Tensor) (int, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var out C.int
	rc := int(C.fcuda_qwen4moe_graph_replay(
		C.int(curPos), C.int(posT), C.int(posH), C.int(posW), C.int(plePos),
		(*C.int)(unsafe.Pointer(c.cf(dOutIdx))), &out))
	if rc != 0 {
		return 0, fmt.Errorf("cuda qwen4moe graph_replay: status %d", rc)
	}
	return int(out), nil
}

func (c *cudaBackend) Qwen4MoeGroupedRMSNormQ8(x, w, y, qScratch Tensor, hcCount, hidden int, eps float32, gain1p bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var wp *C.float
	if w.buf != nil {
		wp = c.cf(w)
	}
	g1 := C.int(0)
	if gain1p {
		g1 = 1
	}
	if rc := int(C.fcuda_qwen4moe_grouped_rmsnorm_q8_f32(c.cf(x), wp, c.cf(y), unsafe.Pointer(c.cf(qScratch)), C.int(hcCount), C.int(hidden), C.float(eps), g1)); rc != 0 {
		return fmt.Errorf("cuda qwen4moe grouped_rmsnorm_q8: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMHCCollapseQ8(normed, upOut, collapsed, qScratch Tensor, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := int(C.fcuda_qwen4moe_mhc_collapse_q8_f32(c.cf(normed), c.cf(upOut), c.cf(collapsed), unsafe.Pointer(c.cf(qScratch)), C.int(hcCount), C.int(hidden))); rc != 0 {
		return fmt.Errorf("cuda qwen4moe mhc_collapse_q8: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeSiLUScaleSliceQ8(src, dst, qScratch Tensor, n int, scale float32) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := int(C.fcuda_qwen4moe_silu_scale_slice_q8_f32(c.cf(src), c.cf(dst), unsafe.Pointer(c.cf(qScratch)), C.int(n), C.float(scale))); rc != 0 {
		return fmt.Errorf("cuda qwen4moe silu_scale_slice_q8: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeAllocZeroF32(shape []int, class MemoryClass, site string) (Tensor, error) {
	n := 1
	for _, d := range shape {
		if d <= 0 {
			return Tensor{}, fmt.Errorf("cuda qwen4moe alloc_zero_f32: non-positive dim %d", d)
		}
		n *= d
	}
	nbytes := n * F32.Bytes()
	cudaMu.Lock()
	defer cudaMu.Unlock()
	buf, err := c.dallocDeviceClass(nbytes, class, site)
	if err != nil {
		cls, siteID := cudaAllocTag(class, site, false)
		p := C.fcuda_malloc_managed_tagged(C.size_t(nbytes), cls, siteID)
		if p == nil {
			return Tensor{}, err
		}
		buf = &cudaBuf{ptr: unsafe.Pointer(p), n: nbytes, class: class, managed: true}
	}
	t := makeTensor(c, F32, RowMajor, append([]int(nil), shape...), nil, buf)
	if rc := int(C.fcuda_qwen4moe_zero_f32(c.cf(t), C.size_t(n))); rc != 0 {
		c.cudaFreeLocked(t)
		return Tensor{}, fmt.Errorf("cuda qwen4moe alloc_zero_f32 zero: status %d", rc)
	}
	return t, nil
}

var _ Qwen4MoeZeroAllocOps = (*cudaBackend)(nil)
var _ Qwen4MoeMappedLRUFastOps = (*cudaBackend)(nil)
