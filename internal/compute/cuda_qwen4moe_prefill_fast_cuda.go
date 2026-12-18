//go:build cuda && cgo

package compute

/* #include "cuda_backend.h" */
import "C"

import (
	"fmt"
	"unsafe"
)

func (c *cudaBackend) Qwen4MoeQSAEnsureFlashScratch(nHeads, headDim, maxPanel, maxPos int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_qsa_ensure_flash_scratch(C.int(nHeads), C.int(headDim), C.int(maxPanel), C.int(maxPos)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_ensure_flash_scratch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAPrefillFlashF32(
	qRaw, kIn, vIn, qNormW, kNormW, qBufBatch, gateBufBatch, kCache, vCache, attnOut Tensor,
	P, nHeads, nKVHeads, headDim, rotaryDim int, theta float64,
	pos0, curPos0, maxPos int, eps float32, gain1p, outputGate bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var qnp, knp, gbp *C.float
	if qNormW.buf != nil {
		qnp = c.cf(qNormW)
	}
	if kNormW.buf != nil {
		knp = c.cf(kNormW)
	}
	if gateBufBatch.buf != nil {
		gbp = c.cf(gateBufBatch)
	}
	gp, og := C.int(0), C.int(0)
	if gain1p {
		gp = 1
	}
	if outputGate {
		og = 1
	}
	rc := int(C.fcuda_qwen4moe_qsa_prefill_flash_f32(
		c.cf(qRaw), c.cf(kIn), c.cf(vIn), qnp, knp,
		c.cf(qBufBatch), gbp, c.cf(kCache), c.cf(vCache), c.cf(attnOut),
		C.int(P), C.int(nHeads), C.int(nKVHeads), C.int(headDim), C.int(rotaryDim),
		C.double(theta), C.int(pos0), C.int(curPos0), C.int(maxPos), C.float(eps), gp, og))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_prefill_flash_f32: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAIndexerSplitQK(qkBatch, qOut, kOut Tensor, P, qDim, kDim int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_qsa_indexer_split_qk_f32(
		c.cf(qkBatch), c.cf(qOut), c.cf(kOut), C.int(P), C.int(qDim), C.int(kDim)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_indexer_split_qk: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAIndexerPrefill(
	idxKBatch, kNormW, rawIdxKCache, poolKCache Tensor,
	P, curPos0, ratio, idxHDim, rotaryDim int, theta float64, eps float32, gain1p bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var knp *C.float
	if kNormW.buf != nil {
		knp = c.cf(kNormW)
	}
	gp := C.int(0)
	if gain1p {
		gp = 1
	}
	rc := int(C.fcuda_qwen4moe_qsa_indexer_prefill_f32(
		c.cf(idxKBatch), knp, c.cf(rawIdxKCache), c.cf(poolKCache),
		C.int(P), C.int(curPos0), C.int(ratio), C.int(idxHDim), C.int(rotaryDim),
		C.double(theta), C.float(eps), gp))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_indexer_prefill: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeQSAPrefillSparseMMAF32(
	qRaw, kIn, vIn, qNormW, kNormW, qBufBatch, gateBufBatch, kCache, vCache, attnOut,
	idxQBatch, idxQNormW, poolKCache Tensor,
	P, nHeads, nKVHeads, headDim, rotaryDim int, theta float64,
	pos0, curPos0, maxPos int, eps float32, gain1p, outputGate bool,
	idxNHeads, idxHDim, idxRotaryDim int, idxTheta float64, ratio, budget int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var qnp, knp, gbp, iqnp *C.float
	if qNormW.buf != nil {
		qnp = c.cf(qNormW)
	}
	if kNormW.buf != nil {
		knp = c.cf(kNormW)
	}
	if gateBufBatch.buf != nil {
		gbp = c.cf(gateBufBatch)
	}
	if idxQNormW.buf != nil {
		iqnp = c.cf(idxQNormW)
	}
	gp, og := C.int(0), C.int(0)
	if gain1p {
		gp = 1
	}
	if outputGate {
		og = 1
	}
	rc := int(C.fcuda_qwen4moe_qsa_prefill_sparse_mma_f32(
		c.cf(qRaw), c.cf(kIn), c.cf(vIn), qnp, knp,
		c.cf(qBufBatch), gbp, c.cf(kCache), c.cf(vCache), c.cf(attnOut),
		c.cf(idxQBatch), iqnp, c.cf(poolKCache),
		C.int(P), C.int(nHeads), C.int(nKVHeads), C.int(headDim), C.int(rotaryDim),
		C.double(theta), C.int(pos0), C.int(curPos0), C.int(maxPos), C.float(eps), gp, og,
		C.int(idxNHeads), C.int(idxHDim), C.int(idxRotaryDim), C.double(idxTheta), C.int(ratio), C.int(budget)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe qsa_prefill_sparse_mma_f32: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeGDNPrefillChunked(
	qkvz, ba, convW, aLog, dtBias, normW, convRing, convOut, recState, coreOut Tensor,
	P, nKHeads, nVHeads, kDim, vDim, convK, ringLen int, eps float32, tiledVHeads bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var crp, cop *C.float
	if convRing.buf != nil {
		crp = c.cf(convRing)
	}
	if convOut.buf != nil {
		cop = c.cf(convOut)
	}
	tv := C.int(0)
	if tiledVHeads {
		tv = 1
	}
	rc := int(C.fcuda_qwen4moe_gdn_prefill_chunked_f32(
		c.cf(qkvz), c.cf(ba), c.cf(convW), c.cf(aLog), c.cf(dtBias), c.cf(normW),
		crp, cop, c.cf(recState), c.cf(coreOut),
		C.int(P), C.int(nKHeads), C.int(nVHeads), C.int(kDim), C.int(vDim),
		C.int(convK), C.int(ringLen), C.float(eps), tv))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe gdn_prefill_chunked: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KSlabPrefillGrouped(
	gateSlab, upSlab, downSlab unsafe.Pointer, gateStride, upStride, downStride int,
	dGateLogits, dX, dMoEOut Tensor,
	P, numExperts, topK int, normTopK bool, inter, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	nt := C.int(0)
	if normTopK {
		nt = 1
	}
	rc := int(C.fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32(
		(*C.uint8_t)(gateSlab), (*C.uint8_t)(upSlab), (*C.uint8_t)(downSlab),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride),
		c.cf(dGateLogits), c.cf(dX), c.cf(dMoEOut),
		C.int(P), C.int(numExperts), C.int(topK), nt, C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_slab_prefill_grouped: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KPtrsPrefillGrouped(
	dGatePtrs, dUpPtrs, dDownPtrs unsafe.Pointer,
	dGateLogits, dX, dMoEOut Tensor,
	P, numExperts, topK int, normTopK bool, inter, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	nt := C.int(0)
	if normTopK {
		nt = 1
	}
	rc := int(C.fcuda_qwen4moe_moe_q4k_ptrs_prefill_grouped_f32(
		dGatePtrs, dUpPtrs, dDownPtrs,
		c.cf(dGateLogits), c.cf(dX), c.cf(dMoEOut),
		C.int(P), C.int(numExperts), C.int(topK), nt, C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_ptrs_prefill_grouped: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMoEQ4KMappedLRUBatch(
	layer int,
	gateMapped, upMapped, downMapped unsafe.Pointer, gateStride, upStride, downStride int,
	dGateLogits, dX, dMoEOut Tensor,
	P, numExperts, topK int, normTopK bool, inter, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	nt := C.int(0)
	if normTopK {
		nt = 1
	}
	rc := int(C.fcuda_qwen4moe_moe_q4k_mapped_lru_batch_f32(
		C.int(layer),
		(*C.uint8_t)(gateMapped), (*C.uint8_t)(upMapped), (*C.uint8_t)(downMapped),
		C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride),
		c.cf(dGateLogits), c.cf(dX), c.cf(dMoEOut),
		C.int(P), C.int(numExperts), C.int(topK), nt, C.int(inter), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe moe_q4k_mapped_lru_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchInit(numExperts, gateStride, upStride, downStride int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_layer_prefetch_init(
		C.int(numExperts), C.size_t(gateStride), C.size_t(upStride), C.size_t(downStride)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe layer_prefetch_init: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchClose() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_qwen4moe_layer_prefetch_close()
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchBegin(bufIdx int, gMapped, uMapped, dMapped unsafe.Pointer) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_layer_prefetch_begin(
		C.int(bufIdx), (*C.uint8_t)(gMapped), (*C.uint8_t)(uMapped), (*C.uint8_t)(dMapped)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe layer_prefetch_begin: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchBeginLRU(bufIdx, layer int, gMapped, uMapped, dMapped unsafe.Pointer) (bool, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_layer_prefetch_begin_lru(
		C.int(bufIdx), C.int(layer), (*C.uint8_t)(gMapped), (*C.uint8_t)(uMapped), (*C.uint8_t)(dMapped)))
	if rc == 1 {
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("cuda qwen4moe layer_prefetch_begin_lru: status %d", rc)
	}
	return true, nil
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchWait(bufIdx int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_layer_prefetch_wait(C.int(bufIdx)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe layer_prefetch_wait: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchMarkDone(bufIdx int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_layer_prefetch_mark_done(C.int(bufIdx)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe layer_prefetch_mark_done: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchSlabs(bufIdx int) (unsafe.Pointer, unsafe.Pointer, unsafe.Pointer, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var gPtr, uPtr, dPtr *C.uint8_t
	rc := int(C.fcuda_qwen4moe_layer_prefetch_slabs(C.int(bufIdx), &gPtr, &uPtr, &dPtr))
	if rc != 0 {
		return nil, nil, nil, fmt.Errorf("cuda qwen4moe layer_prefetch_slabs: status %d", rc)
	}
	return unsafe.Pointer(gPtr), unsafe.Pointer(uPtr), unsafe.Pointer(dPtr), nil
}

func (c *cudaBackend) Qwen4MoeLayerPrefillPrefetchPtrs(bufIdx int) (unsafe.Pointer, unsafe.Pointer, unsafe.Pointer, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var gPtr, uPtr, dPtr unsafe.Pointer
	rc := int(C.fcuda_qwen4moe_layer_prefetch_ptrs(C.int(bufIdx), &gPtr, &uPtr, &dPtr))
	if rc != 0 {
		return nil, nil, nil, fmt.Errorf("cuda qwen4moe layer_prefetch_ptrs: status %d", rc)
	}
	return gPtr, uPtr, dPtr, nil
}

func (c *cudaBackend) Qwen4MoeRouteTopKDevBatch(dLogits, dOutIDs, dOutW Tensor, P, numExperts, topK int, normTopK bool) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	nt := C.int(0)
	if normTopK {
		nt = 1
	}
	rc := int(C.fcuda_qwen4moe_route_topk_dev_batch_f32(
		c.cf(dLogits), (*C.int)(c.cptr(dOutIDs)), c.cf(dOutW),
		C.int(P), C.int(numExperts), C.int(topK), nt))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe route_topk_dev_batch: status %d", rc)
	}
	return nil
}

func (c *cudaBackend) Qwen4MoeMatMulBatchPrefill(w, x, y, actF16Scratch Tensor, P int, reuseF16 bool) error {
	if P <= 1 {
		return c.Qwen4MoeMatMulInto(w, x, y, Tensor{}, P, false)
	}
	out, in := w.Shape[0], w.Shape[1]
	switch w.Dtype {
	case Q8_0:
		cudaMu.Lock()
		defer cudaMu.Unlock()
		wb := c.cudaBufForSubmit(w)
		rq := C.int(0)
		if reuseF16 {
			rq = 1
		}
		rc := int(C.fcuda_qwen4moe_q8_matmul_prefill_reuse_f32(
			(*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x), c.cf(y),
			C.int(out), C.int(in), C.int(P), C.int(w.Quant.Block), rq))
		if rc != 0 {
			return fmt.Errorf("cuda qwen4moe q8_matmul_prefill: status %d", rc)
		}
		return nil
	case F32:
		cudaMu.Lock()
		defer cudaMu.Unlock()
		if P >= 8 {
			rc := int(C.fcuda_qwen4moe_f32_matmul_tc_f32(c.cf(w), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P)))
			if rc != 0 {
				return fmt.Errorf("cuda qwen4moe f32_matmul_tc: status %d", rc)
			}
			return nil
		}
		C.fcuda_matmul_f32(c.cf(w), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P))
		return nil
	case F16:
		cudaMu.Lock()
		defer cudaMu.Unlock()
		if actF16Scratch.buf != nil && actF16Scratch.Numel()*2 >= P*in {
			if !reuseF16 {
				if rc := int(C.fcuda_qwen4moe_cast_f32_to_f16(c.cf(x), c.cptr(actF16Scratch), C.int(P*in))); rc != 0 {
					return fmt.Errorf("cuda qwen4moe cast_f32_to_f16: status %d", rc)
				}
			}
			rc := int(C.fcuda_qwen4moe_matmul_f16_act_f32(
				c.cptr(w), c.cptr(actF16Scratch), c.cf(y), C.int(out), C.int(in), C.int(P), colMajorFlag(w)))
			if rc != 0 {
				return fmt.Errorf("cuda qwen4moe matmul_f16_act: status %d", rc)
			}
			return nil
		}
		C.fcuda_matmul_f16(c.cptr(w), c.cf(x), c.cf(y), C.int(out), C.int(in), C.int(P), colMajorFlag(w))
		return nil
	default:
		return c.Qwen4MoeMatMulInto(w, x, y, Tensor{}, P, false)
	}
}

func (c *cudaBackend) Qwen4MoeBroadcastStreamsBatch(embed, streams Tensor, P, hcCount, hidden int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := int(C.fcuda_qwen4moe_broadcast_streams_batch_f32(
		c.cf(embed), c.cf(streams), C.int(P), C.int(hcCount), C.int(hidden)))
	if rc != 0 {
		return fmt.Errorf("cuda qwen4moe broadcast_streams_batch: status %d", rc)
	}
	return nil
}

var _ Qwen4MoePrefillBroadcastOps = (*cudaBackend)(nil)
var _ Qwen4MoeMappedLRUBatchOps = (*cudaBackend)(nil)
var _ Qwen4MoeLayerPrefetchLRUOps = (*cudaBackend)(nil)
