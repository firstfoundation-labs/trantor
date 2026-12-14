//go:build cuda && cgo

package compute

// #include "cuda_backend.h"
import "C"

import (
	"math"
	"runtime"
	"sync/atomic"
	"unsafe"
)

var (
	_ WarpBitonicTop20Backend  = (*cudaBackend)(nil)
	_ SpeculativeAcceptBackend = (*cudaBackend)(nil)
)

func (c *cudaBackend) SampleWarpBitonicTop20(logits Tensor, topK int, temp, minP, topP float32) (DraftDistribution, bool, error) {
	var dist DraftDistribution
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cudaMu.Lock()
	defer cudaMu.Unlock()

	if err := c.faultLatch.Admit("sampling-warp-bitonic-top20"); err != nil {
		return dist, false, &CUDAOpError{Op: "SampleWarpBitonicTop20", Site: "state", Msg: "backend latched", Err: err}
	}
	if logits.Backend() != c || logits.Dtype != F32 || logits.Layout != RowMajor || logits.Quant != nil {
		return dist, false, nil
	}
	if topK <= 0 {
		topK = SamplingBitonicDefaultK
	}
	if topK > SamplingBitonicMaxK || len(logits.Shape) == 0 {
		return dist, false, nil
	}
	vocab := 1
	for _, dim := range logits.Shape {
		if dim <= 0 || dim > math.MaxInt32/vocab {
			return dist, false, nil
		}
		vocab *= dim
	}
	b, ok := logits.buf.(*cudaBuf)
	if !ok || b == nil || b.ptr == nil || b.n < vocab*4 || b.device != 0 || b.managed {
		return dist, false, nil
	}
	scratch, err := c.dallocDeviceOnlyClass(int(unsafe.Sizeof(C.fcuda_draft_distribution_t{})), MemoryScratchpad, "sampling-bitonic-dist")
	if err != nil {
		return dist, false, &CUDAOpError{Op: "SampleWarpBitonicTop20", Site: "alloc", Msg: "scratch alloc failed", Err: err}
	}
	defer func() {
		_ = C.fcuda_sampling_candidates_release(scratch.ptr)
	}()

	var nativeDist C.fcuda_draft_distribution_t
	rc := int(C.fcuda_sampling_warp_bitonic_top20(
		(*C.float)(b.ptr), C.int(vocab), C.int(topK), C.float(temp), C.float(minP), C.float(topP),
		scratch.ptr, unsafe.Pointer(&nativeDist),
	))
	runtime.KeepAlive(logits)
	if rc != 0 {
		c.faultLatch.Observe(DeviceFaultExecution, "sampling-warp-bitonic-top20", rc)
		return dist, true, &CUDAOpError{Op: "SampleWarpBitonicTop20", Site: "exec", Code: rc, Msg: "warp bitonic kernel failed"}
	}
	atomic.AddUint64(&c.fenceGen, 1)

	dist.Vocab = vocab
	dist.Count = int(nativeDist.count)
	dist.GreedyID = int32(nativeDist.greedy_id)
	dist.MaxLogit = float32(nativeDist.max_logit)
	dist.TotalExpSum = float32(nativeDist.total_exp_sum)
	dist.RetainedMass = float32(nativeDist.retained_mass)
	dist.Flags = uint32(nativeDist.flags)
	for i := 0; i < dist.Count && i < SamplingBitonicMaxK; i++ {
		dist.IDs[i] = int32(nativeDist.ids[i])
		dist.Probs[i] = float32(nativeDist.probs[i])
	}
	return dist, true, nil
}

func (c *cudaBackend) SpeculativeAcceptRound(req SpeculativeAcceptInput) (SpeculativeAcceptResult, bool, error) {
	var res SpeculativeAcceptResult
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cudaMu.Lock()
	defer cudaMu.Unlock()

	if err := c.faultLatch.Admit("speculative-accept-round"); err != nil {
		return res, false, &CUDAOpError{Op: "SpeculativeAcceptRound", Site: "state", Msg: "backend latched", Err: err}
	}
	if req.TargetLogits.Backend() != c || req.TargetLogits.Dtype != F32 || req.TargetLogits.Layout != RowMajor {
		return res, false, nil
	}
	nDraft := len(req.DraftTokens)
	vocab := req.Vocab
	if vocab <= 0 && len(req.TargetLogits.Shape) >= 2 {
		vocab = req.TargetLogits.Shape[len(req.TargetLogits.Shape)-1]
	}
	b, ok := req.TargetLogits.buf.(*cudaBuf)
	if !ok || b == nil || b.ptr == nil || vocab <= 0 || b.n < (nDraft+1)*vocab*4 {
		return res, false, nil
	}

	wsBytes := int(C.fcuda_speculative_accept_workspace_bytes(C.int(nDraft)))
	ws, err := c.dallocDeviceOnlyClass(wsBytes, MemoryScratchpad, "spec-accept-ws")
	if err != nil {
		return res, false, &CUDAOpError{Op: "SpeculativeAcceptRound", Site: "alloc-ws", Msg: "workspace alloc failed", Err: err}
	}
	defer C.fcuda_free(ws.ptr)

	draftSlots := max(1, nDraft)
	metaBytes := (draftSlots + SamplingBitonicMaxK*draftSlots + 5 + (nDraft + 1)) * 4
	devMeta, err := c.dallocDeviceOnlyClass(metaBytes, MemoryScratchpad, "spec-accept-meta")
	if err != nil {
		return res, false, &CUDAOpError{Op: "SpeculativeAcceptRound", Site: "alloc-meta", Msg: "meta alloc failed", Err: err}
	}
	defer C.fcuda_free(devMeta.ptr)

	draftTopBytes := SamplingBitonicMaxK * draftSlots * 4
	devTopProbs, err := c.dallocDeviceOnlyClass(draftTopBytes, MemoryScratchpad, "spec-accept-probs")
	if err != nil {
		return res, false, &CUDAOpError{Op: "SpeculativeAcceptRound", Site: "alloc-probs", Msg: "probs alloc failed", Err: err}
	}
	defer C.fcuda_free(devTopProbs.ptr)

	metaWords := make([]int32, draftSlots+SamplingBitonicMaxK*draftSlots+5+(nDraft+1))
	for i := 0; i < nDraft; i++ {
		metaWords[i] = req.DraftTokens[i]
	}
	topProbsHost := make([]float32, SamplingBitonicMaxK*draftSlots)
	topIDsBase := draftSlots
	for i := 0; i < nDraft && i < len(req.DraftDists); i++ {
		d := req.DraftDists[i]
		for j := 0; j < SamplingBitonicMaxK; j++ {
			if j < d.Count {
				metaWords[topIDsBase+i*SamplingBitonicMaxK+j] = d.IDs[j]
				topProbsHost[i*SamplingBitonicMaxK+j] = d.Probs[j]
			} else {
				metaWords[topIDsBase+i*SamplingBitonicMaxK+j] = -1
			}
		}
	}
	scalarBase := draftSlots + SamplingBitonicMaxK*draftSlots
	metaWords[scalarBase] = int32(req.Position)

	if C.fcuda_h2d_checked(devMeta.ptr, unsafe.Pointer(&metaWords[0]), C.size_t(len(metaWords)*4)) != 0 ||
		C.fcuda_h2d_checked(devTopProbs.ptr, unsafe.Pointer(&topProbsHost[0]), C.size_t(len(topProbsHost)*4)) != 0 {
		return res, true, &CUDAOpError{Op: "SpeculativeAcceptRound", Site: "h2d", Msg: "meta upload failed"}
	}

	dDraftTokens := (*C.int32_t)(devMeta.ptr)
	dDraftTopIds := (*C.int32_t)(unsafe.Add(devMeta.ptr, topIDsBase*4))
	dPos := (*C.int32_t)(unsafe.Add(devMeta.ptr, scalarBase*4))
	dOutKeep := (*C.int32_t)(unsafe.Add(devMeta.ptr, (scalarBase+1)*4))
	dOutAcc := (*C.int32_t)(unsafe.Add(devMeta.ptr, (scalarBase+2)*4))
	dOutAnchor := (*C.int32_t)(unsafe.Add(devMeta.ptr, (scalarBase+3)*4))
	dOutEmitted := (*C.int32_t)(unsafe.Add(devMeta.ptr, (scalarBase+5)*4))

	rc := int(C.fcuda_speculative_accept_round(
		(*C.float)(b.ptr), dDraftTokens, dDraftTopIds, (*C.float)(devTopProbs.ptr),
		C.int(vocab), C.int(nDraft), C.int(SamplingBitonicMaxK), C.float(req.Temp), C.uint64_t(req.Seed),
		dPos, dOutKeep, dOutAcc, dOutAnchor, dOutEmitted, ws.ptr,
	))
	runtime.KeepAlive(req.TargetLogits)
	if rc != 0 {
		return res, true, &CUDAOpError{Op: "SpeculativeAcceptRound", Site: "exec", Code: rc, Msg: "speculative accept kernel failed"}
	}
	if C.fcuda_d2h_checked(unsafe.Pointer(&metaWords[0]), devMeta.ptr, C.size_t(len(metaWords)*4)) != 0 {
		return res, true, &CUDAOpError{Op: "SpeculativeAcceptRound", Site: "d2h", Msg: "meta readback failed"}
	}
	atomic.AddUint64(&c.fenceGen, 1)

	keep := int(metaWords[scalarBase+1])
	acc := int(metaWords[scalarBase+2])
	anchor := metaWords[scalarBase+3]
	nextPos := int64(metaWords[scalarBase])
	emitted := make([]int32, keep)
	copy(emitted, metaWords[scalarBase+5:scalarBase+5+keep])
	return SpeculativeAcceptResult{
		Accepted:   acc,
		Keep:       keep,
		NextPos:    nextPos,
		NextAnchor: anchor,
		Emitted:    emitted,
	}, true, nil
}
