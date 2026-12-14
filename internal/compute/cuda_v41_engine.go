//go:build cuda && cgo

// SPDX-License-Identifier: Apache-2.0

package compute

/*
#include <stdint.h>
#include <stdlib.h>
#include "cuda_backend.h"
extern int fcuda_v41_fp4_native_probe(void);
typedef int (*trantor_v41_tiered_moe_fn)(void *ctx, int layer_idx, int num_tokens, int top_k, float *x_host, int *topk_ids, float *topk_wts, float *out_host, int *out_has_gpu, int *out_has_cpu);
extern int trantor_v41_cuda_engine_alloc_l1_arena(trantor_v41_cuda_engine *eng, size_t arena_bytes, size_t slot_bytes);
extern int trantor_v41_cuda_engine_upload_l1_slot(trantor_v41_cuda_engine *eng, int64_t device_offset, const uint8_t *packed_host, size_t packed_bytes);
extern int trantor_v41_cuda_engine_run_l1_expert(trantor_v41_cuda_engine *eng, int64_t dev_off_w1, int64_t dev_off_w3, int64_t dev_off_w2, int dt1, int dt3, int dt2, const int *token_indices, const float *token_weights, int num_active);
extern int trantor_v41_cuda_engine_run_hostiq_expert(trantor_v41_cuda_engine *eng, const uint8_t *w1_raw, const uint8_t *w3_raw, const uint8_t *w2_raw, int fmt_w1, int fmt_w3, int fmt_w2, int64_t rb_w1, int64_t rb_w3, int64_t rb_w2, const int *token_indices, const float *token_weights, int num_active);
extern int trantor_v41_cuda_engine_register_tiered_moe(trantor_v41_cuda_engine *eng, trantor_v41_tiered_moe_fn fn, void *ctx);
extern int fakV41GoTieredMoETrampoline(void *ctx, int layer_idx, int num_tokens, int top_k, float *x_host, int *topk_ids, float *topk_wts, float *out_host, int *out_has_gpu, int *out_has_cpu);
extern int trantor_v41_cuda_engine_create_range(const struct trantor_v41_engine_cfg *cfg, int start_layer, int end_layer, int skip_prefill_stage, trantor_v41_cuda_engine **out_engine);
extern int trantor_v41_cuda_engine_run_layer_range(
	trantor_v41_cuda_engine *eng,
	int slot,
	int start_layer,
	int end_layer,
	int num_tokens,
	int start_pos,
	const float *h_s0_in, const float *h_s1_in, const float *h_s2_in, const float *h_s3_in,
	const float *h_carry_pre_in,
	float *h_s0_out, float *h_s1_out, float *h_s2_out, float *h_s3_out,
	float *h_carry_pre_out);
extern int trantor_v41_cuda_engine_export_kv_rows(
	trantor_v41_cuda_engine *eng,
	int slot,
	int layer_idx,
	int row_start,
	int num_rows,
	float *h_kv_out,
	float *h_idx_k_out);
extern int trantor_v41_cuda_engine_import_kv_rows(
	trantor_v41_cuda_engine *eng,
	int slot,
	int layer_idx,
	int row_start,
	int num_rows,
	const float *h_kv_in,
	const float *h_idx_k_in);
*/
import "C"

import (
	"fmt"
	"sync"
	"unsafe"

	_ "firstfoundation.si/trantor/internal/compute/hostiq"
)

func CUDAV41EngineAvailable() bool { return true }

func CUDAV41FP4NativeAvailable() bool { return C.fcuda_v41_fp4_native_probe() == 1 }

type CUDAV41Engine struct {
	mu       sync.Mutex
	l1Mu     sync.Mutex
	hostIQMu sync.Mutex
	ptr      *C.trantor_v41_cuda_engine
	cfg      CUDAV41EngineConfig
}

func NewCUDAV41Engine(cfg CUDAV41EngineConfig) (*CUDAV41Engine, error) {
	if cfg.NumLayers <= 0 || cfg.NumLayers > cudaV41MaxLayers {
		return nil, fmt.Errorf("cuda v41 engine: invalid num_layers %d", cfg.NumLayers)
	}
	var ccfg C.struct_trantor_v41_engine_cfg
	ccfg.num_layers = C.int(cfg.NumLayers)
	ccfg.hidden_size = C.int(cfg.HiddenSize)
	ccfg.vocab_size = C.int(cfg.VocabSize)
	ccfg.num_heads = C.int(cfg.NumHeads)
	ccfg.head_dim = C.int(cfg.HeadDim)
	ccfg.q_lora_rank = C.int(cfg.QLoraRank)
	ccfg.kv_lora_rank = C.int(cfg.KVLoraRank)
	ccfg.rope_dim = C.int(cfg.RopeDim)
	ccfg.o_groups = C.int(cfg.OGroups)
	ccfg.o_lora_rank = C.int(cfg.OLoraRank)
	ccfg.index_heads = C.int(cfg.IndexHeads)
	ccfg.index_head_dim = C.int(cfg.IndexHeadDim)
	ccfg.index_top_k = C.int(cfg.IndexTopK)
	ccfg.weight_dtype = C.int(cfg.WeightDtype)
	ccfg.kv_quant_dtype = C.int(cfg.KVQuantDtype)
	ccfg.num_experts = C.int(cfg.NumExperts)
	ccfg.top_k = C.int(cfg.TopK)
	ccfg.moe_inter_size = C.int(cfg.MoEInterSize)
	ccfg.shared_inter_size = C.int(cfg.SharedInterSize)
	ccfg.hc_mult = C.int(cfg.HCMult)
	ccfg.hc_sinkhorn_iters = C.int(cfg.HCSinkhornIters)
	ccfg.hc_eps = C.float(cfg.HCEps)
	ccfg.rms_norm_eps = C.float(cfg.RMSNormEps)
	ccfg.rope_theta = C.float(cfg.RopeTheta)
	ccfg.compress_rope_theta = C.float(cfg.CompressRopeTheta)
	ccfg.logit_scale = C.float(cfg.LogitScale)
	ccfg.route_scale = C.float(cfg.RouteScale)
	ccfg.max_seq_len = C.int(cfg.MaxSeqLen)
	ccfg.max_prefill_tokens = C.int(cfg.MaxPrefillTokens)
	if cfg.DeferRoutedAlloc {
		ccfg.defer_routed_alloc = 1
	}
	skipPrefillStage := C.int(0)
	if cfg.SkipPrefillStage {
		skipPrefillStage = 1
	}
	startLayer, endLayer := cfg.EffectiveLayerRange()
	ccfg.vram_budget_bytes = C.int64_t(cfg.VRAMBudgetBytes)
	ccfg.vram_headroom_bytes = C.int64_t(cfg.VRAMHeadroomBytes)
	ccfg.non_routed_bytes = C.int64_t(cfg.NonRoutedBytes)

	for i := 0; i < cfg.NumLayers && i < len(cfg.LayerRoutedBytes); i++ {
		ccfg.layer_routed_bytes[i] = C.int64_t(cfg.LayerRoutedBytes[i])
	}
	for i := 0; i < cfg.NumLayers && i < len(cfg.LayerWindow); i++ {
		ccfg.layer_window[i] = C.int32_t(cfg.LayerWindow[i])
	}
	for i := 0; i < cfg.NumLayers && i < len(cfg.LayerRole); i++ {
		ccfg.layer_role[i] = C.int32_t(cfg.LayerRole[i])
	}
	for i := 0; i < cfg.NumLayers && i < len(cfg.LayerCompressRatio); i++ {
		ccfg.layer_compress_ratio[i] = C.int32_t(cfg.LayerCompressRatio[i])
	}
	if len(cfg.LayerKVSource) > 0 {
		for i := 0; i < cfg.NumLayers && i < len(cfg.LayerKVSource); i++ {
			ccfg.layer_kv_source[i] = C.int32_t(cfg.LayerKVSource[i])
		}
	} else {
		for i := 0; i < cfg.NumLayers; i++ {
			ccfg.layer_kv_source[i] = -1
		}
	}
	for i := 0; i < cfg.NumLayers && i < len(cfg.LayerHasEngram); i++ {
		ccfg.layer_has_engram[i] = C.int32_t(cfg.LayerHasEngram[i])
	}

	var eng *C.trantor_v41_cuda_engine
	if rc := C.trantor_v41_cuda_engine_create_range(&ccfg, C.int(startLayer), C.int(endLayer), skipPrefillStage, &eng); rc != 0 {
		return nil, fmt.Errorf("cuda v41 engine create failed: status %d", int(rc))
	}
	return &CUDAV41Engine{ptr: eng, cfg: cfg}, nil
}

func (e *CUDAV41Engine) AllocateRouted() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if rc := C.trantor_v41_cuda_engine_allocate_routed(e.ptr); rc != 0 {
		return fmt.Errorf("cuda v41 engine allocate routed failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) Stats() (CUDAV41EngineStats, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return CUDAV41EngineStats{}, fmt.Errorf("cuda v41 engine closed")
	}
	var st C.struct_trantor_v41_engine_stats
	if rc := C.trantor_v41_cuda_engine_stats(e.ptr, &st); rc != 0 {
		return CUDAV41EngineStats{}, fmt.Errorf("cuda v41 engine stats failed: status %d", int(rc))
	}
	return CUDAV41EngineStats{
		NumLayers:           int(st.num_layers),
		ResidentMoELayers:   int(st.resident_moe_layers),
		VRAMTotalBytes:      int64(st.vram_total_bytes),
		VRAMUsedBytes:       int64(st.vram_used_bytes),
		VRAMFreeBytes:       int64(st.vram_free_bytes),
		KVCacheBytes:        int64(st.kv_cache_bytes),
		ScratchBytes:        int64(st.scratch_bytes),
		RoutedResidentBytes: int64(st.routed_resident_bytes),
		CurPos:              int(st.cur_pos),
	}, nil
}

func (e *CUDAV41Engine) MaxPrefillTokens() int {
	if e == nil {
		return 0
	}
	if e.cfg.MaxPrefillTokens > 0 {
		return e.cfg.MaxPrefillTokens
	}
	return 1024
}

func (e *CUDAV41Engine) UploadNamedTensor(layer int, slot string, data []byte, scale []byte, dtype, rows, cols int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if len(data) == 0 {
		return fmt.Errorf("cuda v41 engine: empty tensor %q for layer %d", slot, layer)
	}
	cSlot := C.CString(slot)
	defer C.free(unsafe.Pointer(cSlot))
	var scalePtr unsafe.Pointer
	if len(scale) > 0 {
		scalePtr = unsafe.Pointer(&scale[0])
	}
	if rc := C.trantor_v41_cuda_engine_upload_named_tensor(
		e.ptr,
		C.int(layer),
		cSlot,
		unsafe.Pointer(&data[0]),
		C.size_t(len(data)),
		scalePtr,
		C.size_t(len(scale)),
		C.int(dtype),
		C.int(rows),
		C.int(cols),
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine upload %q (layer %d) failed: status %d", slot, layer, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) SetMHCTransposed(layer int, transposed bool) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	tr := C.int(0)
	if transposed {
		tr = 1
	}
	if rc := C.trantor_v41_cuda_engine_set_mhc_transposed(e.ptr, C.int(layer), tr); rc != 0 {
		return fmt.Errorf("cuda v41 engine set mhc transposed (layer %d) failed: status %d", layer, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) RegisterHostExpert(layer, expert int, w1Raw, w3Raw, w2Raw []byte, fmtW1, fmtW3, fmtW2 int, rbW1, rbW3, rbW2 int64) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if len(w1Raw) == 0 || len(w3Raw) == 0 || len(w2Raw) == 0 {
		return fmt.Errorf("cuda v41 engine: empty host expert (%d,%d)", layer, expert)
	}
	if rc := C.trantor_v41_cuda_engine_set_host_expert(
		e.ptr,
		C.int(layer),
		C.int(expert),
		(*C.uint8_t)(unsafe.Pointer(&w1Raw[0])),
		(*C.uint8_t)(unsafe.Pointer(&w3Raw[0])),
		(*C.uint8_t)(unsafe.Pointer(&w2Raw[0])),
		C.int(fmtW1),
		C.int(fmtW3),
		C.int(fmtW2),
		C.int64_t(rbW1),
		C.int64_t(rbW3),
		C.int64_t(rbW2),
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine register host expert (%d,%d) failed: status %d", layer, expert, int(rc))
	}
	return nil
}

type v41EngramEntry struct {
	eng           *CUDAV41Engine
	fn            func(layer, numTokens int, s0, s1, s2, s3 []float32) error
	gatherFn      func(layer, numTokens int, rowVecOut []float32) error
	gatherBatchFn func(layer int, slots []int, rowVecOut []float32) error
	embedGatherFn func(tokenIDs []int32, outRows []float32) error
	tieredMoEFn   CUDAV41TieredMoEFunc
	buf           [4][]float32
}

var v41EngramRegistry sync.Map

//export fakV41GoEngramGatherTrampoline
func fakV41GoEngramGatherTrampoline(ctx unsafe.Pointer, layerIdx C.int, numTokens C.int, inDim C.int, outRowVec *C.float) C.int {
	v, ok := v41EngramRegistry.Load(uintptr(ctx))
	if !ok {
		return -1
	}
	entry := v.(*v41EngramEntry)
	if entry == nil || entry.gatherFn == nil || outRowVec == nil {
		return -2
	}
	n := int(numTokens)
	d := int(inDim)
	if n <= 0 || d <= 0 {
		return 0
	}
	outSlice := unsafe.Slice((*float32)(unsafe.Pointer(outRowVec)), n*d)
	if err := entry.gatherFn(int(layerIdx), n, outSlice); err != nil {
		return -3
	}
	return 0
}

//export fakV41GoEngramTrampoline
func fakV41GoEngramTrampoline(ctx unsafe.Pointer, layerIdx, numTokens C.int, s0, s1, s2, s3 *C.float) C.int {
	v, ok := v41EngramRegistry.Load(uintptr(ctx))
	if !ok {
		return 0
	}
	entry := v.(*v41EngramEntry)
	nt := int(numTokens)
	n := nt * entry.eng.cfg.HiddenSize
	if n <= 0 {
		return 0
	}
	for i := 0; i < 4; i++ {
		if cap(entry.buf[i]) < n {
			entry.buf[i] = make([]float32, n)
		} else {
			entry.buf[i] = entry.buf[i][:n]
		}
	}
	if rc := C.trantor_v41_copy_streams_d2h(
		entry.eng.ptr, numTokens,
		(*C.float)(unsafe.Pointer(&entry.buf[0][0])),
		(*C.float)(unsafe.Pointer(&entry.buf[1][0])),
		(*C.float)(unsafe.Pointer(&entry.buf[2][0])),
		(*C.float)(unsafe.Pointer(&entry.buf[3][0])),
	); rc != 0 {
		return rc
	}
	if err := entry.fn(int(layerIdx), nt, entry.buf[0], entry.buf[1], entry.buf[2], entry.buf[3]); err != nil {
		return -11
	}
	if rc := C.trantor_v41_copy_streams_h2d(
		entry.eng.ptr, numTokens,
		(*C.float)(unsafe.Pointer(&entry.buf[0][0])),
		(*C.float)(unsafe.Pointer(&entry.buf[1][0])),
		(*C.float)(unsafe.Pointer(&entry.buf[2][0])),
		(*C.float)(unsafe.Pointer(&entry.buf[3][0])),
	); rc != 0 {
		return rc
	}
	return 0
}

//export fakV41GoEngramGatherBatchTrampoline
func fakV41GoEngramGatherBatchTrampoline(ctx unsafe.Pointer, layerIdx C.int, batchSize C.int, slots *C.int, inDim C.int, outRowVec *C.float) C.int {
	v, ok := v41EngramRegistry.Load(uintptr(ctx))
	if !ok {
		return -1
	}
	entry := v.(*v41EngramEntry)
	if entry == nil || entry.gatherBatchFn == nil || slots == nil || outRowVec == nil {
		return -2
	}
	b := int(batchSize)
	d := int(inDim)
	if b <= 0 || d <= 0 {
		return 0
	}
	cSlots := unsafe.Slice((*C.int)(unsafe.Pointer(slots)), b)
	goSlots := make([]int, b)
	for i := 0; i < b; i++ {
		goSlots[i] = int(cSlots[i])
	}
	outSlice := unsafe.Slice((*float32)(unsafe.Pointer(outRowVec)), b*d)
	if err := entry.gatherBatchFn(int(layerIdx), goSlots, outSlice); err != nil {
		return -3
	}
	return 0
}

func (e *CUDAV41Engine) RegisterEngramGatherBatch(fn func(layer int, slots []int, rowVecOut []float32) error) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	key := uintptr(unsafe.Pointer(e.ptr))
	var entry *v41EngramEntry
	if v, ok := v41EngramRegistry.Load(key); ok {
		entry = v.(*v41EngramEntry)
	}
	if fn == nil {
		if entry != nil {
			entry.gatherBatchFn = nil
		}
		C.trantor_v41_cuda_engine_register_engram_gather_batch(e.ptr, nil, nil)
		return nil
	}
	if entry == nil {
		entry = &v41EngramEntry{eng: e}
		v41EngramRegistry.Store(key, entry)
	}
	entry.gatherBatchFn = fn
	if rc := C.trantor_v41_cuda_engine_register_engram_gather_batch(e.ptr, C.trantor_v41_engram_gather_batch_fn(C.fakV41GoEngramGatherBatchTrampoline), unsafe.Pointer(e.ptr)); rc != 0 {
		return fmt.Errorf("cuda v41 engine register engram gather batch failed: status %d", int(rc))
	}
	return nil
}

//export fakV41GoEmbedGatherTrampoline
func fakV41GoEmbedGatherTrampoline(ctx unsafe.Pointer, tokenIDs *C.int32_t, numTokens, hiddenSize C.int, outRows *C.float) C.int {
	v, ok := v41EngramRegistry.Load(uintptr(ctx))
	if !ok {
		return -1
	}
	entry := v.(*v41EngramEntry)
	if entry == nil || entry.embedGatherFn == nil || tokenIDs == nil || outRows == nil {
		return -2
	}
	nt := int(numTokens)
	h := int(hiddenSize)
	if nt <= 0 || h <= 0 {
		return 0
	}
	cToks := unsafe.Slice((*int32)(unsafe.Pointer(tokenIDs)), nt)
	outSlice := unsafe.Slice((*float32)(unsafe.Pointer(outRows)), nt*h)
	if err := entry.embedGatherFn(cToks, outSlice); err != nil {
		return -3
	}
	return 0
}

func (e *CUDAV41Engine) RegisterEmbedGather(fn func(tokenIDs []int32, outRows []float32) error) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	key := uintptr(unsafe.Pointer(e.ptr))
	var entry *v41EngramEntry
	if v, ok := v41EngramRegistry.Load(key); ok {
		entry = v.(*v41EngramEntry)
	}
	if fn == nil {
		if entry != nil {
			entry.embedGatherFn = nil
		}
		C.trantor_v41_cuda_engine_register_embed_gather(e.ptr, nil, nil)
		return nil
	}
	if entry == nil {
		entry = &v41EngramEntry{eng: e}
		v41EngramRegistry.Store(key, entry)
	}
	entry.embedGatherFn = fn
	if rc := C.trantor_v41_cuda_engine_register_embed_gather(e.ptr, C.trantor_v41_embed_gather_fn(C.fakV41GoEmbedGatherTrampoline), unsafe.Pointer(e.ptr)); rc != 0 {
		return fmt.Errorf("cuda v41 engine register embed gather failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) VocabSize() int {
	if e == nil {
		return 0
	}
	return e.cfg.VocabSize
}

func (e *CUDAV41Engine) AllocSlot() (int, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return -1, fmt.Errorf("cuda v41 engine closed")
	}
	var slot C.int
	if rc := C.trantor_v41_cuda_engine_alloc_slot(e.ptr, &slot); rc != 0 {
		return -1, fmt.Errorf("cuda v41 engine alloc slot failed: status %d", int(rc))
	}
	return int(slot), nil
}

func (e *CUDAV41Engine) FreeSlot(slot int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil
	}
	if rc := C.trantor_v41_cuda_engine_free_slot(e.ptr, C.int(slot)); rc != 0 {
		return fmt.Errorf("cuda v41 engine free slot %d failed: status %d", slot, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) PrefillSlot(slot int, tokenIDs []int32, startPos int, wantLogits bool) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil, fmt.Errorf("cuda v41 engine closed")
	}
	if len(tokenIDs) == 0 {
		return nil, nil
	}
	var logits []float32
	var logitsPtr *C.float
	want := C.int(0)
	if wantLogits {
		logits = make([]float32, e.cfg.VocabSize)
		logitsPtr = (*C.float)(unsafe.Pointer(&logits[0]))
		want = 1
	}
	if rc := C.trantor_v41_cuda_engine_prefill_slot(
		e.ptr, C.int(slot), (*C.int32_t)(unsafe.Pointer(&tokenIDs[0])), C.int(len(tokenIDs)), C.int(startPos), logitsPtr, want,
	); rc != 0 {
		return nil, fmt.Errorf("cuda v41 engine prefill slot %d failed: status %d", slot, int(rc))
	}
	return logits, nil
}

func (e *CUDAV41Engine) VerifySlot(slot int, tokenIDs []int32, startPos int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil, fmt.Errorf("cuda v41 engine closed")
	}
	n := len(tokenIDs)
	if n == 0 {
		return nil, nil
	}
	if n > 16 {
		return nil, fmt.Errorf("cuda v41 engine verify slot %d: num_tokens %d exceeds 16", slot, n)
	}
	logits := make([]float32, n*e.cfg.VocabSize)
	if rc := C.trantor_v41_cuda_engine_verify_slot(
		e.ptr,
		C.int(slot),
		(*C.int32_t)(unsafe.Pointer(&tokenIDs[0])),
		C.int(n),
		C.int(startPos),
		(*C.float)(unsafe.Pointer(&logits[0])),
	); rc != 0 {
		return nil, fmt.Errorf("cuda v41 engine verify slot %d failed: status %d", slot, int(rc))
	}
	return logits, nil
}

func (e *CUDAV41Engine) RewindSlot(slot int, newPos int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if rc := C.trantor_v41_cuda_engine_rewind_slot(e.ptr, C.int(slot), C.int(newPos)); rc != 0 {
		return fmt.Errorf("cuda v41 engine rewind slot %d to %d failed: status %d", slot, newPos, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) DecodeBatch(slots []int, tokenIDs []int32, positions []int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil, fmt.Errorf("cuda v41 engine closed")
	}
	b := len(slots)
	if b == 0 || len(tokenIDs) != b || len(positions) != b {
		return nil, fmt.Errorf("cuda v41 engine decode batch: mismatched lengths")
	}
	cSlots := make([]C.int, b)
	cPos := make([]C.int, b)
	for i := 0; i < b; i++ {
		cSlots[i] = C.int(slots[i])
		cPos[i] = C.int(positions[i])
	}
	logits := make([]float32, b*e.cfg.VocabSize)
	if rc := C.trantor_v41_cuda_engine_decode_batch(
		e.ptr,
		(*C.int)(unsafe.Pointer(&cSlots[0])),
		(*C.int32_t)(unsafe.Pointer(&tokenIDs[0])),
		(*C.int)(unsafe.Pointer(&cPos[0])),
		C.int(b),
		(*C.float)(unsafe.Pointer(&logits[0])),
	); rc != 0 {
		return nil, fmt.Errorf("cuda v41 engine decode batch failed: status %d", int(rc))
	}
	return logits, nil
}

func (e *CUDAV41Engine) RegisterEngram(fn func(layer, numTokens int, s0, s1, s2, s3 []float32) error) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	key := uintptr(unsafe.Pointer(e.ptr))
	var entry *v41EngramEntry
	if v, ok := v41EngramRegistry.Load(key); ok {
		entry = v.(*v41EngramEntry)
	}
	if fn == nil {
		if entry != nil {
			entry.fn = nil
		}
		C.trantor_v41_cuda_engine_register_engram(e.ptr, nil, nil)
		return nil
	}
	if entry == nil {
		entry = &v41EngramEntry{eng: e}
		v41EngramRegistry.Store(key, entry)
	}
	entry.fn = fn
	if rc := C.trantor_v41_cuda_engine_register_engram(e.ptr, C.trantor_v41_engram_fn(C.fakV41GoEngramTrampoline), unsafe.Pointer(e.ptr)); rc != 0 {
		return fmt.Errorf("cuda v41 engine register engram failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) RegisterEngramGather(fn func(layer, numTokens int, rowVecOut []float32) error) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	key := uintptr(unsafe.Pointer(e.ptr))
	var entry *v41EngramEntry
	if v, ok := v41EngramRegistry.Load(key); ok {
		entry = v.(*v41EngramEntry)
	}
	if fn == nil {
		if entry != nil {
			entry.gatherFn = nil
		}
		C.trantor_v41_cuda_engine_register_engram_gather(e.ptr, nil, nil)
		return nil
	}
	if entry == nil {
		entry = &v41EngramEntry{eng: e}
		v41EngramRegistry.Store(key, entry)
	}
	entry.gatherFn = fn
	if rc := C.trantor_v41_cuda_engine_register_engram_gather(e.ptr, C.trantor_v41_engram_gather_fn(C.fakV41GoEngramGatherTrampoline), unsafe.Pointer(e.ptr)); rc != 0 {
		return fmt.Errorf("cuda v41 engine register engram gather failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) EnableHostIQ(nworkers int, swigluLimit float32) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if rc := C.trantor_v41_cuda_engine_enable_hostiq_c2c(e.ptr, C.int(nworkers), C.float(swigluLimit)); rc != 0 {
		return fmt.Errorf("cuda v41 engine enable hostiq c2c failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) UploadRoutedLayer(layer int, slab []byte, expertDtype int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if len(slab) == 0 {
		return fmt.Errorf("cuda v41 engine: empty routed slab for layer %d", layer)
	}
	if rc := C.trantor_v41_cuda_engine_upload_routed_layer(
		e.ptr, C.int(layer), unsafe.Pointer(&slab[0]), C.size_t(len(slab)), C.int(expertDtype),
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine upload routed layer %d failed: status %d", layer, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) Prefill(tokenIDs []int32, startPos int, wantLogits bool) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil, fmt.Errorf("cuda v41 engine closed")
	}
	if len(tokenIDs) == 0 {
		return nil, nil
	}
	var logits []float32
	var logitsPtr *C.float
	want := C.int(0)
	if wantLogits {
		logits = make([]float32, e.cfg.VocabSize)
		logitsPtr = (*C.float)(unsafe.Pointer(&logits[0]))
		want = 1
	}
	if rc := C.trantor_v41_cuda_engine_prefill(
		e.ptr,
		(*C.int32_t)(unsafe.Pointer(&tokenIDs[0])),
		C.int(len(tokenIDs)),
		C.int(startPos),
		logitsPtr,
		want,
	); rc != 0 {
		return nil, fmt.Errorf("cuda v41 engine prefill failed: status %d", int(rc))
	}
	return logits, nil
}

func (e *CUDAV41Engine) Decode(tokenID int32, pos int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil, fmt.Errorf("cuda v41 engine closed")
	}
	logits := make([]float32, e.cfg.VocabSize)
	if rc := C.trantor_v41_cuda_engine_decode(
		e.ptr,
		C.int32_t(tokenID),
		C.int(pos),
		(*C.float)(unsafe.Pointer(&logits[0])),
	); rc != 0 {
		return nil, fmt.Errorf("cuda v41 engine decode failed: status %d", int(rc))
	}
	return logits, nil
}

//export fakV41GoTieredMoETrampoline
func fakV41GoTieredMoETrampoline(
	ctx unsafe.Pointer,
	layerIdx, numTokens, topK C.int,
	xHost *C.float,
	topkIDs *C.int,
	topkWts *C.float,
	outHost *C.float,
	outHasGPU, outHasCPU *C.int,
) C.int {
	v, ok := v41EngramRegistry.Load(uintptr(ctx))
	if !ok {
		return -1
	}
	entry := v.(*v41EngramEntry)
	if entry == nil || entry.tieredMoEFn == nil || topkIDs == nil || topkWts == nil {
		return -2
	}
	nt := int(numTokens)
	k := int(topK)
	pairs := nt * k
	if pairs <= 0 {
		return 0
	}
	ids := unsafe.Slice((*int32)(unsafe.Pointer(topkIDs)), pairs)
	wts := unsafe.Slice((*float32)(unsafe.Pointer(topkWts)), pairs)
	hasGPU, hasCPU, err := entry.tieredMoEFn(int(layerIdx), nt, k, ids, wts)
	if err != nil {
		return -3
	}
	if outHasGPU != nil {
		if hasGPU {
			*outHasGPU = 1
		} else {
			*outHasGPU = 0
		}
	}
	if outHasCPU != nil {
		if hasCPU {
			*outHasCPU = 1
		} else {
			*outHasCPU = 0
		}
	}
	return 0
}

func (e *CUDAV41Engine) AllocL1Arena(arenaBytes, slotBytes int64) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if rc := C.trantor_v41_cuda_engine_alloc_l1_arena(e.ptr, C.size_t(arenaBytes), C.size_t(slotBytes)); rc != 0 {
		return fmt.Errorf("cuda v41 engine alloc L1 arena (%d bytes, slot %d) failed: status %d", arenaBytes, slotBytes, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) RegisterTieredMoE(fn CUDAV41TieredMoEFunc) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	key := uintptr(unsafe.Pointer(e.ptr))
	var entry *v41EngramEntry
	if v, ok := v41EngramRegistry.Load(key); ok {
		entry = v.(*v41EngramEntry)
	}
	if fn == nil {
		if entry != nil {
			entry.tieredMoEFn = nil
		}
		C.trantor_v41_cuda_engine_register_tiered_moe(e.ptr, nil, nil)
		return nil
	}
	if entry == nil {
		entry = &v41EngramEntry{eng: e}
		v41EngramRegistry.Store(key, entry)
	}
	entry.tieredMoEFn = fn
	if rc := C.trantor_v41_cuda_engine_register_tiered_moe(e.ptr, C.trantor_v41_tiered_moe_fn(C.fakV41GoTieredMoETrampoline), unsafe.Pointer(e.ptr)); rc != 0 {
		return fmt.Errorf("cuda v41 engine register tiered moe failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) UploadL1Slot(deviceOffset int64, packed []byte) error {
	e.l1Mu.Lock()
	defer e.l1Mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if len(packed) == 0 {
		return fmt.Errorf("cuda v41 engine: empty L1 slot payload")
	}
	if rc := C.trantor_v41_cuda_engine_upload_l1_slot(
		e.ptr,
		C.int64_t(deviceOffset),
		(*C.uint8_t)(unsafe.Pointer(&packed[0])),
		C.size_t(len(packed)),
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine upload L1 slot offset=%d failed: status %d", deviceOffset, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) RunL1Expert(devOffW1, devOffW3, devOffW2 int64, dt1, dt3, dt2 int, tokenIndices []int32, tokenWeights []float32) error {
	e.l1Mu.Lock()
	defer e.l1Mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	n := len(tokenIndices)
	if n == 0 || len(tokenWeights) < n {
		return nil
	}
	if rc := C.trantor_v41_cuda_engine_run_l1_expert(
		e.ptr,
		C.int64_t(devOffW1),
		C.int64_t(devOffW3),
		C.int64_t(devOffW2),
		C.int(dt1),
		C.int(dt3),
		C.int(dt2),
		(*C.int)(unsafe.Pointer(&tokenIndices[0])),
		(*C.float)(unsafe.Pointer(&tokenWeights[0])),
		C.int(n),
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine run L1 expert failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) RunHostIQExpert(w1Raw, w3Raw, w2Raw []byte, fmt1, fmt3, fmt2 int, rb1, rb3, rb2 int64, tokenIndices []int32, tokenWeights []float32) error {
	e.hostIQMu.Lock()
	defer e.hostIQMu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	n := len(tokenIndices)
	if n == 0 || len(tokenWeights) < n {
		return nil
	}
	if len(w1Raw) == 0 || len(w3Raw) == 0 || len(w2Raw) == 0 {
		return fmt.Errorf("cuda v41 engine: empty hostiq expert payload")
	}
	if rc := C.trantor_v41_cuda_engine_run_hostiq_expert(
		e.ptr,
		(*C.uint8_t)(unsafe.Pointer(&w1Raw[0])),
		(*C.uint8_t)(unsafe.Pointer(&w3Raw[0])),
		(*C.uint8_t)(unsafe.Pointer(&w2Raw[0])),
		C.int(fmt1),
		C.int(fmt3),
		C.int(fmt2),
		C.int64_t(rb1),
		C.int64_t(rb3),
		C.int64_t(rb2),
		(*C.int)(unsafe.Pointer(&tokenIndices[0])),
		(*C.float)(unsafe.Pointer(&tokenWeights[0])),
		C.int(n),
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine run hostiq expert failed: status %d", int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) LayerRange() (int, int) {
	if e == nil {
		return 0, 0
	}
	return e.cfg.EffectiveLayerRange()
}

func (e *CUDAV41Engine) RunLayerRange(
	slot, startLayer, endLayer, numTokens, startPos int,
	s0In, s1In, s2In, s3In, carryPreIn []float32,
	s0Out, s1Out, s2Out, s3Out, carryPreOut []float32,
) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if numTokens <= 0 {
		return nil
	}
	need := numTokens * e.cfg.HiddenSize
	if len(s0In) < need || len(s1In) < need || len(s2In) < need || len(s3In) < need ||
		len(s0Out) < need || len(s1Out) < need || len(s2Out) < need || len(s3Out) < need {
		return fmt.Errorf("cuda v41 engine run layer range: stream slice too short (need %d)", need)
	}
	var carryInPtr, carryOutPtr *C.float
	if len(carryPreIn) >= numTokens*4 {
		carryInPtr = (*C.float)(unsafe.Pointer(&carryPreIn[0]))
	}
	if len(carryPreOut) >= numTokens*4 {
		carryOutPtr = (*C.float)(unsafe.Pointer(&carryPreOut[0]))
	}
	if rc := C.trantor_v41_cuda_engine_run_layer_range(
		e.ptr,
		C.int(slot),
		C.int(startLayer),
		C.int(endLayer),
		C.int(numTokens),
		C.int(startPos),
		(*C.float)(unsafe.Pointer(&s0In[0])),
		(*C.float)(unsafe.Pointer(&s1In[0])),
		(*C.float)(unsafe.Pointer(&s2In[0])),
		(*C.float)(unsafe.Pointer(&s3In[0])),
		carryInPtr,
		(*C.float)(unsafe.Pointer(&s0Out[0])),
		(*C.float)(unsafe.Pointer(&s1Out[0])),
		(*C.float)(unsafe.Pointer(&s2Out[0])),
		(*C.float)(unsafe.Pointer(&s3Out[0])),
		carryOutPtr,
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine run layer range [%d,%d) slot=%d failed: status %d", startLayer, endLayer, slot, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) ExportKVRows(slot, layerIdx, rowStart, numRows int, kvOut, idxKOut []float32) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if numRows <= 0 {
		return nil
	}
	var kvPtr, idxPtr *C.float
	if len(kvOut) > 0 {
		kvPtr = (*C.float)(unsafe.Pointer(&kvOut[0]))
	}
	if len(idxKOut) > 0 {
		idxPtr = (*C.float)(unsafe.Pointer(&idxKOut[0]))
	}
	if rc := C.trantor_v41_cuda_engine_export_kv_rows(
		e.ptr, C.int(slot), C.int(layerIdx), C.int(rowStart), C.int(numRows), kvPtr, idxPtr,
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine export kv rows layer=%d failed: status %d", layerIdx, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) ImportKVRows(slot, layerIdx, rowStart, numRows int, kvIn, idxKIn []float32) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return fmt.Errorf("cuda v41 engine closed")
	}
	if numRows <= 0 {
		return nil
	}
	var kvPtr, idxPtr *C.float
	if len(kvIn) > 0 {
		kvPtr = (*C.float)(unsafe.Pointer(&kvIn[0]))
	}
	if len(idxKIn) > 0 {
		idxPtr = (*C.float)(unsafe.Pointer(&idxKIn[0]))
	}
	if rc := C.trantor_v41_cuda_engine_import_kv_rows(
		e.ptr, C.int(slot), C.int(layerIdx), C.int(rowStart), C.int(numRows), kvPtr, idxPtr,
	); rc != 0 {
		return fmt.Errorf("cuda v41 engine import kv rows layer=%d failed: status %d", layerIdx, int(rc))
	}
	return nil
}

func (e *CUDAV41Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil
	}
	v41EngramRegistry.Delete(uintptr(unsafe.Pointer(e.ptr)))
	C.trantor_v41_cuda_engine_destroy(e.ptr)
	e.ptr = nil
	return nil
}
