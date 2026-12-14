//go:build !(cuda && cgo)

// SPDX-License-Identifier: Apache-2.0

package compute

func CUDAV41EngineAvailable() bool { return false }

func CUDAV41FP4NativeAvailable() bool { return false }

type CUDAV41Engine struct{}

func NewCUDAV41Engine(cfg CUDAV41EngineConfig) (*CUDAV41Engine, error) {
	return nil, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) Stats() (CUDAV41EngineStats, error) {
	return CUDAV41EngineStats{}, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) MaxPrefillTokens() int { return 0 }

func (e *CUDAV41Engine) UploadNamedTensor(layer int, slot string, data []byte, scale []byte, dtype, rows, cols int) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) SetMHCTransposed(layer int, transposed bool) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) UploadRoutedLayer(layer int, slab []byte, expertDtype int) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) AllocateRouted() error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RegisterHostExpert(layer, expert int, w1Raw, w3Raw, w2Raw []byte, fmtW1, fmtW3, fmtW2 int, rbW1, rbW3, rbW2 int64) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RegisterEngram(fn func(layer, numTokens int, s0, s1, s2, s3 []float32) error) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RegisterEngramGather(fn func(layer, numTokens int, rowVecOut []float32) error) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RegisterEngramGatherBatch(fn func(layer int, slots []int, rowVecOut []float32) error) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RegisterEmbedGather(fn func(tokenIDs []int32, outRows []float32) error) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) VocabSize() int {
	return 0
}

func (e *CUDAV41Engine) AllocSlot() (int, error) {
	return -1, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) FreeSlot(slot int) error {
	return nil
}

func (e *CUDAV41Engine) PrefillSlot(slot int, tokenIDs []int32, startPos int, wantLogits bool) ([]float32, error) {
	return nil, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) VerifySlot(slot int, tokenIDs []int32, startPos int) ([]float32, error) {
	return nil, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RewindSlot(slot int, newPos int) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) DecodeBatch(slots []int, tokenIDs []int32, positions []int) ([]float32, error) {
	return nil, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) EnableHostIQ(nworkers int, swigluLimit float32) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) Prefill(tokenIDs []int32, startPos int, wantLogits bool) ([]float32, error) {
	return nil, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) Decode(tokenID int32, pos int) ([]float32, error) {
	return nil, ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) AllocL1Arena(arenaBytes, slotBytes int64) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RegisterTieredMoE(fn CUDAV41TieredMoEFunc) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) UploadL1Slot(deviceOffset int64, packed []byte) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RunL1Expert(devOffW1, devOffW3, devOffW2 int64, dt1, dt3, dt2 int, tokenIndices []int32, tokenWeights []float32) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) RunHostIQExpert(w1Raw, w3Raw, w2Raw []byte, fmt1, fmt3, fmt2 int, rb1, rb3, rb2 int64, tokenIndices []int32, tokenWeights []float32) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) LayerRange() (int, int) { return 0, 0 }

func (e *CUDAV41Engine) RunLayerRange(
	slot, startLayer, endLayer, numTokens, startPos int,
	s0In, s1In, s2In, s3In, carryPreIn []float32,
	s0Out, s1Out, s2Out, s3Out, carryPreOut []float32,
) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) ExportKVRows(slot, layerIdx, rowStart, numRows int, kvOut, idxKOut []float32) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) ImportKVRows(slot, layerIdx, rowStart, numRows int, kvIn, idxKIn []float32) error {
	return ErrCUDAV41EngineUnavailable
}

func (e *CUDAV41Engine) Close() error { return nil }
