// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"fmt"
	"os"
	"sort"
	"sync"
	"sync/atomic"

	"firstfoundation.si/trantor/internal/compute/v41pipeline"
)

type LayerRange struct {
	Start int
	End   int
}

func (r LayerRange) Len() int {
	if r.End <= r.Start {
		return 0
	}
	return r.End - r.Start
}

func (r LayerRange) Contains(layer int) bool {
	return layer >= r.Start && layer < r.End
}

func (r LayerRange) Valid(numLayers int) bool {
	return r.Start >= 0 && r.End > r.Start && r.End <= numLayers
}

func (r LayerRange) String() string {
	return fmt.Sprintf("[%d,%d)", r.Start, r.End)
}

type V41StageRunner interface {
	v41pipeline.LayerRunner
	LayerRange() LayerRange
	HasEmbed() bool
	HasHead() bool
	EngramLayers() []int
	RunSlice(ctx context.Context, state *v41pipeline.MHCHiddenState) error
}

type V41StageHooks struct {
	EmbedFn func(ctx context.Context, state *v41pipeline.MHCHiddenState) error
	LayerFn func(ctx context.Context, layerIdx int, hasEngram bool, state *v41pipeline.MHCHiddenState) error
	HeadFn  func(ctx context.Context, state *v41pipeline.MHCHiddenState) error
}

type FuncV41StageRunner struct {
	plan      v41pipeline.PipelineStagePlan
	slice     v41pipeline.StageSlice
	identity  v41pipeline.RunnerIdentity
	engramSet map[int]bool
	hooks     V41StageHooks
}

func NewFuncV41StageRunner(plan v41pipeline.PipelineStagePlan, stageIdx int, hooks V41StageHooks) (*FuncV41StageRunner, error) {
	if stageIdx < 0 || stageIdx >= len(plan.Stages) {
		return nil, fmt.Errorf("%w: stage index %d out of [0,%d)", v41pipeline.ErrInvalidStageConfig, stageIdx, len(plan.Stages))
	}
	slice := plan.Stages[stageIdx]
	engramSet := make(map[int]bool, len(slice.EngramLayers))
	for _, l := range slice.EngramLayers {
		engramSet[l] = true
	}
	return &FuncV41StageRunner{
		plan:      plan,
		slice:     slice,
		identity:  v41pipeline.RunnerIdentityFromPlan(plan),
		engramSet: engramSet,
		hooks:     hooks,
	}, nil
}

func (r *FuncV41StageRunner) ConfigIdentity() v41pipeline.RunnerIdentity {
	return r.identity
}

func (r *FuncV41StageRunner) LayerRange() LayerRange {
	return LayerRange{Start: r.slice.StartLayer, End: r.slice.EndLayer}
}

func (r *FuncV41StageRunner) HasEmbed() bool { return r.slice.HasEmbed }
func (r *FuncV41StageRunner) HasHead() bool  { return r.slice.HasHead }

func (r *FuncV41StageRunner) EngramLayers() []int {
	return append([]int(nil), r.slice.EngramLayers...)
}

func (r *FuncV41StageRunner) RunEmbed(ctx context.Context, state *v41pipeline.MHCHiddenState) error {
	if r.hooks.EmbedFn == nil {
		return nil
	}
	return r.hooks.EmbedFn(ctx, state)
}

func (r *FuncV41StageRunner) RunLayer(ctx context.Context, layerIdx int, hasEngram bool, state *v41pipeline.MHCHiddenState) error {
	if !r.LayerRange().Contains(layerIdx) {
		return fmt.Errorf("%w: layer %d outside stage %d range %s", v41pipeline.ErrInvalidStageConfig, layerIdx, r.slice.StageIndex, r.LayerRange())
	}
	if r.hooks.LayerFn == nil {
		return nil
	}
	return r.hooks.LayerFn(ctx, layerIdx, hasEngram, state)
}

func (r *FuncV41StageRunner) RunHead(ctx context.Context, state *v41pipeline.MHCHiddenState) error {
	if r.hooks.HeadFn == nil {
		return nil
	}
	return r.hooks.HeadFn(ctx, state)
}

func (r *FuncV41StageRunner) RunSlice(ctx context.Context, state *v41pipeline.MHCHiddenState) error {
	if r.slice.HasEmbed {
		if err := r.RunEmbed(ctx, state); err != nil {
			return err
		}
	}
	for l := r.slice.StartLayer; l < r.slice.EndLayer; l++ {
		if err := r.RunLayer(ctx, l, r.engramSet[l], state); err != nil {
			return err
		}
	}
	if r.slice.HasHead {
		if err := r.RunHead(ctx, state); err != nil {
			return err
		}
	}
	return nil
}

type v41CUDALayerRangeExecutor interface {
	AllocSlot() (int, error)
	FreeSlot(slot int) error
	RunLayerRange(
		slot, startLayer, endLayer, numTokens, startPos int,
		s0In, s1In, s2In, s3In, carryPreIn []float32,
		s0Out, s1Out, s2Out, s3Out, carryPreOut []float32,
	) error
	ExportKVRows(slot, layerIdx, rowStart, numRows int, kvOut, idxKOut []float32) error
	ImportKVRows(slot, layerIdx, rowStart, numRows int, kvIn, idxKIn []float32) error
}

type V41StageRunnerTelemetry struct {
	StageIndex         int
	StartLayer         int
	EndLayer           int
	CUDALayersExecuted uint64
	CPULayersExecuted  uint64
	CUDAPackets        uint64
}

type ModelV41StageRunner struct {
	model     *Model
	plan      v41pipeline.PipelineStagePlan
	slice     v41pipeline.StageSlice
	identity  v41pipeline.RunnerIdentity
	engramSet map[int]bool

	extKVExport        []int
	layerCompressRatio []int
	cudaExecOverride   v41CUDALayerRangeExecutor

	cudaLayersExecuted atomic.Uint64
	cpuLayersExecuted  atomic.Uint64
	cudaPackets        atomic.Uint64

	mu         sync.Mutex
	seqTokens  map[uint64][]int
	seqHistory map[uint64][]int
	seqSlots   map[uint64]int
	seqStates  map[uint64]*v41ForwardState
	scratch    v41ProjScratch

	workX       [][]float32
	workStreams [][][]float32
	workFlat    []float32
	workTokens  []int
}

func NewModelV41StageRunner(m *Model, plan v41pipeline.PipelineStagePlan, stageIdx int) (*ModelV41StageRunner, error) {
	if m == nil {
		return nil, fmt.Errorf("%w: nil model", v41pipeline.ErrInvalidStageConfig)
	}
	if stageIdx < 0 || stageIdx >= len(plan.Stages) {
		return nil, fmt.Errorf("%w: stage index %d out of [0,%d)", v41pipeline.ErrInvalidStageConfig, stageIdx, len(plan.Stages))
	}
	slice := plan.Stages[stageIdx]
	lr := LayerRange{Start: slice.StartLayer, End: slice.EndLayer}
	if !lr.Valid(m.Cfg.NumLayers) {
		return nil, fmt.Errorf("%w: stage %d layer range %s invalid for model num_layers=%d",
			v41pipeline.ErrInvalidStageConfig, stageIdx, lr, m.Cfg.NumLayers)
	}
	engramSet := make(map[int]bool, len(slice.EngramLayers))
	for _, l := range slice.EngramLayers {
		engramSet[l] = true
	}

	// Discover any KV source layers owned by this stage that are referenced by
	// downstream stages (>= slice.EndLayer) so we can sync their KV rows across
	// stage boundaries on CUDA.
	layerCompressRatio := make([]int, m.Cfg.NumLayers)
	layerKVSource := make([]int, m.Cfg.NumLayers)
	kvRoles := v41AttentionRoles(m.Cfg)
	nearestKVSource := -1
	for l := 0; l < m.Cfg.NumLayers; l++ {
		layerKVSource[l] = -1
		if ds := m.Cfg.DeepSeekV41; ds != nil {
			if l < len(ds.CompressRatios) && ds.CompressRatios[l] > 0 {
				layerCompressRatio[l] = ds.CompressRatios[l]
			}
			switch kvRoles[l] {
			case V41AttentionRoleKVSource:
				nearestKVSource = l
			case V41AttentionRoleReader:
				if nearestKVSource >= 0 {
					layerKVSource[l] = nearestKVSource
				}
			}
		}
	}
	extExportSet := make(map[int]bool)
	for l := slice.EndLayer; l < m.Cfg.NumLayers; l++ {
		src := layerKVSource[l]
		if src >= slice.StartLayer && src < slice.EndLayer {
			extExportSet[src] = true
		}
	}
	extKVExport := make([]int, 0, len(extExportSet))
	for src := range extExportSet {
		extKVExport = append(extKVExport, src)
	}
	sort.Ints(extKVExport)

	return &ModelV41StageRunner{
		model:              m,
		plan:               plan,
		slice:              slice,
		identity:           v41pipeline.RunnerIdentityFromPlan(plan),
		engramSet:          engramSet,
		extKVExport:        extKVExport,
		layerCompressRatio: layerCompressRatio,
		seqTokens:          make(map[uint64][]int),
		seqHistory:         make(map[uint64][]int),
		seqSlots:           make(map[uint64]int),
		seqStates:          make(map[uint64]*v41ForwardState),
	}, nil
}

func (r *ModelV41StageRunner) Telemetry() V41StageRunnerTelemetry {
	return V41StageRunnerTelemetry{
		StageIndex:         r.slice.StageIndex,
		StartLayer:         r.slice.StartLayer,
		EndLayer:           r.slice.EndLayer,
		CUDALayersExecuted: r.cudaLayersExecuted.Load(),
		CPULayersExecuted:  r.cpuLayersExecuted.Load(),
		CUDAPackets:        r.cudaPackets.Load(),
	}
}

func (r *ModelV41StageRunner) setCUDAExecutorForTest(exec v41CUDALayerRangeExecutor) {
	r.mu.Lock()
	r.cudaExecOverride = exec
	r.mu.Unlock()
}

func (r *ModelV41StageRunner) cudaExecutorLocked() v41CUDALayerRangeExecutor {
	if !V41CUDAEngineEnabled() {
		return nil
	}
	if r.cudaExecOverride != nil {
		return r.cudaExecOverride
	}
	if r.model != nil && r.model.v41CUDAEngine != nil && r.model.v41CUDAEngine.eng != nil {
		return r.model.v41CUDAEngine.eng
	}
	return nil
}

func (r *ModelV41StageRunner) slotForSeqLocked(exec v41CUDALayerRangeExecutor, seqID uint64) (int, error) {
	if slot, ok := r.seqSlots[seqID]; ok {
		return slot, nil
	}
	slot, err := exec.AllocSlot()
	if err != nil {
		return -1, err
	}
	r.seqSlots[seqID] = slot
	return slot, nil
}

func (r *ModelV41StageRunner) syncSeqTokensLocked(slot int, state *v41pipeline.MHCHiddenState) {
	if len(state.TokenIDs) == 0 {
		return
	}
	hist := r.seqHistory[state.SeqID]
	pos := int(state.TokenPos)
	if pos <= 0 {
		hist = hist[:0]
	} else if len(hist) > pos {
		hist = hist[:pos]
	}
	for _, tok := range state.TokenIDs {
		hist = append(hist, int(tok))
	}
	r.seqHistory[state.SeqID] = hist
	if r.model != nil && r.model.v41CUDAEngine != nil {
		st := r.model.v41CUDAEngine
		st.slotMu.Lock()
		st.activeTokens = hist
		if slot >= 0 && slot < len(st.slotTokens) {
			st.slotTokens[slot] = append(st.slotTokens[slot][:0], hist...)
		}
		st.slotMu.Unlock()
	}
}

func (r *ModelV41StageRunner) ConfigIdentity() v41pipeline.RunnerIdentity {
	return r.identity
}

func (r *ModelV41StageRunner) LayerRange() LayerRange {
	return LayerRange{Start: r.slice.StartLayer, End: r.slice.EndLayer}
}

func (r *ModelV41StageRunner) HasEmbed() bool { return r.slice.HasEmbed }
func (r *ModelV41StageRunner) HasHead() bool  { return r.slice.HasHead }

func (r *ModelV41StageRunner) EngramLayers() []int {
	return append([]int(nil), r.slice.EngramLayers...)
}

func (r *ModelV41StageRunner) SetSequenceTokens(seqID uint64, tokens []int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	cp := append([]int(nil), tokens...)
	r.seqTokens[seqID] = cp
}

func (r *ModelV41StageRunner) ClearSequence(seqID uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if slot, ok := r.seqSlots[seqID]; ok {
		if exec := r.cudaExecutorLocked(); exec != nil {
			_ = exec.FreeSlot(slot)
		}
		delete(r.seqSlots, seqID)
	}
	delete(r.seqTokens, seqID)
	delete(r.seqHistory, seqID)
	delete(r.seqStates, seqID)
}

func (r *ModelV41StageRunner) ensureWorkBuffers(numTok, mhcStreams, H int) {
	total := numTok * mhcStreams * H
	if cap(r.workFlat) < total {
		r.workFlat = make([]float32, total)
	}
	r.workFlat = r.workFlat[:total]

	if cap(r.workX) < numTok {
		r.workX = make([][]float32, numTok)
	}
	r.workX = r.workX[:numTok]

	if cap(r.workStreams) < numTok {
		r.workStreams = make([][][]float32, numTok)
	}
	r.workStreams = r.workStreams[:numTok]

	for t := 0; t < numTok; t++ {
		if cap(r.workStreams[t]) < mhcStreams {
			r.workStreams[t] = make([][]float32, mhcStreams)
		}
		r.workStreams[t] = r.workStreams[t][:mhcStreams]
		for s := 0; s < mhcStreams; s++ {
			off := (t*mhcStreams + s) * H
			r.workStreams[t][s] = r.workFlat[off : off+H : off+H]
		}
		r.workX[t] = r.workStreams[t][0]
	}
}

func (r *ModelV41StageRunner) unpackState(state *v41pipeline.MHCHiddenState) error {
	numTok := int(state.NumTokens)
	H := state.HiddenDim
	S := state.MHCStreams
	r.ensureWorkBuffers(numTok, S, H)
	for s := 0; s < S; s++ {
		streamBuf, err := state.Stream(s)
		if err != nil {
			return err
		}
		for t := 0; t < numTok; t++ {
			copy(r.workStreams[t][s], streamBuf[t*H:(t+1)*H])
		}
	}
	return nil
}

func (r *ModelV41StageRunner) packState(state *v41pipeline.MHCHiddenState) error {
	numTok := int(state.NumTokens)
	H := state.HiddenDim
	S := state.MHCStreams
	for s := 0; s < S; s++ {
		streamBuf, err := state.Stream(s)
		if err != nil {
			return err
		}
		for t := 0; t < numTok; t++ {
			copy(streamBuf[t*H:(t+1)*H], r.workStreams[t][s])
		}
	}
	return nil
}

func (r *ModelV41StageRunner) tokensForLocked(seqID uint64, numTok int) []int {
	if toks, ok := r.seqTokens[seqID]; ok && len(toks) == numTok {
		return toks
	}
	if cap(r.workTokens) < numTok {
		r.workTokens = make([]int, numTok)
	}
	r.workTokens = r.workTokens[:numTok]
	for i := range r.workTokens {
		r.workTokens[i] = 0
	}
	return r.workTokens
}

func (r *ModelV41StageRunner) stateForLocked(seqID uint64) *v41ForwardState {
	st := r.seqStates[seqID]
	if st == nil {
		st = &v41ForwardState{}
		r.seqStates[seqID] = st
	}
	return st
}

func (r *ModelV41StageRunner) RunEmbed(ctx context.Context, state *v41pipeline.MHCHiddenState) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	toks, ok := r.seqTokens[state.SeqID]
	if !ok || len(toks) != int(state.NumTokens) {
		return nil
	}
	full, err := v41ForwardGeometry(r.model.Cfg)
	if err != nil {
		return err
	}
	_, streams, resident, err := r.model.initV41Streams(toks, full, r.model.Cfg.HiddenSize, nil, nil)
	if err != nil {
		return err
	}
	if resident != nil {
		defer resident.free()
	}
	numTok := len(toks)
	H := state.HiddenDim
	S := state.MHCStreams
	r.ensureWorkBuffers(numTok, S, H)
	for t := 0; t < numTok; t++ {
		for s := 0; s < S && s < len(streams[t]); s++ {
			copy(r.workStreams[t][s], streams[t][s])
		}
	}
	return r.packState(state)
}

func (r *ModelV41StageRunner) runCUDARangeLocked(exec v41CUDALayerRangeExecutor, startLayer, endLayer int, state *v41pipeline.MHCHiddenState) error {
	if state.MHCStreams < 4 {
		return fmt.Errorf("%w: cuda stage runner requires 4 mhc streams, got %d", v41pipeline.ErrInvalidStageConfig, state.MHCStreams)
	}
	numTok := int(state.NumTokens)
	if numTok <= 0 {
		return nil
	}
	slot, err := r.slotForSeqLocked(exec, state.SeqID)
	if err != nil {
		return err
	}
	r.syncSeqTokensLocked(slot, state)

	for _, blk := range state.KVSync {
		if blk.NumRows <= 0 {
			continue
		}
		if int(blk.LayerIdx) < r.slice.StartLayer {
			if err := exec.ImportKVRows(slot, int(blk.LayerIdx), int(blk.RowStart), int(blk.NumRows), blk.KV, blk.IdxK); err != nil {
				return err
			}
		}
	}

	s0, err := state.Stream(0)
	if err != nil {
		return err
	}
	s1, err := state.Stream(1)
	if err != nil {
		return err
	}
	s2, err := state.Stream(2)
	if err != nil {
		return err
	}
	s3, err := state.Stream(3)
	if err != nil {
		return err
	}

	needCarry := numTok * 4
	carryIn := state.CarryPre
	if len(carryIn) != needCarry {
		carryIn = make([]float32, needCarry)
		for t := 0; t < numTok; t++ {
			carryIn[t*4+0] = 1.0
		}
	}
	carryOut := make([]float32, needCarry)

	if err := exec.RunLayerRange(
		slot, startLayer, endLayer, numTok, int(state.TokenPos),
		s0, s1, s2, s3, carryIn,
		s0, s1, s2, s3, carryOut,
	); err != nil {
		return err
	}
	state.CarryPre = carryOut
	r.cudaLayersExecuted.Add(uint64(endLayer - startLayer))

	// Export any KV source layers owned by this stage that downstream stages read.
	if len(r.extKVExport) > 0 && startLayer <= r.slice.StartLayer && endLayer >= r.slice.EndLayer {
		kvHD := r.model.Cfg.HeadDim
		if kvHD <= 0 {
			kvHD = 128
		}
		idxHD := r.model.Cfg.IndexHeadDim
		if idxHD <= 0 {
			idxHD = 128
		}
		var exports []v41pipeline.KVSyncBlock
		for _, src := range r.extKVExport {
			if src < startLayer || src >= endLayer {
				continue
			}
			ratio := 1
			if src < len(r.layerCompressRatio) && r.layerCompressRatio[src] > 1 {
				ratio = r.layerCompressRatio[src]
			}
			rowStart := int(state.TokenPos) / ratio
			rowEnd := (int(state.TokenPos) + numTok) / ratio
			numRows := rowEnd - rowStart
			if numRows <= 0 {
				continue
			}
			kvOut := make([]float32, numRows*kvHD)
			idxOut := make([]float32, numRows*idxHD)
			if err := exec.ExportKVRows(slot, src, rowStart, numRows, kvOut, idxOut); err != nil {
				return err
			}
			exports = append(exports, v41pipeline.KVSyncBlock{
				LayerIdx: int32(src),
				RowStart: int32(rowStart),
				NumRows:  int32(numRows),
				HeadDim:  int32(kvHD),
				IdxDim:   int32(idxHD),
				KV:       kvOut,
				IdxK:     idxOut,
			})
		}
		state.KVSync = exports
	} else if len(state.KVSync) > 0 {
		state.KVSync = state.KVSync[:0]
	}
	return nil
}

func (r *ModelV41StageRunner) collapseHeadLocked(state *v41pipeline.MHCHiddenState) error {
	cfg := r.model.Cfg
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return err
	}
	if !full {
		return nil
	}
	if err := r.unpackState(state); err != nil {
		return err
	}
	numTok := int(state.NumTokens)
	if r.scratch.mhcCarry == nil || len(r.scratch.mhcCarry.pre) != numTok {
		r.scratch.mhcCarry = newV41MHCCarry(numTok)
	}
	lastLayer := cfg.NumLayers - 1
	hasCarry := len(state.CarryPre) == numTok*4
	for t := 0; t < numTok; t++ {
		pre := r.scratch.mhcCarry.pre[t]
		if hasCarry {
			pre = state.CarryPre[t*4 : (t+1)*4]
		}
		row, err := v41MHCPreBF16On(nil, lastLayer, r.workStreams[t], pre)
		if err != nil {
			return err
		}
		copy(r.workStreams[t][0], row)
	}
	return r.packState(state)
}

// RunStageSlice implements v41pipeline.SliceRunner for single-transfer GPU
// execution of all owned layers [slice.StartLayer, slice.EndLayer).
func (r *ModelV41StageRunner) RunStageSlice(ctx context.Context, slice v41pipeline.StageSlice, state *v41pipeline.MHCHiddenState) (int, bool, error) {
	if err := ctx.Err(); err != nil {
		return 0, false, err
	}
	r.mu.Lock()
	exec := r.cudaExecutorLocked()
	if exec == nil {
		r.mu.Unlock()
		return 0, false, nil
	}
	defer r.mu.Unlock()

	if slice.StartLayer < r.slice.StartLayer || slice.EndLayer > r.slice.EndLayer || slice.StartLayer >= slice.EndLayer {
		return 0, true, fmt.Errorf("%w: slice [%d,%d) outside stage %d range %s",
			v41pipeline.ErrInvalidStageConfig, slice.StartLayer, slice.EndLayer, r.slice.StageIndex, r.LayerRange())
	}
	if err := r.runCUDARangeLocked(exec, slice.StartLayer, slice.EndLayer, state); err != nil {
		return 0, true, err
	}
	if slice.HasHead {
		if err := r.collapseHeadLocked(state); err != nil {
			return 0, true, err
		}
	}
	pkts := r.cudaPackets.Add(1)
	if pkts == 1 || pkts%16 == 0 || os.Getenv("TRANTOR_V41_OFFLOAD_TELEMETRY") == "1" {
		fmt.Fprintf(os.Stderr, "trantor serve: v41 pp stage %d cuda telemetry: layers=[%d,%d) cuda_layers_executed=%d cpu_layers_executed=%d packets=%d pos=%d tokens=%d\n",
			r.slice.StageIndex, slice.StartLayer, slice.EndLayer,
			r.cudaLayersExecuted.Load(), r.cpuLayersExecuted.Load(),
			pkts, state.TokenPos, state.NumTokens)
	}
	return slice.EndLayer - slice.StartLayer, true, nil
}

func (r *ModelV41StageRunner) RunLayer(ctx context.Context, layerIdx int, _ bool, state *v41pipeline.MHCHiddenState) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !r.LayerRange().Contains(layerIdx) {
		return fmt.Errorf("%w: layer %d outside stage %d range %s",
			v41pipeline.ErrInvalidStageConfig, layerIdx, r.slice.StageIndex, r.LayerRange())
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if exec := r.cudaExecutorLocked(); exec != nil {
		return r.runCUDARangeLocked(exec, layerIdx, layerIdx+1, state)
	}

	cfg := r.model.Cfg
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return err
	}
	routeCfg, err := v41RouterConfigFullGeometry(cfg)
	if err != nil {
		return err
	}
	if err := r.unpackState(state); err != nil {
		return err
	}

	numTok := int(state.NumTokens)
	if full {
		if r.scratch.mhcCarry == nil || len(r.scratch.mhcCarry.pre) != numTok {
			r.scratch.mhcCarry = newV41MHCCarry(numTok)
		}
	}

	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	eps := float32(cfg.RMSNormEps)
	hcIters, hcEps := v41HCParams(cfg)
	toks := r.tokensForLocked(state.SeqID, numTok)
	st := r.stateForLocked(state.SeqID)

	if err := r.model.v41Layer(layerIdx, toks, r.workX, r.workStreams, full, hd, nH, H, eps, hcIters, hcEps, routeCfg, st, &r.scratch, nil); err != nil {
		return err
	}
	r.cpuLayersExecuted.Add(1)
	return r.packState(state)
}

func (r *ModelV41StageRunner) RunHead(ctx context.Context, state *v41pipeline.MHCHiddenState) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.collapseHeadLocked(state)
}

func (r *ModelV41StageRunner) RunSlice(ctx context.Context, state *v41pipeline.MHCHiddenState) error {
	if r.slice.HasEmbed {
		if err := r.RunEmbed(ctx, state); err != nil {
			return err
		}
	}
	for l := r.slice.StartLayer; l < r.slice.EndLayer; l++ {
		if err := r.RunLayer(ctx, l, r.engramSet[l], state); err != nil {
			return err
		}
	}
	if r.slice.HasHead {
		if err := r.RunHead(ctx, state); err != nil {
			return err
		}
	}
	return nil
}
