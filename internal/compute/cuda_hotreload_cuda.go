//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
extern uint64_t fcuda_hotreload_replay_launches(int slot);
extern uint64_t fcuda_hotreload_argpack_replay_launches(int slot);
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

var (
	cudaHRSlots           [cudaHRSlotCount]cudaHRSlotState
	cudaHRGraphGeneration uint64
)

func init() {
	for i := range cudaHRSlots {
		cudaHRSlots[i].history = []cudaHRSlotEntry{{generation: 0, symbol: "builtin"}}
	}
	nvrtcAvailableFn = func() bool {
		nvrtcInitMu.Lock()
		defer nvrtcInitMu.Unlock()
		return C.fcuda_nvrtc_init() != 0
	}
}

func resolveCUDAHotReloadPTX(ctx context.Context, req CUDAHotReloadRequest, defaultArch string) ([]byte, float64, error) {
	arch := strings.TrimSpace(req.Arch)
	if arch == "" {
		arch = defaultArch
	}
	var img []byte
	var compileMs float64
	if strings.TrimSpace(req.PTXBase64) != "" {
		var err error
		img, err = decodeCUDAHotReloadPTX(req.PTXBase64)
		if err != nil {
			return nil, 0, err
		}
	} else {
		ptx, dur, err := CompileCUDAHotReloadPTX(ctx, req.SourcePath, req.SourceCode, arch)
		if err != nil {
			return nil, float64(dur.Microseconds()) / 1000.0, err
		}
		img = ptx
		compileMs = float64(dur.Microseconds()) / 1000.0
	}
	if !IsELFCubinImage(img) && currentNVJitLinkHook() != nil {
		t0 := time.Now()
		art, err := CompileHeaderlessToCubin(ctx, SinglePassCubinRequest{
			PTX:            img,
			Entry:          strings.TrimSpace(req.Symbol),
			SMArch:         arch,
			MaxRegs:        DefaultHotReloadMaxRegs,
			MaxSharedBytes: EffectiveHotReloadMaxSharedBytes(req.SharedMemBytes),
		})
		compileMs += float64(time.Since(t0).Microseconds()) / 1000.0
		if err != nil {
			if !errors.Is(err, ErrNVJitLinkNotRegistered) {
				return nil, compileMs, err
			}
		} else if len(art.Cubin) > 0 {
			return art.Cubin, compileMs, nil
		}
	}
	return img, compileMs, nil
}

func runCUDAHotReloadShadowCanary(
	ctx context.Context,
	refFn, candFn SlotCanaryRunner,
	c2Provider TierC2LogitsProvider,
) (TierC1Report, <-chan TierC2Report, error) {
	c1, err := RunTierC1MicroCanary(ctx, TierC1Config{
		Shapes: []int{1, 7, 33, 129, 512},
	}, refFn, candFn)
	if err != nil {
		return c1, nil, err
	}
	if c2Provider == nil {
		return c1, nil, nil
	}
	c2Ch := LaunchTierC2KLGateAsync(ctx, TierC2Config{
		TokenCount: DefaultTierC2TokenCount,
		MaxMeanKL:  DefaultTierC2MaxMeanKL,
		MaxTokenKL: DefaultTierC2MaxTokenKL,
	}, c2Provider)
	return c1, c2Ch, nil
}

func runCUDAHotReloadFallbackEscape(ctx context.Context, req FallbackEscapeRequest) (FallbackEscapeResult, error) {
	return ExecuteIsolatedFallbackEscape(ctx, req)
}

func loadPTXIntoSlot(slot int, ptx []byte, symbol string, blockDim, sharedMem int) (int, error) {
	if len(ptx) == 0 {
		return sharedMem, errors.New("empty ptx image")
	}
	if len(symbol) == 0 || len(symbol) >= 128 {
		return sharedMem, errors.New("invalid kernel symbol length")
	}
	report, err := ValidateHotReloadImagePreLoad(ptx, symbol, sharedMem)
	if err != nil {
		return sharedMem, fmt.Errorf("pre-load Stage-B cubin 7-vector audit failed: %w", err)
	}
	effShared := sharedMem
	if IsELFCubinImage(ptx) {
		effShared = ResolveCubinAlignedSharedMemBytes(sharedMem, report, 0, "")
	}
	var symBuf [128]C.char
	for i := 0; i < len(symbol); i++ {
		symBuf[i] = C.char(symbol[i])
	}
	var errBuf [512]C.char
	rc := C.fcuda_hotreload_load_ptx(
		C.int(slot),
		unsafe.Pointer(&ptx[0]),
		C.size_t(len(ptx)),
		&symBuf[0],
		C.int(blockDim),
		C.int(effShared),
		&errBuf[0],
		C.int(len(errBuf)),
	)
	if rc != 0 {
		msg := strings.TrimSpace(C.GoString(&errBuf[0]))
		if msg == "" {
			msg = fmt.Sprintf("fcuda_hotreload_load_ptx returned %d", int(rc))
		}
		return effShared, errors.New(msg)
	}
	if IsELFCubinImage(ptx) {
		var localBytes, numRegs, sharedBytes C.int
		if rc := C.fcuda_hotreload_func_attrs(C.int(slot), &localBytes, &numRegs, &sharedBytes); rc != 0 {
			_ = C.fcuda_hotreload_unload(C.int(slot))
			return effShared, fmt.Errorf("compute: post-load fcuda_hotreload_func_attrs failed (rc=%d); unloaded cubin slot", int(rc))
		}
		maxShared := EffectiveHotReloadMaxSharedBytes(effShared)
		if err := CrossCheckPostLoadFuncAttrs(PostLoadFuncAttrs{
			LocalSizeBytes:  int(localBytes),
			NumRegs:         int(numRegs),
			SharedSizeBytes: int(sharedBytes),
		}, DefaultHotReloadMaxRegs, maxShared); err != nil {
			_ = C.fcuda_hotreload_unload(C.int(slot))
			return effShared, err
		}
	}
	if !publishHotReloadEpochRCU(slot, blockDim, effShared) {
		C.fcuda_graph_reset()
	}
	C.fcuda_qwen4moe_graph_reset()
	setCUDAHotReloadSlotActive(slot, true)
	atomic.AddUint64(&cudaHRGraphGeneration, 1)
	return effShared, nil
}

func ensureCUDADeviceForHotReload() (string, error) {
	if cudaDev != nil {
		return cudaDev.tier, nil
	}
	var name [256]C.char
	var sm C.int
	var total C.size_t
	if C.fcuda_init(&name[0], 256, &sm, &total) != 0 {
		return "", errors.New("cuda device unavailable")
	}
	return "sm_" + itoaC(int(sm)), nil
}

func HotReloadCUDAKernel(ctx context.Context, req CUDAHotReloadRequest) (CUDAHotReloadReceipt, error) {
	if argSlot, opName, ok := parseCUDAHotReloadArgPackSlot(req.Op); ok {
		return hotReloadCUDAArgPackKernel(ctx, argSlot, opName, req)
	}
	slotIdx, opName, err := parseCUDAHotReloadSlot(req.Op)
	if err != nil {
		return CUDAHotReloadReceipt{Op: req.Op, Status: "rejected", Reason: err.Error()}, err
	}
	if C.fcuda_hotreload_available() == 0 {
		err := errors.New("cuda driver API (libcuda.so.1) unavailable for hot reload")
		return CUDAHotReloadReceipt{Op: opName, Status: "rejected", Reason: err.Error()}, err
	}
	defaultArch, err := ensureCUDADeviceForHotReload()
	if err != nil {
		return CUDAHotReloadReceipt{Op: opName, Status: "rejected", Reason: err.Error()}, err
	}

	symbol := strings.TrimSpace(req.Symbol)
	if symbol == "" {
		symbol = defaultCUDAHotReloadSymbol(opName)
	}
	blockDim := req.blockDimOrDefault()
	ptx, compileMs, err := resolveCUDAHotReloadPTX(ctx, req, defaultArch)
	if err != nil {
		return CUDAHotReloadReceipt{
			Op:        opName,
			Symbol:    symbol,
			Status:    "rejected",
			CompileMs: compileMs,
			Reason:    err.Error(),
		}, err
	}
	digest := sha256Digest(ptx)

	slotState := &cudaHRSlots[slotIdx]
	if slotIdx == cudaHRSlotArgmax && cudaArgmaxSlot.Status().Armed {
		cudaArgmaxSlot.Disarm()
	}
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	prev := slotState.history[len(slotState.history)-1]
	newGen := prev.generation + 1

	cudaMu.Lock()
	defer cudaMu.Unlock()

	parityChecked := req.parityEnabled()
	tol := req.parityTolerance()
	iters := req.benchmarkItersOrDefault()

	receipt := CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             symbol,
		Generation:         prev.generation,
		PreviousGeneration: prev.generation,
		ArtifactDigest:     digest,
		CompileMs:          compileMs,
		ParityChecked:      parityChecked,
		ParityPassed:       !parityChecked,
	}

	evalStart := time.Now()
	baseOut, baseUs, baseCached, err := getOrRunBaselineLocked(slotIdx, slotState, prev, iters)
	if err != nil {
		receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		receipt.Status = "rejected"
		receipt.Reason = fmt.Sprintf("baseline execution failed: %v", err)
		return receipt, err
	}
	receipt.BaselineCached = baseCached
	receipt.BaselineUs = baseUs

	effSharedMem, err := loadPTXIntoSlot(slotIdx, ptx, symbol, blockDim, req.SharedMemBytes)
	if err != nil {
		receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		receipt.Status = "rejected"
		receipt.Reason = err.Error()
		return receipt, err
	}

	candOut, candUs, err := runCUDAHotReloadOpBench(slotIdx, iters)
	if err != nil {
		_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
		receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		receipt.Status = "rejected"
		receipt.Reason = fmt.Sprintf("candidate execution failed: %v", err)
		return receipt, err
	}
	receipt.SwappedUs = candUs
	if candUs > 0 {
		receipt.SpeedupX = baseUs / candUs
	}

	if parityChecked {
		maxDiff, ok := compareFloatSlices(baseOut, candOut, tol)
		receipt.MaxAbsDiff = maxDiff
		receipt.ParityPassed = ok
		if !ok {
			_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
			receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			receipt.Status = "rejected"
			receipt.Reason = fmt.Sprintf("parity mismatch: max_abs_diff=%g exceeds tol=%g", maxDiff, tol)
			return receipt, errors.New(receipt.Reason)
		}
	}

	if req.RollbackOnRegression && receipt.SpeedupX > 0 {
		regTol := req.regressionTolerancePct()
		if receipt.SpeedupX < 1.0-regTol/100.0 {
			_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
			receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			receipt.Status = "rolled_back"
			receipt.Reason = fmt.Sprintf("performance regression: speedup_x=%.4f below threshold %.4f", receipt.SpeedupX, 1.0-regTol/100.0)
			return receipt, errors.New(receipt.Reason)
		}
	}

	receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
	slotState.history = append(slotState.history, cudaHRSlotEntry{
		generation:     newGen,
		ptx:            ptx,
		symbol:         symbol,
		blockDim:       blockDim,
		sharedMemBytes: effSharedMem,
		digest:         digest,
		nvrtcCompileMs: compileMs,
	})
	if !publishHotReloadEpochRCU(slotIdx, blockDim, effSharedMem) {
		C.fcuda_graph_reset()
	}
	receipt.Generation = newGen
	receipt.Status = "applied"
	receipt.Launches = uint64(C.fcuda_hotreload_launches(C.int(slotIdx)))
	C.fcuda_hotreload_reset_launches(C.int(slotIdx))
	return receipt, nil
}

func getOrRunBaselineLocked(slotIdx int, slotState *cudaHRSlotState, entry cudaHRSlotEntry, iters int) ([]float32, float64, bool, error) {
	return getOrRunBaselineWithBench(slotState, entry, iters, func(it int) ([]float32, float64, error) {
		return runCUDAHotReloadOpBench(slotIdx, it)
	})
}

type compiledBatchCandidate struct {
	ptx       []byte
	symbol    string
	blockDim  int
	digest    string
	compileMs float64
	err       error
}

func HotReloadCUDABatch(ctx context.Context, req CUDAHotReloadBatchRequest) (CUDAHotReloadBatchReceipt, error) {
	if argSlot, opName, ok := parseCUDAHotReloadArgPackSlot(req.Op); ok {
		return hotReloadCUDAArgPackBatch(ctx, argSlot, opName, req)
	}
	totalStart := time.Now()
	slotIdx, opName, err := parseCUDAHotReloadSlot(req.Op)
	if err != nil {
		return CUDAHotReloadBatchReceipt{Op: req.Op, WinnerIndex: -1}, err
	}
	if len(req.Candidates) == 0 {
		return CUDAHotReloadBatchReceipt{Op: opName, WinnerIndex: -1}, errors.New("at least one candidate is required")
	}
	if C.fcuda_hotreload_available() == 0 {
		return CUDAHotReloadBatchReceipt{Op: opName, WinnerIndex: -1}, errors.New("cuda driver API (libcuda.so.1) unavailable for hot reload")
	}
	defaultArch, err := ensureCUDADeviceForHotReload()
	if err != nil {
		return CUDAHotReloadBatchReceipt{Op: opName, WinnerIndex: -1}, err
	}

	n := len(req.Candidates)
	maxConc := req.MaxConcurrency
	if maxConc <= 0 || maxConc > n {
		maxConc = n
	}

	compiled := make([]compiledBatchCandidate, n)
	compileStart := time.Now()
	sem := make(chan struct{}, maxConc)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			cand := req.Candidates[idx]
			if strings.TrimSpace(cand.Op) != "" {
				if cSlot, _, cErr := parseCUDAHotReloadSlot(cand.Op); cErr != nil {
					compiled[idx].err = cErr
					return
				} else if cSlot != slotIdx {
					compiled[idx].err = fmt.Errorf("candidate %d op %q does not match batch op %q", idx, cand.Op, opName)
					return
				}
			}
			symbol := strings.TrimSpace(cand.Symbol)
			if symbol == "" {
				symbol = defaultCUDAHotReloadSymbol(opName)
			}
			ptx, compileMs, cErr := resolveCUDAHotReloadPTX(ctx, cand, defaultArch)
			compiled[idx] = compiledBatchCandidate{
				ptx:       ptx,
				symbol:    symbol,
				blockDim:  cand.blockDimOrDefault(),
				compileMs: compileMs,
				err:       cErr,
			}
			if cErr == nil {
				compiled[idx].digest = sha256Digest(ptx)
			}
		}(i)
	}
	wg.Wait()
	compileWallMs := float64(time.Since(compileStart).Microseconds()) / 1000.0

	results := make([]CUDAHotReloadReceipt, n)
	if !req.ContinueOnError {
		for i := 0; i < n; i++ {
			if compiled[i].err != nil {
				results[i] = CUDAHotReloadReceipt{
					Op:        opName,
					Symbol:    compiled[i].symbol,
					Status:    "rejected",
					CompileMs: compiled[i].compileMs,
					Reason:    compiled[i].err.Error(),
				}
				return CUDAHotReloadBatchReceipt{
					Op:            opName,
					WinnerIndex:   -1,
					TotalWallMs:   float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs: compileWallMs,
					Results:       results,
				}, compiled[i].err
			}
		}
	}

	slotState := &cudaHRSlots[slotIdx]
	if slotIdx == cudaHRSlotArgmax && cudaArgmaxSlot.Status().Armed {
		cudaArgmaxSlot.Disarm()
	}
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	prev := slotState.history[len(slotState.history)-1]
	newGen := prev.generation + 1

	cudaMu.Lock()
	defer cudaMu.Unlock()

	skip := make([]bool, n)
	for i := 0; i < n; i++ {
		skip[i] = compiled[i].err != nil
	}
	benchFn := func(it int) ([]float32, float64, error) {
		return runCUDAHotReloadOpBench(slotIdx, it)
	}
	prepop := prepopulateBatchBaselines(slotState, prev, req.Candidates, skip, req.ContinueOnError, benchFn)

	winnerIdx := -1
	bestSpeedup := 0.0
	anyBaselineCached := false

	for i := 0; i < n; i++ {
		cand := req.Candidates[i]
		c := compiled[i]
		if c.err != nil {
			results[i] = CUDAHotReloadReceipt{
				Op:                 opName,
				Symbol:             c.symbol,
				Generation:         prev.generation,
				PreviousGeneration: prev.generation,
				Status:             "rejected",
				CompileMs:          c.compileMs,
				Reason:             c.err.Error(),
			}
			continue
		}

		parityChecked := cand.parityEnabled()
		tol := cand.parityTolerance()
		iters := cand.benchmarkItersOrDefault()
		rec := CUDAHotReloadReceipt{
			Op:                 opName,
			Symbol:             c.symbol,
			Generation:         prev.generation,
			PreviousGeneration: prev.generation,
			ArtifactDigest:     c.digest,
			CompileMs:          c.compileMs,
			ParityChecked:      parityChecked,
			ParityPassed:       !parityChecked,
		}

		evalStart := time.Now()
		baseOut, baseUs, baseCached, bErr := prepop.lookupBaseline(slotState, prev, iters, benchFn)
		if baseCached {
			anyBaselineCached = true
		}
		if bErr != nil {
			rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			rec.Status = "rejected"
			rec.Reason = fmt.Sprintf("baseline execution failed: %v", bErr)
			results[i] = rec
			if !req.ContinueOnError {
				_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
				return CUDAHotReloadBatchReceipt{
					Op:               opName,
					WinnerIndex:      -1,
					WinnerGeneration: prev.generation,
					BaselineCached:   anyBaselineCached,
					TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs:    compileWallMs,
					Results:          results,
				}, bErr
			}
			continue
		}
		rec.BaselineCached = baseCached
		rec.BaselineUs = baseUs

		if _, lErr := loadPTXIntoSlot(slotIdx, c.ptx, c.symbol, c.blockDim, cand.SharedMemBytes); lErr != nil {
			rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			rec.Status = "rejected"
			rec.Reason = lErr.Error()
			results[i] = rec
			if !req.ContinueOnError {
				_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
				return CUDAHotReloadBatchReceipt{
					Op:               opName,
					WinnerIndex:      -1,
					WinnerGeneration: prev.generation,
					BaselineCached:   anyBaselineCached,
					TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs:    compileWallMs,
					Results:          results,
				}, lErr
			}
			continue
		}

		candOut, candUs, rErr := runCUDAHotReloadOpBench(slotIdx, iters)
		if rErr != nil {
			rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			rec.Status = "rejected"
			rec.Reason = fmt.Sprintf("candidate execution failed: %v", rErr)
			results[i] = rec
			_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
			if !req.ContinueOnError {
				return CUDAHotReloadBatchReceipt{
					Op:               opName,
					WinnerIndex:      -1,
					WinnerGeneration: prev.generation,
					BaselineCached:   anyBaselineCached,
					TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs:    compileWallMs,
					Results:          results,
				}, rErr
			}
			continue
		}

		rec.Launches = uint64(C.fcuda_hotreload_launches(C.int(slotIdx)))
		rec.SwappedUs = candUs
		if candUs > 0 {
			rec.SpeedupX = baseUs / candUs
		}
		if parityChecked {
			maxDiff, ok := compareFloatSlices(baseOut, candOut, tol)
			rec.MaxAbsDiff = maxDiff
			rec.ParityPassed = ok
			if !ok {
				rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
				rec.Status = "rejected"
				rec.Reason = fmt.Sprintf("parity mismatch: max_abs_diff=%g exceeds tol=%g", maxDiff, tol)
				results[i] = rec
				_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
				if !req.ContinueOnError {
					return CUDAHotReloadBatchReceipt{
						Op:               opName,
						WinnerIndex:      -1,
						WinnerGeneration: prev.generation,
						BaselineCached:   anyBaselineCached,
						TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
						CompileWallMs:    compileWallMs,
						Results:          results,
					}, errors.New(rec.Reason)
				}
				continue
			}
		}

		if cand.RollbackOnRegression && rec.SpeedupX > 0 {
			regTol := cand.regressionTolerancePct()
			if rec.SpeedupX < 1.0-regTol/100.0 {
				rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
				rec.Status = "rolled_back"
				rec.Reason = fmt.Sprintf("performance regression: speedup_x=%.4f below threshold %.4f", rec.SpeedupX, 1.0-regTol/100.0)
				results[i] = rec
				_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
				continue
			}
		}

		rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		rec.Status = "evaluated"
		results[i] = rec
		if winnerIdx < 0 || rec.SpeedupX > bestSpeedup {
			winnerIdx = i
			bestSpeedup = rec.SpeedupX
		}
	}

	batchReceipt := CUDAHotReloadBatchReceipt{
		Op:               opName,
		WinnerIndex:      winnerIdx,
		WinnerGeneration: prev.generation,
		BaselineCached:   anyBaselineCached,
		CompileWallMs:    compileWallMs,
		Results:          results,
	}

	if winnerIdx < 0 {
		_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
		batchReceipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
		return batchReceipt, errors.New("no candidate passed parity and regression checks")
	}

	winCand := req.Candidates[winnerIdx]
	winComp := compiled[winnerIdx]
	winLaunches := results[winnerIdx].Launches
	winEffSharedMem, err := loadPTXIntoSlot(slotIdx, winComp.ptx, winComp.symbol, winComp.blockDim, winCand.SharedMemBytes)
	if err != nil {
		_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
		batchReceipt.WinnerIndex = -1
		batchReceipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
		return batchReceipt, err
	}

	slotState.history = append(slotState.history, cudaHRSlotEntry{
		generation:     newGen,
		ptx:            winComp.ptx,
		symbol:         winComp.symbol,
		blockDim:       winComp.blockDim,
		sharedMemBytes: winEffSharedMem,
		digest:         winComp.digest,
		nvrtcCompileMs: winComp.compileMs,
	})
	results[winnerIdx].Generation = newGen
	results[winnerIdx].Status = "applied"
	results[winnerIdx].Launches = batchWinnerLaunches(winLaunches, uint64(C.fcuda_hotreload_launches(C.int(slotIdx))))
	batchReceipt.WinnerGeneration = newGen
	batchReceipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
	return batchReceipt, nil
}

func RollbackCUDAKernel(_ context.Context, op string, targetGen int) (CUDAHotReloadReceipt, error) {
	if argSlot, opName, ok := parseCUDAHotReloadArgPackSlot(op); ok {
		return rollbackCUDAArgPackKernel(argSlot, opName, targetGen)
	}
	slotIdx, opName, err := parseCUDAHotReloadSlot(op)
	if err != nil {
		return CUDAHotReloadReceipt{Op: op, Status: "rejected", Reason: err.Error()}, err
	}
	slotState := &cudaHRSlots[slotIdx]
	if slotIdx == cudaHRSlotArgmax && cudaArgmaxSlot.Status().Armed {
		cudaArgmaxSlot.Disarm()
	}
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	curr := slotState.history[len(slotState.history)-1]
	if curr.generation == 0 {
		return CUDAHotReloadReceipt{
			Op:                 opName,
			Symbol:             "builtin",
			Generation:         0,
			PreviousGeneration: 0,
			Status:             "rolled_back",
		}, nil
	}

	targetIdx := len(slotState.history) - 2
	if targetGen >= 0 {
		found := -1
		for i, e := range slotState.history {
			if e.generation == targetGen {
				found = i
				break
			}
		}
		if found < 0 {
			err := fmt.Errorf("generation %d not found for op %s", targetGen, opName)
			return CUDAHotReloadReceipt{Op: opName, Generation: curr.generation, Status: "rejected", Reason: err.Error()}, err
		}
		targetIdx = found
	}
	target := slotState.history[targetIdx]

	cudaMu.Lock()
	defer cudaMu.Unlock()

	if err := restoreCUDAHotReloadSlotLocked(slotIdx, target); err != nil {
		return CUDAHotReloadReceipt{Op: opName, Generation: curr.generation, Status: "rejected", Reason: err.Error()}, err
	}
	if !publishHotReloadEpochRCU(slotIdx, target.blockDim, target.sharedMemBytes) {
		C.fcuda_graph_reset()
	}
	slotState.history = slotState.history[:targetIdx+1]
	slotState.pruneBaselinesAfter(target.generation)
	return CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             target.symbol,
		Generation:         target.generation,
		PreviousGeneration: curr.generation,
		Status:             "rolled_back",
		ArtifactDigest:     target.digest,
		Launches:           uint64(C.fcuda_hotreload_launches(C.int(slotIdx))),
	}, nil
}

func CUDAHotReloadStatus() (bool, []CUDAHotReloadSlotStatus) {
	avail := C.fcuda_hotreload_available() != 0
	activeGraphGen := atomic.LoadUint64(&cudaHRGraphGeneration)
	out := make([]CUDAHotReloadSlotStatus, 0, len(cudaHROpNames))
	for idx, name := range cudaHROpNames {
		s := &cudaHRSlots[idx]
		s.mu.Lock()
		curr := s.history[len(s.history)-1]
		s.mu.Unlock()
		launches := uint64(C.fcuda_hotreload_launches(C.int(idx)))
		replayLaunches := uint64(C.fcuda_hotreload_replay_launches(C.int(idx)))
		if replayLaunches < launches {
			replayLaunches = launches
		}
		symbol := curr.symbol
		gen := curr.generation
		digest := curr.digest
		blockDim := curr.blockDim
		if idx == cudaHRSlotArgmax && gen == 0 {
			if slotSt := cudaArgmaxSlot.Status(); slotSt.Armed {
				symbol = HotKernelArgmaxF32
				gen = int(slotSt.Generation)
				digest = slotSt.Digest
				blockDim = 256
				if slotSt.Launches > launches {
					launches = slotSt.Launches
				}
				if launches > replayLaunches {
					replayLaunches = launches
				}
			}
		}
		st := CUDAHotReloadSlotStatus{
			Op:                    name,
			Active:                C.fcuda_hotreload_active(C.int(idx)) != 0,
			Symbol:                symbol,
			Generation:            gen,
			ActiveGraphGeneration: activeGraphGen,
			ArtifactDigest:        digest,
			BlockDim:              blockDim,
			NVRTCCompileMs:        curr.nvrtcCompileMs,
			Launches:              launches,
			LiveDecodeLaunches:    replayLaunches,
		}
		if spec, ok := hotReloadSlotSpec(idx); ok {
			st.ModelFamilies = spec.ModelFamilies
			st.WitnessScope = spec.WitnessScope
		}
		out = append(out, st)
	}
	return avail, out
}

func restoreCUDAHotReloadSlotLocked(slot int, entry cudaHRSlotEntry) error {
	if entry.generation == 0 || len(entry.ptx) == 0 {
		if rc := C.fcuda_hotreload_unload(C.int(slot)); rc != 0 {
			return fmt.Errorf("fcuda_hotreload_unload returned %d", int(rc))
		}
		if !publishHotReloadEpochRCU(slot, 0, 0) {
			C.fcuda_graph_reset()
		}
		C.fcuda_qwen4moe_graph_reset()
		setCUDAHotReloadSlotActive(slot, false)
		atomic.AddUint64(&cudaHRGraphGeneration, 1)
		return nil
	}
	_, err := loadPTXIntoSlot(slot, entry.ptx, entry.symbol, entry.blockDim, entry.sharedMemBytes)
	return err
}

func loadArgPackPTXIntoSlot(slot int, ptx []byte, symbol string, blockDim, sharedMem int) (int, error) {
	if len(ptx) == 0 {
		return sharedMem, errors.New("empty ptx image")
	}
	if len(symbol) == 0 || len(symbol) >= 128 {
		return sharedMem, errors.New("invalid kernel symbol length")
	}
	report, err := ValidateHotReloadImagePreLoad(ptx, symbol, sharedMem)
	if err != nil {
		return sharedMem, fmt.Errorf("pre-load Stage-B cubin 7-vector audit failed: %w", err)
	}
	effShared := sharedMem
	if IsELFCubinImage(ptx) {
		effShared = ResolveCubinAlignedSharedMemBytes(sharedMem, report, 0, "")
	}
	var symBuf [128]C.char
	for i := 0; i < len(symbol); i++ {
		symBuf[i] = C.char(symbol[i])
	}
	var errBuf [512]C.char
	rc := C.fcuda_hotreload_argpack_load(
		C.int(slot),
		unsafe.Pointer(&ptx[0]),
		C.size_t(len(ptx)),
		&symBuf[0],
		C.int(blockDim),
		C.int(effShared),
		&errBuf[0],
		C.int(len(errBuf)),
	)
	if rc != 0 {
		msg := strings.TrimSpace(C.GoString(&errBuf[0]))
		if msg == "" {
			msg = fmt.Sprintf("fcuda_hotreload_argpack_load returned %d", int(rc))
		}
		return effShared, errors.New(msg)
	}
	if !publishHotReloadEpochRCU(cudaHRArgPackBase+slot, blockDim, effShared) {
		C.fcuda_graph_reset()
	}
	C.fcuda_qwen4moe_graph_reset()
	atomic.AddUint64(&cudaHRGraphGeneration, 1)
	return effShared, nil
}

func CUDAHotReloadArgPackStatus() (bool, []CUDAHotReloadSlotStatus) {
	avail := C.fcuda_hotreload_available() != 0
	activeGraphGen := atomic.LoadUint64(&cudaHRGraphGeneration)
	out := make([]CUDAHotReloadSlotStatus, 0, len(cudaHRArgPackOpNames))
	for idx, name := range cudaHRArgPackOpNames {
		s := &cudaHRArgPackSlots[idx]
		s.mu.Lock()
		curr := s.history[len(s.history)-1]
		s.mu.Unlock()
		launches := uint64(C.fcuda_hotreload_argpack_launches(C.int(idx)))
		replayLaunches := uint64(C.fcuda_hotreload_argpack_replay_launches(C.int(idx)))
		if replayLaunches < launches {
			replayLaunches = launches
		}
		out = append(out, CUDAHotReloadSlotStatus{
			Op:                    name,
			Active:                C.fcuda_hotreload_argpack_active(C.int(idx)) != 0,
			Symbol:                curr.symbol,
			Generation:            curr.generation,
			ActiveGraphGeneration: activeGraphGen,
			ArtifactDigest:        curr.digest,
			BlockDim:              curr.blockDim,
			NVRTCCompileMs:        curr.nvrtcCompileMs,
			Launches:              launches,
			LiveDecodeLaunches:    replayLaunches,
			ModelFamilies:         []string{"qwen4moe"},
			WitnessScope:          "argpack",
		})
	}
	return avail, out
}

func restoreCUDAHotReloadArgPackSlotLocked(slot int, entry cudaHRSlotEntry) error {
	if entry.generation == 0 || len(entry.ptx) == 0 {
		if rc := C.fcuda_hotreload_argpack_unload(C.int(slot)); rc != 0 {
			return fmt.Errorf("fcuda_hotreload_argpack_unload returned %d", int(rc))
		}
		if !publishHotReloadEpochRCU(cudaHRArgPackBase+slot, 0, 0) {
			C.fcuda_graph_reset()
		}
		C.fcuda_qwen4moe_graph_reset()
		atomic.AddUint64(&cudaHRGraphGeneration, 1)
		return nil
	}
	_, err := loadArgPackPTXIntoSlot(slot, entry.ptx, entry.symbol, entry.blockDim, entry.sharedMemBytes)
	return err
}

func hotReloadCUDAArgPackKernel(ctx context.Context, slotIdx int, opName string, req CUDAHotReloadRequest) (CUDAHotReloadReceipt, error) {
	if C.fcuda_hotreload_available() == 0 {
		err := errors.New("cuda driver API (libcuda.so.1) unavailable for hot reload")
		return CUDAHotReloadReceipt{Op: opName, Status: "rejected", Reason: err.Error()}, err
	}
	defaultArch, err := ensureCUDADeviceForHotReload()
	if err != nil {
		return CUDAHotReloadReceipt{Op: opName, Status: "rejected", Reason: err.Error()}, err
	}

	symbol := strings.TrimSpace(req.Symbol)
	if symbol == "" {
		symbol = defaultCUDAHotReloadSymbol(opName)
	}
	blockDim := argPackBlockDimOrDefault(req)
	ptx, compileMs, err := resolveCUDAHotReloadPTX(ctx, req, defaultArch)
	if err != nil {
		return CUDAHotReloadReceipt{
			Op:        opName,
			Symbol:    symbol,
			Status:    "rejected",
			CompileMs: compileMs,
			Reason:    err.Error(),
		}, err
	}
	targetArch := strings.TrimSpace(req.Arch)
	if targetArch == "" {
		targetArch = defaultArch
	}
	if err := verifyArgPackSlotImage(ptx, symbol, targetArch); err != nil {
		return CUDAHotReloadReceipt{
			Op:        opName,
			Symbol:    symbol,
			Status:    "rejected",
			CompileMs: compileMs,
			Reason:    err.Error(),
		}, err
	}
	digest := sha256Digest(ptx)

	slotState := &cudaHRArgPackSlots[slotIdx]
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	prev := slotState.history[len(slotState.history)-1]
	newGen := prev.generation + 1

	cudaMu.Lock()
	defer cudaMu.Unlock()

	parityChecked := req.parityEnabled()
	tol := req.parityTolerance()
	iters := req.benchmarkItersOrDefault()

	receipt := CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             symbol,
		Generation:         prev.generation,
		PreviousGeneration: prev.generation,
		ArtifactDigest:     digest,
		CompileMs:          compileMs,
		ParityChecked:      parityChecked,
		ParityPassed:       !parityChecked,
	}

	benchFn := func(it int) ([]float32, float64, error) {
		return runCUDAHotReloadArgPackBench(slotIdx, it)
	}

	evalStart := time.Now()
	baseOut, baseUs, baseCached, err := getOrRunBaselineWithBench(slotState, prev, iters, benchFn)
	if err != nil {
		receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		receipt.Status = "rejected"
		receipt.Reason = fmt.Sprintf("baseline execution failed: %v", err)
		return receipt, err
	}
	receipt.BaselineCached = baseCached
	receipt.BaselineUs = baseUs

	effSharedMem, err := loadArgPackPTXIntoSlot(slotIdx, ptx, symbol, blockDim, req.SharedMemBytes)
	if err != nil {
		receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		receipt.Status = "rejected"
		receipt.Reason = err.Error()
		return receipt, err
	}

	candOut, candUs, err := runCUDAHotReloadArgPackBench(slotIdx, iters)
	if err != nil {
		_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
		receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		receipt.Status = "rejected"
		receipt.Reason = fmt.Sprintf("candidate execution failed: %v", err)
		return receipt, err
	}
	receipt.SwappedUs = candUs
	if candUs > 0 {
		receipt.SpeedupX = baseUs / candUs
	}

	if parityChecked {
		maxDiff, ok := compareFloatSlices(baseOut, candOut, tol)
		receipt.MaxAbsDiff = maxDiff
		receipt.ParityPassed = ok
		if !ok {
			_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
			receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			receipt.Status = "rejected"
			receipt.Reason = fmt.Sprintf("parity mismatch: max_abs_diff=%g exceeds tol=%g", maxDiff, tol)
			return receipt, errors.New(receipt.Reason)
		}
	}

	if req.RollbackOnRegression && receipt.SpeedupX > 0 {
		regTol := req.regressionTolerancePct()
		if receipt.SpeedupX < 1.0-regTol/100.0 {
			_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
			receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			receipt.Status = "rolled_back"
			receipt.Reason = fmt.Sprintf("performance regression: speedup_x=%.4f below threshold %.4f", receipt.SpeedupX, 1.0-regTol/100.0)
			return receipt, errors.New(receipt.Reason)
		}
	}

	receipt.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
	slotState.history = append(slotState.history, cudaHRSlotEntry{
		generation:     newGen,
		ptx:            ptx,
		symbol:         symbol,
		blockDim:       blockDim,
		sharedMemBytes: effSharedMem,
		digest:         digest,
		nvrtcCompileMs: compileMs,
	})
	receipt.Generation = newGen
	receipt.Status = "applied"
	receipt.Launches = uint64(C.fcuda_hotreload_argpack_launches(C.int(slotIdx)))
	C.fcuda_hotreload_argpack_reset_launches(C.int(slotIdx))
	return receipt, nil
}

func hotReloadCUDAArgPackBatch(ctx context.Context, slotIdx int, opName string, req CUDAHotReloadBatchRequest) (CUDAHotReloadBatchReceipt, error) {
	totalStart := time.Now()
	if len(req.Candidates) == 0 {
		return CUDAHotReloadBatchReceipt{Op: opName, WinnerIndex: -1}, errors.New("at least one candidate is required")
	}
	if C.fcuda_hotreload_available() == 0 {
		return CUDAHotReloadBatchReceipt{Op: opName, WinnerIndex: -1}, errors.New("cuda driver API (libcuda.so.1) unavailable for hot reload")
	}
	defaultArch, err := ensureCUDADeviceForHotReload()
	if err != nil {
		return CUDAHotReloadBatchReceipt{Op: opName, WinnerIndex: -1}, err
	}

	n := len(req.Candidates)
	maxConc := req.MaxConcurrency
	if maxConc <= 0 || maxConc > n {
		maxConc = n
	}

	compiled := make([]compiledBatchCandidate, n)
	compileStart := time.Now()
	sem := make(chan struct{}, maxConc)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			cand := req.Candidates[idx]
			if strings.TrimSpace(cand.Op) != "" {
				cSlot, _, ok := parseCUDAHotReloadArgPackSlot(cand.Op)
				if !ok {
					compiled[idx].err = fmt.Errorf("candidate %d op %q is not a valid argpack slot", idx, cand.Op)
					return
				}
				if cSlot != slotIdx {
					compiled[idx].err = fmt.Errorf("candidate %d op %q does not match batch op %q", idx, cand.Op, opName)
					return
				}
			}
			symbol := strings.TrimSpace(cand.Symbol)
			if symbol == "" {
				symbol = defaultCUDAHotReloadSymbol(opName)
			}
			ptx, compileMs, cErr := resolveCUDAHotReloadPTX(ctx, cand, defaultArch)
			if cErr == nil {
				targetArch := strings.TrimSpace(cand.Arch)
				if targetArch == "" {
					targetArch = defaultArch
				}
				cErr = verifyArgPackSlotImage(ptx, symbol, targetArch)
			}
			compiled[idx] = compiledBatchCandidate{
				ptx:       ptx,
				symbol:    symbol,
				blockDim:  argPackBlockDimOrDefault(cand),
				compileMs: compileMs,
				err:       cErr,
			}
			if cErr == nil {
				compiled[idx].digest = sha256Digest(ptx)
			}
		}(i)
	}
	wg.Wait()
	compileWallMs := float64(time.Since(compileStart).Microseconds()) / 1000.0

	results := make([]CUDAHotReloadReceipt, n)
	if !req.ContinueOnError {
		for i := 0; i < n; i++ {
			if compiled[i].err != nil {
				results[i] = CUDAHotReloadReceipt{
					Op:        opName,
					Symbol:    compiled[i].symbol,
					Status:    "rejected",
					CompileMs: compiled[i].compileMs,
					Reason:    compiled[i].err.Error(),
				}
				return CUDAHotReloadBatchReceipt{
					Op:            opName,
					WinnerIndex:   -1,
					TotalWallMs:   float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs: compileWallMs,
					Results:       results,
				}, compiled[i].err
			}
		}
	}

	slotState := &cudaHRArgPackSlots[slotIdx]
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	prev := slotState.history[len(slotState.history)-1]
	newGen := prev.generation + 1

	cudaMu.Lock()
	defer cudaMu.Unlock()

	skip := make([]bool, n)
	for i := 0; i < n; i++ {
		skip[i] = compiled[i].err != nil
	}
	benchFn := func(it int) ([]float32, float64, error) {
		return runCUDAHotReloadArgPackBench(slotIdx, it)
	}
	prepop := prepopulateBatchBaselines(slotState, prev, req.Candidates, skip, req.ContinueOnError, benchFn)

	winnerIdx := -1
	bestSpeedup := 0.0
	anyBaselineCached := false

	for i := 0; i < n; i++ {
		cand := req.Candidates[i]
		c := compiled[i]
		if c.err != nil {
			results[i] = CUDAHotReloadReceipt{
				Op:                 opName,
				Symbol:             c.symbol,
				Generation:         prev.generation,
				PreviousGeneration: prev.generation,
				Status:             "rejected",
				CompileMs:          c.compileMs,
				Reason:             c.err.Error(),
			}
			continue
		}

		parityChecked := cand.parityEnabled()
		tol := cand.parityTolerance()
		iters := cand.benchmarkItersOrDefault()
		rec := CUDAHotReloadReceipt{
			Op:                 opName,
			Symbol:             c.symbol,
			Generation:         prev.generation,
			PreviousGeneration: prev.generation,
			ArtifactDigest:     c.digest,
			CompileMs:          c.compileMs,
			ParityChecked:      parityChecked,
			ParityPassed:       !parityChecked,
		}

		evalStart := time.Now()
		baseOut, baseUs, baseCached, bErr := prepop.lookupBaseline(slotState, prev, iters, benchFn)
		if baseCached {
			anyBaselineCached = true
		}
		if bErr != nil {
			rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			rec.Status = "rejected"
			rec.Reason = fmt.Sprintf("baseline execution failed: %v", bErr)
			results[i] = rec
			if !req.ContinueOnError {
				_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
				return CUDAHotReloadBatchReceipt{
					Op:               opName,
					WinnerIndex:      -1,
					WinnerGeneration: prev.generation,
					BaselineCached:   anyBaselineCached,
					TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs:    compileWallMs,
					Results:          results,
				}, bErr
			}
			continue
		}
		rec.BaselineCached = baseCached
		rec.BaselineUs = baseUs

		if _, lErr := loadArgPackPTXIntoSlot(slotIdx, c.ptx, c.symbol, c.blockDim, cand.SharedMemBytes); lErr != nil {
			rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			rec.Status = "rejected"
			rec.Reason = lErr.Error()
			results[i] = rec
			if !req.ContinueOnError {
				_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
				return CUDAHotReloadBatchReceipt{
					Op:               opName,
					WinnerIndex:      -1,
					WinnerGeneration: prev.generation,
					BaselineCached:   anyBaselineCached,
					TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs:    compileWallMs,
					Results:          results,
				}, lErr
			}
			continue
		}

		candOut, candUs, rErr := runCUDAHotReloadArgPackBench(slotIdx, iters)
		if rErr != nil {
			rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
			rec.Status = "rejected"
			rec.Reason = fmt.Sprintf("candidate execution failed: %v", rErr)
			results[i] = rec
			_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
			if !req.ContinueOnError {
				return CUDAHotReloadBatchReceipt{
					Op:               opName,
					WinnerIndex:      -1,
					WinnerGeneration: prev.generation,
					BaselineCached:   anyBaselineCached,
					TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs:    compileWallMs,
					Results:          results,
				}, rErr
			}
			continue
		}

		rec.Launches = uint64(C.fcuda_hotreload_argpack_launches(C.int(slotIdx)))
		rec.SwappedUs = candUs
		if candUs > 0 {
			rec.SpeedupX = baseUs / candUs
		}
		if parityChecked {
			maxDiff, ok := compareFloatSlices(baseOut, candOut, tol)
			rec.MaxAbsDiff = maxDiff
			rec.ParityPassed = ok
			if !ok {
				rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
				rec.Status = "rejected"
				rec.Reason = fmt.Sprintf("parity mismatch: max_abs_diff=%g exceeds tol=%g", maxDiff, tol)
				results[i] = rec
				_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
				if !req.ContinueOnError {
					return CUDAHotReloadBatchReceipt{
						Op:               opName,
						WinnerIndex:      -1,
						WinnerGeneration: prev.generation,
						BaselineCached:   anyBaselineCached,
						TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
						CompileWallMs:    compileWallMs,
						Results:          results,
					}, errors.New(rec.Reason)
				}
				continue
			}
		}

		if cand.RollbackOnRegression && rec.SpeedupX > 0 {
			regTol := cand.regressionTolerancePct()
			if rec.SpeedupX < 1.0-regTol/100.0 {
				rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
				rec.Status = "rolled_back"
				rec.Reason = fmt.Sprintf("performance regression: speedup_x=%.4f below threshold %.4f", rec.SpeedupX, 1.0-regTol/100.0)
				results[i] = rec
				_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
				continue
			}
		}

		rec.EvalMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
		rec.Status = "evaluated"
		results[i] = rec
		if winnerIdx < 0 || rec.SpeedupX > bestSpeedup {
			winnerIdx = i
			bestSpeedup = rec.SpeedupX
		}
	}

	batchReceipt := CUDAHotReloadBatchReceipt{
		Op:               opName,
		WinnerIndex:      winnerIdx,
		WinnerGeneration: prev.generation,
		BaselineCached:   anyBaselineCached,
		CompileWallMs:    compileWallMs,
		Results:          results,
	}

	if winnerIdx < 0 {
		_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
		batchReceipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
		return batchReceipt, errors.New("no candidate passed parity and regression checks")
	}

	winCand := req.Candidates[winnerIdx]
	winComp := compiled[winnerIdx]
	winLaunches := results[winnerIdx].Launches
	winEffSharedMem, err := loadArgPackPTXIntoSlot(slotIdx, winComp.ptx, winComp.symbol, winComp.blockDim, winCand.SharedMemBytes)
	if err != nil {
		_ = restoreCUDAHotReloadArgPackSlotLocked(slotIdx, prev)
		batchReceipt.WinnerIndex = -1
		batchReceipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
		return batchReceipt, err
	}

	slotState.history = append(slotState.history, cudaHRSlotEntry{
		generation:     newGen,
		ptx:            winComp.ptx,
		symbol:         winComp.symbol,
		blockDim:       winComp.blockDim,
		sharedMemBytes: winEffSharedMem,
		digest:         winComp.digest,
		nvrtcCompileMs: winComp.compileMs,
	})
	results[winnerIdx].Generation = newGen
	results[winnerIdx].Status = "applied"
	results[winnerIdx].Launches = batchWinnerLaunches(winLaunches, uint64(C.fcuda_hotreload_argpack_launches(C.int(slotIdx))))
	C.fcuda_hotreload_argpack_reset_launches(C.int(slotIdx))
	batchReceipt.WinnerGeneration = newGen
	batchReceipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
	return batchReceipt, nil
}

func runCUDAHotReloadArgPackBench(slotIdx, iters int) ([]float32, float64, error) {
	if iters <= 0 {
		iters = 1
	}
	switch slotIdx {
	case cudaHRArgPackSlotQwen4MoEDecodeGateUp, cudaHRArgPackSlotQwen4MoEDecodeDown:
		const nExp, topK, inter, hidden = 16, 8, 512, 2048
		const q4kBlockBytes = 144
		gStride := inter * (hidden / 256) * q4kBlockBytes
		dStride := hidden * (inter / 256) * q4kBlockBytes
		gSlab := make([]byte, nExp*gStride)
		uSlab := make([]byte, nExp*gStride)
		dSlab := make([]byte, nExp*dStride)
		for i := 0; i < len(gSlab); i += q4kBlockBytes {
			gSlab[i+1] = 0x3C
			uSlab[i+1] = 0x3C
			gSlab[i+4] = byte((i/q4kBlockBytes)%17 + 1)
			uSlab[i+4] = byte((i/q4kBlockBytes)%13 + 1)
		}
		for i := 0; i < len(dSlab); i += q4kBlockBytes {
			dSlab[i+1] = 0x3C
			dSlab[i+4] = byte((i/q4kBlockBytes)%11 + 1)
		}
		ids := []int32{0, 1, 2, 3, 4, 5, 6, 7}
		weights := []float32{0.20, 0.16, 0.14, 0.12, 0.11, 0.10, 0.09, 0.08}
		x := make([]float32, hidden)
		for i := range x {
			x[i] = float32(((i*11)%23)-11) * 0.03
		}
		dG := C.fcuda_malloc(C.size_t(len(gSlab)))
		dU := C.fcuda_malloc(C.size_t(len(uSlab)))
		dD := C.fcuda_malloc(C.size_t(len(dSlab)))
		dIDs := C.fcuda_malloc(C.size_t(len(ids) * 4))
		dW := C.fcuda_malloc(C.size_t(len(weights) * 4))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dOut := C.fcuda_malloc(C.size_t(hidden * 4))
		dMid := C.fcuda_malloc(C.size_t(topK * inter * 4))
		dDown := C.fcuda_malloc(C.size_t(topK * hidden * 4))
		ptrs := []unsafe.Pointer{dG, dU, dD, dIDs, dW, dX, dOut, dMid, dDown}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dG, unsafe.Pointer(&gSlab[0]), len(gSlab)},
			{dU, unsafe.Pointer(&uSlab[0]), len(uSlab)},
			{dD, unsafe.Pointer(&dSlab[0]), len(dSlab)},
			{dIDs, unsafe.Pointer(&ids[0]), len(ids) * 4},
			{dW, unsafe.Pointer(&weights[0]), len(weights) * 4},
			{dX, unsafe.Pointer(&x[0]), len(x) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_moe_q4k_mapped_lru_step_ex_f32(
				0, (*C.uint8_t)(dG), (*C.uint8_t)(dU), (*C.uint8_t)(dD),
				C.size_t(gStride), C.size_t(gStride), C.size_t(dStride),
				(*C.int)(dIDs), (*C.float)(dW), C.int(topK),
				(*C.float)(dX), (*C.float)(dOut), (*C.float)(dMid), (*C.float)(dDown),
				C.int(inter), C.int(hidden), 0,
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_moe_q4k_mapped_lru_step_ex_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, hidden)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4MoEAllVRAMGateUp, cudaHRArgPackSlotQwen4MoEAllVRAMDown:
		const nExp, topK, inter, hidden = 16, 8, 512, 2048
		const q4kBlockBytes = 144
		gStride := inter * (hidden / 256) * q4kBlockBytes
		dStride := hidden * (inter / 256) * q4kBlockBytes
		gSlab := make([]byte, nExp*gStride)
		uSlab := make([]byte, nExp*gStride)
		dSlab := make([]byte, nExp*dStride)
		for i := 0; i < len(gSlab); i += q4kBlockBytes {
			gSlab[i+1] = 0x3C
			uSlab[i+1] = 0x3C
			gSlab[i+4] = byte((i/q4kBlockBytes)%17 + 1)
			uSlab[i+4] = byte((i/q4kBlockBytes)%13 + 1)
		}
		for i := 0; i < len(dSlab); i += q4kBlockBytes {
			dSlab[i+1] = 0x3C
			dSlab[i+4] = byte((i/q4kBlockBytes)%11 + 1)
		}
		ids := []int32{0, 1, 2, 3, 4, 5, 6, 7}
		weights := []float32{0.20, 0.16, 0.14, 0.12, 0.11, 0.10, 0.09, 0.08}
		x := make([]float32, hidden)
		for i := range x {
			x[i] = float32(((i*11)%23)-11) * 0.03
		}
		dG := C.fcuda_malloc(C.size_t(len(gSlab)))
		dU := C.fcuda_malloc(C.size_t(len(uSlab)))
		dD := C.fcuda_malloc(C.size_t(len(dSlab)))
		dIDs := C.fcuda_malloc(C.size_t(len(ids) * 4))
		dW := C.fcuda_malloc(C.size_t(len(weights) * 4))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dOut := C.fcuda_malloc(C.size_t(hidden * 4))
		dMid := C.fcuda_malloc(C.size_t(topK * inter * 4))
		ptrs := []unsafe.Pointer{dG, dU, dD, dIDs, dW, dX, dOut, dMid}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dG, unsafe.Pointer(&gSlab[0]), len(gSlab)},
			{dU, unsafe.Pointer(&uSlab[0]), len(uSlab)},
			{dD, unsafe.Pointer(&dSlab[0]), len(dSlab)},
			{dIDs, unsafe.Pointer(&ids[0]), len(ids) * 4},
			{dW, unsafe.Pointer(&weights[0]), len(weights) * 4},
			{dX, unsafe.Pointer(&x[0]), len(x) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		hGPtrs := make([]unsafe.Pointer, nExp)
		hUPtrs := make([]unsafe.Pointer, nExp)
		hDPtrs := make([]unsafe.Pointer, nExp)
		for e := 0; e < nExp; e++ {
			hGPtrs[e] = unsafe.Add(dG, e*gStride)
			hUPtrs[e] = unsafe.Add(dU, e*gStride)
			hDPtrs[e] = unsafe.Add(dD, e*dStride)
		}
		var devGPtrs, devUPtrs, devDPtrs unsafe.Pointer
		if rc := C.fcuda_qwen4moe_alloc_ptr_table(&hGPtrs[0], C.int(nExp), &devGPtrs); rc != 0 {
			return nil, 0, fmt.Errorf("alloc gate ptr table failed: %d", int(rc))
		}
		defer C.fcuda_qwen4moe_free_ptr_table(devGPtrs)
		if rc := C.fcuda_qwen4moe_alloc_ptr_table(&hUPtrs[0], C.int(nExp), &devUPtrs); rc != 0 {
			return nil, 0, fmt.Errorf("alloc up ptr table failed: %d", int(rc))
		}
		defer C.fcuda_qwen4moe_free_ptr_table(devUPtrs)
		if rc := C.fcuda_qwen4moe_alloc_ptr_table(&hDPtrs[0], C.int(nExp), &devDPtrs); rc != 0 {
			return nil, 0, fmt.Errorf("alloc down ptr table failed: %d", int(rc))
		}
		defer C.fcuda_qwen4moe_free_ptr_table(devDPtrs)
		runStep := func() error {
			rc := C.fcuda_qwen4moe_moe_q4k_allvram_ptrs_step_f32(
				(*unsafe.Pointer)(devGPtrs), (*unsafe.Pointer)(devUPtrs), (*unsafe.Pointer)(devDPtrs),
				(*C.int)(dIDs), (*C.float)(dW), C.int(topK),
				(*C.float)(dX), (*C.float)(dOut), (*C.float)(dMid),
				C.int(inter), C.int(hidden), 0,
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_moe_q4k_allvram_ptrs_step_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, hidden)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4MHCInjectRMSNorm:
		const hcCount, hidden = 4, 256
		streams := make([]float32, hcCount*hidden)
		downInj := make([]float32, hcCount)
		blockOut := make([]float32, hidden)
		normW := make([]float32, hidden)
		for i := range streams {
			streams[i] = float32(((i*13)%47)-23) * 0.02
		}
		for i := range downInj {
			downInj[i] = 0.2 + float32(i)*0.1
		}
		for i := range blockOut {
			blockOut[i] = float32(((i*7)%31)-15) * 0.03
			normW[i] = 0.9 + float32(i%7)*0.02
		}
		dStreams := C.fcuda_malloc(C.size_t(len(streams) * 4))
		dDown := C.fcuda_malloc(C.size_t(len(downInj) * 4))
		dBlock := C.fcuda_malloc(C.size_t(len(blockOut) * 4))
		dNormW := C.fcuda_malloc(C.size_t(len(normW) * 4))
		dNext := C.fcuda_malloc(C.size_t(len(streams) * 4))
		ptrs := []unsafe.Pointer{dStreams, dDown, dBlock, dNormW, dNext}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dStreams, unsafe.Pointer(&streams[0]), len(streams) * 4},
			{dDown, unsafe.Pointer(&downInj[0]), len(downInj) * 4},
			{dBlock, unsafe.Pointer(&blockOut[0]), len(blockOut) * 4},
			{dNormW, unsafe.Pointer(&normW[0]), len(normW) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_mhc_inject_rmsnorm_f32(
				(*C.float)(dStreams), (*C.float)(dDown), 0, (*C.float)(dBlock),
				(*C.float)(dNormW), (*C.float)(dNext), nil,
				C.int(hcCount), C.int(hidden), C.float(1e-6), 1,
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_mhc_inject_rmsnorm_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, len(streams))
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dNext, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4MHCSiLUUpCollapseQ8:
		const hcCount, hidden, hcRank = 4, 256, 32
		downInj := make([]float32, hcRank)
		for i := range downInj {
			downInj[i] = float32(((i*5)%19)-9) * 0.05
		}
		wUp := make([]int8, hcCount*hidden*hcRank)
		for i := range wUp {
			wUp[i] = int8(((i * 11) % 61) - 30)
		}
		wScale := make([]float32, hcCount*hidden*(hcRank/32))
		for i := range wScale {
			wScale[i] = 0.02 + float32(i%7)*0.004
		}
		normed := make([]float32, hcCount*hidden)
		for i := range normed {
			normed[i] = float32(((i*13)%37)-18) * 0.03
		}
		dDown := C.fcuda_malloc(C.size_t(len(downInj) * 4))
		dW := C.fcuda_malloc(C.size_t(len(wUp)))
		dScale := C.fcuda_malloc(C.size_t(len(wScale) * 4))
		dNorm := C.fcuda_malloc(C.size_t(len(normed) * 4))
		dOut := C.fcuda_malloc(C.size_t(hidden * 4))
		ptrs := []unsafe.Pointer{dDown, dW, dScale, dNorm, dOut}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dDown, unsafe.Pointer(&downInj[0]), len(downInj) * 4},
			{dW, unsafe.Pointer(&wUp[0]), len(wUp)},
			{dScale, unsafe.Pointer(&wScale[0]), len(wScale) * 4},
			{dNorm, unsafe.Pointer(&normed[0]), len(normed) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_mhc_silu_up_collapse_q8_f32(
				(*C.float)(dDown), dW, (*C.float)(dScale), 2,
				(*C.float)(dNorm), (*C.float)(dOut), nil,
				C.int(hcCount), C.int(hidden), C.int(hcRank),
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_mhc_silu_up_collapse_q8_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, hidden)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4MoESharedGateUp:
		const outDim, inDim = 256, 256
		const q4kBlockBytes = 144
		wBytes := outDim * (inDim / 256) * q4kBlockBytes
		wg := make([]byte, wBytes)
		wu := make([]byte, wBytes)
		for i := 0; i < wBytes; i += q4kBlockBytes {
			wg[i+1] = 0x3C
			wu[i+1] = 0x3C
			wg[i+4] = byte((i/q4kBlockBytes)%19 + 1)
			wu[i+4] = byte((i/q4kBlockBytes)%13 + 1)
		}
		x := make([]float32, inDim)
		for i := range x {
			x[i] = float32(((i*11)%43)-21) * 0.04
		}
		dWG := C.fcuda_malloc(C.size_t(wBytes))
		dWU := C.fcuda_malloc(C.size_t(wBytes))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(outDim * 4))
		ptrs := []unsafe.Pointer{dWG, dWU, dX, dY}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dWG, unsafe.Pointer(&wg[0]), wBytes},
			{dWU, unsafe.Pointer(&wu[0]), wBytes},
			{dX, unsafe.Pointer(&x[0]), len(x) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_q4k_gate_up_swiglu_f32(
				(*C.uint8_t)(dWG), (*C.uint8_t)(dWU), (*C.float)(dX), (*C.float)(dY),
				C.int(outDim), C.int(inDim), 0,
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_q4k_gate_up_swiglu_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4Q6KLMHead:
		const outDim, inDim, p = 16384, 2048, 1
		const q6kBlockBytes = 210
		blocksPerRow := inDim / 256
		wBytes := outDim * blocksPerRow * q6kBlockBytes
		w := make([]byte, wBytes)
		for row := 0; row < outDim; row++ {
			for b := 0; b < blocksPerRow; b++ {
				off := (row*blocksPerRow + b) * q6kBlockBytes
				w[off+208] = 0x00
				w[off+209] = 0x3C
				for j := 0; j < 208; j++ {
					w[off+j] = byte((row*5 + b*3 + j) & 0x3F)
				}
			}
		}
		x := make([]float32, inDim)
		for i := range x {
			x[i] = float32(((i*13)%37)-18) * 0.04
		}
		dW := C.fcuda_malloc(C.size_t(wBytes))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(outDim * 4))
		ptrs := []unsafe.Pointer{dW, dX, dY}
		for _, ptr := range ptrs {
			if ptr == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, ptr := range ptrs {
				C.fcuda_free(ptr)
			}
		}()
		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(wBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d w failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_q6k_matmul_fast_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p), 0)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_q6k_matmul_fast_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4MoEPrefillPtrsGateUp, cudaHRArgPackSlotQwen4MoEPrefillPtrsDown:
		const P, nExp, topK, inter, hidden = 256, 16, 8, 512, 2048
		const q4kBlockBytes = 144
		gStride := inter * (hidden / 256) * q4kBlockBytes
		dStride := hidden * (inter / 256) * q4kBlockBytes
		gSlab := make([]byte, nExp*gStride)
		uSlab := make([]byte, nExp*gStride)
		dSlab := make([]byte, nExp*dStride)
		for i := 0; i < len(gSlab); i += q4kBlockBytes {
			gSlab[i+1] = 0x3C
			uSlab[i+1] = 0x3C
			gSlab[i+4] = byte((i/q4kBlockBytes)%17 + 1)
			uSlab[i+4] = byte((i/q4kBlockBytes)%13 + 1)
		}
		for i := 0; i < len(dSlab); i += q4kBlockBytes {
			dSlab[i+1] = 0x3C
			dSlab[i+4] = byte((i/q4kBlockBytes)%11 + 1)
		}
		logits := make([]float32, P*nExp)
		for i := range logits {
			logits[i] = float32(((i*7)%17)-8) * 0.1
		}
		x := make([]float32, P*hidden)
		for i := range x {
			x[i] = float32(((i*11)%23)-11) * 0.02
		}
		dG := C.fcuda_malloc(C.size_t(len(gSlab)))
		dU := C.fcuda_malloc(C.size_t(len(uSlab)))
		dD := C.fcuda_malloc(C.size_t(len(dSlab)))
		dL := C.fcuda_malloc(C.size_t(len(logits) * 4))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(P * hidden * 4))
		ptrs := []unsafe.Pointer{dG, dU, dD, dL, dX, dY}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dG, unsafe.Pointer(&gSlab[0]), len(gSlab)},
			{dU, unsafe.Pointer(&uSlab[0]), len(uSlab)},
			{dD, unsafe.Pointer(&dSlab[0]), len(dSlab)},
			{dL, unsafe.Pointer(&logits[0]), len(logits) * 4},
			{dX, unsafe.Pointer(&x[0]), len(x) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		hGPtrs := make([]unsafe.Pointer, nExp)
		hUPtrs := make([]unsafe.Pointer, nExp)
		hDPtrs := make([]unsafe.Pointer, nExp)
		for e := 0; e < nExp; e++ {
			hGPtrs[e] = unsafe.Add(dG, e*gStride)
			hUPtrs[e] = unsafe.Add(dU, e*gStride)
			hDPtrs[e] = unsafe.Add(dD, e*dStride)
		}
		var devGPtrs, devUPtrs, devDPtrs unsafe.Pointer
		if rc := C.fcuda_qwen4moe_alloc_ptr_table(&hGPtrs[0], C.int(nExp), &devGPtrs); rc != 0 {
			return nil, 0, fmt.Errorf("alloc gate ptr table failed: %d", int(rc))
		}
		defer C.fcuda_qwen4moe_free_ptr_table(devGPtrs)
		if rc := C.fcuda_qwen4moe_alloc_ptr_table(&hUPtrs[0], C.int(nExp), &devUPtrs); rc != 0 {
			return nil, 0, fmt.Errorf("alloc up ptr table failed: %d", int(rc))
		}
		defer C.fcuda_qwen4moe_free_ptr_table(devUPtrs)
		if rc := C.fcuda_qwen4moe_alloc_ptr_table(&hDPtrs[0], C.int(nExp), &devDPtrs); rc != 0 {
			return nil, 0, fmt.Errorf("alloc down ptr table failed: %d", int(rc))
		}
		defer C.fcuda_qwen4moe_free_ptr_table(devDPtrs)
		runStep := func() error {
			rc := C.fcuda_qwen4moe_moe_q4k_ptrs_prefill_grouped_f32(
				devGPtrs, devUPtrs, devDPtrs,
				(*C.float)(dL), (*C.float)(dX), (*C.float)(dY),
				C.int(P), C.int(nExp), C.int(topK), 1, C.int(inter), C.int(hidden),
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_moe_q4k_ptrs_prefill_grouped_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, P*hidden)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4PrefillQ8GEMM:
		const outDim, inDim, p, block = 2048, 2048, 512, 32
		codes, scales, x := makeDetQ80PrefillFixture(outDim, inDim, p, block)
		dCodes := C.fcuda_malloc(C.size_t(len(codes)))
		dScales := C.fcuda_malloc(C.size_t(len(scales) * 4))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(p * outDim * 4))
		ptrs := []unsafe.Pointer{dCodes, dScales, dX, dY}
		for _, ptr := range ptrs {
			if ptr == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, ptr := range ptrs {
				C.fcuda_free(ptr)
			}
		}()
		if rc := C.fcuda_h2d_checked(dCodes, unsafe.Pointer(&codes[0]), C.size_t(len(codes))); rc != 0 {
			return nil, 0, fmt.Errorf("h2d codes failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dScales, unsafe.Pointer(&scales[0]), C.size_t(len(scales)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d scales failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_q8_matmul_prefill_f32(
				(*C.int8_t)(dCodes), (*C.float)(dScales), (*C.float)(dX), (*C.float)(dY),
				C.int(outDim), C.int(inDim), C.int(p), C.int(block),
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_q8_matmul_prefill_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, p*outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4MoEBatchDecodeGateUp, cudaHRArgPackSlotQwen4MoEBatchDecodeDown:
		const B, nExp, topK, inter, hidden = 8, 16, 8, 512, 2048
		const q4kBlockBytes = 144
		gStride := inter * (hidden / 256) * q4kBlockBytes
		dStride := hidden * (inter / 256) * q4kBlockBytes
		gSlab := make([]byte, nExp*gStride)
		uSlab := make([]byte, nExp*gStride)
		dSlab := make([]byte, nExp*dStride)
		for i := 0; i < len(gSlab); i += q4kBlockBytes {
			gSlab[i+1] = 0x3C
			uSlab[i+1] = 0x3C
			gSlab[i+4] = byte((i/q4kBlockBytes)%17 + 1)
			uSlab[i+4] = byte((i/q4kBlockBytes)%13 + 1)
		}
		for i := 0; i < len(dSlab); i += q4kBlockBytes {
			dSlab[i+1] = 0x3C
			dSlab[i+4] = byte((i/q4kBlockBytes)%11 + 1)
		}
		logits := make([]float32, B*nExp)
		for i := range logits {
			logits[i] = float32(((i*7)%17)-8) * 0.1
		}
		x := make([]float32, B*hidden)
		for i := range x {
			x[i] = float32(((i*11)%23)-11) * 0.02
		}
		dG := C.fcuda_malloc(C.size_t(len(gSlab)))
		dU := C.fcuda_malloc(C.size_t(len(uSlab)))
		dD := C.fcuda_malloc(C.size_t(len(dSlab)))
		dL := C.fcuda_malloc(C.size_t(len(logits) * 4))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(B * hidden * 4))
		ptrs := []unsafe.Pointer{dG, dU, dD, dL, dX, dY}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dG, unsafe.Pointer(&gSlab[0]), len(gSlab)},
			{dU, unsafe.Pointer(&uSlab[0]), len(uSlab)},
			{dD, unsafe.Pointer(&dSlab[0]), len(dSlab)},
			{dL, unsafe.Pointer(&logits[0]), len(logits) * 4},
			{dX, unsafe.Pointer(&x[0]), len(x) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32(
				(*C.uint8_t)(dG), (*C.uint8_t)(dU), (*C.uint8_t)(dD),
				C.size_t(gStride), C.size_t(gStride), C.size_t(dStride),
				(*C.float)(dL), (*C.float)(dX), (*C.float)(dY),
				C.int(B), C.int(nExp), C.int(topK), 1, C.int(inter), C.int(hidden),
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32 (B=%d) failed: %d", B, int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, B*hidden)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	case cudaHRArgPackSlotQwen4QSADecodeAttend:
		const B, nHeads, nKVHeads, headDim, rotaryDim = 1, 16, 2, 256, 64
		const ctxLen = 16384
		const curPosVal = ctxLen - 1
		qRawLen := B * nHeads * headDim * 2
		kvInLen := B * nKVHeads * headDim
		cacheLen := ctxLen * nKVHeads * headDim
		qRaw := make([]float32, qRawLen)
		for i := range qRaw {
			qRaw[i] = float32(((i*13)%29)-14) * 0.02
		}
		kIn := make([]float32, kvInLen)
		vIn := make([]float32, kvInLen)
		for i := range kIn {
			kIn[i] = float32(((i*7)%19)-9) * 0.02
			vIn[i] = float32(((i*11)%23)-11) * 0.02
		}
		qNormW := make([]float32, headDim)
		kNormW := make([]float32, headDim)
		for i := range qNormW {
			qNormW[i] = 0.05
			kNormW[i] = 0.05
		}
		kCache := make([]float32, cacheLen)
		vCache := make([]float32, cacheLen)
		for i := 0; i < cacheLen; i++ {
			kCache[i] = float32(((i*17)%31)-15) * 0.015
			vCache[i] = float32(((i*19)%37)-18) * 0.015
		}
		dQRaw := C.fcuda_malloc(C.size_t(len(qRaw) * 4))
		dKIn := C.fcuda_malloc(C.size_t(len(kIn) * 4))
		dVIn := C.fcuda_malloc(C.size_t(len(vIn) * 4))
		dQNorm := C.fcuda_malloc(C.size_t(len(qNormW) * 4))
		dKNorm := C.fcuda_malloc(C.size_t(len(kNormW) * 4))
		dKCache := C.fcuda_malloc(C.size_t(len(kCache) * 4))
		dVCache := C.fcuda_malloc(C.size_t(len(vCache) * 4))
		dOut := C.fcuda_malloc(C.size_t(B * nHeads * headDim * 4))
		ptrs := []unsafe.Pointer{dQRaw, dKIn, dVIn, dQNorm, dKNorm, dKCache, dVCache, dOut}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dQRaw, unsafe.Pointer(&qRaw[0]), len(qRaw) * 4},
			{dKIn, unsafe.Pointer(&kIn[0]), len(kIn) * 4},
			{dVIn, unsafe.Pointer(&vIn[0]), len(vIn) * 4},
			{dQNorm, unsafe.Pointer(&qNormW[0]), len(qNormW) * 4},
			{dKNorm, unsafe.Pointer(&kNormW[0]), len(kNormW) * 4},
			{dKCache, unsafe.Pointer(&kCache[0]), len(kCache) * 4},
			{dVCache, unsafe.Pointer(&vCache[0]), len(vCache) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		kcPtrs := []unsafe.Pointer{dKCache}
		vcPtrs := []unsafe.Pointer{dVCache}
		curPos := []C.int{C.int(curPosVal)}
		posT := []C.int{C.int(curPosVal)}
		posH := []C.int{C.int(curPosVal)}
		posW := []C.int{C.int(curPosVal)}
		runStep := func() error {
			rc := C.fcuda_qwen4moe_qsa_step_batch_ptrs_f32(
				(*C.float)(dQRaw), (*C.float)(dKIn), (*C.float)(dVIn),
				(*C.float)(dQNorm), (*C.float)(dKNorm),
				&kcPtrs[0], &vcPtrs[0],
				&curPos[0], &posT[0], &posH[0], &posW[0],
				(*C.float)(dOut), C.int(B), C.int(nHeads), C.int(nKVHeads), C.int(headDim), C.int(rotaryDim),
				C.double(10000000.0), C.int(11), C.int(11), C.float(1e-6), 1, 1,
			)
			runtime.KeepAlive(kcPtrs)
			runtime.KeepAlive(vcPtrs)
			runtime.KeepAlive(curPos)
			runtime.KeepAlive(posT)
			runtime.KeepAlive(posH)
			runtime.KeepAlive(posW)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen4moe_qsa_step_batch_ptrs_f32 (ctx=%d) failed: %d", ctxLen, int(rc))
			}
			return nil
		}
		if err := runStep(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		out := make([]float32, B*nHeads*headDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		C.fcuda_event_elapsed_ms_start()
		for i := 0; i < iters; i++ {
			if err := runStep(); err != nil {
				_ = C.fcuda_event_elapsed_ms_end()
				return nil, 0, err
			}
		}
		elapsedMs := float64(C.fcuda_event_elapsed_ms_end())
		return out, (elapsedMs * 1000.0) / float64(iters), nil

	default:
		return nil, 0, fmt.Errorf("invalid argpack hotreload slot %d", slotIdx)
	}
}

func rollbackCUDAArgPackKernel(slotIdx int, opName string, targetGen int) (CUDAHotReloadReceipt, error) {
	slotState := &cudaHRArgPackSlots[slotIdx]
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	curr := slotState.history[len(slotState.history)-1]
	if curr.generation == 0 {
		return CUDAHotReloadReceipt{
			Op:                 opName,
			Symbol:             "builtin",
			Generation:         0,
			PreviousGeneration: 0,
			Status:             "rolled_back",
		}, nil
	}

	targetIdx := len(slotState.history) - 2
	if targetGen >= 0 {
		found := -1
		for i, e := range slotState.history {
			if e.generation == targetGen {
				found = i
				break
			}
		}
		if found < 0 {
			err := fmt.Errorf("generation %d not found for op %s", targetGen, opName)
			return CUDAHotReloadReceipt{Op: opName, Generation: curr.generation, Status: "rejected", Reason: err.Error()}, err
		}
		targetIdx = found
	}
	target := slotState.history[targetIdx]

	cudaMu.Lock()
	defer cudaMu.Unlock()

	launchesBefore := uint64(C.fcuda_hotreload_argpack_launches(C.int(slotIdx)))
	if target.generation == 0 || len(target.ptx) == 0 {
		if rc := C.fcuda_hotreload_argpack_unload(C.int(slotIdx)); rc != 0 {
			err := fmt.Errorf("fcuda_hotreload_argpack_unload returned %d", int(rc))
			return CUDAHotReloadReceipt{Op: opName, Generation: curr.generation, Status: "rejected", Reason: err.Error()}, err
		}
		if !publishHotReloadEpochRCU(cudaHRArgPackBase+slotIdx, 0, 0) {
			C.fcuda_graph_reset()
		}
		C.fcuda_qwen4moe_graph_reset()
		atomic.AddUint64(&cudaHRGraphGeneration, 1)
	} else {
		if _, err := loadArgPackPTXIntoSlot(slotIdx, target.ptx, target.symbol, target.blockDim, target.sharedMemBytes); err != nil {
			return CUDAHotReloadReceipt{Op: opName, Generation: curr.generation, Status: "rejected", Reason: err.Error()}, err
		}
	}

	slotState.history = slotState.history[:targetIdx+1]
	return CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             target.symbol,
		Generation:         target.generation,
		PreviousGeneration: curr.generation,
		Status:             "rolled_back",
		ArtifactDigest:     target.digest,
		Launches:           launchesBefore,
	}, nil
}

func runCUDAHotReloadOpBench(slotIdx, iters int) ([]float32, float64, error) {
	switch slotIdx {
	case cudaHRSlotRMSNorm:
		const rows, n = 4, 1024
		const eps = float32(1e-5)
		x := make([]float32, rows*n)
		w := make([]float32, n)
		for i := range x {
			x[i] = float32(((i*17)%97)-48) * 0.05
		}
		for i := range w {
			w[i] = 0.75 + float32((i%13))*0.04
		}
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dW := C.fcuda_malloc(C.size_t(len(w) * 4))
		dY := C.fcuda_malloc(C.size_t(len(x) * 4))
		if dX == nil || dW == nil || dY == nil {
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dW != nil {
				C.fcuda_free(dW)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(len(w)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d w failed: %d", int(rc))
		}

		C.fcuda_rmsnorm_f32((*C.float)(dX), (*C.float)(dW), (*C.float)(dY), C.int(rows), C.int(n), C.float(eps))
		C.fcuda_sync()

		out := make([]float32, len(x))
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_rmsnorm_f32((*C.float)(dX), (*C.float)(dW), (*C.float)(dY), C.int(rows), C.int(n), C.float(eps))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotSwiGLU:
		const n = 4096
		g := make([]float32, n)
		u := make([]float32, n)
		for i := range g {
			g[i] = float32(((i*13)%83)-41) * 0.08
			u[i] = float32(((i*7)%61)-30) * 0.05
		}
		dG := C.fcuda_malloc(C.size_t(n * 4))
		dU := C.fcuda_malloc(C.size_t(n * 4))
		dY := C.fcuda_malloc(C.size_t(n * 4))
		if dG == nil || dU == nil || dY == nil {
			if dG != nil {
				C.fcuda_free(dG)
			}
			if dU != nil {
				C.fcuda_free(dU)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dG)
		defer C.fcuda_free(dU)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dG, unsafe.Pointer(&g[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d g failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dU, unsafe.Pointer(&u[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d u failed: %d", int(rc))
		}

		C.fcuda_swiglu_f32((*C.float)(dG), (*C.float)(dU), (*C.float)(dY), C.int(n))
		C.fcuda_sync()

		out := make([]float32, n)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_swiglu_f32((*C.float)(dG), (*C.float)(dU), (*C.float)(dY), C.int(n))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotAdd:
		const n = 4096
		dstInit := make([]float32, n)
		src := make([]float32, n)
		for i := range dstInit {
			dstInit[i] = float32(i%53) * 0.03
			src[i] = float32(((i*11)%47)-23) * 0.04
		}
		dDst := C.fcuda_malloc(C.size_t(n * 4))
		dSrc := C.fcuda_malloc(C.size_t(n * 4))
		if dDst == nil || dSrc == nil {
			if dDst != nil {
				C.fcuda_free(dDst)
			}
			if dSrc != nil {
				C.fcuda_free(dSrc)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dDst)
		defer C.fcuda_free(dSrc)

		if rc := C.fcuda_h2d_checked(dDst, unsafe.Pointer(&dstInit[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d dst failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dSrc, unsafe.Pointer(&src[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d src failed: %d", int(rc))
		}

		C.fcuda_add_f32((*C.float)(dDst), (*C.float)(dSrc), C.int(n))
		C.fcuda_sync()

		out := make([]float32, n)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dDst, C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h dst failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_add_f32((*C.float)(dDst), (*C.float)(dSrc), C.int(n))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotArgmax:
		const n = 4096
		logits := make([]float32, n)
		for i := range logits {
			logits[i] = float32(((i*19)%101)-50) * 0.05
		}
		logits[1337] = 42.5
		dLogits := C.fcuda_malloc(C.size_t(n * 4))
		if dLogits == nil {
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dLogits)

		if rc := C.fcuda_h2d_checked(dLogits, unsafe.Pointer(&logits[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d logits failed: %d", int(rc))
		}

		idx := int(C.fcuda_argmax_f32((*C.float)(dLogits), C.int(n)))
		if idx < 0 {
			return nil, 0, fmt.Errorf("fcuda_argmax_f32 failed: %d", idx)
		}
		C.fcuda_sync()

		start := time.Now()
		for i := 0; i < iters; i++ {
			_ = C.fcuda_argmax_f32((*C.float)(dLogits), C.int(n))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return []float32{float32(idx)}, us, nil

	case cudaHRSlotQ4KGEMV:
		const outDim, inDim, p = 32, 256, 1
		const q4kBlockBytes = 144
		prevArm := C.fcuda_get_q4k_decode_arm()
		C.fcuda_set_q4k_decode_arm(0)
		defer C.fcuda_set_q4k_decode_arm(prevArm)
		wBytes := outDim * (inDim / 256) * q4kBlockBytes
		w := make([]byte, wBytes)
		for row := 0; row < outDim; row++ {
			off := row * q4kBlockBytes
			w[off] = 0x00
			w[off+1] = 0x3C
			w[off+2] = 0x00
			w[off+3] = 0x38
			for j := 4; j < q4kBlockBytes; j++ {
				w[off+j] = byte((row*7 + j) & 0xFF)
			}
		}
		x := make([]float32, inDim)
		for i := range x {
			x[i] = float32(((i*11)%43)-21) * 0.05
		}
		dW := C.fcuda_malloc(C.size_t(wBytes))
		dX := C.fcuda_malloc(C.size_t(inDim * 4))
		dY := C.fcuda_malloc(C.size_t(outDim * 4))
		if dW == nil || dX == nil || dY == nil {
			if dW != nil {
				C.fcuda_free(dW)
			}
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(wBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q4k failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(inDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}

		if rc := C.fcuda_q4k_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p)); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_q4k_matmul_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()

		out := make([]float32, outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(outDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_q4k_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p)); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_q4k_matmul_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQ80GEMV:
		const outDim, inDim, p, block = 32, 256, 1, 32
		codes := make([]int8, outDim*inDim)
		scales := make([]float32, outDim*(inDim/block))
		for i := range codes {
			codes[i] = int8(((i * 13) % 63) - 31)
		}
		for i := range scales {
			scales[i] = 0.02 + float32(i%9)*0.005
		}
		x := make([]float32, inDim)
		for i := range x {
			x[i] = float32(((i*17)%53)-26) * 0.04
		}
		dCodes := C.fcuda_malloc(C.size_t(len(codes)))
		dScales := C.fcuda_malloc(C.size_t(len(scales) * 4))
		dX := C.fcuda_malloc(C.size_t(inDim * 4))
		dY := C.fcuda_malloc(C.size_t(outDim * 4))
		if dCodes == nil || dScales == nil || dX == nil || dY == nil {
			if dCodes != nil {
				C.fcuda_free(dCodes)
			}
			if dScales != nil {
				C.fcuda_free(dScales)
			}
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dCodes)
		defer C.fcuda_free(dScales)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dCodes, unsafe.Pointer(&codes[0]), C.size_t(len(codes))); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q8 codes failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dScales, unsafe.Pointer(&scales[0]), C.size_t(len(scales)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q8 scales failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(inDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}

		if rc := C.fcuda_q8_matmul_f32((*C.int8_t)(dCodes), (*C.float)(dScales), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p), C.int(block)); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_q8_matmul_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()

		out := make([]float32, outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(outDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_q8_matmul_f32((*C.int8_t)(dCodes), (*C.float)(dScales), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p), C.int(block)); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_q8_matmul_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotRoPE:
		const pos, nHeads, headDim = 7, 8, 64
		const theta = 10000.0
		const n = nHeads * headDim
		xInit := make([]float32, n)
		for i := range xInit {
			xInit[i] = float32(((i*19)%71)-35) * 0.05
		}
		dX := C.fcuda_malloc(C.size_t(n * 4))
		if dX == nil {
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dX)

		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&xInit[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}

		C.fcuda_rope_f32((*C.float)(dX), C.int(pos), C.int(nHeads), C.int(headDim), C.double(theta))
		C.fcuda_sync()

		out := make([]float32, n)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dX, C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h x failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_rope_f32((*C.float)(dX), C.int(pos), C.int(nHeads), C.int(headDim), C.double(theta))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotFlashAttention:
		const nPos, maxPos, nH, nKV, hd = 16, 16, 4, 2, 64
		const scale = float32(1.0 / 8.0)
		q := make([]float32, nH*hd)
		k := make([]float32, nPos*nKV*hd)
		v := make([]float32, nPos*nKV*hd)
		for i := range q {
			q[i] = float32(((i*11)%47)-23) * 0.04
		}
		for i := range k {
			k[i] = float32(((i*7)%53)-26) * 0.03
			v[i] = float32(((i*13)%59)-29) * 0.03
		}
		dQ := C.fcuda_malloc(C.size_t(len(q) * 4))
		dK := C.fcuda_malloc(C.size_t(len(k) * 4))
		dV := C.fcuda_malloc(C.size_t(len(v) * 4))
		dOut := C.fcuda_malloc(C.size_t(len(q) * 4))
		if dQ == nil || dK == nil || dV == nil || dOut == nil {
			if dQ != nil {
				C.fcuda_free(dQ)
			}
			if dK != nil {
				C.fcuda_free(dK)
			}
			if dV != nil {
				C.fcuda_free(dV)
			}
			if dOut != nil {
				C.fcuda_free(dOut)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dQ)
		defer C.fcuda_free(dK)
		defer C.fcuda_free(dV)
		defer C.fcuda_free(dOut)

		if rc := C.fcuda_h2d_checked(dQ, unsafe.Pointer(&q[0]), C.size_t(len(q)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dK, unsafe.Pointer(&k[0]), C.size_t(len(k)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d k failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dV, unsafe.Pointer(&v[0]), C.size_t(len(v)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d v failed: %d", int(rc))
		}

		C.fcuda_flash_attention_f32((*C.float)(dQ), (*C.float)(dK), (*C.float)(dV), (*C.float)(dOut), C.int(nPos), C.int(maxPos), C.int(nH), C.int(nKV), C.int(hd), C.float(scale))
		C.fcuda_sync()

		out := make([]float32, len(q))
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_flash_attention_f32((*C.float)(dQ), (*C.float)(dK), (*C.float)(dV), (*C.float)(dOut), C.int(nPos), C.int(maxPos), C.int(nH), C.int(nKV), C.int(hd), C.float(scale))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotGDNDecode, cudaHRSlotGDNSSMDecode:
		const hidden, nK, nV, kHd, vHd, convKernel = 256, 2, 2, 128, 128, 4
		const convDim = 2*nK*kHd + nV*vHd
		const valueDim = nV * vHd
		const rmsEps = float32(1e-5)
		allocZeroed := func(bytes int) (unsafe.Pointer, error) {
			ptr := C.fcuda_malloc(C.size_t(bytes))
			if ptr == nil {
				return nil, errors.New("fcuda_malloc failed")
			}
			if bytes > 0 {
				zeros := make([]byte, bytes)
				if rc := C.fcuda_h2d_checked(ptr, unsafe.Pointer(&zeros[0]), C.size_t(bytes)); rc != 0 {
					C.fcuda_free(ptr)
					return nil, fmt.Errorf("fcuda_h2d_checked failed: rc=%d", int(rc))
				}
			}
			return ptr, nil
		}
		var ptrs []unsafe.Pointer
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		mustAlloc := func(bytes int) (unsafe.Pointer, error) {
			p, err := allocZeroed(bytes)
			if err != nil {
				return nil, err
			}
			ptrs = append(ptrs, p)
			return p, nil
		}
		dX, err := mustAlloc(hidden * 4)
		if err != nil {
			return nil, 0, err
		}
		dInQKV, err := mustAlloc(convDim * hidden * 4)
		if err != nil {
			return nil, 0, err
		}
		dInZ, err := mustAlloc(valueDim * hidden * 4)
		if err != nil {
			return nil, 0, err
		}
		dInB, err := mustAlloc(nV * hidden * 4)
		if err != nil {
			return nil, 0, err
		}
		dInA, err := mustAlloc(nV * hidden * 4)
		if err != nil {
			return nil, 0, err
		}
		dConvW, err := mustAlloc(convDim * convKernel * 4)
		if err != nil {
			return nil, 0, err
		}
		dALog, err := mustAlloc(nV * 4)
		if err != nil {
			return nil, 0, err
		}
		dDtBias, err := mustAlloc(nV * 4)
		if err != nil {
			return nil, 0, err
		}
		dNorm, err := mustAlloc(vHd * 4)
		if err != nil {
			return nil, 0, err
		}
		dOutW, err := mustAlloc(hidden * valueDim * 4)
		if err != nil {
			return nil, 0, err
		}
		dConvState, err := mustAlloc((convKernel - 1) * convDim * 4)
		if err != nil {
			return nil, 0, err
		}
		dRecurrentState, err := mustAlloc(nV * kHd * vHd * 4)
		if err != nil {
			return nil, 0, err
		}
		dOut, err := mustAlloc(hidden * 4)
		if err != nil {
			return nil, 0, err
		}
		dMixed, err := mustAlloc(convDim * 4)
		if err != nil {
			return nil, 0, err
		}
		dZ, err := mustAlloc(valueDim * 4)
		if err != nil {
			return nil, 0, err
		}
		dB, err := mustAlloc(nV * 4)
		if err != nil {
			return nil, 0, err
		}
		dA, err := mustAlloc(nV * 4)
		if err != nil {
			return nil, 0, err
		}
		dConvOut, err := mustAlloc(convDim * 4)
		if err != nil {
			return nil, 0, err
		}
		dQNorm, err := mustAlloc(nK * kHd * 4)
		if err != nil {
			return nil, 0, err
		}
		dKNorm, err := mustAlloc(nK * kHd * 4)
		if err != nil {
			return nil, 0, err
		}
		dCore, err := mustAlloc(valueDim * 4)
		if err != nil {
			return nil, 0, err
		}
		fillDet := func(dst unsafe.Pointer, count int, mult, bias, scale float32) error {
			buf := make([]float32, count)
			for i := range buf {
				buf[i] = (float32(((i*int(mult))%43)-21)*scale + bias)
			}
			if rc := C.fcuda_h2d_checked(dst, unsafe.Pointer(&buf[0]), C.size_t(count*4)); rc != 0 {
				return fmt.Errorf("h2d failed: %d", int(rc))
			}
			return nil
		}
		for _, spec := range []struct {
			dst   unsafe.Pointer
			count int
			mult  float32
			bias  float32
			scale float32
		}{
			{dX, hidden, 11, 0.0, 0.02},
			{dInQKV, convDim * hidden, 7, 0.0, 0.01},
			{dInZ, valueDim * hidden, 13, 0.0, 0.01},
			{dInB, nV * hidden, 5, 0.0, 0.01},
			{dInA, nV * hidden, 3, 0.0, 0.01},
			{dConvW, convDim * convKernel, 17, 0.25, 0.01},
			{dALog, nV, 19, -1.0, 0.01},
			{dDtBias, nV, 23, 0.1, 0.01},
			{dNorm, vHd, 29, 1.0, 0.01},
			{dOutW, hidden * valueDim, 31, 0.0, 0.01},
		} {
			if err := fillDet(spec.dst, spec.count, spec.mult, spec.bias, spec.scale); err != nil {
				return nil, 0, err
			}
		}
		runOne := func() error {
			rc := C.fcuda_qwen35_gdn_decode_f32(
				(*C.float)(dX),
				dInQKV, nil, 0,
				dInZ, nil, 0,
				dInB, nil, 0,
				dInA, nil, 0,
				(*C.float)(dConvW), (*C.float)(dALog), (*C.float)(dDtBias),
				(*C.float)(dNorm),
				dOutW, nil, 0,
				(*C.float)(dConvState), (*C.float)(dRecurrentState), (*C.float)(dOut),
				(*C.float)(dMixed), (*C.float)(dZ), (*C.float)(dB), (*C.float)(dA), (*C.float)(dConvOut),
				(*C.float)(dQNorm), (*C.float)(dKNorm), (*C.float)(dCore),
				C.int(hidden), C.int(nK), C.int(nV), C.int(kHd), C.int(vHd), C.int(convKernel), C.float(rmsEps),
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_qwen35_gdn_decode_f32 failed: %d", int(rc))
			}
			return nil
		}
		if err := runOne(); err != nil {
			return nil, 0, err
		}
		out := make([]float32, hidden)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(hidden*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if err := runOne(); err != nil {
				return nil, 0, err
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotRoutedExpertGEMV:
		const k, rows, in = 1, 32, 256
		wBytes := rows * (in / 2)
		sBytes := rows * (in / 16)
		w := make([]byte, wBytes)
		scales := make([]byte, sBytes)
		for i := range w {
			w[i] = byte((i*7 + 3) & 0xFF)
		}
		for i := range scales {
			scales[i] = 0x38
		}
		ids := []int32{0}
		x := make([]float32, in)
		for i := range x {
			x[i] = float32(((i*13)%53)-26) * 0.03
		}
		dW := C.fcuda_malloc(C.size_t(wBytes))
		dScales := C.fcuda_malloc(C.size_t(sBytes))
		dIDs := C.fcuda_malloc(C.size_t(k * 4))
		dX := C.fcuda_malloc(C.size_t(in * 4))
		dY := C.fcuda_malloc(C.size_t(rows * 4))
		if dW == nil || dScales == nil || dIDs == nil || dX == nil || dY == nil {
			for _, p := range []unsafe.Pointer{dW, dScales, dIDs, dX, dY} {
				if p != nil {
					C.fcuda_free(p)
				}
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dScales)
		defer C.fcuda_free(dIDs)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)
		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(wBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d w failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dScales, unsafe.Pointer(&scales[0]), C.size_t(sBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d scales failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dIDs, unsafe.Pointer(&ids[0]), C.size_t(k*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d ids failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(in*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}
		if rc := C.fcuda_ink2_expert_gemv(0, (*C.uint8_t)(dW), (*C.uint8_t)(dScales), (*C.int)(dIDs), (*C.float)(dX), C.int(in), (*C.float)(dY), C.int(k), C.int(rows), C.int(in), nil, 0, 0, 0); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_ink2_expert_gemv failed: %d", int(rc))
		}
		C.fcuda_sync()
		out := make([]float32, rows)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(rows*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_ink2_expert_gemv(0, (*C.uint8_t)(dW), (*C.uint8_t)(dScales), (*C.int)(dIDs), (*C.float)(dX), C.int(in), (*C.float)(dY), C.int(k), C.int(rows), C.int(in), nil, 0, 0, 0); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_ink2_expert_gemv failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotInkling2IQExpertGEMV:
		const k, rows, in = 1, 32, 256
		wBytes := rows * 74
		w := make([]byte, wBytes)
		for i := range w {
			w[i] = byte((i*11 + 5) & 0xFF)
		}
		for r := 0; r < rows; r++ {
			off := r * 74
			w[off] = 0x00
			w[off+1] = 0x38
		}
		ids := []int32{0}
		x := make([]float32, in)
		for i := range x {
			x[i] = float32(((i*17)%47)-23) * 0.03
		}
		dW := C.fcuda_malloc(C.size_t(wBytes))
		dIDs := C.fcuda_malloc(C.size_t(k * 4))
		dX := C.fcuda_malloc(C.size_t(in * 4))
		dY := C.fcuda_malloc(C.size_t(rows * 4))
		if dW == nil || dIDs == nil || dX == nil || dY == nil {
			for _, p := range []unsafe.Pointer{dW, dIDs, dX, dY} {
				if p != nil {
					C.fcuda_free(p)
				}
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dIDs)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)
		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(wBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d w failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dIDs, unsafe.Pointer(&ids[0]), C.size_t(k*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d ids failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(in*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}
		if rc := C.fcuda_ink2_expert_gemv(1, (*C.uint8_t)(dW), nil, (*C.int)(dIDs), (*C.float)(dX), C.int(in), (*C.float)(dY), C.int(k), C.int(rows), C.int(in), nil, 0, 0, 0); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_ink2_expert_gemv(iq2xs) failed: %d", int(rc))
		}
		C.fcuda_sync()
		out := make([]float32, rows)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(rows*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_ink2_expert_gemv(1, (*C.uint8_t)(dW), nil, (*C.int)(dIDs), (*C.float)(dX), C.int(in), (*C.float)(dY), C.int(k), C.int(rows), C.int(in), nil, 0, 0, 0); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_ink2_expert_gemv(iq2xs) failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotInkling2AttendDecode:
		// headDim >= 128 satisfies INK2_ATT_THREADS/headDim <= 4; sinks[h] is always read.
		const heads, kvHeads, headDim, relLen, extent, window, cap = 4, 2, 128, 0, 0, 0, 64
		const pos = 31
		const scale = float32(0.08838835)
		q := make([]float32, heads*headDim)
		sinks := make([]float32, heads)
		kcache := make([]float32, cap*kvHeads*headDim)
		vcache := make([]float32, cap*kvHeads*headDim)
		for i := range q {
			q[i] = float32(((i*11)%43)-21) * 0.04
		}
		for i := range sinks {
			sinks[i] = float32(i+1) * 0.1
		}
		for i := range kcache {
			kcache[i] = float32(((i*7)%53)-26) * 0.03
			vcache[i] = float32(((i*13)%59)-29) * 0.03
		}
		meta := []float32{math.Float32frombits(uint32(pos)), 0}
		dQ := C.fcuda_malloc(C.size_t(len(q) * 4))
		dSinks := C.fcuda_malloc(C.size_t(len(sinks) * 4))
		dK := C.fcuda_malloc(C.size_t(len(kcache) * 4))
		dV := C.fcuda_malloc(C.size_t(len(vcache) * 4))
		dScores := C.fcuda_malloc(C.size_t(heads * cap * 8))
		dOut := C.fcuda_malloc(C.size_t(heads * headDim * 4))
		dMeta := C.fcuda_malloc(C.size_t(len(meta) * 4))
		allPtrs := []unsafe.Pointer{dQ, dSinks, dK, dV, dScores, dOut, dMeta}
		for _, p := range allPtrs {
			if p == nil {
				for _, qPtr := range allPtrs {
					if qPtr != nil {
						C.fcuda_free(qPtr)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range allPtrs {
				C.fcuda_free(p)
			}
		}()
		if rc := C.fcuda_h2d_checked(dQ, unsafe.Pointer(&q[0]), C.size_t(len(q)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dSinks, unsafe.Pointer(&sinks[0]), C.size_t(len(sinks)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d sinks failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dK, unsafe.Pointer(&kcache[0]), C.size_t(len(kcache)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d kcache failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dV, unsafe.Pointer(&vcache[0]), C.size_t(len(vcache)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d vcache failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dMeta, unsafe.Pointer(&meta[0]), C.size_t(len(meta)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d meta failed: %d", int(rc))
		}
		if rc := C.fcuda_ink2_attend((*C.float)(dQ), nil, (*C.float)(dSinks), nil, (*C.float)(dK), (*C.float)(dV), (*C.double)(dScores), (*C.float)(dOut), (*C.float)(dMeta), C.int(heads), C.int(kvHeads), C.int(headDim), C.int(relLen), C.int(extent), C.int(window), C.int(cap), C.float(scale)); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_ink2_attend failed: %d", int(rc))
		}
		C.fcuda_sync()
		out := make([]float32, heads*headDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_ink2_attend((*C.float)(dQ), nil, (*C.float)(dSinks), nil, (*C.float)(dK), (*C.float)(dV), (*C.double)(dScores), (*C.float)(dOut), (*C.float)(dMeta), C.int(heads), C.int(kvHeads), C.int(headDim), C.int(relLen), C.int(extent), C.int(window), C.int(cap), C.float(scale)); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_ink2_attend failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQKNormRoPECache:
		const nq, nk, hd, rotary, row, position = 4, 2, 64, 64, 0, 7
		const eps = float32(1e-6)
		const theta = 10000.0
		q := make([]float32, nq*hd)
		k := make([]float32, nk*hd)
		v := make([]float32, nk*hd)
		qw := make([]float32, hd)
		kw := make([]float32, hd)
		for i := range q {
			q[i] = float32(((i*11)%47)-23) * 0.04
		}
		for i := range k {
			k[i] = float32(((i*7)%53)-26) * 0.03
			v[i] = float32(((i*13)%59)-29) * 0.03
		}
		for i := range qw {
			qw[i] = 0.8 + float32(i%7)*0.05
			kw[i] = 0.9 + float32(i%5)*0.04
		}
		dQ := C.fcuda_malloc(C.size_t(len(q) * 4))
		dK := C.fcuda_malloc(C.size_t(len(k) * 4))
		dV := C.fcuda_malloc(C.size_t(len(v) * 4))
		dQW := C.fcuda_malloc(C.size_t(len(qw) * 4))
		dKW := C.fcuda_malloc(C.size_t(len(kw) * 4))
		dQOut := C.fcuda_malloc(C.size_t(len(q) * 4))
		dKRaw := C.fcuda_malloc(C.size_t(len(k) * 4))
		dKCache := C.fcuda_malloc(C.size_t(len(k) * 4))
		dVCache := C.fcuda_malloc(C.size_t(len(v) * 4))
		allPtrs := []unsafe.Pointer{dQ, dK, dV, dQW, dKW, dQOut, dKRaw, dKCache, dVCache}
		for _, p := range allPtrs {
			if p == nil {
				for _, qPtr := range allPtrs {
					if qPtr != nil {
						C.fcuda_free(qPtr)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range allPtrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src []float32
		}{
			{dQ, q}, {dK, k}, {dV, v}, {dQW, qw}, {dKW, kw},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, unsafe.Pointer(&cp.src[0]), C.size_t(len(cp.src)*4)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		if rc := C.trantor_qwen35_vllm_qk_f32((*C.float)(dQ), (*C.float)(dK), (*C.float)(dV), (*C.float)(dQW), (*C.float)(dKW), (*C.float)(dQOut), (*C.float)(dKRaw), (*C.float)(dKCache), (*C.float)(dVCache), C.int(row), C.int(position), C.int(nq), C.int(nk), C.int(hd), C.int(rotary), C.float(eps), C.double(theta)); rc != 0 {
			return nil, 0, fmt.Errorf("trantor_qwen35_vllm_qk_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()
		out := make([]float32, len(q))
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dQOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h qout failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.trantor_qwen35_vllm_qk_f32((*C.float)(dQ), (*C.float)(dK), (*C.float)(dV), (*C.float)(dQW), (*C.float)(dKW), (*C.float)(dQOut), (*C.float)(dKRaw), (*C.float)(dKCache), (*C.float)(dVCache), C.int(row), C.int(position), C.int(nq), C.int(nk), C.int(hd), C.int(rotary), C.float(eps), C.double(theta)); rc != 0 {
				return nil, 0, fmt.Errorf("trantor_qwen35_vllm_qk_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotPLEHash:
		const tokens, requests, contextLen, ngramSize, headsPerNGram, heads = 8, 2, 3, 4, 2, 6
		const boundary = int64(-1)
		inputIDs := []int64{10, 20, 30, 40, 50, 60, 70, 80}
		ctxIDs := []int64{1, 2, 3, -1, 4, 5}
		cuSeqLens := []int32{0, 4, 8}
		multipliers := []int64{3, 5, 7, 11}
		vocabSizes := []int64{1024, 1024, 1024, 1024, 1024, 1024}
		offsets := []int64{0, 1024, 2048, 3072, 4096, 5120}
		dInputIDs := C.fcuda_malloc(C.size_t(len(inputIDs) * 8))
		dCtx := C.fcuda_malloc(C.size_t(len(ctxIDs) * 8))
		dCu := C.fcuda_malloc(C.size_t(len(cuSeqLens) * 4))
		dMult := C.fcuda_malloc(C.size_t(len(multipliers) * 8))
		dVocab := C.fcuda_malloc(C.size_t(len(vocabSizes) * 8))
		dOff := C.fcuda_malloc(C.size_t(len(offsets) * 8))
		dRows := C.fcuda_malloc(C.size_t(tokens * heads * 8))
		allPtrs := []unsafe.Pointer{dInputIDs, dCtx, dCu, dMult, dVocab, dOff, dRows}
		for _, p := range allPtrs {
			if p == nil {
				for _, qPtr := range allPtrs {
					if qPtr != nil {
						C.fcuda_free(qPtr)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range allPtrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dInputIDs, unsafe.Pointer(&inputIDs[0]), len(inputIDs) * 8},
			{dCtx, unsafe.Pointer(&ctxIDs[0]), len(ctxIDs) * 8},
			{dCu, unsafe.Pointer(&cuSeqLens[0]), len(cuSeqLens) * 4},
			{dMult, unsafe.Pointer(&multipliers[0]), len(multipliers) * 8},
			{dVocab, unsafe.Pointer(&vocabSizes[0]), len(vocabSizes) * 8},
			{dOff, unsafe.Pointer(&offsets[0]), len(offsets) * 8},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		runOne := func() error {
			if isCUDAHotReloadSlotActive(cudaHRSlotPLEHash) && C.fcuda_hotreload_try_ple_hash(
				(*C.int64_t)(dInputIDs), (*C.int64_t)(dCtx), (*C.int32_t)(dCu),
				(*C.int64_t)(dMult), (*C.int64_t)(dVocab), (*C.int64_t)(dOff), (*C.int64_t)(dRows),
				C.int(tokens), C.int(requests), C.int(contextLen), C.int(ngramSize),
				C.int(headsPerNGram), C.int(heads), C.int64_t(boundary),
			) != 0 {
				return nil
			}
			if rc := C.fcuda_qwen4exp_ple_hash_i64(
				(*C.int64_t)(dInputIDs), (*C.int64_t)(dCtx), (*C.int32_t)(dCu),
				(*C.int64_t)(dMult), (*C.int64_t)(dVocab), (*C.int64_t)(dOff), (*C.int64_t)(dRows),
				C.int(tokens), C.int(requests), C.int(contextLen), C.int(ngramSize),
				C.int(headsPerNGram), C.int(heads), C.int64_t(boundary),
			); rc != 0 {
				return fmt.Errorf("fcuda_qwen4exp_ple_hash_i64 failed: %d", int(rc))
			}
			return nil
		}
		if err := runOne(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()
		rows := make([]int64, tokens*heads)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&rows[0]), dRows, C.size_t(len(rows)*8)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h rows failed: %d", int(rc))
		}
		out := make([]float32, len(rows))
		for i, v := range rows {
			out[i] = float32(v)
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if err := runOne(); err != nil {
				return nil, 0, err
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQ4KMMVQ:
		const outDim, inDim, p = 32, 256, 1
		const q4kBlockBytes = 144
		wBytes := outDim * (inDim / 256) * q4kBlockBytes
		w := make([]byte, wBytes)
		for row := 0; row < outDim; row++ {
			off := row * q4kBlockBytes
			w[off] = 0x00
			w[off+1] = 0x3C
			w[off+2] = 0x00
			w[off+3] = 0x38
			for j := 4; j < q4kBlockBytes; j++ {
				w[off+j] = byte((row*7 + j) & 0xFF)
			}
		}
		x := make([]float32, inDim)
		for i := range x {
			x[i] = float32(((i*11)%43)-21) * 0.05
		}
		dW := C.fcuda_malloc(C.size_t(wBytes))
		dX := C.fcuda_malloc(C.size_t(inDim * 4))
		dY := C.fcuda_malloc(C.size_t(outDim * 4))
		if dW == nil || dX == nil || dY == nil {
			if dW != nil {
				C.fcuda_free(dW)
			}
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(wBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q4k failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(inDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}

		if rc := C.fcuda_q4k_mmvq_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p)); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_q4k_mmvq_matmul_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()

		out := make([]float32, outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(outDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_q4k_mmvq_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p)); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_q4k_mmvq_matmul_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQ6KLMHead:
		const outDim, inDim, p = 32, 256, 1
		const q6kBlockBytes = 210
		wBytes := outDim * (inDim / 256) * q6kBlockBytes
		w := make([]byte, wBytes)
		for row := 0; row < outDim; row++ {
			off := row * q6kBlockBytes
			for j := 0; j < 192; j++ {
				w[off+j] = byte((row*13 + j*3 + 5) & 0xFF)
			}
			for j := 192; j < 208; j++ {
				v := ((row + j) % 15) - 7
				if v == 0 {
					v = 1
				}
				w[off+j] = byte(int8(v))
			}
			w[off+208] = 0x00
			w[off+209] = 0x3C
		}
		x := make([]float32, inDim)
		for i := range x {
			x[i] = float32(((i*17)%47)-23) * 0.01
		}
		dW := C.fcuda_malloc(C.size_t(wBytes))
		dX := C.fcuda_malloc(C.size_t(inDim * 4))
		dY := C.fcuda_malloc(C.size_t(outDim * 4))
		if dW == nil || dX == nil || dY == nil {
			if dW != nil {
				C.fcuda_free(dW)
			}
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(wBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q6k failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(inDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}

		C.fcuda_q6k_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p))
		C.fcuda_sync()

		out := make([]float32, outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(outDim*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_q6k_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQ4KMMQPrefill:
		const outDim, inDim, p = cudaHRQ4KPrefillOutDim, cudaHRQ4KPrefillInDim, cudaHRQ4KPrefillRows
		w, x := makeDetQ4KPrefillFixture(outDim, inDim, p)
		wBytes := len(w)
		dW := C.fcuda_malloc(C.size_t(wBytes))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(p * outDim * 4))
		if dW == nil || dX == nil || dY == nil {
			if dW != nil {
				C.fcuda_free(dW)
			}
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(wBytes)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q4k failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}

		if rc := C.fcuda_q4k_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p)); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_q4k_matmul_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()

		out := make([]float32, p*outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_q4k_matmul_f32((*C.uint8_t)(dW), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p)); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_q4k_matmul_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotCascadeAttend:
		fx := makeDetCascadeAttendFixture()
		dQ := C.fcuda_malloc(C.size_t(len(fx.q) * 4))
		dR := C.fcuda_malloc(C.size_t(len(fx.r) * 4))
		dSinks := C.fcuda_malloc(C.size_t(len(fx.sinks) * 4))
		dRelBias := C.fcuda_malloc(C.size_t(len(fx.relBias) * 4))
		dPrefKC := C.fcuda_malloc(C.size_t(len(fx.prefKC) * 4))
		dPrefVC := C.fcuda_malloc(C.size_t(len(fx.prefVC) * 4))
		dSufKC := C.fcuda_malloc(C.size_t(len(fx.sufKC) * 4))
		dSufVC := C.fcuda_malloc(C.size_t(len(fx.sufVC) * 4))
		dOut := C.fcuda_malloc(C.size_t(len(fx.q) * 4))
		dMeta := C.fcuda_malloc(C.size_t(len(fx.meta) * 4))
		allPtrs := []unsafe.Pointer{dQ, dR, dSinks, dRelBias, dPrefKC, dPrefVC, dSufKC, dSufVC, dOut, dMeta}
		for _, ptr := range allPtrs {
			if ptr == nil {
				for _, fp := range allPtrs {
					if fp != nil {
						C.fcuda_free(fp)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, ptr := range allPtrs {
				C.fcuda_free(ptr)
			}
		}()

		for _, cp := range []struct {
			dst unsafe.Pointer
			src []float32
		}{
			{dQ, fx.q},
			{dR, fx.r},
			{dSinks, fx.sinks},
			{dRelBias, fx.relBias},
			{dPrefKC, fx.prefKC},
			{dPrefVC, fx.prefVC},
			{dSufKC, fx.sufKC},
			{dSufVC, fx.sufVC},
			{dMeta, fx.meta},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, unsafe.Pointer(&cp.src[0]), C.size_t(len(cp.src)*4)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d cascade failed: %d", int(rc))
			}
		}

		var st [cudaHRCascadeStrideSize]C.longlong
		for i, v := range fx.strides {
			st[i] = C.longlong(v)
		}
		runCascade := func() error {
			rc := C.fcuda_ink2_attend_cascade_seq(
				(*C.float)(dQ), (*C.float)(dR), (*C.float)(dSinks), (*C.float)(dRelBias),
				(*C.float)(dPrefKC), (*C.float)(dPrefVC), (*C.float)(dSufKC), (*C.float)(dSufVC),
				(*C.float)(dOut), (*C.float)(dMeta),
				C.int(fx.heads), C.int(fx.kvHeads), C.int(fx.headDim), C.int(fx.relLen),
				C.int(fx.extent), C.int(fx.window), C.int(fx.prefLen), C.int(fx.prefCap), C.int(fx.sufCap),
				C.float(fx.scale), C.int(fx.kvHalf), &st[0], C.int(fx.seqCount),
			)
			if rc != 0 {
				return fmt.Errorf("fcuda_ink2_attend_cascade_seq failed: %d", int(rc))
			}
			return nil
		}
		if err := runCascade(); err != nil {
			return nil, 0, err
		}
		C.fcuda_sync()

		out := make([]float32, len(fx.q))
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			if err := runCascade(); err != nil {
				return nil, 0, err
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQ80MMQPrefill:
		const outDim, inDim, p, block = cudaHRQ80PrefillOutDim, cudaHRQ80PrefillInDim, cudaHRQ80PrefillRows, cudaHRQ80PrefillBlock
		codes, scales, x := makeDetQ80PrefillFixture(outDim, inDim, p, block)
		dCodes := C.fcuda_malloc(C.size_t(len(codes)))
		dScales := C.fcuda_malloc(C.size_t(len(scales) * 4))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(p * outDim * 4))
		if dCodes == nil || dScales == nil || dX == nil || dY == nil {
			if dCodes != nil {
				C.fcuda_free(dCodes)
			}
			if dScales != nil {
				C.fcuda_free(dScales)
			}
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dCodes)
		defer C.fcuda_free(dScales)
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dCodes, unsafe.Pointer(&codes[0]), C.size_t(len(codes))); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q8 codes failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dScales, unsafe.Pointer(&scales[0]), C.size_t(len(scales)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d q8 scales failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}

		if rc := C.fcuda_q8_matmul_f32((*C.int8_t)(dCodes), (*C.float)(dScales), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p), C.int(block)); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_q8_matmul_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()

		out := make([]float32, p*outDim)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_q8_matmul_f32((*C.int8_t)(dCodes), (*C.float)(dScales), (*C.float)(dX), (*C.float)(dY), C.int(outDim), C.int(inDim), C.int(p), C.int(block)); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_q8_matmul_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQwen4GDNPrefill:
		const P, nKH, nVH, kDim, vDim, convK = 16, 2, 4, 32, 32, 4
		convDim := 2*nKH*kDim + nVH*vDim
		vTot := nVH * vDim
		qkvz := make([]float32, P*(convDim+vTot))
		for i := range qkvz {
			qkvz[i] = float32(((i*13)%37)-18) * 0.02
		}
		ba := make([]float32, P*2*nVH)
		for i := range ba {
			ba[i] = float32(((i*7)%19)-9) * 0.05
		}
		convW := make([]float32, convDim*convK)
		for i := range convW {
			convW[i] = 0.25
		}
		aLog := make([]float32, nVH)
		dtBias := make([]float32, nVH)
		normW := make([]float32, vDim)
		for i := range normW {
			normW[i] = 1.0
		}
		dQKVZ := C.fcuda_malloc(C.size_t(len(qkvz) * 4))
		dBA := C.fcuda_malloc(C.size_t(len(ba) * 4))
		dConvW := C.fcuda_malloc(C.size_t(len(convW) * 4))
		dALog := C.fcuda_malloc(C.size_t(len(aLog) * 4))
		dDtBias := C.fcuda_malloc(C.size_t(len(dtBias) * 4))
		dNormW := C.fcuda_malloc(C.size_t(len(normW) * 4))
		dConvRing := C.fcuda_malloc(C.size_t((convK - 1) * convDim * 4))
		dRec := C.fcuda_malloc(C.size_t(nVH * kDim * vDim * 4))
		dOut := C.fcuda_malloc(C.size_t(P * vTot * 4))
		ptrs := []unsafe.Pointer{dQKVZ, dBA, dConvW, dALog, dDtBias, dNormW, dConvRing, dRec, dOut}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		zeroRing := make([]float32, (convK-1)*convDim)
		zeroRec := make([]float32, nVH*kDim*vDim)
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dQKVZ, unsafe.Pointer(&qkvz[0]), len(qkvz) * 4},
			{dBA, unsafe.Pointer(&ba[0]), len(ba) * 4},
			{dConvW, unsafe.Pointer(&convW[0]), len(convW) * 4},
			{dALog, unsafe.Pointer(&aLog[0]), len(aLog) * 4},
			{dDtBias, unsafe.Pointer(&dtBias[0]), len(dtBias) * 4},
			{dNormW, unsafe.Pointer(&normW[0]), len(normW) * 4},
			{dConvRing, unsafe.Pointer(&zeroRing[0]), len(zeroRing) * 4},
			{dRec, unsafe.Pointer(&zeroRec[0]), len(zeroRec) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		if rc := C.fcuda_qwen4moe_gdn_prefill_chunked_f32(
			(*C.float)(dQKVZ), (*C.float)(dBA), (*C.float)(dConvW), (*C.float)(dALog), (*C.float)(dDtBias), (*C.float)(dNormW),
			(*C.float)(dConvRing), nil, (*C.float)(dRec), (*C.float)(dOut),
			C.int(P), C.int(nKH), C.int(nVH), C.int(kDim), C.int(vDim), C.int(convK), 0, C.float(1e-6), 0); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_qwen4moe_gdn_prefill_chunked_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()
		out := make([]float32, P*vTot)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_qwen4moe_gdn_prefill_chunked_f32(
				(*C.float)(dQKVZ), (*C.float)(dBA), (*C.float)(dConvW), (*C.float)(dALog), (*C.float)(dDtBias), (*C.float)(dNormW),
				(*C.float)(dConvRing), nil, (*C.float)(dRec), (*C.float)(dOut),
				C.int(P), C.int(nKH), C.int(nVH), C.int(kDim), C.int(vDim), C.int(convK), 0, C.float(1e-6), 0); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_qwen4moe_gdn_prefill_chunked_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQwen4QSAPrefill:
		const P, nH, nKV, hd, maxPos = 16, 4, 2, 256, 32
		qRaw := make([]float32, P*2*nH*hd)
		for i := range qRaw {
			qRaw[i] = float32(((i*17)%41)-20) * 0.02
		}
		kIn := make([]float32, P*nKV*hd)
		vIn := make([]float32, P*nKV*hd)
		for i := range kIn {
			kIn[i] = float32(((i*11)%31)-15) * 0.02
			vIn[i] = float32(((i*19)%29)-14) * 0.02
		}
		normW := make([]float32, hd)
		for i := range normW {
			normW[i] = 1.0
		}
		dQRaw := C.fcuda_malloc(C.size_t(len(qRaw) * 4))
		dKIn := C.fcuda_malloc(C.size_t(len(kIn) * 4))
		dVIn := C.fcuda_malloc(C.size_t(len(vIn) * 4))
		dNorm := C.fcuda_malloc(C.size_t(len(normW) * 4))
		dQBuf := C.fcuda_malloc(C.size_t(P * nH * hd * 4))
		dGateBuf := C.fcuda_malloc(C.size_t(P * nH * hd * 4))
		dKCache := C.fcuda_malloc(C.size_t(maxPos * nKV * hd * 4))
		dVCache := C.fcuda_malloc(C.size_t(maxPos * nKV * hd * 4))
		dOut := C.fcuda_malloc(C.size_t(P * nH * hd * 4))
		ptrs := []unsafe.Pointer{dQRaw, dKIn, dVIn, dNorm, dQBuf, dGateBuf, dKCache, dVCache, dOut}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dQRaw, unsafe.Pointer(&qRaw[0]), len(qRaw) * 4},
			{dKIn, unsafe.Pointer(&kIn[0]), len(kIn) * 4},
			{dVIn, unsafe.Pointer(&vIn[0]), len(vIn) * 4},
			{dNorm, unsafe.Pointer(&normW[0]), len(normW) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		if rc := C.fcuda_qwen4moe_qsa_prefill_flash_f32(
			(*C.float)(dQRaw), (*C.float)(dKIn), (*C.float)(dVIn), (*C.float)(dNorm), (*C.float)(dNorm),
			(*C.float)(dQBuf), (*C.float)(dGateBuf), (*C.float)(dKCache), (*C.float)(dVCache), (*C.float)(dOut),
			C.int(P), C.int(nH), C.int(nKV), C.int(hd), 64, C.double(10000.0),
			0, 0, C.int(maxPos), C.float(1e-6), 0, 1); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_qwen4moe_qsa_prefill_flash_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()
		out := make([]float32, P*nH*hd)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_qwen4moe_qsa_prefill_flash_f32(
				(*C.float)(dQRaw), (*C.float)(dKIn), (*C.float)(dVIn), (*C.float)(dNorm), (*C.float)(dNorm),
				(*C.float)(dQBuf), (*C.float)(dGateBuf), (*C.float)(dKCache), (*C.float)(dVCache), (*C.float)(dOut),
				C.int(P), C.int(nH), C.int(nKV), C.int(hd), 64, C.double(10000.0),
				0, 0, C.int(maxPos), C.float(1e-6), 0, 1); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_qwen4moe_qsa_prefill_flash_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotQwen4MoEPrefill:
		const P, nExp, topK, inter, hidden = 16, 4, 2, 256, 256
		const q4kBlockBytes = 144
		gStride := inter * (hidden / 256) * q4kBlockBytes
		dStride := hidden * (inter / 256) * q4kBlockBytes
		gSlab := make([]byte, nExp*gStride)
		uSlab := make([]byte, nExp*gStride)
		dSlab := make([]byte, nExp*dStride)
		for i := 0; i < len(gSlab); i += q4kBlockBytes {
			gSlab[i+1] = 0x3C
			uSlab[i+1] = 0x3C
		}
		for i := 0; i < len(dSlab); i += q4kBlockBytes {
			dSlab[i+1] = 0x3C
		}
		logits := make([]float32, P*nExp)
		for i := range logits {
			logits[i] = float32(((i*7)%17)-8) * 0.1
		}
		x := make([]float32, P*hidden)
		for i := range x {
			x[i] = float32(((i*11)%23)-11) * 0.02
		}
		dG := C.fcuda_malloc(C.size_t(len(gSlab)))
		dU := C.fcuda_malloc(C.size_t(len(uSlab)))
		dD := C.fcuda_malloc(C.size_t(len(dSlab)))
		dL := C.fcuda_malloc(C.size_t(len(logits) * 4))
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dY := C.fcuda_malloc(C.size_t(P * hidden * 4))
		ptrs := []unsafe.Pointer{dG, dU, dD, dL, dX, dY}
		for _, p := range ptrs {
			if p == nil {
				for _, q := range ptrs {
					if q != nil {
						C.fcuda_free(q)
					}
				}
				return nil, 0, errors.New("fcuda_malloc failed")
			}
		}
		defer func() {
			for _, p := range ptrs {
				C.fcuda_free(p)
			}
		}()
		for _, cp := range []struct {
			dst unsafe.Pointer
			src unsafe.Pointer
			n   int
		}{
			{dG, unsafe.Pointer(&gSlab[0]), len(gSlab)},
			{dU, unsafe.Pointer(&uSlab[0]), len(uSlab)},
			{dD, unsafe.Pointer(&dSlab[0]), len(dSlab)},
			{dL, unsafe.Pointer(&logits[0]), len(logits) * 4},
			{dX, unsafe.Pointer(&x[0]), len(x) * 4},
		} {
			if rc := C.fcuda_h2d_checked(cp.dst, cp.src, C.size_t(cp.n)); rc != 0 {
				return nil, 0, fmt.Errorf("h2d failed: %d", int(rc))
			}
		}
		if rc := C.fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32(
			(*C.uint8_t)(dG), (*C.uint8_t)(dU), (*C.uint8_t)(dD),
			C.size_t(gStride), C.size_t(gStride), C.size_t(dStride),
			(*C.float)(dL), (*C.float)(dX), (*C.float)(dY),
			C.int(P), C.int(nExp), C.int(topK), 1, C.int(inter), C.int(hidden)); rc != 0 {
			return nil, 0, fmt.Errorf("fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32 failed: %d", int(rc))
		}
		C.fcuda_sync()
		out := make([]float32, P*hidden)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h out failed: %d", int(rc))
		}
		start := time.Now()
		for i := 0; i < iters; i++ {
			if rc := C.fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32(
				(*C.uint8_t)(dG), (*C.uint8_t)(dU), (*C.uint8_t)(dD),
				C.size_t(gStride), C.size_t(gStride), C.size_t(dStride),
				(*C.float)(dL), (*C.float)(dX), (*C.float)(dY),
				C.int(P), C.int(nExp), C.int(topK), 1, C.int(inter), C.int(hidden)); rc != 0 {
				return nil, 0, fmt.Errorf("fcuda_qwen4moe_moe_q4k_slab_prefill_grouped_f32 failed: %d", int(rc))
			}
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	default:
		return nil, 0, fmt.Errorf("invalid hotreload slot %d", slotIdx)
	}
}
