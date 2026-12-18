//go:build !cuda || !cgo

package compute

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"
)

var errCUDAHotReloadUnsupported = errors.New("cuda hot reload requires a -tags cuda build")

func HotReloadCUDAKernel(_ context.Context, req CUDAHotReloadRequest) (CUDAHotReloadReceipt, error) {
	if argSlot, opName, ok := parseCUDAHotReloadArgPackSlot(req.Op); ok {
		return hotReloadCUDAArgPackStub(argSlot, opName, req)
	}
	return CUDAHotReloadReceipt{
		Op:     req.Op,
		Status: "rejected",
		Reason: errCUDAHotReloadUnsupported.Error(),
	}, errCUDAHotReloadUnsupported
}

func HotReloadCUDABatch(ctx context.Context, req CUDAHotReloadBatchRequest) (CUDAHotReloadBatchReceipt, error) {
	if argSlot, opName, ok := parseCUDAHotReloadArgPackSlot(req.Op); ok {
		return hotReloadCUDAArgPackBatchStub(ctx, argSlot, opName, req)
	}
	return CUDAHotReloadBatchReceipt{
		Op:          req.Op,
		WinnerIndex: -1,
	}, errCUDAHotReloadUnsupported
}

func hotReloadCUDAArgPackBatchStub(_ context.Context, slotIdx int, opName string, req CUDAHotReloadBatchRequest) (CUDAHotReloadBatchReceipt, error) {
	totalStart := time.Now()
	if len(req.Candidates) == 0 {
		return CUDAHotReloadBatchReceipt{Op: opName, WinnerIndex: -1}, errors.New("at least one candidate is required")
	}
	n := len(req.Candidates)
	maxConc := req.MaxConcurrency
	if maxConc <= 0 || maxConc > n {
		maxConc = n
	}

	type compiledStub struct {
		img      []byte
		symbol   string
		blockDim int
		digest   string
		err      error
	}
	compiled := make([]compiledStub, n)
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
				if !ok || cSlot != slotIdx {
					compiled[idx].err = fmt.Errorf("candidate %d op %q does not match batch op %q", idx, cand.Op, opName)
					return
				}
			}
			symbol := strings.TrimSpace(cand.Symbol)
			if symbol == "" {
				symbol = defaultCUDAHotReloadSymbol(opName)
			}
			var img []byte
			var err error
			if strings.TrimSpace(cand.PTXBase64) != "" {
				img, err = decodeCUDAHotReloadPTX(cand.PTXBase64)
			} else if strings.TrimSpace(cand.SourceCode) != "" {
				img = []byte(cand.SourceCode)
			} else if p := strings.TrimSpace(cand.SourcePath); p != "" {
				img, err = os.ReadFile(p)
			} else {
				err = errors.New("ptx_base64, source_code, or source_path is required")
			}
			if err == nil {
				err = verifyArgPackSlotImage(img, symbol, cand.Arch)
			}
			compiled[idx] = compiledStub{
				img:      img,
				symbol:   symbol,
				blockDim: argPackBlockDimOrDefault(cand),
				err:      err,
			}
			if err == nil {
				compiled[idx].digest = sha256Digest(img)
			}
		}(i)
	}
	wg.Wait()
	compileWallMs := float64(time.Since(compileStart).Microseconds()) / 1000.0

	slotState := &cudaHRArgPackSlots[slotIdx]
	slotState.mu.Lock()
	defer slotState.mu.Unlock()
	prev := slotState.history[len(slotState.history)-1]
	newGen := prev.generation + 1

	results := make([]CUDAHotReloadReceipt, n)
	winnerIdx := -1
	for i := 0; i < n; i++ {
		c := compiled[i]
		if c.err != nil {
			results[i] = CUDAHotReloadReceipt{
				Op:                 opName,
				Symbol:             c.symbol,
				Generation:         prev.generation,
				PreviousGeneration: prev.generation,
				Status:             "rejected",
				Reason:             c.err.Error(),
			}
			if !req.ContinueOnError {
				return CUDAHotReloadBatchReceipt{
					Op:               opName,
					WinnerIndex:      -1,
					WinnerGeneration: prev.generation,
					TotalWallMs:      float64(time.Since(totalStart).Microseconds()) / 1000.0,
					CompileWallMs:    compileWallMs,
					Results:          results,
				}, c.err
			}
			continue
		}
		results[i] = CUDAHotReloadReceipt{
			Op:                 opName,
			Symbol:             c.symbol,
			Generation:         prev.generation,
			PreviousGeneration: prev.generation,
			Status:             "evaluated",
			ArtifactDigest:     c.digest,
			ParityChecked:      false,
			ParityPassed:       true,
			SpeedupX:           1.0,
		}
		if winnerIdx < 0 {
			winnerIdx = i
		}
	}

	receipt := CUDAHotReloadBatchReceipt{
		Op:               opName,
		WinnerIndex:      winnerIdx,
		WinnerGeneration: prev.generation,
		CompileWallMs:    compileWallMs,
		Results:          results,
	}
	if winnerIdx < 0 {
		receipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
		return receipt, errors.New("no candidate passed stage-B argpack verification")
	}

	win := compiled[winnerIdx]
	slotState.history = append(slotState.history, cudaHRSlotEntry{
		generation:     newGen,
		ptx:            win.img,
		symbol:         win.symbol,
		blockDim:       win.blockDim,
		sharedMemBytes: req.Candidates[winnerIdx].SharedMemBytes,
		digest:         win.digest,
	})
	cudaHRGraphGenTestBump.Add(1)
	results[winnerIdx].Generation = newGen
	results[winnerIdx].Status = "applied"
	receipt.WinnerGeneration = newGen
	receipt.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
	return receipt, nil
}

func RollbackCUDAKernel(_ context.Context, op string, targetGen int) (CUDAHotReloadReceipt, error) {
	if argSlot, opName, ok := parseCUDAHotReloadArgPackSlot(op); ok {
		return rollbackCUDAArgPackStub(argSlot, opName, targetGen)
	}
	return CUDAHotReloadReceipt{
		Op:     op,
		Status: "rejected",
		Reason: errCUDAHotReloadUnsupported.Error(),
	}, errCUDAHotReloadUnsupported
}

func hotReloadCUDAArgPackStub(slotIdx int, opName string, req CUDAHotReloadRequest) (CUDAHotReloadReceipt, error) {
	symbol := strings.TrimSpace(req.Symbol)
	if symbol == "" {
		symbol = defaultCUDAHotReloadSymbol(opName)
	}
	var img []byte
	var err error
	if strings.TrimSpace(req.PTXBase64) != "" {
		img, err = decodeCUDAHotReloadPTX(req.PTXBase64)
	} else if strings.TrimSpace(req.SourceCode) != "" {
		img = []byte(req.SourceCode)
	} else if p := strings.TrimSpace(req.SourcePath); p != "" {
		img, err = os.ReadFile(p)
	} else {
		err = errors.New("ptx_base64, source_code, or source_path is required")
	}
	if err != nil {
		return CUDAHotReloadReceipt{
			Op:     opName,
			Symbol: symbol,
			Status: "rejected",
			Reason: err.Error(),
		}, err
	}
	if err := verifyArgPackSlotImage(img, symbol, req.Arch); err != nil {
		return CUDAHotReloadReceipt{
			Op:     opName,
			Symbol: symbol,
			Status: "rejected",
			Reason: err.Error(),
		}, err
	}

	digest := sha256Digest(img)
	blockDim := argPackBlockDimOrDefault(req)

	slotState := &cudaHRArgPackSlots[slotIdx]
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	prev := slotState.history[len(slotState.history)-1]
	newGen := prev.generation + 1
	slotState.history = append(slotState.history, cudaHRSlotEntry{
		generation:     newGen,
		ptx:            img,
		symbol:         symbol,
		blockDim:       blockDim,
		sharedMemBytes: req.SharedMemBytes,
		digest:         digest,
	})
	cudaHRGraphGenTestBump.Add(1)
	return CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             symbol,
		Generation:         newGen,
		PreviousGeneration: prev.generation,
		Status:             "applied",
		ArtifactDigest:     digest,
		ParityChecked:      false,
		ParityPassed:       true,
	}, nil
}

func rollbackCUDAArgPackStub(slotIdx int, opName string, targetGen int) (CUDAHotReloadReceipt, error) {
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
	slotState.history = slotState.history[:targetIdx+1]
	cudaHRGraphGenTestBump.Add(1)
	return CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             target.symbol,
		Generation:         target.generation,
		PreviousGeneration: curr.generation,
		Status:             "rolled_back",
		ArtifactDigest:     target.digest,
	}, nil
}

func CUDAHotReloadStatus() (bool, []CUDAHotReloadSlotStatus) {
	slots := make([]CUDAHotReloadSlotStatus, 0, len(cudaHROpNames))
	for idx, name := range cudaHROpNames {
		st := CUDAHotReloadSlotStatus{
			Op:     name,
			Symbol: "builtin",
		}
		if spec, ok := hotReloadSlotSpec(idx); ok {
			st.ModelFamilies = spec.ModelFamilies
			st.WitnessScope = spec.WitnessScope
		}
		slots = append(slots, st)
	}
	return false, slots
}

func CUDAHotReloadArgPackStatus() (bool, []CUDAHotReloadSlotStatus) {
	activeGraphGen := CUDAHotReloadGraphGeneration()
	slots := make([]CUDAHotReloadSlotStatus, 0, len(cudaHRArgPackOpNames))
	for idx, name := range cudaHRArgPackOpNames {
		s := &cudaHRArgPackSlots[idx]
		s.mu.Lock()
		curr := s.history[len(s.history)-1]
		s.mu.Unlock()
		slots = append(slots, CUDAHotReloadSlotStatus{
			Op:                    name,
			Active:                curr.generation > 0,
			Symbol:                curr.symbol,
			Generation:            curr.generation,
			ActiveGraphGeneration: activeGraphGen,
			ArtifactDigest:        curr.digest,
			BlockDim:              curr.blockDim,
			ModelFamilies:         []string{"qwen4moe"},
			WitnessScope:          "argpack",
		})
	}
	return false, slots
}
