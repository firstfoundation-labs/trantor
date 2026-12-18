// SPDX-License-Identifier: Apache-2.0

package compute

import (
	"bytes"
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/compute/v41offload"
)

var (
	ErrV41HotReloadUnavailable = errors.New("cuda v41 hot-reload unavailable (requires cuda && cgo on linux)")
	ErrV41NVRTCUnavailable     = errors.New("nvrtc unavailable")
)

const (
	V41HotReloadSlotMHC    = 0
	V41HotReloadSlotAttn   = 1
	V41HotReloadSlotMoERes = 2
	V41HotReloadSlotCount  = 3

	maxV41PTXCacheEntries = 256
)

type V41HotReloadRequest struct {
	Name                   string  `json:"name,omitempty"`
	Op                     string  `json:"op"`
	SourcePath             string  `json:"source_path,omitempty"`
	SourceCode             string  `json:"source_code,omitempty"`
	PTXBase64              string  `json:"ptx_base64,omitempty"`
	Symbol                 string  `json:"symbol,omitempty"`
	GridDim                int     `json:"grid_dim,omitempty"`
	BlockDim               int     `json:"block_dim,omitempty"`
	SharedMemBytes         int     `json:"shared_mem_bytes,omitempty"`
	Arch                   string  `json:"arch,omitempty"`
	Parity                 *bool   `json:"parity,omitempty"`
	ParityTol              float64 `json:"parity_tol,omitempty"`
	BenchmarkIters         int     `json:"benchmark_iters,omitempty"`
	RollbackOnRegression   bool    `json:"rollback_on_regression,omitempty"`
	RegressionTolerancePct float64 `json:"regression_tolerance_pct,omitempty"`
}

type V41HotReloadReceipt struct {
	Op                 string  `json:"op"`
	Symbol             string  `json:"symbol"`
	Generation         int     `json:"generation"`
	PreviousGeneration int     `json:"previous_generation"`
	GraphGeneration    uint64  `json:"graph_generation"`
	Status             string  `json:"status"`
	ArtifactDigest     string  `json:"artifact_digest,omitempty"`
	CompileMs          float64 `json:"compile_ms,omitempty"`
	SwapMs             float64 `json:"swap_ms,omitempty"`
	BaselineCached     bool    `json:"baseline_cached,omitempty"`
	ParityChecked      bool    `json:"parity_checked"`
	ParityPassed       bool    `json:"parity_passed"`
	MaxAbsDiff         float64 `json:"max_abs_diff"`
	BaselineUs         float64 `json:"baseline_us,omitempty"`
	SwappedUs          float64 `json:"swapped_us,omitempty"`
	SpeedupX           float64 `json:"speedup_x,omitempty"`
	Launches           uint64  `json:"launches"`
	Reason             string  `json:"reason,omitempty"`
}

type V41HotReloadSlotStatus struct {
	Op                    string  `json:"op"`
	Active                bool    `json:"active"`
	Symbol                string  `json:"symbol,omitempty"`
	Generation            int     `json:"generation"`
	ActiveGraphGeneration uint64  `json:"active_graph_generation"`
	ArtifactDigest        string  `json:"artifact_digest,omitempty"`
	GridDim               int     `json:"grid_dim,omitempty"`
	BlockDim              int     `json:"block_dim,omitempty"`
	SharedMemBytes        int     `json:"shared_mem_bytes,omitempty"`
	NVRTCCompileMs        float64 `json:"nvrtc_compile_ms"`
	Launches              uint64  `json:"launches"`
}

type V41HotReloadEvalResult struct {
	ParityChecked  bool
	ParityPassed   bool
	MaxAbsDiff     float64
	BaselineUs     float64
	SwappedUs      float64
	BaselineCached bool
	Reason         string
}

type V41HotReloadBatchRequest struct {
	Op                     string                `json:"op,omitempty"`
	ApplyWinner            bool                  `json:"apply_winner,omitempty"`
	RollbackOnRegression   bool                  `json:"rollback_on_regression,omitempty"`
	RegressionTolerancePct float64               `json:"regression_tolerance_pct,omitempty"`
	Candidates             []V41HotReloadRequest `json:"candidates"`
}

type V41HotReloadBatchCandidateResult struct {
	Index   int                 `json:"index"`
	Name    string              `json:"name,omitempty"`
	Receipt V41HotReloadReceipt `json:"receipt"`
	Error   string              `json:"error,omitempty"`
	Winner  bool                `json:"winner,omitempty"`
}

type V41HotReloadBatchReceipt struct {
	Op          string                             `json:"op"`
	Evaluated   int                                `json:"evaluated"`
	ParityClean int                                `json:"parity_clean"`
	Applied     bool                               `json:"applied"`
	WinnerIndex int                                `json:"winner_index"`
	Winner      *V41HotReloadReceipt               `json:"winner,omitempty"`
	Results     []V41HotReloadBatchCandidateResult `json:"results"`
	Reason      string                             `json:"reason,omitempty"`
}

type v41HRBackend interface {
	available() bool
	compileNVRTC(src []byte, arch string) ([]byte, error)
	stagePTX(slot int, ptx []byte, symbol string, gridDim, blockDim, sharedMemBytes int) error
	commitStaged(slot int) error
	discardStaged(slot int) error
	unload(slot int) error
	launches(slot int) uint64
	graphGeneration() uint64
	evalParityAndBench(ctx context.Context, slot int, req V41HotReloadRequest) (V41HotReloadEvalResult, error)
}

type v41HRSlotSpec struct {
	canonicalOp    string
	defaultSymbol  string
	defaultGridDim int
	defaultBlock   int
}

var v41HRSlotSpecs = [V41HotReloadSlotCount]v41HRSlotSpec{
	V41HotReloadSlotMHC: {
		canonicalOp:    "v41_mhc",
		defaultSymbol:  "k_v41e_mhc_pre_t1_p1",
		defaultGridDim: 25,
		defaultBlock:   256,
	},
	V41HotReloadSlotAttn: {
		canonicalOp:    "v41_attn",
		defaultSymbol:  "k_v41e_sparse_mla_attn",
		defaultGridDim: 0,
		defaultBlock:   128,
	},
	V41HotReloadSlotMoERes: {
		canonicalOp:    "v41_moe_res",
		defaultSymbol:  "k_v41e_moe_res_decode",
		defaultGridDim: 0,
		defaultBlock:   256,
	},
}

func ParseV41HotReloadSlot(op string) (int, string, error) {
	switch strings.ToLower(strings.TrimSpace(op)) {
	case "v41_mhc", "mhc", "v41_mhc_pre":
		return V41HotReloadSlotMHC, "v41_mhc", nil
	case "v41_attn", "attn", "v41_sparse_mla_attn":
		return V41HotReloadSlotAttn, "v41_attn", nil
	case "v41_moe_res", "moe_res", "v41_moe":
		return V41HotReloadSlotMoERes, "v41_moe_res", nil
	default:
		return -1, "", fmt.Errorf("unsupported v41 hot-reload op %q (use v41_mhc/mhc, v41_attn/attn, or v41_moe_res/moe_res)", op)
	}
}

func DefaultV41HotReloadSymbol(op string) string {
	slot, _, err := ParseV41HotReloadSlot(op)
	if err != nil {
		return ""
	}
	return v41HRSlotSpecs[slot].defaultSymbol
}

func v41NVRTCArchFlag(arch string) string {
	arch = strings.ToLower(strings.TrimSpace(arch))
	if arch == "" {
		return ""
	}
	if strings.HasPrefix(arch, "sm_") {
		arch = "compute_" + strings.TrimPrefix(arch, "sm_")
	}
	return "--gpu-architecture=" + arch
}

func (r V41HotReloadRequest) parityEnabled() bool {
	if r.Parity == nil {
		return true
	}
	return *r.Parity
}

func (r V41HotReloadRequest) parityTolerance() float64 {
	if r.ParityTol > 0 {
		return r.ParityTol
	}
	return 1e-4
}

func (r V41HotReloadRequest) regressionTolerancePct() float64 {
	if r.RegressionTolerancePct > 0 {
		return r.RegressionTolerancePct
	}
	return 2.0
}

type v41HRSlotEntry struct {
	generation     int
	ptx            []byte
	symbol         string
	gridDim        int
	blockDim       int
	sharedMemBytes int
	digest         string
	compileMs      float64
}

type v41PTXCacheEntry struct {
	key string
	ptx []byte
}

type v41PTXInflightCall struct {
	done chan struct{}
	ptx  []byte
	err  error
}

type v41HRManager struct {
	mu            sync.Mutex
	backend       v41HRBackend
	activeMask    atomic.Uint32
	graphGen      atomic.Uint64
	active        [V41HotReloadSlotCount]*v41HRSlotEntry
	history       [V41HotReloadSlotCount][]*v41HRSlotEntry
	nextGen       [V41HotReloadSlotCount]int
	nvccCompileFn func(ctx context.Context, src []byte, arch string) ([]byte, error)

	cacheMu    sync.Mutex
	cacheMap   map[string]*list.Element
	cacheLRU   *list.List
	inflightMu sync.Mutex
	inflight   map[string]*v41PTXInflightCall
}

func newV41HRManager(backend v41HRBackend) *v41HRManager {
	return &v41HRManager{
		backend:       backend,
		nvccCompileFn: runV41NVCCCompile,
		cacheMap:      make(map[string]*list.Element),
		cacheLRU:      list.New(),
		inflight:      make(map[string]*v41PTXInflightCall),
	}
}

var defaultV41HRManager = newV41HRManager(newDefaultV41HRBackend())

func (m *v41HRManager) setSlotActiveBit(slot int, active bool) {
	if slot < 0 || slot >= 32 {
		return
	}
	bit := uint32(1) << uint(slot)
	for {
		old := m.activeMask.Load()
		var next uint32
		if active {
			next = old | bit
		} else {
			next = old &^ bit
		}
		if m.activeMask.CompareAndSwap(old, next) {
			return
		}
	}
}

func (m *v41HRManager) isSlotActive(slot int) bool {
	if slot < 0 || slot >= 32 {
		return false
	}
	return m.activeMask.Load()&(1<<uint(slot)) != 0
}

func IsV41HotReloadSlotActive(slot int) bool {
	return defaultV41HRManager.isSlotActive(slot)
}

func V41HotReloadAvailable() bool {
	return defaultV41HRManager.available()
}

func (m *v41HRManager) available() bool {
	m.mu.Lock()
	b := m.backend
	m.mu.Unlock()
	return b != nil && b.available()
}

func V41HotReloadStatus() (bool, []V41HotReloadSlotStatus) {
	return defaultV41HRManager.status()
}

func (m *v41HRManager) status() (bool, []V41HotReloadSlotStatus) {
	m.mu.Lock()
	defer m.mu.Unlock()
	avail := m.backend != nil && m.backend.available()
	graphGen := m.graphGen.Load()
	if m.backend != nil {
		if bg := m.backend.graphGeneration(); bg > graphGen {
			graphGen = bg
		}
	}
	out := make([]V41HotReloadSlotStatus, V41HotReloadSlotCount)
	for i := 0; i < V41HotReloadSlotCount; i++ {
		st := V41HotReloadSlotStatus{
			Op:                    v41HRSlotSpecs[i].canonicalOp,
			ActiveGraphGeneration: graphGen,
		}
		if e := m.active[i]; e != nil {
			st.Active = true
			st.Symbol = e.symbol
			st.Generation = e.generation
			st.ArtifactDigest = e.digest
			st.GridDim = e.gridDim
			st.BlockDim = e.blockDim
			st.SharedMemBytes = e.sharedMemBytes
			st.NVRTCCompileMs = e.compileMs
		}
		if m.backend != nil {
			st.Launches = m.backend.launches(i)
		}
		out[i] = st
	}
	return avail, out
}

func HotReloadV41Kernel(ctx context.Context, req V41HotReloadRequest) (V41HotReloadReceipt, error) {
	return defaultV41HRManager.reload(ctx, req)
}

func (m *v41HRManager) reload(ctx context.Context, req V41HotReloadRequest) (V41HotReloadReceipt, error) {
	slot, canonicalOp, err := ParseV41HotReloadSlot(req.Op)
	if err != nil {
		return V41HotReloadReceipt{Op: req.Op, Status: "rejected", Reason: err.Error()}, err
	}
	spec := v41HRSlotSpecs[slot]
	symbol := strings.TrimSpace(req.Symbol)
	if symbol == "" {
		symbol = spec.defaultSymbol
	}
	gridDim := req.GridDim
	if gridDim <= 0 {
		gridDim = spec.defaultGridDim
	}
	blockDim := req.BlockDim
	if blockDim <= 0 {
		blockDim = spec.defaultBlock
	}
	if blockDim < 32 || blockDim > 1024 {
		err := fmt.Errorf("invalid block_dim %d (must be 32..1024)", blockDim)
		return V41HotReloadReceipt{Op: canonicalOp, Symbol: symbol, Status: "rejected", Reason: err.Error()}, err
	}
	if req.SharedMemBytes < 0 {
		err := fmt.Errorf("invalid shared_mem_bytes %d", req.SharedMemBytes)
		return V41HotReloadReceipt{Op: canonicalOp, Symbol: symbol, Status: "rejected", Reason: err.Error()}, err
	}

	m.mu.Lock()
	backend := m.backend
	m.mu.Unlock()
	if backend == nil || !backend.available() {
		return V41HotReloadReceipt{Op: canonicalOp, Symbol: symbol, Status: "rejected", Reason: ErrV41HotReloadUnavailable.Error()}, ErrV41HotReloadUnavailable
	}

	compileStart := time.Now()
	ptx, err := m.resolvePTX(ctx, backend, req)
	compileMs := float64(time.Since(compileStart).Microseconds()) / 1000.0
	if err != nil {
		return V41HotReloadReceipt{Op: canonicalOp, Symbol: symbol, Status: "rejected", CompileMs: compileMs, Reason: err.Error()}, err
	}
	digest := v41SHA256Digest(ptx)

	m.mu.Lock()
	defer m.mu.Unlock()

	prev := m.active[slot]
	prevGen := 0
	if prev != nil {
		prevGen = prev.generation
	}

	if err := m.backend.stagePTX(slot, ptx, symbol, gridDim, blockDim, req.SharedMemBytes); err != nil {
		return V41HotReloadReceipt{
			Op:                 canonicalOp,
			Symbol:             symbol,
			Generation:         prevGen,
			PreviousGeneration: prevGen,
			Status:             "rejected",
			ArtifactDigest:     digest,
			CompileMs:          compileMs,
			Reason:             err.Error(),
		}, err
	}

	evalRes, evalErr := m.backend.evalParityAndBench(ctx, slot, req)
	if evalErr != nil {
		_ = m.backend.discardStaged(slot)
		return V41HotReloadReceipt{
			Op:                 canonicalOp,
			Symbol:             symbol,
			Generation:         prevGen,
			PreviousGeneration: prevGen,
			Status:             "rejected",
			ArtifactDigest:     digest,
			CompileMs:          compileMs,
			Reason:             evalErr.Error(),
		}, evalErr
	}

	if req.parityEnabled() && (!evalRes.ParityChecked || !evalRes.ParityPassed) {
		_ = m.backend.discardStaged(slot)
		reason := evalRes.Reason
		if reason == "" {
			if !evalRes.ParityChecked {
				reason = "parity verification requested but not executed"
			} else {
				reason = fmt.Sprintf("parity failed: max_abs_diff=%g > tol=%g", evalRes.MaxAbsDiff, req.parityTolerance())
			}
		}
		return V41HotReloadReceipt{
			Op:                 canonicalOp,
			Symbol:             symbol,
			Generation:         prevGen,
			PreviousGeneration: prevGen,
			Status:             "rejected",
			ArtifactDigest:     digest,
			CompileMs:          compileMs,
			BaselineCached:     evalRes.BaselineCached,
			ParityChecked:      evalRes.ParityChecked,
			ParityPassed:       false,
			MaxAbsDiff:         evalRes.MaxAbsDiff,
			BaselineUs:         evalRes.BaselineUs,
			SwappedUs:          evalRes.SwappedUs,
			Reason:             reason,
		}, errors.New(reason)
	}

	var speedupX float64
	if evalRes.BaselineUs > 0 && evalRes.SwappedUs > 0 {
		speedupX = evalRes.BaselineUs / evalRes.SwappedUs
	}
	if req.RollbackOnRegression && evalRes.BaselineUs > 0 && evalRes.SwappedUs > 0 {
		limitUs := evalRes.BaselineUs * (1.0 + req.regressionTolerancePct()/100.0)
		if evalRes.SwappedUs > limitUs {
			_ = m.backend.discardStaged(slot)
			reason := fmt.Sprintf("regression rollback: swapped=%.3fus > limit=%.3fus (baseline=%.3fus, tol=%.2f%%)",
				evalRes.SwappedUs, limitUs, evalRes.BaselineUs, req.regressionTolerancePct())
			return V41HotReloadReceipt{
				Op:                 canonicalOp,
				Symbol:             symbol,
				Generation:         prevGen,
				PreviousGeneration: prevGen,
				Status:             "rolled_back",
				ArtifactDigest:     digest,
				CompileMs:          compileMs,
				BaselineCached:     evalRes.BaselineCached,
				ParityChecked:      evalRes.ParityChecked,
				ParityPassed:       evalRes.ParityPassed,
				MaxAbsDiff:         evalRes.MaxAbsDiff,
				BaselineUs:         evalRes.BaselineUs,
				SwappedUs:          evalRes.SwappedUs,
				SpeedupX:           speedupX,
				Reason:             reason,
			}, errors.New(reason)
		}
	}

	swapStart := time.Now()
	if err := m.backend.commitStaged(slot); err != nil {
		_ = m.backend.discardStaged(slot)
		return V41HotReloadReceipt{
			Op:                 canonicalOp,
			Symbol:             symbol,
			Generation:         prevGen,
			PreviousGeneration: prevGen,
			Status:             "rejected",
			ArtifactDigest:     digest,
			CompileMs:          compileMs,
			Reason:             err.Error(),
		}, err
	}
	swapMs := float64(time.Since(swapStart).Microseconds()) / 1000.0

	m.nextGen[slot]++
	newGen := m.nextGen[slot]
	ptxCopy := append([]byte(nil), ptx...)
	entry := &v41HRSlotEntry{
		generation:     newGen,
		ptx:            ptxCopy,
		symbol:         symbol,
		gridDim:        gridDim,
		blockDim:       blockDim,
		sharedMemBytes: req.SharedMemBytes,
		digest:         digest,
		compileMs:      compileMs,
	}
	m.active[slot] = entry
	m.history[slot] = append(m.history[slot], entry)
	m.setSlotActiveBit(slot, true)
	graphGen := m.graphGen.Add(1)
	if bg := m.backend.graphGeneration(); bg > graphGen {
		graphGen = bg
	}

	return V41HotReloadReceipt{
		Op:                 canonicalOp,
		Symbol:             symbol,
		Generation:         newGen,
		PreviousGeneration: prevGen,
		GraphGeneration:    graphGen,
		Status:             "applied",
		ArtifactDigest:     digest,
		CompileMs:          compileMs,
		SwapMs:             swapMs,
		BaselineCached:     evalRes.BaselineCached,
		ParityChecked:      evalRes.ParityChecked,
		ParityPassed:       evalRes.ParityPassed,
		MaxAbsDiff:         evalRes.MaxAbsDiff,
		BaselineUs:         evalRes.BaselineUs,
		SwappedUs:          evalRes.SwappedUs,
		SpeedupX:           speedupX,
		Launches:           m.backend.launches(slot),
	}, nil
}

func HotReloadV41KernelBatch(ctx context.Context, req V41HotReloadBatchRequest) (V41HotReloadBatchReceipt, error) {
	return defaultV41HRManager.reloadBatch(ctx, req)
}

func (m *v41HRManager) reloadBatch(ctx context.Context, req V41HotReloadBatchRequest) (V41HotReloadBatchReceipt, error) {
	if len(req.Candidates) == 0 {
		err := errors.New("reload-batch requires at least one candidate")
		return V41HotReloadBatchReceipt{Op: req.Op, WinnerIndex: -1, Reason: err.Error()}, err
	}
	batchOp := strings.TrimSpace(req.Op)
	if batchOp == "" {
		batchOp = strings.TrimSpace(req.Candidates[0].Op)
	}
	slot, canonicalOp, err := ParseV41HotReloadSlot(batchOp)
	if err != nil {
		return V41HotReloadBatchReceipt{Op: batchOp, WinnerIndex: -1, Reason: err.Error()}, err
	}
	spec := v41HRSlotSpecs[slot]

	m.mu.Lock()
	backend := m.backend
	m.mu.Unlock()
	if backend == nil || !backend.available() {
		return V41HotReloadBatchReceipt{Op: canonicalOp, WinnerIndex: -1, Reason: ErrV41HotReloadUnavailable.Error()}, ErrV41HotReloadUnavailable
	}

	type preparedCand struct {
		req            V41HotReloadRequest
		symbol         string
		gridDim        int
		blockDim       int
		sharedMemBytes int
		ptx            []byte
		digest         string
		compileMs      float64
		prepErr        error
	}

	prepared := make([]preparedCand, len(req.Candidates))
	for i, c := range req.Candidates {
		if strings.TrimSpace(c.Op) == "" {
			c.Op = canonicalOp
		}
		if !c.RollbackOnRegression && req.RollbackOnRegression {
			c.RollbackOnRegression = true
		}
		if c.RegressionTolerancePct <= 0 && req.RegressionTolerancePct > 0 {
			c.RegressionTolerancePct = req.RegressionTolerancePct
		}
		cSlot, _, cErr := ParseV41HotReloadSlot(c.Op)
		if cErr != nil {
			prepared[i] = preparedCand{req: c, prepErr: cErr}
			continue
		}
		if cSlot != slot {
			prepared[i] = preparedCand{req: c, prepErr: fmt.Errorf("candidate %d op %q does not match batch op %q", i, c.Op, canonicalOp)}
			continue
		}
		sym := strings.TrimSpace(c.Symbol)
		if sym == "" {
			sym = spec.defaultSymbol
		}
		gridDim := c.GridDim
		if gridDim <= 0 {
			gridDim = spec.defaultGridDim
		}
		blockDim := c.BlockDim
		if blockDim <= 0 {
			blockDim = spec.defaultBlock
		}
		if blockDim < 32 || blockDim > 1024 {
			prepared[i] = preparedCand{req: c, symbol: sym, prepErr: fmt.Errorf("invalid block_dim %d (must be 32..1024)", blockDim)}
			continue
		}
		if c.SharedMemBytes < 0 {
			prepared[i] = preparedCand{req: c, symbol: sym, prepErr: fmt.Errorf("invalid shared_mem_bytes %d", c.SharedMemBytes)}
			continue
		}
		compileStart := time.Now()
		ptx, compErr := m.resolvePTX(ctx, backend, c)
		compileMs := float64(time.Since(compileStart).Microseconds()) / 1000.0
		if compErr != nil {
			prepared[i] = preparedCand{req: c, symbol: sym, compileMs: compileMs, prepErr: compErr}
			continue
		}
		prepared[i] = preparedCand{
			req:            c,
			symbol:         sym,
			gridDim:        gridDim,
			blockDim:       blockDim,
			sharedMemBytes: c.SharedMemBytes,
			ptx:            ptx,
			digest:         v41SHA256Digest(ptx),
			compileMs:      compileMs,
		}
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	prev := m.active[slot]
	prevGen := 0
	if prev != nil {
		prevGen = prev.generation
	}

	results := make([]V41HotReloadBatchCandidateResult, len(prepared))
	bestIdx := -1
	parityClean := 0

	for i, pc := range prepared {
		res := V41HotReloadBatchCandidateResult{
			Index: i,
			Name:  pc.req.Name,
			Receipt: V41HotReloadReceipt{
				Op:                 canonicalOp,
				Symbol:             pc.symbol,
				Generation:         prevGen,
				PreviousGeneration: prevGen,
				ArtifactDigest:     pc.digest,
				CompileMs:          pc.compileMs,
			},
		}
		if pc.prepErr != nil {
			res.Receipt.Status = "rejected"
			res.Receipt.Reason = pc.prepErr.Error()
			res.Error = pc.prepErr.Error()
			results[i] = res
			continue
		}
		if err := m.backend.stagePTX(slot, pc.ptx, pc.symbol, pc.gridDim, pc.blockDim, pc.sharedMemBytes); err != nil {
			res.Receipt.Status = "rejected"
			res.Receipt.Reason = err.Error()
			res.Error = err.Error()
			results[i] = res
			continue
		}
		evalRes, evalErr := m.backend.evalParityAndBench(ctx, slot, pc.req)
		_ = m.backend.discardStaged(slot)
		if evalErr != nil {
			res.Receipt.Status = "rejected"
			res.Receipt.Reason = evalErr.Error()
			res.Error = evalErr.Error()
			results[i] = res
			continue
		}
		res.Receipt.BaselineCached = evalRes.BaselineCached
		res.Receipt.ParityChecked = evalRes.ParityChecked
		res.Receipt.ParityPassed = evalRes.ParityPassed
		res.Receipt.MaxAbsDiff = evalRes.MaxAbsDiff
		res.Receipt.BaselineUs = evalRes.BaselineUs
		res.Receipt.SwappedUs = evalRes.SwappedUs
		if evalRes.BaselineUs > 0 && evalRes.SwappedUs > 0 {
			res.Receipt.SpeedupX = evalRes.BaselineUs / evalRes.SwappedUs
		}
		if pc.req.parityEnabled() && (!evalRes.ParityChecked || !evalRes.ParityPassed) {
			reason := evalRes.Reason
			if reason == "" {
				if !evalRes.ParityChecked {
					reason = "parity verification requested but not executed"
				} else {
					reason = fmt.Sprintf("parity failed: max_abs_diff=%g > tol=%g", evalRes.MaxAbsDiff, pc.req.parityTolerance())
				}
			}
			res.Receipt.ParityPassed = false
			res.Receipt.Status = "rejected"
			res.Receipt.Reason = reason
			res.Error = reason
			results[i] = res
			continue
		}
		if pc.req.RollbackOnRegression && evalRes.BaselineUs > 0 && evalRes.SwappedUs > 0 {
			limitUs := evalRes.BaselineUs * (1.0 + pc.req.regressionTolerancePct()/100.0)
			if evalRes.SwappedUs > limitUs {
				reason := fmt.Sprintf("regression rejected: swapped=%.3fus > limit=%.3fus (baseline=%.3fus, tol=%.2f%%)",
					evalRes.SwappedUs, limitUs, evalRes.BaselineUs, pc.req.regressionTolerancePct())
				res.Receipt.Status = "rejected"
				res.Receipt.Reason = reason
				res.Error = reason
				results[i] = res
				continue
			}
		}
		res.Receipt.Status = "evaluated"
		parityClean++
		results[i] = res

		if bestIdx < 0 {
			bestIdx = i
		} else {
			cur := results[bestIdx].Receipt
			cand := res.Receipt
			if cand.SwappedUs > 0 && (cur.SwappedUs <= 0 || cand.SwappedUs < cur.SwappedUs) {
				bestIdx = i
			} else if cand.SwappedUs <= 0 && cur.SwappedUs <= 0 && cand.SpeedupX > cur.SpeedupX {
				bestIdx = i
			}
		}
	}

	batch := V41HotReloadBatchReceipt{
		Op:          canonicalOp,
		Evaluated:   len(prepared),
		ParityClean: parityClean,
		WinnerIndex: bestIdx,
		Results:     results,
	}

	if bestIdx < 0 {
		batch.Reason = "no candidate passed parity and regression gates"
		if req.ApplyWinner {
			return batch, errors.New(batch.Reason)
		}
		return batch, nil
	}

	results[bestIdx].Winner = true
	if !req.ApplyWinner {
		w := results[bestIdx].Receipt
		batch.Winner = &w
		return batch, nil
	}

	win := prepared[bestIdx]
	if err := m.backend.stagePTX(slot, win.ptx, win.symbol, win.gridDim, win.blockDim, win.sharedMemBytes); err != nil {
		batch.Reason = err.Error()
		return batch, err
	}
	swapStart := time.Now()
	if err := m.backend.commitStaged(slot); err != nil {
		_ = m.backend.discardStaged(slot)
		batch.Reason = err.Error()
		return batch, err
	}
	swapMs := float64(time.Since(swapStart).Microseconds()) / 1000.0

	m.nextGen[slot]++
	newGen := m.nextGen[slot]
	ptxCopy := append([]byte(nil), win.ptx...)
	entry := &v41HRSlotEntry{
		generation:     newGen,
		ptx:            ptxCopy,
		symbol:         win.symbol,
		gridDim:        win.gridDim,
		blockDim:       win.blockDim,
		sharedMemBytes: win.sharedMemBytes,
		digest:         win.digest,
		compileMs:      win.compileMs,
	}
	m.active[slot] = entry
	m.history[slot] = append(m.history[slot], entry)
	m.setSlotActiveBit(slot, true)
	graphGen := m.graphGen.Add(1)
	if bg := m.backend.graphGeneration(); bg > graphGen {
		graphGen = bg
	}

	results[bestIdx].Receipt.Generation = newGen
	results[bestIdx].Receipt.PreviousGeneration = prevGen
	results[bestIdx].Receipt.GraphGeneration = graphGen
	results[bestIdx].Receipt.Status = "applied"
	results[bestIdx].Receipt.SwapMs = swapMs
	results[bestIdx].Receipt.Launches = m.backend.launches(slot)
	w := results[bestIdx].Receipt
	batch.Applied = true
	batch.Winner = &w
	return batch, nil
}

func RollbackV41Kernel(ctx context.Context, op string, targetGeneration int) (V41HotReloadReceipt, error) {
	return defaultV41HRManager.rollback(ctx, op, targetGeneration)
}

func (m *v41HRManager) rollback(_ context.Context, op string, targetGeneration int) (V41HotReloadReceipt, error) {
	slot, canonicalOp, err := ParseV41HotReloadSlot(op)
	if err != nil {
		return V41HotReloadReceipt{Op: op, Status: "rejected", Reason: err.Error()}, err
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.backend == nil || !m.backend.available() {
		return V41HotReloadReceipt{Op: canonicalOp, Status: "rejected", Reason: ErrV41HotReloadUnavailable.Error()}, ErrV41HotReloadUnavailable
	}

	prevGen := 0
	if m.active[slot] != nil {
		prevGen = m.active[slot].generation
	}

	if targetGeneration <= 0 {
		if err := m.backend.unload(slot); err != nil {
			return V41HotReloadReceipt{Op: canonicalOp, Generation: prevGen, PreviousGeneration: prevGen, Status: "rollback_failed", Reason: err.Error()}, err
		}
		m.active[slot] = nil
		m.setSlotActiveBit(slot, false)
		graphGen := m.graphGen.Add(1)
		if bg := m.backend.graphGeneration(); bg > graphGen {
			graphGen = bg
		}
		return V41HotReloadReceipt{
			Op:                 canonicalOp,
			Symbol:             v41HRSlotSpecs[slot].defaultSymbol,
			Generation:         0,
			PreviousGeneration: prevGen,
			GraphGeneration:    graphGen,
			Status:             "rolled_back",
		}, nil
	}

	var target *v41HRSlotEntry
	for i := len(m.history[slot]) - 1; i >= 0; i-- {
		if m.history[slot][i].generation == targetGeneration {
			target = m.history[slot][i]
			break
		}
	}
	if target == nil {
		err := fmt.Errorf("v41 hot-reload op %q: generation %d not found", canonicalOp, targetGeneration)
		return V41HotReloadReceipt{Op: canonicalOp, Generation: prevGen, PreviousGeneration: prevGen, Status: "rollback_failed", Reason: err.Error()}, err
	}

	swapStart := time.Now()
	if err := m.backend.stagePTX(slot, target.ptx, target.symbol, target.gridDim, target.blockDim, target.sharedMemBytes); err != nil {
		return V41HotReloadReceipt{Op: canonicalOp, Generation: prevGen, PreviousGeneration: prevGen, Status: "rollback_failed", Reason: err.Error()}, err
	}
	if err := m.backend.commitStaged(slot); err != nil {
		_ = m.backend.discardStaged(slot)
		return V41HotReloadReceipt{Op: canonicalOp, Generation: prevGen, PreviousGeneration: prevGen, Status: "rollback_failed", Reason: err.Error()}, err
	}
	swapMs := float64(time.Since(swapStart).Microseconds()) / 1000.0
	m.active[slot] = target
	m.setSlotActiveBit(slot, true)
	graphGen := m.graphGen.Add(1)
	if bg := m.backend.graphGeneration(); bg > graphGen {
		graphGen = bg
	}
	return V41HotReloadReceipt{
		Op:                 canonicalOp,
		Symbol:             target.symbol,
		Generation:         target.generation,
		PreviousGeneration: prevGen,
		GraphGeneration:    graphGen,
		Status:             "rolled_back",
		ArtifactDigest:     target.digest,
		SwapMs:             swapMs,
		Launches:           m.backend.launches(slot),
	}, nil
}

func (m *v41HRManager) resolvePTX(ctx context.Context, backend v41HRBackend, req V41HotReloadRequest) ([]byte, error) {
	if strings.TrimSpace(req.PTXBase64) != "" {
		raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(req.PTXBase64))
		if err != nil {
			return nil, fmt.Errorf("decode ptx_base64: %w", err)
		}
		if len(raw) == 0 {
			return nil, errors.New("ptx_base64 decoded to empty payload")
		}
		return raw, nil
	}
	var src []byte
	if strings.TrimSpace(req.SourceCode) != "" {
		src = []byte(req.SourceCode)
	} else if strings.TrimSpace(req.SourcePath) != "" {
		data, err := os.ReadFile(req.SourcePath)
		if err != nil {
			return nil, fmt.Errorf("read source_path: %w", err)
		}
		if bytes.Contains(data, []byte(".version ")) && bytes.Contains(data, []byte(".target ")) {
			return data, nil
		}
		src = data
	} else {
		return nil, errors.New("one of ptx_base64, source_code, or source_path is required")
	}

	arch := strings.TrimSpace(req.Arch)
	key := v41PTXCacheKey(arch, src)
	if cached, ok := m.getCachedPTX(key); ok {
		return cached, nil
	}

	m.inflightMu.Lock()
	if call, ok := m.inflight[key]; ok {
		m.inflightMu.Unlock()
		select {
		case <-call.done:
			return append([]byte(nil), call.ptx...), call.err
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	call := &v41PTXInflightCall{done: make(chan struct{})}
	m.inflight[key] = call
	m.inflightMu.Unlock()

	ptx, err := backend.compileNVRTC(src, arch)
	if errors.Is(err, ErrV41NVRTCUnavailable) {
		ptx, err = m.nvccCompileFn(ctx, src, arch)
	}

	if err == nil && len(ptx) > 0 {
		m.putCachedPTX(key, ptx)
	}

	call.ptx = ptx
	call.err = err
	close(call.done)

	m.inflightMu.Lock()
	delete(m.inflight, key)
	m.inflightMu.Unlock()

	if err != nil {
		return nil, err
	}
	return append([]byte(nil), ptx...), nil
}

func v41PTXCacheKey(arch string, src []byte) string {
	h := sha256.New()
	h.Write([]byte("v41-ptx-v1\x00"))
	h.Write([]byte(strings.ToLower(strings.TrimSpace(arch))))
	h.Write([]byte{0})
	h.Write(src)
	return hex.EncodeToString(h.Sum(nil))
}

func (m *v41HRManager) getCachedPTX(key string) ([]byte, bool) {
	m.cacheMu.Lock()
	defer m.cacheMu.Unlock()
	if el, ok := m.cacheMap[key]; ok {
		m.cacheLRU.MoveToFront(el)
		ent := el.Value.(*v41PTXCacheEntry)
		return append([]byte(nil), ent.ptx...), true
	}
	return nil, false
}

func (m *v41HRManager) putCachedPTX(key string, ptx []byte) {
	m.cacheMu.Lock()
	defer m.cacheMu.Unlock()
	if el, ok := m.cacheMap[key]; ok {
		m.cacheLRU.MoveToFront(el)
		el.Value.(*v41PTXCacheEntry).ptx = append([]byte(nil), ptx...)
		return
	}
	el := m.cacheLRU.PushFront(&v41PTXCacheEntry{key: key, ptx: append([]byte(nil), ptx...)})
	m.cacheMap[key] = el
	for m.cacheLRU.Len() > maxV41PTXCacheEntries {
		back := m.cacheLRU.Back()
		if back == nil {
			break
		}
		m.cacheLRU.Remove(back)
		delete(m.cacheMap, back.Value.(*v41PTXCacheEntry).key)
	}
}

func v41SHA256Digest(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func runV41NVCCCompile(ctx context.Context, src []byte, arch string) ([]byte, error) {
	nvcc, err := exec.LookPath("nvcc")
	if err != nil {
		for _, cand := range []string{"/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"} {
			if st, statErr := os.Stat(cand); statErr == nil && !st.IsDir() {
				nvcc = cand
				err = nil
				break
			}
		}
	}
	if err != nil {
		return nil, errors.New("nvcc not found and nvrtc unavailable")
	}
	tmpDir, err := os.MkdirTemp("", "trantor-v41-hr-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmpDir)

	cuPath := filepath.Join(tmpDir, "kernel.cu")
	ptxPath := filepath.Join(tmpDir, "kernel.ptx")
	if err := os.WriteFile(cuPath, src, 0600); err != nil {
		return nil, err
	}
	args := []string{"--ptx", "-O3"}
	if arch = strings.TrimSpace(arch); arch != "" {
		args = append(args, "-arch="+arch)
	}
	args = append(args, cuPath, "-o", ptxPath)
	cmd := exec.CommandContext(ctx, nvcc, args...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("nvcc --ptx failed: %w: %s", err, strings.TrimSpace(string(out)))
	}
	return os.ReadFile(ptxPath)
}

type V41ComponentReloadRequest struct {
	ComponentID string          `json:"component_id"`
	Payload     json.RawMessage `json:"payload"`
}

type V41ComponentRollbackRequest struct {
	ComponentID string `json:"component_id"`
	Generation  int    `json:"generation"`
	Op          string `json:"op,omitempty"`
}

type V41ComponentReloadResponse struct {
	ComponentID string              `json:"component_id"`
	Plane       string              `json:"plane"`
	Generation  int                 `json:"generation"`
	Reloaded    bool                `json:"reloaded"`
	RolledBack  bool                `json:"rolled_back,omitempty"`
	Source      string              `json:"source,omitempty"`
	Digest      string              `json:"digest,omitempty"`
	Receipt     V41HotReloadReceipt `json:"receipt"`
}

type V41ComponentStatusResponse struct {
	ComponentID string                   `json:"component_id"`
	Plane       string                   `json:"plane"`
	Configured  bool                     `json:"configured"`
	Slots       []V41HotReloadSlotStatus `json:"slots"`
}

func RegisterV41HotReloadRoutes(mux *http.ServeMux) {
	if mux == nil {
		return
	}
	mux.HandleFunc("/v1/trantor/v41/components", HandleV41ComponentsStatus)
	mux.HandleFunc("/v1/trantor/v41/components/reload", HandleV41ComponentsReload)
	mux.HandleFunc("/v1/trantor/v41/components/reload-batch", HandleV41ComponentsReloadBatch)
	mux.HandleFunc("/v1/trantor/v41/components/rollback", HandleV41ComponentsRollback)
	mux.HandleFunc("/v1/trantor/v41/offload", HandleV41OffloadTuning)
}

func HandleV41ComponentsStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	avail, slots := V41HotReloadStatus()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(V41ComponentStatusResponse{
		ComponentID: "cuda-kernel",
		Plane:       "hardware",
		Configured:  avail,
		Slots:       slots,
	})
}

func HandleV41ComponentsReload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var env V41ComponentReloadRequest
	if err := json.NewDecoder(r.Body).Decode(&env); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	cid := strings.TrimSpace(env.ComponentID)
	if cid != "cuda-kernel" && cid != "v41-cuda-kernel" {
		http.Error(w, fmt.Sprintf("unsupported component_id %q", cid), http.StatusBadRequest)
		return
	}
	var req V41HotReloadRequest
	if err := json.Unmarshal(env.Payload, &req); err != nil {
		http.Error(w, "invalid payload: "+err.Error(), http.StatusBadRequest)
		return
	}
	receipt, err := HotReloadV41Kernel(r.Context(), req)
	w.Header().Set("Content-Type", "application/json")
	if err != nil {
		w.WriteHeader(http.StatusUnprocessableEntity)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error":   err.Error(),
			"receipt": receipt,
		})
		return
	}
	_ = json.NewEncoder(w).Encode(V41ComponentReloadResponse{
		ComponentID: cid,
		Plane:       "hardware",
		Generation:  receipt.Generation,
		Reloaded:    true,
		Source:      receipt.Op + ":" + receipt.Symbol,
		Digest:      receipt.ArtifactDigest,
		Receipt:     receipt,
	})
}

func HandleV41ComponentsReloadBatch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var raw json.RawMessage
	if err := json.NewDecoder(r.Body).Decode(&raw); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	var env V41ComponentReloadRequest
	_ = json.Unmarshal(raw, &env)
	var req V41HotReloadBatchRequest
	if strings.TrimSpace(env.ComponentID) != "" {
		cid := strings.TrimSpace(env.ComponentID)
		if cid != "cuda-kernel" && cid != "v41-cuda-kernel" {
			http.Error(w, fmt.Sprintf("unsupported component_id %q", cid), http.StatusBadRequest)
			return
		}
		if err := json.Unmarshal(env.Payload, &req); err != nil {
			http.Error(w, "invalid payload: "+err.Error(), http.StatusBadRequest)
			return
		}
	} else {
		if err := json.Unmarshal(raw, &req); err != nil {
			http.Error(w, "invalid batch request: "+err.Error(), http.StatusBadRequest)
			return
		}
	}
	receipt, err := HotReloadV41KernelBatch(r.Context(), req)
	w.Header().Set("Content-Type", "application/json")
	if err != nil {
		w.WriteHeader(http.StatusUnprocessableEntity)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error":   err.Error(),
			"receipt": receipt,
		})
		return
	}
	_ = json.NewEncoder(w).Encode(receipt)
}

func HandleV41ComponentsRollback(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req V41ComponentRollbackRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	cid := strings.TrimSpace(req.ComponentID)
	if cid != "cuda-kernel" && cid != "v41-cuda-kernel" {
		http.Error(w, fmt.Sprintf("unsupported component_id %q", cid), http.StatusBadRequest)
		return
	}
	op := strings.TrimSpace(req.Op)
	if op == "" {
		op = "v41_mhc"
	}
	receipt, err := RollbackV41Kernel(r.Context(), op, req.Generation)
	w.Header().Set("Content-Type", "application/json")
	if err != nil {
		w.WriteHeader(http.StatusUnprocessableEntity)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error":   err.Error(),
			"receipt": receipt,
		})
		return
	}
	_ = json.NewEncoder(w).Encode(V41ComponentReloadResponse{
		ComponentID: cid,
		Plane:       "hardware",
		Generation:  receipt.Generation,
		RolledBack:  true,
		Source:      receipt.Op + ":" + receipt.Symbol,
		Digest:      receipt.ArtifactDigest,
		Receipt:     receipt,
	})
}

type V41OffloadStatusResponse struct {
	Active    bool                           `json:"active"`
	Tuning    v41offload.OffloadTuning       `json:"tuning"`
	Telemetry v41offload.ControllerTelemetry `json:"telemetry"`
}

type V41OffloadReloadResponse struct {
	Active     bool                           `json:"active"`
	Reloaded   bool                           `json:"reloaded"`
	Generation uint64                         `json:"generation"`
	Previous   v41offload.OffloadTuning       `json:"previous"`
	Current    v41offload.OffloadTuning       `json:"current"`
	Telemetry  v41offload.ControllerTelemetry `json:"telemetry"`
}

func HandleV41OffloadTuning(w http.ResponseWriter, r *http.Request) {
	ctrl := v41offload.ActiveController()
	switch r.Method {
	case http.MethodGet:
		w.Header().Set("Content-Type", "application/json")
		if ctrl == nil {
			_ = json.NewEncoder(w).Encode(V41OffloadStatusResponse{Active: false})
			return
		}
		_ = json.NewEncoder(w).Encode(V41OffloadStatusResponse{
			Active:    true,
			Tuning:    ctrl.Tuning(),
			Telemetry: ctrl.Telemetry(),
		})
	case http.MethodPost:
		w.Header().Set("Content-Type", "application/json")
		if ctrl == nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"active": false,
				"error":  "v41 tiered offload controller not active",
			})
			return
		}
		var patch v41offload.OffloadTuningPatch
		if err := json.NewDecoder(r.Body).Decode(&patch); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": "invalid json: " + err.Error()})
			return
		}
		if patch.MaxPromotesPerLayer != nil && *patch.MaxPromotesPerLayer < 0 {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": "max_promotes_per_layer must be >= 0"})
			return
		}
		prev, cur, gen := ctrl.UpdateTuning(patch)
		_ = json.NewEncoder(w).Encode(V41OffloadReloadResponse{
			Active:     true,
			Reloaded:   true,
			Generation: gen,
			Previous:   prev,
			Current:    cur,
			Telemetry:  ctrl.Telemetry(),
		})
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}
