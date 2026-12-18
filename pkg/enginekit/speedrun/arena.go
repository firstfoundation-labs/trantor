package speedrun

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const maxRollbackHistory = 8

type ArenaConfig struct {
	WorkDir            string
	Track              string
	TargetX            float64
	Budget             time.Duration
	ParityTol          float64
	RegressionTol      float64
	WarmupReps         int
	TimedReps          int
	Steps              int
	BackgroundLoad     bool
	GoBin              string
	BaselineSourcePath string
	BaselineSourceCode string
	HardwareLabel      string
	Label              string
	Technique          string
}

type workerProc struct {
	mu      sync.Mutex
	binPath string
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	stdout  *bufio.Reader
	stderr  strings.Builder
	closed  bool
}

func startWorker(binPath, weightsPath string) (*workerProc, error) {
	cmd := exec.Command(binPath)
	cmd.Env = append(os.Environ(), "SPEEDRUN_WEIGHTS_PATH="+weightsPath)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, err
	}
	wp := &workerProc{
		binPath: binPath,
		cmd:     cmd,
		stdin:   stdin,
		stdout:  bufio.NewReaderSize(stdoutPipe, 1<<16),
	}
	cmd.Stderr = &wp.stderr
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		_ = stdoutPipe.Close()
		return nil, err
	}
	return wp, nil
}

func (w *workerProc) eval(req EvalRequest) (EvalResponse, error) {
	b, err := json.Marshal(req)
	if err != nil {
		return EvalResponse{}, err
	}
	b = append(b, '\n')

	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return EvalResponse{}, errors.New("speedrun: worker closed")
	}
	if _, err := w.stdin.Write(b); err != nil {
		return EvalResponse{}, fmt.Errorf("write request: %w (stderr: %s)", err, strings.TrimSpace(w.stderr.String()))
	}
	line, err := w.stdout.ReadBytes('\n')
	if err != nil {
		return EvalResponse{}, fmt.Errorf("read response: %w (stderr: %s)", err, strings.TrimSpace(w.stderr.String()))
	}
	var resp EvalResponse
	if err := json.Unmarshal(line, &resp); err != nil {
		return EvalResponse{}, fmt.Errorf("decode response: %w", err)
	}
	return resp, nil
}

func (w *workerProc) close() {
	if w == nil {
		return
	}
	w.mu.Lock()
	if w.closed {
		w.mu.Unlock()
		return
	}
	w.closed = true
	stdin := w.stdin
	cmd := w.cmd
	w.stdin = nil
	w.cmd = nil
	w.mu.Unlock()

	if stdin != nil {
		_ = stdin.Close()
	}
	if cmd != nil {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		_ = cmd.Wait()
	}
}

type workerSnapshot struct {
	generation   int
	name         string
	sourceSHA256 string
	tokS         float64
	msPerTok     float64
	speedupX     float64
	worker       *workerProc
}

type Arena struct {
	cfg           ArenaConfig
	model         *Q8Model
	weightsPath   string
	weightsSHA    string
	weightsBytes  int64
	judgeSHA      string
	binDir        string
	startTime     time.Time
	startedAt     string
	baselineTokS  float64
	baselineMsTok float64

	reloadMu sync.Mutex
	liveMu   sync.RWMutex
	active   *workerSnapshot
	history  []workerSnapshot

	peakSpeedupX    float64
	timeToTargetMs  float64
	targetCrossed   bool
	winnerName      string
	winnerSourceSHA string
	attempts        []AttemptReceipt
	appliedReloads  int
	rejectedReloads int
	rolledReloads   int

	droppedReqs atomic.Int64
	servedReqs  atomic.Int64
	bgCancel    context.CancelFunc
	bgDone      chan struct{}
	closed      atomic.Bool
}

func NewArena(ctx context.Context, cfg ArenaConfig) (*Arena, error) {
	if cfg.WorkDir == "" {
		td, err := os.MkdirTemp("", "trantor-speedrun-*")
		if err != nil {
			return nil, err
		}
		cfg.WorkDir = td
	}
	if cfg.Track == "" {
		cfg.Track = TrackCPUQ8Decode
	}
	if cfg.TargetX <= 0 {
		cfg.TargetX = DefaultTargetX
	}
	if cfg.Budget <= 0 {
		cfg.Budget = DefaultBudget
	}
	if cfg.ParityTol <= 0 {
		cfg.ParityTol = DefaultParityTol
	}
	if cfg.RegressionTol <= 0 {
		cfg.RegressionTol = DefaultRegressionTol
	}
	if cfg.WarmupReps <= 0 {
		cfg.WarmupReps = DefaultWarmupReps
	}
	if cfg.TimedReps <= 0 {
		cfg.TimedReps = DefaultTimedReps
	}
	if cfg.Steps <= 0 {
		cfg.Steps = Q8DecodeSteps
	}
	if cfg.GoBin == "" {
		cfg.GoBin = "go"
	}
	if cfg.HardwareLabel == "" {
		cfg.HardwareLabel = fmt.Sprintf("%s/%s (%d cores)", runtime.GOOS, runtime.GOARCH, runtime.NumCPU())
	}

	binDir := filepath.Join(cfg.WorkDir, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		return nil, err
	}

	model := GenerateDeterministicModel(Q8WeightSeed)
	weightsPath := filepath.Join(cfg.WorkDir, "weights.bin")
	wSHA, wBytes, err := WriteWeightsFile(weightsPath, model)
	if err != nil {
		return nil, fmt.Errorf("write weights: %w", err)
	}

	baseSrc, baseName, err := loadCandidateBytes(cfg.BaselineSourcePath, cfg.BaselineSourceCode, "baseline.go")
	if err != nil {
		return nil, fmt.Errorf("load baseline: %w", err)
	}
	if _, err := ValidateCandidateSource(baseSrc); err != nil {
		return nil, fmt.Errorf("validate baseline: %w", err)
	}

	baseBin, baseSHA, _, err := compileCandidate(ctx, cfg.GoBin, binDir, baseSrc)
	if err != nil {
		return nil, fmt.Errorf("compile baseline: %w", err)
	}
	wp, err := startWorker(baseBin, weightsPath)
	if err != nil {
		return nil, fmt.Errorf("start baseline worker: %w", err)
	}

	a := &Arena{
		cfg:          cfg,
		model:        model,
		weightsPath:  weightsPath,
		weightsSHA:   wSHA,
		weightsBytes: wBytes,
		judgeSHA:     JudgeDigest(wSHA),
		binDir:       binDir,
	}

	parity, err := a.checkParity(wp)
	if err != nil || !parity.Passed {
		wp.close()
		if err != nil {
			return nil, fmt.Errorf("baseline parity error: %w", err)
		}
		return nil, fmt.Errorf("baseline failed parity: %s", parity.Reason)
	}

	baseMsTok, baseTokS, _, err := a.benchmarkWorker(wp)
	if err != nil {
		wp.close()
		return nil, fmt.Errorf("benchmark baseline: %w", err)
	}
	a.baselineMsTok = baseMsTok
	a.baselineTokS = baseTokS
	a.peakSpeedupX = 1.0
	a.winnerName = baseName
	a.winnerSourceSHA = baseSHA
	a.active = &workerSnapshot{
		generation:   0,
		name:         baseName,
		sourceSHA256: baseSHA,
		tokS:         baseTokS,
		msPerTok:     baseMsTok,
		speedupX:     1.0,
		worker:       wp,
	}
	a.history = []workerSnapshot{*a.active}
	a.startTime = time.Now()
	a.startedAt = a.startTime.UTC().Format(time.RFC3339Nano)

	if cfg.BackgroundLoad {
		bgCtx, cancel := context.WithCancel(ctx)
		a.bgCancel = cancel
		a.bgDone = make(chan struct{})
		go a.runBackgroundLoad(bgCtx)
	}
	return a, nil
}

func (a *Arena) StartClock() {
	a.reloadMu.Lock()
	a.startTime = time.Now()
	a.startedAt = a.startTime.UTC().Format(time.RFC3339Nano)
	a.reloadMu.Unlock()
}

func (a *Arena) runBackgroundLoad(ctx context.Context) {
	defer close(a.bgDone)
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			req := a.freshEvalRequest(1, 2)
			if _, err := a.Infer(req); err != nil {
				a.droppedReqs.Add(1)
			} else {
				a.servedReqs.Add(1)
			}
		}
	}
}

func (a *Arena) Infer(req EvalRequest) (EvalResponse, error) {
	a.liveMu.RLock()
	snap := a.active
	a.liveMu.RUnlock()
	if snap == nil || snap.worker == nil {
		return EvalResponse{}, errors.New("speedrun: no active worker")
	}
	return snap.worker.eval(req)
}

func (a *Arena) Close() error {
	if !a.closed.CompareAndSwap(false, true) {
		return nil
	}
	if a.bgCancel != nil {
		a.bgCancel()
		<-a.bgDone
	}
	a.liveMu.Lock()
	seen := make(map[*workerProc]bool)
	if a.active != nil && a.active.worker != nil {
		seen[a.active.worker] = true
	}
	for _, s := range a.history {
		if s.worker != nil {
			seen[s.worker] = true
		}
	}
	a.active = nil
	a.history = nil
	a.liveMu.Unlock()
	for w := range seen {
		w.close()
	}
	return nil
}

func cryptoSeed() uint64 {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return uint64(time.Now().UnixNano())
	}
	return binary.LittleEndian.Uint64(b[:])
}

func (a *Arena) freshEvalRequest(steps, probeCount int) EvalRequest {
	seed := cryptoSeed()
	rng := &splitMix64{state: seed}
	startTok := int(rng.next() % uint64(a.model.VocabDim))
	probes := make([]int, probeCount)
	for i := 0; i < probeCount; i++ {
		probes[i] = int(rng.next() % uint64(a.model.VocabDim))
	}
	return EvalRequest{
		Seed:         seed,
		StartToken:   startTok,
		Steps:        steps,
		ProbeIndices: probes,
	}
}

func (a *Arena) checkParity(wp *workerProc) (ParityDetail, error) {
	detail := ParityDetail{
		Checked:   true,
		Nonces:    DefaultParityNonces,
		Tolerance: a.cfg.ParityTol,
	}
	for n := 0; n < DefaultParityNonces; n++ {
		req := a.freshEvalRequest(a.cfg.Steps, DefaultProbeIndices)
		ref := ReferenceForward(a.model, req)
		got, err := wp.eval(req)
		if err != nil {
			detail.Reason = fmt.Sprintf("nonce %d eval failed: %v", n, err)
			return detail, err
		}
		if len(got.TokenIDs) != len(ref.TokenIDs) {
			detail.Reason = fmt.Sprintf("nonce %d token_ids len=%d want=%d", n, len(got.TokenIDs), len(ref.TokenIDs))
			return detail, nil
		}
		if len(got.ProbeLogits) != len(ref.ProbeLogits) {
			detail.Reason = fmt.Sprintf("nonce %d probe_logits len=%d want=%d", n, len(got.ProbeLogits), len(ref.ProbeLogits))
			return detail, nil
		}
		for i := range ref.TokenIDs {
			detail.TokensTotal++
			if got.TokenIDs[i] == ref.TokenIDs[i] {
				detail.TokensMatched++
			}
		}
		for i := range ref.ProbeLogits {
			diff := math.Abs(float64(got.ProbeLogits[i] - ref.ProbeLogits[i]))
			if math.IsNaN(diff) || math.IsInf(diff, 0) {
				detail.MaxAbsDiff = math.Inf(1)
				detail.Reason = fmt.Sprintf("nonce %d probe %d produced NaN/Inf", n, i)
				return detail, nil
			}
			if diff > detail.MaxAbsDiff {
				detail.MaxAbsDiff = diff
			}
		}
	}
	if detail.TokensMatched != detail.TokensTotal {
		detail.Reason = fmt.Sprintf("token mismatch: %d/%d matched", detail.TokensMatched, detail.TokensTotal)
		return detail, nil
	}
	if detail.MaxAbsDiff > a.cfg.ParityTol {
		detail.Reason = fmt.Sprintf("max_abs_diff=%.6g exceeds tolerance=%.6g", detail.MaxAbsDiff, a.cfg.ParityTol)
		return detail, nil
	}
	detail.Passed = true
	return detail, nil
}

func (a *Arena) benchmarkWorker(wp *workerProc) (msPerTok, tokS, evalWallMs float64, err error) {
	t0 := time.Now()
	for i := 0; i < a.cfg.WarmupReps; i++ {
		if _, err := wp.eval(a.freshEvalRequest(a.cfg.Steps, DefaultProbeIndices)); err != nil {
			return 0, 0, elapsedMs(t0), err
		}
	}
	samples := make([]float64, 0, a.cfg.TimedReps)
	for i := 0; i < a.cfg.TimedReps; i++ {
		req := a.freshEvalRequest(a.cfg.Steps, DefaultProbeIndices)
		s0 := time.Now()
		resp, err := wp.eval(req)
		dt := time.Since(s0)
		if err != nil {
			return 0, 0, elapsedMs(t0), err
		}
		if len(resp.TokenIDs) != a.cfg.Steps {
			return 0, 0, elapsedMs(t0), fmt.Errorf("expected %d tokens, got %d", a.cfg.Steps, len(resp.TokenIDs))
		}
		samples = append(samples, float64(dt.Nanoseconds())/1e6/float64(a.cfg.Steps))
	}
	sort.Float64s(samples)
	med := samples[len(samples)/2]
	if med <= 0 {
		med = 1e-6
	}
	return med, 1000.0 / med, elapsedMs(t0), nil
}

func compileCandidate(ctx context.Context, goBin, binDir string, rawSrc []byte) (binPath, srcSHA string, compileMs float64, err error) {
	sum := sha256.Sum256(rawSrc)
	srcSHA = hex.EncodeToString(sum[:])
	short := srcSHA[:12]
	ext := ""
	if runtime.GOOS == "windows" {
		ext = ".exe"
	}
	binPath = filepath.Join(binDir, "cand-"+short+ext)
	if info, statErr := os.Stat(binPath); statErr == nil && info.Size() > 0 {
		return binPath, srcSHA, 0.0, nil
	}

	srcDir := filepath.Join(binDir, "src-"+short)
	if err := os.MkdirAll(srcDir, 0o755); err != nil {
		return "", srcSHA, 0, err
	}
	defer os.RemoveAll(srcDir)

	goMod := []byte("module speedruncand\n\ngo 1.24\n")
	if err := os.WriteFile(filepath.Join(srcDir, "go.mod"), goMod, 0o644); err != nil {
		return "", srcSHA, 0, err
	}
	buildable := PrepareBuildableSource(rawSrc)
	if err := os.WriteFile(filepath.Join(srcDir, "main.go"), buildable, 0o644); err != nil {
		return "", srcSHA, 0, err
	}

	t0 := time.Now()
	cmd := exec.CommandContext(ctx, goBin, "build", "-o", binPath, ".")
	cmd.Dir = srcDir
	cmd.Env = append(os.Environ(), "GOWORK=off")
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		return "", srcSHA, elapsedMs(t0), fmt.Errorf("go build failed: %w: %s", err, strings.TrimSpace(out.String()))
	}
	return binPath, srcSHA, elapsedMs(t0), nil
}

func loadCandidateBytes(path, code, fallbackName string) ([]byte, string, error) {
	if strings.TrimSpace(code) != "" {
		name := fallbackName
		if strings.TrimSpace(path) != "" {
			name = filepath.Base(path)
		}
		return []byte(code), name, nil
	}
	if strings.TrimSpace(path) == "" {
		return nil, "", errors.New("source_path or source_code is required")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	return b, filepath.Base(path), nil
}

func (a *Arena) SubmitReload(ctx context.Context, name, sourcePath, sourceCode string) (AttemptReceipt, error) {
	a.reloadMu.Lock()
	defer a.reloadMu.Unlock()

	src, resolvedName, err := loadCandidateBytes(sourcePath, sourceCode, name)
	if err != nil {
		return AttemptReceipt{}, err
	}
	if name == "" {
		name = resolvedName
	}
	lineCount, valErr := ValidateCandidateSource(src)
	sum := sha256.Sum256(src)
	srcSHA := hex.EncodeToString(sum[:])

	rec := AttemptReceipt{
		Index:         len(a.attempts),
		Name:          name,
		SourcePath:    sourcePath,
		SourceSHA256:  srcSHA,
		SourceLines:   lineCount,
		BaselineMsTok: a.baselineMsTok,
		BaselineTokS:  a.baselineTokS,
		Timestamp:     time.Now().UTC().Format(time.RFC3339Nano),
	}
	if valErr != nil {
		rec.Status = "rejected"
		rec.AutoRolledBack = true
		rec.Generation = a.activeGeneration()
		rec.ElapsedMs = elapsedMs(a.startTime)
		rec.Reason = valErr.Error()
		a.rejectedReloads++
		a.attempts = append(a.attempts, rec)
		return rec, nil
	}

	binPath, _, compileMs, err := compileCandidate(ctx, a.cfg.GoBin, a.binDir, src)
	rec.CompileMs = compileMs
	if err != nil {
		rec.Status = "rejected"
		rec.AutoRolledBack = true
		rec.Generation = a.activeGeneration()
		rec.ElapsedMs = elapsedMs(a.startTime)
		rec.Reason = err.Error()
		a.rejectedReloads++
		a.attempts = append(a.attempts, rec)
		return rec, nil
	}
	return a.evaluateAndMaybeSwapLocked(rec, binPath, srcSHA)
}

func (a *Arena) evaluateAndMaybeSwapLocked(rec AttemptReceipt, binPath, srcSHA string) (AttemptReceipt, error) {
	wp, err := startWorker(binPath, a.weightsPath)
	if err != nil {
		rec.Status = "rejected"
		rec.AutoRolledBack = true
		rec.Generation = a.activeGeneration()
		rec.ElapsedMs = elapsedMs(a.startTime)
		rec.Reason = fmt.Sprintf("start worker: %v", err)
		a.rejectedReloads++
		a.attempts = append(a.attempts, rec)
		return rec, nil
	}

	evalStart := time.Now()
	parity, parityErr := a.checkParity(wp)
	rec.Parity = parity
	if parityErr != nil || !parity.Passed {
		wp.close()
		rec.EvalMs = elapsedMs(evalStart)
		rec.Status = "rejected"
		rec.AutoRolledBack = true
		rec.Generation = a.activeGeneration()
		rec.ElapsedMs = elapsedMs(a.startTime)
		rec.Reason = parity.Reason
		if rec.Reason == "" && parityErr != nil {
			rec.Reason = parityErr.Error()
		}
		a.rejectedReloads++
		a.attempts = append(a.attempts, rec)
		return rec, nil
	}

	msTok, tokS, _, err := a.benchmarkWorker(wp)
	rec.EvalMs = elapsedMs(evalStart)
	if err != nil {
		wp.close()
		rec.Status = "rejected"
		rec.AutoRolledBack = true
		rec.Generation = a.activeGeneration()
		rec.ElapsedMs = elapsedMs(a.startTime)
		rec.Reason = fmt.Sprintf("benchmark: %v", err)
		a.rejectedReloads++
		a.attempts = append(a.attempts, rec)
		return rec, nil
	}

	speedup := tokS / a.baselineTokS
	rec.CandidateMsTok = msTok
	rec.CandidateTokS = tokS
	rec.SpeedupX = speedup

	curBest := a.activeSpeedupX()
	if speedup < curBest*(1.0-a.cfg.RegressionTol) {
		wp.close()
		rec.Status = "rolled_back"
		rec.AutoRolledBack = true
		rec.Generation = a.activeGeneration()
		rec.ElapsedMs = elapsedMs(a.startTime)
		rec.Reason = fmt.Sprintf("regression: %.2fx < incumbent %.2fx (tol=%.1f%%)", speedup, curBest, a.cfg.RegressionTol*100)
		a.rolledReloads++
		a.attempts = append(a.attempts, rec)
		return rec, nil
	}

	swapStart := time.Now()
	newGen := a.activeGeneration() + 1
	newSnap := workerSnapshot{
		generation:   newGen,
		name:         rec.Name,
		sourceSHA256: srcSHA,
		tokS:         tokS,
		msPerTok:     msTok,
		speedupX:     speedup,
		worker:       wp,
	}
	var evicted []*workerProc
	a.liveMu.Lock()
	a.active = &newSnap
	a.history = append(a.history, newSnap)
	for len(a.history) > maxRollbackHistory {
		evicted = append(evicted, a.history[0].worker)
		a.history = a.history[1:]
	}
	a.liveMu.Unlock()
	for _, ew := range evicted {
		ew.close()
	}

	rec.SwapMs = elapsedMs(swapStart)
	rec.Status = "applied"
	rec.Generation = newGen
	rec.ElapsedMs = elapsedMs(a.startTime)
	a.appliedReloads++
	if speedup > a.peakSpeedupX {
		a.peakSpeedupX = speedup
		a.winnerName = rec.Name
		a.winnerSourceSHA = srcSHA
	}
	if !a.targetCrossed && speedup >= a.cfg.TargetX {
		a.targetCrossed = true
		a.timeToTargetMs = rec.ElapsedMs
	}
	a.attempts = append(a.attempts, rec)
	return rec, nil
}

func (a *Arena) SubmitTournament(ctx context.Context, candidates []CandidateInput, concurrency int) ([]AttemptReceipt, AttemptReceipt, error) {
	if len(candidates) == 0 {
		return nil, AttemptReceipt{}, errors.New("speedrun: tournament requires at least one candidate")
	}
	if concurrency <= 0 {
		concurrency = runtime.NumCPU()
		if concurrency > len(candidates) {
			concurrency = len(candidates)
		}
		if concurrency > 4 {
			concurrency = 4
		}
	}

	type compiledCand struct {
		idx       int
		name      string
		srcPath   string
		srcSHA    string
		lines     int
		binPath   string
		compileMs float64
		err       error
	}

	results := make([]compiledCand, len(candidates))
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	for i, c := range candidates {
		wg.Add(1)
		go func(idx int, cand CandidateInput) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			src, name, err := loadCandidateBytes(cand.SourcePath, cand.SourceCode, cand.Name)
			if err != nil {
				results[idx] = compiledCand{idx: idx, name: cand.Name, srcPath: cand.SourcePath, err: err}
				return
			}
			if cand.Name != "" {
				name = cand.Name
			}
			lines, valErr := ValidateCandidateSource(src)
			sum := sha256.Sum256(src)
			sha := hex.EncodeToString(sum[:])
			if valErr != nil {
				results[idx] = compiledCand{idx: idx, name: name, srcPath: cand.SourcePath, srcSHA: sha, lines: lines, err: valErr}
				return
			}
			binPath, _, cms, cerr := compileCandidate(ctx, a.cfg.GoBin, a.binDir, src)
			results[idx] = compiledCand{
				idx:       idx,
				name:      name,
				srcPath:   cand.SourcePath,
				srcSHA:    sha,
				lines:     lines,
				binPath:   binPath,
				compileMs: cms,
				err:       cerr,
			}
		}(i, c)
	}
	wg.Wait()

	a.reloadMu.Lock()
	defer a.reloadMu.Unlock()

	receipts := make([]AttemptReceipt, 0, len(results))
	var best AttemptReceipt
	bestSet := false
	for _, cc := range results {
		rec := AttemptReceipt{
			Index:         len(a.attempts),
			Name:          cc.name,
			SourcePath:    cc.srcPath,
			SourceSHA256:  cc.srcSHA,
			SourceLines:   cc.lines,
			CompileMs:     cc.compileMs,
			BaselineMsTok: a.baselineMsTok,
			BaselineTokS:  a.baselineTokS,
			Timestamp:     time.Now().UTC().Format(time.RFC3339Nano),
		}
		if cc.err != nil {
			rec.Status = "rejected"
			rec.AutoRolledBack = true
			rec.Generation = a.activeGeneration()
			rec.ElapsedMs = elapsedMs(a.startTime)
			rec.Reason = cc.err.Error()
			a.rejectedReloads++
			a.attempts = append(a.attempts, rec)
			receipts = append(receipts, rec)
			continue
		}
		got, err := a.evaluateAndMaybeSwapLocked(rec, cc.binPath, cc.srcSHA)
		if err != nil {
			return receipts, best, err
		}
		receipts = append(receipts, got)
		if got.Status == "applied" && (!bestSet || got.SpeedupX > best.SpeedupX) {
			best = got
			bestSet = true
		}
	}
	return receipts, best, nil
}

func (a *Arena) Rollback(ctx context.Context) (AttemptReceipt, error) {
	if err := ctx.Err(); err != nil {
		return AttemptReceipt{}, err
	}
	a.reloadMu.Lock()
	defer a.reloadMu.Unlock()

	a.liveMu.Lock()
	if len(a.history) < 2 {
		a.liveMu.Unlock()
		return AttemptReceipt{}, errors.New("speedrun: no prior generation to roll back to")
	}
	prev := a.history[len(a.history)-2]
	a.history = a.history[:len(a.history)-1]
	a.active = &prev
	a.liveMu.Unlock()

	rec := AttemptReceipt{
		Index:          len(a.attempts),
		Name:           prev.name,
		SourceSHA256:   prev.sourceSHA256,
		Status:         "rolled_back",
		Generation:     prev.generation,
		ElapsedMs:      elapsedMs(a.startTime),
		BaselineMsTok:  a.baselineMsTok,
		BaselineTokS:   a.baselineTokS,
		CandidateMsTok: prev.msPerTok,
		CandidateTokS:  prev.tokS,
		SpeedupX:       prev.speedupX,
		Reason:         "explicit rollback",
		Timestamp:      time.Now().UTC().Format(time.RFC3339Nano),
	}
	a.rolledReloads++
	a.attempts = append(a.attempts, rec)
	return rec, nil
}

func (a *Arena) activeGeneration() int {
	a.liveMu.RLock()
	defer a.liveMu.RUnlock()
	if a.active == nil {
		return 0
	}
	return a.active.generation
}

func (a *Arena) activeSpeedupX() float64 {
	a.liveMu.RLock()
	defer a.liveMu.RUnlock()
	if a.active == nil {
		return 1.0
	}
	return a.active.speedupX
}

func (a *Arena) Receipt() SpeedrunReceipt {
	a.reloadMu.Lock()
	defer a.reloadMu.Unlock()

	a.liveMu.RLock()
	act := a.active
	a.liveMu.RUnlock()

	bestTokS := a.baselineTokS
	bestMsTok := a.baselineMsTok
	bestX := 1.0
	if act != nil {
		bestTokS = act.tokS
		bestMsTok = act.msPerTok
		bestX = act.speedupX
	}

	totalS := elapsedMs(a.startTime) / 1000.0
	if len(a.attempts) > 0 {
		totalS = a.attempts[len(a.attempts)-1].ElapsedMs / 1000.0
	}
	nominalPct := 100.0 * bestX
	attemptsCopy := append([]AttemptReceipt(nil), a.attempts...)

	r := SpeedrunReceipt{
		Schema:              ReceiptSchema,
		Track:               a.cfg.Track,
		JudgeSHA256:         a.judgeSHA,
		HardwareLabel:       a.cfg.HardwareLabel,
		Label:               a.cfg.Label,
		Technique:           a.cfg.Technique,
		StartedAt:           a.startedAt,
		CompletedAt:         time.Now().UTC().Format(time.RFC3339Nano),
		TargetX:             a.cfg.TargetX,
		BudgetMs:            float64(a.cfg.Budget.Milliseconds()),
		BaselineTokS:        a.baselineTokS,
		BaselineMsPerTok:    a.baselineMsTok,
		BestTokS:            bestTokS,
		BestMsPerTok:        bestMsTok,
		BestSpeedupX:        bestX,
		PeakSpeedupX:        a.peakSpeedupX,
		TimeToTargetMs:      a.timeToTargetMs,
		TargetCrossed:       a.targetCrossed,
		WeightBytes:         a.weightsBytes,
		WeightReuploadBytes: 0,
		DroppedRequests:     a.droppedReqs.Load(),
		TotalReloads:        len(attemptsCopy),
		AppliedReloads:      a.appliedReloads,
		RejectedReloads:     a.rejectedReloads,
		RolledBackReloads:   a.rolledReloads,
		WinnerName:          a.winnerName,
		WinnerSourceSHA256:  a.winnerSourceSHA,
		Anchors: Anchors3{
			ObservedTokS:        bestTokS,
			BaselineTokS:        a.baselineTokS,
			PhysicsCeilingBasis: "N/A (CPU scalar/tiled Go track; memory-bandwidth roofline not profiled)",
			NominalRefTokS:      a.baselineTokS,
			NominalRefLabel:     "starter candidate.go (Record #0)",
			NominalPct:          nominalPct,
			PerfRegime:          ClassifyPerfRegime(0, nominalPct),
			EvidenceClass:       "SW-VERIFIED",
		},
		ColdRestart: ComputeColdRestartRef(totalS, len(attemptsCopy), DefaultColdRestartS),
		Attempts:    attemptsCopy,
	}
	r.Medals = ComputeMedals(r)
	SignReceipt(&r)
	return r
}

func (a *Arena) NewHTTPHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		writeSpeedrunJSON(w, http.StatusOK, map[string]any{
			"ok":         true,
			"track":      a.cfg.Track,
			"generation": a.activeGeneration(),
		})
	})
	mux.HandleFunc("/v1/speedrun/status", func(w http.ResponseWriter, r *http.Request) {
		rec := a.Receipt()
		writeSpeedrunJSON(w, http.StatusOK, map[string]any{
			"track":             rec.Track,
			"generation":        a.activeGeneration(),
			"baseline_tok_s":    rec.BaselineTokS,
			"best_tok_s":        rec.BestTokS,
			"best_speedup_x":    rec.BestSpeedupX,
			"peak_speedup_x":    rec.PeakSpeedupX,
			"target_x":          rec.TargetX,
			"target_crossed":    rec.TargetCrossed,
			"time_to_target_ms": rec.TimeToTargetMs,
			"dropped_requests":  rec.DroppedRequests,
			"weight_reupload_b": rec.WeightReuploadBytes,
			"total_reloads":     rec.TotalReloads,
			"medals":            rec.Medals,
		})
	})
	mux.HandleFunc("/v1/speedrun/receipt", func(w http.ResponseWriter, r *http.Request) {
		writeSpeedrunJSON(w, http.StatusOK, a.Receipt())
	})
	mux.HandleFunc("/v1/speedrun/reload", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req CandidateInput
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeSpeedrunJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		rec, err := a.SubmitReload(r.Context(), req.Name, req.SourcePath, req.SourceCode)
		if err != nil {
			writeSpeedrunJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		writeSpeedrunJSON(w, http.StatusOK, rec)
	})
	mux.HandleFunc("/v1/speedrun/tournament", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req struct {
			Candidates  []CandidateInput `json:"candidates"`
			Concurrency int              `json:"concurrency"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeSpeedrunJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		results, winner, err := a.SubmitTournament(r.Context(), req.Candidates, req.Concurrency)
		if err != nil {
			writeSpeedrunJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		writeSpeedrunJSON(w, http.StatusOK, map[string]any{"results": results, "winner": winner})
	})
	mux.HandleFunc("/v1/speedrun/rollback", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		rec, err := a.Rollback(r.Context())
		if err != nil {
			writeSpeedrunJSON(w, http.StatusConflict, map[string]string{"error": err.Error()})
			return
		}
		writeSpeedrunJSON(w, http.StatusOK, rec)
	})
	mux.HandleFunc("/v1/speedrun/infer", func(w http.ResponseWriter, r *http.Request) {
		var req EvalRequest
		if r.Method == http.MethodPost {
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				writeSpeedrunJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
				return
			}
		} else {
			req = a.freshEvalRequest(a.cfg.Steps, DefaultProbeIndices)
		}
		resp, err := a.Infer(req)
		if err != nil {
			writeSpeedrunJSON(w, http.StatusServiceUnavailable, map[string]string{"error": err.Error()})
			return
		}
		writeSpeedrunJSON(w, http.StatusOK, resp)
	})
	return mux
}

func writeSpeedrunJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func elapsedMs(start time.Time) float64 {
	return float64(time.Since(start).Nanoseconds()) / 1e6
}
