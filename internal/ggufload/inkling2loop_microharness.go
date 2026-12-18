package ggufload

import (
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math"
	"runtime"
	"sort"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	Inkling2MicroHarnessABBASchema = "inkling2-microharness-abba/1"
	Inkling2OracleCeilingSchema    = "inkling2-oracle-ceiling/1"
)

type Inkling2MicroHarnessConfig struct {
	Prompt             []int
	DecodeTokens       int
	Rounds             int
	WarmupTrials       int
	SpecDepth          int
	AllowOracleProfile bool
}

func (c Inkling2MicroHarnessConfig) normalized() Inkling2MicroHarnessConfig {
	if c.DecodeTokens <= 0 {
		c.DecodeTokens = 64
	}
	if c.Rounds <= 0 {
		c.Rounds = 3
	}
	if c.WarmupTrials < 0 {
		c.WarmupTrials = 0
	}
	if c.SpecDepth <= 0 {
		c.SpecDepth = 4
	}
	return c
}

type Inkling2TrialSample struct {
	Tokens        []int
	Duration      time.Duration
	GraphCaptured bool
}

type Inkling2TrialReceipt struct {
	Arm           string                 `json:"arm"`
	OrderIndex    int                    `json:"order_index"`
	OracleMode    Inkling2OracleZeroMode `json:"oracle_mode"`
	DecodeTokens  int                    `json:"decode_tokens"`
	DurationMS    float64                `json:"duration_ms"`
	MSPerTok      float64                `json:"ms_per_tok"`
	TokPerSec     float64                `json:"tok_per_sec"`
	FNV64         string                 `json:"fnv64"`
	GraphCaptured bool                   `json:"graph_captured"`
}

type Inkling2ArmStats struct {
	Arm             string                 `json:"arm"`
	OracleMode      Inkling2OracleZeroMode `json:"oracle_mode"`
	Trials          int                    `json:"trials"`
	MedianMSPerTok  float64                `json:"median_ms_per_tok"`
	P95MSPerTok     float64                `json:"p95_ms_per_tok"`
	MedianTokPerSec float64                `json:"median_tok_per_sec"`
	FNV64           string                 `json:"fnv64"`
	FNV64Stable     bool                   `json:"fnv64_stable"`
	DeltaMSPerTok   float64                `json:"delta_ms_per_tok"`
	DeltaPct        float64                `json:"delta_pct"`
	SpeedupRatio    float64                `json:"speedup_ratio"`
}

type Inkling2ABBAReceipt struct {
	Schema       string                 `json:"schema"`
	PromptTokens int                    `json:"prompt_tokens"`
	DecodeTokens int                    `json:"decode_tokens"`
	Rounds       int                    `json:"rounds"`
	Schedule     []string               `json:"schedule"`
	GGUFReloads  int                    `json:"gguf_reloads"`
	TotalWallMS  float64                `json:"total_wall_ms"`
	Baseline     Inkling2ArmStats       `json:"baseline"`
	Candidate    Inkling2ArmStats       `json:"candidate"`
	Trials       []Inkling2TrialReceipt `json:"trials"`
}

type Inkling2OracleCeilingEntry struct {
	Rank            int                    `json:"rank"`
	Mode            Inkling2OracleZeroMode `json:"mode"`
	MedianMSPerTok  float64                `json:"median_ms_per_tok"`
	P95MSPerTok     float64                `json:"p95_ms_per_tok"`
	TokPerSec       float64                `json:"tok_per_sec"`
	FNV64           string                 `json:"fnv64"`
	SavingsMSPerTok float64                `json:"savings_ms_per_tok"`
	SavingsPct      float64                `json:"savings_pct"`
	CeilingSpeedup  float64                `json:"ceiling_speedup"`
}

type Inkling2OracleCeilingReport struct {
	Schema       string                       `json:"schema"`
	PromptTokens int                          `json:"prompt_tokens"`
	DecodeTokens int                          `json:"decode_tokens"`
	Rounds       int                          `json:"rounds"`
	GGUFReloads  int                          `json:"gguf_reloads"`
	TotalWallMS  float64                      `json:"total_wall_ms"`
	Baseline     Inkling2ArmStats             `json:"baseline"`
	Ceilings     []Inkling2OracleCeilingEntry `json:"ceilings"`
}

type Inkling2MicroHarnessTrialRunner func(mode Inkling2OracleZeroMode, decodeTokens int) (Inkling2TrialSample, error)

type Inkling2MicroHarness struct {
	cfg        Inkling2MicroHarnessConfig
	s          *inkling2Resident
	ck         *Inkling2ResidentPrefixCheckpoint
	firstToken int
	activeMode Inkling2OracleZeroMode
	runner     Inkling2MicroHarnessTrialRunner
	ownsSess   bool
	closed     bool
}

func NewInkling2MicroHarness(m *Inkling2LoopModel, be compute.Backend, cfg Inkling2MicroHarnessConfig) (*Inkling2MicroHarness, error) {
	cfg = cfg.normalized()
	if len(cfg.Prompt) == 0 {
		return nil, fmt.Errorf("inkling2 microharness: empty prompt")
	}
	s, err := newInkling2Resident(m, be)
	if err != nil {
		return nil, err
	}
	h, err := newInkling2MicroHarnessFromResident(s, cfg, true)
	if err != nil {
		s.close()
		return nil, err
	}
	return h, nil
}

func newInkling2MicroHarnessFromResident(s *inkling2Resident, cfg Inkling2MicroHarnessConfig, ownsSess bool) (*Inkling2MicroHarness, error) {
	cfg = cfg.normalized()
	if s == nil {
		return nil, fmt.Errorf("inkling2 microharness: nil resident session")
	}
	if len(cfg.Prompt) == 0 {
		return nil, fmt.Errorf("inkling2 microharness: empty prompt")
	}
	rs := &inkling2ResidentSession{s: s}
	firstTok, err := rs.Prefill(context.Background(), cfg.Prompt)
	if err != nil {
		return nil, fmt.Errorf("inkling2 microharness: prefill: %w", err)
	}
	ck, err := s.capturePrefixCheckpoint(cfg.Prompt, "microharness")
	if err != nil {
		return nil, fmt.Errorf("inkling2 microharness: capture checkpoint: %w", err)
	}
	h := &Inkling2MicroHarness{
		cfg:        cfg,
		s:          s,
		ck:         ck,
		firstToken: firstTok,
		activeMode: Inkling2OracleZeroNone,
		ownsSess:   ownsSess,
	}
	h.runner = h.runResidentTrial
	return h, nil
}

func NewInkling2MicroHarnessWithRunner(cfg Inkling2MicroHarnessConfig, runner Inkling2MicroHarnessTrialRunner) (*Inkling2MicroHarness, error) {
	cfg = cfg.normalized()
	if runner == nil {
		return nil, fmt.Errorf("inkling2 microharness: nil runner")
	}
	return &Inkling2MicroHarness{
		cfg:    cfg,
		runner: runner,
	}, nil
}

func (h *Inkling2MicroHarness) Close() error {
	if h == nil || h.closed {
		return nil
	}
	h.closed = true
	if h.s != nil {
		_, _ = setInkling2OracleZeroMode(h.s, Inkling2OracleZeroNone, true)
		if h.ownsSess {
			h.s.close()
		}
	}
	return nil
}

func (h *Inkling2MicroHarness) runResidentTrial(mode Inkling2OracleZeroMode, decodeTokens int) (Inkling2TrialSample, error) {
	if mode != Inkling2OracleZeroNone && !h.cfg.AllowOracleProfile {
		return Inkling2TrialSample{}, fmt.Errorf("%w: requested %q", ErrInkling2OracleProfileDenied, mode.String())
	}
	if err := h.s.restorePrefixCheckpoint(h.ck); err != nil {
		return Inkling2TrialSample{}, fmt.Errorf("inkling2 microharness: restore checkpoint: %w", err)
	}
	modeChanged := mode != h.activeMode
	cleanup, err := setInkling2OracleZeroMode(h.s, mode, h.cfg.AllowOracleProfile)
	if err != nil {
		return Inkling2TrialSample{}, err
	}
	defer cleanup()
	if modeChanged {
		h.s.dropCaptures()
		h.activeMode = mode
	}
	if h.s.graph && !h.s.graphReady {
		if _, err := h.s.step(h.firstToken); err != nil {
			return Inkling2TrialSample{}, fmt.Errorf("inkling2 microharness: graph warmup step: %w", err)
		}
		if err := h.s.restorePrefixCheckpoint(h.ck); err != nil {
			return Inkling2TrialSample{}, fmt.Errorf("inkling2 microharness: post-warmup restore: %w", err)
		}
	}

	steps := decodeTokens
	if mode == Inkling2OracleZeroAccept {
		perVerify := h.cfg.SpecDepth + 1
		steps = (decodeTokens + perVerify - 1) / perVerify
		if steps < 1 {
			steps = 1
		}
	}

	out := make([]int, 0, decodeTokens)
	tok := h.firstToken
	start := time.Now()
	for i := 0; i < steps; i++ {
		next, err := h.s.step(tok)
		if err != nil {
			return Inkling2TrialSample{}, fmt.Errorf("inkling2 microharness: step %d (%s): %w", i, mode, err)
		}
		out = append(out, next)
		tok = next
	}
	dur := time.Since(start)
	if mode == Inkling2OracleZeroAccept {
		for len(out) < decodeTokens {
			out = append(out, tok)
		}
		out = out[:decodeTokens]
	}
	return Inkling2TrialSample{
		Tokens:        out,
		Duration:      dur,
		GraphCaptured: h.s.graphReady,
	}, nil
}

func Inkling2ABBASchedule(rounds int) []string {
	if rounds <= 0 {
		rounds = 1
	}
	sched := make([]string, 0, rounds*4)
	for r := 0; r < rounds; r++ {
		sched = append(sched, "A", "B", "B", "A")
	}
	return sched
}

func (h *Inkling2MicroHarness) RunABBA(baselineMode, candidateMode Inkling2OracleZeroMode) (*Inkling2ABBAReceipt, error) {
	if h == nil || h.closed {
		return nil, fmt.Errorf("inkling2 microharness: harness is closed")
	}
	if (baselineMode != Inkling2OracleZeroNone || candidateMode != Inkling2OracleZeroNone) && !h.cfg.AllowOracleProfile {
		return nil, fmt.Errorf("%w: A=%s B=%s", ErrInkling2OracleProfileDenied, baselineMode, candidateMode)
	}
	if h.s != nil {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
	}

	wallStart := time.Now()
	for w := 0; w < h.cfg.WarmupTrials; w++ {
		if _, err := h.runner(baselineMode, h.cfg.DecodeTokens); err != nil {
			return nil, fmt.Errorf("inkling2 microharness: warmup A: %w", err)
		}
		if candidateMode != baselineMode {
			if _, err := h.runner(candidateMode, h.cfg.DecodeTokens); err != nil {
				return nil, fmt.Errorf("inkling2 microharness: warmup B: %w", err)
			}
		}
	}

	sched := Inkling2ABBASchedule(h.cfg.Rounds)
	trials := make([]Inkling2TrialReceipt, 0, len(sched))
	var trialsA, trialsB []Inkling2TrialReceipt

	for idx, arm := range sched {
		mode := baselineMode
		if arm == "B" {
			mode = candidateMode
		}
		sample, err := h.runner(mode, h.cfg.DecodeTokens)
		if err != nil {
			return nil, err
		}
		nTok := len(sample.Tokens)
		if nTok <= 0 {
			nTok = h.cfg.DecodeTokens
		}
		durMS := float64(sample.Duration.Nanoseconds()) / 1e6
		msPerTok := durMS / float64(nTok)
		tokPerSec := 0.0
		if durMS > 0 {
			tokPerSec = float64(nTok) / (durMS / 1000.0)
		}
		tr := Inkling2TrialReceipt{
			Arm:           arm,
			OrderIndex:    idx,
			OracleMode:    mode,
			DecodeTokens:  nTok,
			DurationMS:    durMS,
			MSPerTok:      msPerTok,
			TokPerSec:     tokPerSec,
			FNV64:         fmt.Sprintf("%016x", inkling2TokensFNV64(sample.Tokens)),
			GraphCaptured: sample.GraphCaptured,
		}
		trials = append(trials, tr)
		if arm == "A" {
			trialsA = append(trialsA, tr)
		} else {
			trialsB = append(trialsB, tr)
		}
	}

	baseStats := summarizeInkling2Arm("A", baselineMode, trialsA, nil)
	candStats := summarizeInkling2Arm("B", candidateMode, trialsB, &baseStats)

	return &Inkling2ABBAReceipt{
		Schema:       Inkling2MicroHarnessABBASchema,
		PromptTokens: len(h.cfg.Prompt),
		DecodeTokens: h.cfg.DecodeTokens,
		Rounds:       h.cfg.Rounds,
		Schedule:     sched,
		GGUFReloads:  0,
		TotalWallMS:  float64(time.Since(wallStart).Nanoseconds()) / 1e6,
		Baseline:     baseStats,
		Candidate:    candStats,
		Trials:       trials,
	}, nil
}

func (h *Inkling2MicroHarness) RunOracleCeilingSweep(modes []Inkling2OracleZeroMode) (*Inkling2OracleCeilingReport, error) {
	if h == nil || h.closed {
		return nil, fmt.Errorf("inkling2 microharness: harness is closed")
	}
	if !h.cfg.AllowOracleProfile {
		return nil, ErrInkling2OracleProfileDenied
	}
	if len(modes) == 0 {
		modes = Inkling2OracleZeroAllModes()
	}

	wallStart := time.Now()
	var baseAgg []Inkling2TrialReceipt
	entries := make([]Inkling2OracleCeilingEntry, 0, len(modes))

	for _, mode := range modes {
		if mode == Inkling2OracleZeroNone {
			continue
		}
		rec, err := h.RunABBA(Inkling2OracleZeroNone, mode)
		if err != nil {
			return nil, err
		}
		for _, tr := range rec.Trials {
			if tr.Arm == "A" {
				baseAgg = append(baseAgg, tr)
			}
		}
		savingsMS := rec.Baseline.MedianMSPerTok - rec.Candidate.MedianMSPerTok
		savingsPct := 0.0
		if rec.Baseline.MedianMSPerTok > 0 {
			savingsPct = (savingsMS / rec.Baseline.MedianMSPerTok) * 100.0
		}
		speedup := 1.0
		if rec.Candidate.MedianMSPerTok > 0 && rec.Baseline.MedianMSPerTok > 0 {
			speedup = rec.Baseline.MedianMSPerTok / rec.Candidate.MedianMSPerTok
		}
		entries = append(entries, Inkling2OracleCeilingEntry{
			Mode:            mode,
			MedianMSPerTok:  rec.Candidate.MedianMSPerTok,
			P95MSPerTok:     rec.Candidate.P95MSPerTok,
			TokPerSec:       rec.Candidate.MedianTokPerSec,
			FNV64:           rec.Candidate.FNV64,
			SavingsMSPerTok: savingsMS,
			SavingsPct:      savingsPct,
			CeilingSpeedup:  speedup,
		})
	}

	sort.Slice(entries, func(i, j int) bool {
		if entries[i].SavingsMSPerTok != entries[j].SavingsMSPerTok {
			return entries[i].SavingsMSPerTok > entries[j].SavingsMSPerTok
		}
		return entries[i].Mode.String() < entries[j].Mode.String()
	})
	for i := range entries {
		entries[i].Rank = i + 1
	}

	baseStats := summarizeInkling2Arm("baseline", Inkling2OracleZeroNone, baseAgg, nil)
	return &Inkling2OracleCeilingReport{
		Schema:       Inkling2OracleCeilingSchema,
		PromptTokens: len(h.cfg.Prompt),
		DecodeTokens: h.cfg.DecodeTokens,
		Rounds:       h.cfg.Rounds,
		GGUFReloads:  0,
		TotalWallMS:  float64(time.Since(wallStart).Nanoseconds()) / 1e6,
		Baseline:     baseStats,
		Ceilings:     entries,
	}, nil
}

func (r *Inkling2ABBAReceipt) MarshalJSONString() (string, error) {
	b, err := json.Marshal(r)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *Inkling2OracleCeilingReport) MarshalJSONString() (string, error) {
	b, err := json.Marshal(r)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *Inkling2OracleCeilingReport) FormatCeilingTable() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "baseline(none): median=%.4f ms/tok p95=%.4f ms/tok tok/s=%.2f fnv64=%s gguf_reloads=%d\n",
		r.Baseline.MedianMSPerTok, r.Baseline.P95MSPerTok, r.Baseline.MedianTokPerSec, r.Baseline.FNV64, r.GGUFReloads)
	fmt.Fprintf(&sb, "rank | mode   | median_ms/tok | p95_ms/tok | tok/s   | savings_ms/tok | savings_pct | speedup\n")
	for _, e := range r.Ceilings {
		fmt.Fprintf(&sb, "%4d | %-6s | %13.4f | %10.4f | %7.2f | %14.4f | %10.2f%% | %6.3fx\n",
			e.Rank, e.Mode.String(), e.MedianMSPerTok, e.P95MSPerTok, e.TokPerSec, e.SavingsMSPerTok, e.SavingsPct, e.CeilingSpeedup)
	}
	return sb.String()
}

func summarizeInkling2Arm(arm string, mode Inkling2OracleZeroMode, trials []Inkling2TrialReceipt, baseline *Inkling2ArmStats) Inkling2ArmStats {
	st := Inkling2ArmStats{
		Arm:          arm,
		OracleMode:   mode,
		Trials:       len(trials),
		FNV64Stable:  true,
		SpeedupRatio: 1.0,
	}
	if len(trials) == 0 {
		return st
	}
	vals := make([]float64, len(trials))
	for i, tr := range trials {
		vals[i] = tr.MSPerTok
		if i == 0 {
			st.FNV64 = tr.FNV64
		} else if tr.FNV64 != st.FNV64 {
			st.FNV64Stable = false
		}
	}
	st.MedianMSPerTok = inkling2Percentile(vals, 0.50)
	st.P95MSPerTok = inkling2Percentile(vals, 0.95)
	if st.MedianMSPerTok > 0 {
		st.MedianTokPerSec = 1000.0 / st.MedianMSPerTok
	}
	if baseline != nil && baseline.MedianMSPerTok > 0 {
		st.DeltaMSPerTok = st.MedianMSPerTok - baseline.MedianMSPerTok
		st.DeltaPct = ((baseline.MedianMSPerTok - st.MedianMSPerTok) / baseline.MedianMSPerTok) * 100.0
		if st.MedianMSPerTok > 0 {
			st.SpeedupRatio = baseline.MedianMSPerTok / st.MedianMSPerTok
		}
	}
	return st
}

func inkling2Percentile(samples []float64, q float64) float64 {
	if len(samples) == 0 {
		return 0
	}
	cp := append([]float64(nil), samples...)
	sort.Float64s(cp)
	if len(cp) == 1 || q <= 0 {
		return cp[0]
	}
	if q >= 1 {
		return cp[len(cp)-1]
	}
	pos := q * float64(len(cp)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return cp[lo]
	}
	frac := pos - float64(lo)
	return cp[lo]*(1-frac) + cp[hi]*frac
}

func inkling2TokensFNV64(tokens []int) uint64 {
	h := fnv.New64a()
	for _, id := range tokens {
		_, _ = fmt.Fprintf(h, "%d,", id)
	}
	return h.Sum64()
}
