// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	V41SpecEnvVar          = "TRANTOR_V41_SPEC"
	V41SpecDepthEnvVar     = "TRANTOR_V41_SPEC_DEPTH"
	V41SpecMaxVerifyTokens = 16
)

var (
	ErrV41SpecNilTarget      = errors.New("model: v41 speculative target is nil")
	ErrV41SpecInvalidCommit  = errors.New("model: v41 speculative commit keep out of range")
	ErrV41SpecShortLogits    = errors.New("model: v41 speculative verify returned short logits")
	ErrV41SpecNonFiniteLogit = errors.New("model: v41 speculative verify encountered non-finite logits")
)

func V41SpecEnabled() bool {
	v := strings.TrimSpace(os.Getenv(V41SpecEnvVar))
	if v == "" {
		return true
	}
	return v != "0" && !strings.EqualFold(v, "false") && !strings.EqualFold(v, "off")
}

func V41SpecDepth() int {
	v := strings.TrimSpace(os.Getenv(V41SpecDepthEnvVar))
	if v == "" {
		return 4
	}
	n, err := strconv.Atoi(v)
	if err != nil || n <= 0 {
		return 4
	}
	if n >= V41SpecMaxVerifyTokens {
		return V41SpecMaxVerifyTokens - 1
	}
	return n
}

var _ V41CUDAVerifyBackend = (*compute.CUDAV41Engine)(nil)

func HasV41MTPWeights(m *Model) bool {
	if m == nil {
		return false
	}
	for name := range m.manifest {
		if strings.HasPrefix(name, "mtp.") || strings.Contains(name, ".mtp.") || strings.Contains(name, "nextn") {
			return true
		}
	}
	return false
}

type V41SpecDrafter interface {
	Name() string
	Draft(history []int, k int) []int
	Observe(fed []int, keep int) error
}

type V41SpecTarget interface {
	Step(tok int) ([]float32, error)
	Verify(tokens []int) ([][]float32, error)
	CommitVerify(total, keep int) error
	KVLen() int
}

type V41CUDAVerifyBackend interface {
	PrefillSlot(slot int, tokenIDs []int32, startPos int, wantLogits bool) ([]float32, error)
	VerifySlot(slot int, tokenIDs []int32, startPos int) ([]float32, error)
	RewindSlot(slot int, newPos int) error
	VocabSize() int
}

type V41CUDASpecTarget struct {
	backend    V41CUDAVerifyBackend
	slot       int
	pos        int
	tokens     []int
	pending    int
	syncTokens func(tokens []int)
}

func NewV41CUDASpecTarget(backend V41CUDAVerifyBackend, slot int, startPos int, initialTokens []int, syncTokens func(tokens []int)) *V41CUDASpecTarget {
	toks := make([]int, len(initialTokens), len(initialTokens)+256)
	copy(toks, initialTokens)
	return &V41CUDASpecTarget{
		backend:    backend,
		slot:       slot,
		pos:        startPos,
		tokens:     toks,
		syncTokens: syncTokens,
	}
}

func (t *V41CUDASpecTarget) KVLen() int {
	if t == nil {
		return 0
	}
	return t.pos
}

func (t *V41CUDASpecTarget) Tokens() []int {
	if t == nil {
		return nil
	}
	out := make([]int, len(t.tokens))
	copy(out, t.tokens)
	return out
}

func (t *V41CUDASpecTarget) Step(tok int) ([]float32, error) {
	if t == nil || t.backend == nil {
		return nil, ErrV41SpecNilTarget
	}
	t.tokens = append(t.tokens, tok)
	if t.syncTokens != nil {
		t.syncTokens(t.tokens)
	}
	logits, err := t.backend.PrefillSlot(t.slot, []int32{int32(tok)}, t.pos, true)
	if err != nil {
		t.tokens = t.tokens[:len(t.tokens)-1]
		if t.syncTokens != nil {
			t.syncTokens(t.tokens)
		}
		return nil, err
	}
	t.pos++
	return logits, nil
}

func (t *V41CUDASpecTarget) Verify(tokens []int) ([][]float32, error) {
	if t == nil || t.backend == nil {
		return nil, ErrV41SpecNilTarget
	}
	n := len(tokens)
	if n == 0 {
		return nil, nil
	}
	vocab := t.backend.VocabSize()
	if vocab <= 0 {
		return nil, fmt.Errorf("model: v41 spec invalid vocab size %d", vocab)
	}
	ids := make([]int32, n)
	for i, id := range tokens {
		ids[i] = int32(id)
	}
	baseLen := len(t.tokens)
	t.tokens = append(t.tokens, tokens...)
	if t.syncTokens != nil {
		t.syncTokens(t.tokens)
	}
	flat, err := t.backend.VerifySlot(t.slot, ids, t.pos)
	if err != nil {
		t.tokens = t.tokens[:baseLen]
		if t.syncTokens != nil {
			t.syncTokens(t.tokens)
		}
		return nil, err
	}
	if len(flat) < n*vocab {
		t.tokens = t.tokens[:baseLen]
		if t.syncTokens != nil {
			t.syncTokens(t.tokens)
		}
		return nil, fmt.Errorf("%w: got %d floats for %d*%d", ErrV41SpecShortLogits, len(flat), n, vocab)
	}
	t.pending = n
	rows := make([][]float32, n)
	for i := 0; i < n; i++ {
		lo := i * vocab
		rows[i] = flat[lo : lo+vocab]
	}
	return rows, nil
}

func (t *V41CUDASpecTarget) CommitVerify(total, keep int) error {
	if t == nil || t.backend == nil {
		return ErrV41SpecNilTarget
	}
	if total <= 0 || keep < 1 || keep > total || total != t.pending {
		return fmt.Errorf("%w: total=%d keep=%d pending=%d", ErrV41SpecInvalidCommit, total, keep, t.pending)
	}
	t.pending = 0
	t.pos += keep
	reject := total - keep
	if reject > 0 {
		t.tokens = t.tokens[:len(t.tokens)-reject]
		if t.syncTokens != nil {
			t.syncTokens(t.tokens)
		}
		if err := t.backend.RewindSlot(t.slot, t.pos); err != nil {
			return err
		}
	}
	return nil
}

type V41PromptLookupConfig struct {
	MinMatch int
	MaxMatch int
	MaxDraft int
}

func DefaultV41PromptLookupConfig() V41PromptLookupConfig {
	return V41PromptLookupConfig{
		MinMatch: 3,
		MaxMatch: 64,
		MaxDraft: 6,
	}
}

type V41PromptLookupDrafter struct {
	cfg     V41PromptLookupConfig
	ctx     []int
	promptN int
}

func NewV41PromptLookupDrafter(prompt []int, cfg V41PromptLookupConfig) *V41PromptLookupDrafter {
	if cfg.MinMatch <= 0 {
		cfg.MinMatch = 3
	}
	if cfg.MaxMatch < cfg.MinMatch {
		cfg.MaxMatch = max(64, cfg.MinMatch)
	}
	if cfg.MaxDraft <= 0 {
		cfg.MaxDraft = 6
	}
	buf := make([]int, len(prompt), len(prompt)+256)
	copy(buf, prompt)
	return &V41PromptLookupDrafter{
		cfg:     cfg,
		ctx:     buf,
		promptN: len(prompt),
	}
}

func (d *V41PromptLookupDrafter) Name() string { return "v41_prompt_lookup" }

func (d *V41PromptLookupDrafter) syncHistory(history []int) {
	seen := len(d.ctx) - d.promptN
	if len(history) < seen || (seen > 0 && d.ctx[len(d.ctx)-1] != history[seen-1]) {
		d.ctx = d.ctx[:d.promptN]
		seen = 0
	}
	d.ctx = append(d.ctx, history[seen:]...)
}

func (d *V41PromptLookupDrafter) Draft(history []int, k int) []int {
	if d == nil || k <= 0 {
		return nil
	}
	d.syncHistory(history)
	if k > d.cfg.MaxDraft {
		k = d.cfg.MaxDraft
	}
	c := d.ctx
	if len(c) < d.cfg.MinMatch+1 {
		return nil
	}
	last := len(c) - 1
	bestLen, bestAt := 0, -1
	for i := last - 1; i >= 0; i-- {
		n := 0
		for n < d.cfg.MaxMatch && i-n >= 0 && c[i-n] == c[last-n] {
			n++
		}
		if n > bestLen {
			bestLen, bestAt = n, i
			if n == d.cfg.MaxMatch {
				break
			}
		}
	}
	if bestLen < d.cfg.MinMatch {
		return nil
	}
	avail := len(c) - (bestAt + 1)
	if avail <= 0 {
		return nil
	}
	if k > avail {
		k = avail
	}
	out := make([]int, k)
	copy(out, c[bestAt+1:bestAt+1+k])
	return out
}

func (d *V41PromptLookupDrafter) Observe(fed []int, keep int) error {
	return nil
}

type V41MTPDrafterAdapter struct {
	name     string
	propose  func(history []int, k int) ([]int, error)
	observe  func(fed []int, keep int) error
	fallback V41SpecDrafter
}

func NewV41MTPDrafterAdapter(name string, propose func(history []int, k int) ([]int, error), observe func(fed []int, keep int) error, fallback V41SpecDrafter) *V41MTPDrafterAdapter {
	if name == "" {
		name = "v41_mtp"
	}
	return &V41MTPDrafterAdapter{
		name:     name,
		propose:  propose,
		observe:  observe,
		fallback: fallback,
	}
}

func (a *V41MTPDrafterAdapter) Name() string {
	if a == nil {
		return "v41_mtp"
	}
	return a.name
}

func (a *V41MTPDrafterAdapter) Draft(history []int, k int) []int {
	if a == nil || k <= 0 {
		return nil
	}
	if a.propose != nil {
		if toks, err := a.propose(history, k); err == nil && len(toks) > 0 {
			if len(toks) > k {
				toks = toks[:k]
			}
			return toks
		}
	}
	if a.fallback != nil {
		return a.fallback.Draft(history, k)
	}
	return nil
}

func (a *V41MTPDrafterAdapter) Observe(fed []int, keep int) error {
	if a == nil {
		return nil
	}
	if a.observe != nil {
		if err := a.observe(fed, keep); err != nil {
			return err
		}
	}
	if a.fallback != nil {
		return a.fallback.Observe(fed, keep)
	}
	return nil
}

type V41SpecGovernorConfig struct {
	MaxDepth             int
	ColdStartDepth       int
	AlphaEMA             float64
	HysteresisSteps      int
	ProbeInterval        int
	SpeedupThresholdHigh float64
	SpeedupThresholdLow  float64
	TargetOnlyThreshold  float64
	MinAcceptanceRate    float64
}

func DefaultV41SpecGovernorConfig() V41SpecGovernorConfig {
	return V41SpecGovernorConfig{
		MaxDepth:             6,
		ColdStartDepth:       4,
		AlphaEMA:             0.20,
		HysteresisSteps:      3,
		ProbeInterval:        10,
		SpeedupThresholdHigh: 1.15,
		SpeedupThresholdLow:  1.02,
		TargetOnlyThreshold:  1.00,
		MinAcceptanceRate:    0.25,
	}
}

func (cfg V41SpecGovernorConfig) Validate() error {
	for _, f := range []struct {
		name string
		val  float64
	}{
		{"alpha_ema", cfg.AlphaEMA},
		{"speedup_threshold_high", cfg.SpeedupThresholdHigh},
		{"speedup_threshold_low", cfg.SpeedupThresholdLow},
		{"target_only_threshold", cfg.TargetOnlyThreshold},
		{"min_acceptance_rate", cfg.MinAcceptanceRate},
	} {
		if math.IsNaN(f.val) || math.IsInf(f.val, 0) {
			return fmt.Errorf("model: v41 spec %s must be finite", f.name)
		}
	}
	if cfg.MaxDepth < 1 || cfg.MaxDepth >= V41SpecMaxVerifyTokens {
		return fmt.Errorf("model: v41 spec max_depth %d outside [1, %d]", cfg.MaxDepth, V41SpecMaxVerifyTokens-1)
	}
	if cfg.ColdStartDepth < 0 || cfg.ColdStartDepth > cfg.MaxDepth {
		return fmt.Errorf("model: v41 spec cold_start_depth %d outside [0, %d]", cfg.ColdStartDepth, cfg.MaxDepth)
	}
	if cfg.AlphaEMA <= 0 || cfg.AlphaEMA > 1 {
		return fmt.Errorf("model: v41 spec alpha_ema %g outside (0, 1]", cfg.AlphaEMA)
	}
	if cfg.HysteresisSteps < 1 {
		return errors.New("model: v41 spec hysteresis_steps must be at least 1")
	}
	if cfg.ProbeInterval < 1 {
		return errors.New("model: v41 spec probe_interval must be at least 1")
	}
	if cfg.TargetOnlyThreshold <= 0 {
		return errors.New("model: v41 spec target_only_threshold must be positive")
	}
	if cfg.SpeedupThresholdLow < cfg.TargetOnlyThreshold {
		return errors.New("model: v41 spec speedup_threshold_low below target_only_threshold")
	}
	if cfg.SpeedupThresholdHigh <= cfg.SpeedupThresholdLow {
		return errors.New("model: v41 spec speedup_threshold_high must exceed speedup_threshold_low")
	}
	if cfg.MinAcceptanceRate < 0 || cfg.MinAcceptanceRate > 1 {
		return errors.New("model: v41 spec min_acceptance_rate outside [0, 1]")
	}
	return nil
}

type V41SpecStepObservation struct {
	ProposedTokens int
	AcceptedTokens int
	StepLatency    time.Duration
	TargetLatency  time.Duration
	Speedup        float64
}

func (obs V41SpecStepObservation) ComputeSpeedup() float64 {
	if obs.Speedup > 0 {
		return obs.Speedup
	}
	produced := obs.AcceptedTokens + 1
	if obs.ProposedTokens <= 0 {
		produced = 1
	}
	if obs.TargetLatency > 0 && obs.StepLatency > 0 {
		costPerTok := float64(obs.StepLatency.Nanoseconds()) / float64(produced)
		return float64(obs.TargetLatency.Nanoseconds()) / costPerTok
	}
	costFactor := 1.0 + 0.25*float64(obs.ProposedTokens)
	return float64(produced) / costFactor
}

type V41SpecGovernor struct {
	mu                sync.Mutex
	cfg               V41SpecGovernorConfig
	depth             int
	emaAccept         float64
	emaSpeedup        float64
	emaTargetNS       float64
	hasEMA            bool
	consecutiveHigh   int
	consecutiveLow    int
	targetOnlyCounter int
	probing           bool
	engaged           atomic.Bool
}

func NewV41SpecGovernor(cfg V41SpecGovernorConfig) (*V41SpecGovernor, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &V41SpecGovernor{
		cfg:   cfg,
		depth: cfg.ColdStartDepth,
	}, nil
}

func (g *V41SpecGovernor) CurrentDepth() int {
	if g == nil {
		return 0
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.engaged.Load() {
		return 0
	}
	return g.depth
}

func (g *V41SpecGovernor) IsEngaged() bool {
	return g != nil && g.engaged.Load()
}

func (g *V41SpecGovernor) Engage() {
	if g != nil {
		g.engaged.Store(true)
	}
}

func (g *V41SpecGovernor) Disengage() {
	if g != nil {
		g.engaged.Store(false)
	}
}

func (g *V41SpecGovernor) ObserveTargetLatency(took time.Duration) {
	if g == nil || took <= 0 {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	ns := float64(took.Nanoseconds())
	if g.emaTargetNS <= 0 {
		g.emaTargetNS = ns
	} else {
		a := g.cfg.AlphaEMA
		g.emaTargetNS = a*ns + (1-a)*g.emaTargetNS
	}
}

func (g *V41SpecGovernor) TargetLatency() time.Duration {
	if g == nil {
		return 0
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return time.Duration(g.emaTargetNS)
}

func (g *V41SpecGovernor) ObserveStep(obs V41SpecStepObservation) int {
	if g == nil {
		return 0
	}
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.engaged.Load() {
		g.depth = 0
		return 0
	}
	if g.depth == 0 && !g.probing {
		g.targetOnlyCounter++
		if g.targetOnlyCounter >= g.cfg.ProbeInterval {
			g.targetOnlyCounter = 0
			g.probing = true
			g.depth = 1
		}
		return g.depth
	}
	if obs.ProposedTokens <= 0 {
		return g.depth
	}
	if obs.TargetLatency <= 0 && g.emaTargetNS > 0 {
		obs.TargetLatency = time.Duration(g.emaTargetNS)
	}
	stepAccept := float64(obs.AcceptedTokens) / float64(obs.ProposedTokens)
	if stepAccept < 0 {
		stepAccept = 0
	} else if stepAccept > 1 {
		stepAccept = 1
	}
	stepSpeedup := obs.ComputeSpeedup()
	if !g.hasEMA {
		g.emaAccept = stepAccept
		g.emaSpeedup = stepSpeedup
		g.hasEMA = true
	} else {
		a := g.cfg.AlphaEMA
		g.emaAccept = a*stepAccept + (1-a)*g.emaAccept
		g.emaSpeedup = a*stepSpeedup + (1-a)*g.emaSpeedup
	}

	if g.probing {
		g.probing = false
		if g.emaSpeedup < g.cfg.TargetOnlyThreshold || g.emaAccept < g.cfg.MinAcceptanceRate {
			g.depth = 0
			g.consecutiveHigh = 0
			g.consecutiveLow = 0
			return 0
		}
		g.depth = 1
		return 1
	}

	if g.emaSpeedup >= g.cfg.SpeedupThresholdHigh && g.emaAccept >= g.cfg.MinAcceptanceRate {
		g.consecutiveHigh++
		g.consecutiveLow = 0
		if g.consecutiveHigh >= g.cfg.HysteresisSteps {
			g.consecutiveHigh = 0
			if g.depth < g.cfg.MaxDepth {
				g.depth++
			}
		}
	} else if g.emaSpeedup < g.cfg.TargetOnlyThreshold || g.emaAccept < g.cfg.MinAcceptanceRate {
		g.consecutiveLow++
		g.consecutiveHigh = 0
		if g.consecutiveLow >= g.cfg.HysteresisSteps {
			g.consecutiveLow = 0
			if g.depth > 1 {
				g.depth--
			} else {
				g.depth = 0
				g.targetOnlyCounter = 0
			}
		}
	} else if g.emaSpeedup < g.cfg.SpeedupThresholdLow {
		g.consecutiveLow++
		g.consecutiveHigh = 0
		if g.consecutiveLow >= g.cfg.HysteresisSteps {
			g.consecutiveLow = 0
			if g.depth > 1 {
				g.depth--
			}
		}
	} else {
		g.consecutiveHigh = 0
		g.consecutiveLow = 0
	}
	return g.depth
}

type V41SpecLoopConfig struct {
	MaxNew          int
	Depth           int
	PlainUsesVerify bool
	EOS             int
	HasEOS          bool
	Stops           map[int]bool
	Governor        *V41SpecGovernor
	Emit            func(tok int) bool
}

type V41SpecLoopStats struct {
	Generated  int
	Verifies   int
	Drafted    int
	Accepted   int
	Rewinds    int
	PlainSteps int
	Stopped    bool
	DraftTime  time.Duration
	VerifyTime time.Duration
}

func (s V41SpecLoopStats) AcceptanceRate() float64 {
	if s.Drafted <= 0 {
		return 0
	}
	return float64(s.Accepted) / float64(s.Drafted)
}

func (s V41SpecLoopStats) TokensPerForward() float64 {
	fwds := s.Verifies + s.PlainSteps
	if fwds <= 0 {
		return 0
	}
	return float64(s.Generated) / float64(fwds)
}

func v41CheckedArgmax(row []float32) (int, error) {
	if len(row) == 0 {
		return 0, ErrV41SpecShortLogits
	}
	bestIdx := 0
	bestVal := row[0]
	if math.IsNaN(float64(bestVal)) || math.IsInf(float64(bestVal), 0) {
		return 0, ErrV41SpecNonFiniteLogit
	}
	for i := 1; i < len(row); i++ {
		v := row[i]
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, ErrV41SpecNonFiniteLogit
		}
		if v > bestVal {
			bestVal = v
			bestIdx = i
		}
	}
	return bestIdx, nil
}

func RunV41SpeculativeLoop(ctx context.Context, cfg V41SpecLoopConfig, target V41SpecTarget, drafter V41SpecDrafter, next int) (V41SpecLoopStats, error) {
	var st V41SpecLoopStats
	if target == nil {
		return st, ErrV41SpecNilTarget
	}
	if cfg.MaxNew <= 0 {
		return st, nil
	}
	hist := make([]int, 0, min(cfg.MaxNew, 256))
	for st.Generated < cfg.MaxNew {
		if err := ctx.Err(); err != nil {
			return st, err
		}
		if (cfg.HasEOS && next == cfg.EOS) || cfg.Stops[next] {
			st.Stopped = true
			return st, nil
		}
		st.Generated++
		if cfg.Emit != nil && !cfg.Emit(next) {
			if err := ctx.Err(); err != nil {
				return st, err
			}
			st.Stopped = true
			return st, nil
		}
		if st.Generated == cfg.MaxNew {
			return st, nil
		}
		hist = append(hist, next)
		rem := cfg.MaxNew - st.Generated
		depth := cfg.Depth
		if cfg.Governor != nil {
			depth = cfg.Governor.CurrentDepth()
		}
		if depth >= V41SpecMaxVerifyTokens {
			depth = V41SpecMaxVerifyTokens - 1
		}
		k := min(depth, rem-1)
		var props []int
		if k > 0 && drafter != nil {
			t0 := time.Now()
			props = drafter.Draft(hist, k)
			st.DraftTime += time.Since(t0)
			if len(props) > k {
				props = props[:k]
			}
		}
		if len(props) == 0 && !cfg.PlainUsesVerify {
			prev := next
			t0 := time.Now()
			logits, err := target.Step(prev)
			took := time.Since(t0)
			st.VerifyTime += took
			if err != nil {
				return st, err
			}
			tok, err := v41CheckedArgmax(logits)
			if err != nil {
				return st, err
			}
			next = tok
			st.PlainSteps++
			if cfg.Governor != nil {
				cfg.Governor.ObserveTargetLatency(took)
				cfg.Governor.ObserveStep(V41SpecStepObservation{
					ProposedTokens: 0,
					AcceptedTokens: 0,
					StepLatency:    took,
					TargetLatency:  took,
				})
			}
			if drafter != nil {
				if err := drafter.Observe([]int{prev}, 1); err != nil {
					return st, err
				}
			}
			continue
		}
		fed := make([]int, 1+len(props))
		fed[0] = next
		copy(fed[1:], props)
		t0 := time.Now()
		rows, err := target.Verify(fed)
		if err != nil {
			st.VerifyTime += time.Since(t0)
			return st, err
		}
		if len(rows) < len(fed) {
			st.VerifyTime += time.Since(t0)
			return st, fmt.Errorf("%w: got %d rows for %d fed", ErrV41SpecShortLogits, len(rows), len(fed))
		}
		greedy := make([]int, len(fed))
		for i := 0; i < len(fed); i++ {
			tok, err := v41CheckedArgmax(rows[i])
			if err != nil {
				st.VerifyTime += time.Since(t0)
				return st, err
			}
			greedy[i] = tok
		}
		accepted := 0
		for accepted < len(props) && props[accepted] == greedy[accepted] {
			accepted++
		}
		if err := target.CommitVerify(len(fed), accepted+1); err != nil {
			st.VerifyTime += time.Since(t0)
			return st, err
		}
		took := time.Since(t0)
		st.VerifyTime += took
		st.Verifies++
		st.Drafted += len(props)
		st.Accepted += accepted
		if accepted < len(props) {
			st.Rewinds++
		}
		if cfg.Governor != nil {
			cfg.Governor.ObserveStep(V41SpecStepObservation{
				ProposedTokens: len(props),
				AcceptedTokens: accepted,
				StepLatency:    took,
				TargetLatency:  cfg.Governor.TargetLatency(),
			})
		}
		if drafter != nil {
			if err := drafter.Observe(fed, accepted+1); err != nil {
				return st, err
			}
		}
		for _, tok := range props[:accepted] {
			if (cfg.HasEOS && tok == cfg.EOS) || cfg.Stops[tok] {
				st.Stopped = true
				return st, nil
			}
			st.Generated++
			if cfg.Emit != nil && !cfg.Emit(tok) {
				if err := ctx.Err(); err != nil {
					return st, err
				}
				st.Stopped = true
				return st, nil
			}
			if st.Generated == cfg.MaxNew {
				return st, nil
			}
			hist = append(hist, tok)
		}
		next = greedy[accepted]
	}
	return st, nil
}

type v41SpecBufferedStep struct {
	inputTok int
	logits   []float32
}

type v41SessionSpecState struct {
	drafter *V41PromptLookupDrafter
	gov     *V41SpecGovernor
	buf     []v41SpecBufferedStep
	kvPos   int
	active  bool
}

func newV41SessionSpecState(prompt []int, maxDepth int) *v41SessionSpecState {
	if maxDepth < 1 {
		maxDepth = 4
	}
	if maxDepth >= V41SpecMaxVerifyTokens {
		maxDepth = V41SpecMaxVerifyTokens - 1
	}
	gcfg := DefaultV41SpecGovernorConfig()
	if maxDepth > gcfg.MaxDepth {
		gcfg.MaxDepth = maxDepth
	}
	gcfg.ColdStartDepth = min(maxDepth, gcfg.MaxDepth)
	gov, _ := NewV41SpecGovernor(gcfg)
	return &v41SessionSpecState{
		drafter: NewV41PromptLookupDrafter(prompt, V41PromptLookupConfig{
			MinMatch: 3,
			MaxMatch: 64,
			MaxDraft: gcfg.MaxDepth,
		}),
		gov:    gov,
		kvPos:  len(prompt),
		active: true,
	}
}

func (st *v41SessionSpecState) resetAndRewind(backend V41CUDAVerifyBackend, slot int, committedPos int) error {
	if st == nil {
		return nil
	}
	if len(st.buf) > 0 && backend != nil && st.kvPos > committedPos {
		if err := backend.RewindSlot(slot, committedPos); err != nil {
			return err
		}
	}
	st.buf = nil
	st.kvPos = committedPos
	return nil
}

func (st *v41SessionSpecState) observePlainStep(took time.Duration) {
	if st == nil || st.gov == nil {
		return
	}
	st.kvPos++
	st.gov.ObserveTargetLatency(took)
	st.gov.ObserveStep(V41SpecStepObservation{
		ProposedTokens: 0,
		AcceptedTokens: 0,
		StepLatency:    took,
		TargetLatency:  took,
	})
}

func (st *v41SessionSpecState) step(id int, backend V41CUDAVerifyBackend, slot int, committedPos int, committedTokens []int, syncTokens func([]int)) ([]float32, bool, error) {
	if st == nil || backend == nil {
		return nil, false, nil
	}
	if len(st.buf) > 0 {
		if st.buf[0].inputTok == id {
			logits := st.buf[0].logits
			st.buf = st.buf[1:]
			return logits, true, nil
		}
		if err := st.resetAndRewind(backend, slot, committedPos); err != nil {
			return nil, false, err
		}
		st.active = false
		return nil, false, nil
	}
	if !st.active || st.gov == nil || st.drafter == nil {
		return nil, false, nil
	}
	depth := st.gov.CurrentDepth()
	if depth <= 0 {
		return nil, false, nil
	}
	if depth >= V41SpecMaxVerifyTokens {
		depth = V41SpecMaxVerifyTokens - 1
	}
	hist := make([]int, 0, len(committedTokens)+1)
	hist = append(hist, committedTokens...)
	hist = append(hist, id)
	props := st.drafter.Draft(hist[st.drafter.promptN:], depth)
	if len(props) == 0 {
		return nil, false, nil
	}
	if len(props) > depth {
		props = props[:depth]
	}
	fed := make([]int, 1+len(props))
	fed[0] = id
	copy(fed[1:], props)
	target := NewV41CUDASpecTarget(backend, slot, committedPos, committedTokens, syncTokens)
	t0 := time.Now()
	rows, err := target.Verify(fed)
	if err != nil {
		return nil, false, err
	}
	greedy := make([]int, len(fed))
	for i := 0; i < len(fed); i++ {
		tok, err := v41CheckedArgmax(rows[i])
		if err != nil {
			_ = target.CommitVerify(len(fed), 1)
			return nil, false, err
		}
		greedy[i] = tok
	}
	accepted := 0
	for accepted < len(props) && props[accepted] == greedy[accepted] {
		accepted++
	}
	if err := target.CommitVerify(len(fed), accepted+1); err != nil {
		return nil, false, err
	}
	took := time.Since(t0)
	st.kvPos = committedPos + 1 + accepted
	st.gov.ObserveStep(V41SpecStepObservation{
		ProposedTokens: len(props),
		AcceptedTokens: accepted,
		StepLatency:    took,
		TargetLatency:  st.gov.TargetLatency(),
	})
	st.buf = st.buf[:0]
	for i := 0; i < accepted; i++ {
		st.buf = append(st.buf, v41SpecBufferedStep{
			inputTok: props[i],
			logits:   rows[i+1],
		})
	}
	return rows[0], true, nil
}
