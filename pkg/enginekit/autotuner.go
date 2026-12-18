package enginekit

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"time"
)

// KernelAutotuneSchema identifies the JSON schema for kernel bundle autotune reports.
const KernelAutotuneSchema = "trantor.engine.kernel_autotune/v1alpha1"

const defaultAutotuneMaxIterations = 16

// AutotuneCandidate pairs a human-readable candidate label with a KernelBundle.
type AutotuneCandidate struct {
	Name   string       `json:"name,omitempty"`
	Bundle KernelBundle `json:"bundle"`
}

// AutotuneConfig configures candidate generation, search bounds, and winner selection for RunKernelAutotune.
type AutotuneConfig struct {
	Candidates        []AutotuneCandidate                                                                      `json:"candidates,omitempty"`
	Generate          func(ctx context.Context, iter int, history []AutotuneTrial) (KernelBundle, bool, error) `json:"-"`
	MaxIterations     int                                                                                      `json:"max_iterations,omitempty"`
	Budget            time.Duration                                                                            `json:"budget,omitempty"`
	BudgetMs          int64                                                                                    `json:"budget_ms,omitempty"`
	MinImprovementPct float64                                                                                  `json:"min_improvement_pct,omitempty"`
	StopOnFirstWin    bool                                                                                     `json:"stop_on_first_win,omitempty"`
	CommitBest        bool                                                                                     `json:"commit_best,omitempty"`
	ContinueOnError   bool                                                                                     `json:"continue_on_error,omitempty"`
	DryRun            bool                                                                                     `json:"dry_run,omitempty"`
}

// AutotuneTrial records the evaluation outcome and probe metrics for a single autotune iteration.
type AutotuneTrial struct {
	Index          int           `json:"index"`
	Name           string        `json:"name,omitempty"`
	BundleID       string        `json:"bundle_id,omitempty"`
	Receipt        BundleReceipt `json:"receipt"`
	ProbeLatencyMs float64       `json:"probe_latency_ms"`
	ImprovementPct float64       `json:"improvement_pct"`
	Passed         bool          `json:"passed"`
	Selected       bool          `json:"selected"`
	Error          string        `json:"error,omitempty"`
	DurationMs     float64       `json:"duration_ms"`
}

// AutotuneReport summarizes all autotune trials, the selected winner, and any committed receipt.
type AutotuneReport struct {
	Schema            string          `json:"schema"`
	StartedAt         string          `json:"started_at"`
	CompletedAt       string          `json:"completed_at"`
	DurationMs        float64         `json:"duration_ms"`
	StopReason        string          `json:"stop_reason"`
	BaselineLatencyMs float64         `json:"baseline_latency_ms"`
	BestIndex         int             `json:"best_index"`
	BestBundleID      string          `json:"best_bundle_id,omitempty"`
	BestLatencyMs     float64         `json:"best_latency_ms"`
	BestGainPct       float64         `json:"best_gain_pct"`
	Committed         bool            `json:"committed"`
	CommittedReceipt  *BundleReceipt  `json:"committed_receipt,omitempty"`
	Trials            []AutotuneTrial `json:"trials"`
}

// Autotune runs kernel bundle autotuning against br with the provided configuration.
func (br *BundleRunner) Autotune(ctx context.Context, cfg AutotuneConfig) (AutotuneReport, error) {
	return RunKernelAutotune(ctx, br, cfg)
}

// RunKernelAutotune evaluates candidate kernel bundles under a time budget and optionally commits the fastest passing winner.
func RunKernelAutotune(ctx context.Context, br *BundleRunner, cfg AutotuneConfig) (AutotuneReport, error) {
	report := AutotuneReport{
		Schema:    KernelAutotuneSchema,
		BestIndex: -1,
	}
	if err := validateAutotuneConfig(br, cfg); err != nil {
		return report, err
	}
	if ctx == nil {
		ctx = context.Background()
	}

	start := time.Now()
	report.StartedAt = start.UTC().Format(time.RFC3339Nano)

	budget := cfg.Budget
	if budget <= 0 && cfg.BudgetMs > 0 {
		budget = time.Duration(cfg.BudgetMs) * time.Millisecond
	}
	hasBudget := budget > 0
	evalCtx := ctx
	var cancel context.CancelFunc
	if hasBudget {
		evalCtx, cancel = context.WithTimeout(ctx, budget)
		defer cancel()
	}

	maxIter := resolveAutotuneMaxIterations(cfg)
	origBundles := make([]KernelBundle, 0, maxIter)
	baseLat := 0.0
	bestIdx := -1
	bestLat := 0.0
	bestGain := 0.0

	finalize := func() {
		if bestIdx >= 0 && bestIdx < len(report.Trials) {
			report.Trials[bestIdx].Selected = true
			report.BestIndex = bestIdx
			report.BestBundleID = report.Trials[bestIdx].BundleID
			report.BestLatencyMs = sanitizeFloatForJSON(bestLat)
			report.BestGainPct = sanitizeFloatForJSON(bestGain)
		}
		report.BaselineLatencyMs = sanitizeFloatForJSON(baseLat)
		report.CompletedAt = time.Now().UTC().Format(time.RFC3339Nano)
		report.DurationMs = elapsedMs(start)
	}

	for i := 0; i < maxIter; i++ {
		if err := ctx.Err(); err != nil {
			report.StopReason = "canceled"
			finalize()
			return report, err
		}
		if hasBudget && evalCtx.Err() != nil {
			report.StopReason = "budget_exhausted"
			break
		}

		trialStart := time.Now()
		var (
			candName   string
			origBundle KernelBundle
		)

		if i < len(cfg.Candidates) {
			candName = strings.TrimSpace(cfg.Candidates[i].Name)
			origBundle = cloneKernelBundle(cfg.Candidates[i].Bundle)
		} else if cfg.Generate != nil {
			genBundle, ok, genErr := cfg.Generate(evalCtx, i, cloneAutotuneTrials(report.Trials))
			if ctx.Err() != nil {
				report.StopReason = "canceled"
				finalize()
				return report, ctx.Err()
			}
			if genErr != nil {
				report.Trials = append(report.Trials, AutotuneTrial{
					Index:      i,
					Name:       fmt.Sprintf("gen-%d", i),
					Error:      genErr.Error(),
					DurationMs: elapsedMs(trialStart),
				})
				origBundles = append(origBundles, KernelBundle{})
				if hasBudget && errors.Is(evalCtx.Err(), context.DeadlineExceeded) {
					report.StopReason = "budget_exhausted"
					break
				}
				if !cfg.ContinueOnError {
					report.StopReason = "error"
					finalize()
					return report, genErr
				}
				continue
			}
			if !ok {
				report.StopReason = "completed"
				break
			}
			origBundle = cloneKernelBundle(genBundle)
		} else {
			report.StopReason = "completed"
			break
		}

		if candName == "" {
			candName = origBundle.ID
		}
		if candName == "" {
			candName = fmt.Sprintf("candidate-%d", i)
		}

		candBundle := cloneKernelBundle(origBundle)
		candBundle.DryRun = true

		receipt, err := br.HotReloadBundle(evalCtx, candBundle)
		trial := AutotuneTrial{
			Index:      i,
			Name:       candName,
			BundleID:   origBundle.ID,
			Receipt:    receipt,
			DurationMs: elapsedMs(trialStart),
		}
		if trial.BundleID == "" {
			trial.BundleID = receipt.BundleID
		}

		if err != nil {
			trial.Error = err.Error()
			report.Trials = append(report.Trials, trial)
			origBundles = append(origBundles, origBundle)
			if ctx.Err() != nil {
				report.StopReason = "canceled"
				finalize()
				return report, ctx.Err()
			}
			if hasBudget && errors.Is(evalCtx.Err(), context.DeadlineExceeded) {
				report.StopReason = "budget_exhausted"
				break
			}
			if !cfg.ContinueOnError {
				report.StopReason = "error"
				finalize()
				return report, err
			}
			continue
		}

		if baseLat <= 0 {
			if candidateBase := effectiveProbeLatency(receipt.Baseline); !math.IsNaN(candidateBase) && !math.IsInf(candidateBase, 0) && candidateBase > 0 {
				baseLat = candidateBase
			}
		}

		candLat := effectiveProbeLatency(receipt.Candidate)
		candLatFinite := !math.IsNaN(candLat) && !math.IsInf(candLat, 0) && candLat > 0
		trial.Passed = receipt.Status == HotReloadApplied && candLatFinite
		if candLatFinite {
			trial.ProbeLatencyMs = candLat
		}

		gainPct := 0.0
		if baseLat > 0 && candLatFinite {
			gainPct = (baseLat - candLat) / baseLat * 100.0
			trial.ImprovementPct = sanitizeFloatForJSON(gainPct)
		}

		report.Trials = append(report.Trials, trial)
		origBundles = append(origBundles, origBundle)

		eligible := trial.Passed && (baseLat <= 0 || gainPct >= cfg.MinImprovementPct)
		if eligible && (bestIdx == -1 || candLat < bestLat) {
			bestIdx = len(report.Trials) - 1
			bestLat = candLat
			bestGain = gainPct
		}

		if cfg.StopOnFirstWin && bestIdx == len(report.Trials)-1 {
			report.StopReason = "first_win"
			break
		}
	}

	if report.StopReason == "" {
		if cfg.MaxIterations > 0 && len(report.Trials) >= maxIter && (cfg.Generate != nil || len(cfg.Candidates) > cfg.MaxIterations) {
			report.StopReason = "max_iterations"
		} else {
			report.StopReason = "completed"
		}
	}

	finalize()

	if bestIdx >= 0 && cfg.CommitBest && !cfg.DryRun {
		commitBundle := cloneKernelBundle(origBundles[bestIdx])
		commitBundle.DryRun = false
		commitRec, err := br.HotReloadBundle(ctx, commitBundle)
		report.CommittedReceipt = &commitRec
		report.Committed = err == nil && commitRec.Status == HotReloadApplied
		report.CompletedAt = time.Now().UTC().Format(time.RFC3339Nano)
		report.DurationMs = elapsedMs(start)
		if err != nil {
			return report, err
		}
	}

	return report, nil
}

func validateAutotuneConfig(br *BundleRunner, cfg AutotuneConfig) error {
	if br == nil {
		return &Error{Code: CodeInvalid, Op: "bundle.autotune", Err: errors.New("bundle runner is nil")}
	}
	if cfg.MaxIterations < 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.autotune", Err: errors.New("max_iterations must be non-negative")}
	}
	if cfg.Budget < 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.autotune", Err: errors.New("budget must be non-negative")}
	}
	if cfg.BudgetMs < 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.autotune", Err: errors.New("budget_ms must be non-negative")}
	}
	if math.IsNaN(cfg.MinImprovementPct) || math.IsInf(cfg.MinImprovementPct, 0) || cfg.MinImprovementPct < 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.autotune", Err: fmt.Errorf("min_improvement_pct must be finite and non-negative (%v)", cfg.MinImprovementPct)}
	}
	if len(cfg.Candidates) == 0 && cfg.Generate == nil {
		return &Error{Code: CodeInvalid, Op: "bundle.autotune", Err: errors.New("candidates or generate callback is required")}
	}
	return nil
}

func resolveAutotuneMaxIterations(cfg AutotuneConfig) int {
	if cfg.Generate == nil {
		if cfg.MaxIterations > 0 && cfg.MaxIterations < len(cfg.Candidates) {
			return cfg.MaxIterations
		}
		return len(cfg.Candidates)
	}
	if cfg.MaxIterations > 0 {
		return cfg.MaxIterations
	}
	if len(cfg.Candidates) > defaultAutotuneMaxIterations {
		return len(cfg.Candidates)
	}
	return defaultAutotuneMaxIterations
}

func cloneKernelBundle(b KernelBundle) KernelBundle {
	out := b
	out.Ops = slices.Clone(b.Ops)
	for i := range out.Ops {
		out.Ops[i].Replaces = slices.Clone(b.Ops[i].Replaces)
		out.Ops[i].PTX = slices.Clone(b.Ops[i].PTX)
		out.Ops[i].Params = maps.Clone(b.Ops[i].Params)
	}
	if b.Cyber != nil {
		c := *b.Cyber
		c.LockedFloors = slices.Clone(b.Cyber.LockedFloors)
		out.Cyber = &c
	}
	out.RequiredDriverCaps = cloneDriverCapabilities(b.RequiredDriverCaps)
	return out
}

func cloneAutotuneTrials(trials []AutotuneTrial) []AutotuneTrial {
	if len(trials) == 0 {
		return nil
	}
	out := make([]AutotuneTrial, len(trials))
	for i, t := range trials {
		t.Receipt = cloneBundleReceipt(t.Receipt)
		out[i] = t
	}
	return out
}
