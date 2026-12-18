package climb

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const HotReloadClimbSchema = "trantor.engine.hotreload.climb/v1alpha1"

type HotReloadCandidate struct {
	Name           string                `json:"name"`
	ComponentID    string                `json:"component_id,omitempty"`
	Plane          enginekit.EnginePlane `json:"plane,omitempty"`
	SourcePath     string                `json:"source_path,omitempty"`
	ArtifactPath   string                `json:"artifact_path,omitempty"`
	Toolchain      string                `json:"toolchain,omitempty"`
	BuildCmd       []string              `json:"build_cmd,omitempty"`
	Config         map[string]string     `json:"config,omitempty"`
	KernelName     string                `json:"kernel_name,omitempty"`
	OpFamily       string                `json:"op_family,omitempty"`
	Arch           string                `json:"arch,omitempty"`
	Disasm         string                `json:"disasm,omitempty"`
	RegCount       int                   `json:"reg_count,omitempty"`
	LocalSizeBytes int                   `json:"local_size_bytes,omitempty"`
	Cost           float64               `json:"cost,omitempty"`
	PriorProb      *float64              `json:"prior_prob,omitempty"`
}

type HotReloadClimbConfig struct {
	ComponentID            string                `json:"component_id"`
	Plane                  enginekit.EnginePlane `json:"plane"`
	BaselineSourcePath     string                `json:"baseline_source_path,omitempty"`
	Candidates             []HotReloadCandidate  `json:"candidates"`
	ProbePrompts           []string              `json:"probe_prompts,omitempty"`
	RegressionTolerancePct float64               `json:"regression_tolerance_pct,omitempty"`
	Tournament             bool                  `json:"tournament,omitempty"`
	MaxConcurrency         int                   `json:"max_concurrency,omitempty"`
	ContinueOnError        bool                  `json:"continue_on_error,omitempty"`
	PriorScorer            PriorScorer           `json:"-"`
	StaticGate             StaticGate            `json:"-"`
	WinnerPairSink         WinnerPairSink        `json:"-"`
	ContextSpec            *ContextSpec          `json:"context_spec,omitempty"`
	AllowPreflightOverride bool                  `json:"allow_preflight_override,omitempty"`
	MinPriorProb           float64               `json:"min_prior_prob,omitempty"`
	MaxEvaluatedCandidates int                   `json:"max_evaluated_candidates,omitempty"`
	DisablePriorFloor      bool                  `json:"disable_prior_floor,omitempty"`
	DisableShortlistCap    bool                  `json:"disable_shortlist_cap,omitempty"`
	MaxRefinementTurns     int                   `json:"max_refinement_turns,omitempty"`
	MinSpeedupPct          float64               `json:"min_speedup_pct,omitempty"`
	MultiTurnProposer      MultiTurnProposer     `json:"-"`
	CUPTIProfiler          CUPTIProfiler         `json:"-"`
	MAPElites              *MAPElitesArchive     `json:"-"`
}

type HotReloadRungResult struct {
	Rung           int                        `json:"rung"`
	Name           string                     `json:"name"`
	Receipt        enginekit.HotReloadReceipt `json:"receipt"`
	PriorScore     *PriorScore                `json:"prior_score,omitempty"`
	StaticRejected bool                       `json:"static_rejected,omitempty"`
	StaticFindings []string                   `json:"static_findings,omitempty"`
	Kept           bool                       `json:"kept"`
}

type HotReloadClimbReport struct {
	Schema                 string                `json:"schema"`
	EngineID               string                `json:"engine_id"`
	BaselineGeneration     int                   `json:"baseline_generation"`
	BestGeneration         int                   `json:"best_generation"`
	BaselineTauMs          float64               `json:"baseline_tau_ms"`
	BestTauMs              float64               `json:"best_tau_ms"`
	OverallSpeedupX        float64               `json:"overall_speedup_x"`
	KeptRungs              int                   `json:"kept_rungs"`
	RejectedRungs          int                   `json:"rejected_rungs"`
	StaticRejectedRungs    int                   `json:"static_rejected_rungs,omitempty"`
	PriorPrunedRungs       int                   `json:"prior_pruned_rungs,omitempty"`
	ShortlistDeferredRungs int                   `json:"shortlist_deferred_rungs,omitempty"`
	RolledBackRungs        int                   `json:"rolled_back_rungs"`
	FailedRungs            int                   `json:"failed_rungs"`
	TotalWallMs            float64               `json:"total_wall_ms"`
	CompileWallMs          float64               `json:"compile_wall_ms"`
	EvalWallMs             float64               `json:"eval_wall_ms"`
	CandidatesPerSec       float64               `json:"candidates_per_sec"`
	UsefulProgressRate     float64               `json:"useful_progress_rate"`
	Preflight              *PreflightReport      `json:"preflight,omitempty"`
	Rungs                  []HotReloadRungResult `json:"rungs"`
}

func RunHotReloadClimb(ctx context.Context, r *enginekit.Runner, cfg HotReloadClimbConfig) (HotReloadClimbReport, error) {
	if cfg.MultiTurnProposer != nil {
		return RunHotReloadMultiTurnClimb(ctx, r, cfg)
	}
	if r == nil {
		return HotReloadClimbReport{}, errors.New("climb: runner is nil")
	}
	if err := ctx.Err(); err != nil {
		return HotReloadClimbReport{}, err
	}

	totalStart := time.Now()
	inv := r.Components()

	var contextSpec ContextSpec
	if cfg.ContextSpec != nil {
		contextSpec = *cfg.ContextSpec
	} else {
		contextSpec = inferContextSpecFromHotReload(r, cfg)
	}
	preflight := EvaluateContext(contextSpec)
	if preflight.Verdict != VerdictProceed && !cfg.AllowPreflightOverride {
		return HotReloadClimbReport{
			Schema:    HotReloadClimbSchema,
			EngineID:  inv.EngineID,
			Preflight: &preflight,
		}, fmt.Errorf("climb: context preflight %s: %s", preflight.Verdict, preflight.Summary)
	}

	minPriorProb := effectiveMinPriorProb(cfg.MinPriorProb, cfg.DisablePriorFloor)
	maxCands := effectiveMaxCandidates(cfg.MaxEvaluatedCandidates, cfg.DisableShortlistCap)

	type scheduledHotReload struct {
		cand       HotReloadCandidate
		priorScore *PriorScore
		origIdx    int
	}
	ordered := make([]scheduledHotReload, 0, len(cfg.Candidates))
	priorPruned := 0
	hasAnyPrior := false
	for i, cand := range cfg.Candidates {
		fallbackName := fmt.Sprintf("rung-%d", i+1)
		var psPtr *PriorScore
		if cfg.PriorScorer != nil {
			ps, err := cfg.PriorScorer.Score(ctx, priorCandidateFromHotReloadCandidate(cand, fallbackName))
			if err != nil {
				return HotReloadClimbReport{
					Schema:             HotReloadClimbSchema,
					EngineID:           inv.EngineID,
					BaselineGeneration: inv.Generation,
					BestGeneration:     inv.Generation,
					OverallSpeedupX:    1.0,
					Preflight:          &preflight,
					Rungs:              []HotReloadRungResult{},
				}, fmt.Errorf("climb: prior score candidate %q: %w", fallbackName, err)
			}
			psCopy := ps
			psPtr = &psCopy
		}
		psPtr = mergeCandidatePriorScore(psPtr, cand.PriorProb, cand.Cost)
		if psPtr != nil {
			hasAnyPrior = true
			if psPtr.BelowFloor(minPriorProb) {
				priorPruned++
				continue
			}
		}
		ordered = append(ordered, scheduledHotReload{cand: cand, priorScore: psPtr, origIdx: i})
	}
	if len(cfg.Candidates) > 0 && len(ordered) == 0 {
		return HotReloadClimbReport{
			Schema:             HotReloadClimbSchema,
			EngineID:           inv.EngineID,
			BaselineGeneration: inv.Generation,
			BestGeneration:     inv.Generation,
			OverallSpeedupX:    1.0,
			PriorPrunedRungs:   priorPruned,
			Preflight:          &preflight,
			Rungs:              []HotReloadRungResult{},
		}, fmt.Errorf("%w: pruned %d/%d below %.4f", ErrNoViableCandidates, priorPruned, len(cfg.Candidates), minPriorProb)
	}
	if hasAnyPrior && len(ordered) > 1 {
		sort.SliceStable(ordered, func(i, j int) bool {
			var si, sj float64
			if ordered[i].priorScore != nil {
				si = ordered[i].priorScore.EffectiveScore()
			}
			if ordered[j].priorScore != nil {
				sj = ordered[j].priorScore.EffectiveScore()
			}
			if si != sj {
				return si > sj
			}
			return ordered[i].origIdx < ordered[j].origIdx
		})
	}
	shortlistDeferred := 0
	if maxCands > 0 && len(ordered) > maxCands {
		shortlistDeferred = len(ordered) - maxCands
		ordered = ordered[:maxCands]
	}
	orderedCandidates := make([]HotReloadCandidate, len(ordered))
	orderedPriors := make([]*PriorScore, len(ordered))
	for i, entry := range ordered {
		orderedCandidates[i] = entry.cand
		orderedPriors[i] = entry.priorScore
	}
	cfg.Candidates = orderedCandidates

	baselineGen := inv.Generation
	baselineTauMs := 0.0

	if strings.TrimSpace(cfg.BaselineSourcePath) != "" {
		baseRec, err := r.HotReload(ctx, enginekit.HotReloadRequest{
			ComponentID:  cfg.ComponentID,
			Plane:        cfg.Plane,
			SourcePath:   cfg.BaselineSourcePath,
			ProbePrompts: cfg.ProbePrompts,
		})
		if err != nil {
			return HotReloadClimbReport{}, fmt.Errorf("climb: seed baseline: %w", err)
		}
		if baseRec.Status != enginekit.HotReloadApplied {
			return HotReloadClimbReport{}, fmt.Errorf("climb: seed baseline status %s: %s", baseRec.Status, baseRec.Reason)
		}
		baselineGen = baseRec.Generation
		baselineTauMs = baseRec.Candidate.TauMsPerTok
	}

	report := HotReloadClimbReport{
		Schema:                 HotReloadClimbSchema,
		EngineID:               inv.EngineID,
		BaselineGeneration:     baselineGen,
		BestGeneration:         baselineGen,
		BaselineTauMs:          baselineTauMs,
		BestTauMs:              baselineTauMs,
		OverallSpeedupX:        1.0,
		PriorPrunedRungs:       priorPruned,
		ShortlistDeferredRungs: shortlistDeferred,
		Preflight:              &preflight,
		Rungs:                  make([]HotReloadRungResult, 0, len(cfg.Candidates)),
	}

	if cfg.Tournament {
		return runTournamentClimb(ctx, r, cfg, orderedPriors, report, totalStart)
	}

	hw := r.Engine().Spec().Hardware
	backend := hw.Backend
	defaultArch := hw.Device

	prevKernel := "baseline"
	prevDisasm := ""
	evalStart := time.Now()
	for i, cand := range cfg.Candidates {
		compID := cand.ComponentID
		if compID == "" {
			compID = cfg.ComponentID
		}
		plane := cand.Plane
		if plane == "" {
			plane = cfg.Plane
		}
		name := cand.Name
		if name == "" {
			name = fmt.Sprintf("rung-%d", i+1)
		}

		if cfg.StaticGate != nil {
			sgRes, err := cfg.StaticGate.Check(ctx, staticCheckInputFromHotReloadCandidate(cand, name))
			if err != nil {
				if !cfg.ContinueOnError {
					return report, fmt.Errorf("climb: static gate rung %d (%s): %w", i+1, name, err)
				}
				report.FailedRungs++
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      err.Error(),
					},
					PriorScore:     orderedPriors[i],
					StaticRejected: true,
					Kept:           false,
				})
				continue
			}
			if !sgRes.Passed {
				reason := sgRes.Reason
				if reason == "" {
					reason = "rejected by static gate"
				}
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      reason,
					},
					PriorScore:     orderedPriors[i],
					StaticRejected: true,
					StaticFindings: sgRes.Findings,
					Kept:           false,
				})
				continue
			}
		}

		rec, err := r.HotReload(ctx, enginekit.HotReloadRequest{
			ComponentID:            compID,
			Plane:                  plane,
			SourcePath:             cand.SourcePath,
			ArtifactPath:           cand.ArtifactPath,
			Toolchain:              cand.Toolchain,
			BuildCmd:               cand.BuildCmd,
			Config:                 cand.Config,
			ProbePrompts:           cfg.ProbePrompts,
			RequireParity:          true,
			RollbackOnRegression:   true,
			RegressionTolerancePct: cfg.RegressionTolerancePct,
		})
		if err != nil {
			if !cfg.ContinueOnError {
				return report, fmt.Errorf("climb: rung %d (%s): %w", i+1, name, err)
			}
			report.FailedRungs++
			report.RejectedRungs++
			report.Rungs = append(report.Rungs, HotReloadRungResult{
				Rung: i + 1,
				Name: name,
				Receipt: enginekit.HotReloadReceipt{
					ComponentID: compID,
					Plane:       plane,
					Status:      enginekit.HotReloadRejected,
					Reason:      err.Error(),
				},
				PriorScore: orderedPriors[i],
				Kept:       false,
			})
			continue
		}

		if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
			report.BaselineTauMs = rec.Baseline.TauMsPerTok
			if report.BestTauMs == 0 {
				report.BestTauMs = rec.Baseline.TauMsPerTok
			}
		}

		prevTau := report.BestTauMs
		if prevTau == 0 {
			prevTau = rec.Baseline.TauMsPerTok
		}
		kept := rec.Status == enginekit.HotReloadApplied
		switch rec.Status {
		case enginekit.HotReloadApplied:
			report.KeptRungs++
			report.BestGeneration = rec.Generation
			if rec.Candidate.TauMsPerTok > 0 {
				report.BestTauMs = rec.Candidate.TauMsPerTok
			}
			kernelAfter := cand.KernelName
			if kernelAfter == "" {
				kernelAfter = name
			}
			if cfg.WinnerPairSink != nil {
				pair := buildHotReloadWinnerPair(name, cand, orderedPriors[i], prevKernel, kernelAfter, prevDisasm, backend, defaultArch, prevTau, rec)
				if err := cfg.WinnerPairSink.RecordWinnerPair(ctx, pair); err != nil {
					return report, fmt.Errorf("climb: record winner pair %d (%s): %w", i+1, name, err)
				}
			}
			prevKernel = kernelAfter
			prevDisasm = cand.Disasm
		case enginekit.HotReloadRejected:
			report.RejectedRungs++
		case enginekit.HotReloadRolledBack:
			report.RolledBackRungs++
		}

		report.Rungs = append(report.Rungs, HotReloadRungResult{
			Rung:       i + 1,
			Name:       name,
			Receipt:    rec,
			PriorScore: orderedPriors[i],
			Kept:       kept,
		})
	}
	report.EvalWallMs = float64(time.Since(evalStart).Nanoseconds()) / 1e6
	finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)

	return report, nil
}

func runTournamentClimb(ctx context.Context, r *enginekit.Runner, cfg HotReloadClimbConfig, priors []*PriorScore, report HotReloadClimbReport, totalStart time.Time) (HotReloadClimbReport, error) {
	if len(cfg.Candidates) == 0 {
		finalizeClimbMetrics(&report, 0, totalStart)
		return report, nil
	}

	reqs := make([]enginekit.HotReloadRequest, 0, len(cfg.Candidates))
	admittedIdx := make([]int, 0, len(cfg.Candidates))
	for i, cand := range cfg.Candidates {
		compID := cand.ComponentID
		if compID == "" {
			compID = cfg.ComponentID
		}
		plane := cand.Plane
		if plane == "" {
			plane = cfg.Plane
		}
		name := cand.Name
		if name == "" {
			name = fmt.Sprintf("rung-%d", i+1)
		}
		if cfg.StaticGate != nil {
			sgRes, err := cfg.StaticGate.Check(ctx, staticCheckInputFromHotReloadCandidate(cand, name))
			if err != nil {
				if !cfg.ContinueOnError {
					return report, fmt.Errorf("climb: static gate rung %d (%s): %w", i+1, name, err)
				}
				report.FailedRungs++
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      err.Error(),
					},
					PriorScore:     priors[i],
					StaticRejected: true,
					Kept:           false,
				})
				continue
			}
			if !sgRes.Passed {
				reason := sgRes.Reason
				if reason == "" {
					reason = "rejected by static gate"
				}
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      reason,
					},
					PriorScore:     priors[i],
					StaticRejected: true,
					StaticFindings: sgRes.Findings,
					Kept:           false,
				})
				continue
			}
		}
		admittedIdx = append(admittedIdx, i)
		reqs = append(reqs, enginekit.HotReloadRequest{
			ComponentID:            compID,
			Plane:                  plane,
			SourcePath:             cand.SourcePath,
			ArtifactPath:           cand.ArtifactPath,
			Toolchain:              cand.Toolchain,
			BuildCmd:               cand.BuildCmd,
			Config:                 cand.Config,
			ProbePrompts:           cfg.ProbePrompts,
			RequireParity:          true,
			RollbackOnRegression:   true,
			RegressionTolerancePct: cfg.RegressionTolerancePct,
		})
	}

	if len(reqs) == 0 {
		finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)
		return report, nil
	}

	batchReport, err := r.HotReloadBatch(ctx, enginekit.HotReloadBatchRequest{
		Candidates:      reqs,
		MaxConcurrency:  cfg.MaxConcurrency,
		ContinueOnError: cfg.ContinueOnError,
		SelectBest:      true,
	})
	if err != nil {
		return report, fmt.Errorf("climb: tournament: %w", err)
	}

	report.CompileWallMs = batchReport.CompileWallMs
	report.EvalWallMs = batchReport.EvalWallMs
	if batchReport.WinnerIndex >= 0 {
		report.BestGeneration = batchReport.WinnerGeneration
	}

	hw := r.Engine().Spec().Hardware
	backend := hw.Backend
	defaultArch := hw.Device

	for _, item := range batchReport.Results {
		origPos := item.Index
		if item.Index >= 0 && item.Index < len(admittedIdx) {
			origPos = admittedIdx[item.Index]
		}
		name := fmt.Sprintf("rung-%d", origPos+1)
		var cand HotReloadCandidate
		var prior *PriorScore
		if origPos >= 0 && origPos < len(cfg.Candidates) {
			cand = cfg.Candidates[origPos]
			if cand.Name != "" {
				name = cand.Name
			}
			prior = priors[origPos]
		}
		rec := item.Receipt
		kept := false
		if item.Error != "" {
			report.FailedRungs++
			report.RejectedRungs++
			if rec.Status == "" {
				rec.Status = enginekit.HotReloadRejected
				rec.Reason = item.Error
			}
		} else {
			if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
				report.BaselineTauMs = rec.Baseline.TauMsPerTok
				if report.BestTauMs == 0 {
					report.BestTauMs = rec.Baseline.TauMsPerTok
				}
			}
			prevTau := report.BaselineTauMs
			if prevTau == 0 {
				prevTau = rec.Baseline.TauMsPerTok
			}
			kept = item.Index == batchReport.WinnerIndex && rec.Status == enginekit.HotReloadApplied
			switch rec.Status {
			case enginekit.HotReloadApplied:
				report.KeptRungs++
				if kept {
					if rec.Candidate.TauMsPerTok > 0 {
						report.BestTauMs = rec.Candidate.TauMsPerTok
					}
					if cfg.WinnerPairSink != nil {
						kernelAfter := cand.KernelName
						if kernelAfter == "" {
							kernelAfter = name
						}
						pair := buildHotReloadWinnerPair(name, cand, prior, "baseline", kernelAfter, "", backend, defaultArch, prevTau, rec)
						if err := cfg.WinnerPairSink.RecordWinnerPair(ctx, pair); err != nil {
							return report, fmt.Errorf("climb: record winner pair %d (%s): %w", origPos+1, name, err)
						}
					}
				}
			case enginekit.HotReloadRejected:
				report.RejectedRungs++
			case enginekit.HotReloadRolledBack:
				report.RolledBackRungs++
			}
		}
		report.Rungs = append(report.Rungs, HotReloadRungResult{
			Rung:       origPos + 1,
			Name:       name,
			Receipt:    rec,
			PriorScore: prior,
			Kept:       kept,
		})
	}

	finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)
	return report, nil
}

func buildHotReloadWinnerPair(
	name string,
	cand HotReloadCandidate,
	prior *PriorScore,
	kernelBefore string,
	kernelAfter string,
	beforeDisasm string,
	backend string,
	defaultArch string,
	beforeTau float64,
	rec enginekit.HotReloadReceipt,
) WinnerClimbPair {
	arch := cand.Arch
	if arch == "" {
		arch = defaultArch
	}
	rootCause := ""
	if prior != nil {
		rootCause = prior.RootCausePipe
	}
	speedupNote := ""
	if beforeTau > 0 && rec.Candidate.TauMsPerTok > 0 {
		speedupNote = fmt.Sprintf("%.2fx speedup (%.4f -> %.4f ms/tok)", beforeTau/rec.Candidate.TauMsPerTok, beforeTau, rec.Candidate.TauMsPerTok)
	}
	fixSummary := rec.Reason
	if fixSummary == "" {
		fixSummary = name
	}
	return WinnerClimbPair{
		Schema:         WinnerClimbPairSchema,
		ID:             "hotreload-" + name,
		OpFamily:       cand.OpFamily,
		KernelBefore:   kernelBefore,
		KernelAfter:    kernelAfter,
		Backend:        backend,
		TargetArch:     arch,
		RootCausePipe:  rootCause,
		BeforeSASSOrIR: splitDisasmLines(beforeDisasm),
		AfterSASSOrIR:  splitDisasmLines(cand.Disasm),
		BeforeMetric:   fmt.Sprintf("tau_ms_per_tok=%.4f", beforeTau),
		AfterMetric:    fmt.Sprintf("tau_ms_per_tok=%.4f", rec.Candidate.TauMsPerTok),
		SpeedupNote:    speedupNote,
		FixSummary:     fixSummary,
		BitExactSafe:   !rec.Parity.Checked || rec.Parity.Passed,
		ProvenanceTag:  "hotreload-climb",
		LessonOrCommit: name,
		SourceRef:      cand.SourcePath,
	}
}

const minSubTickWallMs = 0.001

func finalizeClimbMetrics(report *HotReloadClimbReport, totalCandidates int, totalStart time.Time) {
	if report.BaselineTauMs > 0 && report.BestTauMs > 0 {
		report.OverallSpeedupX = report.BaselineTauMs / report.BestTauMs
	}
	wallMs := float64(time.Since(totalStart).Nanoseconds()) / 1e6
	if wallMs < 0 {
		wallMs = 0
	}
	if phaseSum := report.CompileWallMs + report.EvalWallMs; phaseSum > wallMs {
		wallMs = phaseSum
	}
	if wallMs <= 0 && totalCandidates > 0 {
		wallMs = minSubTickWallMs
	}
	report.TotalWallMs = wallMs
	if report.TotalWallMs > 0 && totalCandidates > 0 {
		report.CandidatesPerSec = float64(totalCandidates) / (report.TotalWallMs / 1000.0)
	}
	if totalCandidates > 0 {
		report.UsefulProgressRate = float64(report.KeptRungs) / float64(totalCandidates)
	}
}

func RunHotReloadMultiTurnClimb(ctx context.Context, r *enginekit.Runner, cfg HotReloadClimbConfig) (HotReloadClimbReport, error) {
	if r == nil {
		return HotReloadClimbReport{}, errors.New("climb: runner is nil")
	}
	if cfg.MultiTurnProposer == nil {
		return HotReloadClimbReport{}, errors.New("climb: multi-turn proposer is nil")
	}
	if err := ctx.Err(); err != nil {
		return HotReloadClimbReport{}, err
	}

	totalStart := time.Now()
	inv := r.Components()

	var contextSpec ContextSpec
	if cfg.ContextSpec != nil {
		contextSpec = *cfg.ContextSpec
	} else {
		contextSpec = inferContextSpecFromHotReload(r, cfg)
	}
	preflight := EvaluateContext(contextSpec)
	if preflight.Verdict != VerdictProceed && !cfg.AllowPreflightOverride {
		return HotReloadClimbReport{
			Schema:    HotReloadClimbSchema,
			EngineID:  inv.EngineID,
			Preflight: &preflight,
		}, fmt.Errorf("climb: context preflight %s: %s", preflight.Verdict, preflight.Summary)
	}

	baselineGen := inv.Generation
	baselineTauMs := 0.0
	if strings.TrimSpace(cfg.BaselineSourcePath) != "" {
		baseRec, err := r.HotReload(ctx, enginekit.HotReloadRequest{
			ComponentID:  cfg.ComponentID,
			Plane:        cfg.Plane,
			SourcePath:   cfg.BaselineSourcePath,
			ProbePrompts: cfg.ProbePrompts,
		})
		if err != nil {
			return HotReloadClimbReport{}, fmt.Errorf("climb: seed baseline: %w", err)
		}
		if baseRec.Status != enginekit.HotReloadApplied {
			return HotReloadClimbReport{}, fmt.Errorf("climb: seed baseline status %s: %s", baseRec.Status, baseRec.Reason)
		}
		baselineGen = baseRec.Generation
		baselineTauMs = baseRec.Candidate.TauMsPerTok
	}

	maxTurns := cfg.MaxRefinementTurns
	if maxTurns <= 0 {
		maxTurns = DefaultMaxRefinementTurns
	}
	minSpeedupPct := cfg.MinSpeedupPct
	if minSpeedupPct <= 0 {
		minSpeedupPct = DefaultMinSpeedupPct
	}
	archive := cfg.MAPElites
	if archive == nil {
		archive = NewMAPElitesArchive()
	}

	report := HotReloadClimbReport{
		Schema:             HotReloadClimbSchema,
		EngineID:           inv.EngineID,
		BaselineGeneration: baselineGen,
		BestGeneration:     baselineGen,
		BaselineTauMs:      baselineTauMs,
		BestTauMs:          baselineTauMs,
		OverallSpeedupX:    1.0,
		Preflight:          &preflight,
		Rungs:              make([]HotReloadRungResult, 0, maxTurns),
	}

	hw := r.Engine().Spec().Hardware
	backend := hw.Backend
	defaultArch := hw.Device

	prevKernel := "baseline"
	prevDisasm := ""
	lastWinnerID := ""
	history := make([]RefinementTurn, 0, maxTurns)

	evalStart := time.Now()
	for turn := 1; turn <= maxTurns; turn++ {
		if err := ctx.Err(); err != nil {
			return report, err
		}

		stones := archive.SampleSteppingStones(defaultArch, 3, int64(turn))
		req := ProposeRequest{
			Turn:           turn,
			MaxTurns:       maxTurns,
			ComponentID:    cfg.ComponentID,
			Plane:          cfg.Plane,
			Arch:           defaultArch,
			BaselineUS:     report.BaselineTauMs * 1000.0,
			BestUS:         report.BestTauMs * 1000.0,
			CoTSummary:     SummarizeCoTTurns(history, DefaultCoTSummaryMaxChars),
			History:        append([]RefinementTurn(nil), history...),
			SteppingStones: stones,
		}

		cand, hypothesis, err := cfg.MultiTurnProposer.Propose(ctx, req)
		if errors.Is(err, ErrStopRefinement) {
			break
		}
		if err != nil {
			if !cfg.ContinueOnError {
				return report, fmt.Errorf("climb: propose turn %d: %w", turn, err)
			}
			report.FailedRungs++
			report.RejectedRungs++
			history = append(history, RefinementTurn{
				Turn:          turn,
				CandidateName: fmt.Sprintf("turn-%d", turn),
				Status:        string(enginekit.HotReloadRejected),
				Reason:        err.Error(),
			})
			continue
		}

		compID := cand.ComponentID
		if compID == "" {
			compID = cfg.ComponentID
		}
		plane := cand.Plane
		if plane == "" {
			plane = cfg.Plane
		}
		name := cand.Name
		if name == "" {
			name = fmt.Sprintf("turn-%d", turn)
		}
		if cand.Arch == "" {
			cand.Arch = defaultArch
		}

		if cfg.StaticGate != nil {
			sgRes, sgErr := cfg.StaticGate.Check(ctx, staticCheckInputFromHotReloadCandidate(cand, name))
			if sgErr != nil {
				if !cfg.ContinueOnError {
					return report, fmt.Errorf("climb: static gate turn %d (%s): %w", turn, name, sgErr)
				}
				report.FailedRungs++
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: turn,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      sgErr.Error(),
					},
					StaticRejected: true,
					Kept:           false,
				})
				history = append(history, RefinementTurn{
					Turn:          turn,
					CandidateName: name,
					Hypothesis:    hypothesis,
					Status:        "static_rejected",
					Reason:        sgErr.Error(),
				})
				continue
			}
			if !sgRes.Passed {
				reason := sgRes.Reason
				if reason == "" {
					reason = "rejected by static gate"
				}
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: turn,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      reason,
					},
					StaticRejected: true,
					StaticFindings: sgRes.Findings,
					Kept:           false,
				})
				history = append(history, RefinementTurn{
					Turn:           turn,
					CandidateName:  name,
					Hypothesis:     hypothesis,
					Status:         "static_rejected",
					Reason:         reason,
					StaticFindings: sgRes.Findings,
				})
				continue
			}
		}

		rec, err := r.HotReload(ctx, enginekit.HotReloadRequest{
			ComponentID:            compID,
			Plane:                  plane,
			SourcePath:             cand.SourcePath,
			ArtifactPath:           cand.ArtifactPath,
			Toolchain:              cand.Toolchain,
			BuildCmd:               cand.BuildCmd,
			Config:                 cand.Config,
			ProbePrompts:           cfg.ProbePrompts,
			RequireParity:          true,
			RollbackOnRegression:   true,
			RegressionTolerancePct: cfg.RegressionTolerancePct,
		})
		if err != nil {
			if !cfg.ContinueOnError {
				return report, fmt.Errorf("climb: turn %d (%s): %w", turn, name, err)
			}
			report.FailedRungs++
			report.RejectedRungs++
			report.Rungs = append(report.Rungs, HotReloadRungResult{
				Rung: turn,
				Name: name,
				Receipt: enginekit.HotReloadReceipt{
					ComponentID: compID,
					Plane:       plane,
					Status:      enginekit.HotReloadRejected,
					Reason:      err.Error(),
				},
				Kept: false,
			})
			history = append(history, RefinementTurn{
				Turn:          turn,
				CandidateName: name,
				Hypothesis:    hypothesis,
				Status:        string(enginekit.HotReloadRejected),
				Reason:        err.Error(),
			})
			continue
		}

		if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
			report.BaselineTauMs = rec.Baseline.TauMsPerTok
			if report.BestTauMs == 0 {
				report.BestTauMs = rec.Baseline.TauMsPerTok
			}
		}

		var counters *CUPTIStallCounters
		if cfg.CUPTIProfiler != nil {
			c, profErr := cfg.CUPTIProfiler.Profile(ctx, cand, rec)
			if profErr != nil {
				if !cfg.ContinueOnError {
					return report, fmt.Errorf("climb: cupti profile turn %d (%s): %w", turn, name, profErr)
				}
			} else {
				counters = &c
			}
		}

		prevTau := report.BestTauMs
		if prevTau == 0 {
			prevTau = rec.Baseline.TauMsPerTok
		}
		baselineUS := prevTau * 1000.0
		candidateUS := rec.Candidate.TauMsPerTok * 1000.0
		if counters != nil && counters.LatencyUS > 0 {
			candidateUS = counters.LatencyUS
		}

		speedupPct, reward, qualified := AntiOutlierSpeedupReward(baselineUS, candidateUS, minSpeedupPct)

		kept := false
		parentID := lastWinnerID
		if len(stones) > 0 && parentID == "" {
			parentID = stones[0].ID
		}

		switch rec.Status {
		case enginekit.HotReloadApplied:
			if qualified {
				kept = true
				report.KeptRungs++
				report.BestGeneration = rec.Generation
				if rec.Candidate.TauMsPerTok > 0 && (report.BestTauMs == 0 || rec.Candidate.TauMsPerTok < report.BestTauMs) {
					report.BestTauMs = rec.Candidate.TauMsPerTok
				}
				kernelAfter := cand.KernelName
				if kernelAfter == "" {
					kernelAfter = name
				}
				var cVal CUPTIStallCounters
				if counters != nil {
					cVal = *counters
				} else {
					cVal.RegCount = cand.RegCount
					cVal.LocalMemBytes = cand.LocalSizeBytes
					cVal.LatencyUS = candidateUS
				}
				entryID := fmt.Sprintf("turn-%d-%s", turn, name)
				fixSummary := hypothesis
				if fixSummary == "" {
					fixSummary = rec.Reason
				}
				if fixSummary == "" {
					fixSummary = name
				}
				archive.Insert(MAPElitesEntry{
					ID:             entryID,
					ParentID:       parentID,
					Turn:           turn,
					Candidate:      cand,
					Counters:       cVal,
					BaselineUS:     baselineUS,
					CandidateUS:    candidateUS,
					SpeedupPct:     speedupPct,
					Reward:         reward,
					Qualified:      true,
					KernelBefore:   prevKernel,
					KernelAfter:    kernelAfter,
					BeforeSASSOrIR: splitDisasmLines(prevDisasm),
					AfterSASSOrIR:  splitDisasmLines(cand.Disasm),
					Backend:        backend,
					FixSummary:     fixSummary,
					BitExactSafe:   !rec.Parity.Checked || rec.Parity.Passed,
					ProvenanceTag:  "hotreload-multiturn-cupti-rl",
					SourceRef:      cand.SourcePath,
				})
				lastWinnerID = entryID
				prevKernel = kernelAfter
				prevDisasm = cand.Disasm
			} else {
				report.RejectedRungs++
			}
		case enginekit.HotReloadRejected:
			report.RejectedRungs++
		case enginekit.HotReloadRolledBack:
			report.RolledBackRungs++
		}

		report.Rungs = append(report.Rungs, HotReloadRungResult{
			Rung:    turn,
			Name:    name,
			Receipt: rec,
			Kept:    kept,
		})
		history = append(history, RefinementTurn{
			Turn:            turn,
			CandidateName:   name,
			Hypothesis:      hypothesis,
			Status:          string(rec.Status),
			Reason:          rec.Reason,
			BaselineUS:      baselineUS,
			CandidateUS:     candidateUS,
			SpeedupPct:      speedupPct,
			Reward:          reward,
			Qualified:       qualified,
			Counters:        counters,
			SteppingStoneID: parentID,
		})
	}

	report.EvalWallMs = float64(time.Since(evalStart).Nanoseconds()) / 1e6
	if cfg.WinnerPairSink != nil && archive.Len() > 0 {
		if _, err := archive.ExportWinners(ctx, cfg.WinnerPairSink); err != nil {
			return report, fmt.Errorf("climb: export map-elites winners: %w", err)
		}
	}
	finalizeClimbMetrics(&report, len(report.Rungs), totalStart)
	return report, nil
}
