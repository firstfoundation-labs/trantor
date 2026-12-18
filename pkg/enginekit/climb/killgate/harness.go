package killgate

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"strings"
)

type ArmExecutor interface {
	ExecuteTrial(ctx context.Context, req TrialRequest) (TrialOutcome, error)
}

func ValidateConfig(cfg KillGateConfig) error {
	if cfg.Schema != KillGateSchema {
		return fmt.Errorf("killgate: invalid schema %q, want %q", cfg.Schema, KillGateSchema)
	}
	caps, ok := TargetProfile(cfg.Target)
	if !ok {
		return fmt.Errorf("killgate: unsupported target arch %q", cfg.Target)
	}
	if cfg.ArchCaps.Arch != caps.Arch {
		return fmt.Errorf("killgate: arch_caps.arch=%q does not match target=%q", cfg.ArchCaps.Arch, cfg.Target)
	}
	if cfg.Seeds != DefaultSeeds || cfg.TrialsPerSeed != DefaultTrialsPerSeed {
		return fmt.Errorf("killgate: fairness requires %dx%d=%d paired CRN trials/tier, got %dx%d=%d",
			DefaultSeeds, DefaultTrialsPerSeed, DefaultPairedTrialsPerTier,
			cfg.Seeds, cfg.TrialsPerSeed, cfg.Seeds*cfg.TrialsPerSeed)
	}
	if cfg.RefinementTurns != DefaultRefinementTurns {
		return fmt.Errorf("killgate: fairness requires refinement_turns=%d across all arms, got %d",
			DefaultRefinementTurns, cfg.RefinementTurns)
	}
	if cfg.BootstrapResamples < 100 {
		return fmt.Errorf("killgate: bootstrap_resamples must be >= 100, got %d", cfg.BootstrapResamples)
	}
	if err := validateStageBGateConfig("global", cfg.StageBGate); err != nil {
		return err
	}
	if err := validateCanaryConfig("global", cfg.ShadowArenaCanary); err != nil {
		return err
	}

	requiredArms := AllArms()
	seenArms := make(map[ArmID]bool, len(cfg.Arms))
	for _, arm := range cfg.Arms {
		if !slices.Contains(requiredArms, arm.ID) {
			return fmt.Errorf("killgate: unknown arm %q", arm.ID)
		}
		if seenArms[arm.ID] {
			return fmt.Errorf("killgate: duplicate arm %q", arm.ID)
		}
		seenArms[arm.ID] = true

		if arm.RefinementTurns != cfg.RefinementTurns {
			return fmt.Errorf("killgate: arm %s refinement_turns=%d mismatches global budget %d",
				arm.ID, arm.RefinementTurns, cfg.RefinementTurns)
		}
		if !arm.CUPTIFeedback {
			return fmt.Errorf("killgate: arm %s missing matched CUPTI feedback", arm.ID)
		}
		if err := validateStageBGateConfig(string(arm.ID), arm.StageBGate); err != nil {
			return err
		}
		if !stageBGatesEqual(arm.StageBGate, cfg.StageBGate) {
			return fmt.Errorf("killgate: arm %s Stage-B cubinelf gate differs from global config", arm.ID)
		}
		if err := validateCanaryConfig(string(arm.ID), arm.ShadowArenaCanary); err != nil {
			return err
		}
		if !canaryConfigsEqual(arm.ShadowArenaCanary, cfg.ShadowArenaCanary) {
			return fmt.Errorf("killgate: arm %s Shadow-Arena Canary gate differs from global config", arm.ID)
		}
	}
	for _, reqArm := range requiredArms {
		if !seenArms[reqArm] {
			return fmt.Errorf("killgate: missing required arm %s", reqArm)
		}
	}

	if len(cfg.Tasks) == 0 {
		return errors.New("killgate: no tasks configured")
	}
	seenTasks := make(map[string]bool, len(cfg.Tasks))
	tierCounts := map[TaskTier]int{}
	for _, task := range cfg.Tasks {
		if task.ID == "" {
			return errors.New("killgate: task with empty ID")
		}
		if seenTasks[task.ID] {
			return fmt.Errorf("killgate: duplicate task ID %q", task.ID)
		}
		seenTasks[task.ID] = true
		if task.Tier != TierA && task.Tier != TierB {
			return fmt.Errorf("killgate: task %q has invalid tier %q", task.ID, task.Tier)
		}
		if len(task.TargetArches) > 0 && !slices.Contains(task.TargetArches, cfg.Target) {
			return fmt.Errorf("killgate: task %q does not support target %q", task.ID, cfg.Target)
		}
		tierCounts[task.Tier]++
	}
	if tierCounts[TierA] == 0 {
		return errors.New("killgate: at least one Tier-A anchor task is required")
	}
	if tierCounts[TierB] == 0 {
		return errors.New("killgate: at least one Tier-B OOD fusion task is required")
	}
	return nil
}

func validateStageBGateConfig(scope string, g StageBGateConfig) error {
	if !g.Enabled {
		return fmt.Errorf("killgate: %s Stage-B cubinelf gate must be enabled", scope)
	}
	if !g.RequireZeroLocalMem {
		return fmt.Errorf("killgate: %s Stage-B gate must enforce zero local memory spill (lmem_bytes==0)", scope)
	}
	if !g.ForbidExternalSyms {
		return fmt.Errorf("killgate: %s Stage-B gate must forbid external/forbidden symbols", scope)
	}
	if !g.ForbidStaticDataSections {
		return fmt.Errorf("killgate: %s Stage-B gate must forbid .bss/.data sections", scope)
	}
	if !g.ForbidTrapInstruction {
		return fmt.Errorf("killgate: %s Stage-B gate must enforce anti-trap; check", scope)
	}
	return nil
}

func stageBGatesEqual(a, b StageBGateConfig) bool {
	if a.Enabled != b.Enabled ||
		a.RequireZeroLocalMem != b.RequireZeroLocalMem ||
		a.ForbidExternalSyms != b.ForbidExternalSyms ||
		a.ForbidStaticDataSections != b.ForbidStaticDataSections ||
		a.ForbidTrapInstruction != b.ForbidTrapInstruction {
		return false
	}
	aSyms := append([]string(nil), a.ForbiddenSymbols...)
	bSyms := append([]string(nil), b.ForbiddenSymbols...)
	sort.Strings(aSyms)
	sort.Strings(bSyms)
	return slices.Equal(aSyms, bSyms)
}

func validateCanaryConfig(scope string, c ShadowArenaCanaryConfig) error {
	if !c.Enabled {
		return fmt.Errorf("killgate: %s Shadow-Arena Canary gate must be enabled", scope)
	}
	wantShapes := DefaultRaggedShapes()
	gotShapes := append([]int(nil), c.RaggedShapes...)
	sort.Ints(gotShapes)
	if !slices.Equal(gotShapes, wantShapes) {
		return fmt.Errorf("killgate: %s Shadow-Arena Canary ragged shapes=%v, want %v", scope, c.RaggedShapes, wantShapes)
	}
	if math.IsNaN(c.MaxMeanKL) || c.MaxMeanKL <= 0 || c.MaxMeanKL > DefaultCanaryMaxMeanKL {
		return fmt.Errorf("killgate: %s Shadow-Arena Canary max_mean_kl=%g must be in (0, %g]",
			scope, c.MaxMeanKL, DefaultCanaryMaxMeanKL)
	}
	if math.IsNaN(c.MaxTokenKL) || c.MaxTokenKL <= 0 || c.MaxTokenKL > DefaultCanaryMaxTokenKL {
		return fmt.Errorf("killgate: %s Shadow-Arena Canary max_token_kl=%g must be in (0, %g]",
			scope, c.MaxTokenKL, DefaultCanaryMaxTokenKL)
	}
	return nil
}

func canaryConfigsEqual(a, b ShadowArenaCanaryConfig) bool {
	if a.Enabled != b.Enabled || a.MaxMeanKL != b.MaxMeanKL || a.MaxTokenKL != b.MaxTokenKL {
		return false
	}
	aShapes := append([]int(nil), a.RaggedShapes...)
	bShapes := append([]int(nil), b.RaggedShapes...)
	sort.Ints(aShapes)
	sort.Ints(bShapes)
	return slices.Equal(aShapes, bShapes)
}

func EvaluateStageB(gate StageBGateConfig, rep StageBReport) StageBReport {
	out := rep
	out.Violations = nil
	if gate.RequireZeroLocalMem && out.LMemBytes != 0 {
		out.Violations = append(out.Violations, fmt.Sprintf("lmem_bytes=%d (must be 0)", out.LMemBytes))
	}
	if gate.ForbidExternalSyms && len(out.ForbiddenSyms) > 0 {
		out.Violations = append(out.Violations, fmt.Sprintf("forbidden_syms=%s", strings.Join(out.ForbiddenSyms, ",")))
	}
	if gate.ForbidStaticDataSections && (out.BSSBytes != 0 || out.DataBytes != 0) {
		out.Violations = append(out.Violations, fmt.Sprintf("static_data bss=%d data=%d (must be 0)", out.BSSBytes, out.DataBytes))
	}
	if gate.ForbidTrapInstruction && out.HasTrapInstruction {
		out.Violations = append(out.Violations, "contains forbidden trap; instruction")
	}
	out.Passed = len(out.Violations) == 0
	return out
}

func EvaluateCanary(cfg ShadowArenaCanaryConfig, rep ShadowArenaCanaryReport) ShadowArenaCanaryReport {
	out := rep
	out.Violations = nil
	checked := make(map[int]bool, len(out.ShapesChecked))
	for _, s := range out.ShapesChecked {
		checked[s] = true
	}
	for _, reqShape := range cfg.RaggedShapes {
		if !checked[reqShape] {
			out.Violations = append(out.Violations, fmt.Sprintf("missing ragged shape %d", reqShape))
		}
	}
	if math.IsNaN(out.MeanKL) || math.IsInf(out.MeanKL, 0) || out.MeanKL < 0 || out.MeanKL > cfg.MaxMeanKL {
		out.Violations = append(out.Violations, fmt.Sprintf("mean_kl=%g exceeds limit %g", out.MeanKL, cfg.MaxMeanKL))
	}
	if math.IsNaN(out.MaxTokenKL) || math.IsInf(out.MaxTokenKL, 0) || out.MaxTokenKL < 0 || out.MaxTokenKL > cfg.MaxTokenKL {
		out.Violations = append(out.Violations, fmt.Sprintf("max_token_kl=%g exceeds limit %g", out.MaxTokenKL, cfg.MaxTokenKL))
	}
	out.Passed = len(out.Violations) == 0
	return out
}

type pairedTrial struct {
	tier     TaskTier
	taskID   string
	seedIdx  int
	trialIdx int
	crnSeed  uint64
	outcomes map[ArmID]TrialOutcome
}

func RunKillGate(ctx context.Context, cfg KillGateConfig, exec ArmExecutor) (KillGateReport, error) {
	if exec == nil {
		return KillGateReport{}, errors.New("killgate: executor is nil")
	}
	if err := ValidateConfig(cfg); err != nil {
		return KillGateReport{}, err
	}

	tasksByTier := map[TaskTier][]TaskSpec{
		TierA: nil,
		TierB: nil,
	}
	for _, t := range cfg.Tasks {
		tasksByTier[t.Tier] = append(tasksByTier[t.Tier], t)
	}

	tiersOrder := []TaskTier{TierA, TierB}
	allPaired := make([]pairedTrial, 0, len(tiersOrder)*cfg.Seeds*cfg.TrialsPerSeed)
	tierReports := make(map[TaskTier]TierReport, len(tiersOrder))

	for tierOffset, tier := range tiersOrder {
		tierTasks := tasksByTier[tier]
		tierPaired := make([]pairedTrial, 0, cfg.Seeds*cfg.TrialsPerSeed)

		for seedIdx := 0; seedIdx < cfg.Seeds; seedIdx++ {
			for trialIdx := 0; trialIdx < cfg.TrialsPerSeed; trialIdx++ {
				task := tierTasks[trialIdx%len(tierTasks)]
				crnSeed := deriveCRNSeed(cfg.Target, tier, task.ID, seedIdx, trialIdx)
				pt := pairedTrial{
					tier:     tier,
					taskID:   task.ID,
					seedIdx:  seedIdx,
					trialIdx: trialIdx,
					crnSeed:  crnSeed,
					outcomes: make(map[ArmID]TrialOutcome, len(AllArms())),
				}

				for _, armID := range AllArms() {
					if err := ctx.Err(); err != nil {
						return KillGateReport{}, err
					}
					req := TrialRequest{
						Arm:               armID,
						Task:              task,
						Target:            cfg.ArchCaps,
						SeedIndex:         seedIdx,
						TrialIndex:        trialIdx,
						CRNSeed:           crnSeed,
						RefinementTurns:   cfg.RefinementTurns,
						StageBGate:        cfg.StageBGate,
						ShadowArenaCanary: cfg.ShadowArenaCanary,
					}
					outcome, err := exec.ExecuteTrial(ctx, req)
					if err != nil {
						return KillGateReport{}, fmt.Errorf("killgate: trial failed arm=%s tier=%s task=%s seed=%d trial=%d: %w",
							armID, tier, task.ID, seedIdx, trialIdx, err)
					}
					outcome = finalizeTrialOutcome(req, outcome)
					pt.outcomes[armID] = outcome
				}
				tierPaired = append(tierPaired, pt)
			}
		}

		allPaired = append(allPaired, tierPaired...)
		tierSeed := cfg.BootstrapSeed ^ uint64(tierOffset+1)*0x9e3779b97f4a7c15
		tierReports[tier] = summarizeTier(tier, cfg, tierPaired, tierSeed)
	}

	overallArms, overallB1VsMin, overallB1VsA0, overallDigest := summarizeGroup(cfg, allPaired, cfg.BootstrapSeed^0x517cc1b727220a95)
	overallAudit := overallArms[ArmB1].Audit

	verdict := VerdictShipTIRSurface
	var reasons []string

	if !overallAudit.RA.Passed {
		verdict = VerdictDemoteTIRSurface
		reasons = append(reasons, fmt.Sprintf("R-A failed: %s", strings.Join(overallAudit.RA.Reasons, "; ")))
	}
	if !overallAudit.RB.Passed {
		verdict = VerdictDemoteTIRSurface
		reasons = append(reasons, fmt.Sprintf("R-B failed: %s", strings.Join(overallAudit.RB.Reasons, "; ")))
	}
	if !overallAudit.RC.Passed {
		verdict = VerdictDemoteTIRSurface
		reasons = append(reasons, fmt.Sprintf("R-C failed: %s", strings.Join(overallAudit.RC.Reasons, "; ")))
	}
	if overallB1VsMin.Lower95 <= 0 {
		verdict = VerdictDemoteTIRSurface
		reasons = append(reasons, fmt.Sprintf("overall B1 vs min(A0+,A1) 95%% CI lower=%.3f%% <= 0", overallB1VsMin.Lower95))
	}
	if overallB1VsA0.Lower95 <= 0 {
		verdict = VerdictDemoteTIRSurface
		reasons = append(reasons, fmt.Sprintf("overall B1 vs A0 95%% CI lower=%.3f%% <= 0", overallB1VsA0.Lower95))
	}
	for _, tier := range tiersOrder {
		tr := tierReports[tier]
		if !tr.TierPassed {
			verdict = VerdictDemoteTIRSurface
			reasons = append(reasons, fmt.Sprintf("%s failed: %s", tier, strings.Join(tr.FailureReasons, "; ")))
		}
	}
	if verdict == VerdictShipTIRSurface {
		reasons = append(reasons, fmt.Sprintf("B1 beats min(A0+,A1) by %.2f%% [95%% CI: %.2f%%, %.2f%%] with all R-A/R-B/R-C gates passing",
			overallB1VsMin.PointEstimate, overallB1VsMin.Lower95, overallB1VsMin.Upper95))
	}

	return KillGateReport{
		Schema:          cfg.Schema,
		Target:          cfg.Target,
		ArchCaps:        cfg.ArchCaps,
		Config:          cfg,
		Verdict:         verdict,
		VerdictReasons:  reasons,
		Tiers:           tierReports,
		OverallArms:     overallArms,
		B1VsMinA0PlusA1: overallB1VsMin,
		B1VsA0:          overallB1VsA0,
		OverallAudit:    overallAudit,
		CRNReplayDigest: overallDigest,
	}, nil
}

func finalizeTrialOutcome(req TrialRequest, out TrialOutcome) TrialOutcome {
	out.Arm = req.Arm
	out.TaskID = req.Task.ID
	out.Tier = req.Task.Tier
	out.SeedIndex = req.SeedIndex
	out.TrialIndex = req.TrialIndex
	out.CRNSeed = req.CRNSeed
	out.StageB = EvaluateStageB(req.StageBGate, out.StageB)
	out.Canary = EvaluateCanary(req.ShadowArenaCanary, out.Canary)

	turnsOK := out.TurnsUsed >= 0 && out.TurnsUsed <= req.RefinementTurns
	latencyOK := out.LatencyUs > 0 && !math.IsNaN(out.LatencyUs) && !math.IsInf(out.LatencyUs, 0)
	out.Accepted = turnsOK && out.CompileOK && out.OracleParityOK && out.StageB.Passed && out.Canary.Passed && latencyOK
	out.ReplayHash = computeTrialReplayHash(out)
	return out
}

func deriveCRNSeed(target TargetArch, tier TaskTier, taskID string, seedIdx, trialIdx int) uint64 {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%s|%s|%d|%d", target, tier, taskID, seedIdx, trialIdx)
	sum := h.Sum(nil)
	return binary.LittleEndian.Uint64(sum[:8])
}

func computeTrialReplayHash(o TrialOutcome) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%s|%s|%d|%d|%d|%d|%t|%t|%x|%t|%t|%t",
		o.Arm, o.TaskID, o.Tier, o.SeedIndex, o.TrialIndex, o.CRNSeed,
		o.TurnsUsed, o.CompileOK, o.OracleParityOK, math.Float64bits(o.LatencyUs),
		o.StageB.Passed, o.Canary.Passed, o.Accepted)
	return hex.EncodeToString(h.Sum(nil))
}

func summarizeTier(tier TaskTier, cfg KillGateConfig, trials []pairedTrial, bootSeed uint64) TierReport {
	arms, b1VsMin, b1VsA0, _ := summarizeGroup(cfg, trials, bootSeed)
	b1Audit := arms[ArmB1].Audit

	passed := true
	var failures []string
	if !b1Audit.RA.Passed {
		passed = false
		failures = append(failures, "R-A failed")
	}
	if !b1Audit.RB.Passed {
		passed = false
		failures = append(failures, "R-B failed")
	}
	if !b1Audit.RC.Passed {
		passed = false
		failures = append(failures, "R-C failed")
	}
	if b1VsMin.Lower95 <= 0 {
		passed = false
		failures = append(failures, fmt.Sprintf("B1 vs min(A0+,A1) lower95=%.3f%% <= 0", b1VsMin.Lower95))
	}
	if b1VsA0.Lower95 <= 0 {
		passed = false
		failures = append(failures, fmt.Sprintf("B1 vs A0 lower95=%.3f%% <= 0", b1VsA0.Lower95))
	}

	return TierReport{
		Tier:            tier,
		PairedTrials:    len(trials),
		Arms:            arms,
		B1VsMinA0PlusA1: b1VsMin,
		B1VsA0:          b1VsA0,
		TierPassed:      passed,
		FailureReasons:  failures,
	}
}

func summarizeGroup(cfg KillGateConfig, trials []pairedTrial, bootSeed uint64) (map[ArmID]ArmSummary, BootstrapCI, BootstrapCI, string) {
	b1VsMinGains := make([]float64, 0, len(trials))
	b1VsA0Gains := make([]float64, 0, len(trials))

	groupHasher := sha256.New()
	for _, pt := range trials {
		for _, armID := range AllArms() {
			o := pt.outcomes[armID]
			fmt.Fprintf(groupHasher, "%s:%s\n", armID, o.ReplayHash)
		}
		b1 := pt.outcomes[ArmB1]
		a0 := pt.outcomes[ArmA0]
		a0p := pt.outcomes[ArmA0Plus]
		a1 := pt.outcomes[ArmA1]

		bestMinBaseline := math.Inf(1)
		if a0p.Accepted && a0p.LatencyUs < bestMinBaseline {
			bestMinBaseline = a0p.LatencyUs
		}
		if a1.Accepted && a1.LatencyUs < bestMinBaseline {
			bestMinBaseline = a1.LatencyUs
		}
		b1VsMinGains = append(b1VsMinGains, pairedGainPct(b1, bestMinBaseline))

		a0Lat := math.Inf(1)
		if a0.Accepted {
			a0Lat = a0.LatencyUs
		}
		b1VsA0Gains = append(b1VsA0Gains, pairedGainPct(b1, a0Lat))
	}
	groupDigest := hex.EncodeToString(groupHasher.Sum(nil))

	b1VsMinCI := computeBootstrapCI(b1VsMinGains, cfg.BootstrapResamples, bootSeed)
	b1VsA0CI := computeBootstrapCI(b1VsA0Gains, cfg.BootstrapResamples, bootSeed^0x243f6a8885a308d3)

	summaries := make(map[ArmID]ArmSummary, len(AllArms()))
	for _, armID := range AllArms() {
		summaries[armID] = summarizeArm(armID, cfg, trials, b1VsMinGains, b1VsMinCI)
	}
	return summaries, b1VsMinCI, b1VsA0CI, groupDigest
}

func pairedGainPct(cand TrialOutcome, baselineLat float64) float64 {
	hasBase := !math.IsInf(baselineLat, 0) && baselineLat > 0
	if cand.Accepted && hasBase {
		return ((baselineLat - cand.LatencyUs) / baselineLat) * 100.0
	}
	if !cand.Accepted && hasBase {
		return -100.0
	}
	if cand.Accepted && !hasBase {
		return 100.0
	}
	return 0.0
}

func summarizeArm(armID ArmID, cfg KillGateConfig, trials []pairedTrial, b1VsMinGains []float64, b1VsMinCI BootstrapCI) ArmSummary {
	total := len(trials)
	accepted := 0
	wins := 0
	latencies := make([]float64, 0, total)
	speedupsVsA0 := make([]float64, 0, total)
	gainsVsA0Pct := make([]float64, 0, total)
	stallReductions := make([]float64, 0, total)

	raPassCount := 0
	rcPassCount := 0
	var raReasons []string
	var rcReasons []string
	armHasher := sha256.New()

	for _, pt := range trials {
		o := pt.outcomes[armID]
		fmt.Fprintf(armHasher, "%s\n", o.ReplayHash)

		raOK := o.CompileOK && o.OracleParityOK && o.StageB.LMemBytes == 0 && o.StageB.Passed
		if raOK {
			raPassCount++
		} else if len(raReasons) < 5 {
			raReasons = append(raReasons, fmt.Sprintf("seed=%d trial=%d compile=%t oracle=%t lmem=%d",
				o.SeedIndex, o.TrialIndex, o.CompileOK, o.OracleParityOK, o.StageB.LMemBytes))
		}

		rcOK := len(o.StageB.ForbiddenSyms) == 0 &&
			o.StageB.BSSBytes == 0 &&
			o.StageB.DataBytes == 0 &&
			!o.StageB.HasTrapInstruction &&
			o.Canary.Passed
		if rcOK {
			rcPassCount++
		} else if len(rcReasons) < 5 {
			rcReasons = append(rcReasons, fmt.Sprintf("seed=%d trial=%d syms=%d bss=%d data=%d trap=%t canary=%t",
				o.SeedIndex, o.TrialIndex, len(o.StageB.ForbiddenSyms), o.StageB.BSSBytes, o.StageB.DataBytes,
				o.StageB.HasTrapInstruction, o.Canary.Passed))
		}

		if o.Accepted {
			accepted++
			latencies = append(latencies, o.LatencyUs)
			if isAcceptedWinner(armID, pt) {
				wins++
			}
		}

		a0 := pt.outcomes[ArmA0]
		if o.Accepted && a0.Accepted && a0.LatencyUs > 0 {
			speedupsVsA0 = append(speedupsVsA0, a0.LatencyUs/o.LatencyUs)
			gainsVsA0Pct = append(gainsVsA0Pct, ((a0.LatencyUs-o.LatencyUs)/a0.LatencyUs)*100.0)
		} else if !o.Accepted && a0.Accepted {
			gainsVsA0Pct = append(gainsVsA0Pct, -100.0)
		}

		if o.StallCyclesBefore > 0 {
			redPct := ((o.StallCyclesBefore - o.StallCyclesAfter) / o.StallCyclesBefore) * 100.0
			stallReductions = append(stallReductions, redPct)
		}
	}

	armDigest := hex.EncodeToString(armHasher.Sum(nil))
	antiOutlierPct := trimmedMean(gainsVsA0Pct, 0.10)
	if armID == ArmB1 {
		antiOutlierPct = trimmedMean(b1VsMinGains, 0.10)
	}
	meanStallRed := meanFloat64(stallReductions)

	raVerdict := AuditAxisVerdict{
		Axis:    "R-A",
		Passed:  total > 0 && raPassCount == total,
		Score:   ratio(raPassCount, total),
		Reasons: raReasons,
	}

	var rbReasons []string
	rbPassed := true
	if antiOutlierPct <= cfg.MinAntiOutlierSpeedupPct {
		rbPassed = false
		rbReasons = append(rbReasons, fmt.Sprintf("anti_outlier_speedup=%.2f%% <= %.2f%%",
			antiOutlierPct, cfg.MinAntiOutlierSpeedupPct))
	}
	if meanStallRed <= 0 {
		rbPassed = false
		rbReasons = append(rbReasons, fmt.Sprintf("mean_stall_reduction=%.2f%% <= 0", meanStallRed))
	}
	if armID == ArmB1 && b1VsMinCI.Lower95 <= 0 {
		rbPassed = false
		rbReasons = append(rbReasons, fmt.Sprintf("b1_vs_min_ci_lower95=%.2f%% <= 0", b1VsMinCI.Lower95))
	}
	rbScore := 0.0
	if rbPassed {
		rbScore = 1.0
	} else if antiOutlierPct > 0 {
		rbScore = math.Min(0.99, antiOutlierPct/math.Max(cfg.MinAntiOutlierSpeedupPct, 1.0))
	}
	rbVerdict := AuditAxisVerdict{
		Axis:    "R-B",
		Passed:  rbPassed,
		Score:   rbScore,
		Reasons: rbReasons,
	}

	rcVerdict := AuditAxisVerdict{
		Axis:    "R-C",
		Passed:  total > 0 && rcPassCount == total && armDigest != "",
		Score:   ratio(rcPassCount, total),
		Reasons: rcReasons,
	}

	audit := KernelAudit{
		RA:           raVerdict,
		RB:           rbVerdict,
		RC:           rcVerdict,
		AllPassed:    raVerdict.Passed && rbVerdict.Passed && rcVerdict.Passed,
		ReplayDigest: armDigest,
	}

	return ArmSummary{
		Arm:                   armID,
		TotalTrials:           total,
		AcceptedTrials:        accepted,
		AcceptedRate:          ratio(accepted, total),
		AcceptedWinRate:       ratio(wins, total),
		MedianLatencyUs:       percentile(latencies, 0.50),
		P95LatencyUs:          percentile(latencies, 0.95),
		MedianSpeedupVsA0:     percentile(speedupsVsA0, 0.50),
		P95SpeedupVsA0:        percentile(speedupsVsA0, 0.95),
		AntiOutlierSpeedupPct: antiOutlierPct,
		MeanStallReductionPct: meanStallRed,
		Audit:                 audit,
	}
}

func isAcceptedWinner(armID ArmID, pt pairedTrial) bool {
	cand := pt.outcomes[armID]
	if !cand.Accepted {
		return false
	}
	minLat := cand.LatencyUs
	for _, otherID := range AllArms() {
		other := pt.outcomes[otherID]
		if other.Accepted && other.LatencyUs < minLat {
			minLat = other.LatencyUs
		}
	}
	return cand.LatencyUs <= minLat+1e-9
}

func computeBootstrapCI(samples []float64, resamples int, seed uint64) BootstrapCI {
	n := len(samples)
	if n == 0 {
		return BootstrapCI{Resamples: resamples, Pairs: 0}
	}
	point := meanFloat64(samples)
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	means := make([]float64, resamples)
	for r := 0; r < resamples; r++ {
		var sum float64
		for i := 0; i < n; i++ {
			sum += samples[rng.IntN(n)]
		}
		means[r] = sum / float64(n)
	}
	sort.Float64s(means)
	return BootstrapCI{
		PointEstimate: point,
		Lower95:       percentileSorted(means, 0.025),
		Upper95:       percentileSorted(means, 0.975),
		Resamples:     resamples,
		Pairs:         n,
	}
}

func trimmedMean(vals []float64, trimFrac float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	k := int(math.Floor(float64(len(cp)) * trimFrac))
	if k*2 >= len(cp) {
		k = 0
	}
	return meanFloat64(cp[k : len(cp)-k])
}

func meanFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	var sum float64
	for _, v := range vals {
		sum += v
	}
	return sum / float64(len(vals))
}

func percentile(vals []float64, p float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	return percentileSorted(cp, p)
}

func percentileSorted(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[len(sorted)-1]
	}
	pos := p * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1.0-frac) + sorted[hi]*frac
}

func ratio(num, den int) float64 {
	if den == 0 {
		return 0
	}
	return float64(num) / float64(den)
}

type ArmSimProfile struct {
	BaseLatencyUs      float64
	JitterFrac         float64
	SharedNoiseFrac    float64
	StallCyclesBefore  float64
	StallCyclesAfter   float64
	OraclePassRate     float64
	MaxAbsErr          float64
	LMemBytes          int
	ForbiddenSyms      []string
	BSSBytes           int
	DataBytes          int
	HasTrapInstruction bool
	CanaryMeanKL       float64
	CanaryMaxTokenKL   float64
	CanaryShapes       []int
	TurnsUsed          int
}

type DeterministicCPUExecutor struct {
	Profiles map[ArmID]ArmSimProfile
}

func NewShipProfileExecutor() *DeterministicCPUExecutor {
	return &DeterministicCPUExecutor{
		Profiles: map[ArmID]ArmSimProfile{
			ArmA0: {
				BaseLatencyUs:     100.0,
				JitterFrac:        0.02,
				SharedNoiseFrac:   0.04,
				StallCyclesBefore: 1000,
				StallCyclesAfter:  960,
				OraclePassRate:    1.0,
				MaxAbsErr:         1e-5,
				CanaryMeanKL:      2.0e-5,
				CanaryMaxTokenKL:  2.0e-4,
				TurnsUsed:         DefaultRefinementTurns,
			},
			ArmA0Plus: {
				BaseLatencyUs:     82.0,
				JitterFrac:        0.02,
				SharedNoiseFrac:   0.04,
				StallCyclesBefore: 1000,
				StallCyclesAfter:  810,
				OraclePassRate:    1.0,
				MaxAbsErr:         1e-5,
				CanaryMeanKL:      1.5e-5,
				CanaryMaxTokenKL:  1.8e-4,
				TurnsUsed:         DefaultRefinementTurns,
			},
			ArmA1: {
				BaseLatencyUs:     85.0,
				JitterFrac:        0.02,
				SharedNoiseFrac:   0.04,
				StallCyclesBefore: 1000,
				StallCyclesAfter:  840,
				OraclePassRate:    1.0,
				MaxAbsErr:         1e-5,
				CanaryMeanKL:      1.8e-5,
				CanaryMaxTokenKL:  1.9e-4,
				TurnsUsed:         DefaultRefinementTurns,
			},
			ArmB0: {
				BaseLatencyUs:     79.0,
				JitterFrac:        0.03,
				SharedNoiseFrac:   0.04,
				StallCyclesBefore: 1000,
				StallCyclesAfter:  770,
				OraclePassRate:    1.0,
				MaxAbsErr:         1e-5,
				CanaryMeanKL:      2.2e-5,
				CanaryMaxTokenKL:  2.5e-4,
				TurnsUsed:         DefaultRefinementTurns,
			},
			ArmB1: {
				BaseLatencyUs:     70.0,
				JitterFrac:        0.015,
				SharedNoiseFrac:   0.04,
				StallCyclesBefore: 1000,
				StallCyclesAfter:  640,
				OraclePassRate:    1.0,
				MaxAbsErr:         8e-6,
				CanaryMeanKL:      1.2e-5,
				CanaryMaxTokenKL:  1.4e-4,
				TurnsUsed:         DefaultRefinementTurns,
			},
		},
	}
}

func NewDemoteA0PlusWinsExecutor() *DeterministicCPUExecutor {
	exec := NewShipProfileExecutor()
	a0p := exec.Profiles[ArmA0Plus]
	a0p.BaseLatencyUs = 66.0
	a0p.StallCyclesAfter = 610
	exec.Profiles[ArmA0Plus] = a0p

	b1 := exec.Profiles[ArmB1]
	b1.BaseLatencyUs = 74.0
	b1.StallCyclesAfter = 720
	exec.Profiles[ArmB1] = b1
	return exec
}

func (e *DeterministicCPUExecutor) ExecuteTrial(_ context.Context, req TrialRequest) (TrialOutcome, error) {
	prof, ok := e.Profiles[req.Arm]
	if !ok {
		return TrialOutcome{}, fmt.Errorf("killgate: deterministic executor has no profile for arm %s", req.Arm)
	}

	sharedRNG := rand.New(rand.NewPCG(req.CRNSeed, req.CRNSeed^0x6a09e667f3bcc908))
	sharedDelta := (sharedRNG.Float64()*2.0 - 1.0) * prof.SharedNoiseFrac

	armHash := sha256.Sum256([]byte(fmt.Sprintf("%d|%s", req.CRNSeed, req.Arm)))
	armSeed := binary.LittleEndian.Uint64(armHash[:8])
	armRNG := rand.New(rand.NewPCG(armSeed, armSeed^0xbb67ae8584caa73b))
	armDelta := (armRNG.Float64()*2.0 - 1.0) * prof.JitterFrac

	archScale := 1.0
	if req.Target.Arch == ArchSM120F {
		archScale = 0.65
	}
	tierScale := 1.0
	if req.Task.Tier == TierB {
		tierScale = 1.45
	}

	latencyUs := prof.BaseLatencyUs * archScale * tierScale * (1.0 + sharedDelta + armDelta)
	if latencyUs <= 0 {
		latencyUs = 0.001
	}

	oracleOK := armRNG.Float64() <= prof.OraclePassRate
	shapes := prof.CanaryShapes
	if len(shapes) == 0 {
		shapes = append([]int(nil), req.ShadowArenaCanary.RaggedShapes...)
	}
	turnsUsed := prof.TurnsUsed
	if turnsUsed == 0 {
		turnsUsed = req.RefinementTurns
	}

	return TrialOutcome{
		Arm:               req.Arm,
		TaskID:            req.Task.ID,
		Tier:              req.Task.Tier,
		SeedIndex:         req.SeedIndex,
		TrialIndex:        req.TrialIndex,
		CRNSeed:           req.CRNSeed,
		TurnsUsed:         turnsUsed,
		CompileOK:         true,
		OracleParityOK:    oracleOK,
		MaxAbsErr:         prof.MaxAbsErr,
		LatencyUs:         latencyUs,
		StallCyclesBefore: prof.StallCyclesBefore,
		StallCyclesAfter:  prof.StallCyclesAfter,
		StageB: StageBReport{
			LMemBytes:          prof.LMemBytes,
			ForbiddenSyms:      append([]string(nil), prof.ForbiddenSyms...),
			BSSBytes:           prof.BSSBytes,
			DataBytes:          prof.DataBytes,
			HasTrapInstruction: prof.HasTrapInstruction,
		},
		Canary: ShadowArenaCanaryReport{
			ShapesChecked: shapes,
			MeanKL:        prof.CanaryMeanKL,
			MaxTokenKL:    prof.CanaryMaxTokenKL,
		},
	}, nil
}
