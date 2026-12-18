package compute

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"
)

const (
	DefaultTierC1MaxRelL2      = 5e-4
	DefaultTierC1AATimingRatio = 1.50
	DefaultTierC2TokenCount    = 519
	DefaultTierC2MaxMeanKL     = 1e-4
	DefaultTierC2MaxTokenKL    = 1e-3
)

var (
	DefaultTierC1Shapes = []int{1, 7, 33, 65, 129, 512}

	ErrCanaryNonFinite        = errors.New("compute: canary output contains NaN or Inf")
	ErrCanaryInputMutated     = errors.New("compute: canary candidate mutated private input clone")
	ErrCanaryRelL2Exceeded    = errors.New("compute: canary relative L2 error exceeds 5e-4")
	ErrCanaryStreamDiffFailed = errors.New("compute: KernelAudit R-C stream-differential check failed")
	ErrCanaryAATimingUnstable = errors.New("compute: KernelAudit R-C A/A timing stability check failed")
	ErrCanaryKLGateFailed     = errors.New("compute: Tier-C2 KL divergence gate failed")
)

type SlotCanaryRunner func(ctx context.Context, streamID int, T, H int, gamma, x []float32) (y []float32, elapsed time.Duration, err error)

type TierC1Config struct {
	Shapes           []int
	HiddenDim        int
	MaxRelL2         float64
	MaxAATimingRatio float64
	StreamA          int
	StreamB          int
}

type TierC1ShapeResult struct {
	T               int     `json:"t"`
	RelL2           float64 `json:"rel_l2"`
	NonFiniteCount  int     `json:"non_finite_count"`
	InputImmutable  bool    `json:"input_immutable"`
	StreamDiffRelL2 float64 `json:"stream_diff_rel_l2"`
	Passed          bool    `json:"passed"`
}

type TierC1Report struct {
	Shapes        []TierC1ShapeResult `json:"shapes"`
	MaxRelL2      float64             `json:"max_rel_l2"`
	AATimingRatio float64             `json:"aa_timing_ratio"`
	AuditRAPassed bool                `json:"audit_ra_passed"`
	AuditRCPassed bool                `json:"audit_rc_passed"`
	Passed        bool                `json:"passed"`
	FailureReason string              `json:"failure_reason,omitempty"`
}

func RunTierC1MicroCanary(ctx context.Context, cfg TierC1Config, refFn, candFn SlotCanaryRunner) (TierC1Report, error) {
	shapes := cfg.Shapes
	if len(shapes) == 0 {
		shapes = DefaultTierC1Shapes
	}
	H := cfg.HiddenDim
	if H <= 0 {
		H = 128
	}
	maxRelL2 := cfg.MaxRelL2
	if maxRelL2 <= 0 {
		maxRelL2 = DefaultTierC1MaxRelL2
	}
	maxAARatio := cfg.MaxAATimingRatio
	if maxAARatio <= 0 {
		maxAARatio = DefaultTierC1AATimingRatio
	}
	streamA := cfg.StreamA
	streamB := cfg.StreamB
	if streamA == streamB {
		streamB = streamA + 1
	}

	report := TierC1Report{
		Shapes:        make([]TierC1ShapeResult, 0, len(shapes)),
		AuditRAPassed: true,
		AuditRCPassed: true,
	}

	aaT := shapes[len(shapes)-1]
	aaGamma, aaX := makeRaggedOutlierInputs(aaT, H)
	_, d1, err := refFn(ctx, streamA, aaT, H, append([]float32(nil), aaGamma...), append([]float32(nil), aaX...))
	if err != nil {
		report.AuditRCPassed = false
		report.FailureReason = err.Error()
		return report, err
	}
	_, d2, err := refFn(ctx, streamA, aaT, H, append([]float32(nil), aaGamma...), append([]float32(nil), aaX...))
	if err != nil {
		report.AuditRCPassed = false
		report.FailureReason = err.Error()
		return report, err
	}
	if d1 > 0 && d2 > 0 {
		ratio := float64(d1) / float64(d2)
		if ratio < 1.0 {
			ratio = 1.0 / ratio
		}
		report.AATimingRatio = ratio
		if ratio > maxAARatio {
			report.AuditRCPassed = false
			report.FailureReason = fmt.Sprintf("A/A timing ratio %.3f > %.3f", ratio, maxAARatio)
			return report, fmt.Errorf("%w: ratio=%.3f max=%.3f", ErrCanaryAATimingUnstable, ratio, maxAARatio)
		}
	} else {
		report.AATimingRatio = 1.0
	}

	for _, T := range shapes {
		gammaOrig, xOrig := makeRaggedOutlierInputs(T, H)
		gammaRef := append([]float32(nil), gammaOrig...)
		xRef := append([]float32(nil), xOrig...)

		refOut, _, err := refFn(ctx, streamB, T, H, gammaRef, xRef)
		if err != nil {
			report.FailureReason = fmt.Sprintf("T=%d ref failed: %v", T, err)
			return report, err
		}

		gammaCand := append([]float32(nil), gammaOrig...)
		xCand := append([]float32(nil), xOrig...)
		candOutA, _, err := candFn(ctx, streamA, T, H, gammaCand, xCand)
		if err != nil {
			report.FailureReason = fmt.Sprintf("T=%d cand failed: %v", T, err)
			return report, err
		}

		immutable := float32SliceBitEqual(gammaOrig, gammaCand) && float32SliceBitEqual(xOrig, xCand)

		gammaCandB := append([]float32(nil), gammaOrig...)
		xCandB := append([]float32(nil), xOrig...)
		candOutB, _, err := candFn(ctx, streamB, T, H, gammaCandB, xCandB)
		if err != nil {
			report.AuditRCPassed = false
			report.FailureReason = fmt.Sprintf("T=%d stream-B cand failed: %v", T, err)
			return report, err
		}

		nonFinite := countNonFiniteFloat32(candOutA) + countNonFiniteFloat32(candOutB)
		relL2 := relativeL2Error(refOut, candOutA)
		streamDiff := relativeL2Error(candOutA, candOutB)

		sr := TierC1ShapeResult{
			T:               T,
			RelL2:           relL2,
			NonFiniteCount:  nonFinite,
			InputImmutable:  immutable,
			StreamDiffRelL2: streamDiff,
			Passed:          nonFinite == 0 && immutable && relL2 <= maxRelL2 && streamDiff <= maxRelL2,
		}
		report.Shapes = append(report.Shapes, sr)
		if relL2 > report.MaxRelL2 {
			report.MaxRelL2 = relL2
		}

		if !immutable {
			report.AuditRAPassed = false
			report.FailureReason = fmt.Sprintf("T=%d mutated input clone", T)
			return report, fmt.Errorf("%w: T=%d", ErrCanaryInputMutated, T)
		}
		if nonFinite > 0 {
			report.FailureReason = fmt.Sprintf("T=%d produced %d NaN/Inf values", T, nonFinite)
			return report, fmt.Errorf("%w: T=%d count=%d", ErrCanaryNonFinite, T, nonFinite)
		}
		if relL2 > maxRelL2 {
			report.FailureReason = fmt.Sprintf("T=%d rel_L2=%g > %g", T, relL2, maxRelL2)
			return report, fmt.Errorf("%w: T=%d rel_L2=%g", ErrCanaryRelL2Exceeded, T, relL2)
		}
		if streamDiff > maxRelL2 {
			report.AuditRCPassed = false
			report.FailureReason = fmt.Sprintf("T=%d stream-diff rel_L2=%g > %g", T, streamDiff, maxRelL2)
			return report, fmt.Errorf("%w: T=%d rel_L2=%g", ErrCanaryStreamDiffFailed, T, streamDiff)
		}
	}

	report.Passed = true
	return report, nil
}

type TierC2LogitsProvider func(ctx context.Context, tokenIdx int) (lkgLogits, candLogits []float32, err error)

type TierC2Config struct {
	TokenCount int
	MaxMeanKL  float64
	MaxTokenKL float64
}

type TierC2Report struct {
	TokensEvaluated int     `json:"tokens_evaluated"`
	MeanKL          float64 `json:"mean_kl"`
	MaxTokenKL      float64 `json:"max_token_kl"`
	WorstTokenIndex int     `json:"worst_token_index"`
	Passed          bool    `json:"passed"`
	Err             error   `json:"-"`
}

func LaunchTierC2KLGateAsync(ctx context.Context, cfg TierC2Config, provider TierC2LogitsProvider) <-chan TierC2Report {
	out := make(chan TierC2Report, 1)
	go func() {
		defer close(out)
		rep := evalTierC2KLGate(ctx, cfg, provider)
		out <- rep
	}()
	return out
}

func evalTierC2KLGate(ctx context.Context, cfg TierC2Config, provider TierC2LogitsProvider) TierC2Report {
	tokens := cfg.TokenCount
	if tokens <= 0 {
		tokens = DefaultTierC2TokenCount
	}
	maxMeanKL := cfg.MaxMeanKL
	if maxMeanKL <= 0 {
		maxMeanKL = DefaultTierC2MaxMeanKL
	}
	maxTokKL := cfg.MaxTokenKL
	if maxTokKL <= 0 {
		maxTokKL = DefaultTierC2MaxTokenKL
	}

	var sumKL float64
	var maxKL float64
	worstIdx := -1

	for i := 0; i < tokens; i++ {
		if err := ctx.Err(); err != nil {
			return TierC2Report{TokensEvaluated: i, Err: err}
		}
		lkg, cand, err := provider(ctx, i)
		if err != nil {
			return TierC2Report{TokensEvaluated: i, Err: err}
		}
		kl, err := logitsKLDivergence(lkg, cand)
		if err != nil {
			return TierC2Report{TokensEvaluated: i, Err: err}
		}
		sumKL += kl
		if kl > maxKL {
			maxKL = kl
			worstIdx = i
		}
	}

	meanKL := sumKL / float64(tokens)
	rep := TierC2Report{
		TokensEvaluated: tokens,
		MeanKL:          meanKL,
		MaxTokenKL:      maxKL,
		WorstTokenIndex: worstIdx,
	}
	if meanKL > maxMeanKL || maxKL > maxTokKL {
		rep.Err = fmt.Errorf("%w: mean_kl=%g (max %g), max_token_kl=%g (max %g) at tok %d",
			ErrCanaryKLGateFailed, meanKL, maxMeanKL, maxKL, maxTokKL, worstIdx)
		return rep
	}
	rep.Passed = true
	return rep
}

func makeRaggedOutlierInputs(T, H int) (gamma []float32, x []float32) {
	gamma = make([]float32, H)
	for j := 0; j < H; j++ {
		gamma[j] = 0.8 + float32(j%17)*0.03
	}
	x = make([]float32, T*H)
	for t := 0; t < T; t++ {
		for j := 0; j < H; j++ {
			v := float32(((t*31+j*13)%97)-48) * 0.05
			if (t == T-1 || t%19 == 0) && j == 0 {
				v = 128.0
			}
			x[t*H+j] = v
		}
	}
	return gamma, x
}

func float32SliceBitEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func countNonFiniteFloat32(xs []float32) int {
	n := 0
	for _, v := range xs {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			n++
		}
	}
	return n
}

func relativeL2Error(ref, cand []float32) float64 {
	if len(ref) != len(cand) || len(ref) == 0 {
		return math.Inf(1)
	}
	var diffSq, refSq float64
	for i := range ref {
		r := float64(ref[i])
		c := float64(cand[i])
		if math.IsNaN(r) || math.IsInf(r, 0) || math.IsNaN(c) || math.IsInf(c, 0) {
			return math.Inf(1)
		}
		d := r - c
		diffSq += d * d
		refSq += r * r
	}
	if refSq == 0 {
		return math.Sqrt(diffSq)
	}
	return math.Sqrt(diffSq) / math.Sqrt(refSq)
}

func logitsKLDivergence(pLogits, qLogits []float32) (float64, error) {
	if len(pLogits) == 0 || len(pLogits) != len(qLogits) {
		return 0, fmt.Errorf("%w: logits length mismatch (%d vs %d)", ErrCanaryKLGateFailed, len(pLogits), len(qLogits))
	}
	pMax := float64(pLogits[0])
	qMax := float64(qLogits[0])
	for i := range pLogits {
		pf := float64(pLogits[i])
		qf := float64(qLogits[i])
		if math.IsNaN(pf) || math.IsInf(pf, 0) || math.IsNaN(qf) || math.IsInf(qf, 0) {
			return 0, ErrCanaryNonFinite
		}
		if pf > pMax {
			pMax = pf
		}
		if qf > qMax {
			qMax = qf
		}
	}
	var pSum, qSum float64
	for i := range pLogits {
		pSum += math.Exp(float64(pLogits[i]) - pMax)
		qSum += math.Exp(float64(qLogits[i]) - qMax)
	}
	logPSum := math.Log(pSum)
	logQSum := math.Log(qSum)
	var kl float64
	for i := range pLogits {
		logP := (float64(pLogits[i]) - pMax) - logPSum
		logQ := (float64(qLogits[i]) - qMax) - logQSum
		p := math.Exp(logP)
		if p > 0 {
			kl += p * (logP - logQ)
		}
	}
	if kl < 0 && kl > -1e-12 {
		kl = 0
	}
	return kl, nil
}
