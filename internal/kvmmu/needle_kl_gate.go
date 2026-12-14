package kvmmu

import (
	"fmt"
	"math"
)

// NeedleProbeSample is one needle-in-a-haystack probe: oracle (BF16) and candidate (quantized KV) logits over the same candidates.
type NeedleProbeSample struct {
	ContextLength int
	DepthPct      float64
	OracleLogits  []float64
	CandLogits    []float64
	ExpectedToken int
}

// NeedleKLGateThresholds bounds KL(P_oracle || P_cand) and the exact-argmax recall floor.
type NeedleKLGateThresholds struct {
	MaxMeanKLNats  float64 `json:"max_mean_kl_nats"`
	MaxWorstKLNats float64 `json:"max_worst_kl_nats"`
	MinExactArgmax float64 `json:"min_exact_argmax"`
}

func DefaultNeedleKLThresholds() NeedleKLGateThresholds {
	return NeedleKLGateThresholds{
		MaxMeanKLNats:  0.0020,
		MaxWorstKLNats: 0.0050,
		MinExactArgmax: 1.00,
	}
}

type NeedleKLVerdict struct {
	Passed          bool    `json:"passed"`
	ProbesEvaluated int     `json:"probes_evaluated"`
	MeanKLNats      float64 `json:"mean_kl_nats"`
	WorstKLNats     float64 `json:"worst_kl_nats"`
	ExactArgmaxRate float64 `json:"exact_argmax_rate"`
	FailureReason   string  `json:"failure_reason,omitempty"`
}

// NeedleKL returns KL(softmax(oracle) || softmax(cand)) in nats, clamped at zero.
func NeedleKL(oracle, cand []float64) float64 {
	p := needleSoftmax(oracle)
	q := needleSoftmax(cand)
	kl := 0.0
	for k := range p {
		if p[k] > 1e-15 {
			kl += p[k] * math.Log(p[k]/math.Max(q[k], 1e-15))
		}
	}
	if kl < 0 || math.IsNaN(kl) {
		return 0
	}
	return kl
}

// EvaluateNeedleKL fails closed unless every probe is well-formed and recall, mean KL and worst KL all clear thresholds.
func EvaluateNeedleKL(samples []NeedleProbeSample, thresh NeedleKLGateThresholds) NeedleKLVerdict {
	if len(samples) == 0 {
		return NeedleKLVerdict{FailureReason: "empty needle probe suite"}
	}
	var sumKL, worstKL float64
	hits := 0
	for i, s := range samples {
		if len(s.OracleLogits) == 0 || len(s.OracleLogits) != len(s.CandLogits) {
			return NeedleKLVerdict{FailureReason: fmt.Sprintf("probe %d has mismatched logit slice lengths", i)}
		}
		if s.ExpectedToken < 0 || s.ExpectedToken >= len(s.CandLogits) {
			return NeedleKLVerdict{FailureReason: fmt.Sprintf("probe %d expected token %d out of range", i, s.ExpectedToken)}
		}
		if !needleFinite(s.OracleLogits) || !needleFinite(s.CandLogits) {
			return NeedleKLVerdict{FailureReason: fmt.Sprintf("probe %d has non-finite logits", i)}
		}
		kl := NeedleKL(s.OracleLogits, s.CandLogits)
		sumKL += kl
		if kl > worstKL {
			worstKL = kl
		}
		if needleArgmax(s.CandLogits) == s.ExpectedToken {
			hits++
		}
	}
	n := float64(len(samples))
	v := NeedleKLVerdict{
		Passed:          true,
		ProbesEvaluated: len(samples),
		MeanKLNats:      sumKL / n,
		WorstKLNats:     worstKL,
		ExactArgmaxRate: float64(hits) / n,
	}
	switch {
	case v.ExactArgmaxRate < thresh.MinExactArgmax:
		v.Passed = false
		v.FailureReason = fmt.Sprintf("needle recall %.2f%% below floor %.2f%%", v.ExactArgmaxRate*100, thresh.MinExactArgmax*100)
	case v.MeanKLNats > thresh.MaxMeanKLNats:
		v.Passed = false
		v.FailureReason = fmt.Sprintf("mean KL %.6f exceeded %.6f nats", v.MeanKLNats, thresh.MaxMeanKLNats)
	case v.WorstKLNats > thresh.MaxWorstKLNats:
		v.Passed = false
		v.FailureReason = fmt.Sprintf("worst-depth KL %.6f exceeded %.6f nats", v.WorstKLNats, thresh.MaxWorstKLNats)
	}
	return v
}

func needleFinite(xs []float64) bool {
	for _, v := range xs {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

func needleSoftmax(logits []float64) []float64 {
	maxL := logits[0]
	for _, v := range logits[1:] {
		if v > maxL {
			maxL = v
		}
	}
	probs := make([]float64, len(logits))
	sum := 0.0
	for i, v := range logits {
		probs[i] = math.Exp(v - maxL)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

func needleArgmax(xs []float64) int {
	best := 0
	for i := 1; i < len(xs); i++ {
		if xs[i] > xs[best] {
			best = i
		}
	}
	return best
}
