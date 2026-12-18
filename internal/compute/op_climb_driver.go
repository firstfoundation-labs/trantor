package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

const (
	OpClimbReceiptSchema   = "trantor.op_climb.receipt.v1"
	DefaultOpClimbBudgetS  = 180.0
	DefaultOpClimbMinGainX = 1.01
	DefaultOpClimbRegTol   = 2.0
)

var (
	ErrOpClimbInvalidConfig = errors.New("op climb: invalid config")
	ErrOpClimbNilBridge     = errors.New("op climb: nil bridge")
	ErrOpClimbNilProbe      = errors.New("op climb: nil probe")
)

type OpClimbBucketMetric struct {
	ModelFamily   string  `json:"model_family"`
	Bucket        string  `json:"bucket"`
	TokensPerSec  float64 `json:"tokens_per_sec"`
	AvgLatencyMs  float64 `json:"avg_latency_ms"`
	OutputSHA256  string  `json:"output_sha256"`
	SampleOutputs int     `json:"sample_outputs"`
}

type OpClimbCandidate struct {
	Name   string             `json:"name"`
	Bundle TIRBundleArtifact  `json:"bundle"`
	Invoke OpKernelInvokeFunc `json:"-"`
}

type OpClimbConfig struct {
	Key                      OpDispatchKey `json:"key"`
	ModelFamilies            []string      `json:"model_families"`
	Buckets                  []string      `json:"buckets"`
	MinSpeedup               float64       `json:"min_speedup"`
	MaxRegressionPct         float64       `json:"max_regression_pct"`
	BudgetSeconds            float64       `json:"budget_seconds"`
	RequireOutputSHA256Match bool          `json:"require_output_sha256_match"`
}

type OpClimbTrialResult struct {
	Name           string                         `json:"name"`
	OpID           OpID                           `json:"op_id"`
	Backend        OpBackend                      `json:"backend"`
	Arch           string                         `json:"arch"`
	Status         string                         `json:"status"`
	ParityPassed   bool                           `json:"parity_passed"`
	SpeedupX       float64                        `json:"speedup_x"`
	WallMs         float64                        `json:"wall_ms"`
	BucketSpeedups map[string]float64             `json:"bucket_speedups,omitempty"`
	Metrics        map[string]OpClimbBucketMetric `json:"metrics,omitempty"`
	Reason         string                         `json:"reason,omitempty"`
}

type OpClimbReceipt struct {
	Schema               string                         `json:"schema"`
	TimestampUTC         string                         `json:"timestamp_utc"`
	Key                  OpDispatchKey                  `json:"key"`
	ModelFamilies        []string                       `json:"model_families"`
	Buckets              []string                       `json:"buckets"`
	WeightReloadGiB      float64                        `json:"weight_reload_gib"`
	WeightReloadMeasured bool                           `json:"weight_reload_measured"`
	Baseline             map[string]OpClimbBucketMetric `json:"baseline"`
	Final                map[string]OpClimbBucketMetric `json:"final"`
	Trials               []OpClimbTrialResult           `json:"trials"`
	PromotedWins         int                            `json:"promoted_wins"`
	Rollbacks            int                            `json:"rollbacks"`
	TotalWallS           float64                        `json:"total_wall_s"`
	BudgetS              float64                        `json:"budget_s"`
	WithinBudget         bool                           `json:"within_budget"`
	ReceiptSHA256        string                         `json:"receipt_sha256"`
}

func (r OpClimbReceipt) MarshalJSON() ([]byte, error) {
	type receiptJSON OpClimbReceipt
	var measuredGiB *float64
	if r.WeightReloadMeasured {
		measuredGiB = &r.WeightReloadGiB
	}
	return json.Marshal(struct {
		receiptJSON
		WeightReloadGiB *float64 `json:"weight_reload_gib"`
	}{receiptJSON: receiptJSON(r), WeightReloadGiB: measuredGiB})
}

type OpClimbProbeFunc func(ctx context.Context, modelFamily string, bucket string, key OpDispatchKey) (OpClimbBucketMetric, error)

type OpClimbDriver struct {
	bridge *HotReloadGenericBridge
	probe  OpClimbProbeFunc
}

func NewOpClimbDriver(bridge *HotReloadGenericBridge, probe OpClimbProbeFunc) *OpClimbDriver {
	return &OpClimbDriver{
		bridge: bridge,
		probe:  probe,
	}
}

func (d *OpClimbDriver) Run(ctx context.Context, cfg OpClimbConfig, candidates []OpClimbCandidate) (OpClimbReceipt, error) {
	if d == nil || d.bridge == nil {
		return OpClimbReceipt{}, ErrOpClimbNilBridge
	}
	if d.probe == nil {
		return OpClimbReceipt{}, ErrOpClimbNilProbe
	}
	key := cfg.Key.Normalized()
	if !key.valid() || !opClimbFinite(cfg.MinSpeedup) || !opClimbFinite(cfg.MaxRegressionPct) ||
		cfg.MaxRegressionPct > 100 || !opClimbFinite(cfg.BudgetSeconds) {
		return OpClimbReceipt{}, ErrOpClimbInvalidConfig
	}
	if ctx == nil {
		ctx = context.Background()
	}

	modelFamilies := normalizeNonEmptyStrings(cfg.ModelFamilies, []string{"generic"})
	buckets := normalizeNonEmptyStrings(cfg.Buckets, []string{"prefill", "decode"})
	minSpeedup := cfg.MinSpeedup
	if minSpeedup <= 0 {
		minSpeedup = DefaultOpClimbMinGainX
	}
	maxRegressionPct := cfg.MaxRegressionPct
	if maxRegressionPct <= 0 {
		maxRegressionPct = DefaultOpClimbRegTol
	}
	budgetS := cfg.BudgetSeconds
	if budgetS <= 0 {
		budgetS = DefaultOpClimbBudgetS
	}
	start := time.Now()
	budget := time.Duration(math.MaxInt64)
	if budgetS < float64(budget)/float64(time.Second) {
		budget = time.Duration(budgetS * float64(time.Second))
	}
	ctx, cancel := context.WithDeadline(ctx, start.Add(budget))
	defer cancel()

	baseline, err := d.probeAll(ctx, modelFamilies, buckets, key, cfg.RequireOutputSHA256Match)
	if err != nil {
		return OpClimbReceipt{}, err
	}
	receipt := OpClimbReceipt{
		Schema:        OpClimbReceiptSchema,
		TimestampUTC:  time.Now().UTC().Format(time.RFC3339Nano),
		Key:           key,
		ModelFamilies: modelFamilies,
		Buckets:       buckets,
		Baseline:      baseline,
		Final:         baseline,
		Trials:        make([]OpClimbTrialResult, 0, len(candidates)),
		BudgetS:       budgetS,
	}
	minBucketSpeedup := 1.0 - maxRegressionPct/100.0
	var runErr error

	for i, cand := range candidates {
		if runErr = opClimbContextErr(ctx); runErr != nil {
			break
		}

		trialStart := time.Now()
		candName := strings.TrimSpace(cand.Name)
		if candName == "" {
			candName = fmt.Sprintf("candidate-%d", i+1)
		}
		candKey := OpDispatchKey{
			OpID:    cand.Bundle.OpID,
			DType:   cand.Bundle.DType,
			Layout:  cand.Bundle.Layout,
			Backend: cand.Bundle.Backend,
			Arch:    cand.Bundle.Arch,
		}.Normalized()
		trial := OpClimbTrialResult{
			Name:    candName,
			OpID:    candKey.OpID,
			Backend: candKey.Backend,
			Arch:    candKey.Arch,
		}

		var hrReceipt HotReloadBridgeReceipt
		var reloadErr error
		switch {
		case candKey != key:
			reloadErr = fmt.Errorf("bundle key %s differs from climb key %s", candKey, key)
		case cand.Invoke == nil:
			reloadErr = ErrOpDispatchNilInvoke
		default:
			hrReceipt, reloadErr = d.bridge.HotReloadBundle(ctx, cand.Bundle, cand.Invoke)
		}
		if reloadErr != nil {
			trial.Status = "rejected"
			trial.Reason = reloadErr.Error()
			runErr = opClimbContextErr(ctx)
		} else {
			candMetrics, probeErr := d.probeAll(ctx, modelFamilies, buckets, key, cfg.RequireOutputSHA256Match)
			failReason := ""
			if probeErr != nil {
				failReason = fmt.Sprintf("probe failed: %v", probeErr)
			} else {
				failReason = evaluateOpClimbTrial(&trial, baseline, receipt.Final, candMetrics,
					modelFamilies, buckets, cfg.RequireOutputSHA256Match, minSpeedup, minBucketSpeedup)
			}
			active, depth, resolveErr := d.bridge.Registry().Resolve(key)
			if resolveErr != nil || depth != 0 || active.Generation != hrReceipt.Generation {
				failReason = "candidate generation changed during trial"
			}
			if runErr = opClimbContextErr(ctx); runErr != nil {
				failReason = runErr.Error()
			}

			if failReason == "" {
				receipt.Final = candMetrics
				receipt.PromotedWins++
				trial.Status = "promoted"
			} else if _, rollbackErr := d.bridge.rollbackTrial(hrReceipt.Key, hrReceipt.Generation); rollbackErr != nil {
				runErr = errors.Join(runErr, fmt.Errorf("op climb rollback failed for %s: %w", candName, rollbackErr))
				trial.Status = "rollback_failed"
				trial.Reason = fmt.Sprintf("%s (rollback error: %v)", failReason, rollbackErr)
				receipt.Final = nil
			} else {
				receipt.Rollbacks++
				trial.Status = "rolled_back"
				trial.Reason = failReason
			}
		}

		trial.WallMs = float64(time.Since(trialStart).Microseconds()) / 1000.0
		receipt.Trials = append(receipt.Trials, trial)
		if runErr != nil {
			break
		}
	}
	if runErr == nil {
		runErr = opClimbContextErr(ctx)
	}

	receipt.TotalWallS = time.Since(start).Seconds()
	receipt.WithinBudget = receipt.TotalWallS <= budgetS
	receipt.ReceiptSHA256 = computeOpClimbReceiptSHA256(receipt)
	return receipt, runErr
}

func opClimbContextErr(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if deadline, ok := ctx.Deadline(); ok && !time.Now().Before(deadline) {
		return context.DeadlineExceeded
	}
	return nil
}

func (d *OpClimbDriver) probeAll(ctx context.Context, modelFamilies, buckets []string, key OpDispatchKey, requireParity bool) (map[string]OpClimbBucketMetric, error) {
	out := make(map[string]OpClimbBucketMetric, len(modelFamilies)*len(buckets))
	for _, mf := range modelFamilies {
		for _, b := range buckets {
			if err := opClimbContextErr(ctx); err != nil {
				return nil, err
			}
			m, err := d.probe(ctx, mf, b, key)
			if err != nil {
				return nil, err
			}
			if err := opClimbContextErr(ctx); err != nil {
				return nil, err
			}
			mk := opClimbMetricKey(mf, b)
			if m.ModelFamily != mf || m.Bucket != b {
				return nil, fmt.Errorf("probe for %s returned model family %q and bucket %q", mk, m.ModelFamily, m.Bucket)
			}
			if prev, exists := out[mk]; exists && (prev.ModelFamily != mf || prev.Bucket != b) {
				return nil, fmt.Errorf("ambiguous climb metric key %q", mk)
			}
			if !opClimbFinite(m.TokensPerSec) || !opClimbFinite(m.AvgLatencyMs) ||
				m.TokensPerSec < 0 || m.AvgLatencyMs < 0 || (m.TokensPerSec == 0 && m.AvgLatencyMs == 0) {
				return nil, fmt.Errorf("invalid performance metric on %s", mk)
			}
			if m.SampleOutputs < 0 {
				return nil, fmt.Errorf("invalid output sample count on %s", mk)
			}
			if requireParity {
				digest, digestErr := hex.DecodeString(m.OutputSHA256)
				if m.SampleOutputs == 0 || digestErr != nil || len(digest) != sha256.Size {
					return nil, fmt.Errorf("missing comparable parity evidence on %s", mk)
				}
				m.OutputSHA256 = hex.EncodeToString(digest)
			}
			out[mk] = m
		}
	}
	return out, nil
}

func evaluateOpClimbTrial(trial *OpClimbTrialResult, baseline, incumbent, candidate map[string]OpClimbBucketMetric,
	modelFamilies, buckets []string, requireParity bool, minSpeedup, minBucketSpeedup float64,
) string {
	trial.Metrics = candidate
	trial.BucketSpeedups = make(map[string]float64, len(candidate))
	parityReason := ""
	regressionReason := ""
	performanceReason := ""
	logSum := 0.0
	pairCount := 0

	for _, mf := range modelFamilies {
		for _, b := range buckets {
			mk := opClimbMetricKey(mf, b)
			cm := candidate[mk]
			bm := baseline[mk]
			if requireParity && parityReason == "" {
				switch {
				case cm.SampleOutputs != bm.SampleOutputs:
					parityReason = fmt.Sprintf("parity sample count mismatch on %s: got %d want %d", mk, cm.SampleOutputs, bm.SampleOutputs)
				case cm.OutputSHA256 != bm.OutputSHA256:
					parityReason = fmt.Sprintf("parity mismatch on %s: got %q want %q", mk, cm.OutputSHA256, bm.OutputSHA256)
				}
			}

			s := opClimbBucketSpeedup(incumbent[mk], cm)
			if !opClimbFinite(s) || s <= 0 {
				if performanceReason == "" {
					performanceReason = fmt.Sprintf("invalid or incomparable speedup on %s", mk)
				}
				continue
			}
			trial.BucketSpeedups[mk] = s
			if s < minBucketSpeedup && regressionReason == "" {
				regressionReason = fmt.Sprintf("regression on %s: speedup %.4fx < %.4fx", mk, s, minBucketSpeedup)
			}
			logSum += math.Log(s)
			pairCount++
		}
	}

	trial.ParityPassed = requireParity && parityReason == ""
	if performanceReason == "" {
		speedup := math.Exp(logSum / float64(pairCount))
		if opClimbFinite(speedup) && speedup > 0 {
			trial.SpeedupX = speedup
		} else {
			performanceReason = "invalid aggregate speedup"
		}
	}

	switch {
	case parityReason != "":
		return parityReason
	case performanceReason != "":
		return performanceReason
	case regressionReason != "":
		return regressionReason
	case trial.SpeedupX < minSpeedup:
		return fmt.Sprintf("insufficient speedup: %.4fx < %.4fx", trial.SpeedupX, minSpeedup)
	default:
		return ""
	}
}

func opClimbFinite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

func VerifyOpClimbReceiptSHA256(r OpClimbReceipt) bool {
	if r.ReceiptSHA256 == "" || (!r.WeightReloadMeasured && r.WeightReloadGiB != 0) {
		return false
	}
	want := computeOpClimbReceiptSHA256(r)
	return want != "" && r.ReceiptSHA256 == want
}

func computeOpClimbReceiptSHA256(r OpClimbReceipt) string {
	r.ReceiptSHA256 = ""
	raw, err := json.Marshal(r)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func opClimbMetricKey(modelFamily, bucket string) string {
	return modelFamily + "/" + bucket
}

func opClimbBucketSpeedup(inc, cand OpClimbBucketMetric) float64 {
	if inc.TokensPerSec > 0 && cand.TokensPerSec > 0 {
		return cand.TokensPerSec / inc.TokensPerSec
	}
	if inc.AvgLatencyMs > 0 && cand.AvgLatencyMs > 0 {
		return inc.AvgLatencyMs / cand.AvgLatencyMs
	}
	return 0
}

func normalizeNonEmptyStrings(in []string, fallback []string) []string {
	out := make([]string, 0, len(in))
	for _, s := range in {
		trimmed := strings.TrimSpace(s)
		if trimmed != "" {
			out = append(out, trimmed)
		}
	}
	if len(out) == 0 {
		out = append(out, fallback...)
	}
	return out
}
