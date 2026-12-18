package upstream

import (
	"context"
	"fmt"
	"maps"
	"net/http"
	"sort"
	"strings"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

// CompareSchema is the schema identifier for side-by-side parity reports.
const CompareSchema = "trantor.engine.compare/v1alpha1"

// VerdictEnvelopeMismatch is returned fail-closed when endpoint execution envelopes skew.
const VerdictEnvelopeMismatch = "ENVELOPE_MISMATCH"

const stockTDPRatioMax = 1.05

// CompareEnvelope pins the execution envelope for fair cross-engine comparison.
type CompareEnvelope struct {
	Quantization          string                        `json:"quantization,omitempty"`
	KVDType               string                        `json:"kv_dtype,omitempty"`
	ContextWindow         int                           `json:"context_window,omitempty"`
	GPUArch               string                        `json:"gpu_arch,omitempty"`
	DriverVersion         string                        `json:"driver_version,omitempty"`
	ChatTemplateDigest    string                        `json:"chat_template_digest,omitempty"`
	Driver                *enginekit.DriverProvenance   `json:"driver,omitempty"`
	Compiler              *enginekit.CompilerProvenance `json:"compiler,omitempty"`
	StockClocks           *bool                         `json:"stock_clocks,omitempty"`
	TDPRatio              float64                       `json:"tdp_ratio,omitempty"`
	TDPPercent            float64                       `json:"tdp_percent,omitempty"`
	EffectiveConfigDigest string                        `json:"effective_config_digest,omitempty"`
}

// CompareEndpoint identifies one inference endpoint in a parity comparison.
type CompareEndpoint struct {
	Label     string           `json:"label"`
	Kind      Kind             `json:"kind"`
	BaseURL   string           `json:"base_url"`
	Model     string           `json:"model"`
	APIKey    string           `json:"api_key,omitempty"`
	APIKeyEnv string           `json:"api_key_env,omitempty"`
	Envelope  *CompareEnvelope `json:"envelope,omitempty"`
}

// ComparePrompt defines one deterministic prompt evaluated on both endpoints.
type ComparePrompt struct {
	ID        string `json:"id"`
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens,omitempty"`
}

// CompareConfig configures a side-by-side parity comparison run.
type CompareConfig struct {
	Reference            CompareEndpoint
	Candidate            CompareEndpoint
	Prompts              []ComparePrompt
	Timeout              time.Duration
	HTTPClient           *http.Client
	RequireEnvelopeMatch bool
}

// PromptComparison records the per-prompt outputs, digests, and latency metrics.
type PromptComparison struct {
	ID                string  `json:"id"`
	Prompt            string  `json:"prompt"`
	ReferenceText     string  `json:"reference_text"`
	CandidateText     string  `json:"candidate_text"`
	ReferenceDigest   string  `json:"reference_digest,omitempty"`
	CandidateDigest   string  `json:"candidate_digest,omitempty"`
	ExactMatch        bool    `json:"exact_match"`
	NormalizedMatch   bool    `json:"normalized_match"`
	CommonPrefixRatio float64 `json:"common_prefix_ratio"`
	ReferenceTTFTMs   float64 `json:"reference_ttft_ms"`
	CandidateTTFTMs   float64 `json:"candidate_ttft_ms"`
	ReferenceTokS     float64 `json:"reference_tok_s"`
	CandidateTokS     float64 `json:"candidate_tok_s"`
	ReferenceError    string  `json:"reference_error,omitempty"`
	CandidateError    string  `json:"candidate_error,omitempty"`
}

// CompareReport summarizes side-by-side parity between a Reference and Candidate endpoint.
type CompareReport struct {
	Schema                string             `json:"schema"`
	Reference             CompareEndpoint    `json:"reference"`
	Candidate             CompareEndpoint    `json:"candidate"`
	TotalPrompts          int                `json:"total_prompts"`
	ExactMatches          int                `json:"exact_matches"`
	NormalizedMatches     int                `json:"normalized_matches"`
	MeanPrefixRatio       float64            `json:"mean_prefix_ratio"`
	ReferenceMedianTTFTMs float64            `json:"reference_median_ttft_ms"`
	CandidateMedianTTFTMs float64            `json:"candidate_median_ttft_ms"`
	Verdict               string             `json:"verdict"`
	EnvelopeDiffs         []string           `json:"envelope_diffs,omitempty"`
	ProvenanceNote        string             `json:"provenance_note"`
	Results               []PromptComparison `json:"results"`
}

var defaultComparePrompts = []ComparePrompt{
	{ID: "deterministic-arith", Prompt: "Compute 17 * 23 and reply with only the integer.", MaxTokens: 32},
	{ID: "deterministic-list", Prompt: "List the first four prime numbers separated by commas.", MaxTokens: 32},
	{ID: "deterministic-echo", Prompt: "Repeat the exact phrase: alpha beta gamma.", MaxTokens: 32},
}

// Compare runs greedy prompts on Reference and Candidate and returns a parity report with redacted API keys.
func Compare(ctx context.Context, cfg CompareConfig) (CompareReport, error) {
	greedy := 0.0
	refClient, err := New(Config{
		Kind:        cfg.Reference.Kind,
		BaseURL:     cfg.Reference.BaseURL,
		Model:       cfg.Reference.Model,
		APIKey:      cfg.Reference.APIKey,
		APIKeyEnv:   cfg.Reference.APIKeyEnv,
		Timeout:     cfg.Timeout,
		HTTPClient:  cfg.HTTPClient,
		Temperature: &greedy,
	})
	if err != nil {
		return CompareReport{}, fmt.Errorf("compare: reference client: %w", err)
	}
	candClient, err := New(Config{
		Kind:        cfg.Candidate.Kind,
		BaseURL:     cfg.Candidate.BaseURL,
		Model:       cfg.Candidate.Model,
		APIKey:      cfg.Candidate.APIKey,
		APIKeyEnv:   cfg.Candidate.APIKeyEnv,
		Timeout:     cfg.Timeout,
		HTTPClient:  cfg.HTTPClient,
		Temperature: &greedy,
	})
	if err != nil {
		return CompareReport{}, fmt.Errorf("compare: candidate client: %w", err)
	}

	if diffs := compareEnvelopes(cfg.Reference.Envelope, cfg.Candidate.Envelope, cfg.RequireEnvelopeMatch); len(diffs) > 0 {
		return CompareReport{
			Schema:         CompareSchema,
			Reference:      redactEndpoint(cfg.Reference, refClient),
			Candidate:      redactEndpoint(cfg.Candidate, candClient),
			Verdict:        VerdictEnvelopeMismatch,
			EnvelopeDiffs:  diffs,
			ProvenanceNote: "External reference parity comparison; never a trantor-native-only throughput claim.",
		}, nil
	}

	prompts := cfg.Prompts
	if len(prompts) == 0 {
		prompts = defaultComparePrompts
	}

	refHooks := refClient.Hooks()
	candHooks := candClient.Hooks()
	refSpec := enginekit.EngineSpec{Model: enginekit.ModelTarget{ID: refClient.Model()}}
	candSpec := enginekit.EngineSpec{Model: enginekit.ModelTarget{ID: candClient.Model()}}

	results := make([]PromptComparison, 0, len(prompts))
	refTTFTs := make([]float64, 0, len(prompts))
	candTTFTs := make([]float64, 0, len(prompts))
	exactMatches := 0
	normMatches := 0
	prefixSum := 0.0
	anyError := false

	for i, p := range prompts {
		id := p.ID
		if id == "" {
			id = fmt.Sprintf("prompt-%d", i+1)
		}
		turn := enginekit.TurnRequest{
			SessionID: "compare",
			TenantID:  "compare",
			Prompt:    p.Prompt,
			MaxTokens: p.MaxTokens,
		}

		comp := PromptComparison{
			ID:     id,
			Prompt: p.Prompt,
		}

		refRes, refErr := refHooks.DecodeStep(ctx, refSpec, turn, enginekit.ScheduleDecision{Admitted: true, BatchSize: 1}, enginekit.ControlState{})
		if refErr != nil {
			comp.ReferenceError = refErr.Error()
			anyError = true
		} else {
			comp.ReferenceText = refRes.Text
			comp.ReferenceDigest = sha256Hex(refRes.Text)
			comp.ReferenceTTFTMs = refRes.TTFTMs
			if refRes.TauMsPerTok > 0 && refRes.Tokens > 0 {
				comp.ReferenceTokS = 1000.0 / refRes.TauMsPerTok
			}
			refTTFTs = append(refTTFTs, refRes.TTFTMs)
		}

		candRes, candErr := candHooks.DecodeStep(ctx, candSpec, turn, enginekit.ScheduleDecision{Admitted: true, BatchSize: 1}, enginekit.ControlState{})
		if candErr != nil {
			comp.CandidateError = candErr.Error()
			anyError = true
		} else {
			comp.CandidateText = candRes.Text
			comp.CandidateDigest = sha256Hex(candRes.Text)
			comp.CandidateTTFTMs = candRes.TTFTMs
			if candRes.TauMsPerTok > 0 && candRes.Tokens > 0 {
				comp.CandidateTokS = 1000.0 / candRes.TauMsPerTok
			}
			candTTFTs = append(candTTFTs, candRes.TTFTMs)
		}

		if refErr == nil && candErr == nil {
			nonEmpty := strings.TrimSpace(comp.ReferenceText) != "" && strings.TrimSpace(comp.CandidateText) != ""
			comp.ExactMatch = nonEmpty && comp.ReferenceText == comp.CandidateText
			comp.NormalizedMatch = nonEmpty && normalizeWhitespace(comp.ReferenceText) == normalizeWhitespace(comp.CandidateText)
			if nonEmpty {
				comp.CommonPrefixRatio = commonPrefixRatio(comp.ReferenceText, comp.CandidateText)
			}
			if comp.ExactMatch {
				exactMatches++
			}
			if comp.NormalizedMatch {
				normMatches++
			}
			prefixSum += comp.CommonPrefixRatio
		}

		results = append(results, comp)
	}

	meanPrefix := 0.0
	if len(results) > 0 {
		meanPrefix = prefixSum / float64(len(results))
	}

	verdict := "DIVERGED"
	switch {
	case anyError:
		verdict = "ERROR"
	case normMatches == len(results) && len(results) > 0:
		verdict = "MATCH"
	case normMatches > 0 || meanPrefix >= 0.5:
		verdict = "PARTIAL"
	}

	return CompareReport{
		Schema:                CompareSchema,
		Reference:             redactEndpoint(cfg.Reference, refClient),
		Candidate:             redactEndpoint(cfg.Candidate, candClient),
		TotalPrompts:          len(results),
		ExactMatches:          exactMatches,
		NormalizedMatches:     normMatches,
		MeanPrefixRatio:       meanPrefix,
		ReferenceMedianTTFTMs: median(refTTFTs),
		CandidateMedianTTFTMs: median(candTTFTs),
		Verdict:               verdict,
		ProvenanceNote:        "External reference parity comparison; never a trantor-native-only throughput claim.",
		Results:               results,
	}, nil
}

func redactEndpoint(ep CompareEndpoint, c *Client) CompareEndpoint {
	out := ep
	out.Kind = c.Profile().Kind
	out.BaseURL = c.BaseURL()
	out.Model = c.Model()
	if out.APIKey != "" || out.APIKeyEnv != "" {
		out.APIKey = "[REDACTED]"
	}
	return out
}

func normalizeWhitespace(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func commonPrefixRatio(a, b string) float64 {
	ra := []rune(a)
	rb := []rune(b)
	if len(ra) == 0 || len(rb) == 0 {
		return 0.0
	}
	maxLen := len(ra)
	if len(rb) > maxLen {
		maxLen = len(rb)
	}
	limit := len(ra)
	if len(rb) < limit {
		limit = len(rb)
	}
	prefix := 0
	for i := 0; i < limit; i++ {
		if ra[i] != rb[i] {
			break
		}
		prefix++
	}
	return float64(prefix) / float64(maxLen)
}

func (e *CompareEnvelope) resolvedStockClocks() (stock bool, known bool) {
	if e == nil {
		return false, false
	}
	if e.TDPRatio > stockTDPRatioMax || e.TDPPercent > 105.0 {
		return false, true
	}
	if e.StockClocks != nil {
		if e.Driver != nil && !e.Driver.StockClocks {
			return false, true
		}
		return *e.StockClocks, true
	}
	if e.Driver != nil {
		return e.Driver.StockClocks, true
	}
	if e.TDPRatio > 0 || e.TDPPercent > 0 {
		return true, true
	}
	return false, false
}

func (e *CompareEnvelope) resolvedDriver() *enginekit.DriverProvenance {
	if e == nil {
		return nil
	}
	if e.Driver == nil {
		return nil
	}
	d := *e.Driver
	d.Flags = maps.Clone(e.Driver.Flags)
	if strings.TrimSpace(d.DriverVersion) == "" && strings.TrimSpace(e.DriverVersion) != "" {
		d.DriverVersion = strings.TrimSpace(e.DriverVersion)
	}
	if stock, known := e.resolvedStockClocks(); known && !stock {
		d.StockClocks = false
		if d.Flags == nil {
			d.Flags = make(map[string]string, 1)
		}
		if _, exists := d.Flags["clock_state"]; !exists {
			d.Flags["clock_state"] = "[NON-STOCK]"
		}
	}
	return &d
}

func (e *CompareEnvelope) ResolvedEffectiveConfigDigest() string {
	if e == nil {
		return ""
	}
	if d := strings.TrimSpace(e.EffectiveConfigDigest); d != "" {
		return d
	}
	drv := e.resolvedDriver()
	if drv == nil {
		if stock, known := e.resolvedStockClocks(); known && !stock {
			drv = &enginekit.DriverProvenance{
				Implementation: enginekit.DriverImplUnknown,
				StockClocks:    false,
				Flags:          map[string]string{"clock_state": "[NON-STOCK]"},
			}
		}
	}
	return enginekit.ComputeEffectiveConfigDigest(drv, e.Compiler)
}

func compareEnvelopes(ref, cand *CompareEnvelope, required bool) []string {
	if ref == nil && cand == nil {
		if required {
			return []string{"envelope: missing on both reference and candidate"}
		}
		return nil
	}
	if ref == nil || cand == nil {
		if required {
			if ref == nil {
				return []string{"envelope: missing on reference"}
			}
			return []string{"envelope: missing on candidate"}
		}
		return nil
	}
	var diffs []string
	checkStr := func(field, a, b string) {
		a = strings.TrimSpace(a)
		b = strings.TrimSpace(b)
		if (required && (a != b)) || (!required && a != "" && b != "" && a != b) {
			diffs = append(diffs, fmt.Sprintf("%s: ref=%q cand=%q", field, a, b))
		}
	}
	checkStr("quantization", ref.Quantization, cand.Quantization)
	checkStr("kv_dtype", ref.KVDType, cand.KVDType)
	if (required && ref.ContextWindow != cand.ContextWindow) || (!required && ref.ContextWindow > 0 && cand.ContextWindow > 0 && ref.ContextWindow != cand.ContextWindow) {
		diffs = append(diffs, fmt.Sprintf("context_window: ref=%d cand=%d", ref.ContextWindow, cand.ContextWindow))
	}
	checkStr("gpu_arch", ref.GPUArch, cand.GPUArch)
	checkStr("driver_version", ref.DriverVersion, cand.DriverVersion)
	checkStr("chat_template_digest", ref.ChatTemplateDigest, cand.ChatTemplateDigest)

	refDrv := ref.resolvedDriver()
	candDrv := cand.resolvedDriver()
	if refDrv != nil && candDrv != nil {
		if err := enginekit.CheckEnvelopeCompatibility(*refDrv, *candDrv); err != nil {
			diffs = append(diffs, fmt.Sprintf("driver_envelope: %v", err))
		}
	} else if required && ((refDrv == nil) != (candDrv == nil)) {
		diffs = append(diffs, fmt.Sprintf("driver_provenance: ref_present=%t cand_present=%t", refDrv != nil, candDrv != nil))
	}

	refStock, refStockKnown := ref.resolvedStockClocks()
	candStock, candStockKnown := cand.resolvedStockClocks()
	if (refStockKnown && candStockKnown && refStock != candStock) || (required && refStockKnown != candStockKnown) {
		diffs = append(diffs, fmt.Sprintf("stock_clocks: ref=%t(known=%t,tdp=%.2f) cand=%t(known=%t,tdp=%.2f)",
			refStock, refStockKnown, ref.TDPRatio, candStock, candStockKnown, cand.TDPRatio))
	}

	refDigest := ref.ResolvedEffectiveConfigDigest()
	candDigest := cand.ResolvedEffectiveConfigDigest()
	if (required && refDigest != candDigest) || (!required && refDigest != "" && candDigest != "" && refDigest != candDigest) {
		diffs = append(diffs, fmt.Sprintf("effective_config_digest: ref=%q cand=%q", refDigest, candDigest))
	}
	return diffs
}

func median(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}
