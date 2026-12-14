package model

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Qwen38DraftPolicyReceiptSchema is the canonical schema version for draft policy receipts.
const Qwen38DraftPolicyReceiptSchema = "trantor/qwen38-draft-policy-receipt/v1"

// DraftSource identifies the closed vocabulary of supported draft mechanisms.
type DraftSource string

const (
	DraftSourceMTP          DraftSource = "mtp"
	DraftSourcePromptLookup DraftSource = "prompt_lookup"
	DraftSourceNGram        DraftSource = "ngram"
	DraftSourceNone         DraftSource = "none" // target-only decode
)

// ValidDraftSource checks whether the draft source belongs to the closed vocabulary.
func ValidDraftSource(s DraftSource) bool {
	switch s {
	case DraftSourceMTP, DraftSourcePromptLookup, DraftSourceNGram, DraftSourceNone:
		return true
	default:
		return false
	}
}

// DraftRejectionReason defines the closed vocabulary of reasons for rejecting candidate draft sources.
type DraftRejectionReason string

const (
	DraftRejectionNone                 DraftRejectionReason = ""
	DraftRejectionMutualExclusion      DraftRejectionReason = "mutual_exclusion"
	DraftRejectionLowAcceptance        DraftRejectionReason = "low_recent_acceptance"
	DraftRejectionSourceUnhealthy      DraftRejectionReason = "source_unhealthy"
	DraftRejectionPromptIneligible     DraftRejectionReason = "prompt_ineligible"
	DraftRejectionCacheInsufficient    DraftRejectionReason = "cache_state_insufficient"
	DraftRejectionPolicyDisabled       DraftRejectionReason = "disabled_by_policy"
	DraftRejectionLowerPriority        DraftRejectionReason = "lower_priority_fallback"
	DraftRejectionUnsupportedEnvelope  DraftRejectionReason = "unsupported_envelope"
	DraftRejectionIncompatibleStacking DraftRejectionReason = "incompatible_stacking_unauthorized"
	DraftRejectionConcurrencyExceeded  DraftRejectionReason = "decode_concurrency_exceeded"
)

// ValidDraftRejectionReason checks whether the rejection reason belongs to the closed vocabulary.
func ValidDraftRejectionReason(r DraftRejectionReason) bool {
	switch r {
	case DraftRejectionNone,
		DraftRejectionMutualExclusion,
		DraftRejectionLowAcceptance,
		DraftRejectionSourceUnhealthy,
		DraftRejectionPromptIneligible,
		DraftRejectionCacheInsufficient,
		DraftRejectionPolicyDisabled,
		DraftRejectionLowerPriority,
		DraftRejectionUnsupportedEnvelope,
		DraftRejectionIncompatibleStacking,
		DraftRejectionConcurrencyExceeded:
		return true
	default:
		return false
	}
}

const Qwen38MTPMaxConcurrentStreams = 1

const Qwen38MTPConcurrencyExceeded Qwen38MTPDowngradeReason = "decode_concurrency_exceeded"

// RejectedDraftSource records a rejected alternative alongside its typed rejection reason.
type RejectedDraftSource struct {
	Source DraftSource          `json:"source"`
	Reason DraftRejectionReason `json:"reason"`
	Detail string               `json:"detail,omitempty"`
}

// PromptCharacteristics describes the structural properties of an input prompt.
type PromptCharacteristics struct {
	TokenCount       int  `json:"token_count"`
	Repetitive       bool `json:"repetitive"`
	HasNGramMatch    bool `json:"has_ngram_match"`
	HasLookupMatch   bool `json:"has_lookup_match"`
	CodeOrStructured bool `json:"code_or_structured"`
}

// CacheCharacteristics captures prefix and KV cache state.
type CacheCharacteristics struct {
	PrefixCacheReady bool    `json:"prefix_cache_ready"`
	CacheHitRate     float64 `json:"cache_hit_rate"`
	ResidentTokens   int     `json:"resident_tokens"`
}

// DraftSourceHealth tracks operational availability and error counts.
type DraftSourceHealth struct {
	Healthy    bool   `json:"healthy"`
	ErrorCount int    `json:"error_count"`
	Detail     string `json:"detail,omitempty"`
}

// DraftSourcePerformance tracks empirical token proposal and acceptance statistics.
type DraftSourcePerformance struct {
	ProposedTokens int     `json:"proposed_tokens"`
	AcceptedTokens int     `json:"accepted_tokens"`
	AcceptanceRate float64 `json:"acceptance_rate"`
}

// DraftCandidateState groups eligibility, health, and performance for a draft source.
type DraftCandidateState struct {
	Source      DraftSource            `json:"source"`
	Eligible    bool                   `json:"eligible"`
	Health      DraftSourceHealth      `json:"health"`
	Performance DraftSourcePerformance `json:"performance"`
}

type SpeculationDecisionInput struct {
	MTPDraftsAvailable    int     `json:"mtp_drafts_available"`
	LookupDraftsAvailable int     `json:"lookup_drafts_available"`
	LookupTokenProb       float64 `json:"lookup_token_prob"`
	LookupWindow          int     `json:"lookup_window,omitempty"`
}

// Qwen38DraftPolicyInput contains contextual signals used to adjudicate draft source selection.
type Qwen38DraftPolicyInput struct {
	Prompt              PromptCharacteristics               `json:"prompt"`
	Cache               CacheCharacteristics                `json:"cache"`
	Candidates          map[DraftSource]DraftCandidateState `json:"candidates"`
	MTPEligibility      *Qwen38MTPEligibility               `json:"mtp_eligibility,omitempty"`
	AllowStacked        bool                                `json:"allow_stacked"`
	ExplicitStackAuth   bool                                `json:"explicit_stack_auth"`
	MinAcceptanceRate   float64                             `json:"min_acceptance_rate"`
	OperatorEnabled     bool                                `json:"operator_enabled"`
	ActiveDecodeStreams int                                 `json:"active_decode_streams"`
	Speculation         *SpeculationDecisionInput           `json:"speculation,omitempty"`
}

// Qwen38DraftPolicyReceipt witnesses the deterministic draft source decision.
type Qwen38DraftPolicyReceipt struct {
	SchemaVersion     string                   `json:"schema_version"`
	ChosenSource      DraftSource              `json:"chosen_source"`
	Engine            Qwen38MTPEngine          `json:"engine"`
	AllowStacked      bool                     `json:"allow_stacked"`
	StackedSources    []DraftSource            `json:"stacked_sources,omitempty"`
	Rejected          []RejectedDraftSource    `json:"rejected"`
	DowngradeReason   Qwen38MTPDowngradeReason `json:"downgrade_reason,omitempty"`
	DecisionLatencyNS uint64                   `json:"decision_latency_ns"`
	DraftWidth        int                      `json:"draft_width,omitempty"`
	ExpectedTPS       float64                  `json:"expected_tps,omitempty"`
	SpecProbe         bool                     `json:"spec_probe,omitempty"`
}

// Validate verifies that the receipt adheres to all schema and mutual-exclusion invariants.
func (r Qwen38DraftPolicyReceipt) Validate() error {
	if r.SchemaVersion != Qwen38DraftPolicyReceiptSchema {
		return fmt.Errorf("model: draft policy receipt schema %q, want %q", r.SchemaVersion, Qwen38DraftPolicyReceiptSchema)
	}
	if !ValidDraftSource(r.ChosenSource) {
		return fmt.Errorf("model: draft policy receipt invalid chosen source %q", r.ChosenSource)
	}
	if !validQwen38MTPEngine(r.Engine) {
		return fmt.Errorf("model: draft policy receipt invalid or foreign engine %q", r.Engine)
	}
	if r.ChosenSource == DraftSourceMTP {
		if r.Engine != Qwen38EngineMTP {
			return fmt.Errorf("model: draft policy receipt chosen MTP requires engine %q, got %q", Qwen38EngineMTP, r.Engine)
		}
	} else {
		if r.Engine != Qwen38EngineTargetDecode {
			return fmt.Errorf("model: draft policy receipt chosen non-MTP source %q requires engine %q, got %q", r.ChosenSource, Qwen38EngineTargetDecode, r.Engine)
		}
	}
	if r.ChosenSource == DraftSourceNone {
		if r.DowngradeReason == Qwen38MTPEligible {
			return errors.New("model: draft policy receipt target-only selection requires a non-empty downgrade reason")
		}
	}
	if !r.AllowStacked && len(r.StackedSources) > 0 {
		return errors.New("model: draft policy receipt has stacked sources without allow_stacked=true")
	}

	seenRejected := make(map[DraftSource]bool, len(r.Rejected))
	for _, rej := range r.Rejected {
		if !ValidDraftSource(rej.Source) {
			return fmt.Errorf("model: draft policy receipt rejected source %q is invalid", rej.Source)
		}
		if !ValidDraftRejectionReason(rej.Reason) || rej.Reason == DraftRejectionNone {
			return fmt.Errorf("model: draft policy receipt rejected source %q has invalid reason %q", rej.Source, rej.Reason)
		}
		if seenRejected[rej.Source] {
			return fmt.Errorf("model: draft policy receipt duplicate rejected entry for source %q", rej.Source)
		}
		seenRejected[rej.Source] = true
		if rej.Source == r.ChosenSource {
			return fmt.Errorf("model: draft policy receipt chosen source %q cannot appear in rejected list", rej.Source)
		}
	}

	return nil
}

var ErrDraftDeclinedConcurrency = errors.New("model: mtp draft declined: active decode concurrency exceeds threshold")

func (r Qwen38DraftPolicyReceipt) MTPDeclineError() error {
	for i := range r.Rejected {
		rej := &r.Rejected[i]
		if rej.Source == DraftSourceMTP && rej.Reason == DraftRejectionConcurrencyExceeded {
			return fmt.Errorf("%w: %s", ErrDraftDeclinedConcurrency, rej.Detail)
		}
	}
	return nil
}

type Qwen38CompositeDraftPolicy struct {
	mu                sync.RWMutex
	MinAcceptanceRate float64
	AllowStacked      bool
	SpecController    *SpeculationLMSController
}

// NewQwen38CompositeDraftPolicy constructs a default composite policy instance.
func NewQwen38CompositeDraftPolicy() *Qwen38CompositeDraftPolicy {
	return &Qwen38CompositeDraftPolicy{
		MinAcceptanceRate: 0.40,
		AllowStacked:      false,
	}
}

// SelectDraftSource deterministically adjudicates candidate draft sources and produces a witness receipt.
func (p *Qwen38CompositeDraftPolicy) SelectDraftSource(input Qwen38DraftPolicyInput) Qwen38DraftPolicyReceipt {
	start := time.Now()

	p.mu.RLock()
	defaultMinAcceptance := p.MinAcceptanceRate
	policyAllowStacked := p.AllowStacked
	specCtrl := p.SpecController
	p.mu.RUnlock()

	minAcceptance := defaultMinAcceptance
	if input.MinAcceptanceRate > 0 {
		minAcceptance = input.MinAcceptanceRate
	}

	effectiveAllowStacked := policyAllowStacked || input.AllowStacked

	allSources := []DraftSource{DraftSourceMTP, DraftSourcePromptLookup, DraftSourceNGram}

	if !input.OperatorEnabled {
		return qwen38PolicyDisabledReceipt(allSources, effectiveAllowStacked, start)
	}

	evals := make(map[DraftSource]qwen38DraftEvaluation, len(allSources))
	evals[DraftSourceMTP] = evaluateQwen38MTPCandidate(input, minAcceptance)
	evals[DraftSourcePromptLookup] = evaluateQwen38PromptLookupCandidate(input, minAcceptance)
	evals[DraftSourceNGram] = evaluateQwen38NGramCandidate(input, minAcceptance)

	canStack := effectiveAllowStacked && input.ExplicitStackAuth
	isExplicitLexicalStack := canStack && evals[DraftSourcePromptLookup].eligible && evals[DraftSourceNGram].eligible && !evals[DraftSourceMTP].eligible

	var sel qwen38DraftSelection
	if specCtrl != nil && input.Speculation != nil && !isExplicitLexicalStack {
		sel = resolveQwen38CostModelSelection(evals, allSources, specCtrl, input.Speculation)
	} else {
		sel = resolveQwen38DraftSelection(evals, allSources, effectiveAllowStacked, input.ExplicitStackAuth)
	}

	lat := uint64(time.Since(start).Nanoseconds())
	if lat == 0 {
		lat = 1
	}

	return Qwen38DraftPolicyReceipt{
		SchemaVersion:     Qwen38DraftPolicyReceiptSchema,
		ChosenSource:      sel.chosenSource,
		Engine:            sel.engine,
		AllowStacked:      effectiveAllowStacked,
		StackedSources:    sel.stackedSources,
		Rejected:          sel.rejected,
		DowngradeReason:   sel.downgradeReason,
		DecisionLatencyNS: lat,
		DraftWidth:        sel.draftWidth,
		ExpectedTPS:       sel.expectedTPS,
		SpecProbe:         sel.specProbe,
	}
}

type qwen38DraftEvaluation struct {
	eligible  bool
	rejection *RejectedDraftSource
}

func qwen38DraftRejected(src DraftSource, reason DraftRejectionReason, detail string) qwen38DraftEvaluation {
	return qwen38DraftEvaluation{
		eligible: false,
		rejection: &RejectedDraftSource{
			Source: src,
			Reason: reason,
			Detail: detail,
		},
	}
}

func qwen38LowAcceptanceDetail(rate, threshold float64) string {
	return fmt.Sprintf("acceptance rate %.2f < threshold %.2f", rate, threshold)
}

func qwen38PolicyDisabledReceipt(allSources []DraftSource, allowStacked bool, start time.Time) Qwen38DraftPolicyReceipt {
	rejected := make([]RejectedDraftSource, 0, len(allSources))
	for _, src := range allSources {
		rejected = append(rejected, RejectedDraftSource{
			Source: src,
			Reason: DraftRejectionPolicyDisabled,
			Detail: "operator policy disabled drafting",
		})
	}
	return Qwen38DraftPolicyReceipt{
		SchemaVersion:     Qwen38DraftPolicyReceiptSchema,
		ChosenSource:      DraftSourceNone,
		Engine:            Qwen38EngineTargetDecode,
		AllowStacked:      allowStacked,
		Rejected:          rejected,
		DowngradeReason:   Qwen38MTPDisabledByPolicy,
		DecisionLatencyNS: uint64(time.Since(start).Nanoseconds()),
	}
}

func evaluateQwen38MTPCandidate(input Qwen38DraftPolicyInput, minAcceptance float64) qwen38DraftEvaluation {
	mtpState, hasMTPState := input.Candidates[DraftSourceMTP]
	switch {
	case input.ActiveDecodeStreams > Qwen38MTPMaxConcurrentStreams:
		return qwen38DraftRejected(DraftSourceMTP, DraftRejectionConcurrencyExceeded,
			fmt.Sprintf("%d active decode streams exceed MTP max concurrent streams %d", input.ActiveDecodeStreams, Qwen38MTPMaxConcurrentStreams))
	case input.MTPEligibility != nil && !input.MTPEligibility.Eligible:
		return qwen38DraftRejected(DraftSourceMTP, DraftRejectionUnsupportedEnvelope, string(input.MTPEligibility.DowngradeReason))
	case hasMTPState && !mtpState.Eligible:
		return qwen38DraftRejected(DraftSourceMTP, DraftRejectionUnsupportedEnvelope, "mtp candidate marked ineligible")
	case hasMTPState && !mtpState.Health.Healthy:
		return qwen38DraftRejected(DraftSourceMTP, DraftRejectionSourceUnhealthy, mtpState.Health.Detail)
	case hasMTPState && mtpState.Performance.ProposedTokens > 0 && mtpState.Performance.AcceptanceRate < minAcceptance:
		return qwen38DraftRejected(DraftSourceMTP, DraftRejectionLowAcceptance, qwen38LowAcceptanceDetail(mtpState.Performance.AcceptanceRate, minAcceptance))
	case (input.MTPEligibility != nil && input.MTPEligibility.Eligible) || (hasMTPState && mtpState.Eligible):
		return qwen38DraftEvaluation{eligible: true}
	default:
		return qwen38DraftRejected(DraftSourceMTP, DraftRejectionUnsupportedEnvelope, "mtp eligibility not established")
	}
}

func evaluateQwen38PromptLookupCandidate(input Qwen38DraftPolicyInput, minAcceptance float64) qwen38DraftEvaluation {
	plState, hasPLState := input.Candidates[DraftSourcePromptLookup]
	switch {
	case !hasPLState || !plState.Eligible:
		return qwen38DraftRejected(DraftSourcePromptLookup, DraftRejectionUnsupportedEnvelope, "prompt lookup candidate not eligible")
	case !plState.Health.Healthy:
		return qwen38DraftRejected(DraftSourcePromptLookup, DraftRejectionSourceUnhealthy, plState.Health.Detail)
	case !input.Prompt.HasLookupMatch && !input.Prompt.Repetitive:
		return qwen38DraftRejected(DraftSourcePromptLookup, DraftRejectionPromptIneligible, "prompt lacks repeated tokens or matching lookup candidate spans")
	case !input.Cache.PrefixCacheReady && input.Prompt.TokenCount < 16:
		return qwen38DraftRejected(DraftSourcePromptLookup, DraftRejectionCacheInsufficient, "cold cache and short prompt insufficient for lookup retrieval")
	case plState.Performance.ProposedTokens > 0 && plState.Performance.AcceptanceRate < minAcceptance:
		return qwen38DraftRejected(DraftSourcePromptLookup, DraftRejectionLowAcceptance, qwen38LowAcceptanceDetail(plState.Performance.AcceptanceRate, minAcceptance))
	default:
		return qwen38DraftEvaluation{eligible: true}
	}
}

func evaluateQwen38NGramCandidate(input Qwen38DraftPolicyInput, minAcceptance float64) qwen38DraftEvaluation {
	ngState, hasNGState := input.Candidates[DraftSourceNGram]
	switch {
	case !hasNGState || !ngState.Eligible:
		return qwen38DraftRejected(DraftSourceNGram, DraftRejectionUnsupportedEnvelope, "ngram candidate not eligible")
	case !ngState.Health.Healthy:
		return qwen38DraftRejected(DraftSourceNGram, DraftRejectionSourceUnhealthy, ngState.Health.Detail)
	case !input.Prompt.HasNGramMatch && !input.Prompt.Repetitive:
		return qwen38DraftRejected(DraftSourceNGram, DraftRejectionPromptIneligible, "prompt lacks n-gram match patterns or repetitive structure")
	case ngState.Performance.ProposedTokens > 0 && ngState.Performance.AcceptanceRate < minAcceptance:
		return qwen38DraftRejected(DraftSourceNGram, DraftRejectionLowAcceptance, qwen38LowAcceptanceDetail(ngState.Performance.AcceptanceRate, minAcceptance))
	default:
		return qwen38DraftEvaluation{eligible: true}
	}
}

type qwen38DraftSelection struct {
	chosenSource    DraftSource
	engine          Qwen38MTPEngine
	downgradeReason Qwen38MTPDowngradeReason
	stackedSources  []DraftSource
	rejected        []RejectedDraftSource
	draftWidth      int
	expectedTPS     float64
	specProbe       bool
}

func resolveQwen38CostModelSelection(
	evals map[DraftSource]qwen38DraftEvaluation,
	allSources []DraftSource,
	ctrl *SpeculationLMSController,
	specIn *SpeculationDecisionInput,
) qwen38DraftSelection {
	mtpAvail := specIn.MTPDraftsAvailable
	if !evals[DraftSourceMTP].eligible {
		mtpAvail = 0
	}
	lookupAvail := specIn.LookupDraftsAvailable
	if !evals[DraftSourcePromptLookup].eligible {
		lookupAvail = 0
	}

	dec := ctrl.Decide(mtpAvail, lookupAvail, specIn.LookupTokenProb, specIn.LookupWindow)
	sel := qwen38DraftSelection{
		chosenSource: DraftSourceNone,
		engine:       Qwen38EngineTargetDecode,
		draftWidth:   dec.Width(),
		expectedTPS:  dec.Value,
		specProbe:    dec.Probe,
	}

	switch dec.Source {
	case SpecSourceMTP:
		sel.chosenSource = DraftSourceMTP
		sel.engine = Qwen38EngineMTP
	case SpecSourceLookup:
		sel.chosenSource = DraftSourcePromptLookup
		sel.engine = Qwen38EngineTargetDecode
	default:
		if evals[DraftSourceNGram].eligible {
			sel.chosenSource = DraftSourceNGram
			sel.engine = Qwen38EngineTargetDecode
		} else {
			sel.chosenSource = DraftSourceNone
			sel.engine = Qwen38EngineTargetDecode
			sel.downgradeReason = Qwen38MTPQualityOutsideEnvelope
		}
	}

	for _, src := range allSources {
		if src == sel.chosenSource {
			continue
		}
		if evals[src].eligible {
			detail := "cost model selected higher-throughput alternative"
			if sel.chosenSource == DraftSourceNone {
				detail = "cost model preferred plain decode"
			}
			sel.rejected = append(sel.rejected, RejectedDraftSource{
				Source: src,
				Reason: DraftRejectionLowAcceptance,
				Detail: detail,
			})
		} else if evals[src].rejection != nil {
			sel.rejected = append(sel.rejected, *evals[src].rejection)
		}
	}

	return sel
}

func resolveQwen38DraftSelection(evals map[DraftSource]qwen38DraftEvaluation, allSources []DraftSource, allowStacked, explicitStackAuth bool) qwen38DraftSelection {
	sel := qwen38DraftSelection{chosenSource: DraftSourceNone, engine: Qwen38EngineTargetDecode}

	var eligibleSources []DraftSource
	for _, src := range allSources {
		if evals[src].eligible {
			eligibleSources = append(eligibleSources, src)
		}
	}

	if len(eligibleSources) == 0 {
		sel.downgradeReason = Qwen38MTPQualityOutsideEnvelope
		for _, src := range allSources {
			if evals[src].rejection != nil {
				sel.rejected = append(sel.rejected, *evals[src].rejection)
				if src == DraftSourceMTP && evals[src].rejection.Reason == DraftRejectionLowAcceptance {
					sel.downgradeReason = Qwen38MTPQualityOutsideEnvelope
				} else if src == DraftSourceMTP && evals[src].rejection.Reason == DraftRejectionUnsupportedEnvelope {
					sel.downgradeReason = Qwen38MTPModelUnsupported
				} else if src == DraftSourceMTP && evals[src].rejection.Reason == DraftRejectionConcurrencyExceeded {
					sel.downgradeReason = Qwen38MTPConcurrencyExceeded
				}
			}
		}
		return sel
	}

	canStack := allowStacked && explicitStackAuth
	if canStack && evals[DraftSourcePromptLookup].eligible && evals[DraftSourceNGram].eligible && !evals[DraftSourceMTP].eligible {
		// Compatible lexical stacking explicitly authorized.
		sel.chosenSource = DraftSourcePromptLookup
		sel.stackedSources = []DraftSource{DraftSourcePromptLookup, DraftSourceNGram}
		if evals[DraftSourceMTP].rejection != nil {
			sel.rejected = append(sel.rejected, *evals[DraftSourceMTP].rejection)
		}
		return sel
	}

	if evals[DraftSourceMTP].eligible {
		sel.chosenSource = DraftSourceMTP
		sel.engine = Qwen38EngineMTP
	} else if evals[DraftSourcePromptLookup].eligible {
		sel.chosenSource = DraftSourcePromptLookup
	} else if evals[DraftSourceNGram].eligible {
		sel.chosenSource = DraftSourceNGram
	}

	for _, src := range allSources {
		if src == sel.chosenSource {
			continue
		}
		if evals[src].eligible {
			reason := DraftRejectionMutualExclusion
			detail := fmt.Sprintf("%s selected as primary; mutual exclusion forbids concurrent drafting", sel.chosenSource)
			if allowStacked && !explicitStackAuth {
				reason = DraftRejectionIncompatibleStacking
				detail = "stacking disallowed without explicit stacking authorization"
			}
			sel.rejected = append(sel.rejected, RejectedDraftSource{
				Source: src,
				Reason: reason,
				Detail: detail,
			})
		} else if evals[src].rejection != nil {
			sel.rejected = append(sel.rejected, *evals[src].rejection)
		}
	}
	return sel
}

const (
	Qwen38DraftShapeEnv = "QWENGINE_DRAFT_SHAPE"
	Qwen38SpecConfEnv   = "QWENGINE_SPEC_CONF"
)

type Qwen38DraftShapeConfig struct {
	Enabled      bool
	DefaultPower float64
	SlotPowers   []float64
	GreedyMix    []float64
}

func Qwen38DraftShapeFromEnv(lookup func(string) (string, bool)) Qwen38DraftShapeConfig {
	cfg := Qwen38DraftShapeConfig{DefaultPower: 1.0}
	if lookup == nil {
		return cfg
	}
	raw, ok := lookup(Qwen38DraftShapeEnv)
	if !ok {
		return cfg
	}
	v := strings.TrimSpace(raw)
	switch strings.ToLower(v) {
	case "", "0", "false", "off", "no":
		return cfg
	case "1", "true", "on", "yes":
		cfg.Enabled = true
		cfg.DefaultPower = 1.0
		cfg.SlotPowers = []float64{1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35}
		cfg.GreedyMix = []float64{0, 0.05, 0.08, 0.12, 0.15, 0.18, 0.20, 0.22}
		return cfg
	default:
		if p, err := strconv.ParseFloat(v, 64); err == nil && !math.IsNaN(p) && !math.IsInf(p, 0) && p > 0 {
			cfg.Enabled = true
			cfg.DefaultPower = p
		}
		return cfg
	}
}

func (c Qwen38DraftShapeConfig) slotParams(slot int) (power, mix float64) {
	power = c.DefaultPower
	if power <= 0 {
		power = 1.0
	}
	if slot >= 0 && slot < len(c.SlotPowers) && c.SlotPowers[slot] > 0 {
		power = c.SlotPowers[slot]
	}
	if slot >= 0 && slot < len(c.GreedyMix) && c.GreedyMix[slot] > 0 && c.GreedyMix[slot] < 1 {
		mix = c.GreedyMix[slot]
	}
	return power, mix
}

func ShapeDraftDistribution(probs []float64, slot int, cfg Qwen38DraftShapeConfig) ([]float64, error) {
	if len(probs) == 0 {
		return nil, errors.New("model: empty draft distribution")
	}
	out := make([]float64, len(probs))
	var sum float64
	argmax := 0
	for i, p := range probs {
		if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 {
			return nil, fmt.Errorf("model: invalid probability at %d: %v", i, p)
		}
		out[i] = p
		sum += p
		if p > out[argmax] {
			argmax = i
		}
	}
	if sum <= 0 {
		return nil, errors.New("model: draft distribution has zero mass")
	}
	inv := 1.0 / sum
	for i := range out {
		out[i] *= inv
	}
	if !cfg.Enabled {
		return out, nil
	}

	power, mix := cfg.slotParams(slot)
	if power != 1.0 {
		var pSum float64
		for i, p := range out {
			if p > 0 {
				shaped := math.Pow(p, power)
				out[i] = shaped
				pSum += shaped
			}
		}
		if pSum > 0 {
			invP := 1.0 / pSum
			for i := range out {
				out[i] *= invP
			}
		}
	}
	if mix > 0 && mix < 1 {
		for i := range out {
			out[i] *= (1.0 - mix)
		}
		out[argmax] += mix
	}
	return out, nil
}

func VerifyLosslessRejectionExpectation(target, draft []float64) ([]float64, error) {
	if len(target) == 0 || len(target) != len(draft) {
		return nil, fmt.Errorf("model: mismatched target/draft len %d/%d", len(target), len(draft))
	}
	n := len(target)
	res := make([]float64, n)
	var resSum, rejMass float64
	for i := 0; i < n; i++ {
		p, q := target[i], draft[i]
		if q <= 0 && p > 0 {
			return nil, fmt.Errorf("model: draft support zero where target positive at %d", i)
		}
		acc := q
		if p < q {
			acc = p
		}
		rejMass += q - acc
		if p > q {
			diff := p - q
			res[i] = diff
			resSum += diff
		}
	}
	emitted := make([]float64, n)
	for i := 0; i < n; i++ {
		acc := draft[i]
		if target[i] < draft[i] {
			acc = target[i]
		}
		extra := 0.0
		if resSum > 0 {
			extra = rejMass * (res[i] / resSum)
		}
		emitted[i] = acc + extra
	}
	return emitted, nil
}

type Qwen38SpecConfidenceConfig struct {
	Tau float64
}

func Qwen38SpecConfidenceFromEnv(lookup func(string) (string, bool)) Qwen38SpecConfidenceConfig {
	if lookup == nil {
		return Qwen38SpecConfidenceConfig{}
	}
	raw, ok := lookup(Qwen38SpecConfEnv)
	if !ok {
		return Qwen38SpecConfidenceConfig{}
	}
	tau, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
	if err != nil || math.IsNaN(tau) || math.IsInf(tau, 0) || tau <= 0 {
		return Qwen38SpecConfidenceConfig{}
	}
	if tau > 1 {
		tau = 1
	}
	return Qwen38SpecConfidenceConfig{Tau: tau}
}

func SelectCausalConfidenceWidth(stepProbs []float64, dists [][]float64, tau float64) int {
	n := len(dists)
	if n == 0 || tau <= 0 {
		return n
	}
	prefix := 1.0
	for j := 0; j < n; j++ {
		var coll float64
		for _, p := range dists[j] {
			if p > 0 && !math.IsNaN(p) && !math.IsInf(p, 0) {
				coll += p * p
			}
		}
		if prefix*coll < tau {
			return j
		}
		if j < len(stepProbs) {
			qp := stepProbs[j]
			if qp < 0 {
				qp = 0
			} else if qp > 1 {
				qp = 1
			}
			prefix *= qp
		}
	}
	return n
}
