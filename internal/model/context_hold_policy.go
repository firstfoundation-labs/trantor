package model

const (
	// DefaultContextHoldProposalRows is the baseline DFlash2 proposal pass width.
	DefaultContextHoldProposalRows = 16
	// CompactContextHoldProposalRows is the narrower proposal pass width used
	// when the opt-in context-hold policy qualifies every member in a batch.
	CompactContextHoldProposalRows = 8
	// DefaultContextHoldMaxAbsorbedTokens is the exclusive upper bound on
	// absorbed target-context tokens for selecting the compact proposal pass.
	DefaultContextHoldMaxAbsorbedTokens = 16384
	// DefaultContextHoldMaxDraftTokens is the inclusive upper bound on
	// requested draft tokens for selecting the compact proposal pass.
	DefaultContextHoldMaxDraftTokens = 7
)

// ContextHoldPolicy configures the opt-in, default-off proposal row selection
// rule for DFlash2 speculative decoding batches.
type ContextHoldPolicy struct {
	Enabled                        bool
	MaxAbsorbedTargetContextTokens int
	MaxDraftTokens                 int
	CompactProposalRows            int
	DefaultProposalRows            int
}

// DefaultContextHoldPolicy returns the default-off context-hold policy with
// standard trantor thresholds.
func DefaultContextHoldPolicy() ContextHoldPolicy {
	return ContextHoldPolicy{
		Enabled:                        false,
		MaxAbsorbedTargetContextTokens: DefaultContextHoldMaxAbsorbedTokens,
		MaxDraftTokens:                 DefaultContextHoldMaxDraftTokens,
		CompactProposalRows:            CompactContextHoldProposalRows,
		DefaultProposalRows:            DefaultContextHoldProposalRows,
	}
}

// ContextHoldMember describes the per-member context and draft state evaluated
// by ContextHoldPolicy.
type ContextHoldMember struct {
	// AbsorbedTargetContextTokens is the number of target-context tokens
	// already absorbed into the active sequence. Row selection gates on this
	// count, not on PromptCacheHitTokens.
	AbsorbedTargetContextTokens int
	// PromptCacheHitTokens records prompt-cache hits for observability; it is
	// intentionally excluded from the compact-row gate.
	PromptCacheHitTokens int
	// RequestedDraftTokens is the number of draft tokens requested for this
	// proposal step.
	RequestedDraftTokens int
	// HasExplicitLaneShape reports whether the member specifies an explicit
	// lane shape that must keep the baseline 16-row proposal pass.
	HasExplicitLaneShape bool
}

// ContextHoldDecision reports the selected proposal row count and the reason
// for the choice.
type ContextHoldDecision struct {
	ProposalRows int
	Compact      bool
	Reason       string
}

func (p ContextHoldPolicy) normalized() ContextHoldPolicy {
	if p.DefaultProposalRows <= 0 {
		p.DefaultProposalRows = DefaultContextHoldProposalRows
	}
	if p.CompactProposalRows <= 0 {
		p.CompactProposalRows = CompactContextHoldProposalRows
	}
	if p.MaxAbsorbedTargetContextTokens <= 0 {
		p.MaxAbsorbedTargetContextTokens = DefaultContextHoldMaxAbsorbedTokens
	}
	if p.MaxDraftTokens <= 0 {
		p.MaxDraftTokens = DefaultContextHoldMaxDraftTokens
	}
	return p
}

// SelectProposalRows chooses between the compact 8-row and baseline 16-row
// DFlash2 proposal pass. The compact pass is selected only when the policy is
// explicitly enabled, the batch is non-empty, and every member has strictly
// fewer than MaxAbsorbedTargetContextTokens absorbed target-context tokens,
// requests at most MaxDraftTokens drafts, and has no explicit lane shape.
func (p ContextHoldPolicy) SelectProposalRows(members []ContextHoldMember) ContextHoldDecision {
	cfg := p.normalized()
	if !cfg.Enabled {
		return ContextHoldDecision{
			ProposalRows: cfg.DefaultProposalRows,
			Compact:      false,
			Reason:       "policy-disabled",
		}
	}
	if len(members) == 0 {
		return ContextHoldDecision{
			ProposalRows: cfg.DefaultProposalRows,
			Compact:      false,
			Reason:       "empty-batch",
		}
	}
	for _, m := range members {
		if m.AbsorbedTargetContextTokens < 0 || m.RequestedDraftTokens < 0 {
			return ContextHoldDecision{
				ProposalRows: cfg.DefaultProposalRows,
				Compact:      false,
				Reason:       "invalid-member-metrics",
			}
		}
		if m.HasExplicitLaneShape {
			return ContextHoldDecision{
				ProposalRows: cfg.DefaultProposalRows,
				Compact:      false,
				Reason:       "explicit-lane-shape",
			}
		}
		if m.AbsorbedTargetContextTokens >= cfg.MaxAbsorbedTargetContextTokens {
			return ContextHoldDecision{
				ProposalRows: cfg.DefaultProposalRows,
				Compact:      false,
				Reason:       "absorbed-context-threshold",
			}
		}
		if m.RequestedDraftTokens > cfg.MaxDraftTokens {
			return ContextHoldDecision{
				ProposalRows: cfg.DefaultProposalRows,
				Compact:      false,
				Reason:       "draft-budget-exceeded",
			}
		}
	}
	return ContextHoldDecision{
		ProposalRows: cfg.CompactProposalRows,
		Compact:      true,
		Reason:       "compact-short-shallow-batch",
	}
}
