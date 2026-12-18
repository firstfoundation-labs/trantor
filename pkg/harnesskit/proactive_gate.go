package harnesskit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
)

const ProactivePolicyRevision = "mandate-v3"

const maxDirectionEvidenceLen = 700

type ProactiveMode string

const (
	ProactiveModeOff     ProactiveMode = "off"
	ProactiveModeObserve ProactiveMode = "observe"
	ProactiveModeAuto    ProactiveMode = "auto"
)

type Admission string

const (
	AdmissionIgnore   Admission = "ignore"
	AdmissionInferred Admission = "inferred"
	AdmissionExplicit Admission = "explicit"
)

func AdmissionStrength(a Admission) int {
	switch a {
	case AdmissionInferred:
		return 1
	case AdmissionExplicit:
		return 2
	default:
		return 0
	}
}

type AdmissionCell string

const (
	CellListedUnaddressed   AdmissionCell = "listed_unaddressed"
	CellUnlistedAddressed   AdmissionCell = "unlisted_addressed"
	CellUnlistedUnaddressed AdmissionCell = "unlisted_unaddressed"
)

type AdmissionRow struct {
	ListedUnaddressed   Admission `json:"listed_unaddressed,omitempty"`
	UnlistedAddressed   Admission `json:"unlisted_addressed,omitempty"`
	UnlistedUnaddressed Admission `json:"unlisted_unaddressed,omitempty"`
}

func DefaultAdmissionRow() AdmissionRow {
	return AdmissionRow{
		ListedUnaddressed:   AdmissionInferred,
		UnlistedAddressed:   AdmissionIgnore,
		UnlistedUnaddressed: AdmissionIgnore,
	}
}

type Rule struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Enabled     bool   `json:"enabled"`
	Instruction string `json:"instruction"`
}

func IsValidRuleID(id string) bool {
	if len(id) == 0 || len(id) > 80 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		isAlphaNum := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
		if !isAlphaNum && c != '_' && c != '-' {
			return false
		}
	}
	return true
}

type AllowedActor struct {
	ID   string `json:"id"`
	Name string `json:"name,omitempty"`
}

type SourcePolicy struct {
	Allowed   []AllowedActor          `json:"allowed,omitempty"`
	Bots      []AllowedActor          `json:"bots,omitempty"`
	Admission map[string]AdmissionRow `json:"admission,omitempty"`
}

type ProactivePolicy struct {
	Mode               ProactiveMode           `json:"mode"`
	Rules              []Rule                  `json:"rules"`
	Sources            map[string]SourcePolicy `json:"sources,omitempty"`
	Paused             bool                    `json:"paused,omitempty"`
	EvalTimeoutSeconds int                     `json:"eval_timeout_seconds,omitempty"`
}

func (p ProactivePolicy) EffectiveMode() ProactiveMode {
	if p.Mode == "" {
		return ProactiveModeObserve
	}
	return p.Mode
}

func (p ProactivePolicy) Validate() error {
	switch p.EffectiveMode() {
	case ProactiveModeOff, ProactiveModeObserve, ProactiveModeAuto:
	default:
		return &Error{Code: CodeInvalid, Op: "policy", Err: fmt.Errorf("invalid proactive mode %q", p.Mode)}
	}
	seenRules := make(map[string]struct{}, len(p.Rules))
	for _, r := range p.Rules {
		if !IsValidRuleID(r.ID) {
			return &Error{Code: CodeInvalid, Op: "policy", Err: fmt.Errorf("invalid rule id %q", r.ID)}
		}
		if _, dup := seenRules[r.ID]; dup {
			return &Error{Code: CodeConflict, Op: "policy", Err: fmt.Errorf("duplicate rule id %q", r.ID)}
		}
		seenRules[r.ID] = struct{}{}
		if strings.TrimSpace(r.Name) == "" {
			return &Error{Code: CodeInvalid, Op: "policy", Err: fmt.Errorf("rule %q requires name", r.ID)}
		}
		if strings.TrimSpace(r.Instruction) == "" {
			return &Error{Code: CodeInvalid, Op: "policy", Err: fmt.Errorf("rule %q requires instruction", r.ID)}
		}
	}
	for srcName, src := range p.Sources {
		for rowName, row := range src.Admission {
			if err := validateAdmissionRow(srcName, rowName, row); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateAdmissionRow(source, row string, r AdmissionRow) error {
	if r.ListedUnaddressed != "" && r.ListedUnaddressed != AdmissionIgnore && r.ListedUnaddressed != AdmissionInferred {
		return &Error{Code: CodeInvalid, Op: "policy", Err: fmt.Errorf("source %q row %q: invalid listed_unaddressed admission %q", source, row, r.ListedUnaddressed)}
	}
	if r.UnlistedAddressed != "" && r.UnlistedAddressed != AdmissionIgnore && r.UnlistedAddressed != AdmissionInferred && r.UnlistedAddressed != AdmissionExplicit {
		return &Error{Code: CodeInvalid, Op: "policy", Err: fmt.Errorf("source %q row %q: invalid unlisted_addressed admission %q", source, row, r.UnlistedAddressed)}
	}
	if r.UnlistedUnaddressed != "" && r.UnlistedUnaddressed != AdmissionIgnore && r.UnlistedUnaddressed != AdmissionInferred {
		return &Error{Code: CodeInvalid, Op: "policy", Err: fmt.Errorf("source %q row %q: invalid unlisted_unaddressed admission %q", source, row, r.UnlistedUnaddressed)}
	}
	return nil
}

type AddressedKind string

const (
	AddressedNone    AddressedKind = ""
	AddressedMention AddressedKind = "mention"
	AddressedDirect  AddressedKind = "direct"
)

type ActorRef struct {
	Source string `json:"source"`
	ID     string `json:"id"`
}

type ProactiveTrigger struct {
	ID        string         `json:"id,omitempty"`
	Source    string         `json:"source"`
	Actor     ActorRef       `json:"actor"`
	Human     bool           `json:"human"`
	Addressed AddressedKind  `json:"addressed,omitempty"`
	Meta      map[string]any `json:"meta,omitempty"`
}

type ScopeResolution struct {
	Listened bool   `json:"listened"`
	Observed bool   `json:"observed"`
	Row      string `json:"row,omitempty"`
}

type MandateVia string

const (
	ViaAddressed MandateVia = "addressed"
	ViaFollowup  MandateVia = "followup"
	ViaAdmission MandateVia = "admission"
	ViaBot       MandateVia = "bot"
	ViaListed    MandateVia = "listed"
)

type MandateObservation struct {
	Mode ProactiveMode `json:"mode,omitempty"`
}

type MandateBasis struct {
	Source      string              `json:"source,omitempty"`
	Scope       map[string]any      `json:"scope,omitempty"`
	Row         string              `json:"row,omitempty"`
	Sender      string              `json:"sender,omitempty"`
	Rules       []string            `json:"rules,omitempty"`
	Via         MandateVia          `json:"via"`
	Cell        AdmissionCell       `json:"cell,omitempty"`
	Addressed   AddressedKind       `json:"addressed,omitempty"`
	Observation *MandateObservation `json:"observation,omitempty"`
}

type GateReason string

const (
	GateReasonNotHuman         GateReason = "not_human"
	GateReasonNotAMember       GateReason = "not_a_member"
	GateReasonAdmissionIgnored GateReason = "admission_ignored"
	GateReasonNoMention        GateReason = "no_mention"
)

type GateResult struct {
	Admissible bool         `json:"admissible"`
	Strength   Admission    `json:"strength,omitempty"`
	Basis      MandateBasis `json:"basis,omitempty"`
	Reason     GateReason   `json:"reason,omitempty"`
}

func (p ProactivePolicy) Gate(trigger ProactiveTrigger, scope ScopeResolution, threadParticipating bool) GateResult {
	mode := p.EffectiveMode()
	actor := trigger.Actor
	if actor.Source == "" {
		actor.Source = trigger.Source
	}
	if !trigger.Human {
		return p.machineGate(trigger, actor, scope, mode)
	}
	allowed, isAllowed := p.allowedSender(actor)
	row := ""
	if scope.Listened {
		row = scope.Row
	}
	recorded := MandateBasis{
		Source: trigger.Source,
		Scope:  cloneAnyMap(trigger.Meta),
		Row:    row,
	}
	if isAllowed {
		recorded.Sender = actorDisplayName(allowed)
	}
	if isAllowed && trigger.Addressed != AddressedNone {
		basis := recorded
		basis.Via = ViaAddressed
		basis.Addressed = trigger.Addressed
		return GateResult{Admissible: true, Strength: AdmissionExplicit, Basis: basis}
	}
	cell := admissionCellFor(isAllowed, trigger.Addressed != AddressedNone)
	receivable := trigger.Addressed != AddressedNone || (scope.Listened && scope.Observed)
	admission := AdmissionIgnore
	if receivable {
		admission = p.admissionOf(trigger.Source, row, cell)
	}
	basis := recorded
	basis.Via = ViaAdmission
	basis.Cell = cell
	basis.Addressed = trigger.Addressed
	if admission == AdmissionExplicit {
		return GateResult{Admissible: true, Strength: AdmissionExplicit, Basis: basis}
	}
	if !(trigger.Addressed == AddressedDirect && !isAllowed) && (isAllowed || mode != ProactiveModeOff) && threadParticipating {
		strength := AdmissionInferred
		if isAllowed {
			strength = AdmissionExplicit
		}
		followup := recorded
		followup.Via = ViaFollowup
		return GateResult{Admissible: true, Strength: strength, Basis: followup}
	}
	if admission == AdmissionInferred && mode != ProactiveModeOff {
		basis.Observation = &MandateObservation{Mode: mode}
		return GateResult{Admissible: true, Strength: AdmissionInferred, Basis: basis}
	}
	reason := GateReasonNoMention
	if !isAllowed {
		reason = GateReasonNotAMember
	} else if receivable && admission == AdmissionIgnore {
		reason = GateReasonAdmissionIgnored
	}
	return GateResult{Admissible: false, Reason: reason}
}

func (p ProactivePolicy) machineGate(trigger ProactiveTrigger, actor ActorRef, scope ScopeResolution, mode ProactiveMode) GateResult {
	var bot AllowedActor
	var isBot bool
	if actor.ID != "" {
		bot, isBot = p.listedBot(actor)
		if !isBot {
			return GateResult{Admissible: false, Reason: GateReasonNotHuman}
		}
	}
	if !scope.Listened || !(trigger.Addressed != AddressedNone || scope.Observed) {
		return GateResult{Admissible: false, Reason: GateReasonNotHuman}
	}
	recorded := MandateBasis{
		Source: trigger.Source,
		Scope:  cloneAnyMap(trigger.Meta),
		Row:    scope.Row,
	}
	if isBot {
		if mode == ProactiveModeOff {
			return GateResult{Admissible: false, Reason: GateReasonAdmissionIgnored}
		}
		basis := recorded
		basis.Via = ViaBot
		basis.Sender = actorDisplayName(bot)
		basis.Addressed = trigger.Addressed
		basis.Observation = &MandateObservation{Mode: mode}
		return GateResult{Admissible: true, Strength: AdmissionInferred, Basis: basis}
	}
	cell := CellUnlistedUnaddressed
	if p.admissionOf(trigger.Source, scope.Row, cell) != AdmissionInferred || mode == ProactiveModeOff {
		return GateResult{Admissible: false, Reason: GateReasonAdmissionIgnored}
	}
	basis := recorded
	basis.Via = ViaAdmission
	basis.Cell = cell
	basis.Observation = &MandateObservation{Mode: mode}
	return GateResult{Admissible: true, Strength: AdmissionInferred, Basis: basis}
}

type TargetBasis string

const (
	TargetBasisSpecified        TargetBasis = "specified"
	TargetBasisExistingStandard TargetBasis = "existing-standard"
	TargetBasisUndetermined     TargetBasis = "undetermined"
)

type DirectionCheck struct {
	ImplementationRequested bool        `json:"implementation_requested"`
	TargetBasis             TargetBasis `json:"target_basis"`
	RequiresDesignDecision  bool        `json:"requires_design_decision"`
	Evidence                string      `json:"evidence"`
}

func (d DirectionCheck) DirectionAllowed() bool {
	if !d.ImplementationRequested || d.RequiresDesignDecision {
		return false
	}
	if d.TargetBasis != TargetBasisSpecified && d.TargetBasis != TargetBasisExistingStandard {
		return false
	}
	trimmed := strings.TrimSpace(d.Evidence)
	return trimmed != "" && len(trimmed) <= maxDirectionEvidenceLen
}

type AssessmentDecision string

const (
	DecisionAccept      AssessmentDecision = "accept"
	DecisionIgnore      AssessmentDecision = "ignore"
	DecisionUnavailable AssessmentDecision = "unavailable"
)

type AssessmentReasonCode string

const (
	ReasonDirectionUnsettled AssessmentReasonCode = "directionUnsettled"
	ReasonNoRuleMatched      AssessmentReasonCode = "noRuleMatched"
	ReasonObserved           AssessmentReasonCode = "observed"
)

type RuleMatch struct {
	RuleID string `json:"rule_id"`
	Reason string `json:"reason"`
}

type RuleAssessment struct {
	RuleID  string `json:"rule_id"`
	Reason  string `json:"reason"`
	Matched bool   `json:"matched"`
}

type AssessmentProposal struct {
	Title        string `json:"title"`
	Scope        string `json:"scope"`
	WorktreeName string `json:"worktree_name,omitempty"`
}

type AssessmentAudit struct {
	Matches         []RuleMatch         `json:"matches"`
	RuleAssessments []RuleAssessment    `json:"rule_assessments"`
	Direction       *DirectionCheck     `json:"direction,omitempty"`
	IntentEvidence  string              `json:"intent_evidence,omitempty"`
	WouldAccept     bool                `json:"would_accept,omitempty"`
	Proposal        *AssessmentProposal `json:"proposal,omitempty"`
}

type Assessment struct {
	Decision        AssessmentDecision `json:"decision"`
	RuleAssessments []RuleAssessment   `json:"rule_assessments"`
	Direction       *DirectionCheck    `json:"direction,omitempty"`
	Title           string             `json:"title"`
	Scope           string             `json:"scope"`
	Reason          string             `json:"reason"`
	IntentEvidence  string             `json:"intent_evidence,omitempty"`
	Acknowledgement string             `json:"acknowledgement,omitempty"`
	WorktreeName    string             `json:"worktree_name,omitempty"`
}

type AssessmentOutcome struct {
	Kind            AssessmentDecision   `json:"kind"`
	Title           string               `json:"title,omitempty"`
	Scope           string               `json:"scope,omitempty"`
	Reason          string               `json:"reason,omitempty"`
	ReasonCode      AssessmentReasonCode `json:"reason_code,omitempty"`
	Acknowledgement string               `json:"acknowledgement,omitempty"`
	WorktreeName    string               `json:"worktree_name,omitempty"`
	Rules           []string             `json:"rules,omitempty"`
	Audit           AssessmentAudit      `json:"audit"`
}

func (p ProactivePolicy) Assess(assessment Assessment, strength Admission) (AssessmentOutcome, error) {
	enabled := make(map[string]struct{}, len(p.Rules))
	for _, r := range p.Rules {
		if r.Enabled {
			enabled[r.ID] = struct{}{}
		}
	}
	seen := make(map[string]struct{}, len(assessment.RuleAssessments))
	for _, ra := range assessment.RuleAssessments {
		if _, ok := enabled[ra.RuleID]; !ok {
			return AssessmentOutcome{}, &Error{Code: CodeInvalid, Op: "assess", Err: fmt.Errorf("rule %q is unknown or disabled", ra.RuleID)}
		}
		if _, dup := seen[ra.RuleID]; dup {
			return AssessmentOutcome{}, &Error{Code: CodeInvalid, Op: "assess", Err: fmt.Errorf("duplicate rule assessment %q", ra.RuleID)}
		}
		seen[ra.RuleID] = struct{}{}
	}
	if len(seen) != len(enabled) {
		return AssessmentOutcome{}, &Error{Code: CodeInvalid, Op: "assess", Err: errors.New("rule_assessments must cover every enabled rule exactly once")}
	}
	matches := make([]RuleMatch, 0, len(assessment.RuleAssessments))
	for _, ra := range assessment.RuleAssessments {
		if ra.Matched {
			matches = append(matches, RuleMatch{RuleID: ra.RuleID, Reason: ra.Reason})
		}
	}
	var dirCopy *DirectionCheck
	if assessment.Direction != nil {
		d := *assessment.Direction
		dirCopy = &d
	}
	audit := AssessmentAudit{
		Matches:         matches,
		RuleAssessments: slices.Clone(assessment.RuleAssessments),
		Direction:       dirCopy,
		IntentEvidence:  assessment.IntentEvidence,
	}
	if assessment.Decision != DecisionAccept {
		return AssessmentOutcome{
			Kind:   assessment.Decision,
			Reason: assessment.Reason,
			Audit:  audit,
		}, nil
	}
	if assessment.Direction == nil || !assessment.Direction.DirectionAllowed() {
		return AssessmentOutcome{
			Kind:       DecisionIgnore,
			ReasonCode: ReasonDirectionUnsettled,
			Audit:      audit,
		}, nil
	}
	if len(matches) == 0 {
		return AssessmentOutcome{
			Kind:       DecisionIgnore,
			ReasonCode: ReasonNoRuleMatched,
			Audit:      audit,
		}, nil
	}
	if strings.TrimSpace(assessment.IntentEvidence) == "" {
		return AssessmentOutcome{}, &Error{Code: CodeInvalid, Op: "assess", Err: errors.New("acceptance requires intent_evidence")}
	}
	if strength == AdmissionInferred && p.EffectiveMode() != ProactiveModeAuto {
		audit.WouldAccept = true
		audit.Proposal = &AssessmentProposal{
			Title:        assessment.Title,
			Scope:        assessment.Scope,
			WorktreeName: assessment.WorktreeName,
		}
		return AssessmentOutcome{
			Kind:       DecisionIgnore,
			Reason:     assessment.Reason,
			ReasonCode: ReasonObserved,
			Audit:      audit,
		}, nil
	}
	ruleIDs := make([]string, len(matches))
	for i, m := range matches {
		ruleIDs[i] = m.RuleID
	}
	return AssessmentOutcome{
		Kind:            DecisionAccept,
		Title:           assessment.Title,
		Scope:           assessment.Scope,
		Reason:          assessment.Reason,
		Acknowledgement: assessment.Acknowledgement,
		WorktreeName:    assessment.WorktreeName,
		Rules:           ruleIDs,
		Audit:           audit,
	}, nil
}

type Mandate struct {
	Strength      Admission    `json:"strength"`
	PolicyVersion string       `json:"policy_version"`
	Basis         MandateBasis `json:"basis"`
	Actor         ActorRef     `json:"actor"`
	Scope         string       `json:"scope"`
}

func (p ProactivePolicy) IssueMandate(gate GateResult, outcome AssessmentOutcome, actor ActorRef) (Mandate, error) {
	if !gate.Admissible {
		return Mandate{}, &Error{Code: CodeDenied, Op: "mandate", Err: errors.New("gate result is not admissible")}
	}
	if outcome.Kind != DecisionAccept {
		return Mandate{}, &Error{Code: CodeDenied, Op: "mandate", Err: fmt.Errorf("assessment outcome %q is not accept", outcome.Kind)}
	}
	basis := gate.Basis
	basis.Scope = cloneAnyMap(gate.Basis.Scope)
	basis.Rules = slices.Clone(outcome.Rules)
	if gate.Basis.Observation != nil {
		obs := *gate.Basis.Observation
		basis.Observation = &obs
	}
	return Mandate{
		Strength:      gate.Strength,
		PolicyVersion: p.PolicyVersion(),
		Basis:         basis,
		Actor:         actor,
		Scope:         outcome.Scope,
	}, nil
}

type canonicalProactivePolicy struct {
	Revision string                  `json:"revision"`
	Mode     ProactiveMode           `json:"mode"`
	Rules    []Rule                  `json:"rules"`
	Sources  map[string]SourcePolicy `json:"sources"`
}

func (p ProactivePolicy) PolicyVersion() string {
	rules := p.Rules
	if rules == nil {
		rules = []Rule{}
	}
	sources := make(map[string]SourcePolicy, len(p.Sources))
	for k, v := range p.Sources {
		norm := SourcePolicy{
			Allowed:   v.Allowed,
			Bots:      v.Bots,
			Admission: v.Admission,
		}
		if norm.Allowed == nil {
			norm.Allowed = []AllowedActor{}
		}
		if norm.Bots == nil {
			norm.Bots = []AllowedActor{}
		}
		if norm.Admission == nil {
			norm.Admission = map[string]AdmissionRow{}
		}
		sources[k] = norm
	}
	payload := canonicalProactivePolicy{
		Revision: ProactivePolicyRevision,
		Mode:     p.EffectiveMode(),
		Rules:    rules,
		Sources:  sources,
	}
	raw, _ := json.Marshal(payload)
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func (p ProactivePolicy) AdmitsInferred(ruleIDs []string) bool {
	return p.EffectiveMode() == ProactiveModeAuto && len(ruleIDs) > 0 && p.allRulesEnabled(ruleIDs)
}

func (p ProactivePolicy) Revalidate(mandate Mandate, scope ScopeResolution) bool {
	if !scope.Listened {
		return false
	}
	mode := p.EffectiveMode()
	basis := mandate.Basis
	actor := mandate.Actor
	if actor.Source == "" {
		actor.Source = basis.Source
	}
	if basis.Via == ViaFollowup {
		return mandate.Strength == AdmissionExplicit || (mode == ProactiveModeAuto && p.allRulesEnabled(basis.Rules))
	}
	if basis.Via == ViaBot {
		_, isBot := p.listedBot(actor)
		return isBot && mode == ProactiveModeAuto && p.allRulesEnabled(basis.Rules)
	}
	if basis.Via == ViaAdmission {
		_, listed := p.allowedSender(actor)
		if basis.Cell == CellUnlistedAddressed && listed {
			return true
		}
		nowCell := basis.Cell
		if nowCell == CellUnlistedUnaddressed && listed {
			nowCell = CellListedUnaddressed
		}
		if nowCell == CellListedUnaddressed && !listed {
			return false
		}
		admission := p.admissionOf(basis.Source, scope.Row, nowCell)
		if AdmissionStrength(admission) < AdmissionStrength(mandate.Strength) {
			return false
		}
		if mandate.Strength == AdmissionExplicit {
			return true
		}
	} else {
		if _, listed := p.allowedSender(actor); !listed {
			return false
		}
	}
	if (basis.Via == ViaAdmission || basis.Via == ViaListed || basis.Via == ViaBot) && basis.Observation != nil {
		return mode == ProactiveModeAuto && p.allRulesEnabled(basis.Rules)
	}
	return true
}

func (p ProactivePolicy) allowedSender(actor ActorRef) (AllowedActor, bool) {
	src, ok := p.Sources[actor.Source]
	if !ok {
		return AllowedActor{}, false
	}
	for _, entry := range src.Allowed {
		if strings.EqualFold(entry.ID, actor.ID) {
			return entry, true
		}
	}
	return AllowedActor{}, false
}

func (p ProactivePolicy) listedBot(actor ActorRef) (AllowedActor, bool) {
	src, ok := p.Sources[actor.Source]
	if !ok {
		return AllowedActor{}, false
	}
	for _, entry := range src.Bots {
		if strings.EqualFold(entry.ID, actor.ID) {
			return entry, true
		}
	}
	return AllowedActor{}, false
}

func (p ProactivePolicy) admissionOf(source, row string, cell AdmissionCell) Admission {
	defaults := DefaultAdmissionRow()
	if row != "" {
		if src, ok := p.Sources[source]; ok {
			if r, ok := src.Admission[row]; ok {
				switch cell {
				case CellListedUnaddressed:
					if r.ListedUnaddressed != "" {
						return r.ListedUnaddressed
					}
				case CellUnlistedAddressed:
					if r.UnlistedAddressed != "" {
						return r.UnlistedAddressed
					}
				case CellUnlistedUnaddressed:
					if r.UnlistedUnaddressed != "" {
						return r.UnlistedUnaddressed
					}
				}
			}
		}
	}
	switch cell {
	case CellListedUnaddressed:
		return defaults.ListedUnaddressed
	case CellUnlistedAddressed:
		return defaults.UnlistedAddressed
	default:
		return defaults.UnlistedUnaddressed
	}
}

func (p ProactivePolicy) allRulesEnabled(ruleIDs []string) bool {
	for _, id := range ruleIDs {
		found := false
		for _, r := range p.Rules {
			if r.Enabled && r.ID == id {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func admissionCellFor(allowed, addressed bool) AdmissionCell {
	if allowed {
		return CellListedUnaddressed
	}
	if addressed {
		return CellUnlistedAddressed
	}
	return CellUnlistedUnaddressed
}

func actorDisplayName(a AllowedActor) string {
	if a.Name != "" {
		return a.Name
	}
	return a.ID
}

func cloneAnyMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}
