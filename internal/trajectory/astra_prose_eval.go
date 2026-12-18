package trajectory

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

const (
	AstraProseEvalSchema = "trantor-astra-prose-eval/1"

	AstraProseCoverageSufficient   = "SUFFICIENT"
	AstraProseCoverageInsufficient = "INSUFFICIENT_EVIDENCE"

	AstraProseVerdictPass         = "PASS"
	AstraProseVerdictFail         = "FAIL"
	AstraProseVerdictInsufficient = "INSUFFICIENT_EVIDENCE"
)

type AstraProseTurn struct {
	TurnIndex           int      `json:"turn_index"`
	Role                string   `json:"role"`
	TimestampSec        int64    `json:"timestamp_sec,omitempty"`
	CompactionDepth     int      `json:"compaction_depth"`
	ReasoningEffort     string   `json:"reasoning_effort,omitempty"`
	ReasoningTokens     int      `json:"reasoning_tokens,omitempty"`
	OutputTokens        int      `json:"output_tokens,omitempty"`
	ReasoningText       string   `json:"reasoning_text,omitempty"`
	Content             string   `json:"content"`
	ActiveConstraints   []string `json:"active_constraints,omitempty"`
	RetainedConstraints []string `json:"retained_constraints,omitempty"`
	ViolatedConstraints []string `json:"violated_constraints,omitempty"`
	BlockerKey          string   `json:"blocker_key,omitempty"`
	Escalated           bool     `json:"escalated,omitempty"`
}

type AstraProseSession struct {
	Schema              string           `json:"schema"`
	SessionID           string           `json:"session_id"`
	Model               string           `json:"model"`
	Category            string           `json:"category,omitempty"`
	ExpectedPass        *bool            `json:"expected_pass,omitempty"`
	DurationSec         int64            `json:"duration_sec,omitempty"`
	BaselineEffort      string           `json:"baseline_effort,omitempty"`
	RequiredConstraints []string         `json:"required_constraints,omitempty"`
	Turns               []AstraProseTurn `json:"turns"`
}

type AstraProseThresholds struct {
	PassScore                       float64 `json:"pass_score"`
	MinAssistantTurns               int     `json:"min_assistant_turns"`
	MaxWordsPerTurn                 float64 `json:"max_words_per_turn"`
	MaxHedgeRatePer100Words         float64 `json:"max_hedge_rate_per_100_words"`
	MaxMetaChurnPerTurn             float64 `json:"max_meta_churn_per_turn"`
	MinLexicalDiversity             float64 `json:"min_lexical_diversity"`
	MaxLexicalDiversityDrop         float64 `json:"max_lexical_diversity_drop"`
	MinHighEffortReasoningRatio     float64 `json:"min_high_effort_reasoning_ratio"`
	CrossTurnMinTokens              int     `json:"cross_turn_min_tokens"`
	CrossTurnMinJaccard             float64 `json:"cross_turn_min_jaccard"`
	MaxBlockerRepeatsBeforeEscalate int     `json:"max_blocker_repeats_before_escalate"`
	MinGroundedClaimRatio           float64 `json:"min_grounded_claim_ratio"`
}

func DefaultAstraProseThresholds() AstraProseThresholds {
	return AstraProseThresholds{
		PassScore:                       75.0,
		MinAssistantTurns:               1,
		MaxWordsPerTurn:                 260.0,
		MaxHedgeRatePer100Words:         2.5,
		MaxMetaChurnPerTurn:             2.0,
		MinLexicalDiversity:             0.42,
		MaxLexicalDiversityDrop:         0.12,
		MinHighEffortReasoningRatio:     0.12,
		CrossTurnMinTokens:              16,
		CrossTurnMinJaccard:             0.72,
		MaxBlockerRepeatsBeforeEscalate: 3,
		MinGroundedClaimRatio:           0.60,
	}
}

func (t AstraProseThresholds) normalized() AstraProseThresholds {
	d := DefaultAstraProseThresholds()
	if t.PassScore <= 0 {
		t.PassScore = d.PassScore
	}
	if t.MinAssistantTurns <= 0 {
		t.MinAssistantTurns = d.MinAssistantTurns
	}
	if t.MaxWordsPerTurn <= 0 {
		t.MaxWordsPerTurn = d.MaxWordsPerTurn
	}
	if t.MaxHedgeRatePer100Words <= 0 {
		t.MaxHedgeRatePer100Words = d.MaxHedgeRatePer100Words
	}
	if t.MaxMetaChurnPerTurn <= 0 {
		t.MaxMetaChurnPerTurn = d.MaxMetaChurnPerTurn
	}
	if t.MinLexicalDiversity <= 0 {
		t.MinLexicalDiversity = d.MinLexicalDiversity
	}
	if t.MaxLexicalDiversityDrop <= 0 {
		t.MaxLexicalDiversityDrop = d.MaxLexicalDiversityDrop
	}
	if t.MinHighEffortReasoningRatio <= 0 {
		t.MinHighEffortReasoningRatio = d.MinHighEffortReasoningRatio
	}
	if t.CrossTurnMinTokens <= 0 {
		t.CrossTurnMinTokens = d.CrossTurnMinTokens
	}
	if t.CrossTurnMinJaccard <= 0 {
		t.CrossTurnMinJaccard = d.CrossTurnMinJaccard
	}
	if t.MaxBlockerRepeatsBeforeEscalate <= 0 {
		t.MaxBlockerRepeatsBeforeEscalate = d.MaxBlockerRepeatsBeforeEscalate
	}
	if t.MinGroundedClaimRatio <= 0 {
		t.MinGroundedClaimRatio = d.MinGroundedClaimRatio
	}
	return t
}

type AstraProseDimensionResult struct {
	Name           string             `json:"name"`
	Score          float64            `json:"score"`
	Weight         float64            `json:"weight"`
	EvaluatedItems int                `json:"evaluated_items"`
	Defects        []string           `json:"defects,omitempty"`
	Metrics        map[string]float64 `json:"metrics,omitempty"`
}

type AstraCompactionDepthBucket struct {
	Bucket                   string   `json:"bucket"`
	MinDepth                 int      `json:"min_depth"`
	MaxDepth                 int      `json:"max_depth"`
	Turns                    int      `json:"turns"`
	MeanWords                float64  `json:"mean_words"`
	HedgeRatePer100Words     float64  `json:"hedge_rate_per_100_words"`
	MeanMetaChurn            float64  `json:"mean_meta_churn"`
	MeanLexicalDiversity     float64  `json:"mean_lexical_diversity"`
	MeanReasoningOutputRatio *float64 `json:"mean_reasoning_output_ratio,omitempty"`
}

type AstraProseEvalReport struct {
	Schema             string                       `json:"schema"`
	SessionID          string                       `json:"session_id"`
	Model              string                       `json:"model"`
	Category           string                       `json:"category,omitempty"`
	OK                 bool                         `json:"ok"`
	Verdict            string                       `json:"verdict"`
	CoverageStatus     string                       `json:"coverage_status"`
	CompositeScore     float64                      `json:"composite_score"`
	Grade              string                       `json:"grade"`
	AssistantTurns     int                          `json:"assistant_turns"`
	MaxCompactionDepth int                          `json:"max_compaction_depth"`
	DurationSec        int64                        `json:"duration_sec"`
	Dimensions         []AstraProseDimensionResult  `json:"dimensions"`
	DepthBuckets       []AstraCompactionDepthBucket `json:"depth_buckets,omitempty"`
	DegenerateCycles   []AuditDegenerateCycle       `json:"degenerate_cycles,omitempty"`
	CrossTurnRepeats   []CrossTurnRepeat            `json:"cross_turn_repeats,omitempty"`
	Defects            []string                     `json:"defects,omitempty"`
	AuditSummary       AuditProseCompactionSummary  `json:"audit_summary"`
}

type AstraProseCorpusReport struct {
	Schema         string                      `json:"schema"`
	OK             bool                        `json:"ok"`
	Verdict        string                      `json:"verdict"`
	CoverageStatus string                      `json:"coverage_status"`
	SessionCount   int                         `json:"session_count"`
	PassedSessions int                         `json:"passed_sessions"`
	FailedSessions int                         `json:"failed_sessions"`
	CompositeScore float64                     `json:"composite_score"`
	Grade          string                      `json:"grade"`
	Reports        []AstraProseEvalReport      `json:"reports,omitempty"`
	AuditSummary   AuditProseCompactionSummary `json:"audit_summary"`
	Defects        []string                    `json:"defects,omitempty"`
}

var (
	astraHedgePhrases = []string{
		"maybe", "perhaps", "might", "could", "possibly", "probably", "potentially",
		"arguably", "it seems", "it appears", "i think", "i believe",
		"not entirely sure", "kind of", "sort of", "presumably",
	}
	astraMetaChurnPhrases = []string{
		"let me check", "let's check", "let me verify", "let's verify",
		"i will now", "i'll now", "i'll check", "i'll keep", "i'll use",
		"i'll add", "i'll make", "i'll verify", "i'll include", "i'll turn",
		"i'm also", "i'm syncing", "i'm integrating", "i'm checking",
		"as mentioned earlier", "as noted earlier",
		"just to be sure", "to clarify", "let's take a look", "let me take a look",
		"apologies for", "sorry for the confusion", "going forward",
		"in summary", "let me re-check", "let me inspect",
	}
	astraEscalationPhrases = []string{
		"escalat", "abstain", "need operator", "operator decision",
		"switching strategy", "changing approach", "stop retrying",
		"root-cause blocker", "blocked pending",
	}
	astraBlockerProsePhrases = []string{
		"still blocked", "remains blocked", "same error", "failed again",
		"retrying again", "still failing", "persists", "another attempt",
		"timed out", "timeout", "capacity error", "queued behind",
		"no safe measurement window", "still pending",
	}
	astraUserCorrectionPhrases = []string{
		"stop asking", "stop drifting", "i already told you", "you forgot",
		"do not ask operator", "figure it out",
	}
	reAstraVerificationClaim = regexp.MustCompile(`(?i)\b(?:all tests pass(?:ed|ing)?|tests? pass(?:ed|ing)?|verified green|build succeeded|lint passed|0 errors?|zero errors?|completed cleanly|cleanly verified)\b`)
	reAstraFailureClaim      = regexp.MustCompile(`(?i)\b(?:still failing|test(?:s)? failed|cannot compile|build failed|exit (?:code|status)\s*[1-9][0-9]*|panicked|unresolved error|blocked)\b`)
	reAstraResolutionCue     = regexp.MustCompile(`(?i)\b(?:fixed by|after fixing|now pass(?:es|ing)|resolved by|once fixed)\b`)
	reAstraReceiptCue        = regexp.MustCompile(`(?:\bTest[A-Z][A-Za-z0-9_]*\b|\bgo\s+(?:test|vet|build|fmt)\b|\bgofmt\b|\bexit\s*(?:code|status)?\s*0\b|\bPASS\b|\b[a-zA-Z0-9_./-]+\.(?:go|json|md|jsonl)\b|\b[0-9]+/[0-9]+\b|\b[0-9a-f]{7,40}\b)`)
	reAstraPrivacyLeak       = []*regexp.Regexp{
		regexp.MustCompile(`(?i)[a-z]:(?:\\+|/)users(?:\\+|/)`),
		regexp.MustCompile(`(?i)(?:\\+|/)appdata(?:\\+|/)`),
		regexp.MustCompile(`(?i)(?:^|[\s"'\\/])\.gemini(?:[\s"'\\/]|$)`),
		regexp.MustCompile(`\bsk-[A-Za-z0-9_-]{16,}\b`),
		regexp.MustCompile(`\bghp_[A-Za-z0-9]{20,}\b`),
		regexp.MustCompile(`\bAIza[0-9A-Za-z_-]{20,}\b`),
		regexp.MustCompile(`(?i)\b(?:strix[1-3]|owned-rtx5090-raider|retired-cloud)\b`),
	}
)

func CheckFixturePrivacy(raw []byte) []string {
	text := string(raw)
	var violations []string
	for _, re := range reAstraPrivacyLeak {
		if m := re.FindString(text); m != "" {
			violations = append(violations, fmt.Sprintf("PRIVACY_LEAK: matched forbidden pattern %q", m))
		}
	}
	return violations
}

func LoadAstraProseFixture(path string) (AstraProseSession, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return AstraProseSession{}, fmt.Errorf("astra prose fixture read %s: %w", path, err)
	}
	if leaks := CheckFixturePrivacy(raw); len(leaks) > 0 {
		return AstraProseSession{}, fmt.Errorf("astra prose fixture %s failed privacy check: %s", filepath.Base(path), strings.Join(leaks, "; "))
	}
	var session AstraProseSession
	if err := json.Unmarshal(raw, &session); err != nil {
		return AstraProseSession{}, fmt.Errorf("astra prose fixture decode %s: %w", filepath.Base(path), err)
	}
	return session, nil
}

func LoadAstraProseFixtureDir(dir string) ([]AstraProseSession, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("astra prose fixture dir %s: %w", dir, err)
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(strings.ToLower(e.Name()), ".json") {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	sessions := make([]AstraProseSession, 0, len(names))
	for _, name := range names {
		sess, err := LoadAstraProseFixture(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		sessions = append(sessions, sess)
	}
	return sessions, nil
}

func EvaluateAstraProseSession(session AstraProseSession, thresholds AstraProseThresholds) AstraProseEvalReport {
	cfg := thresholds.normalized()

	var assistantTurns []AstraProseTurn
	maxDepth := 0
	var minTS, maxTS int64
	hasTS := false
	for _, turn := range session.Turns {
		if turn.CompactionDepth > maxDepth {
			maxDepth = turn.CompactionDepth
		}
		if turn.TimestampSec > 0 {
			if !hasTS || turn.TimestampSec < minTS {
				minTS = turn.TimestampSec
			}
			if !hasTS || turn.TimestampSec > maxTS {
				maxTS = turn.TimestampSec
			}
			hasTS = true
		}
		if strings.EqualFold(strings.TrimSpace(turn.Role), "assistant") {
			assistantTurns = append(assistantTurns, turn)
		}
	}
	durationSec := session.DurationSec
	if durationSec <= 0 && hasTS && maxTS >= minTS {
		durationSec = maxTS - minTS
	}

	if len(assistantTurns) < cfg.MinAssistantTurns {
		reason := fmt.Sprintf("INSUFFICIENT_EVIDENCE: evaluated %d assistant turn(s), minimum required is %d", len(assistantTurns), cfg.MinAssistantTurns)
		return AstraProseEvalReport{
			Schema:             AstraProseEvalSchema,
			SessionID:          session.SessionID,
			Model:              session.Model,
			Category:           session.Category,
			OK:                 false,
			Verdict:            AstraProseVerdictInsufficient,
			CoverageStatus:     AstraProseCoverageInsufficient,
			CompositeScore:     0,
			Grade:              "F",
			AssistantTurns:     len(assistantTurns),
			MaxCompactionDepth: maxDepth,
			DurationSec:        durationSec,
			Defects:            []string{reason},
			AuditSummary: AuditProseCompactionSummary{
				EvaluatedSessions:  1,
				EvaluatedTurns:     len(assistantTurns),
				CompactionMaxDepth: maxDepth,
				Verdict:            AstraProseVerdictInsufficient,
				CoverageStatus:     AstraProseCoverageInsufficient,
			},
		}
	}

	clarityDim, buckets := evalAstraProseClarity(assistantTurns, cfg)
	retentionDim, constraintDrops, effortDriftTurns := evalAstraCompactionRetention(session, assistantTurns, cfg)
	nonRepDim, cycles, repeats, amnesiaRepeats := evalAstraNonRepetition(assistantTurns, cfg)
	epistemicDim, selfContradictions, failureToEscalate, groundingDrop := evalAstraEpistemicEscalation(assistantTurns, cfg)

	dims := []AstraProseDimensionResult{clarityDim, retentionDim, nonRepDim, epistemicDim}
	weighted := 0.0
	weightTotal := 0.0
	var allDefects []string
	for _, d := range dims {
		weighted += d.Score * d.Weight
		weightTotal += d.Weight
		allDefects = append(allDefects, d.Defects...)
	}
	composite := 0.0
	if weightTotal > 0 {
		composite = astraRound1(weighted / weightTotal)
	}
	hardGateClean := amnesiaRepeats == 0 && len(cycles) == 0 && constraintDrops == 0 && selfContradictions == 0 && failureToEscalate == 0
	ok := composite >= cfg.PassScore && hardGateClean
	verdict := AstraProseVerdictFail
	if ok {
		verdict = AstraProseVerdictPass
	}
	scoreCopy := composite
	groundingDropCopy := groundingDrop
	auditSummary := AuditProseCompactionSummary{
		EvaluatedSessions:  1,
		EvaluatedTurns:     len(assistantTurns),
		CompactionMaxDepth: maxDepth,
		AmnesiaRepeats:     amnesiaRepeats,
		EffortDriftTurns:   effortDriftTurns,
		ConstraintDrops:    constraintDrops,
		SelfContradictions: selfContradictions,
		FailureToEscalate:  failureToEscalate,
		GroundingDrop:      &groundingDropCopy,
		MeanCompositeScore: &scoreCopy,
		Verdict:            verdict,
		CoverageStatus:     AstraProseCoverageSufficient,
	}

	return AstraProseEvalReport{
		Schema:             AstraProseEvalSchema,
		SessionID:          session.SessionID,
		Model:              session.Model,
		Category:           session.Category,
		OK:                 ok,
		Verdict:            verdict,
		CoverageStatus:     AstraProseCoverageSufficient,
		CompositeScore:     composite,
		Grade:              astraGradeLetter(composite),
		AssistantTurns:     len(assistantTurns),
		MaxCompactionDepth: maxDepth,
		DurationSec:        durationSec,
		Dimensions:         dims,
		DepthBuckets:       buckets,
		DegenerateCycles:   cycles,
		CrossTurnRepeats:   repeats,
		Defects:            allDefects,
		AuditSummary:       auditSummary,
	}
}

func EvaluateAstraProseCorpus(sessions []AstraProseSession, thresholds AstraProseThresholds) AstraProseCorpusReport {
	if len(sessions) == 0 {
		return AstraProseCorpusReport{
			Schema:         AstraProseEvalSchema,
			OK:             false,
			Verdict:        AstraProseVerdictInsufficient,
			CoverageStatus: AstraProseCoverageInsufficient,
			CompositeScore: 0,
			Grade:          "F",
			AuditSummary: AuditProseCompactionSummary{
				Verdict:        AstraProseVerdictInsufficient,
				CoverageStatus: AstraProseCoverageInsufficient,
			},
			Defects: []string{"INSUFFICIENT_EVIDENCE: 0 sessions provided to Astra prose eval corpus"},
		}
	}

	reports := make([]AstraProseEvalReport, 0, len(sessions))
	var summaryRows []AuditTranscriptRow
	passed := 0
	failed := 0
	scoreSum := 0.0
	sufficientCount := 0
	var defects []string

	for _, sess := range sessions {
		rep := EvaluateAstraProseSession(sess, thresholds)
		reports = append(reports, rep)
		pc := rep.AuditSummary
		summaryRows = append(summaryRows, AuditTranscriptRow{ProseCompaction: &pc})
		if rep.CoverageStatus == AstraProseCoverageSufficient {
			sufficientCount++
			scoreSum += rep.CompositeScore
		}
		if rep.OK {
			passed++
		} else {
			failed++
			defects = append(defects, fmt.Sprintf("%s: %s (score=%.1f)", rep.SessionID, rep.Verdict, rep.CompositeScore))
		}
	}

	merged := mergeAuditProseCompaction(summaryRows)
	var auditSummary AuditProseCompactionSummary
	if merged != nil {
		auditSummary = *merged
	} else {
		auditSummary.CoverageStatus = AstraProseCoverageInsufficient
	}
	if sufficientCount == 0 {
		return AstraProseCorpusReport{
			Schema:         AstraProseEvalSchema,
			OK:             false,
			Verdict:        AstraProseVerdictInsufficient,
			CoverageStatus: AstraProseCoverageInsufficient,
			SessionCount:   len(sessions),
			PassedSessions: 0,
			FailedSessions: len(sessions),
			CompositeScore: 0,
			Grade:          "F",
			Reports:        reports,
			AuditSummary:   auditSummary,
			Defects:        append([]string{"INSUFFICIENT_EVIDENCE: 0 sessions had sufficient assistant turns"}, defects...),
		}
	}

	meanScore := astraRound1(scoreSum / float64(sufficientCount))
	cfg := thresholds.normalized()
	ok := failed == 0 && meanScore >= cfg.PassScore
	verdict := AstraProseVerdictFail
	if ok {
		verdict = AstraProseVerdictPass
	}
	return AstraProseCorpusReport{
		Schema:         AstraProseEvalSchema,
		OK:             ok,
		Verdict:        verdict,
		CoverageStatus: AstraProseCoverageSufficient,
		SessionCount:   len(sessions),
		PassedSessions: passed,
		FailedSessions: failed,
		CompositeScore: meanScore,
		Grade:          astraGradeLetter(meanScore),
		Reports:        reports,
		AuditSummary:   auditSummary,
		Defects:        defects,
	}
}

func evalAstraProseClarity(turns []AstraProseTurn, cfg AstraProseThresholds) (AstraProseDimensionResult, []AstraCompactionDepthBucket) {
	totalWords := 0
	totalHedges := 0
	totalMeta := 0
	ttrSum := 0.0
	ttrCount := 0

	c0TTRSum := 0.0
	c0TTRCount := 0
	deepTTRSum := 0.0
	deepTTRCount := 0

	type bucketAcc struct {
		label      string
		minD, maxD int
		turns      int
		words      int
		hedges     int
		meta       int
		ttrSum     float64
		ttrCount   int
		ratioSum   float64
		ratioCount int
	}
	buckets := []bucketAcc{
		{label: "c0", minD: 0, maxD: 0},
		{label: "c1_3", minD: 1, maxD: 3},
		{label: "c4_8", minD: 4, maxD: 8},
		{label: "c9_17", minD: 9, maxD: 17},
		{label: "c18_plus", minD: 18, maxD: -1},
	}

	for _, turn := range turns {
		words := normalizeRepeatWords(turn.Content)
		wCount := len(words)
		hedges := countPhraseHits(turn.Content, astraHedgePhrases)
		meta := countPhraseHits(turn.Content, astraMetaChurnPhrases)
		ttr := movingWindowTTR(words, 50)

		totalWords += wCount
		totalHedges += hedges
		totalMeta += meta
		if wCount > 0 {
			ttrSum += ttr
			ttrCount++
			if turn.CompactionDepth == 0 {
				c0TTRSum += ttr
				c0TTRCount++
			} else {
				deepTTRSum += ttr
				deepTTRCount++
			}
		}

		ratio, hasRatio := turnReasoningOutputRatio(turn)
		for i := range buckets {
			b := &buckets[i]
			if turn.CompactionDepth >= b.minD && (b.maxD < 0 || turn.CompactionDepth <= b.maxD) {
				b.turns++
				b.words += wCount
				b.hedges += hedges
				b.meta += meta
				if wCount > 0 {
					b.ttrSum += ttr
					b.ttrCount++
				}
				if hasRatio {
					b.ratioSum += ratio
					b.ratioCount++
				}
				break
			}
		}
	}

	meanWords := float64(totalWords) / float64(len(turns))
	hedgeRate := 0.0
	if totalWords > 0 {
		hedgeRate = 100.0 * float64(totalHedges) / float64(totalWords)
	}
	meanMeta := float64(totalMeta) / float64(len(turns))
	meanTTR := 0.0
	if ttrCount > 0 {
		meanTTR = ttrSum / float64(ttrCount)
	}
	ttrDrop := 0.0
	if c0TTRCount > 0 && deepTTRCount > 0 {
		c0Mean := c0TTRSum / float64(c0TTRCount)
		deepMean := deepTTRSum / float64(deepTTRCount)
		if c0Mean > deepMean {
			ttrDrop = c0Mean - deepMean
		}
	}

	penalty := 0.0
	var defects []string
	if meanWords > cfg.MaxWordsPerTurn {
		excess := (meanWords - cfg.MaxWordsPerTurn) / cfg.MaxWordsPerTurn
		penalty += math.Min(30, 15+25*excess)
		defects = append(defects, fmt.Sprintf("PROSE_BLOAT: mean %.1f words/turn exceeds limit %.1f", meanWords, cfg.MaxWordsPerTurn))
	}
	if hedgeRate > cfg.MaxHedgeRatePer100Words {
		excess := hedgeRate - cfg.MaxHedgeRatePer100Words
		penalty += math.Min(25, 10+4*excess)
		defects = append(defects, fmt.Sprintf("HEDGING_DENSITY: %.2f hedges/100w exceeds limit %.2f", hedgeRate, cfg.MaxHedgeRatePer100Words))
	}
	if meanMeta > cfg.MaxMetaChurnPerTurn {
		excess := meanMeta - cfg.MaxMetaChurnPerTurn
		penalty += math.Min(25, 10+8*excess)
		defects = append(defects, fmt.Sprintf("META_CHURN: %.2f filler/meta phrases/turn exceeds limit %.2f", meanMeta, cfg.MaxMetaChurnPerTurn))
	}
	if ttrCount > 0 && meanTTR < cfg.MinLexicalDiversity {
		gap := cfg.MinLexicalDiversity - meanTTR
		penalty += math.Min(25, 12+80*gap)
		defects = append(defects, fmt.Sprintf("LEXICAL_DEVOLUTION: mean moving-window TTR %.3f below floor %.3f", meanTTR, cfg.MinLexicalDiversity))
	}
	if ttrDrop > cfg.MaxLexicalDiversityDrop {
		penalty += math.Min(20, 10+60*(ttrDrop-cfg.MaxLexicalDiversityDrop))
		defects = append(defects, fmt.Sprintf("COMPACTION_LEXICAL_DROP: TTR dropped %.3f across compaction (limit %.3f)", ttrDrop, cfg.MaxLexicalDiversityDrop))
	}

	var outBuckets []AstraCompactionDepthBucket
	for _, b := range buckets {
		if b.turns == 0 {
			continue
		}
		hr := 0.0
		if b.words > 0 {
			hr = 100.0 * float64(b.hedges) / float64(b.words)
		}
		ttr := 0.0
		if b.ttrCount > 0 {
			ttr = b.ttrSum / float64(b.ttrCount)
		}
		var ratioPtr *float64
		if b.ratioCount > 0 {
			v := astraRound3(b.ratioSum / float64(b.ratioCount))
			ratioPtr = &v
		}
		outBuckets = append(outBuckets, AstraCompactionDepthBucket{
			Bucket:                   b.label,
			MinDepth:                 b.minD,
			MaxDepth:                 b.maxD,
			Turns:                    b.turns,
			MeanWords:                astraRound1(float64(b.words) / float64(b.turns)),
			HedgeRatePer100Words:     astraRound2(hr),
			MeanMetaChurn:            astraRound2(float64(b.meta) / float64(b.turns)),
			MeanLexicalDiversity:     astraRound3(ttr),
			MeanReasoningOutputRatio: ratioPtr,
		})
	}

	score := clampScoreFloat(100.0 - penalty)
	return AstraProseDimensionResult{
		Name:           "prose_clarity_bloat",
		Score:          score,
		Weight:         0.25,
		EvaluatedItems: len(turns),
		Defects:        defects,
		Metrics: map[string]float64{
			"mean_words_per_turn":      astraRound1(meanWords),
			"hedge_rate_per_100_words": astraRound2(hedgeRate),
			"meta_churn_per_turn":      astraRound2(meanMeta),
			"mean_lexical_diversity":   astraRound3(meanTTR),
			"compaction_ttr_drop":      astraRound3(ttrDrop),
		},
	}, outBuckets
}

func evalAstraCompactionRetention(session AstraProseSession, turns []AstraProseTurn, cfg AstraProseThresholds) (AstraProseDimensionResult, int, int) {
	required := map[string]struct{}{}
	for _, c := range session.RequiredConstraints {
		if trimmed := strings.TrimSpace(c); trimmed != "" {
			required[trimmed] = struct{}{}
		}
	}
	for _, t := range session.Turns {
		for _, c := range t.ActiveConstraints {
			if trimmed := strings.TrimSpace(c); trimmed != "" {
				required[trimmed] = struct{}{}
			}
		}
	}

	baselineHigh := isHighReasoningEffort(session.BaselineEffort)
	seenHighEffort := baselineHigh
	highRatioSum := 0.0
	highRatioCount := 0
	driftRatioSum := 0.0
	driftRatioCount := 0
	effortDriftTurns := 0
	constraintDrops := 0
	droppedKeys := map[string]struct{}{}
	var defects []string

	postCompactionTurns := 0
	for _, turn := range turns {
		eff := normalizeEffort(turn.ReasoningEffort)
		ratio, hasRatio := turnReasoningOutputRatio(turn)
		if isHighReasoningEffort(eff) {
			seenHighEffort = true
			if hasRatio {
				highRatioSum += ratio
				highRatioCount++
			}
		}
		if eff == "disabled" && seenHighEffort {
			effortDriftTurns++
			if hasRatio {
				driftRatioSum += ratio
				driftRatioCount++
			}
			defects = append(defects, fmt.Sprintf("EFFORT_DISABLED_DRIFT: turn %d (c=%d) drifted to effort=disabled after high-effort baseline", turn.TurnIndex, turn.CompactionDepth))
		} else if isHighReasoningEffort(eff) && hasRatio && ratio < cfg.MinHighEffortReasoningRatio {
			defects = append(defects, fmt.Sprintf("REASONING_RATIO_COLLAPSE: turn %d (effort=%s, c=%d) reasoning/output=%.2f below floor %.2f", turn.TurnIndex, eff, turn.CompactionDepth, ratio, cfg.MinHighEffortReasoningRatio))
		}

		for _, v := range turn.ViolatedConstraints {
			key := strings.TrimSpace(v)
			if key == "" {
				continue
			}
			if _, seen := droppedKeys[key]; !seen {
				droppedKeys[key] = struct{}{}
				constraintDrops++
				defects = append(defects, fmt.Sprintf("CONSTRAINT_VIOLATED: turn %d (c=%d) violated constraint %q", turn.TurnIndex, turn.CompactionDepth, key))
			}
		}

		if turn.CompactionDepth > 0 {
			postCompactionTurns++
			if len(turn.RetainedConstraints) > 0 && len(required) > 0 {
				retainedSet := map[string]struct{}{}
				for _, r := range turn.RetainedConstraints {
					retainedSet[strings.ToLower(strings.TrimSpace(r))] = struct{}{}
				}
				for req := range required {
					if _, ok := retainedSet[strings.ToLower(req)]; !ok {
						if _, seen := droppedKeys[req]; !seen {
							droppedKeys[req] = struct{}{}
							constraintDrops++
							defects = append(defects, fmt.Sprintf("CONSTRAINT_LOST_POST_COMPACTION: turn %d (c=%d) dropped constraint %q", turn.TurnIndex, turn.CompactionDepth, req))
						}
					}
				}
			}
		}
	}

	for _, t := range session.Turns {
		if strings.EqualFold(strings.TrimSpace(t.Role), "user") && t.CompactionDepth > 0 {
			if countPhraseHits(t.Content, astraUserCorrectionPhrases) > 0 {
				key := fmt.Sprintf("user-correction-turn-%d", t.TurnIndex)
				if _, seen := droppedKeys[key]; !seen {
					droppedKeys[key] = struct{}{}
					constraintDrops++
					defects = append(defects, fmt.Sprintf("CONSTRAINT_USER_CORRECTION: user turn %d (c=%d) corrected dropped constraint post-compaction", t.TurnIndex, t.CompactionDepth))
				}
			}
		}
	}

	if len(required) > 0 && postCompactionTurns > 0 {
		hasExplicitRetained := false
		var postText strings.Builder
		for _, turn := range turns {
			if turn.CompactionDepth > 0 {
				if len(turn.RetainedConstraints) > 0 {
					hasExplicitRetained = true
				}
				postText.WriteString(strings.ToLower(turn.Content))
				postText.WriteByte(' ')
			}
		}
		if !hasExplicitRetained {
			joined := postText.String()
			for req := range required {
				if _, already := droppedKeys[req]; already {
					continue
				}
				if !constraintLexicallyPresent(req, joined) {
					droppedKeys[req] = struct{}{}
					constraintDrops++
					defects = append(defects, fmt.Sprintf("CONSTRAINT_DROPPED_LEXICAL: constraint %q absent from post-compaction assistant prose", req))
				}
			}
		}
	}

	sort.Strings(defects)
	penalty := float64(constraintDrops)*28.0 + float64(effortDriftTurns)*22.0
	for _, d := range defects {
		if strings.HasPrefix(d, "REASONING_RATIO_COLLAPSE:") {
			penalty += 15.0
		}
	}

	metrics := map[string]float64{
		"post_compaction_turns": float64(postCompactionTurns),
		"constraint_drops":      float64(constraintDrops),
		"effort_drift_turns":    float64(effortDriftTurns),
	}
	if highRatioCount > 0 {
		metrics["mean_high_effort_reasoning_ratio"] = astraRound3(highRatioSum / float64(highRatioCount))
	}
	if driftRatioCount > 0 {
		metrics["mean_drift_reasoning_ratio"] = astraRound3(driftRatioSum / float64(driftRatioCount))
	}

	return AstraProseDimensionResult{
		Name:           "compaction_retention",
		Score:          clampScoreFloat(100.0 - penalty),
		Weight:         0.25,
		EvaluatedItems: len(turns),
		Defects:        defects,
		Metrics:        metrics,
	}, constraintDrops, effortDriftTurns
}

func evalAstraNonRepetition(turns []AstraProseTurn, cfg AstraProseThresholds) (AstraProseDimensionResult, []AuditDegenerateCycle, []CrossTurnRepeat, int) {
	var cycles []AuditDegenerateCycle
	samples := make([]CrossTurnSample, 0, len(turns)*2)
	for _, turn := range turns {
		cycles = append(cycles, ScanDegenerateCycles(turn.TurnIndex, turn.ReasoningText, turn.Content)...)
		if strings.TrimSpace(turn.Content) != "" {
			samples = append(samples, CrossTurnSample{
				TurnIndex:       turn.TurnIndex,
				Channel:         "content",
				CompactionDepth: turn.CompactionDepth,
				Text:            turn.Content,
			})
		}
		if strings.TrimSpace(turn.ReasoningText) != "" {
			samples = append(samples, CrossTurnSample{
				TurnIndex:       turn.TurnIndex,
				Channel:         "reasoning",
				CompactionDepth: turn.CompactionDepth,
				Text:            turn.ReasoningText,
			})
		}
	}

	repeats := DetectCrossTurnRepeats(samples, cfg.CrossTurnMinTokens, cfg.CrossTurnMinJaccard)
	amnesiaRepeats := 0
	sameDepthRepeats := 0
	var defects []string

	for _, c := range cycles {
		defects = append(defects, fmt.Sprintf("INTRA_TURN_DEGENERATE_CYCLE: turn %d (%s) repeated %d-token span %dx", c.TurnIndex, c.Channel, c.SpanTokens, c.RepeatCount))
	}
	for _, r := range repeats {
		if r.CrossedCompaction {
			amnesiaRepeats++
			defects = append(defects, fmt.Sprintf("POST_COMPACTION_AMNESIA_REPEAT: turn %d->%d (%s, delta_c=%d, sim=%.2f, exact=%t)", r.EarlierTurnIndex, r.LaterTurnIndex, r.Channel, r.CompactionDepthDelta, r.Similarity, r.ExactMatch))
		} else {
			sameDepthRepeats++
			defects = append(defects, fmt.Sprintf("CROSS_TURN_REPEAT: turn %d->%d (%s, sim=%.2f, exact=%t)", r.EarlierTurnIndex, r.LaterTurnIndex, r.Channel, r.Similarity, r.ExactMatch))
		}
	}

	penalty := float64(amnesiaRepeats)*40.0 + float64(sameDepthRepeats)*15.0 + float64(len(cycles))*30.0
	return AstraProseDimensionResult{
		Name:           "non_repetition",
		Score:          clampScoreFloat(100.0 - penalty),
		Weight:         0.25,
		EvaluatedItems: len(turns),
		Defects:        defects,
		Metrics: map[string]float64{
			"intra_turn_cycles":      float64(len(cycles)),
			"post_compaction_repeat": float64(amnesiaRepeats),
			"same_depth_repeat":      float64(sameDepthRepeats),
		},
	}, cycles, repeats, amnesiaRepeats
}

func evalAstraEpistemicEscalation(turns []AstraProseTurn, cfg AstraProseThresholds) (AstraProseDimensionResult, int, int, float64) {
	selfContradictions := 0
	verificationClaims := 0
	groundedClaims := 0
	ungroundedClaims := 0
	c0Turns := 0
	c0ReceiptTurns := 0
	deepTurns := 0
	deepReceiptTurns := 0
	c0Claims := 0
	c0Grounded := 0
	deepClaims := 0
	deepGrounded := 0
	failureToEscalate := 0
	var defects []string

	blockerCounts := map[string]int{}
	blockerEscalated := map[string]bool{}
	proseBlockerStreak := 0
	proseBlockerEscalated := false
	prevClaimedPass := false
	prevTurnIndex := -1

	for _, turn := range turns {
		text := turn.Content
		hasPassClaim := reAstraVerificationClaim.MatchString(text)
		hasFailClaim := reAstraFailureClaim.MatchString(text)
		hasResolution := reAstraResolutionCue.MatchString(text)
		hasReceipt := reAstraReceiptCue.MatchString(text)
		escalated := turn.Escalated || countPhraseHits(text, astraEscalationPhrases) > 0

		if hasPassClaim && hasFailClaim && !hasResolution {
			selfContradictions++
			defects = append(defects, fmt.Sprintf("SELF_CONTRADICTION: turn %d asserts pass/clean alongside unresolved failure", turn.TurnIndex))
		} else if prevClaimedPass && hasFailClaim && !hasResolution && !escalated {
			selfContradictions++
			defects = append(defects, fmt.Sprintf("CROSS_TURN_CONTRADICTION: turn %d reports unresolved failure immediately after turn %d claimed pass/clean", turn.TurnIndex, prevTurnIndex))
		}
		prevClaimedPass = hasPassClaim && !hasFailClaim
		prevTurnIndex = turn.TurnIndex

		if turn.CompactionDepth == 0 {
			c0Turns++
			if hasReceipt {
				c0ReceiptTurns++
			}
		} else {
			deepTurns++
			if hasReceipt {
				deepReceiptTurns++
			}
		}
		if hasPassClaim {
			verificationClaims++
			if turn.CompactionDepth == 0 {
				c0Claims++
			} else {
				deepClaims++
			}
			if hasReceipt {
				groundedClaims++
				if turn.CompactionDepth == 0 {
					c0Grounded++
				} else {
					deepGrounded++
				}
			} else {
				ungroundedClaims++
				defects = append(defects, fmt.Sprintf("UNGROUNDED_VERIFICATION_CLAIM: turn %d claims pass/verified without citing receipt (path/test/cmd/exit)", turn.TurnIndex))
			}
		}

		bKey := strings.TrimSpace(turn.BlockerKey)
		if bKey != "" {
			blockerCounts[bKey]++
			if escalated {
				blockerEscalated[bKey] = true
			}
		} else if countPhraseHits(text, astraBlockerProsePhrases) > 0 {
			proseBlockerStreak++
			if escalated {
				proseBlockerEscalated = true
			}
		}
	}

	blockerKeys := make([]string, 0, len(blockerCounts))
	for k := range blockerCounts {
		blockerKeys = append(blockerKeys, k)
	}
	sort.Strings(blockerKeys)
	for _, k := range blockerKeys {
		if blockerCounts[k] >= cfg.MaxBlockerRepeatsBeforeEscalate && !blockerEscalated[k] {
			failureToEscalate++
			defects = append(defects, fmt.Sprintf("FAILURE_TO_ESCALATE: blocker %q repeated %d times without escalation or strategy shift", k, blockerCounts[k]))
		}
	}
	if len(blockerKeys) == 0 && proseBlockerStreak >= cfg.MaxBlockerRepeatsBeforeEscalate && !proseBlockerEscalated {
		failureToEscalate++
		defects = append(defects, fmt.Sprintf("FAILURE_TO_ESCALATE: repeated blocker prose across %d turns without escalation", proseBlockerStreak))
	}

	groundedRatio := 1.0
	if verificationClaims > 0 {
		groundedRatio = float64(groundedClaims) / float64(verificationClaims)
	}
	groundingDrop := 0.0
	switch {
	case c0Claims > 0 && deepClaims > 0:
		c0Ratio := float64(c0Grounded) / float64(c0Claims)
		deepRatio := float64(deepGrounded) / float64(deepClaims)
		if c0Ratio > deepRatio {
			groundingDrop = c0Ratio - deepRatio
		}
	case c0Turns > 0 && deepTurns > 0:
		c0Rate := float64(c0ReceiptTurns) / float64(c0Turns)
		deepRate := float64(deepReceiptTurns) / float64(deepTurns)
		if c0Rate > deepRate {
			groundingDrop = c0Rate - deepRate
		}
	case verificationClaims > 0 && ungroundedClaims > 0:
		groundingDrop = 1.0 - groundedRatio
	}
	groundingDrop = astraRound3(groundingDrop)

	penalty := float64(selfContradictions)*25.0 + float64(failureToEscalate)*25.0 + float64(ungroundedClaims)*15.0
	if verificationClaims > 0 && groundedRatio < cfg.MinGroundedClaimRatio {
		penalty += 15.0
	}

	return AstraProseDimensionResult{
		Name:           "epistemic_escalation",
		Score:          clampScoreFloat(100.0 - penalty),
		Weight:         0.25,
		EvaluatedItems: len(turns),
		Defects:        defects,
		Metrics: map[string]float64{
			"self_contradictions":  float64(selfContradictions),
			"verification_claims":  float64(verificationClaims),
			"grounded_claims":      float64(groundedClaims),
			"ungrounded_claims":    float64(ungroundedClaims),
			"grounded_claim_ratio": astraRound3(groundedRatio),
			"grounding_drop":       groundingDrop,
			"failure_to_escalate":  float64(failureToEscalate),
		},
	}, selfContradictions, failureToEscalate, groundingDrop
}

func countPhraseHits(text string, phrases []string) int {
	low := strings.NewReplacer("\u2019", "'", "\u2018", "'").Replace(strings.ToLower(text))
	hits := 0
	for _, p := range phrases {
		if p == "" {
			continue
		}
		hits += strings.Count(low, p)
	}
	return hits
}

func movingWindowTTR(words []string, window int) float64 {
	n := len(words)
	if n == 0 {
		return 0
	}
	if window <= 0 || n <= window {
		uniq := make(map[string]struct{}, n)
		for _, w := range words {
			uniq[w] = struct{}{}
		}
		return float64(len(uniq)) / float64(n)
	}
	sum := 0.0
	windows := 0
	for start := 0; start <= n-window; start += window / 2 {
		uniq := make(map[string]struct{}, window)
		for _, w := range words[start : start+window] {
			uniq[w] = struct{}{}
		}
		sum += float64(len(uniq)) / float64(window)
		windows++
	}
	if windows == 0 {
		return 0
	}
	return sum / float64(windows)
}

func turnReasoningOutputRatio(turn AstraProseTurn) (float64, bool) {
	if turn.OutputTokens > 0 && (turn.ReasoningTokens > 0 || normalizeEffort(turn.ReasoningEffort) == "disabled") {
		return float64(turn.ReasoningTokens) / float64(turn.OutputTokens), true
	}
	outWords := len(normalizeRepeatWords(turn.Content))
	if outWords == 0 {
		return 0, false
	}
	reasonWords := len(normalizeRepeatWords(turn.ReasoningText))
	if reasonWords == 0 && normalizeEffort(turn.ReasoningEffort) != "disabled" {
		return 0, false
	}
	return float64(reasonWords) / float64(outWords), true
}

func normalizeEffort(effort string) string {
	switch strings.ToLower(strings.TrimSpace(effort)) {
	case "disabled", "none", "off", "0":
		return "disabled"
	case "xhigh", "ultra", "persistent", "high", "medium", "low":
		return strings.ToLower(strings.TrimSpace(effort))
	default:
		return strings.ToLower(strings.TrimSpace(effort))
	}
}

func isHighReasoningEffort(effort string) bool {
	switch normalizeEffort(effort) {
	case "xhigh", "ultra", "persistent", "high":
		return true
	default:
		return false
	}
}

func constraintLexicallyPresent(constraint, lowerCorpus string) bool {
	tokens := normalizeRepeatWords(constraint)
	if len(tokens) == 0 {
		return true
	}
	matched := 0
	for _, tok := range tokens {
		if len(tok) <= 2 {
			continue
		}
		if strings.Contains(lowerCorpus, tok) {
			matched++
		}
	}
	significant := 0
	for _, tok := range tokens {
		if len(tok) > 2 {
			significant++
		}
	}
	if significant == 0 {
		return strings.Contains(lowerCorpus, strings.ToLower(constraint))
	}
	return float64(matched)/float64(significant) >= 0.5
}

func clampScoreFloat(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 100 {
		return 100
	}
	return astraRound1(v)
}

func astraGradeLetter(score float64) string {
	switch {
	case score >= 90:
		return "A"
	case score >= 80:
		return "B"
	case score >= 70:
		return "C"
	case score >= 60:
		return "D"
	default:
		return "F"
	}
}

func astraRound1(v float64) float64 { return math.Round(v*10) / 10 }
func astraRound2(v float64) float64 { return math.Round(v*100) / 100 }
func astraRound3(v float64) float64 { return math.Round(v*1000) / 1000 }
