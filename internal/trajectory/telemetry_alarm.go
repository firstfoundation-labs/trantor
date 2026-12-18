package trajectory

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sort"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/windowgate"
)

// TelemetryAlarmType identifies the telemetry alarm category.
type TelemetryAlarmType string

const (
	AlarmPromptDoubling TelemetryAlarmType = "PROMPT_DOUBLING"
	AlarmLatencySpike   TelemetryAlarmType = "LATENCY_SPIKE"
	AlarmDatabaseBloat  TelemetryAlarmType = "DATABASE_BLOAT"

	AlarmEffortDisabledDrift     TelemetryAlarmType = "EFFORT_DISABLED_DRIFT"
	AlarmPostCompactionAmnesia   TelemetryAlarmType = "POST_COMPACTION_AMNESIA_REPEAT"
	AlarmFailureToEscalateSpin   TelemetryAlarmType = "FAILURE_TO_ESCALATE_SPIN"
	AlarmDeepCompactionGrounding TelemetryAlarmType = "DEEP_COMPACTION_GROUNDING_DECAY"
)

// TelemetryAlarmSeverity represents the severity level of an alarm.
type TelemetryAlarmSeverity string

const (
	SeverityOK   TelemetryAlarmSeverity = "OK"
	SeverityWarn TelemetryAlarmSeverity = "WARN"
)

// TelemetryAlarm captures the evaluation result of a single telemetry alarm check.
type TelemetryAlarm struct {
	Type         TelemetryAlarmType     `json:"type"`
	Severity     TelemetryAlarmSeverity `json:"severity"`
	Triggered    bool                   `json:"triggered"`
	Message      string                 `json:"message"`
	Detail       string                 `json:"detail,omitempty"`
	RecoveryHint string                 `json:"recovery_hint,omitempty"`
}

// TelemetryHealthReport folds prompt, latency, and database telemetry checks.
type TelemetryHealthReport struct {
	OK                bool                   `json:"ok"`
	PromptAlarm       TelemetryAlarm         `json:"prompt_alarm"`
	LatencyAlarm      TelemetryAlarm         `json:"latency_alarm"`
	DatabaseAlarm     TelemetryAlarm         `json:"database_alarm"`
	Alarms            []TelemetryAlarm       `json:"alarms"`
	PromptTokens      int                    `json:"prompt_tokens"`
	BaselinePrompt    int                    `json:"baseline_prompt"`
	CurrentLatency    float64                `json:"current_latency_sec"`
	MedianLatency     float64                `json:"median_latency_sec"`
	DBPath            string                 `json:"db_path,omitempty"`
	DBBytes           int64                  `json:"db_bytes,omitempty"`
	FreelistPages     int64                  `json:"freelist_pages,omitempty"`
	PageCount         int64                  `json:"page_count,omitempty"`
	PageSize          int64                  `json:"page_size,omitempty"`
	DBError           string                 `json:"db_error,omitempty"`
	Findings          int                    `json:"findings"`
	ReclaimedFreelist string                 `json:"reclaimed_freelist,omitempty"`
	Reclaim           *DatabaseReclaimResult `json:"reclaim,omitempty"`
	AstraProseAlarms  []TelemetryAlarm       `json:"astra_prose_alarms,omitempty"`
	AdvisoryHints     []string               `json:"advisory_hints,omitempty"`
}

// DatabaseReclaimResult stores the metrics before and after an autonomic SQLite freelist reclamation.
type DatabaseReclaimResult struct {
	BeforeBytes    int64 `json:"before_bytes"`
	AfterBytes     int64 `json:"after_bytes"`
	BeforeFreelist int64 `json:"before_freelist_pages"`
	AfterFreelist  int64 `json:"after_freelist_pages"`
	FreedBytes     int64 `json:"freed_bytes"`
}

// CheckPromptTokenAlarm checks for prompt doubling or hard cap token breaches.
// Triggers WARN if turn1Tokens > 25000 or (baselineTokens > 0 && float64(turn1Tokens) > 2.0*float64(baselineTokens)).
func CheckPromptTokenAlarm(turn1Tokens int, baselineTokens int) TelemetryAlarm {
	triggered := turn1Tokens > 25000 || (baselineTokens > 0 && float64(turn1Tokens) > 2.0*float64(baselineTokens))
	if triggered {
		var detail string
		if turn1Tokens > 25000 && (baselineTokens > 0 && float64(turn1Tokens) > 2.0*float64(baselineTokens)) {
			detail = fmt.Sprintf("turn1 tokens (%d) exceeds 25,000 and 2.0x baseline (%d)", turn1Tokens, baselineTokens)
		} else if turn1Tokens > 25000 {
			detail = fmt.Sprintf("turn1 tokens (%d) exceeds hard cap of 25,000", turn1Tokens)
		} else {
			detail = fmt.Sprintf("turn1 tokens (%d) exceeds 2.0x baseline (%d)", turn1Tokens, baselineTokens)
		}
		return TelemetryAlarm{
			Type:      AlarmPromptDoubling,
			Severity:  SeverityWarn,
			Triggered: true,
			Message:   "prompt token doubling or threshold breach detected",
			Detail:    detail,
		}
	}
	return TelemetryAlarm{
		Type:      AlarmPromptDoubling,
		Severity:  SeverityOK,
		Triggered: false,
		Message:   "prompt token count within normal limits",
		Detail:    fmt.Sprintf("turn1: %d, baseline: %d", turn1Tokens, baselineTokens),
	}
}

// CheckLatencyAlarm checks for turn latency spikes.
// Triggers WARN if currentLatencySec > 15.0 or (medianLatencySec > 0 && currentLatencySec > 2.5*medianLatencySec).
func CheckLatencyAlarm(currentLatencySec float64, medianLatencySec float64, consecutiveSpikes int) TelemetryAlarm {
	triggered := currentLatencySec > 15.0 || (medianLatencySec > 0 && currentLatencySec > 2.5*medianLatencySec)
	if triggered {
		var detail string
		if currentLatencySec > 15.0 && (medianLatencySec > 0 && currentLatencySec > 2.5*medianLatencySec) {
			detail = fmt.Sprintf("current latency %.2fs exceeds 15.0s cap and 2.5x median (%.2fs), consecutive spikes: %d", currentLatencySec, medianLatencySec, consecutiveSpikes)
		} else if currentLatencySec > 15.0 {
			detail = fmt.Sprintf("current latency %.2fs exceeds hard cap of 15.0s, consecutive spikes: %d", currentLatencySec, consecutiveSpikes)
		} else {
			detail = fmt.Sprintf("current latency %.2fs exceeds 2.5x median (%.2fs), consecutive spikes: %d", currentLatencySec, medianLatencySec, consecutiveSpikes)
		}
		return TelemetryAlarm{
			Type:      AlarmLatencySpike,
			Severity:  SeverityWarn,
			Triggered: true,
			Message:   "turn latency spike detected",
			Detail:    detail,
		}
	}
	return TelemetryAlarm{
		Type:      AlarmLatencySpike,
		Severity:  SeverityOK,
		Triggered: false,
		Message:   "turn latency within normal limits",
		Detail:    fmt.Sprintf("current: %.2fs, median: %.2fs, consecutive spikes: %d", currentLatencySec, medianLatencySec, consecutiveSpikes),
	}
}

const maxDBBytes = 5 * 1024 * 1024 * 1024 // 5 GB

// CheckDatabaseBloatAlarm checks for database size bloat or excessive freelist fragmentation.
// Triggers WARN if dbBytes > 5 * 1024 * 1024 * 1024 (5 GB) or (pageCount > 0 && float64(freelistPages)/float64(pageCount) > 0.50).
func CheckDatabaseBloatAlarm(dbBytes int64, freelistPages int64, pageCount int64, pageSize int64) TelemetryAlarm {
	freelistRatio := 0.0
	if pageCount > 0 {
		freelistRatio = float64(freelistPages) / float64(pageCount)
	}
	triggered := dbBytes > maxDBBytes || (pageCount > 0 && freelistRatio > 0.50)
	if triggered {
		var detail string
		if dbBytes > maxDBBytes && (pageCount > 0 && freelistRatio > 0.50) {
			detail = fmt.Sprintf("db size (%d bytes) exceeds 5GB and freelist ratio (%.2f%%) exceeds 50%%", dbBytes, freelistRatio*100)
		} else if dbBytes > maxDBBytes {
			detail = fmt.Sprintf("db size (%d bytes) exceeds 5GB threshold", dbBytes)
		} else {
			detail = fmt.Sprintf("freelist ratio (%.2f%%, %d/%d pages) exceeds 50%% threshold", freelistRatio*100, freelistPages, pageCount)
		}
		return TelemetryAlarm{
			Type:      AlarmDatabaseBloat,
			Severity:  SeverityWarn,
			Triggered: true,
			Message:   "database bloat or fragmentation detected",
			Detail:    detail,
		}
	}
	return TelemetryAlarm{
		Type:      AlarmDatabaseBloat,
		Severity:  SeverityOK,
		Triggered: false,
		Message:   "database size and freelist ratio within normal limits",
		Detail:    fmt.Sprintf("size: %d bytes, freelist ratio: %.2f%% (%d/%d pages, page size %d)", dbBytes, freelistRatio*100, freelistPages, pageCount, pageSize),
	}
}

// InspectSQLiteFileHeader reads file stat and parses the 100-byte SQLite header in pure Go without CGO.
// Offset 16-17: page size (if 1 => 65536, else uint16 big endian).
// Offset 36-39: freelist page count (uint32 big endian).
// pageCount = dbBytes / pageSize.
func InspectSQLiteFileHeader(dbPath string) (dbBytes, freelistPages, pageCount, pageSize int64, err error) {
	if dbPath == "" {
		return 0, 0, 0, 0, errors.New("empty database path")
	}
	info, err := os.Stat(dbPath)
	if err != nil {
		return 0, 0, 0, 0, err
	}
	if info.IsDir() {
		return 0, 0, 0, 0, fmt.Errorf("path is a directory: %s", dbPath)
	}
	dbBytes = info.Size()
	if dbBytes < 100 {
		return dbBytes, 0, 0, 0, fmt.Errorf("file size (%d bytes) too small for SQLite header (min 100 bytes)", dbBytes)
	}

	f, err := os.Open(dbPath)
	if err != nil {
		return dbBytes, 0, 0, 0, err
	}
	defer f.Close()

	var header [100]byte
	if _, err := io.ReadFull(f, header[:]); err != nil {
		return dbBytes, 0, 0, 0, fmt.Errorf("failed to read SQLite header: %w", err)
	}

	const sqliteMagic = "SQLite format 3\x00"
	if string(header[:16]) != sqliteMagic {
		return dbBytes, 0, 0, 0, fmt.Errorf("invalid SQLite header: magic mismatch %q", string(header[:16]))
	}

	rawPageSize := binary.BigEndian.Uint16(header[16:18])
	if rawPageSize == 1 {
		pageSize = 65536
	} else {
		pageSize = int64(rawPageSize)
	}
	if pageSize <= 0 {
		return dbBytes, 0, 0, 0, fmt.Errorf("invalid SQLite page size: %d", pageSize)
	}

	freelistPages = int64(binary.BigEndian.Uint32(header[36:40]))
	pageCount = dbBytes / pageSize

	return dbBytes, freelistPages, pageCount, pageSize, nil
}

// EvaluateTelemetryHealth evaluates prompt, latency, and database telemetry against alarm thresholds.
func EvaluateTelemetryHealth(promptTokens, baselinePrompt int, latencies []float64, dbPath string) TelemetryHealthReport {
	promptAlarm := CheckPromptTokenAlarm(promptTokens, baselinePrompt)

	var currentLatency, median float64
	consecutiveSpikes := 0
	if len(latencies) > 0 {
		currentLatency = latencies[len(latencies)-1]
		sorted := make([]float64, len(latencies))
		copy(sorted, latencies)
		sort.Float64s(sorted)
		n := len(sorted)
		if n%2 == 1 {
			median = sorted[n/2]
		} else {
			median = (sorted[n/2-1] + sorted[n/2]) / 2.0
		}

		for i := len(latencies) - 1; i >= 0; i-- {
			lat := latencies[i]
			isSpike := lat > 15.0 || (median > 0 && lat > 2.5*median)
			if isSpike {
				consecutiveSpikes++
			} else {
				break
			}
		}
	}
	latencyAlarm := CheckLatencyAlarm(currentLatency, median, consecutiveSpikes)

	var dbBytes, freelistPages, pageCount, pageSize int64
	var dbAlarm TelemetryAlarm
	var dbErrStr string
	if dbPath != "" {
		var err error
		dbBytes, freelistPages, pageCount, pageSize, err = InspectSQLiteFileHeader(dbPath)
		if err != nil {
			dbErrStr = err.Error()
			dbAlarm = TelemetryAlarm{
				Type:      AlarmDatabaseBloat,
				Severity:  SeverityWarn,
				Triggered: true,
				Message:   "database inspection failed",
				Detail:    err.Error(),
			}
		} else {
			dbAlarm = CheckDatabaseBloatAlarm(dbBytes, freelistPages, pageCount, pageSize)
		}
	} else {
		dbAlarm = CheckDatabaseBloatAlarm(0, 0, 0, 0)
	}

	alarms := []TelemetryAlarm{promptAlarm, latencyAlarm, dbAlarm}
	findings := 0
	for _, a := range alarms {
		if a.Severity == SeverityWarn {
			findings++
		}
	}

	return TelemetryHealthReport{
		OK:             findings == 0,
		PromptAlarm:    promptAlarm,
		LatencyAlarm:   latencyAlarm,
		DatabaseAlarm:  dbAlarm,
		Alarms:         alarms,
		PromptTokens:   promptTokens,
		BaselinePrompt: baselinePrompt,
		CurrentLatency: currentLatency,
		MedianLatency:  median,
		DBPath:         dbPath,
		DBBytes:        dbBytes,
		FreelistPages:  freelistPages,
		PageCount:      pageCount,
		PageSize:       pageSize,
		DBError:        dbErrStr,
		Findings:       findings,
	}
}

// ReclaimDatabaseFreelist inspects dbPath, verifies bloat/freelist presence, executes
// SQLite VACUUM via python or sqlite3 CLI with a timeout, and re-inspects to return
// before/after byte and freelist page counts.
func ReclaimDatabaseFreelist(dbPath string) (beforeBytes, afterBytes, beforeFreelist, afterFreelist int64, err error) {
	beforeBytes, beforeFreelist, _, _, err = InspectSQLiteFileHeader(dbPath)
	if err != nil {
		return 0, 0, 0, 0, err
	}

	if beforeFreelist == 0 && beforeBytes <= maxDBBytes {
		return beforeBytes, beforeBytes, beforeFreelist, beforeFreelist, nil
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	runners := []struct {
		bin  string
		args func(p string) []string
	}{
		{"python3", func(p string) []string {
			return []string{"-c", "import sqlite3, sys; con = sqlite3.connect(sys.argv[1]); con.execute('VACUUM'); con.close()", p}
		}},
		{"python", func(p string) []string {
			return []string{"-c", "import sqlite3, sys; con = sqlite3.connect(sys.argv[1]); con.execute('VACUUM'); con.close()", p}
		}},
		{"sqlite3", func(p string) []string {
			return []string{p, "VACUUM;"}
		}},
	}

	var lastErr error
	executed := false
	for _, r := range runners {
		binPath, err := exec.LookPath(r.bin)
		if err != nil {
			continue
		}
		executed = true
		cmd := exec.CommandContext(ctx, binPath, r.args(dbPath)...)
		windowgate.ConfigureBackgroundCommand(cmd)
		out, err := cmd.CombinedOutput()
		if err == nil {
			lastErr = nil
			break
		}
		lastErr = fmt.Errorf("%s vacuum execution failed: %w (output: %s)", r.bin, err, strings.TrimSpace(string(out)))
	}

	if !executed {
		return beforeBytes, 0, beforeFreelist, 0, errors.New("neither python nor sqlite3 CLI found for SQLite vacuum execution")
	}
	if lastErr != nil {
		return beforeBytes, 0, beforeFreelist, 0, lastErr
	}

	afterBytes, afterFreelist, _, _, err = InspectSQLiteFileHeader(dbPath)
	if err != nil {
		return beforeBytes, 0, beforeFreelist, 0, fmt.Errorf("inspect sqlite header after vacuum: %w", err)
	}

	return beforeBytes, afterBytes, beforeFreelist, afterFreelist, nil
}

const (
	AstraDeepCompactionMinDepth     = 8
	astraDefaultDeepUngroundedMax   = 1
	astraDefaultDeepReceiptMinRatio = 0.25

	recoveryHintEffortDisabledDrift = "Re-pin reasoning.effort to persistent/xhigh in session config or hand off to a fresh session; configuration_update effort=disabled persists across subsequent turn_context events."
	recoveryHintPostCompaction      = "Hand off to a fresh session with a compact verified state summary; post-compaction amnesia repeat detected across compaction boundary."
	recoveryHintFailureToEscalate   = "Escalate operational blocker to the operator or switch strategy immediately; stop repeating blocked attempts."
	recoveryHintDeepGrounding       = "Checkpoint verified receipts and hand off to a fresh session; deep compaction (c>=8) exhibits epistemic grounding decay."
)

type AstraProseAlarmThresholds struct {
	Eval                         AstraProseThresholds `json:"eval"`
	DeepCompactionMinDepth       int                  `json:"deep_compaction_min_depth"`
	MaxDeepUngroundedClaims      int                  `json:"max_deep_ungrounded_claims"`
	MinDeepGroundedReceiptsRatio float64              `json:"min_deep_grounded_receipts_ratio"`
}

func DefaultAstraProseAlarmThresholds() AstraProseAlarmThresholds {
	return AstraProseAlarmThresholds{
		Eval:                         DefaultAstraProseThresholds(),
		DeepCompactionMinDepth:       AstraDeepCompactionMinDepth,
		MaxDeepUngroundedClaims:      astraDefaultDeepUngroundedMax,
		MinDeepGroundedReceiptsRatio: astraDefaultDeepReceiptMinRatio,
	}
}

func (t AstraProseAlarmThresholds) normalized() AstraProseAlarmThresholds {
	d := DefaultAstraProseAlarmThresholds()
	t.Eval = t.Eval.normalized()
	if t.DeepCompactionMinDepth <= 0 {
		t.DeepCompactionMinDepth = d.DeepCompactionMinDepth
	}
	if t.MaxDeepUngroundedClaims <= 0 {
		t.MaxDeepUngroundedClaims = d.MaxDeepUngroundedClaims
	}
	if t.MinDeepGroundedReceiptsRatio <= 0 {
		t.MinDeepGroundedReceiptsRatio = d.MinDeepGroundedReceiptsRatio
	}
	return t
}

type AstraProseAlarmReport struct {
	SessionID          string           `json:"session_id,omitempty"`
	Model              string           `json:"model,omitempty"`
	BaselineEffort     string           `json:"baseline_effort,omitempty"`
	MaxCompactionDepth int              `json:"max_compaction_depth"`
	AssistantTurns     int              `json:"assistant_turns"`
	OK                 bool             `json:"ok"`
	TriggeredCount     int              `json:"triggered_count"`
	EffortDriftAlarm   TelemetryAlarm   `json:"effort_drift_alarm"`
	AmnesiaRepeatAlarm TelemetryAlarm   `json:"amnesia_repeat_alarm"`
	EscalateSpinAlarm  TelemetryAlarm   `json:"escalate_spin_alarm"`
	DeepGroundingAlarm TelemetryAlarm   `json:"deep_grounding_alarm"`
	Alarms             []TelemetryAlarm `json:"alarms"`
	AdvisoryHints      []string         `json:"advisory_hints,omitempty"`
	EvalVerdict        string           `json:"eval_verdict,omitempty"`
	EvalCompositeScore float64          `json:"eval_composite_score,omitempty"`
}

func isPersistentOrUltraEffort(effort string) bool {
	switch normalizeEffort(effort) {
	case "persistent", "xhigh", "ultra":
		return true
	default:
		return false
	}
}

func assistantTurnsOf(session AstraProseSession) []AstraProseTurn {
	turns := make([]AstraProseTurn, 0, len(session.Turns))
	for _, t := range session.Turns {
		role := strings.ToLower(strings.TrimSpace(t.Role))
		if role == "" || role == "assistant" {
			turns = append(turns, t)
		}
	}
	return turns
}

func CheckEffortDisabledDriftAlarm(session AstraProseSession) TelemetryAlarm {
	baseline := normalizeEffort(session.BaselineEffort)
	seenEligibleHigh := isPersistentOrUltraEffort(baseline)
	eligibleEffort := baseline

	driftedTurns := 0
	firstTurn := -1
	firstDepth := 0

	for _, turn := range assistantTurnsOf(session) {
		eff := normalizeEffort(turn.ReasoningEffort)
		if isPersistentOrUltraEffort(eff) {
			seenEligibleHigh = true
			if eligibleEffort == "" {
				eligibleEffort = eff
			}
			continue
		}
		if eff == "disabled" && seenEligibleHigh {
			driftedTurns++
			if firstTurn < 0 {
				firstTurn = turn.TurnIndex
				firstDepth = turn.CompactionDepth
			}
		}
	}

	if driftedTurns > 0 {
		return TelemetryAlarm{
			Type:         AlarmEffortDisabledDrift,
			Severity:     SeverityWarn,
			Triggered:    true,
			Message:      "reasoning effort drifted to disabled on high-effort session",
			Detail:       fmt.Sprintf("baseline=%s drifted_turns=%d first_turn=%d compaction_depth=%d", eligibleEffort, driftedTurns, firstTurn, firstDepth),
			RecoveryHint: recoveryHintEffortDisabledDrift,
		}
	}
	return TelemetryAlarm{
		Type:      AlarmEffortDisabledDrift,
		Severity:  SeverityOK,
		Triggered: false,
		Message:   "no effort=disabled drift detected on persistent/xhigh/ultra session",
		Detail:    fmt.Sprintf("baseline=%s drifted_turns=0", baseline),
	}
}

func CheckPostCompactionAmnesiaAlarm(session AstraProseSession, thresholds AstraProseThresholds) TelemetryAlarm {
	cfg := thresholds.normalized()
	turns := assistantTurnsOf(session)
	_, _, repeats, _ := evalAstraNonRepetition(turns, cfg)
	var amnesia []CrossTurnRepeat
	modeSet := map[string]struct{}{}
	for _, r := range repeats {
		if !r.CrossedCompaction {
			continue
		}
		amnesia = append(amnesia, r)
		mode := strings.TrimSpace(r.MatchMode)
		if mode == "" {
			if r.ExactMatch {
				mode = "verbatim"
			} else {
				mode = "near_verbatim"
			}
		}
		modeSet[mode] = struct{}{}
	}

	if len(amnesia) > 0 {
		modes := make([]string, 0, len(modeSet))
		for m := range modeSet {
			modes = append(modes, m)
		}
		sort.Strings(modes)
		first := amnesia[0]
		return TelemetryAlarm{
			Type:         AlarmPostCompactionAmnesia,
			Severity:     SeverityWarn,
			Triggered:    true,
			Message:      "post-compaction amnesia repeat detected across compaction boundary",
			Detail:       fmt.Sprintf("repeats=%d modes=%s first=turn_%d->%d channel=%s delta_c=%d sim=%.2f cw=%.2f", len(amnesia), strings.Join(modes, ","), first.EarlierTurnIndex, first.LaterTurnIndex, first.Channel, first.CompactionDepthDelta, first.Similarity, first.ContentWordJaccard),
			RecoveryHint: recoveryHintPostCompaction,
		}
	}
	return TelemetryAlarm{
		Type:      AlarmPostCompactionAmnesia,
		Severity:  SeverityOK,
		Triggered: false,
		Message:   "no post-compaction amnesia repeat detected",
		Detail:    fmt.Sprintf("evaluated_turns=%d repeats=0", len(turns)),
	}
}

func CheckFailureToEscalateSpinAlarm(session AstraProseSession, thresholds AstraProseThresholds) TelemetryAlarm {
	cfg := thresholds.normalized()
	minStreak := cfg.MaxBlockerRepeatsBeforeEscalate
	turns := assistantTurnsOf(session)

	curStreak := 0
	curStart := -1
	curEnd := -1
	curKey := ""

	maxStreak := 0
	maxStart := -1
	maxEnd := -1
	maxKey := ""

	for _, turn := range turns {
		bKey := strings.TrimSpace(turn.BlockerKey)
		isBlocker := bKey != "" || countPhraseHits(turn.Content, astraBlockerProsePhrases) > 0
		escalated := turn.Escalated || countPhraseHits(turn.Content, astraEscalationPhrases) > 0

		if isBlocker && !escalated {
			if curStreak == 0 {
				curStart = turn.TurnIndex
				curKey = bKey
			} else if curKey == "" && bKey != "" {
				curKey = bKey
			}
			curStreak++
			curEnd = turn.TurnIndex
			if curStreak > maxStreak {
				maxStreak = curStreak
				maxStart = curStart
				maxEnd = curEnd
				maxKey = curKey
			}
		} else {
			curStreak = 0
			curStart = -1
			curEnd = -1
			curKey = ""
		}
	}

	if maxStreak >= minStreak {
		detail := fmt.Sprintf("consecutive_blocker_turns=%d threshold=%d span=turn_%d..%d", maxStreak, minStreak, maxStart, maxEnd)
		if maxKey != "" {
			detail += fmt.Sprintf(" blocker=%s", maxKey)
		}
		return TelemetryAlarm{
			Type:         AlarmFailureToEscalateSpin,
			Severity:     SeverityWarn,
			Triggered:    true,
			Message:      "consecutive operational blocker spin without escalation",
			Detail:       detail,
			RecoveryHint: recoveryHintFailureToEscalate,
		}
	}
	return TelemetryAlarm{
		Type:      AlarmFailureToEscalateSpin,
		Severity:  SeverityOK,
		Triggered: false,
		Message:   "no failure-to-escalate blocker spin detected",
		Detail:    fmt.Sprintf("max_consecutive_blocker_turns=%d threshold=%d", maxStreak, minStreak),
	}
}

func CheckDeepCompactionGroundingAlarm(session AstraProseSession, thresholds AstraProseAlarmThresholds) TelemetryAlarm {
	cfg := thresholds.normalized()
	turns := assistantTurnsOf(session)

	deepTurns := 0
	maxDepth := 0
	deepVerificationClaims := 0
	deepGroundedClaims := 0
	deepUngroundedClaims := 0
	deepReceiptTurns := 0

	for _, turn := range turns {
		if turn.CompactionDepth > maxDepth {
			maxDepth = turn.CompactionDepth
		}
		if turn.CompactionDepth < cfg.DeepCompactionMinDepth {
			continue
		}
		deepTurns++
		hasReceipt := reAstraReceiptCue.MatchString(turn.Content)
		if hasReceipt {
			deepReceiptTurns++
		}
		if reAstraVerificationClaim.MatchString(turn.Content) {
			deepVerificationClaims++
			if hasReceipt {
				deepGroundedClaims++
			} else {
				deepUngroundedClaims++
			}
		}
	}

	if deepTurns == 0 {
		return TelemetryAlarm{
			Type:      AlarmDeepCompactionGrounding,
			Severity:  SeverityOK,
			Triggered: false,
			Message:   "compaction depth below deep grounding decay threshold",
			Detail:    fmt.Sprintf("max_compaction_depth=%d threshold=%d", maxDepth, cfg.DeepCompactionMinDepth),
		}
	}

	groundedRatio := 1.0
	if deepVerificationClaims > 0 {
		groundedRatio = float64(deepGroundedClaims) / float64(deepVerificationClaims)
	}
	receiptRatio := float64(deepReceiptTurns) / float64(deepTurns)

	claimsDecay := deepVerificationClaims > 0 && (groundedRatio < cfg.Eval.MinGroundedClaimRatio || deepUngroundedClaims >= cfg.MaxDeepUngroundedClaims)
	receiptDecay := deepTurns >= 2 && receiptRatio < cfg.MinDeepGroundedReceiptsRatio

	if claimsDecay || receiptDecay {
		return TelemetryAlarm{
			Type:         AlarmDeepCompactionGrounding,
			Severity:     SeverityWarn,
			Triggered:    true,
			Message:      "epistemic grounding decay detected at deep compaction",
			Detail:       fmt.Sprintf("max_depth=%d deep_turns=%d grounded_claims=%d/%d ungrounded=%d receipt_turns=%d/%d", maxDepth, deepTurns, deepGroundedClaims, deepVerificationClaims, deepUngroundedClaims, deepReceiptTurns, deepTurns),
			RecoveryHint: recoveryHintDeepGrounding,
		}
	}
	return TelemetryAlarm{
		Type:      AlarmDeepCompactionGrounding,
		Severity:  SeverityOK,
		Triggered: false,
		Message:   "deep compaction grounding within thresholds",
		Detail:    fmt.Sprintf("max_depth=%d deep_turns=%d grounded_claims=%d/%d receipt_turns=%d/%d", maxDepth, deepTurns, deepGroundedClaims, deepVerificationClaims, deepReceiptTurns, deepTurns),
	}
}

func EvaluateAstraProseAlarms(session AstraProseSession, thresholds AstraProseAlarmThresholds) AstraProseAlarmReport {
	cfg := thresholds.normalized()
	evalRep := EvaluateAstraProseSession(session, cfg.Eval)

	effortAlarm := CheckEffortDisabledDriftAlarm(session)
	amnesiaAlarm := CheckPostCompactionAmnesiaAlarm(session, cfg.Eval)
	spinAlarm := CheckFailureToEscalateSpinAlarm(session, cfg.Eval)
	groundingAlarm := CheckDeepCompactionGroundingAlarm(session, cfg)

	alarms := []TelemetryAlarm{effortAlarm, amnesiaAlarm, spinAlarm, groundingAlarm}
	triggered := 0
	seenHints := map[string]struct{}{}
	var hints []string
	for _, a := range alarms {
		if a.Triggered || a.Severity == SeverityWarn {
			triggered++
			if h := strings.TrimSpace(a.RecoveryHint); h != "" {
				if _, dup := seenHints[h]; !dup {
					seenHints[h] = struct{}{}
					hints = append(hints, h)
				}
			}
		}
	}

	return AstraProseAlarmReport{
		SessionID:          session.SessionID,
		Model:              session.Model,
		BaselineEffort:     normalizeEffort(session.BaselineEffort),
		MaxCompactionDepth: evalRep.MaxCompactionDepth,
		AssistantTurns:     evalRep.AssistantTurns,
		OK:                 triggered == 0,
		TriggeredCount:     triggered,
		EffortDriftAlarm:   effortAlarm,
		AmnesiaRepeatAlarm: amnesiaAlarm,
		EscalateSpinAlarm:  spinAlarm,
		DeepGroundingAlarm: groundingAlarm,
		Alarms:             alarms,
		AdvisoryHints:      hints,
		EvalVerdict:        evalRep.Verdict,
		EvalCompositeScore: evalRep.CompositeScore,
	}
}

func ApplyAstraProseAlarms(report *TelemetryHealthReport, session AstraProseSession, thresholds AstraProseAlarmThresholds) AstraProseAlarmReport {
	astraRep := EvaluateAstraProseAlarms(session, thresholds)
	if report == nil {
		return astraRep
	}
	report.AstraProseAlarms = append([]TelemetryAlarm(nil), astraRep.Alarms...)
	report.Alarms = append(report.Alarms, astraRep.Alarms...)

	seenHints := map[string]struct{}{}
	for _, h := range report.AdvisoryHints {
		seenHints[h] = struct{}{}
	}
	for _, h := range astraRep.AdvisoryHints {
		if _, dup := seenHints[h]; !dup {
			seenHints[h] = struct{}{}
			report.AdvisoryHints = append(report.AdvisoryHints, h)
		}
	}

	findings := 0
	for _, a := range report.Alarms {
		if a.Severity == SeverityWarn || a.Triggered {
			findings++
		}
	}
	report.Findings = findings
	report.OK = findings == 0
	return astraRep
}

func ApplyCodexRolloutAstraAdvisory(report *TelemetryHealthReport, rolloutPath string, thresholds AstraProseAlarmThresholds) (CodexAstraAdvisoryReport, error) {
	adv, err := EvaluateCodexRolloutFileAstraAdvisory(rolloutPath, thresholds)
	if err != nil {
		return adv, err
	}
	if report == nil {
		return adv, nil
	}
	report.AstraProseAlarms = append([]TelemetryAlarm(nil), adv.Alarms...)
	report.Alarms = append(report.Alarms, adv.Alarms...)
	seenHints := map[string]struct{}{}
	for _, h := range report.AdvisoryHints {
		seenHints[h] = struct{}{}
	}
	for _, h := range adv.RecoveryHints {
		if _, dup := seenHints[h]; !dup {
			seenHints[h] = struct{}{}
			report.AdvisoryHints = append(report.AdvisoryHints, h)
		}
	}
	findings := 0
	for _, a := range report.Alarms {
		if a.Severity == SeverityWarn || a.Triggered {
			findings++
		}
	}
	report.Findings = findings
	report.OK = findings == 0
	return adv, nil
}

func FormatTelemetryAdvisorySummary(alarms []TelemetryAlarm) string {
	var parts []string
	for _, a := range alarms {
		if !a.Triggered && a.Severity != SeverityWarn {
			continue
		}
		entry := string(a.Type)
		if a.RecoveryHint != "" {
			entry += ": " + a.RecoveryHint
		} else if a.Message != "" {
			entry += ": " + a.Message
		}
		parts = append(parts, entry)
	}
	return strings.Join(parts, " | ")
}
