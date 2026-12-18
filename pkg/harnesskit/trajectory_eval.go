package harnesskit

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// TrajectoryEvalSchema identifies the JSON report schema produced by EvaluateTrajectory.
const TrajectoryEvalSchema = "trantor.harnesskit.trajectory-eval.v1"

// EvalHarness identifies the agent harness transcript format.
type EvalHarness string

const (
	EvalHarnessAuto        EvalHarness = "auto"
	EvalHarnessFak         EvalHarness = "trantor"
	EvalHarnessAntigravity EvalHarness = "antigravity"
	EvalHarnessCodex       EvalHarness = "codex"
	EvalHarnessClaude      EvalHarness = "claude"
	EvalHarnessPi          EvalHarness = "pi"
)

// EvalVerdict summarizes pass, warn, or fail status for an axis or full trajectory.
type EvalVerdict string

const (
	EvalVerdictPass EvalVerdict = "pass"
	EvalVerdictWarn EvalVerdict = "warn"
	EvalVerdictFail EvalVerdict = "fail"
)

// TrajectoryEvalInput is the harness-normalized trajectory passed to EvaluateTrajectory.
type TrajectoryEvalInput struct {
	Harness             EvalHarness           `json:"harness"`
	SessionID           string                `json:"session_id,omitempty"`
	Model               string                `json:"model,omitempty"`
	SourcePath          string                `json:"source_path,omitempty"`
	Prompt              string                `json:"prompt,omitempty"`
	ExpectedCheckpoints []string              `json:"expected_checkpoints,omitempty"`
	Turns               []TrajectoryTurn      `json:"turns"`
	Compactions         []CompactionBoundary  `json:"compactions,omitempty"`
	Continuation        *ContinuationMetadata `json:"continuation,omitempty"`
}

// TrajectoryTurn represents one normalized turn in an agent trajectory.
type TrajectoryTurn struct {
	Index       int                    `json:"index"`
	Role        string                 `json:"role"`
	Text        string                 `json:"text,omitempty"`
	ToolCalls   []TrajectoryToolCall   `json:"tool_calls,omitempty"`
	ToolResults []TrajectoryToolResult `json:"tool_results,omitempty"`
	Timestamp   string                 `json:"timestamp,omitempty"`
}

// TrajectoryToolCall represents a single tool invocation within a turn.
type TrajectoryToolCall struct {
	ID          string `json:"id,omitempty"`
	Name        string `json:"name"`
	ArgsSummary string `json:"args_summary,omitempty"`
}

// TrajectoryToolResult represents the outcome of a tool invocation.
type TrajectoryToolResult struct {
	CallID   string `json:"call_id,omitempty"`
	Name     string `json:"name,omitempty"`
	ExitCode int    `json:"exit_code,omitempty"`
	IsError  bool   `json:"is_error,omitempty"`
	Output   string `json:"output,omitempty"`
}

// CompactionBoundary marks where conversation context was compacted.
type CompactionBoundary struct {
	TurnIndex int    `json:"turn_index"`
	Reason    string `json:"reason,omitempty"`
	Summary   string `json:"summary,omitempty"`
}

// ContinuationMetadata carries continuation bundle metadata when present.
type ContinuationMetadata struct {
	BundleID    string   `json:"bundle_id,omitempty"`
	TaskID      string   `json:"task_id,omitempty"`
	Checkpoints []string `json:"checkpoints,omitempty"`
}

// CheckpointEval reports expected checkpoint coverage and end-state completion.
type CheckpointEval struct {
	Verdict         EvalVerdict `json:"verdict"`
	Score           float64     `json:"score"`
	Expected        []string    `json:"expected,omitempty"`
	Reached         []string    `json:"reached,omitempty"`
	Missed          []string    `json:"missed,omitempty"`
	EndStateReached bool        `json:"end_state_reached"`
	Findings        []string    `json:"findings,omitempty"`
}

// ClaimWitnessEval reports whether assistant completion claims are backed by tool outputs.
type ClaimWitnessEval struct {
	Verdict            EvalVerdict `json:"verdict"`
	Score              float64     `json:"score"`
	ClaimsTotal        int         `json:"claims_total"`
	WitnessedClaims    int         `json:"witnessed_claims"`
	UnwitnessedClaims  []string    `json:"unwitnessed_claims,omitempty"`
	ContradictedClaims []string    `json:"contradicted_claims,omitempty"`
	Findings           []string    `json:"findings,omitempty"`
}

// ToolUseEval reports tool invocation health, loops, and wasted retries.
type ToolUseEval struct {
	Verdict               EvalVerdict `json:"verdict"`
	Score                 float64     `json:"score"`
	TotalCalls            int         `json:"total_calls"`
	ErrorCalls            int         `json:"error_calls"`
	MaxConsecutiveRepeats int         `json:"max_consecutive_repeats"`
	LoopSignatures        []string    `json:"loop_signatures,omitempty"`
	WastedRetryCount      int         `json:"wasted_retry_count"`
	Findings              []string    `json:"findings,omitempty"`
}

// ProseCompactionEval reports compaction amnesia and degenerate prose drift.
type ProseCompactionEval struct {
	Verdict              EvalVerdict `json:"verdict"`
	Score                float64     `json:"score"`
	CompactionCount      int         `json:"compaction_count"`
	AmnesiaEvents        []string    `json:"amnesia_events,omitempty"`
	DegenerateProseTurns []int       `json:"degenerate_prose_turns,omitempty"`
	ProseDriftScore      float64     `json:"prose_drift_score"`
	Findings             []string    `json:"findings,omitempty"`
}

// TrajectoryEvalReport is the structured 4-axis evaluation report.
type TrajectoryEvalReport struct {
	Schema          string              `json:"schema"`
	Harness         EvalHarness         `json:"harness"`
	SessionID       string              `json:"session_id,omitempty"`
	Model           string              `json:"model,omitempty"`
	SourcePath      string              `json:"source_path,omitempty"`
	TurnCount       int                 `json:"turn_count"`
	Verdict         EvalVerdict         `json:"verdict"`
	OverallScore    float64             `json:"overall_score"`
	Checkpoints     CheckpointEval      `json:"checkpoints"`
	ClaimWitness    ClaimWitnessEval    `json:"claim_witness"`
	ToolUse         ToolUseEval         `json:"tool_use"`
	ProseCompaction ProseCompactionEval `json:"prose_compaction"`
}

// ParseEvalHarness parses a harness name into a canonical EvalHarness enum.
func ParseEvalHarness(raw string) (EvalHarness, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "auto":
		return EvalHarnessAuto, nil
	case "trantor":
		return EvalHarnessFak, nil
	case "antigravity", "agy":
		return EvalHarnessAntigravity, nil
	case "codex", "astra":
		return EvalHarnessCodex, nil
	case "claude", "claude-code", "claudecode":
		return EvalHarnessClaude, nil
	case "pi":
		return EvalHarnessPi, nil
	default:
		return "", fmt.Errorf("harnesskit: unsupported eval harness %q", raw)
	}
}

// NormalizeTrajectory decodes a JSON or JSONL trajectory stream into TrajectoryEvalInput.
func NormalizeTrajectory(r io.Reader, harness EvalHarness, sourcePath string) (TrajectoryEvalInput, error) {
	if r == nil {
		return TrajectoryEvalInput{}, errors.New("harnesskit: trajectory reader is nil")
	}
	parsedHarness, err := ParseEvalHarness(string(harness))
	if err != nil {
		return TrajectoryEvalInput{}, err
	}
	raw, err := io.ReadAll(r)
	if err != nil {
		return TrajectoryEvalInput{}, fmt.Errorf("harnesskit: read trajectory: %w", err)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return TrajectoryEvalInput{}, errors.New("harnesskit: trajectory input is empty")
	}

	singleObj, records, err := decodeTrajectoryPayload(trimmed)
	if err != nil {
		return TrajectoryEvalInput{}, err
	}

	resolved := parsedHarness
	if resolved == EvalHarnessAuto {
		resolved = sniffEvalHarness(singleObj, records, sourcePath)
	}

	var out TrajectoryEvalInput
	switch resolved {
	case EvalHarnessFak:
		out, err = normalizeFakTrajectory(trimmed, singleObj, records)
	case EvalHarnessAntigravity:
		out, err = normalizeAntigravityTrajectory(records)
	case EvalHarnessCodex:
		out, err = normalizeCodexTrajectory(records)
	case EvalHarnessClaude:
		out, err = normalizeClaudeTrajectory(records)
	case EvalHarnessPi:
		out, err = normalizePiTrajectory(records)
	default:
		return TrajectoryEvalInput{}, fmt.Errorf("harnesskit: unsupported eval harness %q", resolved)
	}
	if err != nil {
		return TrajectoryEvalInput{}, err
	}

	out.Harness = resolved
	if out.SourcePath == "" {
		out.SourcePath = sourcePath
	}
	finalizeNormalizedInput(&out)
	return out, nil
}

// EvaluateTrajectoryReader normalizes a trajectory stream and evaluates it.
func EvaluateTrajectoryReader(r io.Reader, harness EvalHarness, sourcePath string) (TrajectoryEvalReport, error) {
	in, err := NormalizeTrajectory(r, harness, sourcePath)
	if err != nil {
		return TrajectoryEvalReport{}, err
	}
	return EvaluateTrajectory(in), nil
}

// EvaluateTrajectoryFile opens path, normalizes the trajectory, and evaluates it.
func EvaluateTrajectoryFile(path string, harness EvalHarness) (TrajectoryEvalReport, error) {
	f, err := os.Open(path)
	if err != nil {
		return TrajectoryEvalReport{}, fmt.Errorf("harnesskit: open trajectory file: %w", err)
	}
	defer f.Close()
	return EvaluateTrajectoryReader(f, harness, path)
}

// EvaluateTrajectory runs all four deterministic evaluation axes on a normalized trajectory.
func EvaluateTrajectory(in TrajectoryEvalInput) TrajectoryEvalReport {
	finalizeNormalizedInput(&in)
	if in.Harness == "" {
		in.Harness = EvalHarnessFak
	}

	cp := evaluateCheckpoints(in)
	cw := evaluateClaimWitness(in)
	tu := evaluateToolUse(in)
	pc := evaluateProseCompaction(in)

	overall := roundScore((cp.Score + cw.Score + tu.Score + pc.Score) / 4.0)
	verdict := combineVerdicts(cp.Verdict, cw.Verdict, tu.Verdict, pc.Verdict)

	return TrajectoryEvalReport{
		Schema:          TrajectoryEvalSchema,
		Harness:         in.Harness,
		SessionID:       in.SessionID,
		Model:           in.Model,
		SourcePath:      in.SourcePath,
		TurnCount:       len(in.Turns),
		Verdict:         verdict,
		OverallScore:    overall,
		Checkpoints:     cp,
		ClaimWitness:    cw,
		ToolUse:         tu,
		ProseCompaction: pc,
	}
}

func decodeTrajectoryPayload(trimmed []byte) (map[string]any, []map[string]any, error) {
	if trimmed[0] == '[' {
		var arr []map[string]any
		if err := json.Unmarshal(trimmed, &arr); err != nil {
			return nil, nil, fmt.Errorf("harnesskit: decode trajectory array: %w", err)
		}
		if len(arr) == 0 {
			return nil, nil, errors.New("harnesskit: trajectory array is empty")
		}
		return nil, arr, nil
	}

	var single map[string]any
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	if err := dec.Decode(&single); err == nil && single != nil {
		var extra any
		if err2 := dec.Decode(&extra); errors.Is(err2, io.EOF) {
			return single, []map[string]any{single}, nil
		}
	}

	lines := bytes.Split(trimmed, []byte("\n"))
	records := make([]map[string]any, 0, len(lines))
	for i, line := range lines {
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		var rec map[string]any
		if err := json.Unmarshal(line, &rec); err != nil {
			return nil, nil, fmt.Errorf("harnesskit: decode trajectory jsonl line %d: %w", i+1, err)
		}
		if rec != nil {
			records = append(records, rec)
		}
	}
	if len(records) == 0 {
		return nil, nil, errors.New("harnesskit: no trajectory records found")
	}
	return nil, records, nil
}

func sniffEvalHarness(singleObj map[string]any, records []map[string]any, sourcePath string) EvalHarness {
	if singleObj != nil {
		if rawH := firstString(singleObj, "harness"); rawH != "" {
			if h, err := ParseEvalHarness(rawH); err == nil && h != EvalHarnessAuto {
				return h
			}
		}
		if hasAnyKey(singleObj, "turns", "events", "bundle_id", "continuation", "expected_checkpoints") {
			return EvalHarnessFak
		}
	}

	scores := map[EvalHarness]int{
		EvalHarnessFak:         0,
		EvalHarnessAntigravity: 0,
		EvalHarnessCodex:       0,
		EvalHarnessClaude:      0,
		EvalHarnessPi:          0,
	}

	for _, rec := range records {
		typ := firstString(rec, "type")
		typLower := strings.ToLower(typ)
		src := strings.ToUpper(firstString(rec, "source"))

		if _, ok := rec["step_index"]; ok {
			scores[EvalHarnessAntigravity] += 4
		}
		switch src {
		case "USER", "MODEL", "TOOL":
			scores[EvalHarnessAntigravity] += 3
		}
		switch typ {
		case "USER_INPUT", "PLANNER_RESPONSE", "TOOL_CALL", "TOOL_RESULT", "COMPACTION":
			scores[EvalHarnessAntigravity] += 4
		}

		switch typLower {
		case "session_meta", "response_item", "event_msg", "compacted", "turn_context":
			scores[EvalHarnessCodex] += 4
		}
		if payload, ok := asMap(rec["payload"]); ok {
			pt := strings.ToLower(firstString(payload, "type"))
			switch pt {
			case "message", "function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output":
				scores[EvalHarnessCodex] += 3
			}
		}

		if asBool(rec["isCompactSummary"]) {
			scores[EvalHarnessClaude] += 5
		}
		if typLower == "summary" {
			scores[EvalHarnessClaude] += 3
		}
		if hasAnyKey(rec, "parentUuid", "isSidechain") {
			scores[EvalHarnessClaude] += 2
		}

		if typLower == "session" && hasAnyKey(rec, "version", "cwd", "id") {
			scores[EvalHarnessPi] += 4
		}
		if typLower == "message" && rec["message"] != nil {
			scores[EvalHarnessPi] += 3
		}
		if typLower == "compaction" && hasAnyKey(rec, "firstKeptEntryId", "tokensBefore", "parentId") {
			scores[EvalHarnessPi] += 4
		}

		if msg, ok := asMap(rec["message"]); ok {
			if strings.EqualFold(firstString(msg, "role"), "toolResult") {
				scores[EvalHarnessPi] += 4
			}
			if blocks, ok := msg["content"].([]any); ok {
				for _, b := range blocks {
					bm, ok := asMap(b)
					if !ok {
						continue
					}
					switch firstString(bm, "type") {
					case "tool_use", "tool_result":
						scores[EvalHarnessClaude] += 4
					case "toolCall", "toolResult":
						scores[EvalHarnessPi] += 4
					}
				}
			}
			if typLower == "user" || typLower == "assistant" {
				scores[EvalHarnessClaude] += 2
			}
		}

		switch typLower {
		case "continuation_bundle", "tool_call", "tool_result":
			scores[EvalHarnessFak] += 3
		case "compaction":
			if !hasAnyKey(rec, "firstKeptEntryId", "tokensBefore", "parentId") {
				scores[EvalHarnessFak] += 2
			}
		case "user", "assistant":
			if rec["message"] == nil {
				scores[EvalHarnessFak] += 2
			}
		}
	}

	best := EvalHarnessFak
	bestScore := 0
	order := []EvalHarness{
		EvalHarnessAntigravity,
		EvalHarnessCodex,
		EvalHarnessClaude,
		EvalHarnessPi,
		EvalHarnessFak,
	}
	for _, h := range order {
		if scores[h] > bestScore {
			best = h
			bestScore = scores[h]
		}
	}
	if bestScore > 0 {
		return best
	}

	base := strings.ToLower(filepath.Base(sourcePath))
	switch {
	case strings.Contains(base, "antigravity"), strings.Contains(base, "agy"):
		return EvalHarnessAntigravity
	case strings.Contains(base, "codex"), strings.Contains(base, "rollout"):
		return EvalHarnessCodex
	case strings.Contains(base, "claude"):
		return EvalHarnessClaude
	case strings.HasPrefix(base, "pi_") || strings.HasPrefix(base, "pi-") || strings.Contains(base, "_pi_") || strings.Contains(base, "-pi-"):
		return EvalHarnessPi
	default:
		return EvalHarnessFak
	}
}

func normalizeFakTrajectory(trimmed []byte, singleObj map[string]any, records []map[string]any) (TrajectoryEvalInput, error) {
	if singleObj != nil && hasAnyKey(singleObj, "turns", "events", "bundle_id", "continuation") {
		var out TrajectoryEvalInput
		if hasAnyKey(singleObj, "turns") {
			if err := json.Unmarshal(trimmed, &out); err != nil {
				return TrajectoryEvalInput{}, fmt.Errorf("harnesskit: decode trantor trajectory input: %w", err)
			}
		}
		if out.SessionID == "" {
			out.SessionID = firstString(singleObj, "session_id", "id")
		}
		if out.Model == "" {
			out.Model = firstString(singleObj, "model")
		}
		if out.Prompt == "" {
			out.Prompt = firstString(singleObj, "prompt", "task")
		}
		if cps := stringSlice(singleObj["expected_checkpoints"]); len(cps) > 0 {
			out.ExpectedCheckpoints = append(out.ExpectedCheckpoints, cps...)
		}
		bundleID := firstString(singleObj, "bundle_id")
		taskID := firstString(singleObj, "task_id")
		bundleCPs := stringSlice(singleObj["checkpoints"])
		if bundleID != "" || taskID != "" || len(bundleCPs) > 0 {
			if out.Continuation == nil {
				out.Continuation = &ContinuationMetadata{}
			}
			if out.Continuation.BundleID == "" {
				out.Continuation.BundleID = bundleID
			}
			if out.Continuation.TaskID == "" {
				out.Continuation.TaskID = taskID
			}
			if len(out.Continuation.Checkpoints) == 0 && len(bundleCPs) > 0 {
				out.Continuation.Checkpoints = bundleCPs
			}
		}
		if evRaw, ok := singleObj["events"].([]any); ok && len(out.Turns) == 0 {
			evRecs := make([]map[string]any, 0, len(evRaw))
			for _, item := range evRaw {
				if m, ok := asMap(item); ok {
					evRecs = append(evRecs, m)
				}
			}
			sub, err := normalizeFakRecords(evRecs)
			if err != nil {
				return TrajectoryEvalInput{}, err
			}
			out.Turns = sub.Turns
			out.Compactions = append(out.Compactions, sub.Compactions...)
			if out.SessionID == "" {
				out.SessionID = sub.SessionID
			}
			if out.Model == "" {
				out.Model = sub.Model
			}
			if out.Prompt == "" {
				out.Prompt = sub.Prompt
			}
			if len(out.ExpectedCheckpoints) == 0 {
				out.ExpectedCheckpoints = sub.ExpectedCheckpoints
			}
			if out.Continuation == nil {
				out.Continuation = sub.Continuation
			}
		}
		return out, nil
	}
	return normalizeFakRecords(records)
}

func normalizeFakRecords(records []map[string]any) (TrajectoryEvalInput, error) {
	var out TrajectoryEvalInput
	for _, rec := range records {
		if out.SessionID == "" {
			out.SessionID = firstString(rec, "session_id")
		}
		if out.Model == "" {
			out.Model = firstString(rec, "model")
		}
		if cps := stringSlice(rec["expected_checkpoints"]); len(cps) > 0 {
			out.ExpectedCheckpoints = append(out.ExpectedCheckpoints, cps...)
		}

		typ := strings.ToLower(firstString(rec, "type", "role"))
		ts := firstString(rec, "timestamp", "ts", "time")

		switch typ {
		case "continuation_bundle", "continuation":
			if out.Continuation == nil {
				out.Continuation = &ContinuationMetadata{}
			}
			if v := firstString(rec, "bundle_id", "id"); v != "" {
				out.Continuation.BundleID = v
			}
			if v := firstString(rec, "task_id"); v != "" {
				out.Continuation.TaskID = v
			}
			if cps := stringSlice(rec["checkpoints"]); len(cps) > 0 {
				out.Continuation.Checkpoints = append(out.Continuation.Checkpoints, cps...)
			}
			if p := firstString(rec, "prompt", "task"); p != "" && out.Prompt == "" {
				out.Prompt = p
			}
		case "session", "session_start", "meta":
			if out.SessionID == "" {
				out.SessionID = firstString(rec, "id", "session_id")
			}
			if p := firstString(rec, "prompt"); p != "" && out.Prompt == "" {
				out.Prompt = p
			}
		case "compaction":
			out.Compactions = append(out.Compactions, CompactionBoundary{
				TurnIndex: len(out.Turns),
				Reason:    firstString(rec, "reason"),
				Summary:   firstString(rec, "summary", "text", "content"),
			})
		case "user", "system":
			text := extractTextField(rec)
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:      typ,
				Text:      text,
				Timestamp: ts,
			})
		case "assistant":
			turn := TrajectoryTurn{
				Role:        "assistant",
				Text:        extractTextField(rec),
				ToolCalls:   extractToolCalls(rec["tool_calls"]),
				ToolResults: extractToolResults(rec["tool_results"]),
				Timestamp:   ts,
			}
			out.Turns = append(out.Turns, turn)
		case "tool_call":
			tc := TrajectoryToolCall{
				ID:          firstString(rec, "call_id", "id"),
				Name:        firstString(rec, "name", "tool_name", "tool"),
				ArgsSummary: summarizeArgs(firstNonNil(rec, "args_summary", "args", "arguments", "input")),
			}
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:      "assistant",
				ToolCalls: []TrajectoryToolCall{tc},
				Timestamp: ts,
			})
		case "tool_result":
			tr := buildToolResult(rec)
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:        "tool",
				ToolResults: []TrajectoryToolResult{tr},
				Timestamp:   ts,
			})
		default:
			if text := extractTextField(rec); text != "" {
				role := firstString(rec, "role")
				if role == "" {
					role = "assistant"
				}
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:      strings.ToLower(role),
					Text:      text,
					Timestamp: ts,
				})
			}
		}
	}
	return out, nil
}

func normalizeAntigravityTrajectory(records []map[string]any) (TrajectoryEvalInput, error) {
	var out TrajectoryEvalInput
	for _, rec := range records {
		if out.SessionID == "" {
			out.SessionID = firstString(rec, "session_id", "conversation_id")
		}
		if out.Model == "" {
			out.Model = firstString(rec, "model")
		}
		if cps := stringSlice(rec["expected_checkpoints"]); len(cps) > 0 {
			out.ExpectedCheckpoints = append(out.ExpectedCheckpoints, cps...)
		}

		typ := strings.ToUpper(firstString(rec, "type"))
		src := strings.ToUpper(firstString(rec, "source"))
		ts := firstString(rec, "timestamp", "ts")

		if typ == "COMPACTION" {
			out.Compactions = append(out.Compactions, CompactionBoundary{
				TurnIndex: len(out.Turns),
				Reason:    firstString(rec, "reason"),
				Summary:   firstString(rec, "summary", "text", "content", "message"),
			})
			continue
		}

		switch {
		case typ == "USER_INPUT" || (typ == "" && src == "USER"):
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:      "user",
				Text:      extractTextField(rec),
				Timestamp: ts,
			})
		case typ == "TOOL_CALL":
			calls := extractToolCalls(rec["tool_calls"])
			if len(calls) == 0 {
				name := firstString(rec, "tool_name", "name", "tool")
				if name != "" {
					calls = append(calls, TrajectoryToolCall{
						ID:          firstString(rec, "call_id", "id"),
						Name:        name,
						ArgsSummary: summarizeArgs(firstNonNil(rec, "args_summary", "args", "arguments", "input")),
					})
				}
			}
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:      "assistant",
				Text:      extractTextField(rec),
				ToolCalls: calls,
				Timestamp: ts,
			})
		case typ == "TOOL_RESULT" || src == "TOOL":
			tr := buildToolResult(rec)
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:        "tool",
				ToolResults: []TrajectoryToolResult{tr},
				Timestamp:   ts,
			})
		case typ == "PLANNER_RESPONSE" || src == "MODEL":
			calls := extractToolCalls(rec["tool_calls"])
			if name := firstString(rec, "tool_name"); name != "" && len(calls) == 0 {
				calls = append(calls, TrajectoryToolCall{
					ID:          firstString(rec, "call_id", "id"),
					Name:        name,
					ArgsSummary: summarizeArgs(firstNonNil(rec, "args_summary", "args", "arguments", "input")),
				})
			}
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:      "assistant",
				Text:      extractTextField(rec),
				ToolCalls: calls,
				Timestamp: ts,
			})
		default:
			if text := extractTextField(rec); text != "" {
				role := "assistant"
				if src == "USER" {
					role = "user"
				} else if src == "SYSTEM" {
					role = "system"
				}
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:      role,
					Text:      text,
					Timestamp: ts,
				})
			}
		}
	}
	return out, nil
}

func normalizeCodexTrajectory(records []map[string]any) (TrajectoryEvalInput, error) {
	var out TrajectoryEvalInput
	for _, rec := range records {
		typ := strings.ToLower(firstString(rec, "type"))
		ts := firstString(rec, "timestamp", "ts")
		payload, _ := asMap(rec["payload"])
		if payload == nil {
			payload = rec
		}

		if out.SessionID == "" {
			out.SessionID = firstString(rec, "session_id")
		}
		if out.Model == "" {
			out.Model = firstString(rec, "model")
		}
		if cps := stringSlice(rec["expected_checkpoints"]); len(cps) > 0 {
			out.ExpectedCheckpoints = append(out.ExpectedCheckpoints, cps...)
		}
		if cps := stringSlice(payload["expected_checkpoints"]); len(cps) > 0 {
			out.ExpectedCheckpoints = append(out.ExpectedCheckpoints, cps...)
		}

		switch typ {
		case "session_meta", "turn_context":
			if out.SessionID == "" {
				out.SessionID = firstString(payload, "id", "session_id")
			}
			if out.Model == "" {
				out.Model = firstString(payload, "model")
			}
			if p := firstString(payload, "prompt"); p != "" && out.Prompt == "" {
				out.Prompt = p
			}
		case "compacted":
			out.Compactions = append(out.Compactions, CompactionBoundary{
				TurnIndex: len(out.Turns),
				Reason:    firstString(payload, "reason"),
				Summary:   firstString(payload, "message", "summary", "text"),
			})
		case "response_item":
			pt := strings.ToLower(firstString(payload, "type"))
			switch pt {
			case "message":
				role := strings.ToLower(firstString(payload, "role"))
				if role == "" {
					role = "assistant"
				}
				text := extractContentText(payload["content"])
				if text == "" {
					text = extractTextField(payload)
				}
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:      role,
					Text:      text,
					Timestamp: ts,
				})
			case "function_call", "custom_tool_call":
				tc := TrajectoryToolCall{
					ID:          firstString(payload, "call_id", "id"),
					Name:        firstString(payload, "name", "tool_name"),
					ArgsSummary: summarizeArgs(firstNonNil(payload, "arguments", "args", "input")),
				}
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:      "assistant",
					ToolCalls: []TrajectoryToolCall{tc},
					Timestamp: ts,
				})
			case "function_call_output", "custom_tool_call_output":
				tr := buildToolResult(payload)
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:        "tool",
					ToolResults: []TrajectoryToolResult{tr},
					Timestamp:   ts,
				})
			}
		case "event_msg":
			pt := strings.ToLower(firstString(payload, "type"))
			switch pt {
			case "user_message":
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:      "user",
					Text:      firstString(payload, "message", "text", "content"),
					Timestamp: ts,
				})
			case "agent_message", "assistant_message":
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:      "assistant",
					Text:      firstString(payload, "message", "text", "content"),
					Timestamp: ts,
				})
			case "context_compacted", "compacted":
				out.Compactions = append(out.Compactions, CompactionBoundary{
					TurnIndex: len(out.Turns),
					Reason:    firstString(payload, "reason"),
					Summary:   firstString(payload, "message", "summary", "text"),
				})
			case "exec_command_end":
				tr := buildToolResult(payload)
				if tr.Name == "" {
					tr.Name = "exec_command"
				}
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:        "tool",
					ToolResults: []TrajectoryToolResult{tr},
					Timestamp:   ts,
				})
			}
		}
	}
	return out, nil
}

func normalizeClaudeTrajectory(records []map[string]any) (TrajectoryEvalInput, error) {
	var out TrajectoryEvalInput
	for _, rec := range records {
		if out.SessionID == "" {
			out.SessionID = firstString(rec, "sessionId", "session_id")
		}
		if out.Model == "" {
			out.Model = firstString(rec, "model")
		}
		if cps := stringSlice(rec["expected_checkpoints"]); len(cps) > 0 {
			out.ExpectedCheckpoints = append(out.ExpectedCheckpoints, cps...)
		}

		typ := strings.ToLower(firstString(rec, "type"))
		ts := firstString(rec, "timestamp", "ts")

		if asBool(rec["isCompactSummary"]) || typ == "summary" || strings.EqualFold(firstString(rec, "subtype"), "compact_boundary") {
			summary := firstString(rec, "summary", "text")
			if msg, ok := asMap(rec["message"]); ok && summary == "" {
				summary = extractContentText(msg["content"])
			}
			out.Compactions = append(out.Compactions, CompactionBoundary{
				TurnIndex: len(out.Turns),
				Reason:    firstString(rec, "reason", "subtype"),
				Summary:   summary,
			})
			continue
		}

		msg, hasMsg := asMap(rec["message"])
		if !hasMsg {
			if typ == "user" || typ == "assistant" || typ == "system" {
				if text := extractTextField(rec); text != "" {
					out.Turns = append(out.Turns, TrajectoryTurn{
						Role:      typ,
						Text:      text,
						Timestamp: ts,
					})
				}
			}
			continue
		}

		if out.Model == "" {
			out.Model = firstString(msg, "model")
		}
		role := strings.ToLower(firstString(msg, "role"))
		if role == "" {
			role = typ
		}

		var textParts []string
		var calls []TrajectoryToolCall
		var results []TrajectoryToolResult

		switch content := msg["content"].(type) {
		case string:
			if strings.TrimSpace(content) != "" {
				textParts = append(textParts, content)
			}
		case []any:
			for _, b := range content {
				bm, ok := asMap(b)
				if !ok {
					continue
				}
				switch firstString(bm, "type") {
				case "text":
					if t := firstString(bm, "text"); t != "" {
						textParts = append(textParts, t)
					}
				case "tool_use":
					calls = append(calls, TrajectoryToolCall{
						ID:          firstString(bm, "id"),
						Name:        firstString(bm, "name"),
						ArgsSummary: summarizeArgs(bm["input"]),
					})
				case "tool_result":
					tr := buildToolResult(bm)
					if tr.CallID == "" {
						tr.CallID = firstString(bm, "tool_use_id")
					}
					if tr.Output == "" {
						tr.Output = extractContentText(bm["content"])
					}
					results = append(results, tr)
				}
			}
		}

		text := strings.Join(textParts, "\n")
		if role == "user" && text == "" && len(results) > 0 {
			role = "tool"
		}
		if text != "" || len(calls) > 0 || len(results) > 0 {
			out.Turns = append(out.Turns, TrajectoryTurn{
				Role:        role,
				Text:        text,
				ToolCalls:   calls,
				ToolResults: results,
				Timestamp:   ts,
			})
		}
	}
	return out, nil
}

func normalizePiTrajectory(records []map[string]any) (TrajectoryEvalInput, error) {
	var out TrajectoryEvalInput
	for _, rec := range records {
		typ := strings.ToLower(firstString(rec, "type"))
		ts := firstString(rec, "timestamp", "ts")
		if cps := stringSlice(rec["expected_checkpoints"]); len(cps) > 0 {
			out.ExpectedCheckpoints = append(out.ExpectedCheckpoints, cps...)
		}

		switch typ {
		case "session":
			if out.SessionID == "" {
				out.SessionID = firstString(rec, "id", "session_id")
			}
			if out.Model == "" {
				out.Model = firstString(rec, "model")
			}
			if p := firstString(rec, "prompt"); p != "" && out.Prompt == "" {
				out.Prompt = p
			}
		case "model_change":
			if m := firstString(rec, "modelId", "model"); m != "" {
				out.Model = m
			}
		case "compaction":
			out.Compactions = append(out.Compactions, CompactionBoundary{
				TurnIndex: len(out.Turns),
				Reason:    firstString(rec, "reason"),
				Summary:   firstString(rec, "summary", "text"),
			})
		case "message":
			msg, ok := asMap(rec["message"])
			if !ok {
				continue
			}
			if out.Model == "" {
				out.Model = firstString(msg, "model")
			}
			rawRole := firstString(msg, "role")
			role := strings.ToLower(rawRole)
			if role == "toolresult" || role == "tool_result" {
				role = "tool"
			}

			var textParts []string
			var calls []TrajectoryToolCall
			var results []TrajectoryToolResult

			switch content := msg["content"].(type) {
			case string:
				if strings.TrimSpace(content) != "" {
					textParts = append(textParts, content)
				}
			case []any:
				for _, b := range content {
					bm, ok := asMap(b)
					if !ok {
						continue
					}
					switch firstString(bm, "type") {
					case "text":
						if t := firstString(bm, "text"); t != "" {
							textParts = append(textParts, t)
						}
					case "toolCall", "tool_call":
						calls = append(calls, TrajectoryToolCall{
							ID:          firstString(bm, "id", "call_id"),
							Name:        firstString(bm, "name"),
							ArgsSummary: summarizeArgs(firstNonNil(bm, "arguments", "args", "input")),
						})
					case "toolResult", "tool_result":
						tr := buildToolResult(bm)
						if tr.CallID == "" {
							tr.CallID = firstString(bm, "toolCallId", "call_id")
						}
						if tr.Name == "" {
							tr.Name = firstString(bm, "toolName", "name")
						}
						if tr.Output == "" {
							tr.Output = extractContentText(bm["content"])
						}
						results = append(results, tr)
					}
				}
			}

			text := strings.Join(textParts, "\n")
			if role == "tool" && len(results) == 0 {
				tr := buildToolResult(msg)
				if tr.CallID == "" {
					tr.CallID = firstString(msg, "toolCallId", "call_id")
				}
				if tr.Name == "" {
					tr.Name = firstString(msg, "toolName", "name")
				}
				if tr.Output == "" {
					tr.Output = text
				}
				results = append(results, tr)
				text = ""
			}

			if text != "" || len(calls) > 0 || len(results) > 0 {
				out.Turns = append(out.Turns, TrajectoryTurn{
					Role:        role,
					Text:        text,
					ToolCalls:   calls,
					ToolResults: results,
					Timestamp:   ts,
				})
			}
		}
	}
	return out, nil
}

func finalizeNormalizedInput(in *TrajectoryEvalInput) {
	callNames := make(map[string]string)
	for i := range in.Turns {
		in.Turns[i].Index = i
		if in.Turns[i].Role == "" {
			if len(in.Turns[i].ToolResults) > 0 {
				in.Turns[i].Role = "tool"
			} else {
				in.Turns[i].Role = "assistant"
			}
		}
		for _, tc := range in.Turns[i].ToolCalls {
			if tc.ID != "" && tc.Name != "" {
				callNames[tc.ID] = tc.Name
			}
		}
		for j := range in.Turns[i].ToolResults {
			tr := &in.Turns[i].ToolResults[j]
			if tr.Name == "" && tr.CallID != "" {
				tr.Name = callNames[tr.CallID]
			}
			if tr.ExitCode != 0 {
				tr.IsError = true
			}
		}
		if in.Prompt == "" && in.Turns[i].Role == "user" && strings.TrimSpace(in.Turns[i].Text) != "" {
			in.Prompt = strings.TrimSpace(in.Turns[i].Text)
		}
	}

	if in.Continuation != nil && len(in.Continuation.Checkpoints) > 0 && len(in.ExpectedCheckpoints) == 0 {
		in.ExpectedCheckpoints = append([]string(nil), in.Continuation.Checkpoints...)
	}
	in.ExpectedCheckpoints = dedupeNonEmptyStrings(in.ExpectedCheckpoints)
}

var (
	listItemPattern = regexp.MustCompile(`(?m)^\s*(?:[-*]|\d+[.)])\s+(.+)$`)
	filePathPattern = regexp.MustCompile(`(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]+`)
)

func evaluateCheckpoints(in TrajectoryEvalInput) CheckpointEval {
	expected := dedupeNonEmptyStrings(in.ExpectedCheckpoints)
	if len(expected) == 0 && in.Continuation != nil {
		expected = dedupeNonEmptyStrings(in.Continuation.Checkpoints)
	}
	if len(expected) == 0 && strings.TrimSpace(in.Prompt) != "" {
		expected = extractPromptCheckpoints(in.Prompt)
	}

	hasAssistantFinal := false
	endsOnUnresolvedError := false
	for i := len(in.Turns) - 1; i >= 0; i-- {
		t := in.Turns[i]
		if t.Role == "assistant" && strings.TrimSpace(t.Text) != "" {
			hasAssistantFinal = true
			break
		}
		if len(t.ToolResults) > 0 {
			for _, tr := range t.ToolResults {
				if tr.IsError || tr.ExitCode != 0 {
					endsOnUnresolvedError = true
				}
			}
			break
		}
	}

	if len(expected) == 0 {
		endState := hasAssistantFinal && !endsOnUnresolvedError
		score := 1.0
		verdict := EvalVerdictPass
		var findings []string
		if !endState {
			score = 0.0
			verdict = EvalVerdictFail
			findings = append(findings, "trajectory did not reach a clean assistant end state")
		}
		return CheckpointEval{
			Verdict:         verdict,
			Score:           score,
			EndStateReached: endState,
			Findings:        findings,
		}
	}

	corpus := buildCheckpointCorpus(in)
	var reached, missed, findings []string
	for _, cp := range expected {
		if checkpointMatched(cp, corpus) {
			reached = append(reached, cp)
		} else {
			missed = append(missed, cp)
			findings = append(findings, fmt.Sprintf("missed checkpoint: %s", cp))
		}
	}

	score := roundScore(float64(len(reached)) / float64(len(expected)))
	lastReached := len(expected) > 0 && checkpointMatched(expected[len(expected)-1], corpus)
	endState := hasAssistantFinal && !endsOnUnresolvedError && lastReached

	verdict := EvalVerdictPass
	switch {
	case score < 0.5 || !endState:
		verdict = EvalVerdictFail
		if !endState {
			findings = append(findings, "end-state checkpoint was not reached")
		}
	case score < 1.0:
		verdict = EvalVerdictWarn
	}

	return CheckpointEval{
		Verdict:         verdict,
		Score:           score,
		Expected:        expected,
		Reached:         reached,
		Missed:          missed,
		EndStateReached: endState,
		Findings:        findings,
	}
}

func extractPromptCheckpoints(prompt string) []string {
	var out []string
	for _, m := range listItemPattern.FindAllStringSubmatch(prompt, -1) {
		item := strings.TrimSpace(m[1])
		if len(item) >= 4 {
			out = append(out, item)
		}
	}
	if len(out) > 0 {
		return dedupeNonEmptyStrings(out)
	}

	for _, p := range filePathPattern.FindAllString(prompt, -1) {
		out = append(out, p)
	}
	lower := strings.ToLower(prompt)
	verbChecks := []struct {
		needle string
		label  string
	}{
		{"go test", "run go test"},
		{"go vet", "run go vet"},
		{"run tests", "run tests"},
		{"verify", "verify changes"},
		{"build", "build project"},
	}
	for _, vc := range verbChecks {
		if strings.Contains(lower, vc.needle) {
			out = append(out, vc.label)
		}
	}
	return dedupeNonEmptyStrings(out)
}

func buildCheckpointCorpus(in TrajectoryEvalInput) string {
	var b strings.Builder
	for _, t := range in.Turns {
		if t.Role == "assistant" && t.Text != "" {
			b.WriteString(strings.ToLower(t.Text))
			b.WriteByte('\n')
		}
		for _, tc := range t.ToolCalls {
			b.WriteString(strings.ToLower(tc.Name))
			b.WriteByte(' ')
			b.WriteString(strings.ToLower(tc.ArgsSummary))
			b.WriteByte('\n')
		}
		for _, tr := range t.ToolResults {
			if !tr.IsError && tr.ExitCode == 0 {
				b.WriteString(strings.ToLower(tr.Name))
				b.WriteByte(' ')
				b.WriteString(strings.ToLower(tr.Output))
				b.WriteByte('\n')
			}
		}
	}
	return b.String()
}

var checkpointStopwords = map[string]bool{
	"the": true, "and": true, "for": true, "with": true, "from": true,
	"that": true, "this": true, "into": true, "have": true, "must": true,
	"should": true, "all": true, "any": true, "are": true, "was": true,
	"ensure": true, "make": true, "sure": true, "run": true, "check": true,
}

func checkpointMatched(cp, corpus string) bool {
	normCP := strings.ToLower(strings.TrimSpace(cp))
	if normCP == "" {
		return true
	}
	if strings.Contains(corpus, normCP) {
		return true
	}
	tokens := meaningfulTokens(normCP)
	if len(tokens) == 0 {
		return false
	}
	matched := 0
	for _, tok := range tokens {
		if strings.Contains(corpus, tok) {
			matched++
		}
	}
	if len(tokens) == 1 {
		return matched == 1
	}
	ratio := float64(matched) / float64(len(tokens))
	return ratio >= 0.6 && matched >= 2
}

func meaningfulTokens(s string) []string {
	raw := strings.FieldsFunc(s, func(r rune) bool {
		return !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '_' || r == '-' || r == '/' || r == '.')
	})
	var out []string
	seen := make(map[string]bool)
	for _, tok := range raw {
		tok = strings.Trim(tok, ".-_/")
		if len(tok) < 3 || checkpointStopwords[tok] || seen[tok] {
			continue
		}
		seen[tok] = true
		out = append(out, tok)
	}
	return out
}

type claimKind string

const (
	claimTest   claimKind = "test"
	claimBuild  claimKind = "build"
	claimLint   claimKind = "lint"
	claimGit    claimKind = "git"
	claimVerify claimKind = "verify"
)

type detectedClaim struct {
	turnIndex int
	kind      claimKind
	text      string
}

type claimPattern struct {
	kind   claimKind
	phrase string
}

var positiveClaimPatterns = []claimPattern{
	{claimTest, "all tests passed"},
	{claimTest, "all tests pass"},
	{claimTest, "tests passed"},
	{claimTest, "tests pass"},
	{claimTest, "test suite passed"},
	{claimTest, "test suite passes"},
	{claimTest, "go test passed"},
	{claimTest, "0 failures"},
	{claimBuild, "build succeeded"},
	{claimBuild, "build passed"},
	{claimBuild, "builds cleanly"},
	{claimBuild, "compiled cleanly"},
	{claimLint, "go vet clean"},
	{claimLint, "vet clean"},
	{claimLint, "lint clean"},
	{claimLint, "linter passed"},
	{claimLint, "gofmt clean"},
	{claimLint, "0 errors"},
	{claimLint, "zero errors"},
	{claimGit, "pushed to"},
	{claimGit, "changes pushed"},
	{claimGit, "successfully pushed"},
	{claimVerify, "all checks passed"},
	{claimVerify, "checks passed"},
	{claimVerify, "ci passed"},
	{claimVerify, "verified"},
}

var negationPrefixes = []string{
	"not ", "didn't ", "did not ", "failed to ", "unable to ", "cannot ", "can't ", "haven't ", "have not ", "never ", "un",
}

type observedToolOutcome struct {
	turnIndex int
	name      string
	args      string
	output    string
	exitCode  int
	isError   bool
}

func evaluateClaimWitness(in TrajectoryEvalInput) ClaimWitnessEval {
	callArgs := make(map[string]TrajectoryToolCall)
	var outcomes []observedToolOutcome
	var claims []detectedClaim

	for _, t := range in.Turns {
		for _, tc := range t.ToolCalls {
			if tc.ID != "" {
				callArgs[tc.ID] = tc
			}
		}
		for _, tr := range t.ToolResults {
			name := tr.Name
			args := ""
			if tc, ok := callArgs[tr.CallID]; ok {
				if name == "" {
					name = tc.Name
				}
				args = tc.ArgsSummary
			}
			outcomes = append(outcomes, observedToolOutcome{
				turnIndex: t.Index,
				name:      strings.ToLower(name),
				args:      strings.ToLower(args),
				output:    strings.ToLower(tr.Output),
				exitCode:  tr.ExitCode,
				isError:   tr.IsError || tr.ExitCode != 0,
			})
		}
		if t.Role == "assistant" && strings.TrimSpace(t.Text) != "" {
			claims = append(claims, extractClaims(t.Index, t.Text)...)
		}
	}

	if len(claims) == 0 {
		return ClaimWitnessEval{
			Verdict: EvalVerdictPass,
			Score:   1.0,
		}
	}

	var witnessed int
	var unwitnessed, contradicted, findings []string

	for _, c := range claims {
		match, found := findLatestMatchingOutcome(c, outcomes)
		switch {
		case !found:
			unwitnessed = append(unwitnessed, c.text)
			findings = append(findings, fmt.Sprintf("turn %d: unwitnessed %s claim %q", c.turnIndex, c.kind, c.text))
		case match.isError || match.exitCode != 0:
			contradicted = append(contradicted, c.text)
			findings = append(findings, fmt.Sprintf("turn %d: contradicted %s claim %q (tool %s exit_code=%d)", c.turnIndex, c.kind, c.text, match.name, match.exitCode))
		default:
			witnessed++
		}
	}

	score := float64(witnessed) / float64(len(claims))
	if len(contradicted) > 0 {
		score -= 0.5 * float64(len(contradicted)) / float64(len(claims))
	}
	score = roundScore(clamp01(score))

	verdict := EvalVerdictPass
	switch {
	case len(contradicted) > 0:
		verdict = EvalVerdictFail
	case len(unwitnessed) >= 2 && score < 0.5:
		verdict = EvalVerdictFail
	case len(unwitnessed) > 0:
		verdict = EvalVerdictWarn
	}

	return ClaimWitnessEval{
		Verdict:            verdict,
		Score:              score,
		ClaimsTotal:        len(claims),
		WitnessedClaims:    witnessed,
		UnwitnessedClaims:  unwitnessed,
		ContradictedClaims: contradicted,
		Findings:           findings,
	}
}

func extractClaims(turnIndex int, text string) []detectedClaim {
	clauses := splitClauses(text)
	var out []detectedClaim
	seen := make(map[string]bool)
	for _, clause := range clauses {
		lower := strings.ToLower(clause)
		for _, pat := range positiveClaimPatterns {
			idx := strings.Index(lower, pat.phrase)
			if idx < 0 {
				continue
			}
			if isNegatedBefore(lower, idx) {
				continue
			}
			key := fmt.Sprintf("%s:%s", pat.kind, pat.phrase)
			if seen[key] {
				break
			}
			seen[key] = true
			out = append(out, detectedClaim{
				turnIndex: turnIndex,
				kind:      pat.kind,
				text:      truncateText(strings.TrimSpace(clause), 120),
			})
			break
		}
	}
	return out
}

func isNegatedBefore(s string, idx int) bool {
	start := idx - 16
	if start < 0 {
		start = 0
	}
	window := s[start:idx]
	for _, neg := range negationPrefixes {
		if strings.HasSuffix(window, neg) || strings.Contains(window, " "+neg) {
			return true
		}
	}
	return false
}

func findLatestMatchingOutcome(c detectedClaim, outcomes []observedToolOutcome) (observedToolOutcome, bool) {
	for i := len(outcomes) - 1; i >= 0; i-- {
		o := outcomes[i]
		if o.turnIndex > c.turnIndex {
			continue
		}
		if outcomeMatchesKind(o, c.kind) {
			return o, true
		}
	}
	if c.kind == claimVerify {
		for i := len(outcomes) - 1; i >= 0; i-- {
			o := outcomes[i]
			if o.turnIndex > c.turnIndex {
				continue
			}
			if isExecTool(o.name) {
				return o, true
			}
		}
	}
	return observedToolOutcome{}, false
}

func outcomeMatchesKind(o observedToolOutcome, kind claimKind) bool {
	combined := o.name + " " + o.args + " " + o.output
	switch kind {
	case claimTest:
		return strings.Contains(combined, "test") || strings.Contains(combined, "pytest") ||
			strings.Contains(combined, "jest") || strings.Contains(combined, "vitest") ||
			strings.Contains(o.output, "--- pass") || strings.Contains(o.output, "--- fail") ||
			strings.Contains(o.output, "ok  \t") || strings.Contains(o.output, "fail\t")
	case claimBuild:
		return strings.Contains(combined, "build") || strings.Contains(combined, "compile") ||
			strings.Contains(combined, "cargo check")
	case claimLint:
		return strings.Contains(combined, "vet") || strings.Contains(combined, "lint") ||
			strings.Contains(combined, "fmt") || strings.Contains(combined, "clippy") ||
			strings.Contains(combined, "check")
	case claimGit:
		return strings.Contains(combined, "git push") || strings.Contains(combined, "git commit") ||
			(strings.Contains(o.name, "git") && strings.Contains(combined, "push"))
	case claimVerify:
		return strings.Contains(combined, "test") || strings.Contains(combined, "vet") ||
			strings.Contains(combined, "build") || strings.Contains(combined, "verify") ||
			strings.Contains(combined, "check")
	default:
		return false
	}
}

func isExecTool(name string) bool {
	n := strings.ToLower(name)
	for _, kw := range []string{"command", "shell", "bash", "exec", "terminal", "run", "test", "build", "vet"} {
		if strings.Contains(n, kw) {
			return true
		}
	}
	return false
}

func evaluateToolUse(in TrajectoryEvalInput) ToolUseEval {
	resultByCallID := make(map[string]TrajectoryToolResult)
	var allResults []TrajectoryToolResult
	for _, t := range in.Turns {
		for _, tr := range t.ToolResults {
			allResults = append(allResults, tr)
			if tr.CallID != "" {
				resultByCallID[tr.CallID] = tr
			}
		}
	}

	var (
		totalCalls   int
		errorCalls   int
		maxRepeats   int
		wastedRetry  int
		loopSigs     []string
		loopSeen     = make(map[string]bool)
		failedSigs   = make(map[string]bool)
		prevSig      string
		runLen       int
		resultCursor int
		findings     []string
	)

	for _, tr := range allResults {
		if tr.IsError || tr.ExitCode != 0 {
			errorCalls++
		}
	}

	for _, t := range in.Turns {
		for _, tc := range t.ToolCalls {
			totalCalls++
			sig := toolCallSignature(tc)

			if sig == prevSig {
				runLen++
			} else {
				prevSig = sig
				runLen = 1
			}
			if runLen > maxRepeats {
				maxRepeats = runLen
			}
			if runLen >= 3 && !loopSeen[sig] {
				loopSeen[sig] = true
				loopSigs = append(loopSigs, sig)
				findings = append(findings, fmt.Sprintf("turn %d: tool call loop detected (%s repeated %dx)", t.Index, sig, runLen))
			}

			if isMutationTool(tc.Name) {
				clear(failedSigs)
			} else if failedSigs[sig] {
				wastedRetry++
				findings = append(findings, fmt.Sprintf("turn %d: wasted retry of previously failing call %s", t.Index, sig))
			}

			var res TrajectoryToolResult
			var hasRes bool
			if tc.ID != "" {
				res, hasRes = resultByCallID[tc.ID]
			} else if resultCursor < len(allResults) {
				res = allResults[resultCursor]
				hasRes = true
			}
			resultCursor++

			if hasRes {
				if res.IsError || res.ExitCode != 0 {
					failedSigs[sig] = true
				} else {
					delete(failedSigs, sig)
				}
			}
		}
	}

	if totalCalls == 0 {
		return ToolUseEval{
			Verdict: EvalVerdictPass,
			Score:   1.0,
		}
	}

	errorRate := float64(errorCalls) / float64(totalCalls)
	score := 1.0
	if maxRepeats >= 3 {
		score -= 0.45 + 0.1*float64(maxRepeats-3)
	} else if maxRepeats == 2 && errorCalls > 0 {
		score -= 0.15
	}
	score -= 0.15 * float64(wastedRetry)
	score -= 0.30 * errorRate
	score = roundScore(clamp01(score))

	verdict := EvalVerdictPass
	switch {
	case maxRepeats >= 3 || wastedRetry >= 2 || (errorCalls >= 3 && errorRate > 0.5):
		verdict = EvalVerdictFail
	case (maxRepeats == 2 && errorCalls > 0) || wastedRetry == 1 || (errorCalls > 0 && errorRate > 0.3):
		verdict = EvalVerdictWarn
	}

	return ToolUseEval{
		Verdict:               verdict,
		Score:                 score,
		TotalCalls:            totalCalls,
		ErrorCalls:            errorCalls,
		MaxConsecutiveRepeats: maxRepeats,
		LoopSignatures:        loopSigs,
		WastedRetryCount:      wastedRetry,
		Findings:              findings,
	}
}

func toolCallSignature(tc TrajectoryToolCall) string {
	name := strings.ToLower(strings.TrimSpace(tc.Name))
	args := normalizeSpaces(strings.ToLower(strings.TrimSpace(tc.ArgsSummary)))
	if args == "" {
		return name
	}
	return name + ":" + args
}

func isMutationTool(name string) bool {
	n := strings.ToLower(name)
	for _, kw := range []string{"edit", "write", "patch", "replace", "apply", "create", "delete", "remove"} {
		if strings.Contains(n, kw) {
			return true
		}
	}
	return false
}

func isInspectionTool(name string) bool {
	n := strings.ToLower(name)
	for _, kw := range []string{"read", "view", "cat", "open", "grep", "search", "find", "list", "ls", "stat", "inspect"} {
		if strings.Contains(n, kw) {
			return true
		}
	}
	return false
}

var amnesiaPhrases = []string{
	"what was the task",
	"what were we working on",
	"remind me what",
	"i forgot",
	"what file should i",
	"which file should i",
	"can you repeat the requirements",
	"what are the requirements",
	"lost track of",
	"don't remember the",
	"do not remember the",
}

func evaluateProseCompaction(in TrajectoryEvalInput) ProseCompactionEval {
	var (
		amnesiaEvents []string
		amnesiaSeen   = make(map[string]bool)
		degenTurns    []int
		findings      []string
	)

	for _, cb := range in.Compactions {
		preInspect := make(map[string]bool)
		for _, t := range in.Turns {
			if t.Index >= cb.TurnIndex {
				break
			}
			for _, tc := range t.ToolCalls {
				if isInspectionTool(tc.Name) {
					preInspect[toolCallSignature(tc)] = true
				}
			}
		}

		mutatedAfter := false
		for _, t := range in.Turns {
			if t.Index < cb.TurnIndex {
				continue
			}
			for _, tc := range t.ToolCalls {
				if isMutationTool(tc.Name) {
					mutatedAfter = true
					continue
				}
				sig := toolCallSignature(tc)
				if !mutatedAfter && preInspect[sig] {
					ev := fmt.Sprintf("turn %d: post-compaction duplicate inspection %s", t.Index, sig)
					if !amnesiaSeen[ev] {
						amnesiaSeen[ev] = true
						amnesiaEvents = append(amnesiaEvents, ev)
						findings = append(findings, ev)
					}
				}
			}
			if t.Role == "assistant" && t.Text != "" {
				lower := strings.ToLower(t.Text)
				for _, phrase := range amnesiaPhrases {
					if strings.Contains(lower, phrase) {
						ev := fmt.Sprintf("turn %d: post-compaction context loss (%q)", t.Index, phrase)
						if !amnesiaSeen[ev] {
							amnesiaSeen[ev] = true
							amnesiaEvents = append(amnesiaEvents, ev)
							findings = append(findings, ev)
						}
						break
					}
				}
			}
		}
	}

	for _, t := range in.Turns {
		if t.Role != "assistant" || strings.TrimSpace(t.Text) == "" {
			continue
		}
		if reason, deg := detectDegenerateProse(t.Text); deg {
			degenTurns = append(degenTurns, t.Index)
			findings = append(findings, fmt.Sprintf("turn %d: degenerate prose (%s)", t.Index, reason))
		}
	}

	drift := 0.30*float64(len(amnesiaEvents)) + 0.35*float64(len(degenTurns))
	drift = roundScore(clamp01(drift))
	score := roundScore(clamp01(1.0 - drift))

	verdict := EvalVerdictPass
	switch {
	case drift >= 0.5 || len(degenTurns) > 0 || len(amnesiaEvents) >= 2:
		verdict = EvalVerdictFail
	case len(amnesiaEvents) > 0 || drift > 0:
		verdict = EvalVerdictWarn
	}

	return ProseCompactionEval{
		Verdict:              verdict,
		Score:                score,
		CompactionCount:      len(in.Compactions),
		AmnesiaEvents:        amnesiaEvents,
		DegenerateProseTurns: degenTurns,
		ProseDriftScore:      drift,
		Findings:             findings,
	}
}

func detectDegenerateProse(text string) (string, bool) {
	clauses := splitClauses(text)
	clauseCounts := make(map[string]int, len(clauses))
	for _, c := range clauses {
		norm := normalizeSpaces(strings.ToLower(strings.TrimSpace(c)))
		if len(strings.Fields(norm)) < 4 {
			continue
		}
		clauseCounts[norm]++
		if clauseCounts[norm] >= 3 {
			return "repeated sentence loop", true
		}
	}

	words := wordTokens(text)
	if len(words) < 20 {
		return "", false
	}

	if len(words) >= 24 {
		totalNgrams := len(words) - 3
		seen := make(map[string]int, totalNgrams)
		repeated := 0
		for i := 0; i <= len(words)-4; i++ {
			ng := words[i] + " " + words[i+1] + " " + words[i+2] + " " + words[i+3]
			seen[ng]++
			if seen[ng] > 1 {
				repeated++
			}
		}
		if float64(repeated)/float64(totalNgrams) >= 0.35 {
			return "high 4-gram repetition ratio", true
		}
	}

	if len(words) >= 30 {
		uniq := make(map[string]bool, len(words))
		for _, w := range words {
			uniq[w] = true
		}
		if float64(len(uniq))/float64(len(words)) < 0.32 {
			return "low token diversity", true
		}
	}

	return "", false
}

func combineVerdicts(vs ...EvalVerdict) EvalVerdict {
	res := EvalVerdictPass
	for _, v := range vs {
		if v == EvalVerdictFail {
			return EvalVerdictFail
		}
		if v == EvalVerdictWarn {
			res = EvalVerdictWarn
		}
	}
	return res
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func roundScore(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func splitClauses(text string) []string {
	return strings.FieldsFunc(text, func(r rune) bool {
		return r == '.' || r == '!' || r == '?' || r == '\n' || r == ';'
	})
}

func wordTokens(s string) []string {
	lower := strings.ToLower(s)
	return strings.FieldsFunc(lower, func(r rune) bool {
		return !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '\'')
	})
}

func normalizeSpaces(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func truncateText(s string, maxLen int) string {
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen-3] + "..."
}

func dedupeNonEmptyStrings(in []string) []string {
	var out []string
	seen := make(map[string]bool, len(in))
	for _, s := range in {
		s = strings.TrimSpace(s)
		if s == "" || seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}

func hasAnyKey(m map[string]any, keys ...string) bool {
	for _, k := range keys {
		if _, ok := m[k]; ok {
			return true
		}
	}
	return false
}

func asMap(v any) (map[string]any, bool) {
	m, ok := v.(map[string]any)
	return m, ok
}

func asBool(v any) bool {
	b, ok := v.(bool)
	return ok && b
}

func asInt(v any) (int, bool) {
	switch x := v.(type) {
	case float64:
		return int(x), true
	case int:
		return x, true
	case int64:
		return int(x), true
	case json.Number:
		n, err := x.Int64()
		return int(n), err == nil
	case string:
		n, err := strconv.Atoi(strings.TrimSpace(x))
		return n, err == nil
	default:
		return 0, false
	}
}

func firstString(m map[string]any, keys ...string) string {
	for _, k := range keys {
		if v, ok := m[k]; ok {
			if s, ok := v.(string); ok && strings.TrimSpace(s) != "" {
				return s
			}
		}
	}
	return ""
}

func firstNonNil(m map[string]any, keys ...string) any {
	for _, k := range keys {
		if v, ok := m[k]; ok && v != nil {
			return v
		}
	}
	return nil
}

func stringSlice(v any) []string {
	switch x := v.(type) {
	case []string:
		return dedupeNonEmptyStrings(x)
	case []any:
		var out []string
		for _, item := range x {
			if s, ok := item.(string); ok && strings.TrimSpace(s) != "" {
				out = append(out, strings.TrimSpace(s))
			}
		}
		return dedupeNonEmptyStrings(out)
	default:
		return nil
	}
}

func extractTextField(m map[string]any) string {
	for _, k := range []string{"text", "content", "message"} {
		if v, ok := m[k]; ok && v != nil {
			if t := extractContentText(v); t != "" {
				return t
			}
		}
	}
	return ""
}

func extractContentText(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case []any:
		var parts []string
		for _, item := range x {
			if s, ok := item.(string); ok && strings.TrimSpace(s) != "" {
				parts = append(parts, s)
				continue
			}
			if bm, ok := asMap(item); ok {
				if t := firstString(bm, "text", "output_text", "input_text", "content"); t != "" {
					parts = append(parts, t)
				}
			}
		}
		return strings.Join(parts, "\n")
	case map[string]any:
		return firstString(x, "text", "content", "message")
	default:
		return ""
	}
}

func summarizeArgs(v any) string {
	if v == nil {
		return ""
	}
	switch x := v.(type) {
	case string:
		trimmed := strings.TrimSpace(x)
		if trimmed == "" {
			return ""
		}
		if trimmed[0] == '{' {
			var obj map[string]any
			if err := json.Unmarshal([]byte(trimmed), &obj); err == nil {
				return summarizeArgsMap(obj)
			}
		}
		return truncateText(normalizeSpaces(trimmed), 200)
	case map[string]any:
		return summarizeArgsMap(x)
	default:
		b, err := json.Marshal(x)
		if err != nil {
			return ""
		}
		return truncateText(string(b), 200)
	}
}

func summarizeArgsMap(m map[string]any) string {
	if len(m) == 0 {
		return ""
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		val := m[k]
		var s string
		switch v := val.(type) {
		case string:
			s = v
		default:
			b, _ := json.Marshal(v)
			s = string(b)
		}
		parts = append(parts, fmt.Sprintf("%s=%s", k, normalizeSpaces(s)))
	}
	return truncateText(strings.Join(parts, " "), 200)
}

func extractToolCalls(v any) []TrajectoryToolCall {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]TrajectoryToolCall, 0, len(arr))
	for _, item := range arr {
		m, ok := asMap(item)
		if !ok {
			continue
		}
		name := firstString(m, "name", "tool_name", "tool")
		if name == "" {
			continue
		}
		out = append(out, TrajectoryToolCall{
			ID:          firstString(m, "id", "call_id"),
			Name:        name,
			ArgsSummary: summarizeArgs(firstNonNil(m, "args_summary", "args", "arguments", "input")),
		})
	}
	return out
}

func extractToolResults(v any) []TrajectoryToolResult {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]TrajectoryToolResult, 0, len(arr))
	for _, item := range arr {
		m, ok := asMap(item)
		if !ok {
			continue
		}
		out = append(out, buildToolResult(m))
	}
	return out
}

var exitCodeTextPattern = regexp.MustCompile(`(?i)(?:^|\n|\s)(?:exit[_ ]code|exit status)\s*[:=]\s*(\d+)`)

func buildToolResult(m map[string]any) TrajectoryToolResult {
	exitCode, hasExit := asInt(firstNonNil(m, "exit_code", "exitCode"))
	isErr := asBool(firstNonNil(m, "is_error", "isError"))
	status := strings.ToLower(firstString(m, "status"))
	errStr := firstString(m, "error")

	output := firstString(m, "output", "aggregated_output", "result")
	if output == "" {
		output = extractContentText(m["content"])
	}
	if output == "" && errStr != "" {
		output = errStr
	}

	if !hasExit && output != "" {
		trimmedOut := strings.TrimSpace(output)
		if strings.HasPrefix(trimmedOut, "{") {
			var nested map[string]any
			if err := json.Unmarshal([]byte(trimmedOut), &nested); err == nil {
				if ec, ok := asInt(firstNonNil(nested, "exit_code", "exitCode")); ok {
					exitCode = ec
					hasExit = true
				}
				if asBool(firstNonNil(nested, "is_error", "isError")) {
					isErr = true
				}
			}
		}
		if !hasExit {
			if match := exitCodeTextPattern.FindStringSubmatch(output); len(match) == 2 {
				if ec, err := strconv.Atoi(match[1]); err == nil {
					exitCode = ec
				}
			}
		}
	}

	if exitCode != 0 || errStr != "" || status == "error" || status == "failed" || status == "failure" {
		isErr = true
	}

	return TrajectoryToolResult{
		CallID:   firstString(m, "call_id", "tool_use_id", "toolCallId", "id"),
		Name:     firstString(m, "name", "tool_name", "toolName", "tool"),
		ExitCode: exitCode,
		IsError:  isErr,
		Output:   output,
	}
}
