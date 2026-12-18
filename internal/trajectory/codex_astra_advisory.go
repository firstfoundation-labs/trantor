package trajectory

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
)

const CodexAstraAdvisorySchema = "trantor-codex-astra-advisory/1"

type CodexAstraAdvisoryReport struct {
	Schema             string           `json:"schema"`
	SessionID          string           `json:"session_id,omitempty"`
	Model              string           `json:"model,omitempty"`
	BaselineEffort     string           `json:"baseline_effort,omitempty"`
	EffortDriftLatched bool             `json:"effort_drift_latched,omitempty"`
	AssistantTurns     int              `json:"assistant_turns"`
	MaxCompactionDepth int              `json:"max_compaction_depth"`
	OK                 bool             `json:"ok"`
	Triggered          bool             `json:"triggered"`
	TriggeredCount     int              `json:"triggered_count"`
	Alarms             []TelemetryAlarm `json:"alarms"`
	RecoveryHints      []string         `json:"recovery_hints,omitempty"`
	AdvisoryLine       string           `json:"advisory_line,omitempty"`
}

func firstNonEmptyString(values ...string) string {
	for _, v := range values {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	return ""
}

func ParseCodexRolloutForAstra(r io.Reader) (AstraProseSession, bool, error) {
	sess := AstraProseSession{
		Schema: AstraProseEvalSchema,
	}

	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 256*1024), 64*1024*1024)

	compactionDepth := 0
	currentEffort := ""
	effortDisabledLatched := false
	turnIndex := 0
	pendingReasoningTokens := 0
	pendingOutputTokens := 0

	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec struct {
			Type    string          `json:"type"`
			Payload json.RawMessage `json:"payload"`
		}
		if json.Unmarshal([]byte(line), &rec) != nil {
			continue
		}

		switch rec.Type {
		case "session_meta":
			var p struct {
				ID    string `json:"id"`
				AltID string `json:"session_id"`
			}
			if json.Unmarshal(rec.Payload, &p) == nil && sess.SessionID == "" {
				sess.SessionID = firstNonEmptyString(p.ID, p.AltID)
			}

		case "turn_context":
			var p struct {
				Model  string `json:"model"`
				Effort string `json:"effort"`
			}
			if json.Unmarshal(rec.Payload, &p) != nil {
				continue
			}
			if m := strings.TrimSpace(p.Model); m != "" {
				sess.Model = m
			}
			if eff := strings.ToLower(strings.TrimSpace(p.Effort)); eff != "" {
				if sess.BaselineEffort == "" {
					sess.BaselineEffort = eff
				}
				currentEffort = eff
			}

		case "compacted":
			compactionDepth++

		case "token_usage_record":
			var p struct {
				Model string `json:"model"`
				Usage struct {
					OutputTokens          int `json:"output_tokens"`
					ReasoningOutputTokens int `json:"reasoning_output_tokens"`
				} `json:"usage"`
			}
			if json.Unmarshal(rec.Payload, &p) != nil {
				continue
			}
			if m := strings.TrimSpace(p.Model); m != "" && sess.Model == "" {
				sess.Model = m
			}
			pendingOutputTokens += p.Usage.OutputTokens
			pendingReasoningTokens += p.Usage.ReasoningOutputTokens

		case "response_item":
			var p struct {
				Type      string          `json:"type"`
				Role      string          `json:"role"`
				Effort    string          `json:"effort"`
				Content   json.RawMessage `json:"content"`
				Reasoning struct {
					Effort string `json:"effort"`
				} `json:"reasoning"`
			}
			if json.Unmarshal(rec.Payload, &p) != nil {
				continue
			}
			switch p.Type {
			case "configuration_update":
				eff := strings.ToLower(strings.TrimSpace(firstNonEmptyString(p.Reasoning.Effort, p.Effort)))
				if eff == "disabled" || eff == "none" || eff == "off" || eff == "0" {
					effortDisabledLatched = true
				} else if eff != "" {
					effortDisabledLatched = false
					currentEffort = eff
				}

			case "message":
				role := strings.ToLower(strings.TrimSpace(p.Role))
				if role != "assistant" && role != "user" {
					continue
				}
				text := extractCodexAstraMessageText(p.Content)
				if strings.TrimSpace(text) == "" {
					continue
				}
				turnIndex++
				eff := currentEffort
				if effortDisabledLatched {
					eff = "disabled"
				}
				turn := AstraProseTurn{
					TurnIndex:       turnIndex,
					Role:            role,
					CompactionDepth: compactionDepth,
					Content:         text,
				}
				if role == "assistant" {
					turn.ReasoningEffort = eff
					turn.OutputTokens = pendingOutputTokens
					turn.ReasoningTokens = pendingReasoningTokens
					pendingOutputTokens = 0
					pendingReasoningTokens = 0
				}
				sess.Turns = append(sess.Turns, turn)
			}
		}
	}
	if err := sc.Err(); err != nil {
		return sess, effortDisabledLatched, err
	}
	return sess, effortDisabledLatched, nil
}

func extractCodexAstraMessageText(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return ""
	}
	var direct string
	if json.Unmarshal(raw, &direct) == nil {
		return direct
	}
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &blocks) == nil {
		var buf strings.Builder
		for _, b := range blocks {
			t := strings.TrimSpace(b.Text)
			if t == "" {
				continue
			}
			if buf.Len() > 0 {
				buf.WriteByte('\n')
			}
			buf.WriteString(t)
		}
		return buf.String()
	}
	return ""
}

func EvaluateCodexRolloutAstraAdvisory(r io.Reader, thresholds AstraProseAlarmThresholds) (CodexAstraAdvisoryReport, error) {
	sess, effortLatched, err := ParseCodexRolloutForAstra(r)
	if err != nil {
		return CodexAstraAdvisoryReport{Schema: CodexAstraAdvisorySchema}, err
	}
	alarmRep := EvaluateAstraProseAlarms(sess, thresholds)
	rep := CodexAstraAdvisoryReport{
		Schema:             CodexAstraAdvisorySchema,
		SessionID:          alarmRep.SessionID,
		Model:              alarmRep.Model,
		BaselineEffort:     alarmRep.BaselineEffort,
		EffortDriftLatched: effortLatched,
		AssistantTurns:     alarmRep.AssistantTurns,
		MaxCompactionDepth: alarmRep.MaxCompactionDepth,
		OK:                 alarmRep.OK,
		Triggered:          alarmRep.TriggeredCount > 0,
		TriggeredCount:     alarmRep.TriggeredCount,
		Alarms:             alarmRep.Alarms,
		RecoveryHints:      alarmRep.AdvisoryHints,
	}
	rep.AdvisoryLine = FormatCodexAstraAdvisoryHook(rep)
	return rep, nil
}

func EvaluateCodexRolloutFileAstraAdvisory(path string, thresholds AstraProseAlarmThresholds) (CodexAstraAdvisoryReport, error) {
	f, err := os.Open(path)
	if err != nil {
		return CodexAstraAdvisoryReport{Schema: CodexAstraAdvisorySchema}, err
	}
	defer f.Close()
	return EvaluateCodexRolloutAstraAdvisory(f, thresholds)
}

func FormatCodexAstraAdvisoryHook(rep CodexAstraAdvisoryReport) string {
	if !rep.Triggered || rep.TriggeredCount == 0 {
		return ""
	}
	summary := FormatTelemetryAdvisorySummary(rep.Alarms)
	if summary == "" {
		return ""
	}
	return fmt.Sprintf("[ASTRA-ADVISORY c=%d alarms=%d] %s", rep.MaxCompactionDepth, rep.TriggeredCount, summary)
}
