package agent

import (
	"bytes"
	"encoding/json"
	"io"
)

type TurnTelemetry struct {
	Turn             int    `json:"turn"`
	PromptTokens     int    `json:"prompt_tokens"`
	CachedTokens     int    `json:"cached_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	ReasoningTokens  int    `json:"reasoning_tokens"`
	ToolCalls        int    `json:"tool_calls"`
	ToolErrors       int    `json:"tool_errors"`
	StopSource       string `json:"stop_source"`
	CtxPeak          int    `json:"ctx_peak"`
}

type TurnTelemetrySink func(TurnTelemetry)

func WithTurnTelemetrySink(sink TurnTelemetrySink) RunOption {
	return func(c *runConfig) {
		c.turnTelemetrySink = sink
	}
}

func WithTurnTelemetryWriter(w io.Writer) RunOption {
	return func(c *runConfig) {
		c.turnTelemetryWriter = w
	}
}

func turnTelemetryFromUsage(turn int, u Usage, toolCalls, toolErrors, prevPeak int) (TurnTelemetry, int) {
	ctxPeak := prevPeak
	if turnCtx := u.ContextWindowTokens(); turnCtx > ctxPeak {
		ctxPeak = turnCtx
	}
	return TurnTelemetry{
		Turn:             turn,
		PromptTokens:     u.PromptTokens,
		CachedTokens:     u.CachedPromptTokens(),
		CompletionTokens: u.CompletionTokens,
		ReasoningTokens:  u.ReasoningTokens(),
		ToolCalls:        toolCalls,
		ToolErrors:       toolErrors,
		CtxPeak:          ctxPeak,
	}, ctxPeak
}

func RenderTurnTelemetryJSONL(entries []TurnTelemetry) []byte {
	if len(entries) == 0 {
		return nil
	}
	var buf bytes.Buffer
	for _, entry := range entries {
		if b, err := json.Marshal(entry); err == nil {
			buf.Write(b)
			buf.WriteByte('\n')
		}
	}
	return buf.Bytes()
}

func (r *armRunner) recordPendingTurnTelemetry(comp *Completion) {
	if r == nil || r.metrics == nil || comp == nil {
		return
	}
	entry, peak := turnTelemetryFromUsage(r.metrics.Turns, comp.Usage, 0, 0, r.metrics.CtxPeak)
	r.metrics.CtxPeak = peak
	r.pendingTurn = &entry
}

func (r *armRunner) flushPendingTurnTelemetry(runErr error) {
	if r == nil || r.metrics == nil || r.pendingTurn == nil {
		return
	}
	entry := *r.pendingTurn
	r.pendingTurn = nil
	entry.ToolCalls = r.metrics.ToolCalls - r.turnStartToolCalls
	entry.ToolErrors = r.metrics.ToolErrors - r.turnStartToolErrors
	entry.StopSource = StopSourceOf(*r.metrics, runErr)
	r.metrics.TurnTelemetry = append(r.metrics.TurnTelemetry, entry)
	if r.cfg != nil && r.cfg.turnTelemetrySink != nil {
		r.cfg.turnTelemetrySink(entry)
	}
	if r.cfg != nil && r.cfg.turnTelemetryWriter != nil {
		if b, err := json.Marshal(entry); err == nil {
			b = append(b, '\n')
			_, _ = r.cfg.turnTelemetryWriter.Write(b)
		}
	}
}
