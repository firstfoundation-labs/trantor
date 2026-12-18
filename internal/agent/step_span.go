package agent

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/abi"
	"firstfoundation.si/trantor/pkg/stepspan"
)

const stepSpanService = "trantor-agent"

type stepSpanState struct {
	emitter   *stepspan.Emitter
	traceID   string
	host      string
	pid       int
	runID     string
	sessionID string
	fallback  atomic.Uint64
}

func newStepSpanState(cfg runConfig) *stepSpanState {
	if cfg.stepSpanEmitter == nil {
		return nil
	}
	traceID, err := stepspan.NewTraceID()
	if err != nil || !stepspan.ValidTraceID(traceID) {
		traceID = "00000000000000000000000000000001"
	}
	host, _ := os.Hostname()
	sessionID := cfg.sessionCheckpointID
	if sessionID == "" {
		sessionID = cfg.trace
	}
	return &stepSpanState{
		emitter:   cfg.stepSpanEmitter,
		traceID:   traceID,
		host:      host,
		pid:       os.Getpid(),
		runID:     cfg.trace,
		sessionID: sessionID,
	}
}

func (s *stepSpanState) newSpanID() string {
	if s == nil {
		return ""
	}
	if id, err := stepspan.NewSpanID(); err == nil && stepspan.ValidSpanID(id) {
		return id
	}
	n := s.fallback.Add(1)
	return fmt.Sprintf("%016x", n)
}

func (s *stepSpanState) emit(span stepspan.Span) {
	if s == nil || s.emitter == nil {
		return
	}
	span.Schema = stepspan.Schema
	span.TraceID = s.traceID
	if !stepspan.ValidSpanID(span.SpanID) {
		span.SpanID = s.newSpanID()
	}
	span.Plane = stepspan.Agent
	span.Host = s.host
	span.PID = s.pid
	span.Service = stepSpanService
	if span.StartUnixNano < 0 {
		span.StartUnixNano = 0
	}
	if span.EndUnixNano < span.StartUnixNano {
		span.EndUnixNano = span.StartUnixNano
	}
	if span.IDs.RunID == "" {
		span.IDs.RunID = s.runID
	}
	if span.IDs.SessionID == "" {
		span.IDs.SessionID = s.sessionID
	}
	s.emitter.Emit(span)
}

func (s *stepSpanState) emitDuration(spanID, parentSpanID string, turn int, kind stepspan.Kind, name string, startNano, endNano int64, status stepspan.Status, callID string, attrs stepspan.Attrs) {
	if s == nil {
		return
	}
	if endNano < startNano {
		endNano = startNano
	}
	s.emit(stepspan.Span{
		SpanID:        spanID,
		ParentSpanID:  parentSpanID,
		Kind:          kind,
		Name:          name,
		StartUnixNano: startNano,
		EndUnixNano:   endNano,
		Status:        status,
		IDs: stepspan.IDs{
			Turn:   turn + 1,
			CallID: callID,
		},
		Attrs: attrs,
	})
}

func (s *stepSpanState) emitInstant(parentSpanID string, turn int, kind stepspan.Kind, name string, status stepspan.Status, callID string, attrs stepspan.Attrs) {
	if s == nil {
		return
	}
	now := time.Now().UnixNano()
	s.emitDuration(s.newSpanID(), parentSpanID, turn, kind, name, now, now, status, callID, attrs)
}

func stepSpanStatusFromErr(err error) stepspan.Status {
	if err == nil {
		return stepspan.OK
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return stepspan.Cancelled
	}
	return stepspan.Error
}

func stepSpanLLMAttrs(model string, comp *Completion) stepspan.Attrs {
	attrs := stepspan.Attrs{Model: model}
	if comp == nil {
		return attrs
	}
	tokens := comp.Usage.TotalTokens
	if tokens == 0 {
		tokens = comp.Usage.PromptTokens + comp.Usage.CompletionTokens
	}
	attrs.Tokens = tokens
	attrs.PrefillTokens = comp.Usage.UncachedPromptTokens()
	attrs.PrefixMatched = comp.Usage.CachedPromptTokens()
	return attrs
}

func stepSpanToolStatus(ev traceEvent, verdict *abi.Verdict, isErr bool, ctxErr error) stepspan.Status {
	switch ev.Verdict {
	case "DROPPED":
		return stepspan.Dropped
	case "DENY", "DENIED", "BARRED", "route-error":
		return stepspan.Refused
	}
	if verdict != nil && verdict.Kind == abi.VerdictDeny {
		return stepspan.Refused
	}
	if errors.Is(ctxErr, context.Canceled) || errors.Is(ctxErr, context.DeadlineExceeded) {
		return stepspan.Cancelled
	}
	if isErr {
		return stepspan.Error
	}
	return stepspan.OK
}
