package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/abi"
	"firstfoundation.si/trantor/internal/attemptbudget"
	"firstfoundation.si/trantor/internal/codetools"
	"firstfoundation.si/trantor/internal/kernel"
	"firstfoundation.si/trantor/internal/radixkv"
	"firstfoundation.si/trantor/internal/session"
	"firstfoundation.si/trantor/internal/sessionctl"
	"firstfoundation.si/trantor/internal/stopgate"
	"firstfoundation.si/trantor/internal/toolbound"
	"firstfoundation.si/trantor/pkg/harnesskit"
	"firstfoundation.si/trantor/pkg/stepspan"
)

func isEmitterRegistered(e abi.Emitter) bool {
	if e == nil {
		return false
	}
	for _, em := range abi.EmittersFor(abi.EvDecide) {
		if em == e {
			return true
		}
	}
	return false
}

func accumulateArmCompletionMetrics(metrics *ArmMetrics, comp *Completion) {
	if metrics == nil || comp == nil {
		return
	}
	metrics.PromptTokens += comp.Usage.PromptTokens
	metrics.UncachedPromptTokens += comp.Usage.UncachedPromptTokens()
	metrics.CompletionTokens += comp.Usage.CompletionTokens
	if cached := comp.Usage.CachedPromptTokens(); cached > 0 {
		metrics.CachedTokens += cached
	}
	if comp.NativeDecode == nil || comp.Timings == nil {
		return
	}
	t := comp.Timings
	validPrefill := t.PromptN >= 0 && t.CacheN >= 0 && t.PromptMS > 0 && !math.IsNaN(t.PromptMS) && !math.IsInf(t.PromptMS, 0)
	validDecode := t.PredictedN >= 0 && t.PredictedMS > 0 && !math.IsNaN(t.PredictedMS) && !math.IsInf(t.PredictedMS, 0)
	if !validPrefill && !validDecode {
		return
	}
	if metrics.NativeTimings == nil {
		metrics.NativeTimings = &Timings{}
	}
	if validPrefill {
		metrics.NativeTimings.PromptN += t.PromptN
		metrics.NativeTimings.PromptMS += t.PromptMS
		metrics.NativeTimings.CacheN += t.CacheN
	}
	if validDecode {
		metrics.NativeTimings.PredictedN += t.PredictedN
		metrics.NativeTimings.PredictedMS += t.PredictedMS
	}
}

// armRunner owns the mutable state shared by the phases of one arm's turn loop.
// Keeping it named avoids passing the same large parameter set through every phase
// while leaving runArm responsible only for arm-level setup and teardown.
type armRunner struct {
	cfg                     *runConfig
	metrics                 *ArmMetrics
	trantor                     bool
	kernel                  *kernel.Kernel
	speculation             *specState
	dualPhase               *dualPhaseState
	messages                []Message
	tools                   []ToolDef
	progressive             *ProgressiveToolSurface
	model                   string
	stream                  bool
	sink                    StreamSink
	complete                armCompleteFunc
	log                     *[]traceEvent
	stopTerminated          func() bool
	repeatedFailures        attemptbudget.RepeatedFailureTracker
	repeatedFailureTrips    int    // guard trips this run (finish protocol only)
	repeatedFailureNudge    string // directive queued for the next model request
	repeatedFailureTool     string // the tool whose identical failure earned the redirect
	consecutiveDenyAll      int
	consecutiveSameIssue    int
	lastDeniedTool          string
	lastDeniedReason        string
	lastRefusalReceipt      *stopgate.BoundaryRefusalReceipt
	consecutiveToolFeedback int
	witnessBlockCount       int
	denyAllPending          bool
	toolFeedbackPending     bool
	task                    string
	envelopeSink            func(harnesskit.Envelope)
	envelopeSeq             uint64
	envelopeMu              sync.Mutex
	streamingFSM            *StreamingToolFSM
	codeReads               *codeReadObservations
	// The recoverable-infrastructure-reprompt budget (infra_reprompt.go): a positive
	// repromptRemaining means a classified recoverable Complete failure may re-prompt
	// instead of hard-stopping. Zero is the historical behavior (the loop never reprompts).
	repromptRemaining int
	lastInfraClass    infraClass
	lastInfraReason   string
	// lastInfraWrapped is the terminal-wrapped form of the last recoverable failure. It is
	// what run returns once the budget is spent (or disabled), so the caller's existing %w
	// context is preserved on the exhausted path exactly as it was on the historical
	// hard-stop path.
	lastInfraWrapped error
	// truncationRetries counts corrective turns spent on the current run of cut-off tool
	// calls (reset by a parsed one). A retry runs under the same output cap as the cut-off turn.
	truncationRetries int
	// reasoningOnlyStreak counts consecutive reasoning-only turns (empty content, no tool
	// calls, non-empty reasoning). Up to maxReasoningOnlyRetries of them are nudged back
	// into the loop; the next one is terminal (ErrNoFinalAnswer). Reset by any other turn.
	reasoningOnlyStreak int
	// finish is the native code-agent finish protocol state (finish_protocol.go). nil => off.
	finish     *finishState
	persistent *persistentController
	// maxTurns is the turn budget of the current run, set by run().
	maxTurns             int
	cont                 continuationHints
	pendingTurn          *TurnTelemetry
	turnStartToolCalls   int
	turnStartToolErrors  int
	spans                *stepSpanState
	currentTurnSpanID    string
	currentTurnStartNano int64
	pendingSystemInjects []string
	awaitingWake         bool
}

// maxReasoningOnlyRetries bounds consecutive reasoning-only turns that are nudged rather
// than ended. Each retry consumes one turn of the maxTurns budget, so the cap still bounds
// the run and a model that never answers ends with ErrNoFinalAnswer.
const maxReasoningOnlyRetries = 2

// reasoningOnlyNudge is the content-free continuation appended after a reasoning-only turn.
const reasoningOnlyNudge = "Continue: call a tool or give the final answer."

func (r *armRunner) emitEnvelope(turn int, eventType harnesskit.EventType, payload any) {
	if r.envelopeSink == nil {
		return
	}
	r.envelopeMu.Lock()
	defer r.envelopeMu.Unlock()
	r.envelopeSeq++
	seq := r.envelopeSeq
	runID := "agent"
	if r.cfg != nil && r.cfg.trace != "" {
		runID = r.cfg.trace
	}
	eventID := fmt.Sprintf("%s:%d", runID, seq)
	var raw json.RawMessage
	if payload != nil {
		raw, _ = json.Marshal(payload)
	}
	env := harnesskit.Envelope{
		Version:     harnesskit.ProtocolVersion,
		RunID:       runID,
		Sequence:    seq,
		EventID:     eventID,
		Type:        eventType,
		Turn:        turn,
		Sensitivity: harnesskit.SensitivityPublic,
		Payload:     raw,
	}
	r.envelopeSink(env)
}

func (r *armRunner) emitUsageEnvelope(turn int, usage Usage) {
	if r.envelopeSink == nil {
		return
	}
	var costMicros int64
	if usage.CostUSD != nil && *usage.CostUSD > 0 {
		costMicros = int64(math.Round(*usage.CostUSD * 1e6))
	}
	r.emitEnvelope(turn+1, harnesskit.EventUsage, harnesskit.UsagePayload{
		InputTokens:     int64(usage.PromptTokens),
		OutputTokens:    int64(usage.CompletionTokens),
		CacheReadTokens: int64(usage.CachedPromptTokens()),
		CostMicros:      costMicros,
	})
}

func (r *armRunner) StreamingFSM() *StreamingToolFSM {
	return r.streamingFSM
}

type armTurnAction uint8

const (
	armTurnDispatchTools armTurnAction = iota
	armTurnContinue
	armTurnStop
	armTurnReprompt
)

// hardStop classifies a turn-loop infrastructure error and decides whether the arm may
// re-prompt or must stop. A recoverable classification records the class/reason (and the
// terminal-wrapped error) on the runner and returns armTurnReprompt, so runTurn hands it
// to run: with budget remaining run re-prompts and swallows it; when the budget is spent
// (or disabled) run surfaces r.lastInfraWrapped — the bounded anti-spin terminal, carrying
// the caller's original %w wrapping exactly as the historical hard-stop did. A terminal
// classification returns armTurnStop with terminalWrap(err). The reason carried forward is
// always a CLOSED token (never err.Error()).
func (r *armRunner) hardStop(err error, terminalWrap func(error) error) (armTurnAction, error) {
	class, reason := classifyCompleteError(err)
	wrapped := terminalWrap(err)
	if class == infraReprompt {
		r.lastInfraClass = infraReprompt
		r.lastInfraReason = reason
		r.lastInfraWrapped = wrapped
		return armTurnReprompt, err
	}
	r.lastInfraClass = infraTerminal
	r.lastInfraReason = ""
	r.lastInfraWrapped = nil
	switch reason {
	case infraReasonIdenticalRetry:
		r.metrics.EndedBy = EndedByIdenticalRetry
	case infraReasonContextOverflow:
		r.metrics.EndedBy = EndedByContextOverflow
	}
	return armTurnStop, wrapped
}

func (r *armRunner) run(ctx context.Context, maxTurns int) error {
	r.maxTurns = maxTurns
	repeatedStop := false
	for turn := 0; turn < maxTurns; turn++ {
		if r.persistent != nil {
			if exceeded, _ := r.persistent.CheckDeadline(time.Time{}); exceeded {
				r.persistent.MarkHardStop(PersistentStopDeadlineReached, turn, r.metrics)
				if r.finish != nil && r.metrics.FinalAnswer == "" {
					r.metrics.FinalAnswer = r.finish.fallbackSummary()
					r.metrics.FallbackFinalAnswer = true
				}
				r.finalizeFak()
				return nil
			}
			if reminder, ok := r.persistent.TimeReminder(turn, maxTurns, time.Time{}); ok {
				r.messages = append(r.messages, Message{Role: RoleUser, Content: reminder})
				r.pendingSystemInjects = append(r.pendingSystemInjects, "persistent-time-reminder")
			}
		}
		if note, ok := r.finish.pacingNote(turn, maxTurns); ok {
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "pacing-note", note)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: note})
			r.pendingSystemInjects = append(r.pendingSystemInjects, "pacing-note")
		}
		if note, ok := r.finish.budgetNote(turn, maxTurns); ok {
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "budget-note", note)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: note})
			r.pendingSystemInjects = append(r.pendingSystemInjects, "budget-note")
		}
		if r.repeatedFailureNudge != "" {
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "repeated-failure", r.repeatedFailureNudge)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: r.repeatedFailureNudge})
			r.repeatedFailureNudge = ""
			r.pendingSystemInjects = append(r.pendingSystemInjects, "repeated-failure")
		}
		r.turnStartToolCalls = r.metrics.ToolCalls
		r.turnStartToolErrors = r.metrics.ToolErrors
		stop, err := r.runTurn(ctx, turn)
		if errors.Is(err, errRepeatedFailureFinish) {
			// The identical-failure guard tripped a second time: end the run here and let the
			// synthesis below produce the final answer, so the run exits with a non-empty answer.
			r.metrics.EndedBy = EndedByRepeatedToolFailure
			repeatedStop = true
			r.flushPendingTurnTelemetry(nil)
			break
		}
		// A recoverable infrastructure failure with budget left re-prompts instead of
		// hard-stopping the arm: decrement the bound, publish the typed event, splice a
		// closed-token continuation, and squash any speculation (it was never confirmed by
		// an authoritative call). When the budget is spent the error is returned below —
		// the loop can never spin on a persistent upstream failure.
		if err != nil && r.lastInfraClass == infraReprompt && r.repromptRemaining > 0 && turn+1 < maxTurns {
			r.repromptRemaining--
			r.metrics.InfraReprompts++
			r.cfg.emitProgress(ProgressEvent{Kind: ProgressInfraReprompt, Turn: turn + 1, Reason: r.lastInfraReason})
			infraContinuation := infraContinuationText(r.lastInfraReason)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: infraContinuation})
			sessionctl.RecordInfraRepromptNext(r.cfg.trace, infraContinuation)
			r.speculation.resolve(ctx, nil, r.metrics)
			r.lastInfraClass = infraTerminal
			r.lastInfraWrapped = nil
			continue
		}
		if err != nil {
			r.flushPendingTurnTelemetry(err)
			// Budget spent or disabled: surface the recoverable failure with the caller's
			// original %w wrapping intact (byte-for-byte the historical hard-stop error).
			if r.lastInfraWrapped != nil {
				return r.lastInfraWrapped
			}
			return err
		}
		if stop {
			r.flushPendingTurnTelemetry(nil)
			return nil
		}
		willSynthesize := r.cfg != nil && (r.cfg.gracefulDrain || r.finish != nil) && r.metrics.FinalAnswer == ""
		if turn+1 == maxTurns && !willSynthesize {
			r.metrics.HitTurnCap = true
		}
		r.flushPendingTurnTelemetry(nil)
	}
	if !repeatedStop {
		r.metrics.HitTurnCap = true
	}
	// The loop hit the turn cap with a speculation still pending: squash it (it was never
	// confirmed by an authoritative call), so no provisional effect leaks past the run.
	r.speculation.resolve(ctx, nil, r.metrics)
	if r.cfg != nil && (r.cfg.gracefulDrain || r.finish != nil) && r.metrics.FinalAnswer == "" {
		if err := r.runSynthesisTurn(ctx, maxTurns); err != nil {
			return err
		}
	}
	if r.persistent != nil {
		r.persistent.MarkHardStop(PersistentStopTurnBudgetLow, maxTurns-1, r.metrics)
	}
	r.finalizeFak()
	return nil
}

func (r *armRunner) runSynthesisTurn(ctx context.Context, turn int) error {
	r.metrics.GracefulDrained = true
	return r.synthesizeFinal(ctx, turn)
}

// synthesizeFinal runs one no-tools turn that asks for the final answer. With the finish
// protocol on, a turn that still yields no text becomes the deterministic run summary
// (finish_protocol.go) and the metrics say so, so stdout is never empty and the receipt stays
// truthful. Transport errors remain errors.
func (r *armRunner) synthesizeFinal(ctx context.Context, turn int) (retErr error) {
	if r.spans != nil && r.currentTurnSpanID == "" {
		turnSpanID := r.spans.newSpanID()
		turnStart := time.Now().UnixNano()
		r.currentTurnSpanID = turnSpanID
		defer func() {
			r.spans.emitDuration(turnSpanID, "", turn, stepspan.Turn, "synthesize_final", turnStart, time.Now().UnixNano(), stepSpanStatusFromErr(retErr), "", stepspan.Attrs{})
			r.currentTurnSpanID = ""
		}()
	}
	turnSink := r.sink
	if r.stream {
		turnSink = func(chunk string) error {
			if r.sink != nil {
				if err := r.sink(chunk); err != nil {
					return err
				}
			}
			if r.envelopeSink != nil && chunk != "" {
				r.emitEnvelope(turn+1, harnesskit.EventMessageDelta, harnesskit.MessagePayload{
					MessageID: fmt.Sprintf("turn-%d", turn+1),
					Role:      RoleAssistant,
					Text:      chunk,
				})
			}
			return nil
		}
	}
	if r.finish != nil {
		sessionctl.RecordFinishNudgeNext(r.cfg.trace, "finish-synthesis", finishSynthesisNudge)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: finishSynthesisNudge})
		r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, "finish-synthesis", stepspan.OK, "", stepspan.Attrs{})
	}
	r.turnStartToolCalls = r.metrics.ToolCalls
	r.turnStartToolErrors = r.metrics.ToolErrors
	llmStart := time.Now().UnixNano()
	comp, err := r.complete(ctx, r.messages, nil, turnSink)
	r.spans.emitDuration(r.spans.newSpanID(), r.currentTurnSpanID, turn, stepspan.LLMCall, "synthesize_final", llmStart, time.Now().UnixNano(), stepSpanStatusFromErr(err), "", stepSpanLLMAttrs(r.model, comp))
	if err != nil {
		return err
	}
	if comp == nil {
		return fmt.Errorf("synthesis turn: nil completion")
	}
	r.metrics.Turns++
	accumulateArmCompletionMetrics(r.metrics, comp)
	r.emitUsageEnvelope(turn, comp.Usage)
	r.recordPendingTurnTelemetry(comp)
	if r.cfg != nil {
		r.cfg.debitTurn(comp.Usage)
	}
	asst := comp.Message
	asst.Role = RoleAssistant
	r.messages = append(r.messages, asst)
	fallback := false
	if r.finish != nil && strings.TrimSpace(asst.Content) == "" {
		asst.Content = r.finish.fallbackSummary()
		r.messages[len(r.messages)-1].Content = asst.Content
		fallback = true
	} else if err := r.reasoningOnlyFinal(ctx, asst); err != nil {
		r.flushPendingTurnTelemetry(err)
		return err
	}
	r.metrics.FinalAnswer = asst.Content
	r.metrics.FinalFinishReason = comp.FinishReason
	r.metrics.FinalAnswerTruncated = comp.FinishReason == "length"
	r.metrics.SynthesizedFinalTurn = !fallback
	r.metrics.FallbackFinalAnswer = fallback
	r.flushPendingTurnTelemetry(nil)
	if r.cfg != nil {
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
	}
	r.saveCheckpoint(turn, "completed")
	return nil
}

func (r *armRunner) runTurn(ctx context.Context, turn int) (turnStop bool, retErr error) {
	perTurnCap, stop, err := r.beginTurn(ctx, turn)
	if err != nil || stop {
		return stop, err
	}
	if r.spans != nil && r.currentTurnSpanID != "" {
		turnSpanID := r.currentTurnSpanID
		turnStart := r.currentTurnStartNano
		defer func() {
			status := stepSpanStatusFromErr(retErr)
			if retErr == nil && (ctx.Err() != nil || (r.stopTerminated != nil && r.stopTerminated())) {
				status = stepspan.Cancelled
			}
			r.spans.emitDuration(turnSpanID, "", turn, stepspan.Turn, fmt.Sprintf("turn-%d", turn+1), turnStart, time.Now().UnixNano(), status, "", stepspan.Attrs{})
			r.currentTurnSpanID = ""
		}()
	}

	asst, action, err := r.requestModel(ctx, turn, perTurnCap)
	if action == armTurnReprompt {
		// A recoverable infrastructure failure: record an active checkpoint so the
		// reprompt re-entry resumes from a witnessed boundary, and hand the error to run
		// to consume the reprompt budget (or surface it when the budget is spent). No
		// tool calls are dispatched on this turn.
		r.saveCheckpoint(turn, "active")
		return false, err
	}
	if err != nil {
		return false, err
	}
	switch action {
	case armTurnContinue:
		turnStop = false
	case armTurnStop:
		if r.streamingFSM != nil && r.streamingFSM.IsDispatched() {
			r.streamingFSM.Squash("turn stopped with final answer")
			if r.metrics != nil {
				r.metrics.SpecSquashed++
			}
		}
		turnStop = true
	default:
		turnStop, err = r.dispatchToolCalls(ctx, turn, asst)
	}
	if err == nil {
		status := "active"
		if turnStop || r.metrics.FinalAnswer != "" {
			status = "completed"
		}
		r.saveCheckpoint(turn, status)
	}
	return turnStop, err
}

// beginTurn applies the clean-boundary controls before a model request is admitted.
func (r *armRunner) beginTurn(ctx context.Context, turn int) (int, bool, error) {
	var toolTerminalPayload string
	if turn > 0 && r.cfg.toolTerminalWake != nil {
		q := r.cfg.toolTerminalWake
		if !q.reactiveTasks {
			select {
			case <-q.signal:
				wake := q.next()
				payload, _ := json.Marshal(wake)
				toolTerminalPayload = string(payload)
			case <-ctx.Done():
				return 0, false, ctx.Err()
			}
		} else {
			dequeued := false
			select {
			case <-q.signal:
				wake := q.next()
				payload, _ := json.Marshal(wake)
				toolTerminalPayload = string(payload)
				r.awaitingWake = false
				dequeued = true
			default:
			}
			if !dequeued && r.awaitingWake {
				if q.hasPendingWork() || (r.cfg.taskState != nil && r.cfg.taskState.HasActiveTasks()) {
					select {
					case <-q.signal:
						wake := q.next()
						payload, _ := json.Marshal(wake)
						toolTerminalPayload = string(payload)
						r.awaitingWake = false
					case <-ctx.Done():
						return 0, false, ctx.Err()
					}
				} else {
					r.awaitingWake = false
				}
			}
		}
	}
	// Mid-flight set-budget (#5158): write staged budget before the gate reads it.
	r.cfg.applyMidflightBudget(turn + 1)
	// Mid-flight interrupt (#5158): take a boundary-clean stop only after the prior turn.
	if reason, stopped := r.cfg.takeMidflightInterrupt(turn + 1); stopped {
		if toolTerminalPayload != "" {
			r.cfg.toolTerminalWake.release()
		}
		r.metrics.StoppedBySession = reason
		r.finalizeFak()
		return 0, true, nil
	}
	// The session-control gate admits or stops the turn at the same clean boundary.
	perTurnCap, proceed, stopReason := r.cfg.gateTurn(ctx)
	if !proceed {
		if toolTerminalPayload != "" {
			r.cfg.toolTerminalWake.release()
		}
		r.metrics.StoppedBySession = stopReason
		r.finalizeFak()
		return 0, true, nil
	}
	if r.spans != nil {
		r.currentTurnSpanID = r.spans.newSpanID()
		r.currentTurnStartNano = time.Now().UnixNano()
		if turn == 0 {
			r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.UserInput, "initial", stepspan.OK, "", stepspan.Attrs{})
		}
		for _, name := range r.pendingSystemInjects {
			r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, name, stepspan.OK, "", stepspan.Attrs{})
		}
		r.pendingSystemInjects = r.pendingSystemInjects[:0]
	}
	if toolTerminalPayload != "" {
		r.cfg.toolTerminalWake.mark("DISPATCHED")
		r.messages = append(r.messages, Message{Role: RoleUser, Content: toolTerminalPayload})
		sessionctl.RecordToolTerminalWakeNext(r.cfg.trace, toolTerminalPayload)
		r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, "tool_terminal_wake", stepspan.OK, "", stepspan.Attrs{})
	}
	r.cfg.applyPace(perTurnCap)
	// A turn is announced only after the session gate admits it.
	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnStarted, Turn: turn + 1})
	r.evaluateDualPhase(turn)
	return perTurnCap, false, nil
}

// requestModel assembles and receipts one model request, then admits its assistant
// response. It returns a closed action so runTurn preserves the original continue,
// final-answer, and tool-dispatch ordering.
func (r *armRunner) requestModel(ctx context.Context, turn, perTurnCap int) (Message, armTurnAction, error) {
	// Boundary directives are spliced in the established steer/redirect/constraint order.
	beforeDirectives := len(r.messages)
	var spliced []splicedDirective
	r.messages, spliced = spliceTurnDirectivesWithKinds(*r.cfg, r.messages)
	for _, d := range spliced {
		r.spans.emitInstant(r.currentTurnSpanID, turn, d.kind, d.name, stepspan.OK, "", stepspan.Attrs{})
	}
	injected := append([]Message(nil), r.messages[beforeDirectives:]...)
	inputClaim, err := r.cfg.claimTurnInputs(turn+1, injected)
	if err != nil {
		action, herr := r.hardStop(err, func(cause error) error {
			return fmt.Errorf("%s arm turn %d claim admitted input: %w", r.metrics.Arm, turn+1, cause)
		})
		return Message{}, action, herr
	}
	releaseClaim := func(reason string, cause error) error {
		if err := r.cfg.releaseInputClaim(inputClaim, reason); err != nil {
			return fmt.Errorf("%w; release input claim: %v", cause, err)
		}
		return cause
	}
	// Render exactly once because SessionPlanner.RenderTurn is stateful.
	planned, err := r.cfg.promptMessages(ctx, r.messages)
	if err != nil {
		action, herr := r.hardStop(err, func(cause error) error {
			return fmt.Errorf("%s arm turn %d prompt assembly: %w", r.metrics.Arm, turn+1, releaseClaim("PROMPT_ASSEMBLY_FAILED", cause))
		})
		return Message{}, action, herr
	}
	if inputClaim.ID != "" && !claimedInputsSurviveAssembly(injected, planned) {
		err := fmt.Errorf("prompt assembly dropped claimed input")
		return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d prompt assembly: %w", r.metrics.Arm, turn+1, releaseClaim("PROMPT_ASSEMBLY_DROPPED_CLAIMED_INPUT", err))
	}
	if r.cfg.modelRequestObserver != nil {
		boundary := ModelRequestBoundary{
			Model: r.model, Turn: turn + 1, Stream: r.stream, MaxTokens: perTurnCap,
			Messages: append([]Message(nil), planned...),
			Tools:    append([]ToolDef(nil), r.activeTools()...),
			Injected: injected,
		}
		if inputClaim.ID != "" {
			claimCopy := inputClaim
			boundary.InputClaim = &claimCopy
		}
		if err := r.cfg.modelRequestObserver(boundary); err != nil {
			return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d model request receipt: %w", r.metrics.Arm, turn+1, releaseClaim("REQUEST_RECEIPT_FAILED", err))
		}
	} else if inputClaim.ID != "" {
		err := fmt.Errorf("durable input claim requires a model request observer")
		return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d model request receipt: %w", r.metrics.Arm, turn+1, releaseClaim("REQUEST_RECEIPT_UNWIRED", err))
	}

	var streamedChunks []string
	turnSink := r.buildTurnStreamSink(ctx, turn, &streamedChunks)
	sampleOpts := r.buildTurnSampleOpts(perTurnCap, planned)
	llmStart := time.Now().UnixNano()
	comp, err := r.completeObservingContinuation(ctx, planned, turnSink, sampleOpts)
	r.spans.emitDuration(r.spans.newSpanID(), r.currentTurnSpanID, turn, stepspan.LLMCall, "complete", llmStart, time.Now().UnixNano(), stepSpanStatusFromErr(err), "", stepSpanLLMAttrs(r.model, comp))
	if err != nil {
		completionErr := err
		err = releaseClaim("MODEL_DISPATCH_FAILED", err)
		terminated := r.stopTerminated()
		if r.stream && r.cfg.interruptedTurnObserver != nil {
			observed := InterruptedTurn{
				Turn: turn + 1, Chunks: append([]string(nil), streamedChunks...),
				Reason: ClassifyTermination(completionErr),
			}
			if observeErr := r.cfg.interruptedTurnObserver(observed); observeErr != nil {
				return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d interrupted output receipt: %v (completion: %w)", r.metrics.Arm, turn+1, observeErr, err)
			}
		}
		if terminated {
			return Message{}, armTurnStop, nil
		}
		action, herr := r.hardStop(err, func(cause error) error {
			return fmt.Errorf("%s arm turn %d: %w", r.metrics.Arm, turn+1, cause)
		})
		return Message{}, action, herr
	}
	r.metrics.Turns++
	accumulateArmCompletionMetrics(r.metrics, comp)
	r.emitUsageEnvelope(turn, comp.Usage)
	r.recordPendingTurnTelemetry(comp)
	r.cfg.debitTurn(comp.Usage)
	asst := comp.Message
	asst.Role = RoleAssistant
	if comp.ToolCallsDropped && len(asst.ToolCalls) == 0 {
		if r.finish != nil && comp.ToolCallsDroppedReason == abi.ReasonUnknownTool && len(comp.ToolCallsDroppedNames) > 0 {
			feedback := unknownToolFeedback(comp.ToolCallsDroppedNames, r.activeTools())
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "unknown-tool", feedback)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: feedback})
			r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, "unknown-tool", stepspan.OK, "", stepspan.Attrs{})
			r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Reason: "UNKNOWN_TOOL"})
			return Message{}, armTurnContinue, nil
		}
		err := fmt.Errorf("%s arm turn %d: upstream announced tool_calls but none parsed; refusing to skip adjudication", r.metrics.Arm, turn+1)
		if comp.ToolCallsDroppedReason != abi.ReasonNone {
			err = fmt.Errorf("%s (%s)", err, abi.ReasonName(comp.ToolCallsDroppedReason))
		}
		action, herr := r.hardStop(err, func(cause error) error { return cause })
		return Message{}, action, herr
	}
	if sig, terr := TruncatedToolCall(comp); terr != nil {
		return r.truncatedToolCall(turn, asst, sig, terr)
	}
	r.messages = append(r.messages, asst)
	r.observeDualPhaseTurnEnd(asst)
	if !isReasoningOnlyTurn(asst) {
		r.reasoningOnlyStreak = 0
	}
	if len(asst.ToolCalls) != 0 {
		r.truncationRetries = 0
		return asst, armTurnDispatchTools, nil
	}
	return r.evaluateModelStopGate(ctx, turn, asst, comp)
}

func (r *armRunner) buildTurnStreamSink(ctx context.Context, turn int, streamedChunks *[]string) StreamSink {
	turnSink := r.sink
	if !(r.stream || (r.cfg != nil && r.cfg.streamingSpeculation)) {
		return turnSink
	}
	r.streamingFSM = nil
	if r.cfg == nil || !r.cfg.explicitEmptyCatalog() {
		r.streamingFSM = NewStreamingToolFSM()
		if r.cfg != nil && r.cfg.streamingFSMHook != nil {
			r.cfg.streamingFSMHook(r.streamingFSM)
		}
	}
	return func(chunk string) error {
		if r.sink != nil {
			if err := r.sink(chunk); err != nil {
				return err
			}
		}
		*streamedChunks = append(*streamedChunks, chunk)
		if r.envelopeSink != nil && chunk != "" {
			r.emitEnvelope(turn+1, harnesskit.EventMessageDelta, harnesskit.MessagePayload{
				MessageID: fmt.Sprintf("turn-%d", turn+1),
				Role:      RoleAssistant,
				Text:      chunk,
			})
		}
		if r.streamingFSM != nil {
			_ = r.streamingFSM.Feed(chunk)
			if r.cfg != nil && r.cfg.streamingSpeculation && !r.cfg.explicitEmptyCatalog() && r.streamingFSM.IsSpeculatable() && !r.streamingFSM.IsDispatched() {
				args := r.streamingFSM.RawArgs()
				if args == "" {
					args = r.streamingFSM.EarlyArgs()
				}
				if args != "" {
					_ = r.streamingFSM.SpeculativeDispatch(ctx, func(ctx context.Context, tool, args string) (string, error) {
						if r.trantor {
							engine, routeErr := r.cfg.resolveCallEngine(tool, args, metaFor(tool))
							if routeErr != nil {
								return "", routeErr
							}
							ev := traceEvent{Turn: turn + 1, Arm: r.metrics.Arm, Tool: tool, RawArgs: args}
							content, _, _, _, _ := execViaKernelFull(ctx, r.kernel, tool, args, engine, r.cfg.trace, ev, r.cfg.principal)
							return content, nil
						}
						var naiveM ArmMetrics
						ev := traceEvent{Turn: turn + 1, Arm: r.metrics.Arm, Tool: tool, RawArgs: args}
						content, _ := execNaiveContext(ctx, tool, args, &naiveM, ev)
						return content, nil
					})
					if r.metrics != nil {
						r.metrics.SpecIssued++
					}
				}
			}
		}
		return nil
	}
}

func (r *armRunner) buildTurnSampleOpts(perTurnCap int, planned []Message) []SampleOpt {
	sampleOpts := sampleOptsFor(perTurnCap)
	if r.cfg != nil && (r.cfg.reasoningProfile != "" || r.cfg.reasoningEffort != "" || r.cfg.thinkingBudget != nil) {
		if r.cfg.reasoningProfile != "" {
			ta, _ := AssessTranscriptTurn(planned)
			effort, budget := ResolveReasoningProfileBudget(r.cfg.reasoningProfile, r.cfg.thinkingBudget, ta)
			eff := effort
			if r.cfg.reasoningEffort != "" {
				eff = r.cfg.reasoningEffort
			}
			sampleOpts = append(sampleOpts, WithThinkingBudget(budget), WithReasoningEffort(eff))
		} else if r.cfg.reasoningEffort == EffortTierBalanced || r.cfg.reasoningEffort == EffortTierAdaptive {
			ta, _ := AssessTranscriptTurn(planned)
			b := ResolveEffortBudget(r.cfg.reasoningEffort, r.cfg.thinkingBudget, ta)
			sampleOpts = append(sampleOpts, WithThinkingBudget(b), WithReasoningEffort(r.cfg.reasoningEffort))
		} else {
			if r.cfg.reasoningEffort != "" {
				sampleOpts = append(sampleOpts, WithReasoningEffort(r.cfg.reasoningEffort))
			}
			if r.cfg.thinkingBudget != nil {
				sampleOpts = append(sampleOpts, WithThinkingBudget(*r.cfg.thinkingBudget))
			}
		}
	}
	if shouldApplyThinkingCap(r.cfg, r.model) {
		sampleOpts = append(sampleOpts, ThinkingCapSampleOpts(planned)...)
	}
	if r.dualPhase != nil && r.model != "" {
		sampleOpts = append(sampleOpts, WithModel(r.model))
	}
	return sampleOpts
}

func (r *armRunner) evaluateModelStopGate(ctx context.Context, turn int, asst Message, comp *Completion) (Message, armTurnAction, error) {
	consecDeny := 0
	sameConsec := 0
	useSame := false
	if r.denyAllPending {
		consecDeny = r.consecutiveDenyAll
		sameConsec = r.consecutiveSameIssue
		useSame = r.consecutiveSameIssue > 0
		r.denyAllPending = false
	}
	consecFeedback := 0
	if r.toolFeedbackPending {
		consecFeedback = r.consecutiveToolFeedback
		r.toolFeedbackPending = false
	}
	ladderCfg := stopgate.LadderConfig{Mode: stopgate.ModeOff}
	if r.cfg.stopLadder != nil {
		ladderCfg = *r.cfg.stopLadder
	}
	witnessCfg := stopgate.DefaultWitnessGateConfig()
	if r.cfg.witnessGate != nil {
		witnessCfg = *r.cfg.witnessGate
	}
	boundaryIn := stopgate.BoundaryInput{
		SessionID:               r.cfg.trace,
		Turn:                    turn + 1,
		ConsecutiveDenyAll:      consecDeny,
		ConsecutiveSameIssue:    sameConsec,
		UseSameIssue:            useSame,
		ConsecutiveToolFeedback: consecFeedback,
		NotedNoAllowedPath:      strings.Contains(strings.ToLower(asst.Content), "no allowed path"),
		FinalGate:               r.cfg.finalGate,
		WitnessBlockCount:       r.witnessBlockCount,
		RefusalReceipt:          r.lastRefusalReceipt,
		BoundaryRefusalReceipt:  r.lastRefusalReceipt,
		RefusalToken:            r.lastDeniedReason,
	}
	if r.lastDeniedReason != "" {
		code, _ := abi.ReasonByName(r.lastDeniedReason)
		boundaryIn.ReasonCode = code
	}
	boundaryIn.NotedSurrender = stopgate.IsSurrenderNote(asst.Content)
	boundaryIn.SurrenderNote = asst.Content
	if r.cfg.goalAnchor != nil {
		boundaryIn.GoalActive = true
		boundaryIn.GoalObjective = r.cfg.goalAnchor.Objective
		if !boundaryIn.NotedSurrender && !boundaryIn.NotedNoAllowedPath && r.cfg.finalGate == nil {
			boundaryIn.WitnessClaim = &stopgate.WitnessClaim{Claimed: true, Witnessed: true}
		}
	}
	decision := stopgate.EvaluateBoundary(ladderCfg, witnessCfg, boundaryIn)
	if decision.ShouldContinue() {
		if decision.Signal == "PREMATURE_SURRENDER" || decision.Signal == "STOP_UNWITNESSED" || decision.Signal == "witness" || strings.HasPrefix(decision.Guidance, "STOP_UNWITNESSED") || strings.HasPrefix(decision.Guidance, "trantor guard: premature surrender") {
			r.witnessBlockCount++
		}
		if r.cfg.goalAnchor != nil {
			r.cfg.goalAnchor.RecordRecoveryTurn()
			r.metrics.GoalAnchorRecoveryTurns = r.cfg.goalAnchor.RecoveryTurnCount
		}
		continuation := decision.Guidance
		sessionctl.RecordStopWitnessNext(r.cfg.trace, continuation)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: continuation})
		r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, "stop-gate", stepspan.OK, "", stepspan.Attrs{})
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
		return Message{}, armTurnContinue, nil
	}
	if isReasoningOnlyTurn(asst) && r.reasoningOnlyStreak < maxReasoningOnlyRetries {
		r.reasoningOnlyStreak++
		r.metrics.ReasoningOnlyRetries++
		r.retireReasoningOnlyWork(ctx, "reasoning-only turn; retrying")
		sessionctl.RecordReasoningOnlyNudgeNext(r.cfg.trace, reasoningOnlyNudge)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: reasoningOnlyNudge})
		r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, "reasoning-only", stepspan.OK, "", stepspan.Attrs{})
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Reason: "REASONING_ONLY_TURN"})
		return Message{}, armTurnContinue, nil
	}
	if note, ok := r.finish.verifyNote(r.maxTurns - (turn + 1)); ok {
		sessionctl.RecordFinishNudgeNext(r.cfg.trace, "verify-before-finish", note)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: note})
		r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, "verify-before-finish", stepspan.OK, "", stepspan.Attrs{})
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Reason: "VERIFY_BEFORE_FINISH"})
		return Message{}, armTurnContinue, nil
	}
	if r.persistent != nil {
		shouldContinue, continuation, _ := r.persistent.EvaluateStop(ctx, turn, r.maxTurns, asst.Content, r.finish, r.metrics)
		if shouldContinue {
			r.messages = append(r.messages, Message{Role: RoleUser, Content: continuation})
			r.spans.emitInstant(r.currentTurnSpanID, turn, stepspan.SystemInject, "persistent-continue", stepspan.OK, "", stepspan.Attrs{})
			r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Reason: "PERSISTENT_CONTINUE"})
			return Message{}, armTurnContinue, nil
		}
	}
	if r.cfg.toolTerminalWake != nil && r.cfg.toolTerminalWake.reactiveTasks && (r.cfg.toolTerminalWake.hasPendingWork() || (r.cfg.taskState != nil && r.cfg.taskState.HasActiveTasks())) && turn+1 < r.maxTurns {
		if !boundaryIn.NotedSurrender && !boundaryIn.NotedNoAllowedPath && !stopgate.IsAbstentionNote(asst.Content) {
			r.awaitingWake = true
			r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
			return Message{}, armTurnContinue, nil
		}
	}
	if r.finish != nil && strings.TrimSpace(asst.Content) == "" {
		r.speculation.resolve(ctx, nil, r.metrics)
		r.flushPendingTurnTelemetry(nil)
		if err := r.synthesizeFinal(ctx, turn); err != nil {
			return Message{}, armTurnStop, err
		}
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
		r.finalizeFak()
		return Message{}, armTurnStop, nil
	}
	if err := r.reasoningOnlyFinal(ctx, asst); err != nil {
		return Message{}, armTurnStop, err
	}
	r.speculation.resolve(ctx, nil, r.metrics)
	r.metrics.FinalAnswer = asst.Content
	r.metrics.FinalFinishReason = comp.FinishReason
	r.metrics.FinalAnswerTruncated = comp.FinishReason == "length"
	if !r.hasTool(toolBook) && comp.FinishReason != "length" && !stopgate.IsSurrenderNote(asst.Content) && !stopgate.IsAbstentionNote(asst.Content) && strings.TrimSpace(asst.Content) != "" {
		r.metrics.TaskCompleted = true
	}
	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
	r.finalizeFak()
	return Message{}, armTurnStop, nil
}

// unknownToolFeedback is the user-role correction for calls to tools outside the catalog.
func unknownToolFeedback(refused []string, tools []ToolDef) string {
	quoted := make([]string, 0, len(refused))
	for _, name := range refused {
		quoted = append(quoted, fmt.Sprintf("%q", name))
	}
	available := make([]string, 0, len(tools))
	for _, t := range tools {
		available = append(available, t.Function.Name)
	}
	list := strings.Join(available, ", ")
	if list == "" {
		list = "(none)"
	}
	return fmt.Sprintf("Tool %s does not exist in this run; no tool was executed. Available tools: %s. Call only these tools, or reply in plain text.", strings.Join(quoted, ", "), list)
}

func (r *armRunner) activeTools() []ToolDef {
	if r.progressive != nil {
		active := r.progressive.ActiveTools()
		if r.persistent != nil {
			present := make(map[string]bool, len(active))
			for _, t := range active {
				present[t.Function.Name] = true
			}
			for _, pt := range persistentToolDefs() {
				if !present[pt.Function.Name] {
					active = append(active, pt)
				}
			}
		}
		return active
	}
	return r.tools
}

func (r *armRunner) hasTool(name string) bool {
	for _, t := range r.activeTools() {
		if t.Function.Name == name {
			return true
		}
	}
	return false
}

// truncatedToolCall handles a turn whose tool call ran out of output budget or was stopped
// by the content filter. The first time it keeps the assistant turn in history with the
// unrepaired payload elided, then feeds back corrective guidance; the retry runs under the
// same output cap as the cut-off turn. A second cut-off stops the arm rather than accepting
// the fragment as a final answer.
func (r *armRunner) truncatedToolCall(turn int, asst Message, sig TruncatedToolCallSignal, cause error) (Message, armTurnAction, error) {
	r.metrics.ToolCallTruncations++
	if r.truncationRetries >= 1 {
		r.metrics.EndedBy = EndedByToolCallTruncated
		r.lastInfraClass = infraTerminal
		r.lastInfraReason = ""
		r.lastInfraWrapped = nil
		return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d: %w", r.metrics.Arm, turn+1, cause)
	}
	r.truncationRetries++
	asst.Content = elideTruncatedToolCall(asst.Content)
	r.messages = append(r.messages, asst, sig.Feedback())
	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Tool: sig.ToolName, Reason: "TOOL_CALL_TRUNCATED"})
	return Message{}, armTurnContinue, nil
}

// isReasoningOnlyTurn reports a turn that produced reasoning but no content and no tool
// call. Reasoning models emit these mid-task; they are not a final answer by themselves.
func isReasoningOnlyTurn(asst Message) bool {
	return asst.Content == "" && asst.ReasoningContent != "" && len(asst.ToolCalls) == 0
}

// reasoningOnlyFinal is the terminal outcome for a reasoning-only turn that has used up
// its retries (or one that cannot be retried, such as synthesis). Callers have already
// debited usage and applied any stop-gate continuation. It is not a recoverable
// infrastructure failure or an empty-turn ban.
func (r *armRunner) reasoningOnlyFinal(ctx context.Context, asst Message) error {
	if !isReasoningOnlyTurn(asst) {
		return nil
	}
	r.retireReasoningOnlyWork(ctx, "turn ended without a final answer")
	return ErrNoFinalAnswer
}

// retireReasoningOnlyWork squashes provisional work from a turn that carried no final
// answer, so no unconfirmed speculation survives into the next turn or the error return.
func (r *armRunner) retireReasoningOnlyWork(ctx context.Context, reason string) {
	r.speculation.resolve(ctx, nil, r.metrics)
	if r.streamingFSM != nil && r.streamingFSM.IsDispatched() {
		r.streamingFSM.Squash(reason)
		if r.metrics != nil {
			r.metrics.SpecSquashed++
		}
	}
}

// isToolResultFailure determines whether a tool execution outcome constitutes an
// error or denial that warrants entering recovery mode.
func isToolResultFailure(isErr bool, verdict string, content string) bool {
	if isErr || verdict == "DENY" || verdict == "DENIED" || verdict == "BARRED" || verdict == "DROPPED" || verdict == "route-error" {
		return true
	}
	if strings.HasPrefix(strings.TrimSpace(content), "{") {
		var rc ToolReceipt
		if err := json.Unmarshal([]byte(content), &rc); err == nil && rc.Status == ToolResultError {
			return true
		}
		var rawMap map[string]any
		if err := json.Unmarshal([]byte(content), &rawMap); err == nil {
			if errVal, ok := rawMap["error"]; ok && errVal != nil && errVal != "" && errVal != false && errVal != 0 && errVal != float64(0) {
				return true
			}
		}
	}
	return false
}

var armedToolOutputBound atomic.Pointer[toolbound.Bounder]

func ArmToolOutputBound(opts toolbound.Options) *toolbound.Bounder {
	b := toolbound.New(opts)
	armedToolOutputBound.Store(b)
	return b
}

func DisarmToolOutputBound() {
	armedToolOutputBound.Store(nil)
}

func ActiveToolOutputBound() *toolbound.Bounder {
	return armedToolOutputBound.Load()
}

func shouldAutoPromoteProcTools(toolName, content string) bool {
	if toolName != "Bash" && toolName != "bash" {
		return false
	}
	trimmed := strings.TrimSpace(content)
	if strings.HasPrefix(trimmed, "{") {
		var payload map[string]any
		if json.Unmarshal([]byte(trimmed), &payload) == nil {
			if timedOut, ok := payload["timed_out"].(bool); ok && timedOut {
				return true
			}
			if lingering, ok := payload["lingering_pids"].([]any); ok && len(lingering) > 0 {
				return true
			}
		}
	}
	lower := strings.ToLower(content)
	for _, marker := range []string{
		"index.lock",
		"being used by another process",
		"address already in use",
		"eaddrinuse",
		"etxtbsy",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

func (r *armRunner) settleToolResultContentForTool(tool, content string) string {
	if r.progressive != nil && shouldAutoPromoteProcTools(tool, content) {
		r.progressive.Promote(ToolFakProcTriage, ToolFakProcReap)
	}
	return r.settleToolResultContentWithTool(tool, content)
}

func (r *armRunner) settleToolResultContent(content string) string {
	return r.settleToolResultContentWithTool("", content)
}

func (r *armRunner) settleToolResultContentWithTool(tool, content string) string {
	b := armedToolOutputBound.Load()
	if b == nil {
		if os.Getenv("TRANTOR_AGENT_TOOL_OUTPUT_SPILL") == "0" {
			return content
		}
		b = toolbound.New(toolbound.DefaultOptions())
	}
	bo, err := b.Bound(content)
	if err != nil || bo == nil || !bo.Truncated {
		return content
	}
	if ActiveHookAuditObserver() != nil {
		if handle, herr := SpilloverHandleFromBound(bo); herr == nil {
			emitHookAuditRecord(harnesskit.HookAuditRecord{
				HookID:    "toolbound",
				Phase:     harnesskit.HookPhasePostToolUse,
				Verdict:   harnesskit.HookVerdictRewrite,
				ToolName:  tool,
				Reason:    "tool_output_spilled",
				Spillover: handle,
				Timestamp: time.Now().UTC(),
			})
		}
	}
	return bo.Preview
}

func (r *armRunner) finalizeFak() {
	if r.trantor {
		finalizeFak(r.kernel, r.metrics)
	}
	if r.progressive != nil && r.metrics != nil {
		st := r.progressive.Stats()
		r.metrics.ProgressiveStats = &st
	}
	if r.persistent != nil && r.metrics != nil {
		r.metrics.Persistent = r.persistent.Metrics()
	}
}

func (r *armRunner) saveCheckpoint(turn int, status string) {
	if r.cfg == nil || !r.cfg.HasSessionCheckpoint() {
		return
	}
	dir := r.cfg.SessionCheckpointDir()
	cwd := ""
	if wd, err := os.Getwd(); err == nil {
		cwd = wd
	}
	createdAt := r.cfg.sessionCheckpointCreatedAt
	if createdAt.IsZero() {
		existing, err := LoadSessionCheckpoint(r.cfg.sessionCheckpointID, dir)
		if errors.Is(err, ErrUnsupportedSessionCheckpointVersion) {
			// A newer build owns this checkpoint; overwriting it would silently downgrade it.
			r.recordCheckpointSaveError(turn, err)
			return
		}
		if err == nil && !existing.CreatedAt.IsZero() {
			createdAt = existing.CreatedAt
		} else {
			createdAt = time.Now().UTC()
		}
		r.cfg.sessionCheckpointCreatedAt = createdAt
	}

	task := r.task
	if task == "" && r.cfg.goalAnchor != nil {
		task = r.cfg.goalAnchor.Objective
	}
	if task == "" {
		for _, m := range r.messages {
			if m.Role == RoleUser {
				task = m.Content
				break
			}
		}
	}

	currentTurn := turn + 1
	if r.cfg.sessionCheckpointInitialTurn > 0 {
		currentTurn += r.cfg.sessionCheckpointInitialTurn
	}

	cp := SessionCheckpoint{
		SessionID: r.cfg.sessionCheckpointID,
		CWD:       cwd,
		Task:      task,
		Model:     r.model,
		Provider:  r.cfg.provider,
		BaseURL:   r.cfg.baseURL,
		Messages:  append([]Message(nil), r.messages...),
		Turn:      currentTurn,
		CreatedAt: createdAt,
		UpdatedAt: time.Now().UTC(),
		Status:    status,
	}
	if err := SaveSessionCheckpoint(dir, cp); err != nil {
		r.recordCheckpointSaveError(turn, err)
	}
}

// recordCheckpointSaveError surfaces a checkpoint that was not saved without failing the
// turn: the checkpoint is a resume aid, not the turn's result, so the loop keeps its
// non-fatal posture. The failure is counted on the arm's witness and logged instead of
// dropped, and because SaveSessionCheckpoint publishes atomically the previous
// checkpoint on disk stays loadable, so a resume lands on the last good turn.
func (r *armRunner) recordCheckpointSaveError(turn int, err error) {
	if r.metrics != nil {
		r.metrics.CheckpointSaveErrors++
		r.metrics.CheckpointSaveError = err.Error()
	}
	log.Printf("trantor agent: session checkpoint %q turn %d not saved: %v", r.cfg.sessionCheckpointID, turn+1, err)
}

// recordNativeGoEdit runs once in the serial result-consumption loop. Only the
// registered native engine's result contributes: denied proposals cannot dilute
// the conflict rate used to decide whether another editing tool is worthwhile.
func (m *ArmMetrics) recordNativeGoEdit(tool, rawArgs, content string, result *abi.Result, denied bool) {
	if denied || tool != codetools.ToolEdit || result == nil || result.Meta["engine"] != codetools.EngineEdit {
		return
	}
	var args codetools.EditArgs
	dec := json.NewDecoder(bytes.NewBufferString(rawArgs))
	dec.DisallowUnknownFields()
	if dec.Decode(&args) != nil || args.Validate() != nil || !strings.HasSuffix(args.FilePath, ".go") {
		return
	}
	var extra any
	if dec.Decode(&extra) != io.EOF {
		return
	}
	m.GoEditCalls++
	var refusal struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if result.Status == abi.StatusError && json.Unmarshal([]byte(content), &refusal) == nil && refusal.Error.Code == codetools.CodeEditConflict {
		m.GoEditConflicts++
	}
	lines := strings.Split(args.OldString, "\n")
	if !strings.HasPrefix(lines[0], "func ") && !strings.HasPrefix(lines[0], "type ") {
		return
	}
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSuffix(lines[i], "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		if line == "}" {
			m.GoWholeDeclRewrites++
		}
		return
	}
}

// ---- measured continuation intent (trantor#13387) ----

const (
	continuationMaxTools   = 64    // bound on distinct tool identities remembered per run
	continuationMinWaitMS  = 1     // published ArrivingInMillis lower bound
	continuationMaxWaitMS  = 30000 // published ArrivingInMillis upper bound
	continuationMaxReceipt = 1     // a request with more receipts has an ambiguous owner
)

// continuationLifecycle is the retention seam of *radixkv.ScopedTree: the only
// authority that can activate or release a dormant native continuation handle.
type continuationLifecycle interface {
	ActivateContinuation(*radixkv.ContinuationHandle) error
	ReleaseContinuation(*radixkv.ContinuationHandle) error
}

type continuationTreeKey struct{}

// WithNativeContinuationTree binds the scoped tree that minted a request's
// native continuation handles to ctx. Without it the runner never observes
// admissions and publishes no continuation hint.
func WithNativeContinuationTree(ctx context.Context, tree continuationLifecycle) context.Context {
	if tree == nil {
		return ctx
	}
	return context.WithValue(ctx, continuationTreeKey{}, tree)
}

func continuationTreeFromContext(ctx context.Context) continuationLifecycle {
	tree, _ := ctx.Value(continuationTreeKey{}).(continuationLifecycle)
	return tree
}

// continuationHints is the bounded per-run join of measured tool waits (by tool
// name; arguments are never kept) and the latest witnessed native admission.
type continuationHints struct {
	mu      sync.Mutex
	waits   map[string]time.Duration
	receipt *NativeContinuationReceipt
}

// continuationWaitMeasurable reports whether one executed call is a successful,
// really-run tool whose monotonic duration is a wait measurement. Speculative
// commits and dedupe answers did not wait, and failures/denials are excluded.
func continuationWaitMeasurable(isErr bool, verdict *abi.Verdict, ev traceEvent, content string) bool {
	if isErr || isToolResultFailure(isErr, ev.Verdict, content) {
		return false
	}
	if verdict != nil && verdict.Kind != abi.VerdictAllow {
		return false
	}
	return ev.By != "streaming-fsm-speculative" && ev.By != "trantor-dedupe"
}

func (c *continuationHints) recordWait(tool string, d time.Duration) {
	if tool == "" {
		return
	}
	if d <= 0 {
		d = time.Nanosecond // a successful call took at least one clock tick
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, known := c.waits[tool]; !known && len(c.waits) >= continuationMaxTools {
		return
	}
	if c.waits == nil {
		c.waits = make(map[string]time.Duration)
	}
	c.waits[tool] = d
}

// waitMillis is the clamped last measured wait for tool; false on first use.
func (c *continuationHints) waitMillis(tool string) (int64, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	d, ok := c.waits[tool]
	if !ok {
		return 0, false
	}
	ms := (d + time.Millisecond - 1).Milliseconds()
	return min(max(ms, continuationMinWaitMS), continuationMaxWaitMS), true
}

func (c *continuationHints) criticalPathWaitMillis(calls []ToolCall) (int64, bool) {
	if len(calls) == 0 {
		return 0, false
	}
	var total int64
	for start := 0; start < len(calls); {
		end := start + 1
		if toolEffectFor(calls[start].Function.Name) == toolEffectSafe {
			for end < len(calls) && toolEffectFor(calls[end].Function.Name) == toolEffectSafe {
				end++
			}
			var segMax int64
			for i := start; i < end; i++ {
				ms, ok := c.waitMillis(calls[i].Function.Name)
				if !ok {
					return 0, false
				}
				if ms > segMax {
					segMax = ms
				}
			}
			total += segMax
		} else {
			ms, ok := c.waitMillis(calls[start].Function.Name)
			if !ok {
				return 0, false
			}
			total += ms
		}
		start = end
	}
	return min(max(total, continuationMinWaitMS), continuationMaxWaitMS), true
}

func (c *continuationHints) setReceipt(r *NativeContinuationReceipt) {
	c.mu.Lock()
	c.receipt = r
	c.mu.Unlock()
}

func (c *continuationHints) takeReceipt() *NativeContinuationReceipt {
	c.mu.Lock()
	defer c.mu.Unlock()
	r := c.receipt
	c.receipt = nil
	return r
}

// completeObservingContinuation runs one model request. A resumed request first
// clears any prior receipt; when ctx carries a scoped owner and a continuation
// tree it installs the #13386 observer, and keeps the receipt only when exactly
// one same-owner admission was witnessed and the request succeeded.
func (r *armRunner) completeObservingContinuation(ctx context.Context, planned []Message, sink StreamSink, opts []SampleOpt) (*Completion, error) {
	r.cont.setReceipt(nil)
	owner, scoped := prefixCacheIdentityFromContext(ctx)
	if !scoped || continuationTreeFromContext(ctx) == nil {
		return r.activePhaseComplete(ctx, planned, r.activeTools(), sink, opts...)
	}
	var mu sync.Mutex
	var seen []NativeContinuationReceipt
	obsCtx := WithNativeContinuationObserver(ctx, func(rc NativeContinuationReceipt) {
		mu.Lock()
		seen = append(seen, rc)
		mu.Unlock()
	})
	comp, err := r.activePhaseComplete(obsCtx, planned, r.activeTools(), sink, opts...)
	mu.Lock()
	defer mu.Unlock()
	if err == nil && ctx.Err() == nil && len(seen) == continuationMaxReceipt &&
		seen[0].Handle != nil && seen[0].Opaque != "" && seen[0].Owner == owner {
		rc := seen[0]
		r.cont.setReceipt(&rc)
	}
	return comp, err
}

// publishContinuation joins the measured wait and the admitted continuation
// identity into the turn's advisory intent for a single repeated tool, activates
// the dormant handle immediately before dispatch, and returns the cleanup that
// withdraws the hints and releases the handle on every exit. Anything short of
// both pieces of evidence, or a failed activation, publishes nothing.
func (r *armRunner) publishContinuation(ctx context.Context, ti *toolIntent, calls []ToolCall) func() {
	noop := func() {}
	rc := r.cont.takeReceipt()
	tree := continuationTreeFromContext(ctx)
	if ti == nil || tree == nil || rc == nil || len(calls) == 0 || ctx.Err() != nil {
		return noop
	}
	if owner, scoped := prefixCacheIdentityFromContext(ctx); !scoped || owner != rc.Owner {
		return noop
	}
	ms, measured := r.cont.criticalPathWaitMillis(calls)
	if !measured {
		return noop
	}
	if err := tree.ActivateContinuation(rc.Handle); err != nil {
		return noop // advisory: the tool runs exactly as before
	}
	hint := session.TurnIntent{Prefix: rc.Opaque, ArrivingInMillis: ms}
	owned := ti.swap(func(in *session.TurnIntent) bool {
		if in.Prefix != "" || in.ArrivingInMillis > 0 {
			return false
		}
		in.Prefix, in.ArrivingInMillis = hint.Prefix, hint.ArrivingInMillis
		return true
	})
	return func() {
		if owned {
			ti.swap(func(in *session.TurnIntent) bool {
				if in.Prefix != hint.Prefix || in.ArrivingInMillis != hint.ArrivingInMillis {
					return false
				}
				in.Prefix, in.ArrivingInMillis = "", 0
				return true
			})
		}
		_ = tree.ReleaseContinuation(rc.Handle)
	}
}
