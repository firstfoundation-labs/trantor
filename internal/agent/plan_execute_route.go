package agent

import (
	"context"
	"fmt"

	"firstfoundation.si/trantor/internal/modelroute"
)

type PhaseTurnContext struct {
	Turn                     int
	CurrentPhase             modelroute.RunPhase
	Task                     string
	Messages                 []Message
	LastAssistantHadTools    bool
	LastToolCallCount        int
	ConsecutiveToolTurns     int
	ConsecutiveTextOnlyTurns int
}

type PhaseClassifierFunc func(PhaseTurnContext) modelroute.PhaseSignal

func DefaultDualPhaseClassifier(ctx PhaseTurnContext) modelroute.PhaseSignal {
	if ctx.Turn == 0 {
		return modelroute.PhaseSignal{
			DesiredPhase: ctx.CurrentPhase,
			Reason:       "initial_turn",
		}
	}
	if ctx.LastAssistantHadTools {
		if ctx.CurrentPhase == modelroute.PhaseExecute {
			return modelroute.PhaseSignal{
				DesiredPhase:     modelroute.PhaseExecute,
				MidExecutionLoop: true,
				ExecutionBurst:   ctx.LastToolCallCount >= 2,
				Reason:           "mid_execution_loop",
			}
		}
		return modelroute.PhaseSignal{
			DesiredPhase:     modelroute.PhaseExecute,
			ExplicitBoundary: true,
			ExecutionBurst:   ctx.LastToolCallCount >= 2,
			Reason:           "plan_to_execute_boundary",
		}
	}
	if ctx.CurrentPhase == modelroute.PhaseExecute {
		return modelroute.PhaseSignal{
			DesiredPhase:     modelroute.PhasePlan,
			ExplicitBoundary: true,
			Reason:           "execute_wave_complete",
		}
	}
	return modelroute.PhaseSignal{
		DesiredPhase:     modelroute.PhasePlan,
		ExplicitBoundary: true,
		Reason:           "plan_continuation",
	}
}

type DualPhaseRoutingConfig struct {
	Policy         modelroute.DualPhaseConfig
	Router         *modelroute.DualPhaseRouter
	PlanPlanner    Planner
	ExecutePlanner Planner
	Classifier     PhaseClassifierFunc
	OnDecision     func(modelroute.PhaseDecision)
}

func WithDualPhaseRouting(cfg DualPhaseRoutingConfig) RunOption {
	return func(c *runConfig) {
		cp := cfg
		c.dualPhase = &cp
	}
}

type dualPhaseState struct {
	cfg                      DualPhaseRoutingConfig
	router                   *modelroute.DualPhaseRouter
	lastAssistantHadTools    bool
	lastToolCallCount        int
	consecutiveToolTurns     int
	consecutiveTextOnlyTurns int
	lastDecision             modelroute.PhaseDecision
}

func newDualPhaseState(cfg *DualPhaseRoutingConfig) (*dualPhaseState, error) {
	if cfg == nil {
		return nil, nil
	}
	router := cfg.Router
	if router == nil {
		var err error
		router, err = modelroute.NewDualPhaseRouter(cfg.Policy)
		if err != nil {
			return nil, fmt.Errorf("dual-phase routing: %w", err)
		}
	}
	return &dualPhaseState{
		cfg:    *cfg,
		router: router,
	}, nil
}

func (r *armRunner) evaluateDualPhase(turn int) {
	if r.dualPhase == nil || r.dualPhase.router == nil {
		return
	}
	dp := r.dualPhase
	classifier := dp.cfg.Classifier
	if classifier == nil {
		classifier = DefaultDualPhaseClassifier
	}
	sig := classifier(PhaseTurnContext{
		Turn:                     turn,
		CurrentPhase:             dp.router.CurrentPhase(),
		Task:                     r.task,
		Messages:                 r.messages,
		LastAssistantHadTools:    dp.lastAssistantHadTools,
		LastToolCallCount:        dp.lastToolCallCount,
		ConsecutiveToolTurns:     dp.consecutiveToolTurns,
		ConsecutiveTextOnlyTurns: dp.consecutiveTextOnlyTurns,
	})
	dec := dp.router.Decide(turn, sig)
	dp.lastDecision = dec
	if dec.Endpoint.Model != "" {
		r.model = dec.Endpoint.Model
	}
	if r.metrics != nil {
		r.metrics.ModelSwitches = dec.SwitchesUsed
		r.metrics.KVPrefixResets = dec.PrefixResetsUsed
		r.metrics.FinalPhase = string(dec.Phase)
	}
	if dec.Switched && r.cfg != nil {
		r.cfg.emitProgress(ProgressEvent{
			Kind:    ProgressPhaseSwitch,
			Turn:    turn + 1,
			Reason:  dec.Reason,
			Summary: fmt.Sprintf("%s->%s (%s)", dec.PreviousPhase, dec.Phase, dec.Endpoint.Model),
		})
	}
	if dp.cfg.OnDecision != nil {
		dp.cfg.OnDecision(dec)
	}
}

func (r *armRunner) observeDualPhaseTurnEnd(asst Message) {
	if r.dualPhase == nil {
		return
	}
	n := len(asst.ToolCalls)
	r.dualPhase.lastToolCallCount = n
	if n > 0 {
		r.dualPhase.lastAssistantHadTools = true
		r.dualPhase.consecutiveToolTurns++
		r.dualPhase.consecutiveTextOnlyTurns = 0
		return
	}
	r.dualPhase.lastAssistantHadTools = false
	r.dualPhase.consecutiveToolTurns = 0
	r.dualPhase.consecutiveTextOnlyTurns++
}

func (r *armRunner) activePhaseComplete(ctx context.Context, planned []Message, tools []ToolDef, sink StreamSink, opts ...SampleOpt) (*Completion, error) {
	if r.dualPhase != nil && r.dualPhase.router != nil {
		var p Planner
		switch r.dualPhase.router.CurrentPhase() {
		case modelroute.PhasePlan:
			p = r.dualPhase.cfg.PlanPlanner
		case modelroute.PhaseExecute:
			p = r.dualPhase.cfg.ExecutePlanner
		}
		if p != nil {
			if r.stream {
				if sp, ok := p.(StreamingPlanner); ok && sp.StreamingSupported() {
					return sp.CompleteStream(ctx, sink, planned, tools, opts...)
				}
			}
			return p.Complete(ctx, planned, tools, opts...)
		}
	}
	return r.complete(ctx, planned, tools, sink, opts...)
}
