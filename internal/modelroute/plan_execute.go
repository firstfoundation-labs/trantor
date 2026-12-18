package modelroute

import (
	"fmt"
	"sync"
)

type RunPhase string

const (
	PhasePlan    RunPhase = "plan"
	PhaseExecute RunPhase = "execute"
)

func (p RunPhase) Valid() bool {
	return p == PhasePlan || p == PhaseExecute
}

const (
	ReasonPhaseUnchanged          = "phase_unchanged"
	ReasonPhaseSwitched           = "phase_switched"
	ReasonMidLoopSticky           = "mid_loop_sticky"
	ReasonBoundaryRequired        = "boundary_required"
	ReasonHysteresisDwellHold     = "hysteresis_dwell_hold"
	ReasonHysteresisConfirmHold   = "hysteresis_confirm_hold"
	ReasonSwitchBudgetExhausted   = "switch_budget_exhausted"
	ReasonKVPrefixBudgetExhausted = "kv_prefix_budget_exhausted"
)

type PhaseHysteresis struct {
	MinPhaseDwellTurns       int  `json:"min_phase_dwell_turns"`
	CooldownTurnsAfterSwitch int  `json:"cooldown_turns_after_switch"`
	ConfirmSignalsRequired   int  `json:"confirm_signals_required"`
	RequireExplicitBoundary  bool `json:"require_explicit_boundary"`
}

type KVPrefixSwitchBudget struct {
	MaxSwitches     int `json:"max_switches"`
	MaxPrefixResets int `json:"max_prefix_resets"`
}

type DualPhaseConfig struct {
	PlanEndpoint    Endpoint             `json:"plan_endpoint"`
	ExecuteEndpoint Endpoint             `json:"execute_endpoint"`
	InitialPhase    RunPhase             `json:"initial_phase"`
	Hysteresis      PhaseHysteresis      `json:"hysteresis"`
	Budget          KVPrefixSwitchBudget `json:"budget"`
}

func DefaultDualPhaseConfig(planEndpoint, executeEndpoint Endpoint) DualPhaseConfig {
	return DualPhaseConfig{
		PlanEndpoint:    planEndpoint,
		ExecuteEndpoint: executeEndpoint,
		InitialPhase:    PhasePlan,
		Hysteresis: PhaseHysteresis{
			MinPhaseDwellTurns:       2,
			CooldownTurnsAfterSwitch: 2,
			ConfirmSignalsRequired:   1,
			RequireExplicitBoundary:  true,
		},
		Budget: KVPrefixSwitchBudget{
			MaxSwitches:     4,
			MaxPrefixResets: 2,
		},
	}
}

func (c DualPhaseConfig) Validate() error {
	if err := c.PlanEndpoint.Validate(); err != nil {
		return fmt.Errorf("plan endpoint: %w", err)
	}
	if err := c.ExecuteEndpoint.Validate(); err != nil {
		return fmt.Errorf("execute endpoint: %w", err)
	}
	if !c.InitialPhase.Valid() {
		return fmt.Errorf("modelroute: invalid initial phase %q", c.InitialPhase)
	}
	if c.Hysteresis.MinPhaseDwellTurns < 0 {
		return fmt.Errorf("modelroute: min_phase_dwell_turns must be non-negative (%d)", c.Hysteresis.MinPhaseDwellTurns)
	}
	if c.Hysteresis.CooldownTurnsAfterSwitch < 0 {
		return fmt.Errorf("modelroute: cooldown_turns_after_switch must be non-negative (%d)", c.Hysteresis.CooldownTurnsAfterSwitch)
	}
	if c.Hysteresis.ConfirmSignalsRequired < 0 {
		return fmt.Errorf("modelroute: confirm_signals_required must be non-negative (%d)", c.Hysteresis.ConfirmSignalsRequired)
	}
	if c.Budget.MaxSwitches < 0 {
		return fmt.Errorf("modelroute: max_switches must be non-negative (%d)", c.Budget.MaxSwitches)
	}
	if c.Budget.MaxPrefixResets < 0 {
		return fmt.Errorf("modelroute: max_prefix_resets must be non-negative (%d)", c.Budget.MaxPrefixResets)
	}
	return nil
}

type PhaseSignal struct {
	DesiredPhase     RunPhase `json:"desired_phase"`
	ExplicitBoundary bool     `json:"explicit_boundary,omitempty"`
	MidExecutionLoop bool     `json:"mid_execution_loop,omitempty"`
	ExecutionBurst   bool     `json:"execution_burst,omitempty"`
	Reason           string   `json:"reason,omitempty"`
}

type PhaseDecision struct {
	Turn                  int            `json:"turn"`
	Phase                 RunPhase       `json:"phase"`
	PreviousPhase         RunPhase       `json:"previous_phase"`
	Endpoint              Endpoint       `json:"endpoint"`
	Switched              bool           `json:"switched"`
	Witness               *SwitchWitness `json:"witness,omitempty"`
	Reason                string         `json:"reason"`
	DelegateToSubagent    bool           `json:"delegate_to_subagent,omitempty"`
	SubagentEndpoint      *Endpoint      `json:"subagent_endpoint,omitempty"`
	SwitchesUsed          int            `json:"switches_used"`
	SwitchesRemaining     int            `json:"switches_remaining"`
	PrefixResetsUsed      int            `json:"prefix_resets_used"`
	PrefixResetsRemaining int            `json:"prefix_resets_remaining"`
}

type PhaseTransitionRecord struct {
	Turn      int            `json:"turn"`
	FromPhase RunPhase       `json:"from_phase"`
	ToPhase   RunPhase       `json:"to_phase"`
	Admitted  bool           `json:"admitted"`
	Reason    string         `json:"reason"`
	Witness   *SwitchWitness `json:"witness,omitempty"`
}

type DualPhaseRouter struct {
	mu               sync.Mutex
	cfg              DualPhaseConfig
	phase            RunPhase
	turnsInPhase     int
	lastSwitchTurn   int
	pendingPhase     RunPhase
	pendingCount     int
	switchesUsed     int
	prefixResetsUsed int
	history          []PhaseTransitionRecord
}

func NewDualPhaseRouter(cfg DualPhaseConfig) (*DualPhaseRouter, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &DualPhaseRouter{
		cfg:            cfg,
		phase:          cfg.InitialPhase,
		lastSwitchTurn: -1,
	}, nil
}

func (r *DualPhaseRouter) endpointForLocked(phase RunPhase) Endpoint {
	if phase == PhaseExecute {
		return r.cfg.ExecuteEndpoint
	}
	return r.cfg.PlanEndpoint
}

func (r *DualPhaseRouter) switchesRemainingLocked() int {
	rem := r.cfg.Budget.MaxSwitches - r.switchesUsed
	if rem < 0 {
		return 0
	}
	return rem
}

func (r *DualPhaseRouter) prefixResetsRemainingLocked() int {
	rem := r.cfg.Budget.MaxPrefixResets - r.prefixResetsUsed
	if rem < 0 {
		return 0
	}
	return rem
}

func (r *DualPhaseRouter) holdDecisionLocked(turn int, reason string, delegate bool) PhaseDecision {
	dec := PhaseDecision{
		Turn:                  turn,
		Phase:                 r.phase,
		PreviousPhase:         r.phase,
		Endpoint:              r.endpointForLocked(r.phase),
		Switched:              false,
		Reason:                reason,
		DelegateToSubagent:    delegate,
		SwitchesUsed:          r.switchesUsed,
		SwitchesRemaining:     r.switchesRemainingLocked(),
		PrefixResetsUsed:      r.prefixResetsUsed,
		PrefixResetsRemaining: r.prefixResetsRemainingLocked(),
	}
	if delegate {
		execEp := r.cfg.ExecuteEndpoint
		dec.SubagentEndpoint = &execEp
	}
	return dec
}

func (r *DualPhaseRouter) Decide(turn int, sig PhaseSignal) PhaseDecision {
	r.mu.Lock()
	defer r.mu.Unlock()

	if sig.DesiredPhase == "" || sig.DesiredPhase == r.phase || !sig.DesiredPhase.Valid() {
		r.pendingPhase = ""
		r.pendingCount = 0
		r.turnsInPhase++
		delegate := sig.ExecutionBurst && r.phase == PhasePlan
		return r.holdDecisionLocked(turn, ReasonPhaseUnchanged, delegate)
	}

	if sig.MidExecutionLoop {
		r.pendingPhase = ""
		r.pendingCount = 0
		r.turnsInPhase++
		return r.holdDecisionLocked(turn, ReasonMidLoopSticky, sig.ExecutionBurst)
	}

	if r.cfg.Hysteresis.RequireExplicitBoundary && !sig.ExplicitBoundary {
		r.pendingPhase = ""
		r.pendingCount = 0
		r.turnsInPhase++
		return r.holdDecisionLocked(turn, ReasonBoundaryRequired, sig.ExecutionBurst)
	}

	if r.turnsInPhase < r.cfg.Hysteresis.MinPhaseDwellTurns ||
		(r.lastSwitchTurn >= 0 && turn-r.lastSwitchTurn < r.cfg.Hysteresis.CooldownTurnsAfterSwitch) {
		r.pendingPhase = ""
		r.pendingCount = 0
		r.turnsInPhase++
		return r.holdDecisionLocked(turn, ReasonHysteresisDwellHold, sig.ExecutionBurst)
	}

	confirmReq := r.cfg.Hysteresis.ConfirmSignalsRequired
	if confirmReq <= 0 {
		confirmReq = 1
	}
	if r.pendingPhase == sig.DesiredPhase {
		r.pendingCount++
	} else {
		r.pendingPhase = sig.DesiredPhase
		r.pendingCount = 1
	}
	if r.pendingCount < confirmReq {
		r.turnsInPhase++
		return r.holdDecisionLocked(turn, ReasonHysteresisConfirmHold, sig.ExecutionBurst)
	}

	fromPhase := r.phase
	fromEp := r.endpointForLocked(fromPhase)
	toEp := r.endpointForLocked(sig.DesiredPhase)
	w := WitnessSwitch(fromEp, toEp)

	if r.switchesUsed >= r.cfg.Budget.MaxSwitches {
		wCopy := w
		r.history = append(r.history, PhaseTransitionRecord{
			Turn:      turn,
			FromPhase: fromPhase,
			ToPhase:   sig.DesiredPhase,
			Admitted:  false,
			Reason:    ReasonSwitchBudgetExhausted,
			Witness:   &wCopy,
		})
		r.pendingPhase = ""
		r.pendingCount = 0
		r.turnsInPhase++
		return r.holdDecisionLocked(turn, ReasonSwitchBudgetExhausted, sig.ExecutionBurst)
	}

	if w.Prefix == PrefixReset && r.prefixResetsUsed >= r.cfg.Budget.MaxPrefixResets {
		wCopy := w
		r.history = append(r.history, PhaseTransitionRecord{
			Turn:      turn,
			FromPhase: fromPhase,
			ToPhase:   sig.DesiredPhase,
			Admitted:  false,
			Reason:    ReasonKVPrefixBudgetExhausted,
			Witness:   &wCopy,
		})
		r.pendingPhase = ""
		r.pendingCount = 0
		r.turnsInPhase++
		return r.holdDecisionLocked(turn, ReasonKVPrefixBudgetExhausted, sig.ExecutionBurst)
	}

	r.phase = sig.DesiredPhase
	r.turnsInPhase = 1
	r.lastSwitchTurn = turn
	r.switchesUsed++
	if w.Prefix == PrefixReset {
		r.prefixResetsUsed++
	}
	r.pendingPhase = ""
	r.pendingCount = 0

	wRec := w
	r.history = append(r.history, PhaseTransitionRecord{
		Turn:      turn,
		FromPhase: fromPhase,
		ToPhase:   r.phase,
		Admitted:  true,
		Reason:    ReasonPhaseSwitched,
		Witness:   &wRec,
	})

	wDec := w
	return PhaseDecision{
		Turn:                  turn,
		Phase:                 r.phase,
		PreviousPhase:         fromPhase,
		Endpoint:              toEp,
		Switched:              true,
		Witness:               &wDec,
		Reason:                ReasonPhaseSwitched,
		SwitchesUsed:          r.switchesUsed,
		SwitchesRemaining:     r.switchesRemainingLocked(),
		PrefixResetsUsed:      r.prefixResetsUsed,
		PrefixResetsRemaining: r.prefixResetsRemainingLocked(),
	}
}

func (r *DualPhaseRouter) CurrentPhase() RunPhase {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.phase
}

func (r *DualPhaseRouter) ActiveEndpoint() Endpoint {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.endpointForLocked(r.phase)
}

func (r *DualPhaseRouter) History() []PhaseTransitionRecord {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.history) == 0 {
		return nil
	}
	out := make([]PhaseTransitionRecord, len(r.history))
	for i, rec := range r.history {
		if rec.Witness != nil {
			wCopy := *rec.Witness
			rec.Witness = &wCopy
		}
		out[i] = rec
	}
	return out
}

func (r *DualPhaseRouter) Counters() (switchesUsed, prefixResetsUsed int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.switchesUsed, r.prefixResetsUsed
}
