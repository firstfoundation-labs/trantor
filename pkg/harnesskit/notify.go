package harnesskit

import (
	"errors"
	"fmt"
	"strings"
	"time"
)

type WakeupKind string

const (
	WakeupCompleted WakeupKind = "completed"
	WakeupFailed    WakeupKind = "failed"
	WakeupHeartbeat WakeupKind = "heartbeat"
	WakeupBlocked   WakeupKind = "blocked"
	WakeupCanceled  WakeupKind = "canceled"
	WakeupTimeout   WakeupKind = "timeout"
)

func (k WakeupKind) IsValid() bool {
	switch k {
	case WakeupCompleted, WakeupFailed, WakeupHeartbeat, WakeupBlocked, WakeupCanceled, WakeupTimeout:
		return true
	default:
		return false
	}
}

type TimeoutAction string

const (
	TimeoutActionAbstain  TimeoutAction = "abstain"
	TimeoutActionCancel   TimeoutAction = "cancel"
	TimeoutActionEscalate TimeoutAction = "escalate"
	TimeoutActionFail     TimeoutAction = "fail"
)

func (a TimeoutAction) IsValid() bool {
	switch a {
	case TimeoutActionAbstain, TimeoutActionCancel, TimeoutActionEscalate, TimeoutActionFail:
		return true
	default:
		return false
	}
}

type WakeupEvent struct {
	Kind        WakeupKind `json:"kind"`
	SourceID    string     `json:"source_id"`
	Seq         uint64     `json:"seq"`
	State       string     `json:"state,omitempty"`
	Summary     string     `json:"summary,omitempty"`
	ReceiptPath string     `json:"receipt_path,omitempty"`
	Timestamp   time.Time  `json:"timestamp"`
}

func (e WakeupEvent) Validate() error {
	if !e.Kind.IsValid() {
		return &Error{Code: CodeInvalid, Op: "wakeup_event.validate", Err: fmt.Errorf("invalid wakeup kind %q", e.Kind)}
	}
	if strings.TrimSpace(e.SourceID) == "" {
		return &Error{Code: CodeInvalid, Op: "wakeup_event.validate", Err: errors.New("source_id is required")}
	}
	if e.Timestamp.IsZero() {
		return &Error{Code: CodeInvalid, Op: "wakeup_event.validate", Err: errors.New("timestamp is required")}
	}
	return nil
}

type HeartbeatPulse struct {
	PID          int       `json:"pid"`
	Phase        string    `json:"phase,omitempty"`
	ElapsedMs    int64     `json:"elapsed_ms"`
	StdoutBytes  int64     `json:"stdout_bytes,omitempty"`
	LastOutputAt time.Time `json:"last_output_at,omitempty"`
	BlockedOn    string    `json:"blocked_on,omitempty"`
	Seq          uint64    `json:"seq"`
	Timestamp    time.Time `json:"timestamp"`
}

func (p HeartbeatPulse) Validate() error {
	if p.PID < 0 {
		return &Error{Code: CodeInvalid, Op: "heartbeat_pulse.validate", Err: fmt.Errorf("pid cannot be negative: %d", p.PID)}
	}
	if p.ElapsedMs < 0 {
		return &Error{Code: CodeInvalid, Op: "heartbeat_pulse.validate", Err: fmt.Errorf("elapsed_ms cannot be negative: %d", p.ElapsedMs)}
	}
	if p.StdoutBytes < 0 {
		return &Error{Code: CodeInvalid, Op: "heartbeat_pulse.validate", Err: fmt.Errorf("stdout_bytes cannot be negative: %d", p.StdoutBytes)}
	}
	if p.Timestamp.IsZero() {
		return &Error{Code: CodeInvalid, Op: "heartbeat_pulse.validate", Err: errors.New("timestamp is required")}
	}
	return nil
}

type BoundedWaitPolicy struct {
	SoftProbeInterval   time.Duration `json:"soft_probe_interval"`
	HardDeadline        time.Duration `json:"hard_deadline"`
	MaxMissedHeartbeats int           `json:"max_missed_heartbeats"`
	OnTimeout           TimeoutAction `json:"on_timeout,omitempty"`
}

func (p BoundedWaitPolicy) Validate() error {
	if p.SoftProbeInterval <= 0 {
		return &Error{Code: CodeInvalid, Op: "bounded_wait_policy.validate", Err: fmt.Errorf("soft_probe_interval must be positive: %v", p.SoftProbeInterval)}
	}
	if p.HardDeadline <= 0 {
		return &Error{Code: CodeInvalid, Op: "bounded_wait_policy.validate", Err: fmt.Errorf("hard_deadline must be positive: %v", p.HardDeadline)}
	}
	if p.HardDeadline < p.SoftProbeInterval {
		return &Error{Code: CodeInvalid, Op: "bounded_wait_policy.validate", Err: fmt.Errorf("hard_deadline (%v) cannot be less than soft_probe_interval (%v)", p.HardDeadline, p.SoftProbeInterval)}
	}
	if p.MaxMissedHeartbeats <= 0 {
		return &Error{Code: CodeInvalid, Op: "bounded_wait_policy.validate", Err: fmt.Errorf("max_missed_heartbeats must be positive: %d", p.MaxMissedHeartbeats)}
	}
	if p.OnTimeout != "" && !p.OnTimeout.IsValid() {
		return &Error{Code: CodeInvalid, Op: "bounded_wait_policy.validate", Err: fmt.Errorf("invalid on_timeout action %q", p.OnTimeout)}
	}
	return nil
}

// IsStale reports whether lastPulse exceeded the allowed missed-heartbeat window as of now.
func (p BoundedWaitPolicy) IsStale(now time.Time, lastPulse HeartbeatPulse) bool {
	if lastPulse.Timestamp.IsZero() {
		return true
	}
	if p.SoftProbeInterval <= 0 || p.MaxMissedHeartbeats <= 0 {
		return false
	}
	elapsed := now.Sub(lastPulse.Timestamp)
	if elapsed <= 0 {
		return false
	}
	window := p.SoftProbeInterval * time.Duration(p.MaxMissedHeartbeats)
	if p.HardDeadline > 0 && p.HardDeadline < window {
		window = p.HardDeadline
	}
	return elapsed > window
}
