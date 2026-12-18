package agent

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"firstfoundation.si/trantor/pkg/harnesskit"
)

// MinSubagentTimeoutMs enforces a sane minimum timeout floor for subagents (60 seconds).
const MinSubagentTimeoutMs = 60000

// DefaultMaxThreads is the default maximum thread limit preventing thread exhaustion.
const DefaultMaxThreads = 16

// Subagent thread tracking states.
const (
	SubagentStateRunning   = "running"
	SubagentStateCompleted = "completed"
	SubagentStateFailed    = "failed"
	SubagentStateTimedOut  = "timed_out"
	// SubagentStateAbandoned means tracking ended without an execution outcome.
	SubagentStateAbandoned = "abandoned"
)

// ErrSubagentAbandoned reports observer teardown, not executor cancellation.
var ErrSubagentAbandoned = errors.New("parent teardown abandoned subagent tracking; execution outcome unknown")

// ClampWaitTimeout clamps timeoutMs to >= MinSubagentTimeoutMs (or default 60s if <= 0).
func ClampWaitTimeout(timeoutMs int) int {
	if timeoutMs < MinSubagentTimeoutMs {
		return MinSubagentTimeoutMs
	}
	return timeoutMs
}

// GoalDescriptor represents the goal state projected from a parent session.
type GoalDescriptor struct {
	GoalID          string    `json:"goal_id"`
	Description     string    `json:"description"`
	ReadOnly        bool      `json:"read_only"`
	ProjectedAt     time.Time `json:"projected_at"`
	ParentSessionID string    `json:"parent_session_id"`
}

// SubagentThread represents an individual subagent thread and its lifecycle.
// CompletedAt is the terminal tracking time; abandonment does not prove that
// execution ended at that time.
type SubagentThread struct {
	ID              string                     `json:"id"`
	ParentSessionID string                     `json:"parent_session_id"`
	State           string                     `json:"state"`
	CreatedAt       time.Time                  `json:"created_at"`
	CompletedAt     time.Time                  `json:"completed_at,omitempty"`
	ExitErr         error                      `json:"exit_err,omitempty"`
	ProjectedGoal   *GoalDescriptor            `json:"projected_goal,omitempty"`
	LastPulse       *harnesskit.HeartbeatPulse `json:"last_pulse,omitempty"`

	done      chan struct{}
	closeOnce sync.Once
}

type SubagentSupervisor struct {
	mu             sync.RWMutex
	MaxThreadLimit int
	active         map[string]*SubagentThread
	completed      map[string]*SubagentThread
}

// NewSubagentSupervisor creates a new SubagentSupervisor with a max active thread limit.
func NewSubagentSupervisor(maxThreads int) *SubagentSupervisor {
	if maxThreads <= 0 {
		maxThreads = DefaultMaxThreads
	}
	return &SubagentSupervisor{
		MaxThreadLimit: maxThreads,
		active:         make(map[string]*SubagentThread),
		completed:      make(map[string]*SubagentThread),
	}
}

// Spawn starts tracking a new subagent thread.
// It checks if active thread limit is reached; if so, triggers proactive reaping of any completed threads first.
// If still saturated, returns error "collab spawn failed: agent thread limit reached".
// It projects the parent goal as a read-only snapshot into the child (ReadOnly: true).
func (s *SubagentSupervisor) Spawn(parentSessionID, subagentID string, parentGoal *GoalDescriptor) (*SubagentThread, error) {
	if subagentID == "" {
		return nil, errors.New("subagent ID cannot be empty")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.active) >= s.MaxThreadLimit {
		s.autoReapLocked()
	}
	if len(s.active) >= s.MaxThreadLimit {
		return nil, errors.New("collab spawn failed: agent thread limit reached")
	}

	if _, exists := s.active[subagentID]; exists {
		return nil, fmt.Errorf("subagent %q is already running", subagentID)
	}
	delete(s.completed, subagentID)

	var projected *GoalDescriptor
	if parentGoal != nil {
		projected = &GoalDescriptor{
			GoalID:          parentGoal.GoalID,
			Description:     parentGoal.Description,
			ReadOnly:        true,
			ProjectedAt:     time.Now().UTC(),
			ParentSessionID: parentSessionID,
		}
	}

	thread := &SubagentThread{
		ID:              subagentID,
		ParentSessionID: parentSessionID,
		State:           SubagentStateRunning,
		CreatedAt:       time.Now().UTC(),
		ProjectedGoal:   projected,
		done:            make(chan struct{}),
	}

	s.active[subagentID] = thread
	return thread, nil
}

// Wait blocks until the specified subagent completes, fails, times out, or is abandoned.
// Clamps requested timeoutMs to >= 60,000ms using ClampWaitTimeout.
func (s *SubagentSupervisor) Wait(subagentID string, timeoutMs int) (*SubagentThread, error) {
	clampedTimeout := ClampWaitTimeout(timeoutMs)

	s.mu.Lock()
	thread, ok := s.active[subagentID]
	if !ok {
		thread, ok = s.completed[subagentID]
	}
	if !ok {
		s.mu.Unlock()
		return nil, fmt.Errorf("subagent %q not found", subagentID)
	}

	if thread.State != SubagentStateRunning {
		s.mu.Unlock()
		return thread, thread.ExitErr
	}
	done := thread.done
	s.mu.Unlock()

	select {
	case <-done:
		s.mu.RLock()
		defer s.mu.RUnlock()
		return thread, thread.ExitErr
	case <-time.After(time.Duration(clampedTimeout) * time.Millisecond):
		s.mu.Lock()
		defer s.mu.Unlock()
		if thread.State == SubagentStateRunning {
			thread.State = SubagentStateTimedOut
			thread.CompletedAt = time.Now().UTC()
			thread.ExitErr = fmt.Errorf("subagent %q timed out after %dms", subagentID, clampedTimeout)
			thread.closeOnce.Do(func() {
				close(thread.done)
			})
		}
		return thread, thread.ExitErr
	}
}

func (s *SubagentSupervisor) RecordHeartbeat(subagentID string, pulse harnesskit.HeartbeatPulse) error {
	if err := pulse.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	thread, ok := s.active[subagentID]
	if !ok {
		thread, ok = s.completed[subagentID]
	}
	if !ok {
		return fmt.Errorf("subagent %q not found", subagentID)
	}
	p := pulse
	thread.LastPulse = &p
	return nil
}

func wakeupEventForSubagent(thread *SubagentThread, now time.Time) harnesskit.WakeupEvent {
	kind := harnesskit.WakeupBlocked
	switch thread.State {
	case SubagentStateCompleted:
		kind = harnesskit.WakeupCompleted
	case SubagentStateFailed:
		kind = harnesskit.WakeupFailed
	case SubagentStateTimedOut:
		kind = harnesskit.WakeupTimeout
	case SubagentStateAbandoned:
		kind = harnesskit.WakeupCanceled
	}
	var seq uint64
	if thread.LastPulse != nil {
		seq = thread.LastPulse.Seq
	}
	var summary string
	if thread.ExitErr != nil {
		summary = thread.ExitErr.Error()
	}
	return harnesskit.WakeupEvent{
		Kind:      kind,
		SourceID:  thread.ID,
		Seq:       seq,
		State:     thread.State,
		Summary:   summary,
		Timestamp: now,
	}
}

func (s *SubagentSupervisor) WaitBounded(ctx context.Context, subagentID string, policy harnesskit.BoundedWaitPolicy) (*SubagentThread, harnesskit.WakeupEvent, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := policy.Validate(); err != nil {
		return nil, harnesskit.WakeupEvent{}, err
	}

	s.mu.Lock()
	thread, ok := s.active[subagentID]
	if !ok {
		thread, ok = s.completed[subagentID]
	}
	if !ok {
		s.mu.Unlock()
		return nil, harnesskit.WakeupEvent{}, fmt.Errorf("subagent %q not found", subagentID)
	}
	if thread.State != SubagentStateRunning {
		ev := wakeupEventForSubagent(thread, time.Now().UTC())
		exitErr := thread.ExitErr
		s.mu.Unlock()
		return thread, ev, exitErr
	}
	done := thread.done
	s.mu.Unlock()

	deadline := time.NewTimer(policy.HardDeadline)
	defer deadline.Stop()
	probe := time.NewTicker(policy.SoftProbeInterval)
	defer probe.Stop()

	for {
		select {
		case <-done:
			s.mu.RLock()
			ev := wakeupEventForSubagent(thread, time.Now().UTC())
			exitErr := thread.ExitErr
			s.mu.RUnlock()
			return thread, ev, exitErr
		case <-probe.C:
			s.mu.RLock()
			if thread.State != SubagentStateRunning {
				ev := wakeupEventForSubagent(thread, time.Now().UTC())
				exitErr := thread.ExitErr
				s.mu.RUnlock()
				return thread, ev, exitErr
			}
			var lastPulse harnesskit.HeartbeatPulse
			if thread.LastPulse != nil {
				lastPulse = *thread.LastPulse
			} else {
				lastPulse = harnesskit.HeartbeatPulse{Timestamp: thread.CreatedAt}
			}
			now := time.Now().UTC()
			stale := policy.IsStale(now, lastPulse)
			seq := lastPulse.Seq
			state := thread.State
			s.mu.RUnlock()
			if stale {
				err := fmt.Errorf("subagent %q heartbeat stale", subagentID)
				ev := harnesskit.WakeupEvent{
					Kind:      harnesskit.WakeupBlocked,
					SourceID:  subagentID,
					Seq:       seq,
					State:     state,
					Summary:   err.Error(),
					Timestamp: now,
				}
				return thread, ev, err
			}
		case <-deadline.C:
			now := time.Now().UTC()
			s.mu.Lock()
			if thread.State == SubagentStateRunning {
				thread.State = SubagentStateTimedOut
				thread.CompletedAt = now
				thread.ExitErr = fmt.Errorf("subagent %q timed out after %v", subagentID, policy.HardDeadline)
				thread.closeOnce.Do(func() {
					close(thread.done)
				})
			}
			ev := wakeupEventForSubagent(thread, now)
			exitErr := thread.ExitErr
			s.mu.Unlock()
			return thread, ev, exitErr
		case <-ctx.Done():
			now := time.Now().UTC()
			s.mu.RLock()
			var seq uint64
			if thread.LastPulse != nil {
				seq = thread.LastPulse.Seq
			}
			state := thread.State
			s.mu.RUnlock()
			ev := harnesskit.WakeupEvent{
				Kind:      harnesskit.WakeupCanceled,
				SourceID:  subagentID,
				Seq:       seq,
				State:     state,
				Summary:   ctx.Err().Error(),
				Timestamp: now,
			}
			return thread, ev, ctx.Err()
		}
	}
}

// Complete marks the subagent completed or failed.
func (s *SubagentSupervisor) Complete(subagentID string, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	thread, ok := s.active[subagentID]
	if !ok {
		thread, ok = s.completed[subagentID]
	}
	if !ok {
		return
	}

	if thread.State == SubagentStateRunning {
		if err != nil {
			thread.State = SubagentStateFailed
			thread.ExitErr = err
		} else {
			thread.State = SubagentStateCompleted
		}
		thread.CompletedAt = time.Now().UTC()
		thread.closeOnce.Do(func() {
			close(thread.done)
		})
	}
}

// AutoReap automatically cleans up/reaps finished subagents, freeing active thread slots.
func (s *SubagentSupervisor) AutoReap() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.autoReapLocked()
}

func (s *SubagentSupervisor) autoReapLocked() {
	for id, thread := range s.active {
		if thread.State != SubagentStateRunning {
			delete(s.active, id)
			s.completed[id] = thread
		}
	}
}

// TeardownParent reaps this parent's tracking records. Running children are
// abandoned, not completed: this supervisor does not cancel their execution.
func (s *SubagentSupervisor) TeardownParent(parentSessionID string) {
	s.mu.Lock()
	defer s.mu.Unlock()

	now := time.Now().UTC()
	for id, thread := range s.active {
		if thread.ParentSessionID == parentSessionID {
			if thread.State == SubagentStateRunning {
				thread.State = SubagentStateAbandoned
				thread.ExitErr = ErrSubagentAbandoned
				thread.CompletedAt = now
				thread.closeOnce.Do(func() {
					close(thread.done)
				})
			}
			delete(s.active, id)
			s.completed[id] = thread
		}
	}
}

// GetGoal returns the projected read-only parent goal (never null if parent had a goal).
func (s *SubagentSupervisor) GetGoal(subagentID string) (*GoalDescriptor, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	thread, ok := s.active[subagentID]
	if !ok {
		thread, ok = s.completed[subagentID]
	}
	if !ok {
		return nil, fmt.Errorf("subagent %q not found", subagentID)
	}

	if thread.ProjectedGoal == nil {
		return nil, fmt.Errorf("subagent %q has no projected goal", subagentID)
	}

	goalCopy := *thread.ProjectedGoal
	return &goalCopy, nil
}

// ActiveCount returns the number of active threads currently registered.
func (s *SubagentSupervisor) ActiveCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.active)
}

// CompletedCount returns the count of completed threads retained in the pool.
func (s *SubagentSupervisor) CompletedCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.completed)
}

// GetThread retrieves a subagent thread by ID from active or completed pools.
func (s *SubagentSupervisor) GetThread(subagentID string) (*SubagentThread, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if t, ok := s.active[subagentID]; ok {
		return t, true
	}
	if t, ok := s.completed[subagentID]; ok {
		return t, true
	}
	return nil, false
}
