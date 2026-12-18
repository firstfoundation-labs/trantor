package agent

import (
	"sort"
	"time"
)

// UnrealGraceBatcher coordinates a tool-completion grace window scoped to the
// latest turn's calls and a heartbeat check-in only while waiting on tools.
type UnrealGraceBatcher struct {
	GraceWindow   time.Duration
	HeartbeatWait time.Duration
	pendingCalls  map[string]bool
	completed     []string
	graceDeadline time.Time
	lastCheckIn   time.Time
}

func NewUnrealGraceBatcher(grace, heartbeat time.Duration) *UnrealGraceBatcher {
	return &UnrealGraceBatcher{
		GraceWindow:   grace,
		HeartbeatWait: heartbeat,
		pendingCalls:  make(map[string]bool),
	}
}

func (g *UnrealGraceBatcher) StartTurnCalls(now time.Time, callIDs []string) {
	g.pendingCalls = make(map[string]bool, len(callIDs))
	for _, id := range callIDs {
		g.pendingCalls[id] = true
	}
	g.completed = nil
	g.graceDeadline = now.Add(g.GraceWindow)
	g.lastCheckIn = now
}

func (g *UnrealGraceBatcher) RecordCompletion(now time.Time, callID string) {
	if g.pendingCalls[callID] {
		delete(g.pendingCalls, callID)
		g.completed = append(g.completed, callID)
	}
}

// DecideAction returns "flush" when all turn calls completed or the grace window
// expired with at least one completion, "checkin" when still waiting with no
// completions past HeartbeatWait, or "wait" otherwise.
func (g *UnrealGraceBatcher) DecideAction(now time.Time) string {
	if len(g.pendingCalls) == 0 && len(g.completed) > 0 {
		return "flush"
	}
	if len(g.completed) > 0 && !now.Before(g.graceDeadline) {
		return "flush"
	}
	if len(g.pendingCalls) > 0 && len(g.completed) == 0 && now.Sub(g.lastCheckIn) >= g.HeartbeatWait {
		g.lastCheckIn = now
		return "checkin"
	}
	return "wait"
}

func (g *UnrealGraceBatcher) AddCalls(now time.Time, callIDs []string) {
	if g.pendingCalls == nil {
		g.pendingCalls = make(map[string]bool, len(callIDs))
	}
	for _, id := range callIDs {
		if id != "" {
			g.pendingCalls[id] = true
		}
	}
	if g.graceDeadline.IsZero() {
		g.graceDeadline = now.Add(g.GraceWindow)
	}
	if g.lastCheckIn.IsZero() {
		g.lastCheckIn = now
	}
}

func (g *UnrealGraceBatcher) FlushCompleted(now time.Time) []string {
	out := make([]string, len(g.completed))
	copy(out, g.completed)
	g.completed = nil
	if len(g.pendingCalls) > 0 {
		g.graceDeadline = now.Add(g.GraceWindow)
		g.lastCheckIn = now
	} else {
		g.graceDeadline = time.Time{}
	}
	return out
}

func (g *UnrealGraceBatcher) PendingIDs() []string {
	if len(g.pendingCalls) == 0 {
		return nil
	}
	out := make([]string, 0, len(g.pendingCalls))
	for id := range g.pendingCalls {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}

func (g *UnrealGraceBatcher) HasPending() bool {
	return len(g.pendingCalls) > 0
}

func (g *UnrealGraceBatcher) NextWakeDelay(now time.Time) (time.Duration, bool) {
	if len(g.completed) > 0 {
		d := g.graceDeadline.Sub(now)
		if d < 0 {
			d = 0
		}
		return d, true
	}
	if len(g.pendingCalls) > 0 && len(g.completed) == 0 {
		if g.HeartbeatWait <= 0 {
			return 0, false
		}
		d := g.lastCheckIn.Add(g.HeartbeatWait).Sub(now)
		if d < 0 {
			d = 0
		}
		return d, true
	}
	return 0, false
}
