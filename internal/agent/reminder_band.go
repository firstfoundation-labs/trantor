package agent

import (
	"fmt"
	"sort"
)

const PreRolloverReminderText = "Context rollover is approaching. Before continuing, update your durable task notes with current progress, active constraints, key file paths, and next steps so work resumes cleanly after rollover."

type ReminderFingerprint struct {
	WindowID      string
	ContextWindow int
	ReserveTokens int
}

type ReminderEvalInput struct {
	WindowID      string
	ContextWindow int
	ReserveTokens int
	CurrentTokens int
	EndsRun       bool
}

type ReminderMessage struct {
	ID          string
	WindowID    string
	Fingerprint ReminderFingerprint
	Text        string
}

type ReminderEmitter struct {
	emitted map[ReminderFingerprint]struct{}
	seq     int
}

func NewReminderEmitter() *ReminderEmitter {
	return &ReminderEmitter{
		emitted: make(map[ReminderFingerprint]struct{}),
	}
}

func (e *ReminderEmitter) HasEmitted(fp ReminderFingerprint) bool {
	if e == nil || e.emitted == nil {
		return false
	}
	_, ok := e.emitted[fp]
	return ok
}

func (e *ReminderEmitter) MarkEmitted(fp ReminderFingerprint) {
	if e == nil {
		return
	}
	if e.emitted == nil {
		e.emitted = make(map[ReminderFingerprint]struct{})
	}
	e.emitted[fp] = struct{}{}
}

func (e *ReminderEmitter) MaybeEmit(in ReminderEvalInput) (ReminderMessage, bool) {
	if e == nil || in.EndsRun {
		return ReminderMessage{}, false
	}
	band := ComputeReminderBand(in.ContextWindow, in.ReserveTokens)
	if !band.Contains(in.CurrentTokens) {
		return ReminderMessage{}, false
	}
	fp := ReminderFingerprint{
		WindowID:      in.WindowID,
		ContextWindow: band.ContextWindow,
		ReserveTokens: band.ReserveTokens,
	}
	if e.emitted == nil {
		e.emitted = make(map[ReminderFingerprint]struct{})
	}
	if _, exists := e.emitted[fp]; exists {
		return ReminderMessage{}, false
	}
	e.emitted[fp] = struct{}{}
	e.seq++
	return ReminderMessage{
		ID:          fmt.Sprintf("reminder:%s:%d:%d:%d", in.WindowID, band.ContextWindow, band.ReserveTokens, e.seq),
		WindowID:    in.WindowID,
		Fingerprint: fp,
		Text:        PreRolloverReminderText,
	}, true
}

type ReminderHistoryEntry struct {
	ID                    string
	Role                  string
	IsReminder            bool
	WindowID              string
	HeldByProviderSummary bool
	Stale                 bool
	Text                  string
}

type ReminderFilterState struct {
	SuppressedIDs map[string]struct{}
}

func NewReminderFilterState() *ReminderFilterState {
	return &ReminderFilterState{
		SuppressedIDs: make(map[string]struct{}),
	}
}

func (s *ReminderFilterState) IsSuppressed(id string) bool {
	if s == nil || id == "" || s.SuppressedIDs == nil {
		return false
	}
	_, ok := s.SuppressedIDs[id]
	return ok
}

func (s *ReminderFilterState) Suppress(id string) {
	if s == nil || id == "" {
		return
	}
	if s.SuppressedIDs == nil {
		s.SuppressedIDs = make(map[string]struct{})
	}
	s.SuppressedIDs[id] = struct{}{}
}

func (s *ReminderFilterState) SuppressedList() []string {
	if s == nil || len(s.SuppressedIDs) == 0 {
		return nil
	}
	out := make([]string, 0, len(s.SuppressedIDs))
	for id := range s.SuppressedIDs {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}

func (s *ReminderFilterState) Filter(entries []ReminderHistoryEntry, currentWindowID string) []ReminderHistoryEntry {
	lastAssistant := -1
	for i, entry := range entries {
		if entry.Role == "assistant" {
			lastAssistant = i
		}
	}

	out := make([]ReminderHistoryEntry, 0, len(entries))
	for i, entry := range entries {
		if !entry.IsReminder {
			out = append(out, entry)
			continue
		}
		if entry.HeldByProviderSummary {
			out = append(out, entry)
			continue
		}
		if entry.WindowID != currentWindowID {
			continue
		}
		if s.IsSuppressed(entry.ID) {
			continue
		}
		if entry.Stale && i > lastAssistant {
			s.Suppress(entry.ID)
			continue
		}
		out = append(out, entry)
	}
	return out
}
