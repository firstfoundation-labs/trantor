package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/abi"
)

const (
	ToolClockNow        = "clock_now"
	ToolClockSleep      = "clock_sleep"
	ToolPersistentNotes = "persistent_notes"

	EnginePersistent   = "agent.persistent"
	RungNamePersistent = "persistenttools"
	persistentToolRank = 25

	persistentNotesMaxBytes = 4096
)

func persistentToolNames() []string {
	return []string{ToolClockNow, ToolClockSleep, ToolPersistentNotes}
}

func isPersistentTool(name string) bool {
	switch name {
	case ToolClockNow, ToolClockSleep, ToolPersistentNotes:
		return true
	default:
		return false
	}
}

func persistentToolMeta(tool string) (map[string]string, bool) {
	if !isPersistentTool(tool) {
		return nil, false
	}
	// Mark non-idempotent so vDSO never caches live clock reads, sleeps, or note mutations.
	return map[string]string{"readOnlyHint": "false", "idempotentHint": "false"}, true
}

func persistentToolDefs() []ToolDef {
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolClockNow,
				Description: "Return the current UTC timestamp, pinned persistent deadline, remaining wall-clock seconds, and pass progress.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {},
  "additionalProperties": false
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolClockSleep,
				Description: "Sleep for a bounded number of seconds (clamped to the remaining persistent deadline) without consuming model turns.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "seconds": {"type": "number", "description": "Number of seconds to sleep (clamped to remaining deadline)"},
    "reason": {"type": "string", "description": "Optional short reason for sleeping"}
  },
  "required": ["seconds"]
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolPersistentNotes,
				Description: "Append, read, or search durable run notes stored in the persistent state directory (bounded to 4KB).",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "action": {"type": "string", "enum": ["append", "read", "search"], "description": "Operation on persistent notes"},
    "text": {"type": "string", "description": "Note text to append (for action=append)"},
    "query": {"type": "string", "description": "Case-insensitive search query (for action=search)"}
  },
  "required": ["action"]
}`),
			},
		},
	}
}

type persistentEngine struct{}

func (e *persistentEngine) Caps() []abi.Capability { return nil }
func (e *persistentEngine) WeightBearing() bool    { return false }

func (e *persistentEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, _ := decodeCallArgs(ctx, c.Args)
	pc := persistentControllerFromContext(ctx)
	if pc == nil {
		errResp, _ := json.Marshal(map[string]any{"status": "error", "error": "persistent mode is not active"})
		return engineResult(ctx, c, body, errResp, true, RungNamePersistent), nil
	}

	var (
		res any
		err error
	)
	switch c.Tool {
	case ToolClockNow:
		res, err = pc.execClockNow()
	case ToolClockSleep:
		res, err = pc.execClockSleep(ctx, body)
	case ToolPersistentNotes:
		res, err = pc.execPersistentNotes(body)
	default:
		err = fmt.Errorf("unknown persistent tool %q", c.Tool)
	}
	if err != nil {
		errResp, _ := json.Marshal(map[string]any{"status": "error", "error": err.Error()})
		return engineResult(ctx, c, body, errResp, true, EnginePersistent), nil
	}
	respBytes, _ := json.Marshal(res)
	return engineResult(ctx, c, body, respBytes, false, EnginePersistent), nil
}

type persistentToolGate struct{}

func (persistentToolGate) Caps() []abi.Capability { return nil }

func (persistentToolGate) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	if c == nil || !isPersistentTool(c.Tool) || persistentControllerFromContext(ctx) == nil {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNamePersistent}
	}
	c.Engine = EnginePersistent
	return abi.Verdict{Kind: abi.VerdictAllow, By: RungNamePersistent}
}

var (
	persistentGateOnce   sync.Once
	persistentEngineOnce sync.Once
)

func registerPersistentToolRuntime() {
	persistentEngineOnce.Do(func() {
		abi.RegisterEngine(EnginePersistent, &persistentEngine{})
	})
	persistentGateOnce.Do(func() {
		abi.RegisterAdjudicator(persistentToolRank, persistentToolGate{})
	})
}

func (c *persistentController) execClockNow() (map[string]any, error) {
	now := c.nowFn().UTC()
	exceeded, remaining := c.CheckDeadline(now)
	c.mu.Lock()
	defer c.mu.Unlock()
	return map[string]any{
		"now_utc":           now.Format(time.RFC3339),
		"deadline_utc":      c.state.DeadlineUTC,
		"remaining_seconds": int(math.Floor(remaining.Seconds())),
		"deadline_exceeded": exceeded,
		"pass":              c.state.Passes,
		"max_passes":        c.cfg.MaxPasses,
	}, nil
}

func (c *persistentController) execClockSleep(ctx context.Context, rawArgs []byte) (map[string]any, error) {
	var args struct {
		Seconds float64 `json:"seconds"`
		Reason  string  `json:"reason"`
	}
	if len(rawArgs) > 0 {
		if err := json.Unmarshal(rawArgs, &args); err != nil {
			return nil, fmt.Errorf("invalid clock_sleep args: %w", err)
		}
	}
	if args.Seconds < 0 {
		return nil, fmt.Errorf("seconds must be non-negative")
	}
	now := c.nowFn().UTC()
	exceeded, remaining := c.CheckDeadline(now)
	if exceeded || remaining <= 0 {
		return map[string]any{
			"slept_seconds":     0,
			"now_utc":           now.Format(time.RFC3339),
			"deadline_utc":      c.DeadlineUTC(),
			"remaining_seconds": 0,
			"deadline_exceeded": true,
		}, nil
	}
	reqDur := time.Duration(args.Seconds * float64(time.Second))
	if reqDur > remaining {
		reqDur = remaining
	}
	if reqDur > 0 {
		if err := c.sleepFn(ctx, reqDur); err != nil {
			return nil, err
		}
	}
	sleptSecs := int(math.Round(reqDur.Seconds()))
	after := c.nowFn().UTC()
	afterExceeded, afterRem := c.CheckDeadline(after)

	c.mu.Lock()
	c.state.SleepSeconds += sleptSecs
	c.state.UpdatedAtUTC = after.Format(time.RFC3339)
	_ = c.persistLocked()
	c.appendEventLocked("clock_sleep", c.state.Passes, 0, fmt.Sprintf("slept_s=%d reason=%s", sleptSecs, strings.TrimSpace(args.Reason)))
	deadlineUTC := c.state.DeadlineUTC
	c.mu.Unlock()

	return map[string]any{
		"slept_seconds":     sleptSecs,
		"now_utc":           after.Format(time.RFC3339),
		"deadline_utc":      deadlineUTC,
		"remaining_seconds": int(math.Floor(afterRem.Seconds())),
		"deadline_exceeded": afterExceeded,
	}, nil
}

func (c *persistentController) execPersistentNotes(rawArgs []byte) (map[string]any, error) {
	var args struct {
		Action string `json:"action"`
		Text   string `json:"text"`
		Query  string `json:"query"`
	}
	if len(rawArgs) > 0 {
		if err := json.Unmarshal(rawArgs, &args); err != nil {
			return nil, fmt.Errorf("invalid persistent_notes args: %w", err)
		}
	}
	action := strings.ToLower(strings.TrimSpace(args.Action))
	if action == "" {
		return nil, fmt.Errorf("action is required (append|read|search)")
	}
	if strings.TrimSpace(c.cfg.StateDir) == "" {
		return nil, fmt.Errorf("persistent state_dir is not configured")
	}
	notesPath := filepath.Join(c.cfg.StateDir, "notes.md")

	c.mu.Lock()
	defer c.mu.Unlock()

	switch action {
	case "append":
		text := strings.TrimSpace(args.Text)
		if text == "" {
			return nil, fmt.Errorf("text is required for action=append")
		}
		if err := os.MkdirAll(c.cfg.StateDir, 0o755); err != nil {
			return nil, err
		}
		existing, _ := os.ReadFile(notesPath)
		entry := fmt.Sprintf("- [%s] %s\n", c.nowFn().UTC().Format(time.RFC3339), text)
		combined := append(existing, []byte(entry)...)
		truncated := false
		if len(combined) > persistentNotesMaxBytes {
			combined = combined[len(combined)-persistentNotesMaxBytes:]
			if nl := strings.IndexByte(string(combined), '\n'); nl >= 0 && nl+1 < len(combined) {
				combined = combined[nl+1:]
			}
			truncated = true
		}
		if err := atomicWriteFile(notesPath, combined); err != nil {
			return nil, err
		}
		c.state.NotesEntries++
		c.state.UpdatedAtUTC = c.nowFn().UTC().Format(time.RFC3339)
		_ = c.persistLocked()
		c.appendEventLocked("notes_append", c.state.Passes, 0, fmt.Sprintf("entries=%d", c.state.NotesEntries))
		return map[string]any{
			"ok":        true,
			"action":    "append",
			"entries":   c.state.NotesEntries,
			"bytes":     len(combined),
			"truncated": truncated,
		}, nil

	case "read":
		raw, err := os.ReadFile(notesPath)
		if err != nil {
			if os.IsNotExist(err) {
				return map[string]any{"ok": true, "action": "read", "content": "", "bytes": 0}, nil
			}
			return nil, err
		}
		truncated := false
		if len(raw) > persistentNotesMaxBytes {
			raw = raw[len(raw)-persistentNotesMaxBytes:]
			truncated = true
		}
		return map[string]any{
			"ok":        true,
			"action":    "read",
			"content":   string(raw),
			"bytes":     len(raw),
			"truncated": truncated,
		}, nil

	case "search":
		q := strings.ToLower(strings.TrimSpace(args.Query))
		if q == "" {
			return nil, fmt.Errorf("query is required for action=search")
		}
		raw, err := os.ReadFile(notesPath)
		if err != nil {
			if os.IsNotExist(err) {
				return map[string]any{"ok": true, "action": "search", "matches": []string{}, "count": 0}, nil
			}
			return nil, err
		}
		var matches []string
		totalBytes := 0
		truncated := false
		for _, line := range strings.Split(string(raw), "\n") {
			if strings.Contains(strings.ToLower(line), q) {
				if totalBytes+len(line)+1 > persistentNotesMaxBytes {
					truncated = true
					break
				}
				matches = append(matches, line)
				totalBytes += len(line) + 1
			}
		}
		return map[string]any{
			"ok":        true,
			"action":    "search",
			"matches":   matches,
			"count":     len(matches),
			"truncated": truncated,
		}, nil

	default:
		return nil, fmt.Errorf("unsupported persistent_notes action %q (expected append|read|search)", action)
	}
}
