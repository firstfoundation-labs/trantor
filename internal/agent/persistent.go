package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/codetools"
	"firstfoundation.si/trantor/internal/stopgate"
)

const (
	PersistentStateSchema   = "trantor.persistent.state/1"
	PersistentGeometryDepth = "depth_first"

	PersistentStopConverged        = "converged"
	PersistentStopWitnessPassed    = "witness_passed"
	PersistentStopDeadlineReached  = "deadline_reached"
	PersistentStopMaxPassesReached = "max_passes_reached"
	PersistentStopStallNoProgress  = "stall_no_progress"
	PersistentStopTurnBudgetLow    = "turn_budget_low"
	PersistentStopAbstained        = "abstained"
	PersistentStopCancelled        = "cancelled"

	defaultPersistentMaxWall                = 30 * time.Minute
	maxPersistentWall                       = 24 * time.Hour
	defaultPersistentVerifyTimeout          = 2 * time.Minute
	defaultPersistentMaxPasses              = 6
	defaultPersistentCritiquePasses         = 1
	defaultPersistentMaxNoProgressPasses    = 2
	defaultPersistentTimeReminderInterval   = 2 * time.Minute
	defaultPersistentTimeReminderEveryTurns = 6

	persistentReanchorMaxBytes    = 1500
	persistentWitnessSnippetBytes = 600
	persistentMaxTouchedFiles     = 24
	persistentMaxFailedHypotheses = 8
)

type PersistentConfig struct {
	Enabled                bool
	RunID                  string
	StateDir               string
	Deadline               time.Time
	MaxWall                time.Duration
	VerifyCmd              string
	VerifyWorkDir          string
	VerifyTimeout          time.Duration
	MaxPasses              int
	CritiquePasses         int
	StopOnWitness          bool
	MaxNoProgressPasses    int
	TimeReminderInterval   time.Duration
	TimeReminderEveryTurns int
	Resume                 bool

	Now          func() time.Time
	Sleep        func(context.Context, time.Duration) error
	VerifyRunner func(ctx context.Context, workDir, cmd string) (exitCode int, output string, err error)
}

type PersistentMetrics struct {
	RunID           string `json:"run_id,omitempty"`
	Enabled         bool   `json:"enabled"`
	Geometry        string `json:"geometry,omitempty"`
	DeadlineUTC     string `json:"deadline_utc,omitempty"`
	Passes          int    `json:"passes"`
	CritiquePasses  int    `json:"critique_passes"`
	WitnessRuns     int    `json:"witness_runs"`
	WitnessPasses   int    `json:"witness_passes"`
	WitnessFailures int    `json:"witness_failures"`
	Regressions     int    `json:"regressions"`
	Compactions     int    `json:"compactions"`
	SleepSeconds    int    `json:"sleep_seconds"`
	NotesEntries    int    `json:"notes_entries"`
	Converged       bool   `json:"converged"`
	StopReason      string `json:"stop_reason,omitempty"`
	StateDir        string `json:"state_dir,omitempty"`
}

type PersistentWitnessRecord struct {
	Pass          int    `json:"pass"`
	Turn          int    `json:"turn"`
	TimestampUTC  string `json:"timestamp_utc"`
	Command       string `json:"command,omitempty"`
	ExitCode      int    `json:"exit_code"`
	Passed        bool   `json:"passed"`
	OutputSnippet string `json:"output_snippet,omitempty"`
	Error         string `json:"error,omitempty"`
}

type PersistentState struct {
	Schema            string                   `json:"schema"`
	RunID             string                   `json:"run_id"`
	Geometry          string                   `json:"geometry"`
	Objective         string                   `json:"objective"`
	CreatedAtUTC      string                   `json:"created_at_utc"`
	UpdatedAtUTC      string                   `json:"updated_at_utc"`
	DeadlineUTC       string                   `json:"deadline_utc"`
	Passes            int                      `json:"passes"`
	CritiquePasses    int                      `json:"critique_passes"`
	NoProgressPasses  int                      `json:"no_progress_passes"`
	WitnessRuns       int                      `json:"witness_runs"`
	WitnessPasses     int                      `json:"witness_passes"`
	WitnessFailures   int                      `json:"witness_failures"`
	Regressions       int                      `json:"regressions"`
	Compactions       int                      `json:"compactions"`
	SleepSeconds      int                      `json:"sleep_seconds"`
	NotesEntries      int                      `json:"notes_entries"`
	LastWitnessPassed bool                     `json:"last_witness_passed"`
	EverWitnessPassed bool                     `json:"ever_witness_passed"`
	LastWitness       *PersistentWitnessRecord `json:"last_witness,omitempty"`
	TouchedFiles      []string                 `json:"touched_files,omitempty"`
	FailedHypotheses  []string                 `json:"failed_hypotheses,omitempty"`
	Converged         bool                     `json:"converged"`
	StopReason        string                   `json:"stop_reason,omitempty"`
}

type persistentEvent struct {
	TimestampUTC string `json:"timestamp_utc"`
	Type         string `json:"type"`
	Pass         int    `json:"pass,omitempty"`
	Turn         int    `json:"turn,omitempty"`
	Detail       string `json:"detail,omitempty"`
}

type persistentControllerContextKey struct{}
type persistentDeadlineContextKey struct{}

func withPersistentController(ctx context.Context, pc *persistentController) context.Context {
	if pc == nil {
		return ctx
	}
	return context.WithValue(ctx, persistentControllerContextKey{}, pc)
}

func persistentControllerFromContext(ctx context.Context) *persistentController {
	if ctx == nil {
		return nil
	}
	pc, _ := ctx.Value(persistentControllerContextKey{}).(*persistentController)
	return pc
}

func WithPersistentDeadlineContext(ctx context.Context, deadline string) context.Context {
	trimmed := strings.TrimSpace(deadline)
	if trimmed == "" {
		return ctx
	}
	return context.WithValue(ctx, persistentDeadlineContextKey{}, trimmed)
}

func persistentDeadlineFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	if d, ok := ctx.Value(persistentDeadlineContextKey{}).(string); ok && strings.TrimSpace(d) != "" {
		return strings.TrimSpace(d)
	}
	if pc := persistentControllerFromContext(ctx); pc != nil {
		return pc.DeadlineUTC()
	}
	return ""
}

func LoadPersistentState(stateDir string) (PersistentState, error) {
	dir := strings.TrimSpace(stateDir)
	if dir == "" {
		return PersistentState{}, errors.New("persistent state dir is empty")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "state.json"))
	if err != nil {
		return PersistentState{}, err
	}
	var st PersistentState
	if err := json.Unmarshal(raw, &st); err != nil {
		return PersistentState{}, fmt.Errorf("decode persistent state: %w", err)
	}
	if st.Schema != "" && st.Schema != PersistentStateSchema {
		return PersistentState{}, fmt.Errorf("unsupported persistent state schema %q", st.Schema)
	}
	return st, nil
}

func FindLatestPersistentRun(baseDir string) (string, error) {
	dir := strings.TrimSpace(baseDir)
	if dir == "" {
		return "", errors.New("persistent base dir is empty")
	}
	if _, err := os.Stat(filepath.Join(dir, "state.json")); err == nil {
		return dir, nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", err
	}
	type candidate struct {
		path      string
		updatedAt time.Time
		modTime   time.Time
	}
	var cands []candidate
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		sub := filepath.Join(dir, entry.Name())
		statePath := filepath.Join(sub, "state.json")
		info, err := os.Stat(statePath)
		if err != nil || info.IsDir() {
			continue
		}
		c := candidate{path: sub, modTime: info.ModTime().UTC()}
		if st, err := LoadPersistentState(sub); err == nil {
			if parsed, perr := time.Parse(time.RFC3339, st.UpdatedAtUTC); perr == nil {
				c.updatedAt = parsed.UTC()
			} else if parsed, perr := time.Parse(time.RFC3339Nano, st.UpdatedAtUTC); perr == nil {
				c.updatedAt = parsed.UTC()
			}
		}
		cands = append(cands, c)
	}
	if len(cands) == 0 {
		return "", os.ErrNotExist
	}
	sort.Slice(cands, func(i, j int) bool {
		if !cands[i].updatedAt.Equal(cands[j].updatedAt) {
			return cands[i].updatedAt.After(cands[j].updatedAt)
		}
		if !cands[i].modTime.Equal(cands[j].modTime) {
			return cands[i].modTime.After(cands[j].modTime)
		}
		return cands[i].path > cands[j].path
	})
	return cands[0].path, nil
}

type persistentController struct {
	mu                        sync.Mutex
	cfg                       PersistentConfig
	state                     PersistentState
	deadline                  time.Time
	nowFn                     func() time.Time
	sleepFn                   func(context.Context, time.Duration) error
	verifyFn                  func(ctx context.Context, workDir, cmd string) (int, string, error)
	lastReminderAt            time.Time
	lastReminderTurn          int
	compactionPendingReminder bool
	mutationSeq               int
	lastPassMutationSeq       int
	systemAddon               string
}

func normalizePersistentConfig(cfg PersistentConfig, now time.Time) PersistentConfig {
	out := cfg
	if out.MaxWall <= 0 {
		out.MaxWall = defaultPersistentMaxWall
	}
	if out.MaxWall > maxPersistentWall {
		out.MaxWall = maxPersistentWall
	}
	if out.Deadline.IsZero() {
		out.Deadline = now.Add(out.MaxWall).UTC()
	} else {
		out.Deadline = out.Deadline.UTC()
	}
	if out.VerifyTimeout <= 0 {
		out.VerifyTimeout = defaultPersistentVerifyTimeout
	}
	if out.MaxPasses <= 0 {
		out.MaxPasses = defaultPersistentMaxPasses
	}
	if out.CritiquePasses == 0 {
		out.CritiquePasses = defaultPersistentCritiquePasses
	} else if out.CritiquePasses < 0 {
		out.CritiquePasses = 0
	}
	if out.MaxNoProgressPasses <= 0 {
		out.MaxNoProgressPasses = defaultPersistentMaxNoProgressPasses
	}
	if out.TimeReminderInterval <= 0 {
		out.TimeReminderInterval = defaultPersistentTimeReminderInterval
	}
	if out.TimeReminderEveryTurns <= 0 {
		out.TimeReminderEveryTurns = defaultPersistentTimeReminderEveryTurns
	}
	if strings.TrimSpace(out.RunID) == "" {
		out.RunID = fmt.Sprintf("persist-%s", now.UTC().Format("20060102T150405Z"))
	}
	return out
}

func NewPersistentController(cfg PersistentConfig, objective string) (*persistentController, error) {
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = func() time.Time { return time.Now().UTC() }
	}
	sleepFn := cfg.Sleep
	if sleepFn == nil {
		sleepFn = defaultPersistentSleep
	}
	verifyFn := cfg.VerifyRunner
	if verifyFn == nil {
		verifyFn = codetools.RunVerifyCommand
	}

	now := nowFn().UTC()
	norm := normalizePersistentConfig(cfg, now)

	pc := &persistentController{
		cfg:              norm,
		deadline:         norm.Deadline,
		nowFn:            nowFn,
		sleepFn:          sleepFn,
		verifyFn:         verifyFn,
		lastReminderAt:   now,
		lastReminderTurn: 0,
	}

	if norm.Resume && strings.TrimSpace(norm.StateDir) != "" {
		loaded, err := LoadPersistentState(norm.StateDir)
		if err != nil {
			return nil, fmt.Errorf("resume persistent run: %w", err)
		}
		if loaded.Schema == "" {
			loaded.Schema = PersistentStateSchema
		}
		if loaded.Geometry == "" {
			loaded.Geometry = PersistentGeometryDepth
		}
		if strings.TrimSpace(loaded.Objective) == "" {
			loaded.Objective = strings.TrimSpace(objective)
		}
		if loaded.DeadlineUTC != "" {
			if parsed, perr := time.Parse(time.RFC3339, loaded.DeadlineUTC); perr == nil {
				pc.deadline = parsed.UTC()
			} else if parsed, perr := time.Parse(time.RFC3339Nano, loaded.DeadlineUTC); perr == nil {
				pc.deadline = parsed.UTC()
			}
		} else {
			loaded.DeadlineUTC = pc.deadline.UTC().Format(time.RFC3339)
		}
		if loaded.RunID != "" {
			pc.cfg.RunID = loaded.RunID
		}
		loaded.Converged = false
		loaded.StopReason = ""
		loaded.UpdatedAtUTC = now.Format(time.RFC3339)
		pc.state = loaded
	} else {
		pc.state = PersistentState{
			Schema:       PersistentStateSchema,
			RunID:        norm.RunID,
			Geometry:     PersistentGeometryDepth,
			Objective:    strings.TrimSpace(objective),
			CreatedAtUTC: now.Format(time.RFC3339),
			UpdatedAtUTC: now.Format(time.RFC3339),
			DeadlineUTC:  pc.deadline.UTC().Format(time.RFC3339),
		}
	}

	pc.systemAddon = buildPersistentSystemAddon(pc.state.DeadlineUTC)
	if err := pc.persistLocked(); err != nil {
		return nil, err
	}
	evType := "start"
	if norm.Resume {
		evType = "resume"
	}
	pc.appendEventLocked(evType, 0, 0, pc.state.DeadlineUTC)
	return pc, nil
}

func buildPersistentSystemAddon(deadlineUTC string) string {
	return strings.TrimSpace(fmt.Sprintf(`
PERSISTENT DEPTH-FIRST CONTRACT (geometry=depth_first, deadline_utc=%s):
1. Depth-first persistence: work iteratively on the pinned objective through solve, verify, critique, and refine cycles until verification passes and no defects remain or the deadline is reached.
2. Keep-going reflection invariant: do not stop at the first plausible fix. After passing verification, perform a focused self-critique checking edge cases, regressions, boundary conditions, and missed requirements.
3. Time and notes tools: use clock_now to check remaining wall-clock budget, clock_sleep for bounded waiting when polling or cooling down, and persistent_notes (append, read, search) to keep durable working memory across compactions.
4. POSIX read-only exit-code rule: treat non-zero exit codes from read-only inspection commands (such as search tools returning no matches) according to their actual semantics rather than assuming fatal failure, and confirm real test or build exit codes directly.
5. Direct execution: act directly on concrete findings without asking for permission or narrating tentative plans; stay anchored to the pinned objective.
6. Convergence signal: once all verification passes and critique confirms no remaining defects, include a final line starting with CONVERGED: followed by a concise summary of verified outcomes.
`, deadlineUTC))
}

func (c *persistentController) SystemPromptAddon() string {
	if c == nil {
		return ""
	}
	return c.systemAddon
}

func (c *persistentController) DeadlineUTC() string {
	if c == nil {
		return ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.state.DeadlineUTC
}

func (c *persistentController) StateDir() string {
	if c == nil {
		return ""
	}
	return c.cfg.StateDir
}

func (c *persistentController) CheckDeadline(now time.Time) (bool, time.Duration) {
	if c == nil {
		return false, 0
	}
	if now.IsZero() {
		now = c.nowFn().UTC()
	}
	c.mu.Lock()
	deadline := c.deadline
	c.mu.Unlock()
	remaining := deadline.Sub(now.UTC())
	if remaining <= 0 {
		return true, 0
	}
	return false, remaining
}

func (c *persistentController) TimeReminder(turn, maxTurns int, now time.Time) (string, bool) {
	if c == nil {
		return "", false
	}
	if now.IsZero() {
		now = c.nowFn().UTC()
	}
	now = now.UTC()

	c.mu.Lock()
	defer c.mu.Unlock()

	due := c.compactionPendingReminder
	if !due && turn > 0 {
		if now.Sub(c.lastReminderAt) >= c.cfg.TimeReminderInterval {
			due = true
		} else if turn-c.lastReminderTurn >= c.cfg.TimeReminderEveryTurns {
			due = true
		}
	}
	if !due {
		return "", false
	}
	c.lastReminderAt = now
	c.lastReminderTurn = turn
	c.compactionPendingReminder = false

	remaining := c.deadline.Sub(now)
	if remaining < 0 {
		remaining = 0
	}
	reminder := fmt.Sprintf(
		"<current_time_reminder>now_utc=%s deadline_utc=%s remaining=%s pass=%d/%d turn=%d/%d</current_time_reminder>",
		now.Format(time.RFC3339),
		c.state.DeadlineUTC,
		remaining.Round(time.Second),
		c.state.Passes,
		c.cfg.MaxPasses,
		turn+1,
		maxTurns,
	)
	return reminder, true
}

func (c *persistentController) RecordCompaction() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.state.Compactions++
	c.compactionPendingReminder = true
	c.state.UpdatedAtUTC = c.nowFn().UTC().Format(time.RFC3339)
	_ = c.persistLocked()
	c.appendEventLocked("compaction", c.state.Passes, 0, fmt.Sprintf("compactions=%d", c.state.Compactions))
}

func (c *persistentController) CompactionReanchor() string {
	if c == nil {
		return ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	var b strings.Builder
	b.WriteString("[PERSISTENT RE-ANCHOR]\n")
	b.WriteString("Objective: ")
	b.WriteString(truncateStringBytes(c.state.Objective, 300))
	b.WriteString("\n")
	b.WriteString("Deadline UTC: ")
	b.WriteString(c.state.DeadlineUTC)
	b.WriteString("\n")
	fmt.Fprintf(&b, "Progress: passes=%d/%d critique=%d/%d compactions=%d\n",
		c.state.Passes, c.cfg.MaxPasses, c.state.CritiquePasses, c.cfg.CritiquePasses, c.state.Compactions)
	if c.state.LastWitness != nil {
		status := "FAIL"
		if c.state.LastWitness.Passed {
			status = "PASS"
		}
		fmt.Fprintf(&b, "Last witness: %s (exit=%d, pass=%d)", status, c.state.LastWitness.ExitCode, c.state.LastWitness.Pass)
		if c.state.LastWitness.OutputSnippet != "" {
			b.WriteString(" snippet=")
			b.WriteString(truncateStringBytes(strings.Join(strings.Fields(c.state.LastWitness.OutputSnippet), " "), 240))
		}
		b.WriteString("\n")
	} else {
		b.WriteString("Last witness: none\n")
	}
	if len(c.state.TouchedFiles) > 0 {
		b.WriteString("Touched files: ")
		b.WriteString(truncateStringBytes(strings.Join(c.state.TouchedFiles, ", "), 280))
		b.WriteString("\n")
	}
	if len(c.state.FailedHypotheses) > 0 {
		b.WriteString("Failed hypotheses:\n")
		for _, h := range c.state.FailedHypotheses {
			line := "- " + truncateStringBytes(h, 140) + "\n"
			if b.Len()+len(line) > persistentReanchorMaxBytes {
				break
			}
			b.WriteString(line)
		}
	}
	return truncateStringBytes(strings.TrimRight(b.String(), "\n"), persistentReanchorMaxBytes)
}

func (c *persistentController) ObserveToolCall(tool, rawArgs, content string, success bool) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	switch tool {
	case codetools.ToolWrite, codetools.ToolEdit:
		if success {
			c.mutationSeq++
			if p := targetPath(rawArgs); p != "" {
				c.addTouchedFileLocked(p)
			}
		}
	case codetools.ToolApplyPatch:
		if success {
			c.mutationSeq++
			for _, p := range patchTargets(rawArgs) {
				c.addTouchedFileLocked(p)
			}
		}
	case codetools.ToolBash:
		if !bashReadOnly(rawArgs) {
			c.mutationSeq++
		}
	}
	if !success && tool != ToolClockNow && tool != ToolClockSleep && tool != ToolPersistentNotes {
		summary := fmt.Sprintf("%s failed: %s", tool, snippet(content))
		c.addFailedHypothesisLocked(summary)
	}
}

func (c *persistentController) EvaluateStop(
	ctx context.Context,
	turn, maxTurns int,
	assistantText string,
	finish *finishState,
	metrics *ArmMetrics,
) (bool, string, string) {
	if c == nil {
		return false, "", ""
	}
	now := c.nowFn().UTC()

	c.mu.Lock()
	if ctx.Err() != nil {
		c.finishStopLocked(PersistentStopCancelled, false, now, turn)
		c.syncMetricsLocked(metrics)
		c.mu.Unlock()
		return false, "", PersistentStopCancelled
	}
	if stopgate.IsAbstentionNote(assistantText) {
		c.finishStopLocked(PersistentStopAbstained, false, now, turn)
		c.syncMetricsLocked(metrics)
		c.mu.Unlock()
		return false, "", PersistentStopAbstained
	}
	if !c.deadline.After(now) {
		c.finishStopLocked(PersistentStopDeadlineReached, false, now, turn)
		c.syncMetricsLocked(metrics)
		c.mu.Unlock()
		return false, "", PersistentStopDeadlineReached
	}
	if maxTurns > 0 && turn+1 >= maxTurns {
		c.finishStopLocked(PersistentStopTurnBudgetLow, false, now, turn)
		c.syncMetricsLocked(metrics)
		c.mu.Unlock()
		return false, "", PersistentStopTurnBudgetLow
	}
	if c.state.Passes >= c.cfg.MaxPasses {
		c.finishStopLocked(PersistentStopMaxPassesReached, false, now, turn)
		c.syncMetricsLocked(metrics)
		c.mu.Unlock()
		return false, "", PersistentStopMaxPassesReached
	}

	c.state.Passes++
	passNum := c.state.Passes
	mutatedSinceLastPass := c.mutationSeq > c.lastPassMutationSeq
	if mutatedSinceLastPass {
		c.lastPassMutationSeq = c.mutationSeq
		c.state.NoProgressPasses = 0
	} else if passNum > 1 {
		if !(hasConvergedSignal(assistantText) && (c.cfg.VerifyCmd == "" || c.state.LastWitnessPassed)) {
			c.state.NoProgressPasses++
		}
	}

	if c.state.NoProgressPasses >= c.cfg.MaxNoProgressPasses {
		c.finishStopLocked(PersistentStopStallNoProgress, false, now, turn)
		c.syncMetricsLocked(metrics)
		c.mu.Unlock()
		return false, "", PersistentStopStallNoProgress
	}

	verifyCmd := strings.TrimSpace(c.cfg.VerifyCmd)
	verifyWorkDir := c.cfg.VerifyWorkDir
	verifyTimeout := c.cfg.VerifyTimeout
	verifyFn := c.verifyFn
	c.mu.Unlock()

	if verifyCmd != "" {
		vctx, cancel := context.WithTimeout(ctx, verifyTimeout)
		exitCode, out, verr := verifyFn(vctx, verifyWorkDir, verifyCmd)
		cancel()

		passed := verr == nil && exitCode == 0
		rec := PersistentWitnessRecord{
			Pass:          passNum,
			Turn:          turn + 1,
			TimestampUTC:  c.nowFn().UTC().Format(time.RFC3339),
			Command:       verifyCmd,
			ExitCode:      exitCode,
			Passed:        passed,
			OutputSnippet: truncateStringBytes(strings.TrimSpace(out), persistentWitnessSnippetBytes),
		}
		if verr != nil {
			rec.Error = verr.Error()
		}

		c.mu.Lock()
		c.state.WitnessRuns++
		c.state.LastWitness = &rec
		if passed {
			c.state.WitnessPasses++
			c.state.LastWitnessPassed = true
			c.state.EverWitnessPassed = true
			c.appendEventLocked("witness_pass", passNum, turn+1, fmt.Sprintf("exit=%d", exitCode))
			if c.cfg.StopOnWitness {
				c.finishStopLocked(PersistentStopWitnessPassed, true, c.nowFn().UTC(), turn)
				c.syncMetricsLocked(metrics)
				c.mu.Unlock()
				return false, "", PersistentStopWitnessPassed
			}
		} else {
			c.state.WitnessFailures++
			regressed := c.state.EverWitnessPassed
			if regressed {
				c.state.Regressions++
			}
			c.state.LastWitnessPassed = false
			c.addFailedHypothesisLocked(fmt.Sprintf("pass %d witness failed (exit=%d): %s", passNum, exitCode, snippet(out)))
			c.appendEventLocked("witness_fail", passNum, turn+1, fmt.Sprintf("exit=%d regressed=%t", exitCode, regressed))
			if c.state.Passes >= c.cfg.MaxPasses {
				c.finishStopLocked(PersistentStopMaxPassesReached, false, c.nowFn().UTC(), turn)
				c.syncMetricsLocked(metrics)
				c.mu.Unlock()
				return false, "", PersistentStopMaxPassesReached
			}
			c.state.UpdatedAtUTC = c.nowFn().UTC().Format(time.RFC3339)
			_ = c.persistLocked()
			c.syncMetricsLocked(metrics)
			c.mu.Unlock()

			var b strings.Builder
			if regressed {
				b.WriteString("REGRESSION DETECTED: external verification previously passed and now failed.\n")
			} else {
				b.WriteString("External verification failed.\n")
			}
			fmt.Fprintf(&b, "Pass %d/%d | exit_code=%d\n", passNum, c.cfg.MaxPasses, exitCode)
			if rec.Error != "" {
				b.WriteString("Error: " + rec.Error + "\n")
			}
			if rec.OutputSnippet != "" {
				b.WriteString("Output:\n" + rec.OutputSnippet + "\n")
			}
			b.WriteString("Diagnose the root cause, fix it, and re-verify before concluding.")
			return true, b.String(), ""
		}
		c.mu.Unlock()
	} else if finish != nil && finish.hasUnverifiedMutation() {
		c.mu.Lock()
		if c.state.Passes >= c.cfg.MaxPasses {
			c.finishStopLocked(PersistentStopMaxPassesReached, false, c.nowFn().UTC(), turn)
			c.syncMetricsLocked(metrics)
			c.mu.Unlock()
			return false, "", PersistentStopMaxPassesReached
		}
		c.state.UpdatedAtUTC = c.nowFn().UTC().Format(time.RFC3339)
		_ = c.persistLocked()
		c.appendEventLocked("workspace_verify_nudge", passNum, turn+1, "unverified mutation")
		c.syncMetricsLocked(metrics)
		c.mu.Unlock()
		return true, "Workspace files were modified without a subsequent verification check. Run build or test verification now, fix any failures, and then conclude.", ""
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.state.CritiquePasses < c.cfg.CritiquePasses {
		if c.state.Passes >= c.cfg.MaxPasses {
			c.finishStopLocked(PersistentStopMaxPassesReached, c.state.LastWitnessPassed || verifyCmd == "", c.nowFn().UTC(), turn)
			c.syncMetricsLocked(metrics)
			return false, "", PersistentStopMaxPassesReached
		}
		c.state.CritiquePasses++
		c.state.UpdatedAtUTC = c.nowFn().UTC().Format(time.RFC3339)
		_ = c.persistLocked()
		c.appendEventLocked("critique_pass", passNum, turn+1, fmt.Sprintf("critique=%d/%d", c.state.CritiquePasses, c.cfg.CritiquePasses))
		c.syncMetricsLocked(metrics)
		prompt := fmt.Sprintf(
			"Keep going (critique pass %d/%d): critically review your changes against the pinned objective for edge cases, regressions, missing tests, or subtle defects. Fix and re-verify any issue you find. If everything is complete and verified, reply with a final summary starting with CONVERGED:.",
			c.state.CritiquePasses, c.cfg.CritiquePasses,
		)
		return true, prompt, ""
	}

	if hasConvergedSignal(assistantText) {
		c.finishStopLocked(PersistentStopConverged, true, c.nowFn().UTC(), turn)
		c.syncMetricsLocked(metrics)
		return false, "", PersistentStopConverged
	}

	if verifyCmd != "" && c.state.LastWitnessPassed {
		c.finishStopLocked(PersistentStopWitnessPassed, true, c.nowFn().UTC(), turn)
		c.syncMetricsLocked(metrics)
		return false, "", PersistentStopWitnessPassed
	}

	c.finishStopLocked(PersistentStopConverged, true, c.nowFn().UTC(), turn)
	c.syncMetricsLocked(metrics)
	return false, "", PersistentStopConverged
}

func (c *persistentController) MarkHardStop(reason string, turn int, metrics *ArmMetrics) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.state.StopReason == "" {
		c.finishStopLocked(reason, false, c.nowFn().UTC(), turn)
	}
	c.syncMetricsLocked(metrics)
}

func (c *persistentController) Metrics() *PersistentMetrics {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.metricsLocked()
}

func (c *persistentController) metricsLocked() *PersistentMetrics {
	return &PersistentMetrics{
		RunID:           c.state.RunID,
		Enabled:         true,
		Geometry:        c.state.Geometry,
		DeadlineUTC:     c.state.DeadlineUTC,
		Passes:          c.state.Passes,
		CritiquePasses:  c.state.CritiquePasses,
		WitnessRuns:     c.state.WitnessRuns,
		WitnessPasses:   c.state.WitnessPasses,
		WitnessFailures: c.state.WitnessFailures,
		Regressions:     c.state.Regressions,
		Compactions:     c.state.Compactions,
		SleepSeconds:    c.state.SleepSeconds,
		NotesEntries:    c.state.NotesEntries,
		Converged:       c.state.Converged,
		StopReason:      c.state.StopReason,
		StateDir:        c.cfg.StateDir,
	}
}

func (c *persistentController) syncMetricsLocked(metrics *ArmMetrics) {
	if metrics == nil {
		return
	}
	metrics.Persistent = c.metricsLocked()
}

func (c *persistentController) finishStopLocked(reason string, converged bool, now time.Time, turn int) {
	c.state.Converged = converged
	c.state.StopReason = reason
	c.state.UpdatedAtUTC = now.Format(time.RFC3339)
	_ = c.persistLocked()
	c.appendEventLocked("stop", c.state.Passes, turn+1, reason)
}

func (c *persistentController) addTouchedFileLocked(path string) {
	path = strings.TrimSpace(path)
	if path == "" {
		return
	}
	for _, existing := range c.state.TouchedFiles {
		if existing == path {
			return
		}
	}
	c.state.TouchedFiles = append(c.state.TouchedFiles, path)
	if len(c.state.TouchedFiles) > persistentMaxTouchedFiles {
		c.state.TouchedFiles = c.state.TouchedFiles[len(c.state.TouchedFiles)-persistentMaxTouchedFiles:]
	}
}

func (c *persistentController) addFailedHypothesisLocked(note string) {
	note = strings.TrimSpace(note)
	if note == "" {
		return
	}
	c.state.FailedHypotheses = append(c.state.FailedHypotheses, note)
	if len(c.state.FailedHypotheses) > persistentMaxFailedHypotheses {
		c.state.FailedHypotheses = c.state.FailedHypotheses[len(c.state.FailedHypotheses)-persistentMaxFailedHypotheses:]
	}
}

func (c *persistentController) persistLocked() error {
	if strings.TrimSpace(c.cfg.StateDir) == "" {
		return nil
	}
	if err := os.MkdirAll(c.cfg.StateDir, 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(c.state, "", "  ")
	if err != nil {
		return err
	}
	return atomicWriteFile(filepath.Join(c.cfg.StateDir, "state.json"), append(raw, '\n'))
}

func (c *persistentController) appendEventLocked(evType string, pass, turn int, detail string) {
	if strings.TrimSpace(c.cfg.StateDir) == "" {
		return
	}
	if err := os.MkdirAll(c.cfg.StateDir, 0o755); err != nil {
		return
	}
	ev := persistentEvent{
		TimestampUTC: c.nowFn().UTC().Format(time.RFC3339),
		Type:         evType,
		Pass:         pass,
		Turn:         turn,
		Detail:       detail,
	}
	raw, err := json.Marshal(ev)
	if err != nil {
		return
	}
	f, err := os.OpenFile(filepath.Join(c.cfg.StateDir, "events.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(raw, '\n'))
}

func hasConvergedSignal(text string) bool {
	for _, line := range strings.Split(text, "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "CONVERGED:") {
			return true
		}
	}
	return false
}

func (f *finishState) hasUnverifiedMutation() bool {
	if f == nil {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return (f.mutated || f.shell) && !f.verified
}

func truncateStringBytes(s string, maxBytes int) string {
	if maxBytes <= 0 || len(s) <= maxBytes {
		return s
	}
	if maxBytes <= 3 {
		return s[:maxBytes]
	}
	return s[:maxBytes-3] + "..."
}

func defaultPersistentSleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return nil
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}
