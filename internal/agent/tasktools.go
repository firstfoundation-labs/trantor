package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/abi"
	"firstfoundation.si/trantor/internal/ctxmmu"
	"firstfoundation.si/trantor/pkg/harnesskit"
)

// tasktools.go — kernel-mediated child task spawning and harness fan-out tools
// (task_spawn, task_wait, task_status, task_cancel) for the native agent harness (#11414, #11840).
//
// These tools provide parent-scoped task intent admission, capacity check, and stable
// task handles with BEST_EFFORT consistency: immediate in-process synthesized results,
// structural validation, and strict execution bounds.

const (
	ToolTaskSpawn  = "task_spawn"
	ToolTaskWait   = "task_wait"
	ToolTaskStatus = "task_status"
	ToolTaskCancel = "task_cancel"

	EngineTaskSpawn  = "agent.task_spawn"
	EngineTaskWait   = "agent.task_wait"
	EngineTaskStatus = "agent.task_status"
	EngineTaskCancel = "agent.task_cancel"

	RungNameTask = "tasktools"

	taskToolRank = 23

	TaskStatePending   = "pending"
	TaskStateRunning   = "running"
	TaskStateCompleted = "completed"
	TaskStateFailed    = "failed"
	TaskStateCancelled = "cancelled"
	TaskStateTimedOut  = "timed_out"

	DefaultMaxActiveTasks  = 16
	DefaultMaxBacklogTasks = 64
	DefaultMaxTotalTasks   = 100

	DefaultTaskWaitTimeout = 2 * time.Minute
	MaxTaskWaitTimeout     = 10 * time.Minute
)

// TaskItem represents a single managed child task within the harness.
type TaskItem struct {
	ID             string               `json:"id"`
	Prompt         string               `json:"prompt"`
	Description    string               `json:"description,omitempty"`
	SubagentType   string               `json:"subagent_type,omitempty"`
	ReadOnly       bool                 `json:"read_only"`
	State          string               `json:"state"`
	CreatedAt      time.Time            `json:"created_at"`
	CompletedAt    time.Time            `json:"completed_at,omitempty"`
	Result         any                  `json:"result,omitempty"`
	BlackboardRef  *BlackboardResultRef `json:"blackboard_ref,omitempty"`
	Error          string               `json:"error,omitempty"`
	IdempotencyKey string               `json:"idempotency_key,omitempty"`
}

// TaskSpawnRequest defines parameters for task_spawn.
type TaskSpawnRequest struct {
	Prompt         string `json:"prompt"`
	Description    string `json:"description,omitempty"`
	TaskID         string `json:"task_id,omitempty"`
	SubagentType   string `json:"subagent_type,omitempty"`
	ReadOnly       bool   `json:"read_only,omitempty"`
	IdempotencyKey string `json:"idempotency_key,omitempty"`
}

// TaskSpawnReceipt is the structured confirmation returned by task_spawn.
type TaskSpawnReceipt struct {
	Status       string    `json:"status"` // "accepted" | "queued" | "running" | "error"
	TaskID       string    `json:"task_id,omitempty"`
	SubagentType string    `json:"subagent_type,omitempty"`
	ReadOnly     bool      `json:"read_only"`
	Idempotent   bool      `json:"idempotent,omitempty"`
	CreatedAt    time.Time `json:"created_at,omitempty"`
	Error        string    `json:"error,omitempty"`
}

// ChildTaskRunRequest is the immutable work envelope handed to an admitted child.
type ChildTaskRunRequest struct {
	TaskID       string
	Prompt       string
	Description  string
	SubagentType string
	ReadOnly     bool
	// Preamble is the parent's stable request head, nil when none was captured.
	Preamble        *ChildPreamble
	Blackboard      *ctxmmu.Blackboard
	BlackboardEpoch uint64
	Supervisor      *SubagentSupervisor
}

// ChildTaskRunner executes one admitted child. Implementations must stop when ctx
// is cancelled and return only after all child effects have ceased.
type ChildTaskRunner func(ctx context.Context, req ChildTaskRunRequest) (any, error)

// TaskWaitRequest defines parameters for task_wait.
type TaskWaitRequest struct {
	TaskIDs     []string                      `json:"task_ids,omitempty"`
	TaskID      string                        `json:"task_id,omitempty"`
	TimeoutMs   int                           `json:"timeout_ms,omitempty"`
	WaitAll     *bool                         `json:"wait_all,omitempty"`
	WaitBounds  *harnesskit.BoundedWaitPolicy `json:"wait_bounds,omitempty"`
	IncludeFull bool                          `json:"include_full,omitempty"`
}

// TaskWaitReceipt is the structured payload returned by task_wait.
type TaskWaitReceipt struct {
	Status             string                  `json:"status"` // "completed" | "timed_out" | "error"
	Tasks              map[string]*TaskItem    `json:"tasks,omitempty"`
	SynthesizedRef     *abi.Ref                `json:"synthesized_ref,omitempty"`
	SynthesizedEntryID string                  `json:"synthesized_entry_id,omitempty"`
	Completed          int                     `json:"completed"`
	Running            int                     `json:"running"`
	Failed             int                     `json:"failed"`
	Cancelled          int                     `json:"cancelled"`
	TimedOut           int                     `json:"timed_out"`
	Error              string                  `json:"error,omitempty"`
	Wakeup             *harnesskit.WakeupEvent `json:"wakeup,omitempty"`
}

// TaskStatusRequest defines parameters for task_status.
type TaskStatusRequest struct {
	TaskID string `json:"task_id,omitempty"`
	Limit  int    `json:"limit,omitempty"`
}

// TaskStatusReceipt is the structured payload returned by task_status.
type TaskStatusReceipt struct {
	Tasks     []TaskItem `json:"tasks"`
	Total     int        `json:"total"`
	Active    int        `json:"active"`
	Pending   int        `json:"pending"`
	Completed int        `json:"completed"`
	Failed    int        `json:"failed"`
	Cancelled int        `json:"cancelled"`
	Error     string     `json:"error,omitempty"`
}

// TaskCancelRequest defines parameters for task_cancel.
type TaskCancelRequest struct {
	TaskID string `json:"task_id"`
	Reason string `json:"reason,omitempty"`
}

// TaskCancelReceipt is the structured payload returned by task_cancel.
type TaskCancelReceipt struct {
	Status    string `json:"status"` // "cancelled" | "not_found" | "error"
	TaskID    string `json:"task_id"`
	Cancelled bool   `json:"cancelled"`
	Error     string `json:"error,omitempty"`
}

// TaskState holds the thread-safe active task items and queue state for a session.
type TaskState struct {
	mu               sync.RWMutex
	tasks            map[string]*TaskItem
	order            []string
	idempotency      map[string]string // idempotencyKey -> taskID
	maxActive        int
	maxBacklog       int
	taskSeq          int64
	doneChans        map[string]chan struct{}
	closeOnce        map[string]*sync.Once
	runner           ChildTaskRunner
	rootCtx          context.Context
	rootCancel       context.CancelFunc
	cancels          map[string]context.CancelFunc
	heartbeats       map[string]harnesskit.HeartbeatPulse
	executions       sync.WaitGroup
	closed           bool
	preamble         *ChildPreamble
	supervisor       *SubagentSupervisor
	parentSessionID  string
	parentGoal       *GoalDescriptor
	blackboard       *ctxmmu.Blackboard
	blackboardEpoch  uint64
	synthesizer      *CoordinatorSynthesizer
	compactThreshold int
	compactDisabled  bool
	taskCompact      map[string]CompactBlackboardResult
	taskPayloadLen   map[string]int64
	wakeQueue        *SessionWakeQueue
}

func (s *TaskState) SetWakeQueue(q *SessionWakeQueue) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.wakeQueue = q
	s.mu.Unlock()
}

func (s *TaskState) HasActiveTasks() bool {
	if s == nil {
		return false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, item := range s.tasks {
		if !isTerminalTaskState(item.State) {
			return true
		}
	}
	return false
}

func childTaskWakeSummary(result any) string {
	if result == nil {
		return ""
	}
	var s string
	switch v := result.(type) {
	case string:
		s = v
	default:
		if b, err := json.Marshal(v); err == nil {
			s = string(b)
		} else {
			s = fmt.Sprint(v)
		}
	}
	s = strings.TrimSpace(s)
	const maxLen = 240
	if len(s) > maxLen {
		return s[:maxLen]
	}
	return s
}

// NewTaskState returns an empty initialized TaskState.
func NewTaskState() *TaskState {
	return newTaskState(nil)
}

// NewTaskStateWithRunner returns an initialized TaskState which executes
// admitted work through runner. A nil runner preserves intent-only behavior.
func NewTaskStateWithRunner(runner ChildTaskRunner) *TaskState {
	return newTaskState(runner)
}

func newTaskState(runner ChildTaskRunner) *TaskState {
	return newTaskStateWithContext(context.Background(), runner)
}

func newTaskStateWithContext(parent context.Context, runner ChildTaskRunner) *TaskState {
	if parent == nil {
		parent = context.Background()
	}
	rootCtx, rootCancel := context.WithCancel(parent)
	bb := ctxmmu.NewBlackboard()
	return &TaskState{
		tasks:            make(map[string]*TaskItem),
		order:            make([]string, 0),
		idempotency:      make(map[string]string),
		maxActive:        DefaultMaxActiveTasks,
		maxBacklog:       DefaultMaxBacklogTasks,
		doneChans:        make(map[string]chan struct{}),
		closeOnce:        make(map[string]*sync.Once),
		runner:           runner,
		rootCtx:          rootCtx,
		rootCancel:       rootCancel,
		cancels:          make(map[string]context.CancelFunc),
		heartbeats:       make(map[string]harnesskit.HeartbeatPulse),
		blackboard:       bb,
		blackboardEpoch:  1,
		synthesizer:      NewCoordinatorSynthesizer(bb),
		compactThreshold: DefaultBlackboardCompactThreshold,
		taskCompact:      make(map[string]CompactBlackboardResult),
		taskPayloadLen:   make(map[string]int64),
	}
}

func (s *TaskState) Synthesizer() *CoordinatorSynthesizer {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.synthesizer
}

func (s *TaskState) SetCompactThreshold(maxInlineBytes int) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if maxInlineBytes < 0 {
		s.compactDisabled = true
		s.compactThreshold = 0
		return
	}
	s.compactDisabled = false
	s.compactThreshold = maxInlineBytes
}

func (s *TaskState) MaterializeTaskResult(ctx context.Context, taskID string) ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("task state is nil")
	}
	s.mu.RLock()
	item, ok := s.tasks[taskID]
	bb := s.blackboard
	var bbRef *BlackboardResultRef
	if ok && item != nil {
		bbRef = item.BlackboardRef
	}
	s.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("task %q not found", taskID)
	}
	if bb == nil || bbRef == nil || bbRef.EntryID == "" {
		return nil, fmt.Errorf("task %q has no blackboard result", taskID)
	}
	ref, err := ReadSubagentArtifactByID(bb, bbRef.EntryID)
	if err != nil {
		return nil, err
	}
	return MaterializeReportBytes(ctx, ref)
}

func (s *TaskState) SynthesizeCompleted(targetTopic string, meta map[string]string) (string, *abi.Ref, error) {
	if s == nil {
		return "", nil, fmt.Errorf("task state is nil")
	}
	s.mu.RLock()
	bb := s.blackboard
	epoch := s.blackboardEpoch
	if epoch == 0 {
		epoch = 1
	}
	entryIDs := make([]string, 0, len(s.order))
	for _, id := range s.order {
		if item, ok := s.tasks[id]; ok && item.State == TaskStateCompleted && item.BlackboardRef != nil && item.BlackboardRef.EntryID != "" {
			entryIDs = append(entryIDs, item.BlackboardRef.EntryID)
		}
	}
	s.mu.RUnlock()
	return SynthesizeBlackboardEntryIDs(bb, entryIDs, targetTopic, epoch, meta)
}

// Spawn validates and creates a new child task intent with capacity enforcement.
func (s *TaskState) Spawn(req TaskSpawnRequest) (TaskSpawnReceipt, error) {
	if s == nil {
		return TaskSpawnReceipt{Status: "error", Error: "task state is nil"}, fmt.Errorf("task state is nil")
	}

	prompt := strings.TrimSpace(req.Prompt)
	if prompt == "" {
		err := fmt.Errorf("task prompt is required and cannot be empty")
		return TaskSpawnReceipt{Status: "error", Error: err.Error()}, err
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		err := fmt.Errorf("task state is closed")
		return TaskSpawnReceipt{Status: "error", Error: err.Error()}, err
	}

	// Scoped idempotency check
	if req.IdempotencyKey != "" {
		if existingID, ok := s.idempotency[req.IdempotencyKey]; ok {
			if existing, found := s.tasks[existingID]; found {
				receipt := TaskSpawnReceipt{
					Status:       "accepted",
					TaskID:       existing.ID,
					SubagentType: existing.SubagentType,
					ReadOnly:     existing.ReadOnly,
					Idempotent:   true,
					CreatedAt:    existing.CreatedAt,
				}
				s.mu.Unlock()
				return receipt, nil
			}
		}
	}

	// Check total capacity
	if len(s.tasks) >= DefaultMaxTotalTasks {
		err := fmt.Errorf("task capacity exceeded: total tasks (%d) reached maximum (%d)", len(s.tasks), DefaultMaxTotalTasks)
		s.mu.Unlock()
		return TaskSpawnReceipt{Status: "error", Error: err.Error()}, err
	}

	// Check active + backlog capacity
	runningCount := s.activeReservationsLocked()
	pendingCount := 0
	for _, t := range s.tasks {
		switch t.State {
		case TaskStatePending:
			pendingCount++
		}
	}
	if runningCount+pendingCount >= s.maxActive+s.maxBacklog {
		err := fmt.Errorf("task admission rejected: active + backlog capacity reached (%d)", s.maxActive+s.maxBacklog)
		s.mu.Unlock()
		return TaskSpawnReceipt{Status: "error", Error: err.Error()}, err
	}

	// Task ID allocation
	taskID := strings.TrimSpace(req.TaskID)
	if taskID != "" {
		if _, exists := s.tasks[taskID]; exists {
			err := fmt.Errorf("task %q already exists", taskID)
			s.mu.Unlock()
			return TaskSpawnReceipt{Status: "error", Error: err.Error()}, err
		}
	} else {
		s.taskSeq++
		taskID = fmt.Sprintf("task-%d", s.taskSeq)
	}

	subagentType := strings.TrimSpace(req.SubagentType)
	if subagentType == "" {
		subagentType = "worker"
	}

	state := TaskStateRunning
	if runningCount >= s.maxActive {
		state = TaskStatePending
	}

	item := &TaskItem{
		ID:             taskID,
		Prompt:         prompt,
		Description:    strings.TrimSpace(req.Description),
		SubagentType:   subagentType,
		ReadOnly:       req.ReadOnly,
		State:          state,
		CreatedAt:      time.Now().UTC(),
		IdempotencyKey: req.IdempotencyKey,
	}

	s.tasks[taskID] = item
	s.order = append(s.order, taskID)
	if req.IdempotencyKey != "" {
		s.idempotency[req.IdempotencyKey] = taskID
	}
	s.doneChans[taskID] = make(chan struct{})
	s.closeOnce[taskID] = &sync.Once{}

	receipt := TaskSpawnReceipt{
		Status:       "accepted",
		TaskID:       taskID,
		SubagentType: subagentType,
		ReadOnly:     req.ReadOnly,
		CreatedAt:    item.CreatedAt,
	}
	shouldStart := state == TaskStateRunning && s.runner != nil
	wq := s.wakeQueue
	s.mu.Unlock()
	if wq != nil {
		wq.RegisterTaskSpawn(taskID)
	}
	if shouldStart {
		s.startTask(taskID)
	}
	return receipt, nil
}

func (s *TaskState) startTask(taskID string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	item, ok := s.tasks[taskID]
	if !ok || s.closed || s.runner == nil || item.State != TaskStateRunning {
		s.mu.Unlock()
		return
	}
	if _, started := s.cancels[taskID]; started {
		s.mu.Unlock()
		return
	}
	ctx, cancel := context.WithCancel(s.rootCtx)
	s.cancels[taskID] = cancel
	runner := s.runner
	sup := s.supervisor
	parentSessionID := s.parentSessionID
	parentGoal := s.parentGoal
	bb := s.blackboard
	epoch := s.blackboardEpoch
	if epoch == 0 {
		epoch = 1
	}
	if bb != nil {
		ctx = WithBlackboardVal(ctx, bb)
	}
	if sup != nil {
		ctx = WithSupervisorVal(ctx, sup)
	}
	req := ChildTaskRunRequest{
		TaskID:          item.ID,
		Prompt:          item.Prompt,
		Description:     item.Description,
		SubagentType:    item.SubagentType,
		ReadOnly:        item.ReadOnly,
		Preamble:        s.preamble,
		Blackboard:      bb,
		BlackboardEpoch: epoch,
		Supervisor:      sup,
	}
	s.executions.Add(1)
	s.mu.Unlock()

	if sup != nil {
		_, _ = sup.Spawn(parentSessionID, taskID, parentGoal)
	}

	go func() {
		defer s.executions.Done()
		if req.ReadOnly && bb != nil {
			if cached, hit := lookupBlackboardTaskResult(bb, req.SubagentType, req.Prompt, epoch); hit {
				_ = s.finishTaskInternal(taskID, cached, nil, false)
				return
			}
		}
		result, err := runner(ctx, req)
		_ = s.finishTaskInternal(taskID, result, err, true)
	}()
}

func (s *TaskState) finishTask(taskID string, result any, runErr error) error {
	return s.finishTaskInternal(taskID, result, runErr, true)
}

func (s *TaskState) finishTaskInternal(taskID string, result any, runErr error, publishToBlackboard bool) error {
	if s == nil {
		return fmt.Errorf("task state is nil")
	}

	storeResult := result != nil && (runErr == nil || errors.Is(runErr, ErrNativeChildTruncated))
	var (
		bbRef       *BlackboardResultRef
		payload     []byte
		isDirectRef bool
	)
	if storeResult {
		s.mu.RLock()
		item, exists := s.tasks[taskID]
		canPublish := exists && !isTerminalTaskState(item.State) && s.blackboard != nil
		bb := s.blackboard
		epoch := s.blackboardEpoch
		if epoch == 0 {
			epoch = 1
		}
		var subagentType string
		if exists && item != nil {
			subagentType = item.SubagentType
		}
		s.mu.RUnlock()

		if canPublish {
			switch result.(type) {
			case *abi.Ref, abi.Ref:
				isDirectRef = true
			}
			meta := map[string]string{"task_id": taskID}
			if subagentType != "" {
				meta["subagent_type"] = subagentType
			}
			if refMeta, _, raw, pubErr := PublishTaskCompletionToBlackboard(bb, taskID, epoch, result, meta); pubErr == nil {
				bbRef = refMeta
				payload = raw
			}
		}
	}

	s.mu.Lock()
	item, exists := s.tasks[taskID]
	if !exists {
		s.mu.Unlock()
		return fmt.Errorf("task %q not found", taskID)
	}
	sup := s.supervisor
	bb := s.blackboard
	epoch := s.blackboardEpoch
	if epoch == 0 {
		epoch = 1
	}
	subagentType := item.SubagentType
	prompt := item.Prompt
	readOnly := item.ReadOnly
	if isTerminalTaskState(item.State) {
		_, wasRunning := s.cancels[taskID]
		delete(s.cancels, taskID)
		var promoted []string
		if wasRunning {
			promoted = s.promotePendingLocked()
		}
		s.mu.Unlock()
		if sup != nil {
			sup.Complete(taskID, runErr)
			sup.AutoReap()
		}
		for _, id := range promoted {
			s.startTask(id)
		}
		return nil
	}
	if cancel := s.cancels[taskID]; cancel != nil {
		cancel()
		delete(s.cancels, taskID)
	}
	if runErr != nil {
		item.State = TaskStateFailed
		item.Error = runErr.Error()
		// A truncated native answer is useful partial output, never a completed
		// child. Keep it visible in wait/status receipts without retaining results
		// from unrelated failures or copying model text into the error channel.
		if errors.Is(runErr, ErrNativeChildTruncated) {
			item.Result = result
		}
	} else {
		item.State = TaskStateCompleted
		item.Result = result
	}
	if bbRef != nil {
		item.BlackboardRef = bbRef
		payloadLen := bbRef.Len
		if payloadLen <= 0 {
			payloadLen = int64(len(payload))
		}
		s.taskPayloadLen[taskID] = payloadLen
		if isDirectRef || (!s.compactDisabled && (s.compactThreshold == 0 || payloadLen > int64(s.compactThreshold))) {
			s.taskCompact[taskID] = BuildCompactBlackboardResult(*bbRef, payload, DefaultBlackboardPreviewBytes)
		}
	}
	item.CompletedAt = time.Now().UTC()
	s.closeTaskLocked(taskID)
	promoted := s.promotePendingLocked()
	wq := s.wakeQueue
	wake := ChildTaskWake{
		TaskID:      taskID,
		State:       item.State,
		Summary:     childTaskWakeSummary(item.Result),
		Error:       item.Error,
		CompletedAt: item.CompletedAt,
	}
	s.mu.Unlock()
	if publishToBlackboard && bb != nil && runErr == nil && result != nil {
		publishBlackboardTaskResult(bb, taskID, subagentType, prompt, readOnly, epoch, result)
	}
	if sup != nil {
		sup.Complete(taskID, runErr)
		sup.AutoReap()
	}
	if wq != nil {
		wq.EnqueueTaskCompletion(wake)
	}
	for _, id := range promoted {
		s.startTask(id)
	}
	return nil
}

func isTerminalTaskState(state string) bool {
	switch state {
	case TaskStateCompleted, TaskStateFailed, TaskStateCancelled, TaskStateTimedOut:
		return true
	default:
		return false
	}
}

func (s *TaskState) closeTaskLocked(taskID string) {
	if once, ok := s.closeOnce[taskID]; ok {
		once.Do(func() {
			if ch, found := s.doneChans[taskID]; found {
				close(ch)
			}
		})
	}
}

func (s *TaskState) activeReservationsLocked() int {
	active := len(s.cancels)
	for id, item := range s.tasks {
		if item.State != TaskStateRunning {
			continue
		}
		if _, started := s.cancels[id]; !started {
			active++
		}
	}
	return active
}

func (s *TaskState) promotePendingLocked() []string {
	if s.closed || s.runner == nil {
		return nil
	}
	running := s.activeReservationsLocked()
	if running >= s.maxActive {
		return nil
	}
	promoted := make([]string, 0, s.maxActive-running)
	for _, id := range s.order {
		item := s.tasks[id]
		if item.State != TaskStatePending {
			continue
		}
		item.State = TaskStateRunning
		promoted = append(promoted, id)
		running++
		if running >= s.maxActive {
			break
		}
	}
	return promoted
}

// Close cancels all admitted children and prevents further spawns.
func (s *TaskState) Close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	s.rootCancel()
	for id, item := range s.tasks {
		if !isTerminalTaskState(item.State) {
			item.State = TaskStateCancelled
			item.Error = "task tools disarmed"
			item.CompletedAt = time.Now().UTC()
			s.closeTaskLocked(id)
		}
	}
	s.cancels = make(map[string]context.CancelFunc)
	s.mu.Unlock()
}

// closeAndWait is the run-owned cleanup boundary. Close remains non-blocking for
// legacy callers; a scoped RunArm additionally joins its own admitted runners so
// no child effects survive the parent invocation.
func (s *TaskState) closeAndWait() {
	if s == nil {
		return
	}
	s.Close()
	s.executions.Wait()
}

func (s *TaskState) RecordHeartbeat(taskID string, pulse harnesskit.HeartbeatPulse) error {
	if s == nil {
		return fmt.Errorf("task state is nil")
	}
	if err := pulse.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.tasks[taskID]; !exists {
		return fmt.Errorf("task %q not found", taskID)
	}
	s.heartbeats[taskID] = pulse
	return nil
}

func (s *TaskState) findStaleTask(ids []string, policy harnesskit.BoundedWaitPolicy, now time.Time) (string, uint64, string, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, id := range ids {
		item, exists := s.tasks[id]
		if !exists || isTerminalTaskState(item.State) {
			continue
		}
		pulse, ok := s.heartbeats[id]
		if !ok {
			pulse = harnesskit.HeartbeatPulse{Timestamp: item.CreatedAt}
		}
		if policy.IsStale(now, pulse) {
			return id, pulse.Seq, item.State, true
		}
	}
	return "", 0, "", false
}

// Wait waits for target child tasks to reach a terminal state or timeout.
func (s *TaskState) Wait(ctx context.Context, req TaskWaitRequest) (TaskWaitReceipt, error) {
	if s == nil {
		return TaskWaitReceipt{Status: "error", Error: "task state is nil"}, fmt.Errorf("task state is nil")
	}
	if req.WaitBounds != nil {
		if err := req.WaitBounds.Validate(); err != nil {
			return TaskWaitReceipt{Status: "error", Error: err.Error()}, err
		}
	}

	s.mu.RLock()
	hasRunner := s.runner != nil
	reactiveWake := s.wakeQueue != nil && s.wakeQueue.reactiveTasks
	var targets []string
	if req.TaskID != "" {
		targets = append(targets, req.TaskID)
	}
	for _, id := range req.TaskIDs {
		trimmed := strings.TrimSpace(id)
		if trimmed != "" {
			already := false
			for _, existing := range targets {
				if existing == trimmed {
					already = true
					break
				}
			}
			if !already {
				targets = append(targets, trimmed)
			}
		}
	}

	// If no targets provided, wait on all known tasks
	if len(targets) == 0 {
		for _, id := range s.order {
			targets = append(targets, id)
		}
	}

	waitAll := true
	if req.WaitAll != nil {
		waitAll = *req.WaitAll
	}

	type waitTarget struct {
		id   string
		done <-chan struct{}
	}
	var pendingTargets []waitTarget
	var pendingIDs []string

	for _, id := range targets {
		item, exists := s.tasks[id]
		if !exists {
			s.mu.RUnlock()
			err := fmt.Errorf("task %q not found", id)
			return TaskWaitReceipt{Status: "error", Error: err.Error()}, err
		}
		if item.State == TaskStateRunning || item.State == TaskStatePending {
			if ch, ok := s.doneChans[id]; ok {
				pendingTargets = append(pendingTargets, waitTarget{id: id, done: ch})
				pendingIDs = append(pendingIDs, id)
			}
		}
	}
	s.mu.RUnlock()

	if reactiveWake {
		if len(pendingTargets) == 0 {
			return s.summarizeWait(targets, "completed")
		}
		return s.summarizeWait(targets, "yielded")
	}

	waitTimeout := time.Duration(req.TimeoutMs) * time.Millisecond
	if req.WaitBounds != nil {
		waitTimeout = req.WaitBounds.HardDeadline
	} else {
		if hasRunner && waitTimeout <= 0 {
			waitTimeout = DefaultTaskWaitTimeout
		}
		if waitTimeout > MaxTaskWaitTimeout {
			waitTimeout = MaxTaskWaitTimeout
		}
	}
	timedOut := false
	var staleWakeup *harnesskit.WakeupEvent
	if len(pendingTargets) > 0 {
		var timer *time.Timer
		var timerC <-chan time.Time
		if waitTimeout > 0 {
			timer = time.NewTimer(waitTimeout)
			defer timer.Stop()
			timerC = timer.C
		}
		var probe *time.Ticker
		var probeC <-chan time.Time
		if req.WaitBounds != nil {
			probe = time.NewTicker(req.WaitBounds.SoftProbeInterval)
			defer probe.Stop()
			probeC = probe.C
		}

		if waitAll {
			for _, pt := range pendingTargets {
				doneThis := false
				for !doneThis {
					select {
					case <-pt.done:
						doneThis = true
					case <-probeC:
						now := time.Now().UTC()
						if staleID, seq, state, stale := s.findStaleTask(pendingIDs, *req.WaitBounds, now); stale {
							staleWakeup = &harnesskit.WakeupEvent{
								Kind:      harnesskit.WakeupBlocked,
								SourceID:  staleID,
								Seq:       seq,
								State:     state,
								Summary:   fmt.Sprintf("task %q heartbeat stale", staleID),
								Timestamp: now,
							}
							timedOut = true
							doneThis = true
						}
					case <-timerC:
						timedOut = true
						doneThis = true
					case <-ctx.Done():
						return s.summarizeWaitWithOptions(targets, "cancelled", req.IncludeFull, nil)
					}
				}
				if timedOut {
					break
				}
			}
		} else {
			wakeCh := make(chan struct{}, len(pendingTargets))
			stopCh := make(chan struct{})
			defer close(stopCh)

			for _, pt := range pendingTargets {
				go func(ch <-chan struct{}) {
					select {
					case <-ch:
						select {
						case wakeCh <- struct{}{}:
						default:
						}
					case <-stopCh:
					}
				}(pt.done)
			}

			waiting := true
			for waiting {
				select {
				case <-wakeCh:
					waiting = false
				case <-probeC:
					now := time.Now().UTC()
					if staleID, seq, state, stale := s.findStaleTask(pendingIDs, *req.WaitBounds, now); stale {
						staleWakeup = &harnesskit.WakeupEvent{
							Kind:      harnesskit.WakeupBlocked,
							SourceID:  staleID,
							Seq:       seq,
							State:     state,
							Summary:   fmt.Sprintf("task %q heartbeat stale", staleID),
							Timestamp: now,
						}
						timedOut = true
						waiting = false
					}
				case <-timerC:
					timedOut = true
					waiting = false
				case <-ctx.Done():
					return s.summarizeWaitWithOptions(targets, "cancelled", req.IncludeFull, nil)
				}
			}
		}
	}

	status := "completed"
	if timedOut {
		status = "timed_out"
	}
	return s.summarizeWaitWithOptions(targets, status, req.IncludeFull, staleWakeup)
}

func (s *TaskState) summarizeWait(targets []string, status string) (TaskWaitReceipt, error) {
	return s.summarizeWaitWithOptions(targets, status, false, nil)
}

func (s *TaskState) summarizeWaitWithWakeup(targets []string, status string, wakeup *harnesskit.WakeupEvent) (TaskWaitReceipt, error) {
	return s.summarizeWaitWithOptions(targets, status, false, wakeup)
}

func (s *TaskState) projectTaskItemLocked(id string, item *TaskItem, includeFull bool) TaskItem {
	cp := *item
	if !includeFull {
		if compact, ok := s.taskCompact[id]; ok {
			cp.Result = compact
		} else if s.compactThreshold == 0 && !s.compactDisabled && cp.BlackboardRef != nil {
			cp.Result = BuildCompactBlackboardResult(*cp.BlackboardRef, nil, DefaultBlackboardPreviewBytes)
		}
	}
	return cp
}

func (s *TaskState) summarizeWaitWithOptions(targets []string, status string, includeFull bool, wakeup *harnesskit.WakeupEvent) (TaskWaitReceipt, error) {
	s.mu.RLock()
	receipt := TaskWaitReceipt{
		Status: status,
		Tasks:  make(map[string]*TaskItem, len(targets)),
	}
	bb := s.blackboard
	epoch := s.blackboardEpoch
	if epoch == 0 {
		epoch = 1
	}
	entryIDs := make([]string, 0, len(targets))

	for _, id := range targets {
		if item, exists := s.tasks[id]; exists {
			cp := s.projectTaskItemLocked(id, item, includeFull)
			receipt.Tasks[id] = &cp
			switch item.State {
			case TaskStateCompleted:
				receipt.Completed++
				if cp.BlackboardRef != nil && cp.BlackboardRef.EntryID != "" {
					entryIDs = append(entryIDs, cp.BlackboardRef.EntryID)
				}
			case TaskStateRunning, TaskStatePending:
				receipt.Running++
			case TaskStateFailed:
				receipt.Failed++
			case TaskStateCancelled:
				receipt.Cancelled++
			case TaskStateTimedOut:
				receipt.TimedOut++
			}
		}
	}
	if wakeup != nil {
		ev := *wakeup
		receipt.Wakeup = &ev
	} else if len(targets) > 0 {
		sourceID := targets[0]
		kind := harnesskit.WakeupCompleted
		switch status {
		case "timed_out":
			kind = harnesskit.WakeupTimeout
		case "cancelled":
			kind = harnesskit.WakeupCanceled
		default:
			if receipt.Failed > 0 && receipt.Completed == 0 {
				kind = harnesskit.WakeupFailed
			} else if receipt.Cancelled > 0 && receipt.Completed == 0 {
				kind = harnesskit.WakeupCanceled
			}
		}
		var seq uint64
		if pulse, ok := s.heartbeats[sourceID]; ok {
			seq = pulse.Seq
		}
		receipt.Wakeup = &harnesskit.WakeupEvent{
			Kind:      kind,
			SourceID:  sourceID,
			Seq:       seq,
			State:     status,
			Timestamp: time.Now().UTC(),
		}
	}
	s.mu.RUnlock()

	if len(entryIDs) >= 1 && bb != nil {
		if synthID, synthRef, err := SynthesizeBlackboardEntryIDs(bb, entryIDs, DefaultSubagentWaitTopic, epoch, map[string]string{"status": status}); err == nil {
			receipt.SynthesizedEntryID = synthID
			receipt.SynthesizedRef = synthRef
		}
	}
	return receipt, nil
}

// Status returns lifecycle details for a specific task or all known tasks.
func (s *TaskState) Status(req TaskStatusRequest) (TaskStatusReceipt, error) {
	if s == nil {
		return TaskStatusReceipt{Error: "task state is nil"}, fmt.Errorf("task state is nil")
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	receipt := TaskStatusReceipt{
		Tasks: make([]TaskItem, 0),
	}

	if req.TaskID != "" {
		item, exists := s.tasks[req.TaskID]
		if !exists {
			err := fmt.Errorf("task %q not found", req.TaskID)
			receipt.Error = err.Error()
			return receipt, err
		}
		receipt.Tasks = append(receipt.Tasks, s.projectTaskItemLocked(req.TaskID, item, false))
		receipt.Total = 1
		switch item.State {
		case TaskStateRunning:
			receipt.Active = 1
		case TaskStatePending:
			receipt.Pending = 1
		case TaskStateCompleted:
			receipt.Completed = 1
		case TaskStateFailed:
			receipt.Failed = 1
		case TaskStateCancelled:
			receipt.Cancelled = 1
		}
		return receipt, nil
	}

	for _, id := range s.order {
		item := s.tasks[id]
		if req.Limit <= 0 || len(receipt.Tasks) < req.Limit {
			receipt.Tasks = append(receipt.Tasks, s.projectTaskItemLocked(id, item, false))
		}
		receipt.Total++
		switch item.State {
		case TaskStateRunning:
			receipt.Active++
		case TaskStatePending:
			receipt.Pending++
		case TaskStateCompleted:
			receipt.Completed++
		case TaskStateFailed:
			receipt.Failed++
		case TaskStateCancelled:
			receipt.Cancelled++
		}
	}

	return receipt, nil
}

// Cancel cancels a pending or running child task.
func (s *TaskState) Cancel(req TaskCancelRequest) (TaskCancelReceipt, error) {
	if s == nil {
		return TaskCancelReceipt{Status: "error", Error: "task state is nil"}, fmt.Errorf("task state is nil")
	}

	taskID := strings.TrimSpace(req.TaskID)
	if taskID == "" {
		err := fmt.Errorf("task_id is required for cancel")
		return TaskCancelReceipt{Status: "error", Error: err.Error()}, err
	}

	s.mu.Lock()

	item, exists := s.tasks[taskID]
	if !exists {
		s.mu.Unlock()
		err := fmt.Errorf("task %q not found", taskID)
		return TaskCancelReceipt{Status: "not_found", TaskID: taskID, Error: err.Error()}, err
	}

	if isTerminalTaskState(item.State) {
		receipt := TaskCancelReceipt{
			Status:    item.State,
			TaskID:    taskID,
			Cancelled: false,
		}
		s.mu.Unlock()
		return receipt, nil
	}

	wasRunning := item.State == TaskStateRunning
	item.State = TaskStateCancelled
	item.CompletedAt = time.Now().UTC()
	if req.Reason != "" {
		item.Error = req.Reason
	} else {
		item.Error = "task cancelled by operator"
	}

	cancel := s.cancels[taskID]
	if !wasRunning {
		delete(s.cancels, taskID)
	}
	s.closeTaskLocked(taskID)
	receipt := TaskCancelReceipt{
		Status:    "cancelled",
		TaskID:    taskID,
		Cancelled: true,
	}
	wq := s.wakeQueue
	wake := ChildTaskWake{
		TaskID:      taskID,
		State:       item.State,
		Error:       item.Error,
		CompletedAt: item.CompletedAt,
	}
	s.mu.Unlock()
	if wq != nil {
		wq.EnqueueTaskCompletion(wake)
	}
	if cancel != nil {
		cancel()
	}
	return receipt, nil
}

// CompleteTask transitions a task to completed or failed state with optional result payload.
func (s *TaskState) CompleteTask(taskID string, result any, err error) error {
	return s.finishTask(taskID, result, err)
}

// GetTasks returns a copy of all current tasks.
func (s *TaskState) GetTasks() []TaskItem {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]TaskItem, 0, len(s.order))
	for _, id := range s.order {
		if item, ok := s.tasks[id]; ok {
			out = append(out, *item)
		}
	}
	return out
}

// taskEngine implements abi.Engine for task_spawn, task_wait, task_status, and task_cancel.
type taskEngine struct {
	state *TaskState
	mu    sync.RWMutex
}

func (e *taskEngine) Caps() []abi.Capability { return nil }
func (e *taskEngine) WeightBearing() bool    { return false }

func (e *taskEngine) getState(ctx context.Context) *TaskState {
	if st := taskStateFromContext(ctx); st != nil {
		return st
	}
	if e != nil && e.state != nil {
		return e.state
	}
	return armedTaskTools.Load()
}

func (e *taskEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, _ := decodeCallArgs(ctx, c.Args)
	st := e.getState(ctx)
	if st == nil {
		errResp, _ := json.Marshal(map[string]any{"status": "error", "error": "task tools are unarmed"})
		return engineResult(ctx, c, body, errResp, true, RungNameTask), nil
	}

	switch c.Tool {
	case ToolTaskSpawn:
		var req TaskSpawnRequest
		if len(body) > 0 {
			if err := json.Unmarshal(body, &req); err != nil {
				errResp, _ := json.Marshal(TaskSpawnReceipt{Status: "error", Error: fmt.Sprintf("invalid arguments JSON: %v", err)})
				return engineResult(ctx, c, body, errResp, true, EngineTaskSpawn), nil
			}
		}
		receipt, err := st.Spawn(req)
		respBytes, _ := json.Marshal(receipt)
		return engineResult(ctx, c, body, respBytes, err != nil, EngineTaskSpawn), nil

	case ToolTaskWait:
		var req TaskWaitRequest
		if len(body) > 0 {
			if err := json.Unmarshal(body, &req); err != nil {
				errResp, _ := json.Marshal(TaskWaitReceipt{Status: "error", Error: fmt.Sprintf("invalid arguments JSON: %v", err)})
				return engineResult(ctx, c, body, errResp, true, EngineTaskWait), nil
			}
		}
		receipt, err := st.Wait(ctx, req)
		respBytes, _ := json.Marshal(receipt)
		return engineResult(ctx, c, body, respBytes, err != nil, EngineTaskWait), nil

	case ToolTaskStatus:
		var req TaskStatusRequest
		if len(body) > 0 {
			if err := json.Unmarshal(body, &req); err != nil {
				errResp, _ := json.Marshal(TaskStatusReceipt{Error: fmt.Sprintf("invalid arguments JSON: %v", err)})
				return engineResult(ctx, c, body, errResp, true, EngineTaskStatus), nil
			}
		}
		receipt, err := st.Status(req)
		respBytes, _ := json.Marshal(receipt)
		return engineResult(ctx, c, body, respBytes, err != nil, EngineTaskStatus), nil

	case ToolTaskCancel:
		var req TaskCancelRequest
		if len(body) > 0 {
			if err := json.Unmarshal(body, &req); err != nil {
				errResp, _ := json.Marshal(TaskCancelReceipt{Status: "error", Error: fmt.Sprintf("invalid arguments JSON: %v", err)})
				return engineResult(ctx, c, body, errResp, true, EngineTaskCancel), nil
			}
		}
		receipt, err := st.Cancel(req)
		respBytes, _ := json.Marshal(receipt)
		return engineResult(ctx, c, body, respBytes, err != nil, EngineTaskCancel), nil

	default:
		return engineResult(ctx, c, body, []byte(fmt.Sprintf(`{"error":"unknown tool %q"}`, c.Tool)), true, RungNameTask), nil
	}
}

// taskToolGate adjudicates task tools (spawn, wait, status, cancel), pinning the engine.
type taskToolGate struct{}

func (taskToolGate) Caps() []abi.Capability { return nil }

func (taskToolGate) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	if c == nil || (taskStateFromContext(ctx) == nil && armedTaskTools.Load() == nil) {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameTask}
	}
	switch c.Tool {
	case ToolTaskSpawn:
		c.Engine = EngineTaskSpawn
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameTask}
	case ToolTaskWait:
		c.Engine = EngineTaskWait
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameTask}
	case ToolTaskStatus:
		c.Engine = EngineTaskStatus
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameTask}
	case ToolTaskCancel:
		c.Engine = EngineTaskCancel
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameTask}
	default:
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameTask}
	}
}

var (
	armedTaskTools   atomic.Pointer[TaskState]
	taskGateOnce     sync.Once
	taskEnginesOnce  sync.Once
	activeTaskEngine *taskEngine
)

type taskStateContextKey struct{}
type blackboardKey struct{}
type subagentSupervisorKey struct{}

func WithBlackboardVal(ctx context.Context, bb *ctxmmu.Blackboard) context.Context {
	if bb == nil {
		return ctx
	}
	return context.WithValue(ctx, blackboardKey{}, bb)
}

func BlackboardOf(ctx context.Context) *ctxmmu.Blackboard {
	if ctx == nil {
		return nil
	}
	bb, _ := ctx.Value(blackboardKey{}).(*ctxmmu.Blackboard)
	return bb
}

func WithSupervisorVal(ctx context.Context, sup *SubagentSupervisor) context.Context {
	if sup == nil {
		return ctx
	}
	return context.WithValue(ctx, subagentSupervisorKey{}, sup)
}

func SupervisorOf(ctx context.Context) *SubagentSupervisor {
	if ctx == nil {
		return nil
	}
	sup, _ := ctx.Value(subagentSupervisorKey{}).(*SubagentSupervisor)
	return sup
}

func SubagentBlackboardTopic(subagentType string) string {
	t := strings.TrimSpace(subagentType)
	if t == "" {
		t = "worker"
	}
	return "subagent:" + t
}

func taskPromptHash(prompt string) string {
	sum := sha256.Sum256([]byte(strings.TrimSpace(prompt)))
	return hex.EncodeToString(sum[:])
}

func publishBlackboardTaskResult(bb *ctxmmu.Blackboard, taskID, subagentType, prompt string, readOnly bool, epoch uint64, result any) {
	if bb == nil || result == nil {
		return
	}
	topic := SubagentBlackboardTopic(subagentType)
	meta := map[string]string{
		"task_id":       taskID,
		"subagent_type": subagentType,
		"prompt_hash":   taskPromptHash(prompt),
		"read_only":     strconv.FormatBool(readOnly),
	}
	switch v := result.(type) {
	case *abi.Ref:
		if v == nil {
			return
		}
		meta["encoding"] = "ref"
		_, _ = PublishSubagentArtifact(bb, topic, v, epoch, taskID, meta)
	case string:
		meta["encoding"] = "string"
		_, _, _ = PublishSubagentPayload(bb, topic, []byte(v), epoch, taskID, meta)
	case []byte:
		meta["encoding"] = "bytes"
		cp := append([]byte(nil), v...)
		_, _, _ = PublishSubagentPayload(bb, topic, cp, epoch, taskID, meta)
	default:
		raw, err := json.Marshal(v)
		if err != nil {
			return
		}
		meta["encoding"] = "json"
		_, _, _ = PublishSubagentPayload(bb, topic, raw, epoch, taskID, meta)
	}
}

func lookupBlackboardTaskResult(bb *ctxmmu.Blackboard, subagentType, prompt string, epoch uint64) (any, bool) {
	if bb == nil {
		return nil, false
	}
	topic := SubagentBlackboardTopic(subagentType)
	wantHash := taskPromptHash(prompt)
	entries := bb.Subscribe(topic)
	for i := len(entries) - 1; i >= 0; i-- {
		e := entries[i]
		if e == nil || e.Ref == nil || e.Epoch != epoch {
			continue
		}
		if e.Metadata["prompt_hash"] != wantHash {
			continue
		}
		switch e.Metadata["encoding"] {
		case "ref":
			return e.Ref, true
		case "string":
			return string(e.Ref.Inline), true
		case "bytes":
			return append([]byte(nil), e.Ref.Inline...), true
		case "json":
			var decoded any
			if err := json.Unmarshal(e.Ref.Inline, &decoded); err == nil {
				return decoded, true
			}
			return string(e.Ref.Inline), true
		default:
			if e.Ref.Kind == abi.RefInline {
				return string(e.Ref.Inline), true
			}
			return e.Ref, true
		}
	}
	return nil, false
}

func (s *TaskState) SetSupervisor(sup *SubagentSupervisor, parentSessionID string, parentGoal *GoalDescriptor) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.supervisor = sup
	s.parentSessionID = parentSessionID
	s.parentGoal = parentGoal
}

func (s *TaskState) Supervisor() *SubagentSupervisor {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.supervisor
}

func (s *TaskState) SetBlackboard(bb *ctxmmu.Blackboard, epoch uint64) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.blackboard = bb
	if bb != nil {
		s.synthesizer = NewCoordinatorSynthesizer(bb)
	}
	if epoch == 0 {
		epoch = 1
	}
	s.blackboardEpoch = epoch
}

func (s *TaskState) Blackboard() *ctxmmu.Blackboard {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.blackboard
}

func (s *TaskState) BlackboardEpoch() uint64 {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.blackboardEpoch
}

func (s *TaskState) SetBlackboardEpoch(epoch uint64) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if epoch == 0 {
		epoch = 1
	}
	s.blackboardEpoch = epoch
}

func (s *TaskState) InvalidateBlackboardEpoch(epoch uint64) int {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	bb := s.blackboard
	s.mu.RUnlock()
	if bb == nil {
		return 0
	}
	return bb.InvalidateEpoch(epoch)
}

type childTaskRunConfig struct {
	maxActive  int
	maxBacklog int
	runner     ChildTaskRunner
}

// WithChildTaskRunner gives one RunArm invocation its own bounded child task
// namespace. The state is created when the arm starts, inherited by kernel
// dispatch through context, and cancelled and joined before the arm returns.
func WithChildTaskRunner(maxActive, maxBacklog int, runner ChildTaskRunner) RunOption {
	return func(c *runConfig) {
		c.childTasks = &childTaskRunConfig{
			maxActive:  maxActive,
			maxBacklog: maxBacklog,
			runner:     runner,
		}
		c.taskTools = true
	}
}

func WithTaskBlackboard(bb *ctxmmu.Blackboard) RunOption {
	return func(c *runConfig) {
		c.taskBlackboard = bb
	}
}

func WithBlackboardCompactThreshold(maxInlineBytes int) RunOption {
	return func(c *runConfig) {
		v := maxInlineBytes
		c.taskCompactThreshold = &v
	}
}

func (c *runConfig) bindChildTaskState(ctx context.Context) context.Context {
	if c == nil {
		return ctx
	}
	if c.childTasks == nil {
		if c.blackboard != nil {
			ctx = WithBlackboardVal(ctx, c.blackboard)
		}
		if c.subagentSupervisor != nil {
			ctx = WithSupervisorVal(ctx, c.subagentSupervisor)
		}
		return ctx
	}
	st := newTaskStateWithContext(ctx, c.childTasks.runner)
	st.SetLimits(c.childTasks.maxActive, c.childTasks.maxBacklog)
	sup := c.subagentSupervisor
	if sup == nil {
		sup = NewSubagentSupervisor(c.childTasks.maxActive)
	}
	bb := c.blackboard
	if bb == nil {
		bb = c.taskBlackboard
	}
	if bb == nil {
		bb = ctxmmu.NewBlackboard()
	}
	epoch := c.blackboardEpoch
	if epoch == 0 {
		epoch = 1
	}
	parentSessionID := strings.TrimSpace(c.sessionCheckpointID)
	if parentSessionID == "" {
		parentSessionID = strings.TrimSpace(c.trace)
	}
	if parentSessionID == "" {
		parentSessionID = "run"
	}
	var parentGoal *GoalDescriptor
	if c.goalAnchor != nil {
		parentGoal = &GoalDescriptor{
			GoalID:          parentSessionID,
			Description:     c.goalAnchor.Objective,
			ReadOnly:        true,
			ParentSessionID: parentSessionID,
		}
	}
	st.SetSupervisor(sup, parentSessionID, parentGoal)
	st.SetBlackboard(bb, epoch)
	if c.taskCompactThreshold != nil {
		st.SetCompactThreshold(*c.taskCompactThreshold)
	}
	c.taskState = st
	if c.reactiveTaskWake != nil && c.toolTerminalWake == nil {
		c.toolTerminalWake = NewSessionWakeQueue(c.trace, WithWakeGraceBatcher(c.reactiveTaskWake.grace, c.reactiveTaskWake.heartbeat))
		c.ownsWakeQueue = true
	}
	if c.toolTerminalWake != nil && c.toolTerminalWake.reactiveTasks {
		st.SetWakeQueue(c.toolTerminalWake)
	}
	registerTaskToolRuntime()
	ctx = withTaskState(ctx, st)
	ctx = WithBlackboardVal(ctx, bb)
	ctx = WithSupervisorVal(ctx, sup)
	return ctx
}

func (c *runConfig) closeChildTaskState() {
	if c == nil {
		return
	}
	if c.taskState != nil {
		st := c.taskState
		st.closeAndWait()
		if sup := st.Supervisor(); sup != nil {
			sup.TeardownParent(st.parentSessionID)
		}
		c.taskState = nil
	}
	if c.ownsWakeQueue && c.toolTerminalWake != nil {
		c.toolTerminalWake.StopTimers()
		c.ownsWakeQueue = false
	}
}

func withTaskState(ctx context.Context, state *TaskState) context.Context {
	if state == nil {
		return ctx
	}
	return context.WithValue(ctx, taskStateContextKey{}, state)
}

func taskStateFromContext(ctx context.Context) *TaskState {
	if ctx == nil {
		return nil
	}
	state, _ := ctx.Value(taskStateContextKey{}).(*TaskState)
	return state
}

func registerTaskToolRuntime() {
	taskEnginesOnce.Do(func() {
		activeTaskEngine = &taskEngine{}
		abi.RegisterEngine(EngineTaskSpawn, activeTaskEngine)
		abi.RegisterEngine(EngineTaskWait, activeTaskEngine)
		abi.RegisterEngine(EngineTaskStatus, activeTaskEngine)
		abi.RegisterEngine(EngineTaskCancel, activeTaskEngine)
	})

	taskGateOnce.Do(func() {
		abi.RegisterAdjudicator(taskToolRank, taskToolGate{})
	})
}

// SetLimits updates the max active and backlog capacity limits.
func (s *TaskState) SetLimits(maxActive, maxBacklog int) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if maxActive > 0 {
		s.maxActive = maxActive
	}
	if maxBacklog > 0 {
		s.maxBacklog = maxBacklog
	}
}

// Limits returns the current max active and backlog capacity limits.
func (s *TaskState) Limits() (maxActive, maxBacklog int) {
	if s == nil {
		return 0, 0
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.maxActive, s.maxBacklog
}

// ArmTaskTools initializes the native child task tools, registers their engines,
// installs the adjudicator gate once, and returns the planner-facing ToolDef declarations.
func ArmTaskTools() ([]ToolDef, error) {
	return ArmTaskToolsWithLimits(DefaultMaxActiveTasks, DefaultMaxBacklogTasks)
}

// ArmTaskToolsWithLimits initializes the native child task tools with explicit capacity limits,
// registers their engines, installs the adjudicator gate once, and returns planner ToolDefs.
func ArmTaskToolsWithLimits(maxActive, maxBacklog int) ([]ToolDef, error) {
	return ArmTaskToolsWithRunner(maxActive, maxBacklog, nil)
}

// ArmTaskToolsWithRunner arms bounded task execution through runner. Passing a
// nil runner preserves the intent-only task lifecycle used by legacy callers.
func ArmTaskToolsWithRunner(maxActive, maxBacklog int, runner ChildTaskRunner) ([]ToolDef, error) {
	st := NewTaskStateWithRunner(runner)
	if maxActive > 0 {
		st.maxActive = maxActive
	}
	if maxBacklog > 0 {
		st.maxBacklog = maxBacklog
	}
	if old := armedTaskTools.Swap(st); old != nil {
		old.Close()
	}

	registerTaskToolRuntime()

	return TaskToolCatalog(), nil
}

// DisarmTaskTools unarms the task tools, restoring the inactive state.
func DisarmTaskTools() {
	if old := armedTaskTools.Swap(nil); old != nil {
		old.Close()
	}
}

// GetActiveTaskState returns the active TaskState, or nil if unarmed.
func GetActiveTaskState() *TaskState {
	return armedTaskTools.Load()
}

// TaskToolCatalog renders the task tools as loop ToolDefs. Empty when unarmed.
func TaskToolCatalog() []ToolDef {
	if armedTaskTools.Load() == nil {
		return nil
	}
	return taskToolDefs()
}

func taskToolDefs() []ToolDef {
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolTaskSpawn,
				Description: "Spawn a child agent task with prompt-scoped intent admission, capacity check, and stable handle return.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "prompt": {
      "type": "string",
      "description": "Task prompt, instructions, or goal for the child agent"
    },
    "description": {
      "type": "string",
      "description": "Short summary or label for the child task"
    },
    "task_id": {
      "type": "string",
      "description": "Optional unique identifier for the task; generated if omitted"
    },
    "subagent_type": {
      "type": "string",
      "description": "Optional specialized subagent profile or role (e.g. worker, researcher, explore)"
    },
    "read_only": {
      "type": "boolean",
      "description": "Whether the task is read-only / effect-safe"
    },
    "idempotency_key": {
      "type": "string",
      "description": "Optional idempotency key to prevent duplicate spawn submissions"
    }
  },
  "required": ["prompt"]
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolTaskWait,
				Description: "Wait for child tasks to reach a terminal state (completed, failed, or timed out) or until timeout.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "task_ids": {
      "type": "array",
      "items": {"type": "string"},
      "description": "List of task IDs to wait on. If omitted, waits on all known active child tasks."
    },
    "task_id": {
      "type": "string",
      "description": "Optional single task ID to wait on"
    },
    "timeout_ms": {
      "type": "integer",
      "description": "Optional timeout in milliseconds"
    },
    "wait_all": {
      "type": "boolean",
      "description": "If true, waits for all specified tasks; if false, wakes on the first ready/terminal task"
    },
    "include_full": {
      "type": "boolean",
      "description": "If true, returns full task payloads inline instead of compact blackboard references"
    }
  }
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolTaskStatus,
				Description: "Inspect the lifecycle status, execution state, and progress of child tasks without blocking.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "task_id": {
      "type": "string",
      "description": "Optional task ID to inspect. If omitted, returns status across active and completed tasks."
    },
    "limit": {
      "type": "integer",
      "description": "Maximum number of tasks to return"
    }
  }
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolTaskCancel,
				Description: "Cancel or abort a pending or running child task by ID.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "task_id": {
      "type": "string",
      "description": "The unique task ID to cancel"
    },
    "reason": {
      "type": "string",
      "description": "Optional cancellation reason"
    }
  },
  "required": ["task_id"]
}`),
			},
		},
	}
}

// taskToolMeta returns the vDSO / consistency scope metadata for task tools.
func taskToolMeta(tool string) (map[string]string, bool) {
	if armedTaskTools.Load() == nil {
		return nil, false
	}
	switch tool {
	case ToolTaskSpawn:
		return map[string]string{
			"readOnlyHint":   "false",
			"idempotentHint": "false",
			"consistency":    "BEST_EFFORT",
		}, true
	case ToolTaskWait:
		return map[string]string{
			"readOnlyHint":   "true",
			"idempotentHint": "false",
			"consistency":    "BEST_EFFORT",
		}, true
	case ToolTaskStatus:
		return map[string]string{
			"readOnlyHint":   "true",
			"idempotentHint": "false",
			"consistency":    "BEST_EFFORT",
		}, true
	case ToolTaskCancel:
		return map[string]string{
			"readOnlyHint":   "false",
			"idempotentHint": "true",
			"destructive":    "true",
			"consistency":    "BEST_EFFORT",
		}, true
	default:
		return nil, false
	}
}

// taskToolAllow returns the tool names admitted when task tools are armed.
func taskToolAllow() []string {
	if armedTaskTools.Load() == nil {
		return nil
	}
	return taskToolNames()
}

func taskToolNames() []string {
	return []string{ToolTaskSpawn, ToolTaskWait, ToolTaskStatus, ToolTaskCancel}
}
