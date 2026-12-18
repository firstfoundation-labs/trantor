package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"firstfoundation.si/trantor/internal/abi"
)

const (
	ToolNewContext             = "new_context"
	PosthorseResetDeferredType = "posthorse-reset-deferred"

	MaxNewContextHandoffChars  = 20000
	MaxAutomaticHandoffChars   = 40000
	NewContextPageMarginTokens = 1000
	MinUsableContextTokens     = 10000

	EmptyNewContextHandoff = "Fresh context. Restore relevant notes and history before continuing."
)

var (
	ErrNewContextOutsideForegroundBatch = errors.New("agent: request new_context from the current foreground tool batch")

	activeNewContext atomic.Pointer[NewContextCoordinator]
)

type ResetOutcomeKind string

const (
	ResetOutcomeNoReset ResetOutcomeKind = "no-reset"
	ResetOutcomeReset   ResetOutcomeKind = "reset"
)

type ResetNoResetReason string

const (
	ResetReasonAbsent  ResetNoResetReason = "absent"
	ResetReasonFailed  ResetNoResetReason = "failed"
	ResetReasonAborted ResetNoResetReason = "aborted"
)

type ResetOutcome struct {
	Kind    ResetOutcomeKind   `json:"kind"`
	Reason  ResetNoResetReason `json:"reason,omitempty"`
	Handoff string             `json:"handoff,omitempty"`
}

type ToolBatchReceipt struct {
	ToolCallID string
	IsError    bool
}

type ResetBatchSettlement struct {
	Reset      ResetOutcome
	Terminates bool
}

type resetStateKind uint8

const (
	resetStatePending resetStateKind = iota
	resetStateSettled
	resetStateFailed
)

type foregroundCall struct {
	id         string
	terminate  bool
	state      resetStateKind
	hasHandoff bool
	handoff    string
}

type ResetRequests struct {
	mu     sync.Mutex
	active map[string]*foregroundCall
	roots  map[string]*foregroundCall
}

func NewResetRequests() *ResetRequests {
	return &ResetRequests{
		active: make(map[string]*foregroundCall),
		roots:  make(map[string]*foregroundCall),
	}
}

func (r *ResetRequests) Clear() {
	r.mu.Lock()
	defer r.mu.Unlock()
	clear(r.active)
	clear(r.roots)
}

func (r *ResetRequests) Start(toolCallID, parentToolCallID string) {
	if toolCallID == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	var root *foregroundCall
	if parentToolCallID == "" {
		root = &foregroundCall{
			id:    toolCallID,
			state: resetStatePending,
		}
	} else {
		root = r.active[parentToolCallID]
	}
	if root == nil {
		return
	}
	if parentToolCallID != "" {
		if _, ok := r.active[root.id]; !ok {
			return
		}
	}
	r.active[toolCallID] = root
	if parentToolCallID == "" {
		r.roots[root.id] = root
	}
}

func (r *ResetRequests) Finish(toolCallID string, isError, terminate bool) {
	if toolCallID == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	root := r.active[toolCallID]
	delete(r.active, toolCallID)
	if root == nil {
		return
	}
	if toolCallID == root.id {
		root.terminate = terminate
	}
	if root.state != resetStatePending {
		return
	}
	if isError {
		root.state = resetStateFailed
	} else if toolCallID == root.id {
		root.state = resetStateSettled
	}
}

func (r *ResetRequests) Request(toolCallID, handoff string) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	root := r.active[toolCallID]
	if root == nil {
		return ErrNewContextOutsideForegroundBatch
	}
	if _, ok := r.active[root.id]; !ok {
		return ErrNewContextOutsideForegroundBatch
	}
	if root.state == resetStatePending && !root.hasHandoff {
		root.hasHandoff = true
		root.handoff = handoff
	}
	return nil
}

func (r *ResetRequests) Settle(results []ToolBatchReceipt, aborted bool) ResetBatchSettlement {
	r.mu.Lock()
	defer r.mu.Unlock()

	terminates := len(results) > 0
	states := make([]*foregroundCall, len(results))
	for i, res := range results {
		root := r.roots[res.ToolCallID]
		if root == nil || !root.terminate {
			terminates = false
		}
		if res.IsError {
			states[i] = &foregroundCall{state: resetStateFailed}
		} else if root != nil {
			cp := *root
			states[i] = &cp
		}
	}

	clear(r.active)
	clear(r.roots)

	return ResetBatchSettlement{
		Reset:      resolveResetOutcome(states, aborted),
		Terminates: terminates,
	}
}

func resolveResetOutcome(states []*foregroundCall, aborted bool) ResetOutcome {
	for _, st := range states {
		if st != nil && st.state == resetStateFailed {
			return ResetOutcome{Kind: ResetOutcomeNoReset, Reason: ResetReasonFailed}
		}
	}
	for _, st := range states {
		if st != nil && st.state == resetStateSettled && st.hasHandoff {
			if aborted {
				return ResetOutcome{Kind: ResetOutcomeNoReset, Reason: ResetReasonAborted}
			}
			return ResetOutcome{Kind: ResetOutcomeReset, Handoff: st.handoff}
		}
	}
	return ResetOutcome{Kind: ResetOutcomeNoReset, Reason: ResetReasonAbsent}
}

type FreshCapacityConfig struct {
	ContextWindow      int
	ReserveTokens      int
	CompactionEnabled  bool
	SystemPromptTokens int
	GuidanceTokens     int
	ToolTokens         int
	PendingTokens      int
	CapChars           int
}

func AutomaticHandoffCap(contextWindow int) int {
	if contextWindow <= 0 {
		return MaxNewContextHandoffChars
	}
	scaled := contextWindow / 10
	if scaled < MaxNewContextHandoffChars {
		return MaxNewContextHandoffChars
	}
	if scaled > MaxAutomaticHandoffChars {
		return MaxAutomaticHandoffChars
	}
	return scaled
}

func FreshPayloadChars(cfg FreshCapacityConfig) int {
	capChars := cfg.CapChars
	if capChars <= 0 {
		capChars = MaxNewContextHandoffChars
	}
	if cfg.ContextWindow <= 0 {
		return capChars
	}
	usable := cfg.ContextWindow - cfg.ReserveTokens
	line := cfg.ContextWindow
	if cfg.CompactionEnabled && usable >= MinUsableContextTokens {
		line = usable + 1
	}
	availTokens := line - NewContextPageMarginTokens - cfg.SystemPromptTokens - cfg.GuidanceTokens - cfg.ToolTokens - cfg.PendingTokens
	if availTokens <= 0 {
		return 0
	}
	chars := (availTokens / 2) * 4
	if chars > capChars {
		return capChars
	}
	return chars
}

type NewContextConfig struct {
	SessionID       string
	Capacity        FreshCapacityConfig
	BackgroundTasks []string
}

type NewContextRequestReceipt struct {
	Status                  string `json:"status"`
	Deferred                bool   `json:"deferred,omitempty"`
	DeferredType            string `json:"deferred_type,omitempty"`
	DeferredReason          string `json:"deferred_reason,omitempty"`
	SessionID               string `json:"session_id,omitempty"`
	HandoffChars            int    `json:"handoff_chars"`
	LimitChars              int    `json:"limit_chars"`
	BackgroundWorkPreserved bool   `json:"background_work_preserved"`
	Message                 string `json:"message"`
}

type NewContextCommitResult struct {
	Committed               bool
	Deferred                bool
	DeferredType            string
	DeferredReason          string
	Outcome                 ResetOutcome
	Terminates              bool
	SessionID               string
	Epoch                   int
	Handoff                 string
	HandoffChars            int
	LimitChars              int
	TokensBefore            int
	TokensAfter             int
	DroppedMessages         int
	BackgroundWorkPreserved bool
	BackgroundTasks         []string
	Messages                []Message
}

type NewContextCoordinator struct {
	mu              sync.Mutex
	sessionID       string
	epoch           int
	capacity        FreshCapacityConfig
	backgroundTasks []string
	requests        *ResetRequests
}

func NewNewContextCoordinator(cfg NewContextConfig) *NewContextCoordinator {
	bg := append([]string(nil), cfg.BackgroundTasks...)
	return &NewContextCoordinator{
		sessionID:       cfg.SessionID,
		capacity:        cfg.Capacity,
		backgroundTasks: bg,
		requests:        NewResetRequests(),
	}
}

func (c *NewContextCoordinator) SessionID() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.sessionID
}

func (c *NewContextCoordinator) Epoch() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.epoch
}

func (c *NewContextCoordinator) BackgroundTasks() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.backgroundTasks...)
}

func (c *NewContextCoordinator) SetCapacity(cfg FreshCapacityConfig) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.capacity = cfg
}

func (c *NewContextCoordinator) FreshPayloadLimit(pendingTokens int) int {
	c.mu.Lock()
	cfg := c.capacity
	c.mu.Unlock()
	cfg.PendingTokens += pendingTokens
	return FreshPayloadChars(cfg)
}

func (c *NewContextCoordinator) ClearTurn() {
	c.requests.Clear()
}

func (c *NewContextCoordinator) StartTool(toolCallID, parentToolCallID string) {
	c.requests.Start(toolCallID, parentToolCallID)
}

func (c *NewContextCoordinator) FinishTool(toolCallID string, isError, terminate bool) {
	c.requests.Finish(toolCallID, isError, terminate)
}

func (c *NewContextCoordinator) RequestReset(toolCallID, handoff string) (NewContextRequestReceipt, error) {
	trimmed := strings.TrimSpace(handoff)
	if trimmed == "" {
		trimmed = EmptyNewContextHandoff
	}
	limit := c.FreshPayloadLimit(0)
	if err := c.requests.Request(toolCallID, trimmed); err != nil {
		return NewContextRequestReceipt{}, err
	}
	sid := c.SessionID()
	if len(trimmed) > limit {
		reason := fmt.Sprintf(
			"Posthorse reset deferred: requested handoff (%d chars) exceeds half fresh operational capacity (%d chars). The current context is unchanged; save fuller state in notes or retry with a shorter handoff.",
			len(trimmed), limit,
		)
		return NewContextRequestReceipt{
			Status:                  "deferred",
			Deferred:                true,
			DeferredType:            PosthorseResetDeferredType,
			DeferredReason:          reason,
			SessionID:               sid,
			HandoffChars:            len(trimmed),
			LimitChars:              limit,
			BackgroundWorkPreserved: true,
			Message:                 reason,
		}, nil
	}
	return NewContextRequestReceipt{
		Status:                  "requested",
		SessionID:               sid,
		HandoffChars:            len(trimmed),
		LimitChars:              limit,
		BackgroundWorkPreserved: true,
		Message:                 "Requested a fresh in-place context after the current foreground tools succeed. Session UUID and background work continue across the reset.",
	}, nil
}

func (c *NewContextCoordinator) SettleAndCommit(messages []Message, results []ToolBatchReceipt, aborted bool, pendingTokens int) NewContextCommitResult {
	settlement := c.requests.Settle(results, aborted)

	c.mu.Lock()
	sid := c.sessionID
	epoch := c.epoch
	capCfg := c.capacity
	bg := append([]string(nil), c.backgroundTasks...)
	c.mu.Unlock()

	tokensBefore := EstimateMessagesTokensForTailCut(messages)
	base := NewContextCommitResult{
		Outcome:                 settlement.Reset,
		Terminates:              settlement.Terminates,
		SessionID:               sid,
		Epoch:                   epoch,
		TokensBefore:            tokensBefore,
		TokensAfter:             tokensBefore,
		BackgroundWorkPreserved: true,
		BackgroundTasks:         bg,
		Messages:                append([]Message(nil), messages...),
	}
	if settlement.Reset.Kind != ResetOutcomeReset {
		return base
	}

	capCfg.PendingTokens += pendingTokens
	limit := FreshPayloadChars(capCfg)
	handoff := settlement.Reset.Handoff
	base.Handoff = handoff
	base.HandoffChars = len(handoff)
	base.LimitChars = limit

	if len(handoff) > limit {
		reason := fmt.Sprintf(
			"Posthorse reset deferred: queued messages or handoff size (%d chars) leave too little room (limit %d chars). The current context is unchanged; process queued messages, then request a shorter handoff.",
			len(handoff), limit,
		)
		out := append([]Message(nil), messages...)
		out = append(out, Message{
			Role:    RoleUser,
			Name:    PosthorseResetDeferredType,
			Content: "[" + PosthorseResetDeferredType + "] " + reason,
		})
		base.Deferred = true
		base.DeferredType = PosthorseResetDeferredType
		base.DeferredReason = reason
		base.Messages = out
		base.TokensAfter = EstimateMessagesTokensForTailCut(out)
		return base
	}

	pfxEnd := leadingSystemPrefixEnd(messages)
	sysCount := pfxEnd + 1
	out := make([]Message, 0, sysCount+1)
	if sysCount > 0 {
		out = append(out, messages[:sysCount]...)
	}
	out = append(out, Message{
		Role:    RoleUser,
		Content: RolloverCheckpointPrefix + handoff,
	})

	c.mu.Lock()
	c.epoch++
	newEpoch := c.epoch
	c.mu.Unlock()

	base.Committed = true
	base.Epoch = newEpoch
	base.DroppedMessages = len(messages) - sysCount
	base.Messages = out
	base.TokensAfter = EstimateMessagesTokensForTailCut(out)
	return base
}

func ArmNewContextTool(coord *NewContextCoordinator) ([]ToolDef, error) {
	if coord == nil {
		coord = NewNewContextCoordinator(NewContextConfig{})
	}
	activeNewContext.Store(coord)
	return ArmSessionTools()
}

func DisarmNewContextTool() {
	activeNewContext.Store(nil)
}

func ActiveNewContextCoordinator() *NewContextCoordinator {
	return activeNewContext.Load()
}

func newContextToolDef() ToolDef {
	return ToolDef{
		Type: "function",
		Function: ToolDefFunction{
			Name:        ToolNewContext,
			Description: "Optionally request an atomic in-place clean context reset once the entire current foreground tool batch succeeds. Preserves session UUID and background work; defers visibly if handoff exceeds half fresh operational capacity.",
			Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "handoff": {
      "type": "string",
      "description": "Concise continuation state for the fresh context window (optional)",
      "maxLength": 20000
    }
  },
  "additionalProperties": false
}`),
		},
	}
}

func completeNewContextTool(ctx context.Context, c *abi.ToolCall, body []byte, m map[string]any) (*abi.Result, error) {
	coord := activeNewContext.Load()
	if coord == nil {
		out, _ := json.Marshal(map[string]any{"error": "new_context tool is unarmed"})
		return engineResult(ctx, c, body, out, true, EngineSession), nil
	}

	var handoff string
	if rawHandoff, exists := m["handoff"]; exists && rawHandoff != nil {
		s, ok := rawHandoff.(string)
		if !ok {
			out, _ := json.Marshal(map[string]any{"error": "handoff must be a string"})
			return engineResult(ctx, c, body, out, true, EngineSession), nil
		}
		handoff = s
	}

	callID := resolveToolCallID(c)
	receipt, err := coord.RequestReset(callID, handoff)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return engineResult(ctx, c, body, out, true, EngineSession), nil
	}
	out, _ := json.Marshal(receipt)
	return engineResult(ctx, c, body, out, false, EngineSession), nil
}

func resolveToolCallID(c *abi.ToolCall) string {
	if c == nil {
		return ""
	}
	if c.Meta != nil {
		for _, k := range []string{"tool_call_id", "toolCallId", "call_id"} {
			if v := strings.TrimSpace(c.Meta[k]); v != "" {
				return v
			}
		}
	}
	if v := strings.TrimSpace(c.TraceID); v != "" {
		return v
	}
	if c.SeqNo != 0 {
		return fmt.Sprintf("seq-%d", c.SeqNo)
	}
	return ""
}

var opaqueSignatureKeys = map[string]struct{}{
	"thinkingSignature":  {},
	"thinking_signature": {},
	"textSignature":      {},
	"text_signature":     {},
	"thoughtSignature":   {},
	"thought_signature":  {},
}

func HasOpaqueSignatures(messages []Message) bool {
	for i := range messages {
		if messageHasOpaqueSignature(messages[i]) {
			return true
		}
	}
	return false
}

func messageHasOpaqueSignature(m Message) bool {
	if m.Role != RoleAssistant && m.Role != "assistant" {
		return false
	}
	if m.ThinkingSignature != "" {
		return true
	}
	for _, tc := range m.ToolCalls {
		if tc.ThoughtSignature != "" {
			return true
		}
	}
	return contentContainsOpaqueSignatureKey(m.Content)
}

func contentContainsOpaqueSignatureKey(s string) bool {
	if len(s) == 0 {
		return false
	}
	for k := range opaqueSignatureKeys {
		if strings.Contains(s, k) {
			return true
		}
	}
	return false
}

func StripOpaqueSignaturesForSizing(messages []Message) []Message {
	if !HasOpaqueSignatures(messages) {
		return messages
	}
	out := make([]Message, len(messages))
	for i, m := range messages {
		if !messageHasOpaqueSignature(m) {
			out[i] = m
			continue
		}
		cp := m
		cp.ThinkingSignature = ""
		if len(m.ToolCalls) > 0 {
			tcs := make([]ToolCall, len(m.ToolCalls))
			for j, tc := range m.ToolCalls {
				tc.ThoughtSignature = ""
				tcs[j] = tc
			}
			cp.ToolCalls = tcs
		}
		if contentContainsOpaqueSignatureKey(m.Content) {
			if stripped, changed := StripOpaqueSignaturesJSON([]byte(m.Content)); changed {
				cp.Content = string(stripped)
			}
		}
		out[i] = cp
	}
	return out
}

func StripOpaqueSignaturesJSON(raw []byte) ([]byte, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || (trimmed[0] != '{' && trimmed[0] != '[') {
		return raw, false
	}
	var parsed any
	if err := json.Unmarshal(trimmed, &parsed); err != nil {
		return raw, false
	}
	changed := stripOpaqueSignaturesValue(parsed)
	if !changed {
		return raw, false
	}
	encoded, err := json.Marshal(parsed)
	if err != nil {
		return raw, false
	}
	return encoded, true
}

func stripOpaqueSignaturesValue(v any) bool {
	changed := false
	switch node := v.(type) {
	case map[string]any:
		for k := range opaqueSignatureKeys {
			if _, ok := node[k]; ok {
				delete(node, k)
				changed = true
			}
		}
		for _, child := range node {
			if stripOpaqueSignaturesValue(child) {
				changed = true
			}
		}
	case []any:
		for _, item := range node {
			if stripOpaqueSignaturesValue(item) {
				changed = true
			}
		}
	}
	return changed
}

func EstimateMessageTokensForTailCut(m Message) int {
	if !messageHasOpaqueSignature(m) {
		return EstimateMessageTokens(m)
	}
	stripped := StripOpaqueSignaturesForSizing([]Message{m})
	return EstimateMessageTokens(stripped[0])
}

func EstimateMessagesTokensForTailCut(messages []Message) int {
	stripped := StripOpaqueSignaturesForSizing(messages)
	return EstimateMessagesTokens(stripped)
}

func IsOpenAIResponsesAPI(api string) bool {
	switch strings.ToLower(strings.TrimSpace(api)) {
	case "openai-responses", "openai-codex-responses", "azure-openai-responses":
		return true
	default:
		return false
	}
}

func IsOpenAIResponsesSignature(sig string) bool {
	return strings.HasPrefix(strings.TrimSpace(sig), "rs_")
}

type ReplaySignatureOptions struct {
	ProviderAPI        string
	HasProviderSummary bool
}

func StripRetainedThinkingSignatures(messages []Message, opts ReplaySignatureOptions) []Message {
	if opts.HasProviderSummary || len(messages) == 0 {
		return messages
	}
	api := strings.ToLower(strings.TrimSpace(opts.ProviderAPI))
	if api != "" && !IsOpenAIResponsesAPI(api) {
		return messages
	}
	responsesAPI := IsOpenAIResponsesAPI(api)

	var out []Message
	for i, m := range messages {
		if m.Role != RoleAssistant && m.Role != "assistant" {
			if out != nil {
				out[i] = m
			}
			continue
		}
		stripped, changed := stripAssistantReplaySignature(m, responsesAPI)
		if changed && out == nil {
			out = make([]Message, len(messages))
			copy(out[:i], messages[:i])
		}
		if out != nil {
			out[i] = stripped
		}
	}
	if out == nil {
		return messages
	}
	return out
}

func stripAssistantReplaySignature(m Message, responsesAPI bool) (Message, bool) {
	changed := false
	cp := m
	if cp.ThinkingSignature != "" && (responsesAPI || IsOpenAIResponsesSignature(cp.ThinkingSignature)) {
		cp.ThinkingSignature = ""
		changed = true
	}
	if contentContainsThinkingSignature(cp.Content) {
		if nextContent, contentChanged := stripResponsesThinkingBlocksJSON([]byte(cp.Content), responsesAPI); contentChanged {
			cp.Content = string(nextContent)
			changed = true
		}
	}
	return cp, changed
}

func contentContainsThinkingSignature(s string) bool {
	return strings.Contains(s, "thinkingSignature") || strings.Contains(s, "thinking_signature")
}

func stripResponsesThinkingBlocksJSON(raw []byte, responsesAPI bool) ([]byte, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return raw, false
	}
	var blocks []any
	if err := json.Unmarshal(trimmed, &blocks); err != nil {
		return raw, false
	}
	changed := false
	kept := make([]any, 0, len(blocks))
	for _, item := range blocks {
		obj, ok := item.(map[string]any)
		if !ok {
			kept = append(kept, item)
			continue
		}
		blockType, _ := obj["type"].(string)
		if blockType != "thinking" {
			kept = append(kept, item)
			continue
		}
		sigKey, sigVal := findThinkingSignatureField(obj)
		if sigKey == "" {
			kept = append(kept, item)
			continue
		}
		if !responsesAPI && !IsOpenAIResponsesSignature(sigVal) {
			kept = append(kept, item)
			continue
		}
		changed = true
		delete(obj, sigKey)
		thinkingText, _ := obj["thinking"].(string)
		if thinkingText != "" {
			kept = append(kept, obj)
		}
	}
	if !changed {
		return raw, false
	}
	encoded, err := json.Marshal(kept)
	if err != nil {
		return raw, false
	}
	return encoded, true
}

func findThinkingSignatureField(obj map[string]any) (string, string) {
	for _, key := range []string{"thinkingSignature", "thinking_signature"} {
		if raw, ok := obj[key]; ok {
			if s, ok := raw.(string); ok && s != "" {
				return key, s
			}
		}
	}
	return "", ""
}
