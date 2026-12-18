package control

import (
	"fmt"
	"sort"
	"strings"
	"sync"
)

const ErrUnwiredControlField = "UNWIRED_CONTROL_FIELD"

type FieldTier string

const (
	Tier0 FieldTier = "tier0"
	Tier1 FieldTier = "tier1"
	Tier2 FieldTier = "tier2"
)

type FieldWiring struct {
	Name   string    `json:"name"`
	Tier   FieldTier `json:"tier"`
	Wired  bool      `json:"wired"`
	Reason string    `json:"reason,omitempty"`
}

type CapabilitiesSnapshot struct {
	StrictWiredMode bool          `json:"strict_wired_mode"`
	Wired           []string      `json:"wired"`
	Unwired         []string      `json:"unwired"`
	Fields          []FieldWiring `json:"fields"`
}

type MutationProvenance struct {
	Actor  string `json:"actor,omitempty"`
	Reason string `json:"reason,omitempty"`
}

type UnwiredFieldError struct {
	Token  string   `json:"token"`
	Fields []string `json:"fields"`
}

func (e *UnwiredFieldError) Error() string {
	if e == nil {
		return ""
	}
	tok := e.Token
	if tok == "" {
		tok = ErrUnwiredControlField
	}
	return fmt.Sprintf("[%s] unwired control field(s): %s", tok, strings.Join(e.Fields, ", "))
}

type fieldSpec struct {
	name          string
	tier          FieldTier
	defaultWired  bool
	defaultReason string
}

var controlFieldCatalog = []fieldSpec{
	{name: "completion_deadline_ms", tier: Tier0, defaultWired: true, defaultReason: "wired to gateway scalar config"},
	{name: "stream_progress_timeout_ms", tier: Tier0, defaultWired: false, defaultReason: "no live stream timeout setter wired"},
	{name: "max_waiting_seqs", tier: Tier0, defaultWired: true, defaultReason: "wired to admission controller SetMaxWaiting"},
	{name: "compact_history_budget", tier: Tier0, defaultWired: true, defaultReason: "wired to gateway compaction budget"},
	{name: "compact_anchor_head", tier: Tier0, defaultWired: true, defaultReason: "wired to gateway compaction anchor"},
	{name: "log_level", tier: Tier0, defaultWired: false, defaultReason: "no live logger level setter wired"},
	{name: "speculative_draft_depth", tier: Tier0, defaultWired: false, defaultReason: "no live speculative draft depth setter wired"},
	{name: "speculative_acceptance_threshold", tier: Tier0, defaultWired: false, defaultReason: "no live speculative acceptance setter wired"},
	{name: "max_batch_tokens", tier: Tier1, defaultWired: false, defaultReason: "tier1 scheduler setter not wired"},
	{name: "max_model_len", tier: Tier1, defaultWired: false, defaultReason: "tier1 context length setter not wired"},
	{name: "max_num_seqs", tier: Tier1, defaultWired: false, defaultReason: "tier1 admission concurrency setter not wired"},
	{name: "priority_strategy", tier: Tier1, defaultWired: false, defaultReason: "tier1 scheduler priority setter not wired"},
	{name: "preemption_strategy", tier: Tier1, defaultWired: false, defaultReason: "tier1 preemption setter not wired"},
	{name: "target_kv_blocks", tier: Tier2, defaultWired: false, defaultReason: "tier2 kv pool resize setter not wired"},
	{name: "block_size_bytes", tier: Tier2, defaultWired: false, defaultReason: "tier2 kv block geometry is boot-only"},
	{name: "max_preallocated_draft_slots", tier: Tier2, defaultWired: false, defaultReason: "tier2 draft slot allocator not wired"},
	{name: "available_vram_bytes", tier: Tier2, defaultWired: false, defaultReason: "tier2 vram budget is hardware-derived"},
	{name: "model_weights_bytes", tier: Tier2, defaultWired: false, defaultReason: "tier2 model weights footprint is immutable"},
	{name: "activation_headroom_bytes", tier: Tier2, defaultWired: false, defaultReason: "tier2 activation headroom setter not wired"},
	{name: "declared_latency_sla_ms", tier: Tier0, defaultWired: true, defaultReason: "wired to canary watchdog SLA evaluation"},
}

type WiredFields struct {
	mu     sync.RWMutex
	fields map[string]FieldWiring
}

func DefaultWiredFields() *WiredFields {
	m := make(map[string]FieldWiring, len(controlFieldCatalog))
	for _, spec := range controlFieldCatalog {
		m[spec.name] = FieldWiring{
			Name:   spec.name,
			Tier:   spec.tier,
			Wired:  spec.defaultWired,
			Reason: spec.defaultReason,
		}
	}
	return &WiredFields{fields: m}
}

func NewWiredFields(wired ...string) *WiredFields {
	allow := make(map[string]struct{}, len(wired))
	for _, name := range wired {
		allow[strings.TrimSpace(name)] = struct{}{}
	}
	m := make(map[string]FieldWiring, len(controlFieldCatalog))
	for _, spec := range controlFieldCatalog {
		_, isWired := allow[spec.name]
		reason := spec.defaultReason
		if isWired {
			reason = "explicitly wired"
		} else if spec.defaultWired {
			reason = "not wired in active profile"
		}
		m[spec.name] = FieldWiring{
			Name:   spec.name,
			Tier:   spec.tier,
			Wired:  isWired,
			Reason: reason,
		}
	}
	return &WiredFields{fields: m}
}

func (wf *WiredFields) SetWired(field string, wired bool, reason string) {
	if wf == nil {
		return
	}
	key := strings.TrimSpace(field)
	if key == "" {
		return
	}
	wf.mu.Lock()
	defer wf.mu.Unlock()
	capEntry, ok := wf.fields[key]
	if !ok {
		return
	}
	capEntry.Wired = wired
	if reason != "" {
		capEntry.Reason = reason
	}
	wf.fields[key] = capEntry
}

func (wf *WiredFields) IsWired(field string) bool {
	if wf == nil {
		return false
	}
	wf.mu.RLock()
	defer wf.mu.RUnlock()
	capEntry, ok := wf.fields[field]
	return ok && capEntry.Wired
}

func (wf *WiredFields) CheckPatch(patch ConfigPatch) error {
	targeted := patchFields(patch)
	if len(targeted) == 0 {
		return nil
	}
	var unwired []string
	for _, name := range targeted {
		if !wf.IsWired(name) {
			unwired = append(unwired, name)
		}
	}
	if len(unwired) > 0 {
		sort.Strings(unwired)
		return &UnwiredFieldError{
			Token:  ErrUnwiredControlField,
			Fields: unwired,
		}
	}
	return nil
}

func (wf *WiredFields) Snapshot(strict bool) CapabilitiesSnapshot {
	snap := CapabilitiesSnapshot{
		StrictWiredMode: strict,
		Wired:           make([]string, 0),
		Unwired:         make([]string, 0),
		Fields:          make([]FieldWiring, 0, len(controlFieldCatalog)),
	}
	if wf == nil {
		for _, spec := range controlFieldCatalog {
			snap.Unwired = append(snap.Unwired, spec.name)
			snap.Fields = append(snap.Fields, FieldWiring{
				Name:   spec.name,
				Tier:   spec.tier,
				Wired:  false,
				Reason: "registry uninitialized (fail-closed)",
			})
		}
		sort.Strings(snap.Unwired)
		return snap
	}

	wf.mu.RLock()
	for _, spec := range controlFieldCatalog {
		capEntry, ok := wf.fields[spec.name]
		if !ok {
			capEntry = FieldWiring{Name: spec.name, Tier: spec.tier, Wired: false}
		}
		snap.Fields = append(snap.Fields, capEntry)
		if capEntry.Wired {
			snap.Wired = append(snap.Wired, capEntry.Name)
		} else {
			snap.Unwired = append(snap.Unwired, capEntry.Name)
		}
	}
	wf.mu.RUnlock()

	sort.Strings(snap.Wired)
	sort.Strings(snap.Unwired)
	return snap
}

func patchFields(p ConfigPatch) []string {
	var out []string
	if p.CompletionDeadlineMs != nil {
		out = append(out, "completion_deadline_ms")
	}
	if p.StreamProgressTimeoutMs != nil {
		out = append(out, "stream_progress_timeout_ms")
	}
	if p.MaxWaitingSeqs != nil {
		out = append(out, "max_waiting_seqs")
	}
	if p.CompactHistoryBudget != nil {
		out = append(out, "compact_history_budget")
	}
	if p.CompactAnchorHead != nil {
		out = append(out, "compact_anchor_head")
	}
	if p.LogLevel != nil {
		out = append(out, "log_level")
	}
	if p.SpeculativeDraftDepth != nil {
		out = append(out, "speculative_draft_depth")
	}
	if p.SpeculativeAcceptanceThreshold != nil {
		out = append(out, "speculative_acceptance_threshold")
	}
	if p.MaxBatchTokens != nil {
		out = append(out, "max_batch_tokens")
	}
	if p.MaxModelLen != nil {
		out = append(out, "max_model_len")
	}
	if p.MaxNumSeqs != nil {
		out = append(out, "max_num_seqs")
	}
	if p.PriorityStrategy != nil {
		out = append(out, "priority_strategy")
	}
	if p.PreemptionStrategy != nil {
		out = append(out, "preemption_strategy")
	}
	if p.TargetKVBlocks != nil {
		out = append(out, "target_kv_blocks")
	}
	if p.BlockSizeBytes != nil {
		out = append(out, "block_size_bytes")
	}
	if p.MaxPreallocatedDraftLimit != nil {
		out = append(out, "max_preallocated_draft_slots")
	}
	if p.AvailableVRAMBytes != nil {
		out = append(out, "available_vram_bytes")
	}
	if p.ModelWeightsBytes != nil {
		out = append(out, "model_weights_bytes")
	}
	if p.ActivationHeadroomBytes != nil {
		out = append(out, "activation_headroom_bytes")
	}
	if p.DeclaredLatencySLAMS != nil {
		out = append(out, "declared_latency_sla_ms")
	}
	return out
}
