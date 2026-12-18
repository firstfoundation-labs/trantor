package toolgrammar

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var (
	ErrEmptyBundle       = errors.New("toolgrammar: empty grammar bundle")
	ErrEmptyToolName     = errors.New("toolgrammar: empty tool name in bundle entry")
	ErrDuplicateToolName = errors.New("toolgrammar: duplicate tool name in bundle")
	ErrNoLKG             = errors.New("toolgrammar: no last-known-good snapshot available for rollback")
	ErrToolNotFound      = errors.New("toolgrammar: tool not found in active registry")
)

type GrammarEntry struct {
	Name    string          `json:"name"`
	Schema  json.RawMessage `json:"schema"`
	Options GrammarOptions  `json:"options"`
}

type GrammarBundle struct {
	Version string         `json:"version,omitempty"`
	Dialect Dialect        `json:"dialect,omitempty"`
	Actor   string         `json:"actor,omitempty"`
	Reason  string         `json:"reason,omitempty"`
	Entries []GrammarEntry `json:"entries"`
}

type RegistrySnapshot struct {
	Epoch     uint64
	Version   string
	Dialect   Dialect
	Digest    string
	AppliedAt time.Time
	Actor     string
	Reason    string
	grammars  map[string]*CompiledGrammar
	toolNames []string
}

func (s *RegistrySnapshot) Get(name string) (*CompiledGrammar, bool) {
	if s == nil {
		return nil, false
	}
	cg, ok := s.grammars[name]
	if !ok {
		return nil, false
	}
	return cloneCompiledGrammar(cg), true
}

func (s *RegistrySnapshot) Has(name string) bool {
	if s == nil {
		return false
	}
	_, ok := s.grammars[name]
	return ok
}

func (s *RegistrySnapshot) Tools() []string {
	if s == nil || len(s.toolNames) == 0 {
		return nil
	}
	out := make([]string, len(s.toolNames))
	copy(out, s.toolNames)
	return out
}

func (s *RegistrySnapshot) Len() int {
	if s == nil {
		return 0
	}
	return len(s.grammars)
}

type SwapReceipt struct {
	Action         string        `json:"action"`
	Epoch          uint64        `json:"epoch"`
	PreviousEpoch  uint64        `json:"previous_epoch"`
	Version        string        `json:"version,omitempty"`
	Dialect        Dialect       `json:"dialect,omitempty"`
	Digest         string        `json:"digest"`
	PreviousDigest string        `json:"previous_digest,omitempty"`
	ToolCount      int           `json:"tool_count"`
	Tools          []string      `json:"tools"`
	Added          []string      `json:"added,omitempty"`
	Updated        []string      `json:"updated,omitempty"`
	Removed        []string      `json:"removed,omitempty"`
	Actor          string        `json:"actor,omitempty"`
	Reason         string        `json:"reason,omitempty"`
	AppliedAt      time.Time     `json:"applied_at"`
	Duration       time.Duration `json:"duration_ns"`
}

type DryRunResult struct {
	Valid           bool          `json:"valid"`
	ProposedEpoch   uint64        `json:"proposed_epoch"`
	CurrentEpoch    uint64        `json:"current_epoch"`
	ProposedDigest  string        `json:"proposed_digest"`
	CurrentDigest   string        `json:"current_digest,omitempty"`
	ToolCount       int           `json:"tool_count"`
	Tools           []string      `json:"tools"`
	Added           []string      `json:"added,omitempty"`
	Updated         []string      `json:"updated,omitempty"`
	Removed         []string      `json:"removed,omitempty"`
	CompileDuration time.Duration `json:"compile_duration_ns"`
}

type LiveRegistry struct {
	active atomic.Pointer[RegistrySnapshot]
	lkg    atomic.Pointer[RegistrySnapshot]
	epoch  atomic.Uint64
	mu     sync.Mutex
}

func NewLiveRegistry() *LiveRegistry {
	r := &LiveRegistry{}
	empty := &RegistrySnapshot{
		Epoch:    0,
		Digest:   computeSnapshotDigest(nil, nil),
		grammars: map[string]*CompiledGrammar{},
	}
	r.active.Store(empty)
	return r
}

func (r *LiveRegistry) Active() *RegistrySnapshot {
	return r.active.Load()
}

func (r *LiveRegistry) LKG() *RegistrySnapshot {
	return r.lkg.Load()
}

func (r *LiveRegistry) Epoch() uint64 {
	return r.epoch.Load()
}

func (r *LiveRegistry) Digest() string {
	snap := r.active.Load()
	if snap == nil {
		return ""
	}
	return snap.Digest
}

func (r *LiveRegistry) Tools() []string {
	return r.active.Load().Tools()
}

func (r *LiveRegistry) Get(name string) (*CompiledGrammar, uint64, bool) {
	snap := r.active.Load()
	if snap == nil {
		return nil, 0, false
	}
	cg, ok := snap.Get(name)
	return cg, snap.Epoch, ok
}

func (r *LiveRegistry) Lookup(name string) (*CompiledGrammar, error) {
	cg, _, ok := r.Get(name)
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrToolNotFound, name)
	}
	return cg, nil
}

func (r *LiveRegistry) Validate(bundle GrammarBundle) error {
	_, _, _, err := compileAndValidateBundle(bundle)
	return err
}

func (r *LiveRegistry) DryRun(bundle GrammarBundle) (*DryRunResult, error) {
	start := time.Now()
	grammars, names, digest, err := compileAndValidateBundle(bundle)
	if err != nil {
		return nil, err
	}
	cur := r.active.Load()
	added, updated, removed := diffSnapshots(cur, grammars)
	var curEpoch uint64
	var curDigest string
	if cur != nil {
		curEpoch = cur.Epoch
		curDigest = cur.Digest
	}
	toolsCopy := make([]string, len(names))
	copy(toolsCopy, names)
	return &DryRunResult{
		Valid:           true,
		ProposedEpoch:   curEpoch + 1,
		CurrentEpoch:    curEpoch,
		ProposedDigest:  digest,
		CurrentDigest:   curDigest,
		ToolCount:       len(names),
		Tools:           toolsCopy,
		Added:           added,
		Updated:         updated,
		Removed:         removed,
		CompileDuration: time.Since(start),
	}, nil
}

func (r *LiveRegistry) Apply(bundle GrammarBundle) (*SwapReceipt, error) {
	start := time.Now()
	grammars, names, digest, err := compileAndValidateBundle(bundle)
	if err != nil {
		return nil, err
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	prev := r.active.Load()
	nextEpoch := r.epoch.Add(1)
	now := time.Now().UTC()

	snap := &RegistrySnapshot{
		Epoch:     nextEpoch,
		Version:   bundle.Version,
		Dialect:   bundle.Dialect,
		Digest:    digest,
		AppliedAt: now,
		Actor:     bundle.Actor,
		Reason:    bundle.Reason,
		grammars:  grammars,
		toolNames: names,
	}

	var prevEpoch uint64
	var prevDigest string
	if prev != nil {
		prevEpoch = prev.Epoch
		prevDigest = prev.Digest
		if prev.Epoch > 0 {
			r.lkg.Store(prev)
		}
	}
	r.active.Store(snap)

	added, updated, removed := diffSnapshots(prev, grammars)
	toolsCopy := make([]string, len(names))
	copy(toolsCopy, names)

	return &SwapReceipt{
		Action:         "apply",
		Epoch:          nextEpoch,
		PreviousEpoch:  prevEpoch,
		Version:        bundle.Version,
		Dialect:        bundle.Dialect,
		Digest:         digest,
		PreviousDigest: prevDigest,
		ToolCount:      len(names),
		Tools:          toolsCopy,
		Added:          added,
		Updated:        updated,
		Removed:        removed,
		Actor:          bundle.Actor,
		Reason:         bundle.Reason,
		AppliedAt:      now,
		Duration:       time.Since(start),
	}, nil
}

func (r *LiveRegistry) Rollback(actor, reason string) (*SwapReceipt, error) {
	start := time.Now()

	r.mu.Lock()
	defer r.mu.Unlock()

	lkg := r.lkg.Load()
	if lkg == nil {
		return nil, ErrNoLKG
	}
	prev := r.active.Load()
	nextEpoch := r.epoch.Add(1)
	now := time.Now().UTC()

	effectiveActor := actor
	if effectiveActor == "" {
		effectiveActor = lkg.Actor
	}
	effectiveReason := reason
	if effectiveReason == "" {
		effectiveReason = "rollback to last-known-good"
	}

	restored := &RegistrySnapshot{
		Epoch:     nextEpoch,
		Version:   lkg.Version,
		Dialect:   lkg.Dialect,
		Digest:    lkg.Digest,
		AppliedAt: now,
		Actor:     effectiveActor,
		Reason:    effectiveReason,
		grammars:  lkg.grammars,
		toolNames: lkg.toolNames,
	}

	if prev != nil && prev.Epoch > 0 {
		r.lkg.Store(prev)
	}
	r.active.Store(restored)

	var prevEpoch uint64
	var prevDigest string
	if prev != nil {
		prevEpoch = prev.Epoch
		prevDigest = prev.Digest
	}
	added, updated, removed := diffSnapshots(prev, restored.grammars)
	toolsCopy := make([]string, len(restored.toolNames))
	copy(toolsCopy, restored.toolNames)

	return &SwapReceipt{
		Action:         "rollback",
		Epoch:          nextEpoch,
		PreviousEpoch:  prevEpoch,
		Version:        restored.Version,
		Dialect:        restored.Dialect,
		Digest:         restored.Digest,
		PreviousDigest: prevDigest,
		ToolCount:      len(restored.toolNames),
		Tools:          toolsCopy,
		Added:          added,
		Updated:        updated,
		Removed:        removed,
		Actor:          effectiveActor,
		Reason:         effectiveReason,
		AppliedAt:      now,
		Duration:       time.Since(start),
	}, nil
}

func validateDialect(d Dialect) error {
	switch d {
	case "", DialectDSML, DialectXML, DialectJSON:
		return nil
	default:
		return fmt.Errorf("%w: %q", ErrUnsupportedDialect, d)
	}
}

func compileAndValidateBundle(bundle GrammarBundle) (map[string]*CompiledGrammar, []string, string, error) {
	if len(bundle.Entries) == 0 {
		return nil, nil, "", ErrEmptyBundle
	}
	if err := validateDialect(bundle.Dialect); err != nil {
		return nil, nil, "", err
	}

	grammars := make(map[string]*CompiledGrammar, len(bundle.Entries))
	names := make([]string, 0, len(bundle.Entries))

	for i, entry := range bundle.Entries {
		name := strings.TrimSpace(entry.Name)
		if name == "" {
			return nil, nil, "", fmt.Errorf("%w: entry[%d]", ErrEmptyToolName, i)
		}
		if _, dup := grammars[name]; dup {
			return nil, nil, "", fmt.Errorf("%w: %s", ErrDuplicateToolName, name)
		}

		opts := entry.Options
		if opts.ToolName == "" {
			opts.ToolName = name
		}
		if opts.Dialect == "" && opts.Format == "" && bundle.Dialect != "" {
			opts.Dialect = bundle.Dialect
		}

		compiled, err := Compile(entry.Schema, opts)
		if err != nil {
			return nil, nil, "", fmt.Errorf("toolgrammar: entry %q: %w", name, err)
		}
		if strings.TrimSpace(compiled.EBNF) == "" {
			return nil, nil, "", fmt.Errorf("%w: entry %q produced empty EBNF", ErrInvalidSchema, name)
		}
		grammars[name] = compiled
		names = append(names, name)
	}

	sort.Strings(names)
	digest := computeSnapshotDigest(names, grammars)
	return grammars, names, digest, nil
}

func computeSnapshotDigest(sortedNames []string, grammars map[string]*CompiledGrammar) string {
	h := sha256.New()
	for _, name := range sortedNames {
		cg := grammars[name]
		h.Write([]byte(name))
		h.Write([]byte{0})
		h.Write([]byte(cg.Dialect))
		h.Write([]byte{0})
		h.Write([]byte(cg.VocabType.String()))
		h.Write([]byte{0})
		h.Write([]byte(strconv.FormatBool(cg.IncludeToolTag)))
		h.Write([]byte{0})
		h.Write([]byte(strconv.Itoa(cg.RuleCount)))
		h.Write([]byte{0})
		h.Write([]byte(cg.EBNF))
		h.Write([]byte{'\n'})
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

func diffSnapshots(prev *RegistrySnapshot, next map[string]*CompiledGrammar) (added, updated, removed []string) {
	var prevMap map[string]*CompiledGrammar
	if prev != nil {
		prevMap = prev.grammars
	}
	for name, nextCG := range next {
		prevCG, existed := prevMap[name]
		if !existed {
			added = append(added, name)
			continue
		}
		if !compiledGrammarEqual(prevCG, nextCG) {
			updated = append(updated, name)
		}
	}
	for name := range prevMap {
		if _, exists := next[name]; !exists {
			removed = append(removed, name)
		}
	}
	sort.Strings(added)
	sort.Strings(updated)
	sort.Strings(removed)
	return added, updated, removed
}

func compiledGrammarEqual(a, b *CompiledGrammar) bool {
	if a == nil || b == nil {
		return a == b
	}
	return a.EBNF == b.EBNF &&
		a.Dialect == b.Dialect &&
		a.VocabType == b.VocabType &&
		a.IncludeToolTag == b.IncludeToolTag &&
		a.RuleCount == b.RuleCount
}
