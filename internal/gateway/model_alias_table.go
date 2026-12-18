package gateway

import (
	"context"
	"sort"
	"strings"
	"sync"
)

const HeaderModelAlias = "X-Trantor-Model-Alias"

type KeyringHeadroom struct {
	TotalKeys         int    `json:"total_keys"`
	UsableKeys        int    `json:"usable_keys"`
	DegradedKeys      int    `json:"degraded_keys,omitempty"`
	ExhaustedKeys     int    `json:"exhausted_keys,omitempty"`
	ActiveLeases      int    `json:"active_leases,omitempty"`
	AdmissionCeiling  int    `json:"admission_ceiling"`
	RemainingHeadroom int    `json:"remaining_headroom"`
	Status            string `json:"status,omitempty"`
	Provider          string `json:"provider,omitempty"`
}

type ModelCatalogEntry struct {
	ID              string           `json:"id"`
	Object          string           `json:"object"`
	OwnedBy         string           `json:"owned_by"`
	ContextLength   int              `json:"context_length,omitempty"`
	ContextWindow   int              `json:"context_window,omitempty"`
	KVDtype         string           `json:"kv_dtype,omitempty"`
	IsAlias         bool             `json:"is_alias,omitempty"`
	TargetModel     string           `json:"target_model,omitempty"`
	KeyringHeadroom *KeyringHeadroom `json:"keyring_headroom,omitempty"`
}

type ModelsListResponse struct {
	Object          string              `json:"object"`
	Data            []ModelCatalogEntry `json:"data"`
	Aliases         map[string]string   `json:"aliases,omitempty"`
	KeyringHeadroom *KeyringHeadroom    `json:"keyring_headroom,omitempty"`
}

func NormalizeKeyringHeadroom(h *KeyringHeadroom) *KeyringHeadroom {
	if h == nil {
		return nil
	}
	out := *h
	if out.RemainingHeadroom == 0 && out.AdmissionCeiling > 0 && out.ActiveLeases < out.AdmissionCeiling {
		out.RemainingHeadroom = out.AdmissionCeiling - out.ActiveLeases
	}
	if out.RemainingHeadroom < 0 {
		out.RemainingHeadroom = 0
	}
	if out.Status == "" {
		switch {
		case out.UsableKeys <= 0 || out.RemainingHeadroom <= 0:
			out.Status = "no_headroom"
		case out.AdmissionCeiling > 0 && out.RemainingHeadroom*4 <= out.AdmissionCeiling:
			out.Status = "constrained"
		default:
			out.Status = "ok"
		}
	}
	return &out
}

type ModelAliasEntry struct {
	Alias    string
	Physical string
}

type ModelAliasTable struct {
	mu      sync.RWMutex
	entries map[string]ModelAliasEntry
}

func NewModelAliasTable(initial map[string]string) *ModelAliasTable {
	t := &ModelAliasTable{entries: make(map[string]ModelAliasEntry, len(initial))}
	t.Swap(initial)
	return t
}

func (t *ModelAliasTable) Set(alias, physical string) {
	if t == nil {
		return
	}
	a := strings.TrimSpace(alias)
	p := strings.TrimSpace(physical)
	if a == "" || p == "" {
		return
	}
	key := strings.ToLower(a)
	t.mu.Lock()
	if t.entries == nil {
		t.entries = make(map[string]ModelAliasEntry)
	}
	t.entries[key] = ModelAliasEntry{Alias: a, Physical: p}
	t.mu.Unlock()
}

func (t *ModelAliasTable) Delete(alias string) {
	if t == nil {
		return
	}
	key := strings.ToLower(strings.TrimSpace(alias))
	if key == "" {
		return
	}
	t.mu.Lock()
	delete(t.entries, key)
	t.mu.Unlock()
}

func (t *ModelAliasTable) Swap(aliases map[string]string) {
	if t == nil {
		return
	}
	next := make(map[string]ModelAliasEntry, len(aliases))
	for k, v := range aliases {
		a := strings.TrimSpace(k)
		p := strings.TrimSpace(v)
		if a == "" || p == "" {
			continue
		}
		next[strings.ToLower(a)] = ModelAliasEntry{Alias: a, Physical: p}
	}
	t.mu.Lock()
	t.entries = next
	t.mu.Unlock()
}

func (t *ModelAliasTable) Resolve(requested string) (physical, alias string, matched bool) {
	if t == nil {
		return "", "", false
	}
	req := strings.TrimSpace(requested)
	if req == "" {
		return "", "", false
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	if len(t.entries) == 0 {
		return "", "", false
	}
	key := strings.ToLower(req)
	first, ok := t.entries[key]
	if !ok {
		return "", "", false
	}
	seen := map[string]struct{}{key: {}}
	cur := first.Physical
	for hops := 1; hops < 8; hops++ {
		nextKey := strings.ToLower(cur)
		if _, looped := seen[nextKey]; looped {
			break
		}
		next, ok := t.entries[nextKey]
		if !ok {
			break
		}
		if _, looped := seen[strings.ToLower(next.Physical)]; looped {
			break
		}
		seen[nextKey] = struct{}{}
		cur = next.Physical
	}
	return cur, first.Alias, true
}

func (t *ModelAliasTable) Snapshot() []ModelAliasEntry {
	if t == nil {
		return nil
	}
	t.mu.RLock()
	out := make([]ModelAliasEntry, 0, len(t.entries))
	for _, e := range t.entries {
		out = append(out, e)
	}
	t.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		return out[i].Alias < out[j].Alias
	})
	return out
}

func (t *ModelAliasTable) Map() map[string]string {
	if t == nil {
		return nil
	}
	t.mu.RLock()
	if len(t.entries) == 0 {
		t.mu.RUnlock()
		return nil
	}
	out := make(map[string]string, len(t.entries))
	for _, e := range t.entries {
		out[e.Alias] = e.Physical
	}
	t.mu.RUnlock()
	return out
}

func (s *Server) ModelAliases() []ModelAliasEntry {
	if s == nil || s.modelAliases == nil {
		return nil
	}
	return s.modelAliases.Snapshot()
}

func (s *Server) SwapModelAliases(aliases map[string]string) {
	if s == nil {
		return
	}
	if s.modelAliases == nil {
		s.modelAliases = NewModelAliasTable(aliases)
		return
	}
	s.modelAliases.Swap(aliases)
}

func (s *Server) ResolveModelAlias(requested string) (physical, alias string, matched bool) {
	if s == nil || s.modelAliases == nil {
		return "", "", false
	}
	return s.modelAliases.Resolve(requested)
}

func (s *Server) SetKeyringHeadroomProvider(fn func(context.Context) *KeyringHeadroom) {
	if s == nil {
		return
	}
	s.keyringHeadroomMu.Lock()
	s.keyringHeadroomFn = fn
	s.keyringHeadroomMu.Unlock()
}

func (s *Server) SetModelKeyringHeadroomProvider(fn func(context.Context, string) *KeyringHeadroom) {
	if s == nil {
		return
	}
	s.keyringHeadroomMu.Lock()
	s.modelKeyringHeadroomFn = fn
	s.keyringHeadroomMu.Unlock()
}

func (s *Server) keyringHeadroomSnapshot(ctx context.Context) *KeyringHeadroom {
	if s == nil {
		return nil
	}
	s.keyringHeadroomMu.RLock()
	fn := s.keyringHeadroomFn
	s.keyringHeadroomMu.RUnlock()
	if fn == nil {
		return nil
	}
	return NormalizeKeyringHeadroom(fn(ctx))
}

func (s *Server) modelKeyringHeadroomSnapshot(ctx context.Context, model string) *KeyringHeadroom {
	if s == nil {
		return nil
	}
	s.keyringHeadroomMu.RLock()
	fn := s.modelKeyringHeadroomFn
	s.keyringHeadroomMu.RUnlock()
	if fn == nil {
		return nil
	}
	return NormalizeKeyringHeadroom(fn(ctx, model))
}
