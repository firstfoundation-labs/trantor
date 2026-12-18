package gateway

import (
	"bytes"
	"crypto/sha256"
	"crypto/subtle"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

func ParseKeyPrincipals(specs []string, lookupEnv func(string) string) (map[string]string, error) {
	if len(specs) == 0 {
		return nil, nil
	}
	if lookupEnv == nil {
		return nil, fmt.Errorf("no environment reader")
	}
	out := make(map[string]string, len(specs))
	byEnv := make(map[string]string, len(specs))
	for _, spec := range specs {
		principal, envName, hasSep := strings.Cut(spec, "=")
		principal = strings.TrimSpace(principal)
		envName = strings.TrimSpace(envName)
		if !hasSep || principal == "" || envName == "" {
			return nil, fmt.Errorf("%q: want PRINCIPAL=ENV_VAR, naming the env var that HOLDS the tenant's api key (never the key itself)", spec)
		}
		if isReservedKeyPrincipal(principal) {
			return nil, fmt.Errorf("%q: principal %q is a reserved kernel authority label (human / self-model / peer-agent / timer / network-tool / unknown) and cannot name a tenant key — pick an org/project name", spec, principal)
		}
		if prev, dup := byEnv[envName]; dup {
			return nil, fmt.Errorf("%q: env var %s is already bound to principal %q — one api key cannot authenticate as two tenants", spec, envName, prev)
		}
		byEnv[envName] = principal
		key := strings.TrimSpace(lookupEnv(envName))
		if key == "" {
			return nil, fmt.Errorf("%q: env var %s is unset or empty — refusing to start with principal %q unauthenticated", spec, envName, principal)
		}
		if prev, dup := out[key]; dup && prev != principal {
			return nil, fmt.Errorf("%q: the key in %s is byte-identical to the key bound to principal %q — one api key cannot authenticate as two tenants", spec, envName, prev)
		}
		out[key] = principal
	}
	return out, nil
}

var reservedKeyPrincipals = map[string]struct{}{
	string(PrincipalHuman):       {},
	string(PrincipalSelfModel):   {},
	string(PrincipalPeerAgent):   {},
	string(PrincipalTimer):       {},
	string(PrincipalNetworkTool): {},
	string(PrincipalUnknown):     {},
}

func isReservedKeyPrincipal(name string) bool {
	_, ok := reservedKeyPrincipals[strings.ToLower(strings.TrimSpace(name))]
	return ok
}

type keysetEntry struct {
	digest    [sha256.Size]byte
	principal string
	scopes    keyScopes
}

type keyset struct {
	entries []keysetEntry
}

func newKeyset(keyPrincipals map[string]string) *keyset {
	if len(keyPrincipals) == 0 {
		return nil
	}
	ks := &keyset{}
	for key, principal := range keyPrincipals {
		key = strings.TrimSpace(key)
		principal = strings.TrimSpace(principal)
		if key == "" || principal == "" {
			continue
		}
		ks.entries = append(ks.entries, keysetEntry{
			digest:    sha256.Sum256([]byte(key)),
			principal: principal,
		})
	}
	if len(ks.entries) == 0 {
		return nil
	}
	sort.Slice(ks.entries, func(i, j int) bool {
		if ks.entries[i].principal != ks.entries[j].principal {
			return ks.entries[i].principal < ks.entries[j].principal
		}
		return bytes.Compare(ks.entries[i].digest[:], ks.entries[j].digest[:]) < 0
	})
	return ks
}

const tenantKeysetScopes = keyScopeInference

func newTenantKeyset(keyPrincipals map[string]string) (*keyset, error) {
	if len(keyPrincipals) == 0 {
		return nil, nil
	}
	bindings := make([]keysetBinding, 0, len(keyPrincipals))
	for key, principal := range keyPrincipals {
		bindings = append(bindings, keysetBinding{Key: key, Principal: principal, Scopes: tenantKeysetScopes})
	}
	return newScopedKeyset(bindings)
}

func (ks *keyset) lookup(presentedKey string) (principal string, matched bool) {
	if ks == nil || presentedKey == "" {
		return "", false
	}
	got := sha256.Sum256([]byte(presentedKey))
	for i := range ks.entries {
		if subtle.ConstantTimeCompare(got[:], ks.entries[i].digest[:]) == 1 {
			principal = ks.entries[i].principal
			matched = true
			// No break: keep the scan length independent of the match position.
		}
	}
	return principal, matched
}

type keysetBinding struct {
	Key       string
	Principal string
	Scopes    keyScopes
}

func newScopedKeyset(bindings []keysetBinding) (*keyset, error) {
	if len(bindings) == 0 {
		return nil, nil
	}
	ks := &keyset{}
	seen := make(map[[sha256.Size]byte]keyScopes, len(bindings))
	for _, b := range bindings {
		key := strings.TrimSpace(b.Key)
		principal := strings.TrimSpace(b.Principal)
		if key == "" || principal == "" {
			continue
		}
		d := sha256.Sum256([]byte(key))
		if prev, dup := seen[d]; dup && prev != b.Scopes {
			return nil, fmt.Errorf("%w: one key digest carries two scope sets", ErrConflictingKeyScopes)
		}
		if _, dup := seen[d]; !dup {
			seen[d] = b.Scopes
			ks.entries = append(ks.entries, keysetEntry{
				digest:    d,
				principal: principal,
				scopes:    b.Scopes,
			})
		}
	}
	if len(ks.entries) == 0 {
		return nil, nil
	}
	sort.Slice(ks.entries, func(i, j int) bool {
		if ks.entries[i].principal != ks.entries[j].principal {
			return ks.entries[i].principal < ks.entries[j].principal
		}
		return bytes.Compare(ks.entries[i].digest[:], ks.entries[j].digest[:]) < 0
	})
	return ks, nil
}

func (ks *keyset) lookupScoped(presentedKey string) (principal string, scopes keyScopes, matched bool) {
	if ks == nil || presentedKey == "" {
		return "", 0, false
	}
	got := sha256.Sum256([]byte(presentedKey))
	var p string
	var s keyScopes
	m := false
	for i := range ks.entries {
		if subtle.ConstantTimeCompare(got[:], ks.entries[i].digest[:]) == 1 {
			p = ks.entries[i].principal
			s = ks.entries[i].scopes
			m = true
			// No break: keep the scan length independent of the match position.
		}
	}
	return p, s, m
}

func sortKeysetEntries(entries []keysetEntry) {
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].principal != entries[j].principal {
			return entries[i].principal < entries[j].principal
		}
		return bytes.Compare(entries[i].digest[:], entries[j].digest[:]) < 0
	})
}

type LiveKeyset struct {
	cur   atomic.Pointer[keyset]
	epoch atomic.Uint64
	mu    sync.Mutex
}

func NewLiveKeyset(initial *keyset) *LiveKeyset {
	lk := &LiveKeyset{}
	if initial != nil {
		lk.cur.Store(initial)
		lk.epoch.Store(1)
	}
	return lk
}

func (lk *LiveKeyset) Load() *keyset {
	if lk == nil {
		return nil
	}
	return lk.cur.Load()
}

func (lk *LiveKeyset) Epoch() uint64 {
	if lk == nil {
		return 0
	}
	return lk.epoch.Load()
}

func (lk *LiveKeyset) Count() int {
	ks := lk.Load()
	if ks == nil {
		return 0
	}
	return len(ks.entries)
}

func (lk *LiveKeyset) Lookup(presentedKey string) (string, bool) {
	return lk.Load().lookup(presentedKey)
}

func (lk *LiveKeyset) LookupScoped(presentedKey string) (string, keyScopes, bool) {
	return lk.Load().lookupScoped(presentedKey)
}

func (lk *LiveKeyset) Swap(keyPrincipals map[string]string) (uint64, error) {
	if lk == nil {
		return 0, errors.New("nil live keyset")
	}
	lk.mu.Lock()
	defer lk.mu.Unlock()

	next := &keyset{entries: make([]keysetEntry, 0, len(keyPrincipals))}
	seen := make(map[[sha256.Size]byte]string, len(keyPrincipals))
	for rawKey, rawPrincipal := range keyPrincipals {
		key := strings.TrimSpace(rawKey)
		principal := strings.TrimSpace(rawPrincipal)
		if key == "" || principal == "" {
			return 0, errors.New("key and principal must be non-empty")
		}
		if isReservedKeyPrincipal(principal) {
			return 0, fmt.Errorf("principal %q is reserved", principal)
		}
		d := sha256.Sum256([]byte(key))
		if prev, dup := seen[d]; dup && prev != principal {
			return 0, fmt.Errorf("key digest already bound to principal %q", prev)
		}
		if _, dup := seen[d]; !dup {
			seen[d] = principal
			next.entries = append(next.entries, keysetEntry{
				digest:    d,
				principal: principal,
				scopes:    tenantKeysetScopes,
			})
		}
	}
	sortKeysetEntries(next.entries)
	lk.cur.Store(next)
	return lk.epoch.Add(1), nil
}

func (lk *LiveKeyset) Add(key, principal string) (uint64, error) {
	return lk.AddScoped(key, principal, tenantKeysetScopes)
}

func (lk *LiveKeyset) AddScoped(key, principal string, scopes keyScopes) (uint64, error) {
	if lk == nil {
		return 0, errors.New("nil live keyset")
	}
	key = strings.TrimSpace(key)
	principal = strings.TrimSpace(principal)
	if key == "" || principal == "" {
		return 0, errors.New("key and principal must be non-empty")
	}
	if isReservedKeyPrincipal(principal) {
		return 0, fmt.Errorf("principal %q is reserved", principal)
	}
	if scopes == 0 {
		scopes = tenantKeysetScopes
	}
	d := sha256.Sum256([]byte(key))

	lk.mu.Lock()
	defer lk.mu.Unlock()

	cur := lk.cur.Load()
	var entries []keysetEntry
	if cur != nil {
		entries = make([]keysetEntry, 0, len(cur.entries)+1)
		for _, e := range cur.entries {
			if subtle.ConstantTimeCompare(d[:], e.digest[:]) == 1 {
				if e.principal != principal {
					return 0, fmt.Errorf("key digest already bound to principal %q", e.principal)
				}
				if e.scopes != scopes {
					return 0, fmt.Errorf("%w: one key digest carries two scope sets", ErrConflictingKeyScopes)
				}
				return lk.epoch.Load(), nil
			}
			entries = append(entries, e)
		}
	} else {
		entries = make([]keysetEntry, 0, 1)
	}
	entries = append(entries, keysetEntry{
		digest:    d,
		principal: principal,
		scopes:    scopes,
	})
	sortKeysetEntries(entries)
	lk.cur.Store(&keyset{entries: entries})
	return lk.epoch.Add(1), nil
}

func (lk *LiveKeyset) Rotate(oldKey, newKey, principal string) (uint64, error) {
	if lk == nil {
		return 0, errors.New("nil live keyset")
	}
	oldKey = strings.TrimSpace(oldKey)
	newKey = strings.TrimSpace(newKey)
	principal = strings.TrimSpace(principal)
	if oldKey == "" || newKey == "" {
		return 0, errors.New("old_key and new_key must be non-empty")
	}
	if principal != "" && isReservedKeyPrincipal(principal) {
		return 0, fmt.Errorf("principal %q is reserved", principal)
	}
	oldDigest := sha256.Sum256([]byte(oldKey))
	newDigest := sha256.Sum256([]byte(newKey))

	lk.mu.Lock()
	defer lk.mu.Unlock()

	cur := lk.cur.Load()
	if cur == nil || len(cur.entries) == 0 {
		return 0, errors.New("old key not found")
	}

	foundOld := false
	var oldEntry keysetEntry
	kept := make([]keysetEntry, 0, len(cur.entries))
	for _, e := range cur.entries {
		if subtle.ConstantTimeCompare(oldDigest[:], e.digest[:]) == 1 {
			foundOld = true
			oldEntry = e
			continue
		}
		kept = append(kept, e)
	}
	if !foundOld {
		return 0, errors.New("old key not found")
	}

	targetPrincipal := principal
	if targetPrincipal == "" {
		targetPrincipal = oldEntry.principal
	}
	targetScopes := oldEntry.scopes
	if targetScopes == 0 {
		targetScopes = tenantKeysetScopes
	}

	for _, e := range kept {
		if subtle.ConstantTimeCompare(newDigest[:], e.digest[:]) == 1 {
			if e.principal != targetPrincipal {
				return 0, fmt.Errorf("new key digest already bound to principal %q", e.principal)
			}
			if e.scopes != targetScopes {
				return 0, fmt.Errorf("%w: one key digest carries two scope sets", ErrConflictingKeyScopes)
			}
			sortKeysetEntries(kept)
			lk.cur.Store(&keyset{entries: kept})
			return lk.epoch.Add(1), nil
		}
	}

	kept = append(kept, keysetEntry{
		digest:    newDigest,
		principal: targetPrincipal,
		scopes:    targetScopes,
	})
	sortKeysetEntries(kept)
	lk.cur.Store(&keyset{entries: kept})
	return lk.epoch.Add(1), nil
}

func (lk *LiveKeyset) Revoke(key string) (bool, uint64) {
	if lk == nil {
		return false, 0
	}
	key = strings.TrimSpace(key)
	if key == "" {
		return false, lk.epoch.Load()
	}
	target := sha256.Sum256([]byte(key))

	lk.mu.Lock()
	defer lk.mu.Unlock()

	cur := lk.cur.Load()
	if cur == nil {
		return false, lk.epoch.Load()
	}
	kept := make([]keysetEntry, 0, len(cur.entries))
	revoked := false
	for _, e := range cur.entries {
		if subtle.ConstantTimeCompare(target[:], e.digest[:]) == 1 {
			revoked = true
			continue
		}
		kept = append(kept, e)
	}
	if !revoked {
		return false, lk.epoch.Load()
	}
	lk.cur.Store(&keyset{entries: kept})
	return true, lk.epoch.Add(1)
}

func (lk *LiveKeyset) RevokePrincipal(principal string) (int, uint64) {
	if lk == nil {
		return 0, 0
	}
	principal = strings.TrimSpace(principal)
	if principal == "" {
		return 0, lk.epoch.Load()
	}

	lk.mu.Lock()
	defer lk.mu.Unlock()

	cur := lk.cur.Load()
	if cur == nil {
		return 0, lk.epoch.Load()
	}
	kept := make([]keysetEntry, 0, len(cur.entries))
	removed := 0
	for _, e := range cur.entries {
		if e.principal == principal {
			removed++
			continue
		}
		kept = append(kept, e)
	}
	if removed == 0 {
		return 0, lk.epoch.Load()
	}
	lk.cur.Store(&keyset{entries: kept})
	return removed, lk.epoch.Add(1)
}

func (s *Server) activeKeyset() *keyset {
	if s == nil {
		return nil
	}
	if s.keysetSwapped.Load() {
		return s.liveKeyset.Load()
	}
	if ks := s.liveKeyset.Load(); ks != nil {
		return ks
	}
	return s.keyset
}

func (s *Server) ensureLiveKeyset() {
	if s.keysetSwapped.Load() {
		return
	}
	s.liveKeyset.mu.Lock()
	if !s.keysetSwapped.Load() {
		if s.liveKeyset.cur.Load() == nil && s.keyset != nil {
			s.liveKeyset.cur.Store(s.keyset)
			if s.liveKeyset.epoch.Load() == 0 {
				s.liveKeyset.epoch.Store(1)
			}
		}
		s.keysetSwapped.Store(true)
	}
	s.liveKeyset.mu.Unlock()
}

func (s *Server) KeysetEpoch() uint64 {
	if s == nil {
		return 0
	}
	if e := s.liveKeyset.Epoch(); e > 0 {
		return e
	}
	if s.activeKeyset() != nil {
		return 1
	}
	return 0
}

func (s *Server) KeysetCount() int {
	if s == nil {
		return 0
	}
	ks := s.activeKeyset()
	if ks == nil {
		return 0
	}
	return len(ks.entries)
}

func (s *Server) SwapKeyset(keyPrincipals map[string]string) (uint64, error) {
	if s == nil {
		return 0, errors.New("nil server")
	}
	s.ensureLiveKeyset()
	return s.liveKeyset.Swap(keyPrincipals)
}

func (s *Server) AddAPIKey(key, principal string) (uint64, error) {
	if s == nil {
		return 0, errors.New("nil server")
	}
	s.ensureLiveKeyset()
	return s.liveKeyset.Add(key, principal)
}

func (s *Server) RotateAPIKey(oldKey, newKey, principal string) (uint64, error) {
	if s == nil {
		return 0, errors.New("nil server")
	}
	s.ensureLiveKeyset()
	return s.liveKeyset.Rotate(oldKey, newKey, principal)
}

func (s *Server) RevokeAPIKey(key string) (bool, uint64) {
	if s == nil {
		return false, 0
	}
	s.ensureLiveKeyset()
	return s.liveKeyset.Revoke(key)
}

func (s *Server) RevokePrincipalKeys(principal string) (int, uint64) {
	if s == nil {
		return 0, 0
	}
	s.ensureLiveKeyset()
	return s.liveKeyset.RevokePrincipal(principal)
}
