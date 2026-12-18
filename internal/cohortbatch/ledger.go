package cohortbatch

import (
	"fmt"
	"slices"
	"sync"
	"time"
)

// LedgerKind classifies an entry tracked by ByteLedger.
type LedgerKind string

const (
	KindSlot        LedgerKind = "slot"
	KindLazyPrefill LedgerKind = "lazy_prefill"
	KindCohortArena LedgerKind = "cohort_arena"
	KindPrefixStore LedgerKind = "prefix_store"
)

type ledgerEntry struct {
	kind  LedgerKind
	bytes int64
}

// LedgerSnapshot is a point-in-time breakdown of a ByteLedger.
type LedgerSnapshot struct {
	Total            int64
	Cap              int64
	SlotBytes        int64
	LazyPrefillBytes int64
	CohortArenaBytes int64
	PrefixStoreBytes int64
	Entries          int
}

// SlotMemoryStatus is the unified memory-decider status payload reported for
// serving engines: resident slot counts, ledger-backed held bytes, sheddable
// idle bytes, pinned slot count, and last prefix hit time.
type SlotMemoryStatus struct {
	Slots       int       `json:"slots"`
	HeldBytes   int64     `json:"held_bytes"`
	IdleBytes   int64     `json:"idle_bytes"`
	PinnedCount int       `json:"pinned_count"`
	LastHitTime time.Time `json:"last_hit_time,omitempty"`
}

// ByteLedger is a single in-process memory watermark for serving engines:
// scalar slots, lazy prefill arenas, cohort arenas, and cross-request prefix
// stores all register their held bytes here under one cap.
type ByteLedger struct {
	mu        sync.Mutex
	capBytes  int64
	entries   map[string]ledgerEntry
	total     int64
	pageUnion *PageUnionLedger
	pageBytes int64
}

// NewByteLedger creates a ByteLedger with the given byte watermark.
func NewByteLedger(capBytes int64) *ByteLedger {
	return &ByteLedger{
		capBytes: capBytes,
		entries:  make(map[string]ledgerEntry),
	}
}

// Set registers or updates key with kind and bytes. A non-positive byte count
// deletes the entry so zero-sized entries never linger.
func (l *ByteLedger) Set(key string, kind LedgerKind, bytes int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if prev, ok := l.entries[key]; ok {
		l.total -= prev.bytes
		delete(l.entries, key)
	}
	if bytes <= 0 {
		return
	}
	if l.entries == nil {
		l.entries = make(map[string]ledgerEntry)
	}
	l.entries[key] = ledgerEntry{kind: kind, bytes: bytes}
	l.total += bytes
}

// Delete removes key from the ledger if present.
func (l *ByteLedger) Delete(key string) {
	l.Set(key, "", 0)
}

// Total returns the exact sum of all registered entries.
func (l *ByteLedger) Total() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.total
}

// Cap returns the configured watermark in bytes.
func (l *ByteLedger) Cap() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.capBytes
}

// SetCap updates the watermark in bytes.
func (l *ByteLedger) SetCap(capBytes int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.capBytes = capBytes
}

// Fits reports whether adding delta bytes stays within the ledger watermark.
func (l *ByteLedger) Fits(delta int64) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.total+delta <= l.capBytes
}

// BytesByKind returns the sum of registered bytes for kind.
func (l *ByteLedger) BytesByKind(kind LedgerKind) int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	var sum int64
	for _, e := range l.entries {
		if e.kind == kind {
			sum += e.bytes
		}
	}
	return sum
}

// Snapshot returns a consistent breakdown of all registered entries.
func (l *ByteLedger) Snapshot() LedgerSnapshot {
	l.mu.Lock()
	defer l.mu.Unlock()
	snap := LedgerSnapshot{
		Total:   l.total,
		Cap:     l.capBytes,
		Entries: len(l.entries),
	}
	for _, e := range l.entries {
		switch e.kind {
		case KindSlot:
			snap.SlotBytes += e.bytes
		case KindLazyPrefill:
			snap.LazyPrefillBytes += e.bytes
		case KindCohortArena:
			snap.CohortArenaBytes += e.bytes
		case KindPrefixStore:
			snap.PrefixStoreBytes += e.bytes
		}
	}
	return snap
}

// AdmitCohortMemory enforces the unified admission order on cohort arrival:
// 1) shed/evict unpinned scalar slots in LRU order, 2) release cached cohort
// arenas if the watermark is still tight, 3) let the cohort allocate and run.
func AdmitCohortMemory(
	ledger *ByteLedger,
	needBytes int64,
	arenasCached *bool,
	shedIdleSlots func(int64) int64,
	evictIdleSlots func(int64) int,
	releaseArenas func(),
) {
	if shedIdleSlots != nil {
		shedNeed := needBytes
		if ledger != nil {
			snap := ledger.Snapshot()
			if snap.Cap > 0 {
				shedNeed = max(snap.Total+needBytes-snap.Cap, 0)
			}
		}
		if shedNeed > 0 {
			shedIdleSlots(shedNeed)
		}
	} else if evictIdleSlots != nil {
		evictIdleSlots(needBytes)
	}
	if arenasCached != nil && *arenasCached && releaseArenas != nil && ledger != nil && !ledger.Fits(needBytes) {
		releaseArenas()
		*arenasCached = false
		ledger.Delete("cohort_arena")
	}
}

// SyncCohortLedger updates ledger with the current cohort arena and
// cross-request prefix store footprints, recording the last positive arena
// footprint in lastArenaBytes for proactive admission after release.
func SyncCohortLedger(
	ledger *ByteLedger,
	cohortArenaBytes func() int64,
	prefixStoreBytes func() int64,
	lastArenaBytes *int64,
) {
	if ledger == nil {
		return
	}
	if cohortArenaBytes != nil {
		b := cohortArenaBytes()
		ledger.Set("cohort_arena", KindCohortArena, b)
		if b > 0 && lastArenaBytes != nil {
			*lastArenaBytes = b
		}
	}
	if prefixStoreBytes != nil {
		ledger.Set("prefix_store", KindPrefixStore, prefixStoreBytes())
	}
}

// PageUnionLedger tracks physical KV page IDs held by active sequences and idle
// cached prefixes using exact per-page refcounts. Admission on idle prefix
// switch evaluates the exact physical-page union cardinality
// |Union(all active sequences except seqID) U newPages| against pageCap,
// preventing OOM over-commit near capacity without falsely rejecting sequences
// that share already-resident physical pages.
type PageUnionLedger struct {
	mu              sync.Mutex
	pageCap         int
	pageRefs        map[int64]int
	seqPages        map[string][]int64
	idlePrefixes    map[string][]int64
	idlePageRefs    map[int64]int
	activeUnionPeak int
}

// NewPageUnionLedger creates a PageUnionLedger with the given physical page
// capacity. A non-positive pageCap disables the page-union cap (unbounded).
func NewPageUnionLedger(pageCap int) *PageUnionLedger {
	return &PageUnionLedger{
		pageCap:      pageCap,
		pageRefs:     make(map[int64]int),
		seqPages:     make(map[string][]int64),
		idlePrefixes: make(map[string][]int64),
		idlePageRefs: make(map[int64]int),
	}
}

// PageCap returns the configured physical page union capacity.
func (p *PageUnionLedger) PageCap() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.pageCap
}

// SetPageCap updates the physical page union capacity.
func (p *PageUnionLedger) SetPageCap(pageCap int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pageCap = pageCap
}

// ActivePageUnionCount returns the O(1) cardinality of the active physical page union.
func (p *PageUnionLedger) ActivePageUnionCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.pageRefs)
}

// IdlePageUnionCount returns the O(1) cardinality of physical pages referenced by
// registered idle prefixes.
func (p *PageUnionLedger) IdlePageUnionCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.idlePageRefs)
}

// PeakPageUnionCount returns the high-water mark of ActivePageUnionCount.
func (p *PageUnionLedger) PeakPageUnionCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.activeUnionPeak
}

// PageRefCount returns the active reference count for pageID.
func (p *PageUnionLedger) PageRefCount(pageID int64) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.pageRefs[pageID]
}

// SequencePages returns a copy of the sorted unique physical page IDs held by seqID.
func (p *PageUnionLedger) SequencePages(seqID string) []int64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	pages := p.seqPages[seqID]
	if len(pages) == 0 {
		return nil
	}
	out := make([]int64, len(pages))
	copy(out, pages)
	return out
}

// RegisterIdlePrefix records or replaces the physical pages cached for an idle prefix.
func (p *PageUnionLedger) RegisterIdlePrefix(prefixID string, pages []int64) {
	unique := normalizePagesCopy(pages)
	p.mu.Lock()
	defer p.mu.Unlock()
	p.ensureMapsLocked()
	if old, ok := p.idlePrefixes[prefixID]; ok {
		for _, id := range old {
			if rc := p.idlePageRefs[id] - 1; rc <= 0 {
				delete(p.idlePageRefs, id)
			} else {
				p.idlePageRefs[id] = rc
			}
		}
		delete(p.idlePrefixes, prefixID)
	}
	if len(unique) == 0 {
		return
	}
	p.idlePrefixes[prefixID] = unique
	for _, id := range unique {
		p.idlePageRefs[id]++
	}
}

// UnregisterIdlePrefix removes a cached idle prefix and decrements its idle page refcounts.
func (p *PageUnionLedger) UnregisterIdlePrefix(prefixID string) {
	p.RegisterIdlePrefix(prefixID, nil)
}

// IdlePrefixPages returns a copy of the sorted unique physical page IDs for prefixID.
func (p *PageUnionLedger) IdlePrefixPages(prefixID string) []int64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	pages := p.idlePrefixes[prefixID]
	if len(pages) == 0 {
		return nil
	}
	out := make([]int64, len(pages))
	copy(out, pages)
	return out
}

// CanAdmitPrefixSwitch reports whether switching seqID to newPages keeps the
// exact active physical-page union within pageCap without mutating state.
func (p *PageUnionLedger) CanAdmitPrefixSwitch(seqID string, newPages []int64) bool {
	unique := normalizePagesView(newPages)
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.canAdmitNormalizedLocked(seqID, unique)
}

// AdmitPrefixSwitch atomically checks whether switching seqID to newPages keeps
// the exact active physical-page union within pageCap, and commits the switch if so.
func (p *PageUnionLedger) AdmitPrefixSwitch(seqID string, newPages []int64) bool {
	unique := normalizePagesCopy(newPages)
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.admitNormalizedLocked(seqID, unique)
}

// AdmitIdlePrefixSwitch atomically switches seqID to the pages of a registered
// idle prefix unioned with optional extraPages, enforcing the exact physical-page
// union cap. Returns false if prefixID is not registered or the union exceeds pageCap.
func (p *PageUnionLedger) AdmitIdlePrefixSwitch(seqID, prefixID string, extraPages []int64) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	idle, ok := p.idlePrefixes[prefixID]
	if !ok {
		return false
	}
	var unique []int64
	if len(extraPages) == 0 {
		unique = make([]int64, len(idle))
		copy(unique, idle)
	} else {
		merged := make([]int64, 0, len(idle)+len(extraPages))
		merged = append(merged, idle...)
		merged = append(merged, extraPages...)
		unique = normalizePagesInPlace(merged)
	}
	return p.admitNormalizedLocked(seqID, unique)
}

// RegisterPages registers or replaces seqID's active physical pages subject to
// the exact physical-page union cap.
func (p *PageUnionLedger) RegisterPages(seqID string, pages []int64) bool {
	return p.AdmitPrefixSwitch(seqID, pages)
}

// ReleasePages releases all active physical pages held by seqID.
func (p *PageUnionLedger) ReleasePages(seqID string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	old, ok := p.seqPages[seqID]
	if !ok {
		return
	}
	for _, id := range old {
		if rc := p.pageRefs[id] - 1; rc <= 0 {
			delete(p.pageRefs, id)
		} else {
			p.pageRefs[id] = rc
		}
	}
	delete(p.seqPages, seqID)
}

// VerifyInvariants validates internal refcount consistency and pageCap compliance.
func (p *PageUnionLedger) VerifyInvariants() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pageCap > 0 && len(p.pageRefs) > p.pageCap {
		return fmt.Errorf("active page union %d exceeds cap %d", len(p.pageRefs), p.pageCap)
	}
	expected := make(map[int64]int, len(p.pageRefs))
	for seqID, pages := range p.seqPages {
		for i, id := range pages {
			if i > 0 && pages[i-1] >= id {
				return fmt.Errorf("sequence %q pages not strictly ascending at %d", seqID, i)
			}
			expected[id]++
		}
	}
	if len(expected) != len(p.pageRefs) {
		return fmt.Errorf("pageRefs len %d != expected %d", len(p.pageRefs), len(expected))
	}
	for id, rc := range p.pageRefs {
		if rc <= 0 {
			return fmt.Errorf("non-positive refcount %d for page %d", rc, id)
		}
		if expected[id] != rc {
			return fmt.Errorf("page %d refcount %d != expected %d", id, rc, expected[id])
		}
	}
	return nil
}

func (p *PageUnionLedger) ensureMapsLocked() {
	if p.pageRefs == nil {
		p.pageRefs = make(map[int64]int)
	}
	if p.seqPages == nil {
		p.seqPages = make(map[string][]int64)
	}
	if p.idlePrefixes == nil {
		p.idlePrefixes = make(map[string][]int64)
	}
	if p.idlePageRefs == nil {
		p.idlePageRefs = make(map[int64]int)
	}
}

func (p *PageUnionLedger) postSwitchUnionLocked(seqID string, uniqueNew []int64) int {
	oldPages := p.seqPages[seqID]
	freed := 0
	for _, id := range oldPages {
		if p.pageRefs[id] == 1 {
			freed++
		}
	}
	addedNotInOthers := 0
	oi := 0
	for _, id := range uniqueNew {
		for oi < len(oldPages) && oldPages[oi] < id {
			oi++
		}
		inOld := oi < len(oldPages) && oldPages[oi] == id
		ref := p.pageRefs[id]
		if inOld {
			if ref <= 1 {
				addedNotInOthers++
			}
		} else if ref == 0 {
			addedNotInOthers++
		}
	}
	return (len(p.pageRefs) - freed) + addedNotInOthers
}

func (p *PageUnionLedger) canAdmitNormalizedLocked(seqID string, uniqueNew []int64) bool {
	if p.pageCap <= 0 {
		return true
	}
	return p.postSwitchUnionLocked(seqID, uniqueNew) <= p.pageCap
}

func (p *PageUnionLedger) admitNormalizedLocked(seqID string, uniqueNew []int64) bool {
	p.ensureMapsLocked()
	if !p.canAdmitNormalizedLocked(seqID, uniqueNew) {
		return false
	}
	if old, ok := p.seqPages[seqID]; ok {
		for _, id := range old {
			if rc := p.pageRefs[id] - 1; rc <= 0 {
				delete(p.pageRefs, id)
			} else {
				p.pageRefs[id] = rc
			}
		}
		delete(p.seqPages, seqID)
	}
	if len(uniqueNew) > 0 {
		p.seqPages[seqID] = uniqueNew
		for _, id := range uniqueNew {
			p.pageRefs[id]++
		}
	}
	if len(p.pageRefs) > p.activeUnionPeak {
		p.activeUnionPeak = len(p.pageRefs)
	}
	return true
}

func isStrictlyAscending(pages []int64) bool {
	for i := 1; i < len(pages); i++ {
		if pages[i-1] >= pages[i] {
			return false
		}
	}
	return true
}

func normalizePagesView(pages []int64) []int64 {
	if len(pages) <= 1 || isStrictlyAscending(pages) {
		return pages
	}
	return normalizePagesCopy(pages)
}

func normalizePagesCopy(pages []int64) []int64 {
	if len(pages) == 0 {
		return nil
	}
	cp := make([]int64, len(pages))
	copy(cp, pages)
	return normalizePagesInPlace(cp)
}

func normalizePagesInPlace(pages []int64) []int64 {
	if len(pages) <= 1 {
		return pages
	}
	if !isStrictlyAscending(pages) {
		slices.Sort(pages)
		pages = slices.Compact(pages)
	}
	return pages
}

func (l *ByteLedger) ensurePageUnion() *PageUnionLedger {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.pageUnion == nil {
		l.pageUnion = NewPageUnionLedger(0)
	}
	return l.pageUnion
}

func (l *ByteLedger) syncPageUnionBytes() {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.pageUnion == nil || l.pageBytes <= 0 {
		return
	}
	bytes := int64(l.pageUnion.ActivePageUnionCount()) * l.pageBytes
	const key = "page_union"
	if prev, ok := l.entries[key]; ok {
		l.total -= prev.bytes
		delete(l.entries, key)
	}
	if bytes <= 0 {
		return
	}
	if l.entries == nil {
		l.entries = make(map[string]ledgerEntry)
	}
	l.entries[key] = ledgerEntry{kind: KindSlot, bytes: bytes}
	l.total += bytes
}

// SetPageCap configures the physical-page-union capacity on ByteLedger.
func (l *ByteLedger) SetPageCap(pageCap int) {
	l.ensurePageUnion().SetPageCap(pageCap)
}

// SetPageUnion configures both the physical-page-union capacity and optional
// per-page byte weight synced into ByteLedger's byte watermark.
func (l *ByteLedger) SetPageUnion(pageCap int, pageBytes int64) {
	l.mu.Lock()
	if l.pageUnion == nil {
		l.pageUnion = NewPageUnionLedger(pageCap)
	} else {
		l.pageUnion.SetPageCap(pageCap)
	}
	l.pageBytes = pageBytes
	l.mu.Unlock()
	l.syncPageUnionBytes()
}

// PageUnion returns the underlying PageUnionLedger, initializing it if needed.
func (l *ByteLedger) PageUnion() *PageUnionLedger {
	return l.ensurePageUnion()
}

// PageCap returns the configured physical-page-union capacity.
func (l *ByteLedger) PageCap() int {
	l.mu.Lock()
	pu := l.pageUnion
	l.mu.Unlock()
	if pu == nil {
		return 0
	}
	return pu.PageCap()
}

// ActivePageUnionCount returns the cardinality of the active physical page union.
func (l *ByteLedger) ActivePageUnionCount() int {
	l.mu.Lock()
	pu := l.pageUnion
	l.mu.Unlock()
	if pu == nil {
		return 0
	}
	return pu.ActivePageUnionCount()
}

// RegisterPages registers or replaces seqID's active physical pages under pageCap.
func (l *ByteLedger) RegisterPages(seqID string, pages []int64) bool {
	ok := l.ensurePageUnion().RegisterPages(seqID, pages)
	if ok {
		l.syncPageUnionBytes()
	}
	return ok
}

// ReleasePages releases all active physical pages held by seqID.
func (l *ByteLedger) ReleasePages(seqID string) {
	l.ensurePageUnion().ReleasePages(seqID)
	l.syncPageUnionBytes()
}

// CanAdmitPrefixSwitch reports whether switching seqID to newPages stays within pageCap.
func (l *ByteLedger) CanAdmitPrefixSwitch(seqID string, newPages []int64) bool {
	return l.ensurePageUnion().CanAdmitPrefixSwitch(seqID, newPages)
}

// AdmitPrefixSwitch atomically checks and commits an idle prefix switch for seqID.
func (l *ByteLedger) AdmitPrefixSwitch(seqID string, newPages []int64) bool {
	ok := l.ensurePageUnion().AdmitPrefixSwitch(seqID, newPages)
	if ok {
		l.syncPageUnionBytes()
	}
	return ok
}

// RegisterIdlePrefix records or replaces the physical pages for a cached idle prefix.
func (l *ByteLedger) RegisterIdlePrefix(prefixID string, pages []int64) {
	l.ensurePageUnion().RegisterIdlePrefix(prefixID, pages)
}

// UnregisterIdlePrefix removes a cached idle prefix.
func (l *ByteLedger) UnregisterIdlePrefix(prefixID string) {
	l.ensurePageUnion().UnregisterIdlePrefix(prefixID)
}

// AdmitIdlePrefixSwitch atomically switches seqID to a registered idle prefix
// plus optional extraPages under the exact physical-page-union cap.
func (l *ByteLedger) AdmitIdlePrefixSwitch(seqID, prefixID string, extraPages []int64) bool {
	ok := l.ensurePageUnion().AdmitIdlePrefixSwitch(seqID, prefixID, extraPages)
	if ok {
		l.syncPageUnionBytes()
	}
	return ok
}
