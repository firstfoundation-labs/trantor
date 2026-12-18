package model

import (
	"container/list"
	"errors"
	"fmt"
	"sync"

	"firstfoundation.si/trantor/internal/cachelayout"
)

// DefaultGDNPrefixCacheCapacity matches the 4-session capacity from carloslfu/slotstream.
const DefaultGDNPrefixCacheCapacity = 4

var (
	ErrBackwardRewind = errors.New("gdn prefix cache: backward rewind refused by extend-only invariant")

	// ErrPrefixDivergence is returned when Put attempts to update state for a divergent token prefix.
	ErrPrefixDivergence = errors.New("gdn prefix cache: prefix divergence refused by extend-only invariant")

	// ErrEmptySessionID is returned when sessionID is empty.
	ErrEmptySessionID = errors.New("gdn prefix cache: session ID cannot be empty")

	// ErrEmptyTokens is returned when tokenIDs is empty.
	ErrEmptyTokens = errors.New("gdn prefix cache: token prefix cannot be empty")
)

type LinearLayerState struct {
	Layer     int       `json:"layer"`
	Conv      []float32 `json:"conv,omitempty"`
	Recurrent []float32 `json:"recurrent,omitempty"`
}

type GDNLayerState = LinearLayerState

func (l LinearLayerState) Clone() LinearLayerState {
	var conv, rec []float32
	if len(l.Conv) > 0 {
		conv = append([]float32(nil), l.Conv...)
	}
	if len(l.Recurrent) > 0 {
		rec = append([]float32(nil), l.Recurrent...)
	}
	return LinearLayerState{
		Layer:     l.Layer,
		Conv:      conv,
		Recurrent: rec,
	}
}

type LinearStateSnapshot struct {
	SessionID string             `json:"session_id,omitempty"`
	TokenIDs  []int              `json:"token_ids,omitempty"`
	Layers    []LinearLayerState `json:"layers,omitempty"`
}

type StateSnapshot = LinearStateSnapshot

// Clone returns an atomic, independent deep copy of the snapshot to prevent reference leaks.
func (s StateSnapshot) Clone() StateSnapshot {
	var tokenIDs []int
	if len(s.TokenIDs) > 0 {
		tokenIDs = append([]int(nil), s.TokenIDs...)
	}
	var layers []GDNLayerState
	if len(s.Layers) > 0 {
		layers = make([]GDNLayerState, len(s.Layers))
		for i, l := range s.Layers {
			layers[i] = l.Clone()
		}
	}
	return StateSnapshot{
		SessionID: s.SessionID,
		TokenIDs:  tokenIDs,
		Layers:    layers,
	}
}

// Layer returns the state for the given layer index if present.
func (s StateSnapshot) Layer(layer int) (GDNLayerState, bool) {
	for _, l := range s.Layers {
		if l.Layer == layer {
			return l, true
		}
	}
	return GDNLayerState{}, false
}

// LayerCount returns the number of captured layers.
func (s StateSnapshot) LayerCount() int {
	return len(s.Layers)
}

// TotalBytes returns the total memory footprint in bytes across all layers and token IDs.
func (s StateSnapshot) TotalBytes() int64 {
	var bytes int64
	bytes += int64(len(s.TokenIDs) * 8)
	for _, l := range s.Layers {
		bytes += int64(len(l.Conv)*4 + len(l.Recurrent)*4)
	}
	return bytes
}

// FromQwen35GDNLayerSnapshots constructs a StateSnapshot from native Metal layer snapshots.
func FromQwen35GDNLayerSnapshots(sessionID string, tokenIDs []int, snaps []qwen35GDNLayerSnapshot) StateSnapshot {
	layers := make([]GDNLayerState, len(snaps))
	for i, s := range snaps {
		layers[i] = GDNLayerState{
			Layer:     s.layer,
			Conv:      append([]float32(nil), s.conv...),
			Recurrent: append([]float32(nil), s.recurrent...),
		}
	}
	var tok []int
	if len(tokenIDs) > 0 {
		tok = append([]int(nil), tokenIDs...)
	}
	return StateSnapshot{
		SessionID: sessionID,
		TokenIDs:  tok,
		Layers:    layers,
	}
}

// ToQwen35GDNLayerSnapshots converts StateSnapshot layers to native Metal layer snapshots.
func (s StateSnapshot) ToQwen35GDNLayerSnapshots() []qwen35GDNLayerSnapshot {
	out := make([]qwen35GDNLayerSnapshot, len(s.Layers))
	for i, l := range s.Layers {
		out[i] = qwen35GDNLayerSnapshot{
			layer:     l.Layer,
			conv:      append([]float32(nil), l.Conv...),
			recurrent: append([]float32(nil), l.Recurrent...),
		}
	}
	return out
}

type LinearStatePrefixCacheStats struct {
	Hits      int64 `json:"hits"`
	Misses    int64 `json:"misses"`
	Puts      int64 `json:"puts"`
	Evictions int64 `json:"evictions"`
	Refusals  int64 `json:"refusals"`
}

type GDNPrefixCacheStats = LinearStatePrefixCacheStats

type LinearStatePrefixCacheConfig struct {
	ModelFamily string
	Capacity    int
}

type gdnCacheEntry struct {
	sessionID string
	tokenIDs  []int
	handle    cachelayout.GDNStateHandle
	byteSize  int64
}

type LinearStatePrefixCache struct {
	mu          sync.RWMutex
	modelFamily string
	capacity    int
	sessions    map[string]*list.Element
	lru         *list.List
	pool        *cachelayout.GDNStatePool
	stats       LinearStatePrefixCacheStats
}

type GDNPrefixCache = LinearStatePrefixCache

func layersToGDNViews(layers []LinearLayerState) []cachelayout.GDNLayerView {
	if len(layers) == 0 {
		return nil
	}
	views := make([]cachelayout.GDNLayerView, len(layers))
	for i, l := range layers {
		views[i] = cachelayout.GDNLayerView{
			Layer:     l.Layer,
			Conv:      l.Conv,
			Recurrent: l.Recurrent,
		}
	}
	return views
}

func gdnViewsToLayers(views []cachelayout.GDNLayerView) []LinearLayerState {
	if len(views) == 0 {
		return nil
	}
	layers := make([]LinearLayerState, len(views))
	for i, v := range views {
		layers[i] = LinearLayerState{
			Layer:     v.Layer,
			Conv:      v.Conv,
			Recurrent: v.Recurrent,
		}
	}
	return layers
}

func NewLinearStatePrefixCache(cfg LinearStatePrefixCacheConfig) *LinearStatePrefixCache {
	capacity := cfg.Capacity
	if capacity <= 0 {
		capacity = DefaultGDNPrefixCacheCapacity
	}
	family := cfg.ModelFamily
	if family == "" {
		family = "linear-state"
	}
	return &LinearStatePrefixCache{
		modelFamily: family,
		capacity:    capacity,
		sessions:    make(map[string]*list.Element),
		lru:         list.New(),
		pool:        cachelayout.NewGDNStatePool(),
	}
}

func NewGDNPrefixCache(capacity int) *GDNPrefixCache {
	return NewLinearStatePrefixCache(LinearStatePrefixCacheConfig{
		ModelFamily: "gdn",
		Capacity:    capacity,
	})
}

func (c *LinearStatePrefixCache) ensurePoolLocked() *cachelayout.GDNStatePool {
	if c.pool == nil {
		c.pool = cachelayout.NewGDNStatePool()
	}
	return c.pool
}

// Pool returns the underlying indexed zero-copy GDN state pool backing this prefix cache.
func (c *LinearStatePrefixCache) Pool() *cachelayout.GDNStatePool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.ensurePoolLocked()
}

func (c *LinearStatePrefixCache) ModelFamily() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.modelFamily
}

// Capacity returns the maximum number of conversation sessions retained in the cache.
func (c *GDNPrefixCache) Capacity() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.capacity
}

// Len returns the current number of cached conversation sessions.
func (c *GDNPrefixCache) Len() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.sessions)
}

// Stats returns a copy of cache telemetry.
func (c *GDNPrefixCache) Stats() GDNPrefixCacheStats {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.stats
}

// HeldTokens returns a copy of the held token sequence for sessionID if cached.
func (c *GDNPrefixCache) HeldTokens(sessionID string) ([]int, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	elem, ok := c.sessions[sessionID]
	if !ok {
		return nil, false
	}
	entry := elem.Value.(*gdnCacheEntry)
	return append([]int(nil), entry.tokenIDs...), true
}

// TotalBytes returns the total logical memory footprint in bytes across all cached sessions.
func (c *GDNPrefixCache) TotalBytes() int64 {
	c.mu.RLock()
	defer c.mu.RUnlock()

	var total int64
	for _, elem := range c.sessions {
		entry := elem.Value.(*gdnCacheEntry)
		total += int64(len(entry.tokenIDs)*8) + entry.byteSize
	}
	return total
}

// PhysicalBytes returns the deduplicated physical tensor bytes currently resident in the CoW pool.
func (c *GDNPrefixCache) PhysicalBytes() int64 {
	c.mu.RLock()
	pool := c.pool
	c.mu.RUnlock()
	if pool == nil {
		return 0
	}
	return pool.Stats().TotalPhysicalBytes
}

// Clear removes all sessions from the cache and releases their pooled state handles.
func (c *GDNPrefixCache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.pool != nil {
		for _, elem := range c.sessions {
			entry := elem.Value.(*gdnCacheEntry)
			if entry.handle.IsValid() {
				_, _ = c.pool.Release(entry.handle)
			}
		}
	}
	c.sessions = make(map[string]*list.Element)
	c.lru.Init()
}

func (c *GDNPrefixCache) matchEntryLocked(sessionID string, tokenIDs []int) (*list.Element, *gdnCacheEntry, bool) {
	elem, ok := c.sessions[sessionID]
	if !ok {
		return nil, nil, false
	}
	entry := elem.Value.(*gdnCacheEntry)
	held := entry.tokenIDs

	// Prompt cannot be shorter than the irreversible linear recurrence fold.
	if len(tokenIDs) < len(held) {
		return nil, nil, false
	}

	// Strict prefix matching: prompt must match all held tokens exactly.
	for i, tok := range held {
		if tokenIDs[i] != tok {
			return nil, nil, false
		}
	}
	return elem, entry, true
}

func (c *GDNPrefixCache) Get(sessionID string, tokenIDs []int) (StateSnapshot, bool) {
	if sessionID == "" || len(tokenIDs) == 0 {
		c.mu.Lock()
		c.stats.Misses++
		c.mu.Unlock()
		return StateSnapshot{}, false
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	elem, entry, ok := c.matchEntryLocked(sessionID, tokenIDs)
	if !ok {
		c.stats.Misses++
		return StateSnapshot{}, false
	}

	pool := c.ensurePoolLocked()
	clonedViews, err := pool.CloneLayers(entry.handle)
	if err != nil {
		c.stats.Misses++
		return StateSnapshot{}, false
	}

	c.lru.MoveToFront(elem)
	c.stats.Hits++
	return StateSnapshot{
		SessionID: entry.sessionID,
		TokenIDs:  append([]int(nil), entry.tokenIDs...),
		Layers:    gdnViewsToLayers(clonedViews),
	}, true
}

// GetHandle returns an O(1) zero-copy CoW handle for the cached prefix state without deep-copying
// layer tensors. The caller owns the returned handle and must call ReleaseHandle when finished.
func (c *GDNPrefixCache) GetHandle(sessionID string, tokenIDs []int) (cachelayout.GDNStateHandle, []int, bool) {
	if sessionID == "" || len(tokenIDs) == 0 {
		c.mu.Lock()
		c.stats.Misses++
		c.mu.Unlock()
		return cachelayout.InvalidGDNStateHandle, nil, false
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	elem, entry, ok := c.matchEntryLocked(sessionID, tokenIDs)
	if !ok {
		c.stats.Misses++
		return cachelayout.InvalidGDNStateHandle, nil, false
	}

	pool := c.ensurePoolLocked()
	forked, err := pool.Fork(entry.handle)
	if err != nil {
		c.stats.Misses++
		return cachelayout.InvalidGDNStateHandle, nil, false
	}

	c.lru.MoveToFront(elem)
	c.stats.Hits++
	return forked, append([]int(nil), entry.tokenIDs...), true
}

// ForkSession performs an O(1) zero-copy CoW prefix fork from parentSessionID to childSessionID.
// Zero GDN state bytes are copied; both sessions share the same pooled slot until either mutates.
func (c *GDNPrefixCache) ForkSession(parentSessionID, childSessionID string) error {
	if parentSessionID == "" || childSessionID == "" {
		c.mu.Lock()
		c.stats.Refusals++
		c.mu.Unlock()
		return ErrEmptySessionID
	}
	if parentSessionID == childSessionID {
		return nil
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	parentElem, ok := c.sessions[parentSessionID]
	if !ok {
		c.stats.Misses++
		return fmt.Errorf("gdn prefix cache: parent session %q not found", parentSessionID)
	}
	parentEntry := parentElem.Value.(*gdnCacheEntry)
	pool := c.ensurePoolLocked()
	forkedHandle, err := pool.Fork(parentEntry.handle)
	if err != nil {
		return err
	}

	if existingElem, exists := c.sessions[childSessionID]; exists {
		existing := existingElem.Value.(*gdnCacheEntry)
		if existing.handle.IsValid() {
			_, _ = pool.Release(existing.handle)
		}
		existing.tokenIDs = append([]int(nil), parentEntry.tokenIDs...)
		existing.handle = forkedHandle
		existing.byteSize = parentEntry.byteSize
		c.lru.MoveToFront(existingElem)
		c.stats.Puts++
		return nil
	}

	c.evictLRULocked()

	childEntry := &gdnCacheEntry{
		sessionID: childSessionID,
		tokenIDs:  append([]int(nil), parentEntry.tokenIDs...),
		handle:    forkedHandle,
		byteSize:  parentEntry.byteSize,
	}
	elem := c.lru.PushFront(childEntry)
	c.sessions[childSessionID] = elem
	c.stats.Puts++
	return nil
}

// ReleaseHandle releases a handle previously obtained via GetHandle.
func (c *GDNPrefixCache) ReleaseHandle(h cachelayout.GDNStateHandle) error {
	c.mu.RLock()
	pool := c.pool
	c.mu.RUnlock()
	if pool == nil {
		return cachelayout.ErrInvalidGDNHandle
	}
	_, err := pool.Release(h)
	return err
}

func (c *GDNPrefixCache) evictLRULocked() {
	if c.capacity > 0 && c.lru.Len() >= c.capacity {
		oldest := c.lru.Back()
		if oldest != nil {
			oldEntry := oldest.Value.(*gdnCacheEntry)
			delete(c.sessions, oldEntry.sessionID)
			c.lru.Remove(oldest)
			if c.pool != nil && oldEntry.handle.IsValid() {
				_, _ = c.pool.Release(oldEntry.handle)
			}
			c.stats.Evictions++
		}
	}
}

func validateExtendOnly(sessionID string, held, tokenIDs []int) error {
	if len(tokenIDs) < len(held) {
		return fmt.Errorf("%w: cannot rewind session %q from %d tokens to %d tokens",
			ErrBackwardRewind, sessionID, len(held), len(tokenIDs))
	}
	for i, tok := range held {
		if tokenIDs[i] != tok {
			return fmt.Errorf("%w: token mismatch in session %q at position %d (held %d, got %d)",
				ErrPrefixDivergence, sessionID, i, tok, tokenIDs[i])
		}
	}
	return nil
}

// PutHandle stores an existing pooled GDNStateHandle into the cache with zero tensor copies by
// retaining a CoW reference to handle.
func (c *GDNPrefixCache) PutHandle(sessionID string, tokenIDs []int, handle cachelayout.GDNStateHandle) error {
	if sessionID == "" {
		c.mu.Lock()
		c.stats.Refusals++
		c.mu.Unlock()
		return ErrEmptySessionID
	}
	if len(tokenIDs) == 0 {
		c.mu.Lock()
		c.stats.Refusals++
		c.mu.Unlock()
		return ErrEmptyTokens
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if elem, ok := c.sessions[sessionID]; ok {
		entry := elem.Value.(*gdnCacheEntry)
		if err := validateExtendOnly(sessionID, entry.tokenIDs, tokenIDs); err != nil {
			c.stats.Refusals++
			return err
		}
	}

	pool := c.ensurePoolLocked()
	retained, err := pool.Fork(handle)
	if err != nil {
		c.stats.Refusals++
		return err
	}
	byteSize := pool.ByteSize(retained)

	if elem, ok := c.sessions[sessionID]; ok {
		entry := elem.Value.(*gdnCacheEntry)
		if entry.handle.IsValid() {
			_, _ = pool.Release(entry.handle)
		}
		entry.tokenIDs = append([]int(nil), tokenIDs...)
		entry.handle = retained
		entry.byteSize = byteSize
		c.lru.MoveToFront(elem)
		c.stats.Puts++
		return nil
	}

	c.evictLRULocked()

	newEntry := &gdnCacheEntry{
		sessionID: sessionID,
		tokenIDs:  append([]int(nil), tokenIDs...),
		handle:    retained,
		byteSize:  byteSize,
	}
	elem := c.lru.PushFront(newEntry)
	c.sessions[sessionID] = elem
	c.stats.Puts++
	return nil
}

func (c *GDNPrefixCache) Put(sessionID string, tokenIDs []int, state StateSnapshot) error {
	if sessionID == "" {
		c.mu.Lock()
		c.stats.Refusals++
		c.mu.Unlock()
		return ErrEmptySessionID
	}
	if len(tokenIDs) == 0 {
		c.mu.Lock()
		c.stats.Refusals++
		c.mu.Unlock()
		return ErrEmptyTokens
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	pool := c.ensurePoolLocked()
	views := layersToGDNViews(state.Layers)

	if elem, ok := c.sessions[sessionID]; ok {
		entry := elem.Value.(*gdnCacheEntry)
		if err := validateExtendOnly(sessionID, entry.tokenIDs, tokenIDs); err != nil {
			c.stats.Refusals++
			return err
		}

		// Valid extension or state update at current prefix length.
		// WriteLayers updates in-place if uniquely owned, or CoW-allocates if shared.
		updatedHandle, _, err := pool.WriteLayers(entry.handle, views)
		if err != nil {
			updatedHandle = pool.Alloc(views)
		}
		entry.tokenIDs = append([]int(nil), tokenIDs...)
		entry.handle = updatedHandle
		entry.byteSize = pool.ByteSize(updatedHandle)
		c.lru.MoveToFront(elem)
		c.stats.Puts++
		return nil
	}

	// New session: enforce bounded capacity via LRU eviction.
	c.evictLRULocked()

	handle := pool.Alloc(views)
	newEntry := &gdnCacheEntry{
		sessionID: sessionID,
		tokenIDs:  append([]int(nil), tokenIDs...),
		handle:    handle,
		byteSize:  pool.ByteSize(handle),
	}
	elem := c.lru.PushFront(newEntry)
	c.sessions[sessionID] = elem
	c.stats.Puts++
	return nil
}

func (c *GDNPrefixCache) Evict(sessionID string) {
	if sessionID == "" {
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if elem, ok := c.sessions[sessionID]; ok {
		entry := elem.Value.(*gdnCacheEntry)
		delete(c.sessions, sessionID)
		c.lru.Remove(elem)
		if c.pool != nil && entry.handle.IsValid() {
			_, _ = c.pool.Release(entry.handle)
		}
		c.stats.Evictions++
	}
}
