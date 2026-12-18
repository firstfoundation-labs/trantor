package model

import (
	"errors"
	"fmt"
	"sync"

	"firstfoundation.si/trantor/internal/cachelayout"
)

type RecurrentStateSlab struct {
	BlockIndex int             `json:"block_index"`
	TokenCount int             `json:"token_count"`
	TokenIDs   []int           `json:"token_ids,omitempty"`
	Layers     []GDNLayerState `json:"layers,omitempty"`
	SizeBytes  int64           `json:"size_bytes"`
	IsFrozen   bool            `json:"is_frozen"`

	pool   *cachelayout.GDNStatePool
	handle cachelayout.GDNStateHandle
}

// computeSlabSizeBytes calculates total memory footprint in bytes for token IDs and layer states.
func computeSlabSizeBytes(tokenIDs []int, layers []GDNLayerState) int64 {
	var size int64
	size += int64(len(tokenIDs) * 8)
	for _, l := range layers {
		size += int64((len(l.Conv) + len(l.Recurrent)) * 4)
	}
	return size
}

func newPooledRecurrentStateSlab(blockIndex int, tokenCount int, tokenIDs []int, pool *cachelayout.GDNStatePool, handle cachelayout.GDNStateHandle) *RecurrentStateSlab {
	var layers []GDNLayerState
	if pool != nil && handle.IsValid() {
		if views, err := pool.ReadView(handle); err == nil {
			layers = gdnViewsToLayers(views)
		}
	}
	var sizeBytes int64
	sizeBytes += int64(len(tokenIDs) * 8)
	if pool != nil && handle.IsValid() {
		sizeBytes += pool.ByteSize(handle)
	}
	return &RecurrentStateSlab{
		BlockIndex: blockIndex,
		TokenCount: tokenCount,
		TokenIDs:   tokenIDs,
		Layers:     layers,
		SizeBytes:  sizeBytes,
		IsFrozen:   false,
		pool:       pool,
		handle:     handle,
	}
}

// NewRecurrentStateSlab constructs a new RecurrentStateSlab with cloned layers and token IDs.
func NewRecurrentStateSlab(blockIndex int, tokenCount int, tokenIDs []int, layers []GDNLayerState) *RecurrentStateSlab {
	var tokCopy []int
	if len(tokenIDs) > 0 {
		tokCopy = append([]int(nil), tokenIDs...)
	}
	layerClones := cloneSidecar(layers)
	return &RecurrentStateSlab{
		BlockIndex: blockIndex,
		TokenCount: tokenCount,
		TokenIDs:   tokCopy,
		Layers:     layerClones,
		SizeBytes:  computeSlabSizeBytes(tokCopy, layerClones),
		IsFrozen:   false,
	}
}

// Handle returns the underlying pooled GDNStateHandle, or InvalidGDNStateHandle if unpooled.
func (s *RecurrentStateSlab) Handle() cachelayout.GDNStateHandle {
	if s == nil {
		return cachelayout.InvalidGDNStateHandle
	}
	return s.handle
}

// Pool returns the backing GDNStatePool, or nil if unpooled.
func (s *RecurrentStateSlab) Pool() *cachelayout.GDNStatePool {
	if s == nil {
		return nil
	}
	return s.pool
}

// RefCount returns the active reference count of the underlying pooled state slot (1 if unpooled).
func (s *RecurrentStateSlab) RefCount() int32 {
	if s == nil {
		return 0
	}
	if s.pool != nil && s.handle.IsValid() {
		return s.pool.RefCount(s.handle)
	}
	return 1
}

// Fork performs an O(1) zero-copy CoW fork of the slab when backed by a GDNStatePool.
// Zero tensor bytes are copied; both slabs share the same physical slot until mutated via MutateLayer/EnsureWritable.
func (s *RecurrentStateSlab) Fork() *RecurrentStateSlab {
	if s == nil {
		return nil
	}
	if s.pool != nil && s.handle.IsValid() {
		forkedHandle, err := s.pool.Fork(s.handle)
		if err == nil {
			return &RecurrentStateSlab{
				BlockIndex: s.BlockIndex,
				TokenCount: s.TokenCount,
				TokenIDs:   s.TokenIDs,
				Layers:     s.Layers,
				SizeBytes:  s.SizeBytes,
				IsFrozen:   s.IsFrozen,
				pool:       s.pool,
				handle:     forkedHandle,
			}
		}
	}
	return s.Clone()
}

// EnsureWritable ensures this slab owns a unique (refcount == 1) pooled slot, triggering CoW materialization if shared.
func (s *RecurrentStateSlab) EnsureWritable() (bool, error) {
	if s == nil {
		return false, nil
	}
	if s.pool != nil && s.handle.IsValid() {
		newHandle, copied, err := s.pool.EnsureWritable(s.handle)
		if err != nil {
			return false, err
		}
		if copied {
			s.handle = newHandle
			if views, rerr := s.pool.ReadView(newHandle); rerr == nil {
				s.Layers = gdnViewsToLayers(views)
			}
		}
		s.IsFrozen = false
		return copied, nil
	}
	s.IsFrozen = false
	return false, nil
}

// MutateLayer mutates the specified layer's conv and recurrent tensors, materializing a private CoW
// copy first if the slab's pooled slot is shared (refcount > 1).
func (s *RecurrentStateSlab) MutateLayer(layer int, fn func(conv, recurrent []float32)) (bool, error) {
	if s == nil {
		return false, cachelayout.ErrInvalidGDNHandle
	}
	if s.pool != nil && s.handle.IsValid() {
		newHandle, copied, err := s.pool.MutateLayer(s.handle, layer, fn)
		if copied && newHandle.IsValid() {
			s.handle = newHandle
			if views, rerr := s.pool.ReadView(newHandle); rerr == nil {
				s.Layers = gdnViewsToLayers(views)
			}
		}
		if err != nil {
			return copied, err
		}
		s.IsFrozen = false
		return copied, nil
	}
	for i := range s.Layers {
		if s.Layers[i].Layer == layer {
			if fn != nil {
				fn(s.Layers[i].Conv, s.Layers[i].Recurrent)
			}
			s.IsFrozen = false
			return false, nil
		}
	}
	return false, cachelayout.ErrGDNLayerNotFound
}

// Release decrements the refcount on the slab's pooled state slot if pooled.
func (s *RecurrentStateSlab) Release() error {
	if s == nil || s.pool == nil || !s.handle.IsValid() {
		return nil
	}
	h := s.handle
	s.handle = cachelayout.InvalidGDNStateHandle
	s.Layers = nil
	_, err := s.pool.Release(h)
	return err
}

// Clone creates an independent deep copy of the recurrent state slab.
func (s *RecurrentStateSlab) Clone() *RecurrentStateSlab {
	if s == nil {
		return nil
	}
	var tokCopy []int
	if len(s.TokenIDs) > 0 {
		tokCopy = append([]int(nil), s.TokenIDs...)
	}
	var layers []GDNLayerState
	if s.pool != nil && s.handle.IsValid() {
		if clonedViews, err := s.pool.CloneLayers(s.handle); err == nil {
			layers = gdnViewsToLayers(clonedViews)
		}
	} else {
		layers = cloneSidecar(s.Layers)
	}
	return &RecurrentStateSlab{
		BlockIndex: s.BlockIndex,
		TokenCount: s.TokenCount,
		TokenIDs:   tokCopy,
		Layers:     layers,
		SizeBytes:  s.SizeBytes,
		IsFrozen:   s.IsFrozen,
	}
}

// Freeze marks the slab as immutable.
func (s *RecurrentStateSlab) Freeze() {
	if s != nil {
		s.IsFrozen = true
	}
}

// ToSidecar returns a cloned slice of layer states suitable for use as a session sidecar.
func (s *RecurrentStateSlab) ToSidecar() []GDNLayerState {
	if s == nil {
		return nil
	}
	if s.pool != nil && s.handle.IsValid() {
		if clonedViews, err := s.pool.CloneLayers(s.handle); err == nil {
			return gdnViewsToLayers(clonedViews)
		}
	}
	return cloneSidecar(s.Layers)
}

// AlignStateStats captures summary statistics for align-mode state checkpoints.
type AlignStateStats struct {
	BlockSize        int   `json:"block_size"`
	CheckpointsCount int   `json:"checkpoints_count"`
	TotalTokens      int   `json:"total_tokens"`
	TotalBytes       int64 `json:"total_bytes"`
}

// AlignStateManager manages block-aligned recurrent state checkpoints for GDN layers.
type AlignStateManager struct {
	mu           sync.RWMutex
	blockSize    int
	pool         *cachelayout.GDNStatePool
	slabs        map[int]*RecurrentStateSlab
	tokenCount   int
	tokenIDs     []int
	activeHandle cachelayout.GDNStateHandle
}

// NewAlignStateManager creates a manager with the specified block size (default 16 if <= 0).
func NewAlignStateManager(blockSize int) *AlignStateManager {
	if blockSize <= 0 {
		blockSize = 16
	}
	return &AlignStateManager{
		blockSize: blockSize,
		pool:      cachelayout.NewGDNStatePool(),
		slabs:     make(map[int]*RecurrentStateSlab),
	}
}

func (m *AlignStateManager) ensurePoolLocked() *cachelayout.GDNStatePool {
	if m.pool == nil {
		m.pool = cachelayout.NewGDNStatePool()
	}
	return m.pool
}

// Pool returns the indexed zero-copy GDNStatePool backing this manager.
func (m *AlignStateManager) Pool() *cachelayout.GDNStatePool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.ensurePoolLocked()
}

// BlockSize returns the configured block size in tokens.
func (m *AlignStateManager) BlockSize() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.blockSize
}

// TokenCount returns the current cumulative token count.
func (m *AlignStateManager) TokenCount() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.tokenCount
}

// ActiveLayers returns a deep copy of the active mutable recurrent layers.
func (m *AlignStateManager) ActiveLayers() []GDNLayerState {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.pool == nil || !m.activeHandle.IsValid() {
		return nil
	}
	views, err := m.pool.CloneLayers(m.activeHandle)
	if err != nil {
		return nil
	}
	return gdnViewsToLayers(views)
}

func (m *AlignStateManager) Step(tokensDelta int, currentLayers []GDNLayerState, tokenIDs []int) (checkpointed bool, blockIdx int, err error) {
	if tokensDelta < 0 {
		return false, -1, fmt.Errorf("model: tokensDelta must be non-negative, got %d", tokensDelta)
	}
	if tokensDelta == 0 {
		return false, -1, nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	m.tokenCount += tokensDelta
	T := m.tokenCount

	if len(tokenIDs) == T {
		m.tokenIDs = append([]int(nil), tokenIDs...)
	} else if len(tokenIDs) == tokensDelta {
		m.tokenIDs = append(m.tokenIDs, tokenIDs...)
	} else if len(tokenIDs) > 0 {
		m.tokenIDs = append([]int(nil), tokenIDs...)
	}

	pool := m.ensurePoolLocked()
	views := layersToGDNViews(currentLayers)

	if T > 0 && T%m.blockSize == 0 {
		B := (T / m.blockSize) - 1
		var slabToks []int
		if len(m.tokenIDs) >= T {
			slabToks = append([]int(nil), m.tokenIDs[:T]...)
		} else if len(tokenIDs) > 0 {
			slabToks = append([]int(nil), tokenIDs...)
		}

		slabHandle := pool.Alloc(views)
		slab := newPooledRecurrentStateSlab(B, T, slabToks, pool, slabHandle)
		slab.Freeze()
		if old, exists := m.slabs[B]; exists && old != nil {
			_ = old.Release()
		}
		m.slabs[B] = slab

		// Zero-copy CoW handoff: active state forks the frozen checkpoint handle (0 bytes copied).
		// On the next non-boundary write, WriteLayers triggers CoW materialization automatically.
		if m.activeHandle.IsValid() {
			_, _ = pool.Release(m.activeHandle)
		}
		if forkedActive, ferr := pool.Fork(slabHandle); ferr == nil {
			m.activeHandle = forkedActive
		} else {
			m.activeHandle = pool.Alloc(views)
		}
		return true, B, nil
	}

	if m.activeHandle.IsValid() {
		updated, _, werr := pool.WriteLayers(m.activeHandle, views)
		if werr == nil {
			m.activeHandle = updated
		} else {
			m.activeHandle = pool.Alloc(views)
		}
	} else {
		m.activeHandle = pool.Alloc(views)
	}
	return false, -1, nil
}

// CheckpointBlock explicitly checkpoints a block with specified index, tokens, token IDs, and layers.
// The returned slab is owned by the manager; callers must not call Release or mutate it directly
// (use GetSlab to obtain an independent CoW-forked slab).
func (m *AlignStateManager) CheckpointBlock(blockIndex int, tokenCount int, tokenIDs []int, layers []GDNLayerState) (*RecurrentStateSlab, error) {
	if blockIndex < 0 {
		return nil, fmt.Errorf("model: invalid block index %d", blockIndex)
	}
	if tokenCount <= 0 {
		tokenCount = (blockIndex + 1) * m.blockSize
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	var tokCopy []int
	if len(tokenIDs) > 0 {
		tokCopy = append([]int(nil), tokenIDs...)
	}
	pool := m.ensurePoolLocked()
	views := layersToGDNViews(layers)
	slabHandle := pool.Alloc(views)
	slab := newPooledRecurrentStateSlab(blockIndex, tokenCount, tokCopy, pool, slabHandle)
	slab.Freeze()
	if old, exists := m.slabs[blockIndex]; exists && old != nil {
		_ = old.Release()
	}
	m.slabs[blockIndex] = slab

	if tokenCount > m.tokenCount {
		m.tokenCount = tokenCount
		if len(tokCopy) > 0 {
			m.tokenIDs = append([]int(nil), tokCopy...)
		}
	}
	if m.activeHandle.IsValid() {
		_, _ = pool.Release(m.activeHandle)
	}
	if forkedActive, ferr := pool.Fork(slabHandle); ferr == nil {
		m.activeHandle = forkedActive
	} else {
		m.activeHandle = pool.Alloc(views)
	}
	return slab, nil
}

// HasCheckpoint reports whether a checkpoint slab exists for the given block index.
func (m *AlignStateManager) HasCheckpoint(blockIndex int) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	_, ok := m.slabs[blockIndex]
	return ok
}

// GetSlab returns an O(1) zero-copy CoW-forked view of the checkpoint slab for the block index.
func (m *AlignStateManager) GetSlab(blockIndex int) (*RecurrentStateSlab, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	slab, ok := m.slabs[blockIndex]
	if !ok {
		return nil, false
	}
	return slab.Fork(), true
}

// Release frees all pooled checkpoint handles and active state held by this manager.
func (m *AlignStateManager) Release() {
	m.mu.Lock()
	defer m.mu.Unlock()
	for idx, slab := range m.slabs {
		if slab != nil {
			_ = slab.Release()
		}
		delete(m.slabs, idx)
	}
	if m.pool != nil && m.activeHandle.IsValid() {
		_, _ = m.pool.Release(m.activeHandle)
		m.activeHandle = cachelayout.InvalidGDNStateHandle
	}
}

// RestoreAtTokens returns a deep copy of the recurrent layers checkpointed at tokenCount.
func (m *AlignStateManager) RestoreAtTokens(tokenCount int) ([]GDNLayerState, error) {
	if tokenCount <= 0 {
		return nil, fmt.Errorf("model: token count must be positive, got %d", tokenCount)
	}
	m.mu.RLock()
	defer m.mu.RUnlock()

	if tokenCount%m.blockSize != 0 {
		return nil, fmt.Errorf("model: token count %d is not aligned to block size %d", tokenCount, m.blockSize)
	}
	blockIdx := (tokenCount / m.blockSize) - 1
	slab, ok := m.slabs[blockIdx]
	if !ok {
		return nil, fmt.Errorf("model: checkpoint slab for block %d (tokens %d) not found", blockIdx, tokenCount)
	}
	return slab.ToSidecar(), nil
}

// TotalBytes returns the cumulative memory footprint in bytes across all stored checkpoint slabs.
func (m *AlignStateManager) TotalBytes() int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var total int64
	for _, slab := range m.slabs {
		total += slab.SizeBytes
	}
	return total
}

// Stats returns a summary of the state manager's checkpoints and memory.
func (m *AlignStateManager) Stats() AlignStateStats {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var totalBytes int64
	for _, slab := range m.slabs {
		totalBytes += slab.SizeBytes
	}
	return AlignStateStats{
		BlockSize:        m.blockSize,
		CheckpointsCount: len(m.slabs),
		TotalTokens:      m.tokenCount,
		TotalBytes:       totalBytes,
	}
}

// AlignRadixTree is a prefix tree for block-aligned token sequences with recurrent state checkpoints.
type AlignRadixTree struct {
	mu        sync.RWMutex
	blockSize int
	pool      *cachelayout.GDNStatePool
	root      *alignRadixNode
}

type alignRadixNode struct {
	tokens   []int
	slab     *RecurrentStateSlab
	children map[string]*alignRadixNode
}

// NewAlignRadixTree creates a new radix tree with the given block size.
func NewAlignRadixTree(blockSize int) *AlignRadixTree {
	if blockSize <= 0 {
		blockSize = 16
	}
	return &AlignRadixTree{
		blockSize: blockSize,
		pool:      cachelayout.NewGDNStatePool(),
		root: &alignRadixNode{
			children: make(map[string]*alignRadixNode),
		},
	}
}

func (r *AlignRadixTree) ensurePoolLocked() *cachelayout.GDNStatePool {
	if r.pool == nil {
		r.pool = cachelayout.NewGDNStatePool()
	}
	return r.pool
}

// Pool returns the indexed zero-copy GDNStatePool backing this radix tree.
func (r *AlignRadixTree) Pool() *cachelayout.GDNStatePool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.ensurePoolLocked()
}

// BlockSize returns the configured block size in tokens.
func (r *AlignRadixTree) BlockSize() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.blockSize
}

func encodeBlockKey(tokens []int) string {
	b := make([]byte, len(tokens)*8)
	for i, v := range tokens {
		u := uint64(v)
		b[i*8] = byte(u)
		b[i*8+1] = byte(u >> 8)
		b[i*8+2] = byte(u >> 16)
		b[i*8+3] = byte(u >> 24)
		b[i*8+4] = byte(u >> 32)
		b[i*8+5] = byte(u >> 40)
		b[i*8+6] = byte(u >> 48)
		b[i*8+7] = byte(u >> 56)
	}
	return string(b)
}

func (r *AlignRadixTree) retainSlabLocked(slab *RecurrentStateSlab) *RecurrentStateSlab {
	if slab == nil {
		return nil
	}
	if slab.pool != nil && slab.handle.IsValid() {
		return slab.Fork()
	}
	pool := r.ensurePoolLocked()
	h := pool.Alloc(layersToGDNViews(slab.Layers))
	var tokCopy []int
	if len(slab.TokenIDs) > 0 {
		tokCopy = append([]int(nil), slab.TokenIDs...)
	}
	pooled := newPooledRecurrentStateSlab(slab.BlockIndex, slab.TokenCount, tokCopy, pool, h)
	pooled.IsFrozen = slab.IsFrozen
	return pooled
}

// InsertSequence inserts a block-aligned token sequence and its corresponding recurrent slabs into the radix tree.
func (r *AlignRadixTree) InsertSequence(tokenIDs []int, slabs []*RecurrentStateSlab) error {
	if len(tokenIDs) == 0 {
		return errors.New("model: token sequence cannot be empty")
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	nBlocks := len(tokenIDs) / r.blockSize
	if nBlocks == 0 {
		return fmt.Errorf("model: token sequence length %d shorter than block size %d", len(tokenIDs), r.blockSize)
	}
	if len(slabs) < nBlocks {
		return fmt.Errorf("model: expected at least %d slabs for %d tokens (block size %d), got %d", nBlocks, len(tokenIDs), r.blockSize, len(slabs))
	}

	curr := r.root
	for b := 0; b < nBlocks; b++ {
		slab := slabs[b]
		if slab == nil {
			return fmt.Errorf("model: slab at index %d is nil", b)
		}
		toks := tokenIDs[b*r.blockSize : (b+1)*r.blockSize]
		key := encodeBlockKey(toks)

		child, ok := curr.children[key]
		if !ok {
			child = &alignRadixNode{
				tokens:   append([]int(nil), toks...),
				slab:     r.retainSlabLocked(slab),
				children: make(map[string]*alignRadixNode),
			}
			curr.children[key] = child
		} else {
			if child.slab != nil {
				_ = child.slab.Release()
			}
			child.slab = r.retainSlabLocked(slab)
		}
		curr = child
	}
	return nil
}

// MatchLongestPrefix finds the deepest matching prefix block and returns an O(1) zero-copy CoW-forked slab.
func (r *AlignRadixTree) MatchLongestPrefix(tokenIDs []int) (matchedBlocks int, matchedTokens int, slab *RecurrentStateSlab) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	nBlocks := len(tokenIDs) / r.blockSize
	if nBlocks == 0 {
		return 0, 0, nil
	}

	curr := r.root
	var lastSlab *RecurrentStateSlab
	matched := 0

	for b := 0; b < nBlocks; b++ {
		toks := tokenIDs[b*r.blockSize : (b+1)*r.blockSize]
		key := encodeBlockKey(toks)

		child, ok := curr.children[key]
		if !ok {
			break
		}
		matched++
		lastSlab = child.slab
		curr = child
	}

	return matched, matched * r.blockSize, lastSlab.Fork()
}

// Release frees all pooled slab handles stored in the radix tree.
func (r *AlignRadixTree) Release() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.root == nil {
		return
	}
	var releaseNode func(n *alignRadixNode)
	releaseNode = func(n *alignRadixNode) {
		if n.slab != nil {
			_ = n.slab.Release()
			n.slab = nil
		}
		for k, child := range n.children {
			releaseNode(child)
			delete(n.children, k)
		}
	}
	releaseNode(r.root)
}
