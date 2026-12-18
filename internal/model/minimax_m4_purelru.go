// PureLRU implements an exact batch LRU cache for MiniMax-M4 MFlashKV block management.
// Adapted from MiniMax-AI/MFlashKV@839b4521682330b5d88a4cdbbef593831fce250f (MIT License):
// include/mflashkv/lru/cuda.hpp:11-36, lru/cuda/lru.cuh:81-594, lru/cuda/lru.cu:54-147, and PR #32.
package model

import "sync"

const (
	PureLRUBlockSize        = 256
	PureLRUShortCutoff      = 1024
	PureLRUMaxSafeBatchKeys = 32768
)

// PureLRUKernelPolicy describes the warp-reduction and batch-cap policy for an SM architecture.
type PureLRUKernelPolicy struct {
	SM               int
	UseReduxSyncAdd  bool
	ReduceOp         string
	MaxSafeBatchKeys int
}

// PureLRUArchPolicy returns whether SM80+ redux.sync.add or pre-Hopper SM75 __shfl_xor_sync
// warp-shuffle fallback applies, along with the PR #32 churn-deadlock batch cap.
func PureLRUArchPolicy(sm int) PureLRUKernelPolicy {
	if sm >= 80 {
		return PureLRUKernelPolicy{
			SM:               sm,
			UseReduxSyncAdd:  true,
			ReduceOp:         "redux.sync.add",
			MaxSafeBatchKeys: PureLRUMaxSafeBatchKeys,
		}
	}
	return PureLRUKernelPolicy{
		SM:               sm,
		UseReduxSyncAdd:  false,
		ReduceOp:         "__shfl_xor_sync",
		MaxSafeBatchKeys: PureLRUMaxSafeBatchKeys,
	}
}

// PureLRUStats reports hit, miss, eviction, batching, and generation counters for PureLRUCache.
type PureLRUStats struct {
	Hits        uint64
	Misses      uint64
	Evictions   uint64
	Batches     uint64
	SubBatches  uint64
	Invalidates uint64
	Used        int
	Capacity    int
	Generation  uint64
}

type pureLRUSlotEntry struct {
	slot int
	gen  uint64
}

// PureLRUCache provides exact batch LRU slot assignment with O(1) generation-counter
// invalidation, automatic batch key deduplication, and >32768-key sub-batch chunking.
type PureLRUCache struct {
	mu        sync.Mutex
	capacity  int
	gen       uint64
	used      int
	nextFree  int
	head      int
	tail      int
	prev      []int
	next      []int
	slotKey   []int
	slotGen   []uint64
	keyToSlot map[int]pureLRUSlotEntry
	stats     PureLRUStats
}

// NewPureLRUCache creates an exact LRU cache with the given slot capacity.
func NewPureLRUCache(capacity int) *PureLRUCache {
	if capacity < 1 {
		capacity = 1
	}
	prev := make([]int, capacity)
	next := make([]int, capacity)
	for i := 0; i < capacity; i++ {
		prev[i] = -1
		next[i] = -1
	}
	return &PureLRUCache{
		capacity:  capacity,
		gen:       1,
		head:      -1,
		tail:      -1,
		prev:      prev,
		next:      next,
		slotKey:   make([]int, capacity),
		slotGen:   make([]uint64, capacity),
		keyToSlot: make(map[int]pureLRUSlotEntry, capacity),
		stats: PureLRUStats{
			Capacity:   capacity,
			Generation: 1,
		},
	}
}

// Capacity returns the configured slot capacity.
func (c *PureLRUCache) Capacity() int {
	if c == nil {
		return 0
	}
	return c.capacity
}

// InvalidateAll invalidates all cached history in O(1) by advancing the generation counter.
func (c *PureLRUCache) InvalidateAll() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.gen++
	c.used = 0
	c.nextFree = 0
	c.head = -1
	c.tail = -1
	c.stats.Invalidates++
	c.stats.Used = 0
	c.stats.Generation = c.gen
}

// Stats returns a snapshot of PureLRUCache counters.
func (c *PureLRUCache) Stats() PureLRUStats {
	if c == nil {
		return PureLRUStats{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.stats
	st.Used = c.used
	st.Capacity = c.capacity
	st.Generation = c.gen
	return st
}

// AccessBatch deduplicates keys, chunks batches exceeding PureLRUMaxSafeBatchKeys (32768),
// and returns per-input LRU slot assignments, first-miss mask, and evicted keys in LRU order.
func (c *PureLRUCache) AccessBatch(keys []int) (slots []int, missMask []bool, evictedKeys []int) {
	if c == nil || len(keys) == 0 {
		return nil, nil, nil
	}

	// Deduplicate input keys while preserving first-occurrence order (PR #32 contract).
	uniqueKeys := make([]int, 0, len(keys))
	uniqueIdxByKey := make(map[int]int, len(keys))
	inputToUnique := make([]int, len(keys))
	isFirstOccurrence := make([]bool, len(keys))
	for i, k := range keys {
		if u, ok := uniqueIdxByKey[k]; ok {
			inputToUnique[i] = u
			continue
		}
		u := len(uniqueKeys)
		uniqueIdxByKey[k] = u
		uniqueKeys = append(uniqueKeys, k)
		inputToUnique[i] = u
		isFirstOccurrence[i] = true
	}

	uniqueSlots := make([]int, len(uniqueKeys))
	uniqueMiss := make([]bool, len(uniqueKeys))

	c.mu.Lock()
	c.stats.Batches++
	for start := 0; start < len(uniqueKeys); start += PureLRUMaxSafeBatchKeys {
		end := start + PureLRUMaxSafeBatchKeys
		if end > len(uniqueKeys) {
			end = len(uniqueKeys)
		}
		c.stats.SubBatches++
		for u := start; u < end; u++ {
			k := uniqueKeys[u]
			if entry, ok := c.keyToSlot[k]; ok && entry.gen == c.gen {
				c.moveToFront(entry.slot)
				c.stats.Hits++
				uniqueSlots[u] = entry.slot
				uniqueMiss[u] = false
				continue
			}

			c.stats.Misses++
			uniqueMiss[u] = true
			var slot int
			if c.nextFree < c.capacity {
				slot = c.nextFree
				c.nextFree++
				c.used++
				c.pushFront(slot)
			} else {
				slot = c.tail
				oldKey := c.slotKey[slot]
				if oldEntry, ok := c.keyToSlot[oldKey]; ok && oldEntry.gen == c.gen && oldEntry.slot == slot {
					delete(c.keyToSlot, oldKey)
				}
				evictedKeys = append(evictedKeys, oldKey)
				c.stats.Evictions++
				c.moveToFront(slot)
			}
			c.slotKey[slot] = k
			c.slotGen[slot] = c.gen
			c.keyToSlot[k] = pureLRUSlotEntry{slot: slot, gen: c.gen}
			uniqueSlots[u] = slot
		}
	}
	c.stats.Used = c.used
	c.stats.Generation = c.gen
	c.mu.Unlock()

	slots = make([]int, len(keys))
	missMask = make([]bool, len(keys))
	for i := range keys {
		u := inputToUnique[i]
		slots[i] = uniqueSlots[u]
		if isFirstOccurrence[i] {
			missMask[i] = uniqueMiss[u]
		}
	}
	return slots, missMask, evictedKeys
}

func (c *PureLRUCache) pushFront(slot int) {
	c.prev[slot] = -1
	c.next[slot] = c.head
	if c.head != -1 {
		c.prev[c.head] = slot
	}
	c.head = slot
	if c.tail == -1 {
		c.tail = slot
	}
}

func (c *PureLRUCache) moveToFront(slot int) {
	if c.head == slot {
		return
	}
	p := c.prev[slot]
	n := c.next[slot]
	if p != -1 {
		c.next[p] = n
	}
	if n != -1 {
		c.prev[n] = p
	}
	if c.tail == slot {
		c.tail = p
	}
	c.prev[slot] = -1
	c.next[slot] = c.head
	if c.head != -1 {
		c.prev[c.head] = slot
	}
	c.head = slot
	if c.tail == -1 {
		c.tail = slot
	}
}
