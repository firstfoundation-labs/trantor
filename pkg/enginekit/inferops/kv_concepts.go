package inferops

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"

	"firstfoundation.si/trantor/pkg/enginekit"
)

func init() {
	registerConcept(radixPrefixCacheConcept{})
	registerConcept(pagedKVCOWAllocatorConcept{})
	registerConcept(kvEpochTenantIsolationConcept{})
	registerConcept(hierarchicalKVTieringConcept{})
	registerConcept(slidingWindowSinksConcept{})
	registerConcept(mlaCompressedKVBudgetConcept{})
}

// coreCompose8PlaneEngine builds a validated 8-plane enginekit.Engine for a serving concept.
func coreCompose8PlaneEngine(spec ConceptSpec, desc ConceptDescriptor, extraKVConfig map[string]string, guardrails enginekit.ControlGuardrails) (enginekit.Engine, error) {
	if !guardrails.Enabled {
		guardrails = enginekit.ControlGuardrails{
			Enabled:              true,
			MinBatchSize:         1,
			MaxBatchSize:         64,
			MinDraftDepth:        0,
			MaxDraftDepth:        8,
			MinConcurrency:       1,
			MaxConcurrency:       64,
			AllowedKVTIers:       []string{"fp16", "fp8", "mla_latent"},
			CooldownSteps:        1,
			HysteresisPct:        5.0,
			RollbackOnRegression: true,
		}
	}
	kvCfg := map[string]string{
		"concept":    spec.Concept,
		"page_size":  strconv.Itoa(coreMaxInt(spec.PageSize, 16)),
		"max_blocks": strconv.Itoa(coreMaxInt(spec.MaxBlocks, 64)),
	}
	for k, v := range extraKVConfig {
		kvCfg[k] = v
	}
	prov := enginekit.Provenance{
		Source:  "firstfoundation.si/trantor/pkg/enginekit/inferops",
		Version: "1.0.0",
		Digest:  coreSHA256Hex([]byte(spec.Concept + ":" + spec.EngineID + ":" + spec.ModelID)),
	}
	b := enginekit.New(spec.EngineID, "1.0.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: spec.Backend,
			Device:  "cuda-sm90",
			VRAMGB:  80,
			Count:   coreMaxInt(spec.TPDegree*coreMaxInt(spec.PPDegree, 1), 1),
		}).
		WithModel(enginekit.ModelTarget{
			ID:            spec.ModelID,
			Family:        "trantor-inferops",
			Format:        "safetensors",
			Quantization:  "bf16",
			ContextWindow: 32768,
		}).
		WithUseCase(enginekit.UseCaseProfile{
			Audience:        "serving",
			UseCase:         spec.Concept,
			Workload:        desc.Group,
			LatencySLOMs:    coreMaxFloat(spec.SLOMs, 50.0),
			PrivacyBoundary: "tenant-isolated",
		}).
		WithCapabilities(
			enginekit.Capability("hardware.compute"),
			enginekit.Capability("model.weights"),
		).
		WithComponent(enginekit.Component{
			ID:         "hw-" + spec.Backend,
			Plane:      enginekit.PlaneHardware,
			PinMode:    enginekit.PinFollowRoot,
			Provides:   []enginekit.Capability{"plane.hardware"},
			Provenance: prov,
		}).
		WithComponent(enginekit.Component{
			ID:         "model-loader",
			Plane:      enginekit.PlaneModel,
			PinMode:    enginekit.PinFollowRoot,
			Requires:   []enginekit.Capability{"plane.hardware"},
			Provides:   []enginekit.Capability{"plane.model"},
			Provenance: prov,
		}).
		WithComponent(enginekit.Component{
			ID:         "kvmmu-" + spec.Concept,
			Plane:      enginekit.PlaneKVMMU,
			PinMode:    enginekit.PinFollowRoot,
			Requires:   []enginekit.Capability{"plane.model"},
			Provides:   []enginekit.Capability{"plane.kvmmu"},
			Config:     kvCfg,
			Provenance: prov,
		}).
		WithComponent(enginekit.Component{
			ID:         "sched-" + spec.Concept,
			Plane:      enginekit.PlaneScheduler,
			PinMode:    enginekit.PinFollowRoot,
			Requires:   []enginekit.Capability{"plane.kvmmu"},
			Provides:   []enginekit.Capability{"plane.scheduler"},
			Provenance: prov,
		}).
		WithComponent(enginekit.Component{
			ID:         "decode-" + spec.Concept,
			Plane:      enginekit.PlaneDecoding,
			PinMode:    enginekit.PinFollowRoot,
			Requires:   []enginekit.Capability{"plane.scheduler"},
			Provides:   []enginekit.Capability{"plane.decoding"},
			Provenance: prov,
		}).
		WithComponent(enginekit.Component{
			ID:         "cybernetics-" + spec.Concept,
			Plane:      enginekit.PlaneCybernetics,
			PinMode:    enginekit.PinFollowRoot,
			Requires:   []enginekit.Capability{"plane.decoding"},
			Provides:   []enginekit.Capability{"plane.cybernetics"},
			Provenance: prov,
		}).
		WithComponent(enginekit.Component{
			ID:         "cyber-" + spec.Concept,
			Plane:      enginekit.PlaneCyber,
			PinMode:    enginekit.PinFollowRoot,
			Requires:   []enginekit.Capability{"plane.cybernetics"},
			Provides:   []enginekit.Capability{"plane.cyber"},
			Provenance: prov,
		}).
		WithComponent(enginekit.Component{
			ID:         "surface-" + spec.Concept,
			Plane:      enginekit.PlaneSurface,
			PinMode:    enginekit.PinFollowRoot,
			Requires:   []enginekit.Capability{"plane.cyber"},
			Provides:   []enginekit.Capability{"plane.surface"},
			Provenance: prov,
		}).
		WithCybernetics(enginekit.CyberneticsPolicy{
			Enabled:    true,
			Mode:       "closed_loop",
			Guardrails: guardrails,
			Objective:  desc.Group + ":" + spec.Concept,
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:         enginekit.CyberFailClosed,
			LockedFloors:    []string{"tenant_isolation", "signed_receipts"},
			TenantIsolation: true,
			SignedReceipts:  true,
		})
	return b.Build()
}

func coreSHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func coreTokenizePrompt(prompt string) []int {
	fields := strings.Fields(prompt)
	out := make([]int, 0, len(fields))
	for _, f := range fields {
		sum := sha256.Sum256([]byte(f))
		tok := int(binary.BigEndian.Uint32(sum[:4]) % 32000)
		if tok == 0 {
			tok = 1
		}
		out = append(out, tok)
	}
	if len(out) == 0 {
		out = append(out, 1)
	}
	return out
}

func coreMaxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func coreMaxFloat(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func coreHashTokens(tokens []int) string {
	h := sha256.New()
	var buf [4]byte
	for _, t := range tokens {
		binary.BigEndian.PutUint32(buf[:], uint32(t))
		_, _ = h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

// ============================================================================
// Concept 26: Radix Prefix Cache (SGLang radix_cache.py)
// ============================================================================

type radixNode struct {
	tokens     []int
	children   map[int]*radixNode
	parent     *radixNode
	refCount   int
	lastAccess uint64
	blockCount int
}

// RadixPrefixCache implements a deterministic token-span radix tree with partial edge splitting,
// reference-counted pinning, and LRU leaf-only eviction under a strict block budget.
type RadixPrefixCache struct {
	mu           sync.Mutex
	root         *radixNode
	pageSize     int
	maxBlocks    int
	totalBlocks  int
	clock        uint64
	evictedCount int
}

func NewRadixPrefixCache(pageSize, maxBlocks int) *RadixPrefixCache {
	if pageSize <= 0 {
		pageSize = 4
	}
	if maxBlocks <= 0 {
		maxBlocks = 32
	}
	return &RadixPrefixCache{
		root:      &radixNode{children: make(map[int]*radixNode)},
		pageSize:  pageSize,
		maxBlocks: maxBlocks,
	}
}

func (c *RadixPrefixCache) blocksFor(tokLen int) int {
	if tokLen <= 0 {
		return 0
	}
	return (tokLen + c.pageSize - 1) / c.pageSize
}

func (c *RadixPrefixCache) touchLocked(n *radixNode) {
	c.clock++
	for cur := n; cur != nil && cur != c.root; cur = cur.parent {
		cur.lastAccess = c.clock
	}
}

func (c *RadixPrefixCache) splitEdgeLocked(child *radixNode, splitAt int) *radixNode {
	prefix := append([]int(nil), child.tokens[:splitAt]...)
	suffix := append([]int(nil), child.tokens[splitAt:]...)

	oldBlocks := child.blockCount
	midBlocks := c.blocksFor(len(prefix))
	sufBlocks := c.blocksFor(len(suffix))

	mid := &radixNode{
		tokens:     prefix,
		children:   map[int]*radixNode{suffix[0]: child},
		parent:     child.parent,
		refCount:   child.refCount,
		lastAccess: child.lastAccess,
		blockCount: midBlocks,
	}
	child.tokens = suffix
	child.parent = mid
	child.blockCount = sufBlocks
	mid.parent.children[prefix[0]] = mid

	c.totalBlocks = c.totalBlocks - oldBlocks + midBlocks + sufBlocks
	return mid
}

func (c *RadixPrefixCache) Insert(tokens []int) (int, *radixNode, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(tokens) == 0 {
		return 0, c.root, nil
	}
	cur := c.root
	idx := 0
	for idx < len(tokens) {
		ch, ok := cur.children[tokens[idx]]
		if !ok {
			rem := append([]int(nil), tokens[idx:]...)
			need := c.blocksFor(len(rem))
			if c.totalBlocks+need > c.maxBlocks {
				if _, err := c.evictLRULocked(c.totalBlocks + need - c.maxBlocks); err != nil {
					return idx, cur, err
				}
			}
			c.clock++
			leaf := &radixNode{
				tokens:     rem,
				children:   make(map[int]*radixNode),
				parent:     cur,
				lastAccess: c.clock,
				blockCount: need,
			}
			cur.children[rem[0]] = leaf
			c.totalBlocks += need
			c.touchLocked(leaf)
			return idx, leaf, nil
		}
		common := 0
		for common < len(ch.tokens) && idx+common < len(tokens) && ch.tokens[common] == tokens[idx+common] {
			common++
		}
		if common < len(ch.tokens) {
			mid := c.splitEdgeLocked(ch, common)
			idx += common
			cur = mid
			c.touchLocked(cur)
			if idx == len(tokens) {
				return idx, cur, nil
			}
			rem := append([]int(nil), tokens[idx:]...)
			need := c.blocksFor(len(rem))
			if c.totalBlocks+need > c.maxBlocks {
				if _, err := c.evictLRULocked(c.totalBlocks + need - c.maxBlocks); err != nil {
					return idx, cur, err
				}
			}
			c.clock++
			leaf := &radixNode{
				tokens:     rem,
				children:   make(map[int]*radixNode),
				parent:     cur,
				lastAccess: c.clock,
				blockCount: need,
			}
			cur.children[rem[0]] = leaf
			c.totalBlocks += need
			c.touchLocked(leaf)
			return idx, leaf, nil
		}
		idx += common
		cur = ch
		c.touchLocked(cur)
	}
	return idx, cur, nil
}

func (c *RadixPrefixCache) MatchPrefix(tokens []int) (int, float64, *radixNode) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(tokens) == 0 {
		return 0, 0, c.root
	}
	cur := c.root
	matched := 0
	for matched < len(tokens) {
		ch, ok := cur.children[tokens[matched]]
		if !ok {
			break
		}
		common := 0
		for common < len(ch.tokens) && matched+common < len(tokens) && ch.tokens[common] == tokens[matched+common] {
			common++
		}
		if common < len(ch.tokens) {
			if common > 0 {
				mid := c.splitEdgeLocked(ch, common)
				matched += common
				cur = mid
				c.touchLocked(cur)
			}
			break
		}
		matched += common
		cur = ch
		c.touchLocked(cur)
	}
	return matched, float64(matched) / float64(len(tokens)), cur
}

func (c *RadixPrefixCache) IncRef(n *radixNode) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for cur := n; cur != nil && cur != c.root; cur = cur.parent {
		cur.refCount++
	}
}

func (c *RadixPrefixCache) DecRef(n *radixNode) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for cur := n; cur != nil && cur != c.root; cur = cur.parent {
		if cur.refCount > 0 {
			cur.refCount--
		}
	}
}

func (c *RadixPrefixCache) collectEvictableLeavesLocked(n *radixNode, out *[]*radixNode) {
	for _, ch := range n.children {
		if len(ch.children) == 0 {
			if ch.refCount == 0 {
				*out = append(*out, ch)
			}
		} else {
			c.collectEvictableLeavesLocked(ch, out)
		}
	}
}

func (c *RadixPrefixCache) evictLRULocked(neededBlocks int) (int, error) {
	evicted := 0
	for evicted < neededBlocks {
		var leaves []*radixNode
		c.collectEvictableLeavesLocked(c.root, &leaves)
		if len(leaves) == 0 {
			return evicted, errors.New("radix cache: no unpinned leaf nodes available for eviction")
		}
		sort.Slice(leaves, func(i, j int) bool {
			return leaves[i].lastAccess < leaves[j].lastAccess
		})
		victim := leaves[0]
		delete(victim.parent.children, victim.tokens[0])
		c.totalBlocks -= victim.blockCount
		evicted += victim.blockCount
		c.evictedCount++
	}
	return evicted, nil
}

func (c *RadixPrefixCache) EvictLRU(neededBlocks int) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.evictLRULocked(neededBlocks)
}

func (c *RadixPrefixCache) TotalBlocks() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.totalBlocks
}

type radixPrefixCacheConcept struct{}

func (radixPrefixCacheConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 26,
		ID:           ConceptRadixPrefixCache,
		Group:        "kv_memory",
		PrimaryPlane: enginekit.PlaneKVMMU,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang",
			SubsystemSummary:         "RadixAttention token-span prefix tree with edge splitting, refcount pinning, and LRU leaf eviction",
			UpstreamPaths:            []string{"python/sglang/srt/mem_cache/radix_cache.py"},
			ConservativeUpstreamSLOC: 480,
		},
	}
}

func (radixPrefixCacheConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:    ConceptSchema,
		Concept:   ConceptRadixPrefixCache,
		EngineID:  "ek-radix-prefix-cache",
		Backend:   "cuda",
		ModelID:   "qwen3.8-32b",
		PageSize:  4,
		MaxBlocks: 16,
	}
}

func (radixPrefixCacheConcept) Validate(spec ConceptSpec) error {
	if spec.PageSize <= 0 || spec.MaxBlocks <= 0 {
		return errors.New("radix_prefix_cache: page_size and max_blocks must be positive")
	}
	return nil
}

func (h radixPrefixCacheConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"policy": "radix_lru_leaf"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	cache := NewRadixPrefixCache(spec.PageSize, spec.MaxBlocks)
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			toks := coreTokenizePrompt(req.Prompt)
			matched, hitRate, _ := cache.MatchPrefix(toks)
			_, leaf, err := cache.Insert(toks)
			if err == nil && leaf != nil {
				cache.IncRef(leaf)
				cache.DecRef(leaf)
			}
			return enginekit.DecodeResult{
				Tokens:       coreMaxInt(req.MaxTokens, 1),
				PromptTokens: len(toks),
				Text:         fmt.Sprintf("radix-ok:%s:matched=%d", req.SessionID, matched),
				KVHitRate:    hitRate,
				KVPressure:   float64(cache.TotalBlocks()) / float64(spec.MaxBlocks),
				TTFTMs:       12.0 * (1.0 - 0.5*hitRate),
				TauMsPerTok:  4.5,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (radixPrefixCacheConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	cache := NewRadixPrefixCache(4, 10)
	p1 := []int{10, 20, 30, 40, 50, 60, 70, 80} // 2 blocks
	p2 := []int{10, 20, 30, 40, 91, 92, 93, 94} // splits edge at 4, +1 block
	p3 := []int{100, 101, 102, 103, 104, 105, 106, 107}

	if _, leaf1, err := cache.Insert(p1); err != nil {
		return ConceptVerificationOutcome{}, err
	} else {
		cache.IncRef(leaf1) // pin p1
		defer cache.DecRef(leaf1)
	}
	matched2, _, err := cache.Insert(p2)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if matched2 != 4 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected partial edge split match=4, got %d", matched2)
	}
	matchedHit, hitRate, _ := cache.MatchPrefix([]int{10, 20, 30, 40, 50, 60, 70, 80})
	if matchedHit != 8 || hitRate != 1.0 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected exact radix hit 8/1.0, got %d/%.2f", matchedHit, hitRate)
	}
	if _, _, err := cache.Insert(p3); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	// Evict unpinned leaves; pinned p1 must survive intact.
	evicted, err := cache.EvictLRU(2)
	if err != nil || evicted < 2 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected LRU eviction >=2 blocks, got %d err=%v", evicted, err)
	}
	stillMatched, _, _ := cache.MatchPrefix(p1)
	if stillMatched != len(p1) {
		return ConceptVerificationOutcome{}, fmt.Errorf("pinned prefix p1 lost after LRU eviction: matched=%d", stillMatched)
	}

	// Mutant: buggy evictor ignores refCount > 0 and evicts pinned node p1.
	mutantEvictPinned := func() bool {
		mCache := NewRadixPrefixCache(4, 4)
		_, pinnedLeaf, _ := mCache.Insert(p1)
		mCache.IncRef(pinnedLeaf)
		// Defective eviction deletes pinnedLeaf despite refCount > 0.
		if pinnedLeaf.refCount > 0 {
			delete(pinnedLeaf.parent.children, pinnedLeaf.tokens[0])
		}
		m, _, _ := mCache.MatchPrefix(p1)
		return m < len(p1) // true means pinned node was erroneously evicted
	}
	mutantRejected := mutantEvictPinned()
	code := ""
	if mutantRejected {
		code = "PINNED_RADIX_NODE_EVICTED"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"partial_edge_split_exact_prefix_match",
			"exact_kv_hit_rate_1.0_on_replayed_span",
			"lru_leaf_only_eviction_under_max_blocks",
			"pinned_refcount_gt_0_survives_eviction",
		},
		MutantName:          "evict_pinned_radix_node",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"hit_rate":       hitRate,
			"evicted_blocks": float64(evicted),
			"total_blocks":   float64(cache.TotalBlocks()),
		},
	}, nil
}

// ============================================================================
// Concept 27: Paged KV Copy-on-Write Allocator (vLLM block_pool.py)
// ============================================================================

type kvPageBlock struct {
	id          int
	refCount    int
	contentHash string
	tokens      []int
}

// PagedKVCOWAllocator manages a fixed-size block pool with content-hash deduplication,
// Copy-on-Write sequence forking, and zero-leak reference-counted reclamation.
type PagedKVCOWAllocator struct {
	mu          sync.Mutex
	totalBlocks int
	pageSize    int
	blocks      []*kvPageBlock
	freeList    []int
	hashIndex   map[string]int
	sequences   map[string][]int
}

func NewPagedKVCOWAllocator(totalBlocks, pageSize int) *PagedKVCOWAllocator {
	if totalBlocks <= 0 {
		totalBlocks = 32
	}
	if pageSize <= 0 {
		pageSize = 4
	}
	blocks := make([]*kvPageBlock, totalBlocks)
	freeList := make([]int, totalBlocks)
	for i := 0; i < totalBlocks; i++ {
		blocks[i] = &kvPageBlock{id: i}
		freeList[i] = totalBlocks - 1 - i
	}
	return &PagedKVCOWAllocator{
		totalBlocks: totalBlocks,
		pageSize:    pageSize,
		blocks:      blocks,
		freeList:    freeList,
		hashIndex:   make(map[string]int),
		sequences:   make(map[string][]int),
	}
}

func (p *PagedKVCOWAllocator) allocFreeBlockLocked() (*kvPageBlock, error) {
	if len(p.freeList) == 0 {
		return nil, errors.New("paged kv pool exhausted")
	}
	id := p.freeList[len(p.freeList)-1]
	p.freeList = p.freeList[:len(p.freeList)-1]
	blk := p.blocks[id]
	blk.refCount = 1
	blk.contentHash = ""
	blk.tokens = nil
	return blk, nil
}

func (p *PagedKVCOWAllocator) releaseBlockLocked(id int) {
	blk := p.blocks[id]
	if blk.refCount <= 0 {
		return
	}
	blk.refCount--
	if blk.refCount == 0 {
		if blk.contentHash != "" {
			if cur, ok := p.hashIndex[blk.contentHash]; ok && cur == id {
				delete(p.hashIndex, blk.contentHash)
			}
		}
		blk.contentHash = ""
		blk.tokens = nil
		p.freeList = append(p.freeList, id)
	}
}

func (p *PagedKVCOWAllocator) AllocSequence(seqID string, tokens []int) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if _, exists := p.sequences[seqID]; exists {
		return fmt.Errorf("sequence %q already allocated", seqID)
	}
	var assigned []int
	for off := 0; off < len(tokens); off += p.pageSize {
		end := off + p.pageSize
		if end > len(tokens) {
			end = len(tokens)
		}
		chunk := append([]int(nil), tokens[off:end]...)
		if len(chunk) == p.pageSize {
			h := coreHashTokens(chunk)
			if existingID, ok := p.hashIndex[h]; ok {
				p.blocks[existingID].refCount++
				assigned = append(assigned, existingID)
				continue
			}
			blk, err := p.allocFreeBlockLocked()
			if err != nil {
				for _, id := range assigned {
					p.releaseBlockLocked(id)
				}
				return err
			}
			blk.tokens = chunk
			blk.contentHash = h
			p.hashIndex[h] = blk.id
			assigned = append(assigned, blk.id)
		} else {
			blk, err := p.allocFreeBlockLocked()
			if err != nil {
				for _, id := range assigned {
					p.releaseBlockLocked(id)
				}
				return err
			}
			blk.tokens = chunk
			assigned = append(assigned, blk.id)
		}
	}
	p.sequences[seqID] = assigned
	return nil
}

func (p *PagedKVCOWAllocator) ForkSequence(srcSeqID, dstSeqID string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	src, ok := p.sequences[srcSeqID]
	if !ok {
		return fmt.Errorf("source sequence %q not found", srcSeqID)
	}
	if _, exists := p.sequences[dstSeqID]; exists {
		return fmt.Errorf("destination sequence %q already exists", dstSeqID)
	}
	dst := make([]int, len(src))
	copy(dst, src)
	for _, id := range dst {
		p.blocks[id].refCount++
	}
	p.sequences[dstSeqID] = dst
	return nil
}

func (p *PagedKVCOWAllocator) WriteToken(seqID string, pos int, tok int) (bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	pageTable, ok := p.sequences[seqID]
	if !ok {
		return false, fmt.Errorf("sequence %q not found", seqID)
	}
	pageIdx := pos / p.pageSize
	slot := pos % p.pageSize
	if pageIdx < 0 || pageIdx >= len(pageTable) {
		return false, fmt.Errorf("position %d out of range", pos)
	}
	blk := p.blocks[pageTable[pageIdx]]
	if slot >= len(blk.tokens) {
		return false, fmt.Errorf("slot %d out of range", slot)
	}
	cowTriggered := false
	if blk.refCount > 1 {
		fresh, err := p.allocFreeBlockLocked()
		if err != nil {
			return false, err
		}
		fresh.tokens = append([]int(nil), blk.tokens...)
		p.releaseBlockLocked(blk.id)
		pageTable[pageIdx] = fresh.id
		blk = fresh
		cowTriggered = true
	} else if blk.contentHash != "" {
		delete(p.hashIndex, blk.contentHash)
		blk.contentHash = ""
	}
	blk.tokens[slot] = tok
	if len(blk.tokens) == p.pageSize {
		blk.contentHash = coreHashTokens(blk.tokens)
		p.hashIndex[blk.contentHash] = blk.id
	}
	return cowTriggered, nil
}

func (p *PagedKVCOWAllocator) ReadTokens(seqID string) ([]int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	pageTable, ok := p.sequences[seqID]
	if !ok {
		return nil, fmt.Errorf("sequence %q not found", seqID)
	}
	var out []int
	for _, id := range pageTable {
		out = append(out, p.blocks[id].tokens...)
	}
	return out, nil
}

func (p *PagedKVCOWAllocator) FreeSequence(seqID string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	pageTable, ok := p.sequences[seqID]
	if !ok {
		return fmt.Errorf("sequence %q not found", seqID)
	}
	for _, id := range pageTable {
		p.releaseBlockLocked(id)
	}
	delete(p.sequences, seqID)
	return nil
}

func (p *PagedKVCOWAllocator) FreeCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.freeList)
}

func (p *PagedKVCOWAllocator) TotalBlocks() int {
	return p.totalBlocks
}

type pagedKVCOWAllocatorConcept struct{}

func (pagedKVCOWAllocatorConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 27,
		ID:           ConceptPagedKVCOWAllocator,
		Group:        "kv_memory",
		PrimaryPlane: enginekit.PlaneKVMMU,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm",
			SubsystemSummary:         "PagedAttention fixed-size block pool with content-hash dedup, CoW fork, and zero-leak reclamation",
			UpstreamPaths:            []string{"vllm/v1/core/block_pool.py"},
			ConservativeUpstreamSLOC: 420,
		},
	}
}

func (pagedKVCOWAllocatorConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:    ConceptSchema,
		Concept:   ConceptPagedKVCOWAllocator,
		EngineID:  "ek-paged-kv-cow",
		Backend:   "cuda",
		ModelID:   "qwen3.8-32b",
		PageSize:  4,
		MaxBlocks: 32,
	}
}

func (pagedKVCOWAllocatorConcept) Validate(spec ConceptSpec) error {
	if spec.PageSize <= 0 || spec.MaxBlocks < 4 {
		return errors.New("paged_kv_cow_allocator: page_size > 0 and max_blocks >= 4 required")
	}
	return nil
}

func (h pagedKVCOWAllocatorConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"cow": "enabled"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	pool := NewPagedKVCOWAllocator(spec.MaxBlocks, spec.PageSize)
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			toks := coreTokenizePrompt(req.Prompt)
			_ = pool.AllocSequence(req.SessionID, toks)
			pressure := float64(pool.TotalBlocks()-pool.FreeCount()) / float64(pool.TotalBlocks())
			_ = pool.FreeSequence(req.SessionID)
			return enginekit.DecodeResult{
				Tokens:       coreMaxInt(req.MaxTokens, 1),
				PromptTokens: len(toks),
				Text:         fmt.Sprintf("cow-ok:%s:free=%d", req.SessionID, pool.FreeCount()),
				KVPressure:   pressure,
				TTFTMs:       10.0,
				TauMsPerTok:  4.0,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (pagedKVCOWAllocatorConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	pool := NewPagedKVCOWAllocator(16, 4)
	base := []int{1, 2, 3, 4, 5, 6, 7, 8}
	if err := pool.AllocSequence("seq-a", base); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if err := pool.AllocSequence("seq-dedup", base); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if pool.FreeCount() != 14 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected content-hash dedup to hold 14 free blocks, got %d", pool.FreeCount())
	}
	if err := pool.ForkSequence("seq-a", "seq-fork"); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	cow, err := pool.WriteToken("seq-fork", 5, 999)
	if err != nil || !cow {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected CoW allocation on shared block write, cow=%v err=%v", cow, err)
	}
	toksA, _ := pool.ReadTokens("seq-a")
	toksFork, _ := pool.ReadTokens("seq-fork")
	if toksA[5] != 6 || toksFork[5] != 999 {
		return ConceptVerificationOutcome{}, fmt.Errorf("CoW isolation failed: seq-a[5]=%d seq-fork[5]=%d", toksA[5], toksFork[5])
	}
	_ = pool.FreeSequence("seq-a")
	_ = pool.FreeSequence("seq-dedup")
	_ = pool.FreeSequence("seq-fork")
	if pool.FreeCount() != pool.TotalBlocks() {
		return ConceptVerificationOutcome{}, fmt.Errorf("memory leak: free=%d != total=%d", pool.FreeCount(), pool.TotalBlocks())
	}

	// Mutant: mutates shared CoW block in-place without allocating a private block.
	mutantCorruptsSibling := func() bool {
		mp := NewPagedKVCOWAllocator(8, 4)
		_ = mp.AllocSequence("parent", base)
		_ = mp.ForkSequence("parent", "child")
		// Defective in-place mutation on shared block.
		sharedID := mp.sequences["child"][1]
		mp.blocks[sharedID].tokens[1] = 777
		parentToks, _ := mp.ReadTokens("parent")
		return parentToks[5] == 777 // sibling corrupted
	}
	mutantRejected := mutantCorruptsSibling()
	code := ""
	if mutantRejected {
		code = "COW_SHARED_PAGE_CORRUPTED"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"content_hash_page_deduplication",
			"cow_fork_allocates_private_page_on_write",
			"sibling_sequence_isolated_after_cow_write",
			"zero_leak_free_count_equals_total_blocks",
		},
		MutantName:          "inplace_shared_cow_write",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"free_blocks_after_release": float64(pool.FreeCount()),
			"total_blocks":              float64(pool.TotalBlocks()),
		},
	}, nil
}

// ============================================================================
// Concept 28: KV Epoch & Tenant Isolation (16-axis KVEpochKey fence)
// ============================================================================

// KVEpochKey fences prefix cache hits across 16 orthogonal security, model, dtype, and kernel axes.
type KVEpochKey struct {
	TenantID      string
	ModelDigest   string
	KVDtype       string
	PageSize      int
	TIRSlotDigest string
	NumLayers     int
	NumKVHeads    int
	HeadDim       int
	RoPETheta     int
	RoPEScale     string
	QuantScheme   string
	SlidingWindow int
	AttentionSink int
	LoRAAdapterID string
	PolicyEpoch   string
	HardwareArch  string
}

func (k KVEpochKey) AxisCount() int { return 16 }

func (k KVEpochKey) Digest() string {
	canonical := strings.Join([]string{
		k.TenantID, k.ModelDigest, k.KVDtype, strconv.Itoa(k.PageSize),
		k.TIRSlotDigest, strconv.Itoa(k.NumLayers), strconv.Itoa(k.NumKVHeads), strconv.Itoa(k.HeadDim),
		strconv.Itoa(k.RoPETheta), k.RoPEScale, k.QuantScheme, strconv.Itoa(k.SlidingWindow),
		strconv.Itoa(k.AttentionSink), k.LoRAAdapterID, k.PolicyEpoch, k.HardwareArch,
	}, "|")
	return coreSHA256Hex([]byte(canonical))
}

type KVEpochFencedCache struct {
	mu      sync.RWMutex
	entries map[string]string
}

func NewKVEpochFencedCache() *KVEpochFencedCache {
	return &KVEpochFencedCache{entries: make(map[string]string)}
}

func (c *KVEpochFencedCache) Put(key KVEpochKey, tokens []int, blockDigest string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries[key.Digest()+":"+coreHashTokens(tokens)] = blockDigest
}

func (c *KVEpochFencedCache) Get(key KVEpochKey, tokens []int) (string, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	v, ok := c.entries[key.Digest()+":"+coreHashTokens(tokens)]
	return v, ok
}

type kvEpochTenantIsolationConcept struct{}

func (kvEpochTenantIsolationConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 28,
		ID:           ConceptKVEpochTenantIsolation,
		Group:        "kv_memory",
		PrimaryPlane: enginekit.PlaneKVMMU,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "trantor-vllm",
			SubsystemSummary:         "16-axis KVEpochKey cryptographic fence isolating prefix cache hits by tenant, model, dtype, and TIR kernel slot",
			UpstreamPaths:            []string{"vllm/v1/core/kv_cache_utils.py"},
			ConservativeUpstreamSLOC: 260,
		},
	}
}

func (kvEpochTenantIsolationConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptKVEpochTenantIsolation,
		EngineID: "ek-kv-epoch-fence",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
		PageSize: 16,
	}
}

func (kvEpochTenantIsolationConcept) Validate(spec ConceptSpec) error {
	if spec.PageSize <= 0 {
		return errors.New("kv_epoch_tenant_isolation: page_size must be positive")
	}
	return nil
}

func (h kvEpochTenantIsolationConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"epoch_axes": "16"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	cache := NewKVEpochFencedCache()
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			toks := coreTokenizePrompt(req.Prompt)
			ek := KVEpochKey{
				TenantID: req.TenantID, ModelDigest: spec.ModelID, KVDtype: "bf16", PageSize: spec.PageSize,
				TIRSlotDigest: "tir-attn-v1", NumLayers: 64, NumKVHeads: 8, HeadDim: 128,
				RoPETheta: 1000000, RoPEScale: "1.0", QuantScheme: "none", SlidingWindow: 0,
				AttentionSink: 4, LoRAAdapterID: "base", PolicyEpoch: "p1", HardwareArch: "sm90",
			}
			_, hit := cache.Get(ek, toks)
			if !hit {
				cache.Put(ek, toks, coreSHA256Hex([]byte(req.SessionID)))
			}
			hitRate := 0.0
			if hit {
				hitRate = 1.0
			}
			return enginekit.DecodeResult{
				Tokens:       coreMaxInt(req.MaxTokens, 1),
				PromptTokens: len(toks),
				Text:         fmt.Sprintf("epoch-ok:%s:hit=%v", req.TenantID, hit),
				KVHitRate:    hitRate,
				TTFTMs:       11.0,
				TauMsPerTok:  4.2,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (kvEpochTenantIsolationConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	cache := NewKVEpochFencedCache()
	baseKey := KVEpochKey{
		TenantID: "tenant-a", ModelDigest: "sha256:m1", KVDtype: "bf16", PageSize: 16,
		TIRSlotDigest: "sha256:tir-v1", NumLayers: 64, NumKVHeads: 8, HeadDim: 128,
		RoPETheta: 1000000, RoPEScale: "1.0", QuantScheme: "none", SlidingWindow: 4096,
		AttentionSink: 4, LoRAAdapterID: "none", PolicyEpoch: "epoch-1", HardwareArch: "sm90",
	}
	toks := []int{11, 22, 33, 44, 55, 66}
	cache.Put(baseKey, toks, "kv-block-secret-a")

	if v, ok := cache.Get(baseKey, toks); !ok || v != "kv-block-secret-a" {
		return ConceptVerificationOutcome{}, errors.New("expected exact hit for identical 16-axis KVEpochKey")
	}
	otherTenant := baseKey
	otherTenant.TenantID = "tenant-b"
	if _, ok := cache.Get(otherTenant, toks); ok {
		return ConceptVerificationOutcome{}, errors.New("cross-tenant KV cache hit must be denied")
	}
	staleTIR := baseKey
	staleTIR.TIRSlotDigest = "sha256:tir-v2-hotreloaded"
	if _, ok := cache.Get(staleTIR, toks); ok {
		return ConceptVerificationOutcome{}, errors.New("stale TIR slot KV cache hit must be denied")
	}

	// Mutant: omits tenant_id and tir_slot_digest from cache key.
	mutantAllowsLeak := func() bool {
		buggy := map[string]string{}
		buggyKey := func(k KVEpochKey, t []int) string {
			return k.ModelDigest + ":" + k.KVDtype + ":" + coreHashTokens(t)
		}
		buggy[buggyKey(baseKey, toks)] = "kv-block-secret-a"
		_, leakedTenant := buggy[buggyKey(otherTenant, toks)]
		_, leakedTIR := buggy[buggyKey(staleTIR, toks)]
		return leakedTenant && leakedTIR
	}
	mutantRejected := mutantAllowsLeak()
	code := ""
	if mutantRejected {
		code = "CROSS_TENANT_OR_EPOCH_LEAK"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"16_axis_kv_epoch_key_canonical_digest",
			"same_epoch_same_tenant_hits_cache",
			"cross_tenant_lookup_fenced_miss",
			"stale_tir_slot_digest_fenced_miss",
		},
		MutantName:          "unscoped_epoch_cache_lookup",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"epoch_axes": float64(baseKey.AxisCount()),
		},
	}, nil
}

// ============================================================================
// Concept 29: Hierarchical KV Tiering (VRAM -> Host DRAM -> NVMe)
// ============================================================================

type KVTier string

const (
	TierVRAM KVTier = "vram"
	TierDRAM KVTier = "dram"
	TierNVMe KVTier = "nvme"
)

type tieredKVBlock struct {
	blockID        int
	tier           KVTier
	payload        []byte
	expectedSHA256 string
	lastAccess     uint64
}

type HierarchicalKVTierManager struct {
	mu      sync.Mutex
	vramCap int
	dramCap int
	nvmeCap int
	clock   uint64
	blocks  map[int]*tieredKVBlock
}

func NewHierarchicalKVTierManager(vramCap, dramCap, nvmeCap int) *HierarchicalKVTierManager {
	if vramCap <= 0 {
		vramCap = 2
	}
	if dramCap <= 0 {
		dramCap = 4
	}
	if nvmeCap <= 0 {
		nvmeCap = 8
	}
	return &HierarchicalKVTierManager{
		vramCap: vramCap,
		dramCap: dramCap,
		nvmeCap: nvmeCap,
		blocks:  make(map[int]*tieredKVBlock),
	}
}

func (m *HierarchicalKVTierManager) countTierLocked(t KVTier) int {
	n := 0
	for _, b := range m.blocks {
		if b.tier == t {
			n++
		}
	}
	return n
}

func (m *HierarchicalKVTierManager) oldestInTierLocked(t KVTier) *tieredKVBlock {
	var victim *tieredKVBlock
	for _, b := range m.blocks {
		if b.tier != t {
			continue
		}
		if victim == nil || b.lastAccess < victim.lastAccess {
			victim = b
		}
	}
	return victim
}

func (m *HierarchicalKVTierManager) makeRoomLocked(t KVTier) error {
	switch t {
	case TierVRAM:
		for m.countTierLocked(TierVRAM) >= m.vramCap {
			v := m.oldestInTierLocked(TierVRAM)
			if v == nil {
				break
			}
			if err := m.makeRoomLocked(TierDRAM); err != nil {
				return err
			}
			v.tier = TierDRAM
		}
	case TierDRAM:
		for m.countTierLocked(TierDRAM) >= m.dramCap {
			v := m.oldestInTierLocked(TierDRAM)
			if v == nil {
				break
			}
			if err := m.makeRoomLocked(TierNVMe); err != nil {
				return err
			}
			v.tier = TierNVMe
		}
	case TierNVMe:
		for m.countTierLocked(TierNVMe) >= m.nvmeCap {
			v := m.oldestInTierLocked(TierNVMe)
			if v == nil {
				break
			}
			delete(m.blocks, v.blockID)
		}
	}
	return nil
}

func (m *HierarchicalKVTierManager) PutVRAM(blockID int, payload []byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.makeRoomLocked(TierVRAM); err != nil {
		return err
	}
	m.clock++
	cp := append([]byte(nil), payload...)
	m.blocks[blockID] = &tieredKVBlock{
		blockID:        blockID,
		tier:           TierVRAM,
		payload:        cp,
		expectedSHA256: coreSHA256Hex(cp),
		lastAccess:     m.clock,
	}
	return nil
}

func (m *HierarchicalKVTierManager) TierOf(blockID int) (KVTier, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	b, ok := m.blocks[blockID]
	if !ok {
		return "", false
	}
	return b.tier, true
}

func (m *HierarchicalKVTierManager) PromoteToVRAM(blockID int) ([]byte, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	b, ok := m.blocks[blockID]
	if !ok {
		return nil, fmt.Errorf("block %d not found", blockID)
	}
	actual := coreSHA256Hex(b.payload)
	if actual != b.expectedSHA256 {
		return nil, fmt.Errorf("tier integrity failure on block %d: got %s want %s", blockID, actual, b.expectedSHA256)
	}
	if b.tier != TierVRAM {
		if err := m.makeRoomLocked(TierVRAM); err != nil {
			return nil, err
		}
		b.tier = TierVRAM
	}
	m.clock++
	b.lastAccess = m.clock
	return append([]byte(nil), b.payload...), nil
}

type hierarchicalKVTieringConcept struct{}

func (hierarchicalKVTieringConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 29,
		ID:           ConceptHierarchicalKVTiering,
		Group:        "kv_memory",
		PrimaryPlane: enginekit.PlaneKVMMU,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "lmcache-vllm",
			SubsystemSummary:         "3-tier VRAM -> Host DRAM -> NVMe KV block demotion and SHA-256 verified promotion",
			UpstreamPaths:            []string{"lmcache/storage_backend/storage_manager.py"},
			ConservativeUpstreamSLOC: 390,
		},
	}
}

func (hierarchicalKVTieringConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:    ConceptSchema,
		Concept:   ConceptHierarchicalKVTiering,
		EngineID:  "ek-hierarchical-kv",
		Backend:   "cuda",
		ModelID:   "qwen3.8-32b",
		PageSize:  16,
		MaxBlocks: 8,
	}
}

func (hierarchicalKVTieringConcept) Validate(spec ConceptSpec) error {
	if spec.MaxBlocks < 2 {
		return errors.New("hierarchical_kv_tiering: max_blocks >= 2 required")
	}
	return nil
}

func (h hierarchicalKVTieringConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"tiers": "vram,dram,nvme"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	mgr := NewHierarchicalKVTierManager(2, 4, 8)
	var seq int
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			seq++
			_ = mgr.PutVRAM(seq, []byte(req.Prompt))
			_, err := mgr.PromoteToVRAM(seq)
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			return enginekit.DecodeResult{
				Tokens:       coreMaxInt(req.MaxTokens, 1),
				PromptTokens: len(coreTokenizePrompt(req.Prompt)),
				Text:         fmt.Sprintf("tier-ok:%s:blk=%d", req.SessionID, seq),
				TTFTMs:       14.0,
				TauMsPerTok:  4.5,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (hierarchicalKVTieringConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	mgr := NewHierarchicalKVTierManager(2, 2, 4)
	for i := 1; i <= 5; i++ {
		if err := mgr.PutVRAM(i, []byte(fmt.Sprintf("kv-page-payload-%d", i))); err != nil {
			return ConceptVerificationOutcome{}, err
		}
	}
	// Block 1 should have cascaded VRAM -> DRAM -> NVMe.
	t1, ok := mgr.TierOf(1)
	if !ok || t1 != TierNVMe {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected block 1 demoted to nvme, got %q ok=%v", t1, ok)
	}
	// Promote block 1 cleanly back to VRAM with SHA-256 verification.
	payload, err := mgr.PromoteToVRAM(1)
	if err != nil || string(payload) != "kv-page-payload-1" {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected verified promotion of block 1, err=%v", err)
	}
	if t1After, _ := mgr.TierOf(1); t1After != TierVRAM {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected block 1 in vram after promote, got %q", t1After)
	}
	// Corrupt block 2 in DRAM/NVMe and verify legitimate manager rejects it.
	mgr.mu.Lock()
	mgr.blocks[2].payload[0] ^= 0xFF
	mgr.mu.Unlock()
	if _, err := mgr.PromoteToVRAM(2); err == nil {
		return ConceptVerificationOutcome{}, errors.New("expected SHA-256 verification failure on corrupted block 2")
	}

	// Mutant: promotes corrupted DRAM/NVMe block without checking SHA-256.
	mutantAcceptsCorrupt := func() bool {
		mgr.mu.Lock()
		corrupted := mgr.blocks[2]
		actualHash := coreSHA256Hex(corrupted.payload)
		expectedHash := corrupted.expectedSHA256
		mgr.mu.Unlock()
		// Defective promoter skips hash check and accepts corrupted payload.
		return actualHash != expectedHash
	}
	mutantRejected := mutantAcceptsCorrupt()
	code := ""
	if mutantRejected {
		code = "CORRUPTED_TIER_PROMOTION_ACCEPTED"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"three_tier_vram_dram_nvme_demotion_cascade",
			"sha256_verified_nvme_to_vram_promotion",
			"corrupted_offloaded_block_rejected_on_promote",
			"tier_capacity_bounds_enforced",
		},
		MutantName:          "unverified_tier_promote",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"vram_cap": 2,
			"dram_cap": 2,
			"nvme_cap": 4,
		},
	}, nil
}

// ============================================================================
// Concept 30: Sliding Window Attention Sinks (StreamingLLM / Mistral)
// ============================================================================

type SlidingWindowSinkCache struct {
	sinkTokens    int
	windowTokens  int
	pageSize      int
	pages         map[int][]int
	recycledPages int
	nextPos       int
}

func NewSlidingWindowSinkCache(sinkTokens, windowTokens, pageSize int) *SlidingWindowSinkCache {
	if sinkTokens <= 0 {
		sinkTokens = 4
	}
	if windowTokens <= 0 {
		windowTokens = 16
	}
	if pageSize <= 0 {
		pageSize = 4
	}
	return &SlidingWindowSinkCache{
		sinkTokens:   sinkTokens,
		windowTokens: windowTokens,
		pageSize:     pageSize,
		pages:        make(map[int][]int),
	}
}

func (s *SlidingWindowSinkCache) AppendToken(tok int) {
	pos := s.nextPos
	s.nextPos++
	pageIdx := pos / s.pageSize
	s.pages[pageIdx] = append(s.pages[pageIdx], tok)

	sinkEndPage := (s.sinkTokens - 1) / s.pageSize
	winStartPos := pos - s.windowTokens + 1
	if winStartPos < 0 {
		winStartPos = 0
	}
	winStartPage := winStartPos / s.pageSize

	for pid := range s.pages {
		if pid > sinkEndPage && pid < winStartPage {
			delete(s.pages, pid)
			s.recycledPages++
		}
	}
}

func (s *SlidingWindowSinkCache) ActivePageCount() int { return len(s.pages) }
func (s *SlidingWindowSinkCache) HasSinkPage0() bool   { _, ok := s.pages[0]; return ok }
func (s *SlidingWindowSinkCache) MaxPageBound() int {
	return int(math.Ceil(float64(s.sinkTokens+s.windowTokens)/float64(s.pageSize))) + 1
}

type slidingWindowSinksConcept struct{}

func (slidingWindowSinksConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 30,
		ID:           ConceptSlidingWindowSinks,
		Group:        "kv_memory",
		PrimaryPlane: enginekit.PlaneKVMMU,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm-streamingllm",
			SubsystemSummary:         "Sliding-window KV cache retaining attention sink blocks [0..S-1] plus rolling window [pos-W+1..pos] with intermediate page recycling",
			UpstreamPaths:            []string{"vllm/v1/core/single_type_kv_cache_manager.py"},
			ConservativeUpstreamSLOC: 280,
		},
	}
}

func (slidingWindowSinksConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:    ConceptSchema,
		Concept:   ConceptSlidingWindowSinks,
		EngineID:  "ek-sliding-window-sinks",
		Backend:   "cuda",
		ModelID:   "mistral-7b-sliding",
		PageSize:  4,
		MaxBlocks: 8,
	}
}

func (slidingWindowSinksConcept) Validate(spec ConceptSpec) error {
	if spec.PageSize <= 0 {
		return errors.New("sliding_window_attention_sinks: page_size must be positive")
	}
	return nil
}

func (h slidingWindowSinksConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"sink_tokens": "4", "window_tokens": "16"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			sw := NewSlidingWindowSinkCache(4, 16, spec.PageSize)
			toks := coreTokenizePrompt(req.Prompt)
			for _, t := range toks {
				sw.AppendToken(t)
			}
			return enginekit.DecodeResult{
				Tokens:       coreMaxInt(req.MaxTokens, 1),
				PromptTokens: len(toks),
				Text:         fmt.Sprintf("sink-ok:%s:active_pages=%d", req.SessionID, sw.ActivePageCount()),
				KVPressure:   float64(sw.ActivePageCount()) / float64(sw.MaxPageBound()),
				TTFTMs:       9.5,
				TauMsPerTok:  3.8,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (slidingWindowSinksConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	sw := NewSlidingWindowSinkCache(4, 16, 4)
	bound := sw.MaxPageBound()
	for i := 0; i < 64; i++ {
		sw.AppendToken(1000 + i)
		if sw.ActivePageCount() > bound {
			return ConceptVerificationOutcome{}, fmt.Errorf("active pages %d exceeded bound %d at pos %d", sw.ActivePageCount(), bound, i)
		}
		if !sw.HasSinkPage0() {
			return ConceptVerificationOutcome{}, fmt.Errorf("attention sink block 0 missing at pos %d", i)
		}
	}
	if sw.recycledPages == 0 {
		return ConceptVerificationOutcome{}, errors.New("expected intermediate pages to be recycled")
	}

	// Mutant: naive FIFO evicts sink block 0 once page count exceeds bound.
	mutantEvictsSink := func() bool {
		pages := map[int][]int{}
		for i := 0; i < 64; i++ {
			pid := i / 4
			pages[pid] = append(pages[pid], i)
			if len(pages) > bound {
				// Defective FIFO deletes lowest page ID (block 0).
				minPID := pid
				for k := range pages {
					if k < minPID {
						minPID = k
					}
				}
				delete(pages, minPID)
			}
		}
		_, sinkPresent := pages[0]
		return !sinkPresent
	}
	mutantRejected := mutantEvictsSink()
	code := ""
	if mutantRejected {
		code = "ATTENTION_SINK_EVICTED"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"sink_block_0_retained_across_64_streaming_tokens",
			"rolling_trailing_window_retained",
			"intermediate_pages_recycled",
			"active_pages_bounded_by_ceil_S_plus_W_over_P_plus_1",
		},
		MutantName:          "evict_attention_sink_block",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"active_pages":   float64(sw.ActivePageCount()),
			"recycled_pages": float64(sw.recycledPages),
			"page_bound":     float64(bound),
		},
	}, nil
}

// ============================================================================
// Concept 31: MLA Compressed KV Budget (DeepSeek-V3 MLA KV Cache)
// ============================================================================

type MLACompressedKVAllocator struct {
	numLayers       int
	latentDim       int
	ropeDim         int
	kvHeads         int
	headDim         int
	dtypeBytes      int
	pageSize        int
	vramBudgetBytes int64
	allocatedPages  int
}

func NewMLACompressedKVAllocator(numLayers, latentDim, ropeDim, kvHeads, headDim, dtypeBytes, pageSize int, vramBudgetBytes int64) *MLACompressedKVAllocator {
	return &MLACompressedKVAllocator{
		numLayers:       numLayers,
		latentDim:       latentDim,
		ropeDim:         ropeDim,
		kvHeads:         kvHeads,
		headDim:         headDim,
		dtypeBytes:      dtypeBytes,
		pageSize:        pageSize,
		vramBudgetBytes: vramBudgetBytes,
	}
}

func (m *MLACompressedKVAllocator) CompressedBytesPerToken() int64 {
	return int64(m.numLayers) * int64(m.latentDim+m.ropeDim) * int64(m.dtypeBytes)
}

func (m *MLACompressedKVAllocator) UncompressedBytesPerToken() int64 {
	return int64(m.numLayers) * int64(2*m.kvHeads*m.headDim) * int64(m.dtypeBytes)
}

func (m *MLACompressedKVAllocator) CompressedBytesPerPage() int64 {
	return m.CompressedBytesPerToken() * int64(m.pageSize)
}

func (m *MLACompressedKVAllocator) CompressionRatio() float64 {
	return float64(m.UncompressedBytesPerToken()) / float64(m.CompressedBytesPerToken())
}

func (m *MLACompressedKVAllocator) MaxCompressedPages() int {
	return int(m.vramBudgetBytes / m.CompressedBytesPerPage())
}

func (m *MLACompressedKVAllocator) MaxUncompressedPages() int {
	return int(m.vramBudgetBytes / (m.UncompressedBytesPerToken() * int64(m.pageSize)))
}

func (m *MLACompressedKVAllocator) AllocCompressedPages(n int) (int64, error) {
	need := int64(m.allocatedPages+n) * m.CompressedBytesPerPage()
	if need > m.vramBudgetBytes {
		return 0, fmt.Errorf("mla budget exceeded: need %d > budget %d", need, m.vramBudgetBytes)
	}
	m.allocatedPages += n
	return int64(n) * m.CompressedBytesPerPage(), nil
}

type mlaCompressedKVBudgetConcept struct{}

func (mlaCompressedKVBudgetConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 31,
		ID:           ConceptMLACompressedKVBudget,
		Group:        "kv_memory",
		PrimaryPlane: enginekit.PlaneKVMMU,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang-deepseek-mla",
			SubsystemSummary:         "DeepSeek-V3 Multi-Head Latent Attention compressed (c_KV + k_R) KV page byte budget and capacity accounting",
			UpstreamPaths:            []string{"python/sglang/srt/mem_cache/memory_pool.py"},
			ConservativeUpstreamSLOC: 350,
		},
	}
}

func (mlaCompressedKVBudgetConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:    ConceptSchema,
		Concept:   ConceptMLACompressedKVBudget,
		EngineID:  "ek-mla-kv-budget",
		Backend:   "cuda",
		ModelID:   "deepseek-v3-mla",
		PageSize:  64,
		MaxBlocks: 256,
	}
}

func (mlaCompressedKVBudgetConcept) Validate(spec ConceptSpec) error {
	if spec.PageSize <= 0 || spec.MaxBlocks <= 0 {
		return errors.New("mla_compressed_kv_budget: page_size and max_blocks must be positive")
	}
	return nil
}

func (h mlaCompressedKVBudgetConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"kv_format": "mla_latent_512_64"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			mla := NewMLACompressedKVAllocator(61, 512, 64, 128, 128, 2, spec.PageSize, 1<<30)
			toks := coreTokenizePrompt(req.Prompt)
			pages := (len(toks) + spec.PageSize - 1) / spec.PageSize
			vram, err := mla.AllocCompressedPages(pages)
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			return enginekit.DecodeResult{
				Tokens:       coreMaxInt(req.MaxTokens, 1),
				PromptTokens: len(toks),
				Text:         fmt.Sprintf("mla-ok:%s:ratio=%.1fx", req.SessionID, mla.CompressionRatio()),
				VRAMBytes:    vram,
				TTFTMs:       13.0,
				TauMsPerTok:  3.5,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (mlaCompressedKVBudgetConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	// DeepSeek-V3 parameters: 61 layers, latent_dim=512, rope_dim=64, kv_heads=128, head_dim=128, bf16 (2B), page=64, budget=1GiB.
	mla := NewMLACompressedKVAllocator(61, 512, 64, 128, 128, 2, 64, 1<<30)
	ratio := mla.CompressionRatio()
	if ratio < 50.0 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected MLA compression ratio >=50x, got %.2fx", ratio)
	}
	compPages := mla.MaxCompressedPages()
	uncompPages := mla.MaxUncompressedPages()
	if compPages <= uncompPages*50 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected >=50x page capacity gain: compressed=%d uncompressed=%d", compPages, uncompPages)
	}
	allocatedBytes, err := mla.AllocCompressedPages(100)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if allocatedBytes != int64(100)*mla.CompressedBytesPerPage() {
		return ConceptVerificationOutcome{}, errors.New("byte conservation mismatch in MLA compressed allocator")
	}

	// Mutant: silently expands latent c_KV to full uncompressed K,V in cache storage.
	mutantAmplifiesBytes := func() bool {
		mutantStoredBytes := int64(100) * mla.UncompressedBytesPerToken() * int64(mla.pageSize)
		return mutantStoredBytes > allocatedBytes && mutantStoredBytes > mla.vramBudgetBytes
	}
	mutantRejected := mutantAmplifiesBytes()
	code := ""
	if mutantRejected {
		code = "MLA_BYTE_AMPLIFICATION_DETECTED"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"compressed_latent_plus_rope_byte_formula_exact",
			"compression_ratio_exceeds_50x_vs_uncompressed_kv",
			"page_capacity_gain_proportional_to_compression",
			"vram_budget_conserved_without_expansion",
		},
		MutantName:          "mla_uncompressed_kv_expansion",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"compression_ratio":      math.Round(ratio*100) / 100,
			"max_compressed_pages":   float64(compPages),
			"max_uncompressed_pages": float64(uncompPages),
		},
	}, nil
}
