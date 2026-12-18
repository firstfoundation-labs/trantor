package model

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	Qwen4ColdPrefillBenchmarkKind = "cold_prefill"
	Qwen4WarmPrefillBenchmarkKind = "WARM_PREFIX_REUSE"
	Qwen4DefaultPrefixTTL         = 10 * time.Minute
)

var (
	ErrQwen4PrefixHashMismatch = errors.New("qwen4moe prefix: merkle prefix hash mismatch")
	ErrQwen4PrefixExpired      = errors.New("qwen4moe prefix: snapshot expired")
)

type Qwen4PrefixDescriptor struct {
	SessionID          string
	CreatedAt          time.Time
	ExpiresAt          time.Time
	TTL                time.Duration
	CommittedTokens    int
	TokenSequence      []int32
	AttentionGeometry  string
	AttentionHeadCount int
	DeltaNetLayers     int
	DeltaNetValueHeads int
	DeltaNetKeyHeadDim int
	DeltaNetValHeadDim int
	DeltaNetConvKernel int
	DeltaNetStateBytes int64
	RoPEPositionIndex  int64
	RoPEBaseFrequency  float64
	MRoPE3D            [3]int64
	PositionDelta      int64
	PrefixHash         [32]byte
	PrefixHashHex      string
}

func (d *Qwen4PrefixDescriptor) IsExpired(now time.Time) bool {
	if d == nil || d.ExpiresAt.IsZero() {
		return false
	}
	return !now.Before(d.ExpiresAt)
}

func (d *Qwen4PrefixDescriptor) SetExpiresAt(t time.Time) {
	if d != nil {
		d.ExpiresAt = t
	}
}

type Qwen4PrefixCheckpointBridge interface {
	OnCapturePrefix(desc *Qwen4PrefixDescriptor) error
	OnRestorePrefix(desc *Qwen4PrefixDescriptor) error
	OnEvictPrefix(sessionID string)
}

type qwen4PrefixTrieNode struct {
	children map[int]*qwen4PrefixTrieNode
	id       string
}

type qwen4PrefixTrie struct {
	root *qwen4PrefixTrieNode
}

func newQwen4PrefixTrie() *qwen4PrefixTrie {
	return &qwen4PrefixTrie{root: &qwen4PrefixTrieNode{}}
}

func (t *qwen4PrefixTrie) insert(tokens []int, id string) {
	cur := t.root
	for _, tok := range tokens {
		if cur.children == nil {
			cur.children = make(map[int]*qwen4PrefixTrieNode)
		}
		nxt, ok := cur.children[tok]
		if !ok {
			nxt = &qwen4PrefixTrieNode{}
			cur.children[tok] = nxt
		}
		cur = nxt
	}
	cur.id = id
}

func (t *qwen4PrefixTrie) exactMatch(tokens []int) string {
	cur := t.root
	for _, tok := range tokens {
		if cur.children == nil {
			return ""
		}
		nxt, ok := cur.children[tok]
		if !ok {
			return ""
		}
		cur = nxt
	}
	return cur.id
}

func (t *qwen4PrefixTrie) longestPrefix(tokens []int) (string, int) {
	cur := t.root
	bestID := ""
	bestLen := 0
	for i, tok := range tokens {
		if cur.children == nil {
			break
		}
		nxt, ok := cur.children[tok]
		if !ok {
			break
		}
		cur = nxt
		if cur.id != "" {
			bestID = cur.id
			bestLen = i + 1
		}
	}
	return bestID, bestLen
}

func (t *qwen4PrefixTrie) longestCommonPath(tokens []int) int {
	cur := t.root
	depth := 0
	for _, tok := range tokens {
		if cur.children == nil {
			break
		}
		nxt, ok := cur.children[tok]
		if !ok {
			break
		}
		cur = nxt
		depth++
	}
	return depth
}

func (t *qwen4PrefixTrie) delete(tokens []int) {
	path := make([]*qwen4PrefixTrieNode, 0, len(tokens)+1)
	cur := t.root
	path = append(path, cur)
	for _, tok := range tokens {
		if cur.children == nil {
			return
		}
		nxt, ok := cur.children[tok]
		if !ok {
			return
		}
		cur = nxt
		path = append(path, cur)
	}
	cur.id = ""
	for i := len(tokens) - 1; i >= 0; i-- {
		child := path[i+1]
		if child.id == "" && len(child.children) == 0 {
			delete(path[i].children, tokens[i])
		} else {
			break
		}
	}
}

func ComputeQwen4PrefixMerkleRoot(tokens []int32) [32]byte {
	h := sha256.New()
	h.Write([]byte("TOKENS:"))
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(tokens)))
	h.Write(lenBuf[:])
	for _, tok := range tokens {
		var tokBuf [4]byte
		binary.LittleEndian.PutUint32(tokBuf[:], uint32(tok))
		h.Write(tokBuf[:])
	}
	var root [32]byte
	copy(root[:], h.Sum(nil))
	return root
}

type Qwen4PrefixLayerState struct {
	Kind       string
	GDNRingLen int
	GDNConv    compute.Tensor
	GDNRec     compute.Tensor
	QSACurPos  int
	QSAK       compute.Tensor
	QSAV       compute.Tensor
	HasIndexer bool
	IdxRawK    compute.Tensor
	IdxPoolK   compute.Tensor
	IdxPoolLen int
}

type Qwen4PrefixSnapshot struct {
	ID            string
	BenchmarkKind string
	Tokens        []int
	PrefixLen     int
	Cursor        MRoPECursor
	HasPLE        bool
	PLERingLen    int
	PLERing       compute.Tensor
	PLEContext    []int64
	LastStreams   compute.Tensor
	Layers        []Qwen4PrefixLayerState
	LastLogits    []float32
	Descriptor    *Qwen4PrefixDescriptor
	ByteSize      int64
	CreatedAt     time.Time
}

type Qwen4WarmPrefillReceipt struct {
	BenchmarkKind         string
	ColdBenchmarkKind     string
	WarmHit               bool
	TotalTokens           int
	CacheablePrefixTokens int
	MatchedPrefixTokens   int
	SuffixTokens          int
	SnapshotBytes         int64
	PrefixHashHex         string
	ColdPrefillMS         float64
	WarmPrefillMS         float64
	GreedySHA256Match     bool
	LogitMaxAbsDiff       float64
}

type Qwen4PrefixCache struct {
	mu         sync.RWMutex
	be         compute.Backend
	trie       *qwen4PrefixTrie
	bridge     Qwen4PrefixCheckpointBridge
	snapshots  map[string]*Qwen4PrefixSnapshot
	order      []string
	maxEntries int
	maxBytes   int64
	totalBytes int64
	seq        uint64
}

func NewQwen4PrefixCache(be compute.Backend, maxEntries int, maxBytes int64) *Qwen4PrefixCache {
	if maxEntries <= 0 {
		maxEntries = 16
	}
	if maxBytes <= 0 {
		maxBytes = 2 << 30
	}
	return &Qwen4PrefixCache{
		be:         be,
		trie:       newQwen4PrefixTrie(),
		snapshots:  make(map[string]*Qwen4PrefixSnapshot),
		maxEntries: maxEntries,
		maxBytes:   maxBytes,
	}
}

func (c *Qwen4PrefixCache) AttachBridge(bridge Qwen4PrefixCheckpointBridge) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.bridge = bridge
}

func (c *Qwen4PrefixCache) LookupLongest(tokens []int) (*Qwen4PrefixSnapshot, int) {
	if c == nil || len(tokens) == 0 {
		return nil, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	id, matched := c.trie.longestPrefix(tokens)
	if id == "" || matched <= 0 {
		return nil, 0
	}
	snap, ok := c.snapshots[id]
	if !ok || snap == nil {
		return nil, 0
	}
	c.touchOrderLocked(id)
	return snap, matched
}

func (c *Qwen4PrefixCache) LongestCommonPrefixLen(tokens []int) int {
	if c == nil || len(tokens) == 0 {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.trie.longestCommonPath(tokens)
}

func (c *Qwen4PrefixCache) canFit(snapBytes int64) bool {
	if c == nil || snapBytes <= 0 {
		return false
	}
	c.mu.RLock()
	maxB := c.maxBytes
	c.mu.RUnlock()
	return snapBytes <= maxB
}

func (c *Qwen4PrefixCache) touchOrderLocked(id string) {
	if len(c.order) <= 1 || c.order[len(c.order)-1] == id {
		return
	}
	for i, cur := range c.order {
		if cur == id {
			c.order = append(c.order[:i], c.order[i+1:]...)
			c.order = append(c.order, id)
			return
		}
	}
}

func (c *Qwen4PrefixCache) Insert(snap *Qwen4PrefixSnapshot) {
	if c == nil || snap == nil || len(snap.Tokens) == 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	if snap.ByteSize > c.maxBytes {
		c.freeSnapshotLocked(snap)
		return
	}

	if existingID := c.trie.exactMatch(snap.Tokens); existingID != "" {
		if old, ok := c.snapshots[existingID]; ok {
			c.totalBytes -= old.ByteSize
			c.freeSnapshotLocked(old)
			delete(c.snapshots, existingID)
			if c.bridge != nil {
				c.bridge.OnEvictPrefix(existingID)
			}
		}
		c.removeOrderLocked(existingID)
		c.trie.delete(snap.Tokens)
	}

	for len(c.order) >= c.maxEntries || (c.totalBytes+snap.ByteSize > c.maxBytes && len(c.order) > 0) {
		evictID := c.order[0]
		c.order = c.order[1:]
		if old, ok := c.snapshots[evictID]; ok {
			c.totalBytes -= old.ByteSize
			c.trie.delete(old.Tokens)
			c.freeSnapshotLocked(old)
			delete(c.snapshots, evictID)
			if c.bridge != nil {
				c.bridge.OnEvictPrefix(evictID)
			}
		}
	}

	c.seq++
	if snap.ID == "" {
		snap.ID = fmt.Sprintf("qwen4-pfx-%d", c.seq)
	}
	if snap.BenchmarkKind == "" {
		snap.BenchmarkKind = Qwen4WarmPrefillBenchmarkKind
	}
	if snap.Descriptor != nil && snap.Descriptor.SessionID == "" {
		snap.Descriptor.SessionID = snap.ID
	}
	tokCopy := append([]int(nil), snap.Tokens...)
	snap.Tokens = tokCopy
	c.trie.insert(tokCopy, snap.ID)
	c.snapshots[snap.ID] = snap
	c.order = append(c.order, snap.ID)
	c.totalBytes += snap.ByteSize
	if c.bridge != nil && snap.Descriptor != nil {
		_ = c.bridge.OnCapturePrefix(snap.Descriptor)
	}
}

func (c *Qwen4PrefixCache) removeOrderLocked(id string) {
	for i, cur := range c.order {
		if cur == id {
			c.order = append(c.order[:i], c.order[i+1:]...)
			return
		}
	}
}

func (c *Qwen4PrefixCache) Size() int {
	if c == nil {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.snapshots)
}

func (c *Qwen4PrefixCache) TotalBytes() int64 {
	if c == nil {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.totalBytes
}

func (c *Qwen4PrefixCache) Close() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for id, snap := range c.snapshots {
		c.freeSnapshotLocked(snap)
		if c.bridge != nil {
			c.bridge.OnEvictPrefix(id)
		}
	}
	c.snapshots = make(map[string]*Qwen4PrefixSnapshot)
	c.order = nil
	c.totalBytes = 0
}

func (c *Qwen4PrefixCache) freeSnapshotLocked(snap *Qwen4PrefixSnapshot) {
	if c.be == nil || snap == nil {
		return
	}
	if snap.PLERing.Buf() != nil {
		c.be.Free(snap.PLERing)
	}
	if snap.LastStreams.Buf() != nil {
		c.be.Free(snap.LastStreams)
	}
	for _, ls := range snap.Layers {
		if ls.GDNConv.Buf() != nil {
			c.be.Free(ls.GDNConv)
		}
		if ls.GDNRec.Buf() != nil {
			c.be.Free(ls.GDNRec)
		}
		if ls.QSAK.Buf() != nil {
			c.be.Free(ls.QSAK)
		}
		if ls.QSAV.Buf() != nil {
			c.be.Free(ls.QSAV)
		}
		if ls.IdxRawK.Buf() != nil {
			c.be.Free(ls.IdxRawK)
		}
		if ls.IdxPoolK.Buf() != nil {
			c.be.Free(ls.IdxPoolK)
		}
	}
}

func (g *qwen4MoeGPUSession) allocSnapF32(count int, label string) compute.Tensor {
	if count <= 0 {
		return compute.Tensor{}
	}
	return uploadHostF32Class(g.be, []int{count}, make([]float32, count), compute.MemoryKVCache, label)
}

func qwen4TokensToInt32(tokens []int) []int32 {
	out := make([]int32, len(tokens))
	for i, t := range tokens {
		out[i] = int32(t)
	}
	return out
}

func (g *qwen4MoeGPUSession) buildPrefixDescriptor(snapID string, tokens []int, now time.Time) *Qwen4PrefixDescriptor {
	toks32 := qwen4TokensToInt32(tokens)
	gdnLayers, gdnVHeads, gdnKDim, gdnVDim, gdnConvK := 0, 0, 0, 0, 0
	qsaHeads := 0
	ropeTheta := 1000000.0
	if g.params != nil {
		for _, lp := range g.params.Layers {
			if lp.Kind == "linear_attention" && lp.GDN != nil {
				gdnLayers++
				if lp.GDN.NumVHeads > gdnVHeads {
					gdnVHeads = lp.GDN.NumVHeads
				}
				if lp.GDN.KHeadDim > gdnKDim {
					gdnKDim = lp.GDN.KHeadDim
				}
				if lp.GDN.VHeadDim > gdnVDim {
					gdnVDim = lp.GDN.VHeadDim
				}
				if lp.GDN.ConvKernel > gdnConvK {
					gdnConvK = lp.GDN.ConvKernel
				}
			} else if lp.QSA != nil {
				if lp.QSA.NumHeads > qsaHeads {
					qsaHeads = lp.QSA.NumHeads
				}
				if lp.QSA.MRoPE.RopeTheta > 0 {
					ropeTheta = lp.QSA.MRoPE.RopeTheta
				}
			}
		}
	}
	var deltaBytes int64
	if gdnLayers > 0 {
		deltaBytes = int64(gdnLayers) * int64(gdnVHeads*gdnKDim*gdnVDim*4+gdnVHeads*gdnConvK*gdnVDim*4)
	}
	var mrope3D [3]int64
	var posDelta int64
	if g.cursor != nil {
		mrope3D = [3]int64{int64(g.cursor.Current.Temporal), int64(g.cursor.Current.Height), int64(g.cursor.Current.Width)}
		posDelta = int64(g.cursor.DeltaT)
	}
	merkleRoot := ComputeQwen4PrefixMerkleRoot(toks32)
	return &Qwen4PrefixDescriptor{
		SessionID:          snapID,
		CreatedAt:          now,
		TTL:                Qwen4DefaultPrefixTTL,
		ExpiresAt:          now.Add(Qwen4DefaultPrefixTTL),
		CommittedTokens:    len(tokens),
		TokenSequence:      toks32,
		AttentionGeometry:  "causal",
		AttentionHeadCount: qsaHeads,
		DeltaNetLayers:     gdnLayers,
		DeltaNetValueHeads: gdnVHeads,
		DeltaNetKeyHeadDim: gdnKDim,
		DeltaNetValHeadDim: gdnVDim,
		DeltaNetConvKernel: gdnConvK,
		DeltaNetStateBytes: deltaBytes,
		RoPEPositionIndex:  int64(len(tokens)),
		RoPEBaseFrequency:  ropeTheta,
		MRoPE3D:            mrope3D,
		PositionDelta:      posDelta,
		PrefixHash:         merkleRoot,
		PrefixHashHex:      hex.EncodeToString(merkleRoot[:]),
	}
}

func (g *qwen4MoeGPUSession) ResetState() error {
	if g == nil {
		return fmt.Errorf("qwen4moe prefix: nil session")
	}
	if g.cursor != nil {
		g.cursor.Current = MRoPEAxisPosition{}
		g.cursor.FlatLength = 0
		g.cursor.DeltaT = 0
		g.cursor.DeltaH = 0
		g.cursor.DeltaW = 0
	}
	for l := range g.layers {
		gl := &g.layers[l]
		gl.gdnRingLen = 0
		gl.qsaCurPos = 0
		if gl.gdnConv.Buf() != nil {
			if err := g.ops.Qwen4MoeZero(gl.gdnConv, gl.gdnConv.Shape[0]); err != nil {
				return err
			}
		}
		if gl.gdnRec.Buf() != nil {
			if err := g.ops.Qwen4MoeZero(gl.gdnRec, gl.gdnRec.Shape[0]); err != nil {
				return err
			}
		}
	}
	if g.hasPLE {
		g.pleRingLen = 0
		if g.dPLERing.Buf() != nil && g.pleRingCap > 0 {
			if err := g.ops.Qwen4MoeZero(g.dPLERing, g.pleRingCap*g.hcDim); err != nil {
				return err
			}
		}
		if g.params != nil && g.params.PLE != nil {
			g.pleState = NewQwen4MoePLEState(g.params.PLE)
		}
	}
	if qwen4GraphOwner == g {
		g.ops.Qwen4MoeGraphReset()
		qwen4GraphOwner = nil
	}
	g.graphReady = false
	return nil
}

func (g *qwen4MoeGPUSession) CapturePrefixSnapshot(tokens []int, lastLogits []float32) (*Qwen4PrefixSnapshot, error) {
	if g == nil || g.be == nil || g.ops == nil {
		return nil, fmt.Errorf("qwen4moe prefix: invalid session")
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("qwen4moe prefix: empty prefix tokens")
	}
	now := time.Now()
	snap := &Qwen4PrefixSnapshot{
		BenchmarkKind: Qwen4WarmPrefillBenchmarkKind,
		Tokens:        append([]int(nil), tokens...),
		PrefixLen:     len(tokens),
		HasPLE:        g.hasPLE,
		PLERingLen:    g.pleRingLen,
		Layers:        make([]Qwen4PrefixLayerState, len(g.layers)),
		LastLogits:    append([]float32(nil), lastLogits...),
		CreatedAt:     now,
	}
	if g.cursor != nil {
		snap.Cursor = *g.cursor
	}
	var totalBytes int64
	if g.hasPLE {
		if g.pleState != nil && len(g.pleState.Context) > 0 {
			snap.PLEContext = append([]int64(nil), g.pleState.Context...)
			totalBytes += int64(len(snap.PLEContext)) * 8
		}
		if g.dPLERing.Buf() != nil && g.pleRingCap > 0 {
			n := g.pleRingCap * g.hcDim
			snap.PLERing = g.allocSnapF32(n, "qwen4-snap-ple-ring")
			if err := g.ops.Qwen4MoeCopySlice(g.dPLERing, 0, snap.PLERing, 0, n); err != nil {
				return nil, err
			}
			totalBytes += int64(n) * 4
		}
	}
	if g.dStreams.Buf() != nil && g.hcDim > 0 {
		snap.LastStreams = g.allocSnapF32(g.hcDim, "qwen4-snap-streams")
		if err := g.ops.Qwen4MoeCopySlice(g.dStreams, 0, snap.LastStreams, 0, g.hcDim); err != nil {
			return nil, err
		}
		totalBytes += int64(g.hcDim) * 4
	}

	var st *qwen4FastPrefillState
	if v, ok := qwen4FastPrefillMap.Load(g); ok {
		st = v.(*qwen4FastPrefillState)
	}

	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		ls := &snap.Layers[l]
		ls.Kind = gl.kind
		if gl.kind == "linear_attention" {
			ls.GDNRingLen = gl.gdnRingLen
			if gl.gdnConv.Buf() != nil {
				n := gl.gdnConv.Shape[0]
				ls.GDNConv = g.allocSnapF32(n, "qwen4-snap-gdn-conv")
				if err := g.ops.Qwen4MoeCopySlice(gl.gdnConv, 0, ls.GDNConv, 0, n); err != nil {
					return nil, err
				}
				totalBytes += int64(n) * 4
			}
			if gl.gdnRec.Buf() != nil {
				n := gl.gdnRec.Shape[0]
				ls.GDNRec = g.allocSnapF32(n, "qwen4-snap-gdn-rec")
				if err := g.ops.Qwen4MoeCopySlice(gl.gdnRec, 0, ls.GDNRec, 0, n); err != nil {
					return nil, err
				}
				totalBytes += int64(n) * 4
			}
			continue
		}

		ls.QSACurPos = gl.qsaCurPos
		kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
		kvElems := gl.qsaCurPos * kvDim
		if kvElems > 0 {
			ls.QSAK = g.allocSnapF32(kvElems, "qwen4-snap-qsa-k32")
			ls.QSAV = g.allocSnapF32(kvElems, "qwen4-snap-qsa-v32")
			if err := g.ops.Qwen4MoeCopySlice(gl.qsaKCache, 0, ls.QSAK, 0, kvElems); err != nil {
				return nil, err
			}
			if err := g.ops.Qwen4MoeCopySlice(gl.qsaVCache, 0, ls.QSAV, 0, kvElems); err != nil {
				return nil, err
			}
			totalBytes += int64(kvElems) * 8
		}

		if st != nil && l < len(st.indexers) && st.indexers[l].enabled {
			idx := &st.indexers[l]
			ls.HasIndexer = true
			rawElems := gl.qsaCurPos * idx.idxHDim
			if rawElems > 0 && idx.rawIdxKCache.Buf() != nil {
				ls.IdxRawK = g.allocSnapF32(rawElems, "qwen4-snap-idx-raw")
				if err := g.ops.Qwen4MoeCopySlice(idx.rawIdxKCache, 0, ls.IdxRawK, 0, rawElems); err != nil {
					return nil, err
				}
				totalBytes += int64(rawElems) * 4
			}
			poolLen := gl.qsaCurPos / idx.ratio
			ls.IdxPoolLen = poolLen
			poolElems := poolLen * idx.idxHDim
			if poolElems > 0 && idx.poolKCache.Buf() != nil {
				ls.IdxPoolK = g.allocSnapF32(poolElems, "qwen4-snap-idx-pool")
				if err := g.ops.Qwen4MoeCopySlice(idx.poolKCache, 0, ls.IdxPoolK, 0, poolElems); err != nil {
					return nil, err
				}
				totalBytes += int64(poolElems) * 4
			}
		}
	}

	snap.ByteSize = totalBytes + int64(len(snap.LastLogits)*4)
	snap.Descriptor = g.buildPrefixDescriptor(snap.ID, snap.Tokens, now)
	return snap, nil
}

func (g *qwen4MoeGPUSession) RestorePrefixSnapshot(snap *Qwen4PrefixSnapshot) error {
	if g == nil || snap == nil {
		return fmt.Errorf("qwen4moe prefix: nil session or snapshot")
	}
	if len(snap.Layers) != len(g.layers) {
		return fmt.Errorf("qwen4moe prefix: layer count mismatch %d != %d", len(snap.Layers), len(g.layers))
	}
	if snap.Descriptor != nil {
		if snap.Descriptor.IsExpired(time.Now()) {
			return ErrQwen4PrefixExpired
		}
		expectedRoot := ComputeQwen4PrefixMerkleRoot(qwen4TokensToInt32(snap.Tokens))
		if snap.Descriptor.PrefixHash != expectedRoot {
			return ErrQwen4PrefixHashMismatch
		}
	}
	if g.cursor != nil {
		*g.cursor = snap.Cursor
	}
	if snap.PrefixLen > g.maxPos {
		if err := g.ensureQSACapacity(snap.PrefixLen); err != nil {
			return err
		}
	}
	if g.hasPLE {
		g.pleRingLen = snap.PLERingLen
		if g.dPLERing.Buf() != nil && snap.PLERing.Buf() != nil && g.pleRingCap > 0 {
			if err := g.ops.Qwen4MoeCopySlice(snap.PLERing, 0, g.dPLERing, 0, g.pleRingCap*g.hcDim); err != nil {
				return err
			}
		}
		if g.pleState != nil && len(snap.PLEContext) > 0 {
			g.pleState.Context = append(g.pleState.Context[:0], snap.PLEContext...)
		}
	}
	if g.dStreams.Buf() != nil && snap.LastStreams.Buf() != nil && g.hcDim > 0 {
		if err := g.ops.Qwen4MoeCopySlice(snap.LastStreams, 0, g.dStreams, 0, g.hcDim); err != nil {
			return err
		}
	}

	var st *qwen4FastPrefillState
	if v, ok := qwen4FastPrefillMap.Load(g); ok {
		st = v.(*qwen4FastPrefillState)
	}

	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		ls := &snap.Layers[l]
		if gl.kind == "linear_attention" {
			gl.gdnRingLen = ls.GDNRingLen
			if gl.gdnConv.Buf() != nil && ls.GDNConv.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(ls.GDNConv, 0, gl.gdnConv, 0, gl.gdnConv.Shape[0]); err != nil {
					return err
				}
			}
			if gl.gdnRec.Buf() != nil && ls.GDNRec.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(ls.GDNRec, 0, gl.gdnRec, 0, gl.gdnRec.Shape[0]); err != nil {
					return err
				}
			}
			continue
		}

		gl.qsaCurPos = ls.QSACurPos
		kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
		kvElems := ls.QSACurPos * kvDim
		if kvElems > 0 {
			if err := g.ops.Qwen4MoeCopySlice(ls.QSAK, 0, gl.qsaKCache, 0, kvElems); err != nil {
				return err
			}
			if err := g.ops.Qwen4MoeCopySlice(ls.QSAV, 0, gl.qsaVCache, 0, kvElems); err != nil {
				return err
			}
		}

		if ls.HasIndexer && st != nil && l < len(st.indexers) && st.indexers[l].enabled {
			idx := &st.indexers[l]
			if ls.IdxRawK.Buf() != nil && idx.rawIdxKCache.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(ls.IdxRawK, 0, idx.rawIdxKCache, 0, ls.QSACurPos*idx.idxHDim); err != nil {
					return err
				}
			}
			if ls.IdxPoolK.Buf() != nil && idx.poolKCache.Buf() != nil && ls.IdxPoolLen > 0 {
				if err := g.ops.Qwen4MoeCopySlice(ls.IdxPoolK, 0, idx.poolKCache, 0, ls.IdxPoolLen*idx.idxHDim); err != nil {
					return err
				}
			}
		}
	}
	if qwen4GraphOwner == g {
		g.ops.Qwen4MoeGraphReset()
		qwen4GraphOwner = nil
	}
	g.graphReady = false
	return nil
}

func (g *qwen4MoeGPUSession) canCapturePrefixSnapshot(cache *Qwen4PrefixCache, prefixLen int) bool {
	if g == nil || cache == nil || prefixLen <= 0 {
		return false
	}
	est := g.estimatePrefixSnapshotBytes(prefixLen)
	if !cache.canFit(est) {
		return false
	}
	if total, free, ok := compute.DeviceMemoryInfo(g.be); ok && total > 0 && free >= 0 {
		reserve := int64(512) << 20
		if total < qwen4AllVRAMThresholdBytes {
			reserve = int64(1024) << 20
		}
		if free < est+reserve {
			return false
		}
	}
	return true
}

func qwen4InteriorCheckpointLen(promptLen int) int {
	if promptLen < 512 {
		return 0
	}
	ckpt := ((promptLen - 128) / 256) * 256
	if ckpt < 256 || ckpt >= promptLen {
		return 0
	}
	return ckpt
}

func (g *qwen4MoeGPUSession) PrefillWarm(ids []int, cache *Qwen4PrefixCache) ([]float32, Qwen4WarmPrefillReceipt, error) {
	receipt := Qwen4WarmPrefillReceipt{
		BenchmarkKind:     Qwen4WarmPrefillBenchmarkKind,
		ColdBenchmarkKind: Qwen4ColdPrefillBenchmarkKind,
		TotalTokens:       len(ids),
	}
	if len(ids) == 0 {
		return nil, receipt, fmt.Errorf("qwen4moe prefix: empty ids")
	}

	snap, matched := cache.LookupLongest(ids)
	lcp := cache.LongestCommonPrefixLen(ids)
	receipt.CacheablePrefixTokens = matched
	if lcp > receipt.CacheablePrefixTokens {
		receipt.CacheablePrefixTokens = lcp
	}

	if matched > 0 && snap != nil {
		if cache != nil && cache.bridge != nil && snap.Descriptor != nil {
			if err := cache.bridge.OnRestorePrefix(snap.Descriptor); err != nil {
				return nil, receipt, err
			}
		}
		if err := g.RestorePrefixSnapshot(snap); err != nil {
			return nil, receipt, err
		}
		receipt.WarmHit = true
		receipt.MatchedPrefixTokens = matched
		receipt.SuffixTokens = len(ids) - matched
		receipt.SnapshotBytes = snap.ByteSize
		if snap.Descriptor != nil {
			receipt.PrefixHashHex = snap.Descriptor.PrefixHashHex
		}
		if matched == len(ids) && len(snap.LastLogits) > 0 {
			return append([]float32(nil), snap.LastLogits...), receipt, nil
		}
		curPos := matched
		if cache != nil && lcp > matched && lcp < len(ids) && g.canCapturePrefixSnapshot(cache, lcp) {
			if err := g.prefillNoLogits(ids[curPos:lcp]); err != nil {
				return nil, receipt, err
			}
			if branchSnap, cerr := g.CapturePrefixSnapshot(ids[:lcp], nil); cerr == nil {
				cache.Insert(branchSnap)
			}
			curPos = lcp
		}
		logits, err := g.prefill(ids[curPos:])
		if err != nil {
			return nil, receipt, err
		}
		if cache != nil && len(ids) > matched && g.canCapturePrefixSnapshot(cache, len(ids)) {
			if fullSnap, cerr := g.CapturePrefixSnapshot(ids, logits); cerr == nil {
				cache.Insert(fullSnap)
			}
		}
		return logits, receipt, nil
	}

	if err := g.ResetState(); err != nil {
		return nil, receipt, err
	}
	receipt.SuffixTokens = len(ids)
	var logits []float32
	var err error
	ckpt := 0
	if cache != nil {
		if lcp >= 64 && lcp < len(ids) {
			ckpt = lcp
		} else {
			ckpt = qwen4InteriorCheckpointLen(len(ids))
		}
		if ckpt > 0 && !g.canCapturePrefixSnapshot(cache, ckpt) {
			ckpt = 0
		}
	}
	if ckpt > 0 {
		if err = g.prefillNoLogits(ids[:ckpt]); err != nil {
			return nil, receipt, err
		}
		if ckptSnap, cerr := g.CapturePrefixSnapshot(ids[:ckpt], nil); cerr == nil {
			cache.Insert(ckptSnap)
			receipt.SnapshotBytes = ckptSnap.ByteSize
			if ckptSnap.Descriptor != nil {
				receipt.PrefixHashHex = ckptSnap.Descriptor.PrefixHashHex
			}
		}
		logits, err = g.prefill(ids[ckpt:])
	} else {
		logits, err = g.prefill(ids)
	}
	if err != nil {
		return nil, receipt, err
	}
	if cache != nil && g.canCapturePrefixSnapshot(cache, len(ids)) {
		if fullSnap, cerr := g.CapturePrefixSnapshot(ids, logits); cerr == nil {
			cache.Insert(fullSnap)
			receipt.SnapshotBytes = fullSnap.ByteSize
			if fullSnap.Descriptor != nil {
				receipt.PrefixHashHex = fullSnap.Descriptor.PrefixHashHex
			}
		}
	}
	return logits, receipt, nil
}

func qwen4GreedySHA256(logits []float32) (int, string) {
	if len(logits) == 0 {
		return -1, ""
	}
	bestIdx := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestIdx = i
		}
	}
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], uint32(bestIdx))
	sum := sha256.Sum256(buf[:])
	return bestIdx, hex.EncodeToString(sum[:])
}

func RunQwen4WarmPrefillBenchmark(g *qwen4MoeGPUSession, prefix, fullPrompt []int) (Qwen4WarmPrefillReceipt, error) {
	var receipt Qwen4WarmPrefillReceipt
	receipt.BenchmarkKind = Qwen4WarmPrefillBenchmarkKind
	receipt.ColdBenchmarkKind = Qwen4ColdPrefillBenchmarkKind
	receipt.TotalTokens = len(fullPrompt)
	if g == nil || len(prefix) == 0 || len(fullPrompt) < len(prefix) {
		return receipt, fmt.Errorf("qwen4moe warm bench: invalid prompt lengths")
	}

	if err := g.ResetState(); err != nil {
		return receipt, err
	}
	tCold := time.Now()
	coldLogits, err := g.prefill(fullPrompt)
	if err != nil {
		return receipt, err
	}
	receipt.ColdPrefillMS = float64(time.Since(tCold).Microseconds()) / 1000.0

	cache := NewQwen4PrefixCache(g.be, 8, 1<<30)
	defer cache.Close()

	if _, _, err := g.PrefillWarm(prefix, cache); err != nil {
		return receipt, err
	}

	tWarm := time.Now()
	warmLogits, warmRec, err := g.PrefillWarm(fullPrompt, cache)
	if err != nil {
		return receipt, err
	}
	receipt.WarmPrefillMS = float64(time.Since(tWarm).Microseconds()) / 1000.0
	receipt.WarmHit = warmRec.WarmHit
	receipt.MatchedPrefixTokens = warmRec.MatchedPrefixTokens
	receipt.SuffixTokens = warmRec.SuffixTokens
	receipt.SnapshotBytes = warmRec.SnapshotBytes
	receipt.PrefixHashHex = warmRec.PrefixHashHex

	_, coldSHA := qwen4GreedySHA256(coldLogits)
	_, warmSHA := qwen4GreedySHA256(warmLogits)
	receipt.GreedySHA256Match = coldSHA != "" && coldSHA == warmSHA

	var maxDiff float64
	for i := range coldLogits {
		d := math.Abs(float64(coldLogits[i] - warmLogits[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	receipt.LogitMaxAbsDiff = maxDiff
	return receipt, nil
}

func Qwen4PrefixCacheEnabled() bool {
	if p := LiveQwen4Policy(); p.PrefixCacheEnabled != nil {
		return *p.PrefixCacheEnabled
	}
	switch strings.ToLower(strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_PREFIX_CACHE"))) {
	case "1", "true", "on", "yes":
		return true
	default:
		return false
	}
}

func (m *Model) EnsureQwen4PrefixCache(be compute.Backend) *Qwen4PrefixCache {
	if m == nil {
		return nil
	}
	qwen4Mu := m.qwen4ExpertLock()
	qwen4Mu.Lock()
	defer qwen4Mu.Unlock()
	if m.qwen4PrefixCache != nil && (be == nil || m.qwen4PrefixCache.be == be) {
		return m.qwen4PrefixCache
	}
	maxEntries := 12
	if v := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_PREFIX_CACHE_ENTRIES")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			maxEntries = n
		}
	}
	maxBytes := int64(1024) << 20
	if total, free, ok := compute.DeviceMemoryInfo(be); ok && total > 0 {
		if total >= qwen4AllVRAMThresholdBytes {
			maxBytes = int64(2048) << 20
		} else if total <= int64(24)<<30 {
			maxBytes = int64(512) << 20
			if free > 0 && free/4 < maxBytes {
				maxBytes = free / 4
			}
			if maxBytes < int64(64)<<20 {
				maxBytes = int64(64) << 20
			}
		}
	}
	if v := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_PREFIX_CACHE_MB")); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n > 0 {
			maxBytes = n << 20
		}
	}
	if m.qwen4PrefixCache != nil {
		m.qwen4PrefixCache.Close()
	}
	m.qwen4PrefixCache = NewQwen4PrefixCache(be, maxEntries, maxBytes)
	return m.qwen4PrefixCache
}

func (m *Model) AttachQwen4PrefixBridge(be compute.Backend, bridge Qwen4PrefixCheckpointBridge) {
	if m == nil || bridge == nil {
		return
	}
	cache := m.EnsureQwen4PrefixCache(be)
	if cache == nil {
		return
	}
	cache.mu.Lock()
	if cache.bridge == nil {
		cache.bridge = bridge
	}
	cache.mu.Unlock()
}

func (s *Session) PrefillQwen4Warm(ids []int, cache *Qwen4PrefixCache) ([]float32, Qwen4WarmPrefillReceipt, error) {
	if s == nil || s.M == nil || !s.M.Cfg.IsQwen4Family() {
		return nil, Qwen4WarmPrefillReceipt{}, fmt.Errorf("qwen4moe prefix: not a Qwen4 session")
	}
	g := s.tryInitQwen4MoeGPUSession()
	if g == nil {
		return nil, Qwen4WarmPrefillReceipt{}, fmt.Errorf("qwen4moe prefix: GPU session unavailable")
	}
	if cache == nil {
		cache = s.M.EnsureQwen4PrefixCache(s.Backend)
	}
	logits, rec, err := g.PrefillWarm(ids, cache)
	if err != nil {
		return nil, rec, err
	}
	cp := rec
	s.qwen4WarmReceipt = &cp
	s.lastLogits = logits
	return logits, rec, nil
}

func (s *Session) LastQwen4WarmPrefillReceipt() (Qwen4WarmPrefillReceipt, bool) {
	if s == nil || s.qwen4WarmReceipt == nil {
		return Qwen4WarmPrefillReceipt{}, false
	}
	return *s.qwen4WarmReceipt, true
}
