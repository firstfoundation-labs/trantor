package ctxmmu

import (
	"encoding/hex"
	"sync"
	"time"
)

type Qwen4PrefixBridgeSpec struct {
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

type Qwen4PrefixBridge struct {
	mu          sync.RWMutex
	trie        *PromptTrie
	descriptors map[string]*SessionDescriptor
	tokensByID  map[string][]int
	ckptMgr     *CheckpointManager
}

func NewQwen4PrefixBridge(mgr *CheckpointManager) *Qwen4PrefixBridge {
	return &Qwen4PrefixBridge{
		trie:        NewPromptTrie(),
		descriptors: make(map[string]*SessionDescriptor),
		tokensByID:  make(map[string][]int),
		ckptMgr:     mgr,
	}
}

func SessionDescriptorFromQwen4Prefix(d *Qwen4PrefixBridgeSpec) *SessionDescriptor {
	if d == nil {
		return nil
	}
	toks := append([]int32(nil), d.TokenSequence...)
	root := ComputePrefixMerkleRoot(toks, nil, nil)
	var deltaNet DeltaNetStateDescriptor
	if d.DeltaNetLayers > 0 {
		deltaNet = NewDeltaNetStateDescriptor(
			d.DeltaNetLayers,
			d.DeltaNetValueHeads,
			d.DeltaNetKeyHeadDim,
			d.DeltaNetValHeadDim,
			d.DeltaNetConvKernel,
		)
	}
	geom := AttentionGeometry(d.AttentionGeometry)
	if geom == "" {
		geom = GeometryCausal
	}
	return &SessionDescriptor{
		SessionID:       d.SessionID,
		CreatedAt:       d.CreatedAt,
		ExpiresAt:       d.ExpiresAt,
		TTL:             d.TTL,
		CommittedTokens: d.CommittedTokens,
		TokenSequence:   toks,
		AttentionMask: AttentionMaskDescriptor{
			Geometry:  geom,
			Causal:    geom == GeometryCausal,
			HeadCount: d.AttentionHeadCount,
			QueryLen:  len(toks),
			KeyLen:    len(toks),
		},
		DeltaNetState: deltaNet,
		RoPE: RoPEOffsets{
			PositionIndex: d.RoPEPositionIndex,
			BaseFrequency: d.RoPEBaseFrequency,
			ScalingFactor: 1.0,
			MRoPE3D:       d.MRoPE3D,
			PositionDelta: d.PositionDelta,
		},
		PrefixHash:    root,
		PrefixHashHex: hex.EncodeToString(root[:]),
	}
}

func (b *Qwen4PrefixBridge) OnCapturePrefix(d *Qwen4PrefixBridgeSpec) error {
	if b == nil || d == nil {
		return ErrNilDescriptor
	}
	sd := SessionDescriptorFromQwen4Prefix(d)
	if d.PrefixHash != sd.PrefixHash {
		return ErrPrefixHashMismatch
	}
	toksInt := make([]int, len(d.TokenSequence))
	for i, tok := range d.TokenSequence {
		toksInt[i] = int(tok)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.descriptors[d.SessionID] = sd
	b.tokensByID[d.SessionID] = toksInt
	b.trie.Insert(toksInt, &PromptEntry{
		ID:         d.SessionID,
		Role:       RoleSystem,
		Tokens:     toksInt,
		CreatedAt:  d.CreatedAt,
		LastAccess: time.Now(),
	})
	return nil
}

func (b *Qwen4PrefixBridge) OnRestorePrefix(d *Qwen4PrefixBridgeSpec) error {
	if b == nil || d == nil {
		return ErrNilDescriptor
	}
	if !d.ExpiresAt.IsZero() && !time.Now().Before(d.ExpiresAt) {
		return ErrCheckpointExpired
	}
	computed := ComputePrefixMerkleRoot(d.TokenSequence, nil, nil)
	if d.PrefixHash != computed {
		return ErrPrefixHashMismatch
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if sd, ok := b.descriptors[d.SessionID]; ok && sd != nil {
		if sd.IsExpired(time.Now()) {
			return ErrCheckpointExpired
		}
		if sd.PrefixHash != computed {
			return ErrPrefixHashMismatch
		}
		sd.Restored = true
		sd.RestoredAt = time.Now()
	}
	return nil
}

func (b *Qwen4PrefixBridge) OnEvictPrefix(sessionID string) {
	if b == nil || sessionID == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if sd, ok := b.descriptors[sessionID]; ok {
		sd.ReleasePins()
		delete(b.descriptors, sessionID)
	}
	if toks, ok := b.tokensByID[sessionID]; ok {
		b.trie.Delete(toks)
		delete(b.tokensByID, sessionID)
	}
}

func (b *Qwen4PrefixBridge) Descriptor(sessionID string) (*SessionDescriptor, bool) {
	if b == nil {
		return nil, false
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	sd, ok := b.descriptors[sessionID]
	return sd, ok
}

func (b *Qwen4PrefixBridge) LookupLongest(tokens []int) (*SessionDescriptor, int) {
	if b == nil || len(tokens) == 0 {
		return nil, 0
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	entry, matched := b.trie.LongestPrefix(tokens)
	if entry == nil || matched <= 0 {
		return nil, 0
	}
	return b.descriptors[entry.ID], matched
}
