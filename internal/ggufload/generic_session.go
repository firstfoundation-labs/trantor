package ggufload

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"sync"

	"firstfoundation.si/trantor/internal/modeldescriptor"
)

var (
	ErrUnalignedBlockBoundary = errors.New("generic session: position not aligned to closed block boundary")
	ErrPrefixUnrecoverable    = errors.New("generic session: prefix snapshot unrecoverable")
)

type GenericSessionConfig struct {
	Family              string
	KVDType             ServeKVDType
	MaxSeqLen           int
	KVHeads             int
	HeadDim             int
	RecurrentStateBytes int
	Contracts           []modeldescriptor.StateContract
}

type genericStateBank struct {
	contract modeldescriptor.StateContract

	tokens   []int
	ckTokens []int

	window int
	cap    int
	ring   []int
	ckLo   int
	ckHi   int
	saved  []int

	state   []byte
	step    int64
	ckState []byte
	ckStep  int64

	blockSize      int
	closedBlocks   int
	blockTokens    []int
	ckClosedBlocks int
	ckBlockTokens  []int
}

func (b *genericStateBank) clone(checkpoint bool) *genericStateBank {
	cp := &genericStateBank{
		contract:     cloneStateContract(b.contract),
		tokens:       slices.Clone(b.tokens),
		window:       b.window,
		cap:          b.cap,
		ring:         slices.Clone(b.ring),
		state:        slices.Clone(b.state),
		step:         b.step,
		blockSize:    b.blockSize,
		closedBlocks: b.closedBlocks,
		blockTokens:  slices.Clone(b.blockTokens),
	}
	if checkpoint {
		cp.ckTokens = slices.Clone(b.ckTokens)
		cp.ckLo = b.ckLo
		cp.ckHi = b.ckHi
		cp.saved = slices.Clone(b.saved)
		cp.ckState = slices.Clone(b.ckState)
		cp.ckStep = b.ckStep
		cp.ckClosedBlocks = b.ckClosedBlocks
		cp.ckBlockTokens = slices.Clone(b.ckBlockTokens)
	}
	return cp
}

type GenericResidentSession struct {
	// Pooled sessions share their owner's lock so budget checks and state
	// changes are atomic. Forks and independently constructed sessions own a lock.
	mu        sync.Mutex
	pool      *GenericSessionPool
	id        string
	cfg       GenericSessionConfig
	contracts []modeldescriptor.StateContract
	banks     []*genericStateBank
	byID      map[string]*genericStateBank

	pos       int
	prompt    [sha256.Size]byte
	ckPrompt  [sha256.Size]byte
	ckValid   bool
	ckPos     int
	ckHorizon int

	// A bound bridge owns the live execution state. Coordinate-only forks
	// must never acquire callbacks into the original executor.
	execution interface {
		CaptureExecution(int) (func(), error)
		Reset()
	}
	restoreExecution func()
}

var _ PrefixRewindable = (*GenericResidentSession)(nil)

func validateGenericSessionConfig(cfg GenericSessionConfig) ([]modeldescriptor.StateContract, error) {
	if cfg.MaxSeqLen < 0 {
		return nil, fmt.Errorf("generic session: negative max_seq_len %d", cfg.MaxSeqLen)
	}
	if cfg.KVHeads < 0 {
		return nil, fmt.Errorf("generic session: negative kv_heads %d", cfg.KVHeads)
	}
	if cfg.HeadDim < 0 {
		return nil, fmt.Errorf("generic session: negative head_dim %d", cfg.HeadDim)
	}
	if cfg.RecurrentStateBytes < 0 {
		return nil, fmt.Errorf("generic session: negative recurrent_state_bytes %d", cfg.RecurrentStateBytes)
	}
	if len(cfg.Contracts) == 0 {
		return nil, fmt.Errorf("generic session: at least one state contract is required")
	}
	norm, err := modeldescriptor.NormalizeStateContracts(cfg.Contracts)
	if err != nil {
		return nil, fmt.Errorf("generic session: invalid state contracts: %w", err)
	}
	for _, sc := range norm {
		if sc.CoordSystem == modeldescriptor.CoordSystemWindowOffset && sc.EffectiveRetention.Kind != modeldescriptor.RetentionWindow {
			return nil, fmt.Errorf("generic session: producer %q with coord_system %q requires window retention, got %q", sc.ProducerID, sc.CoordSystem, sc.EffectiveRetention.Kind)
		}
	}
	return norm, nil
}

func NewGenericResidentSession(cfg GenericSessionConfig) (*GenericResidentSession, error) {
	cfg, err := normalizeGenericSessionConfig(cfg)
	if err != nil {
		return nil, err
	}
	s := &GenericResidentSession{
		cfg:       cfg,
		contracts: cfg.Contracts,
		banks:     make([]*genericStateBank, 0, len(cfg.Contracts)),
		byID:      make(map[string]*genericStateBank, len(cfg.Contracts)),
	}

	for _, sc := range cfg.Contracts {
		bank := &genericStateBank{contract: cloneStateContract(sc)}
		switch sc.CoordSystem {
		case modeldescriptor.CoordSystemTokenPosition:
		case modeldescriptor.CoordSystemWindowOffset:
			w := sc.EffectiveRetention.WindowSize
			bank.window = w
			bank.cap = w
			bank.ring = make([]int, bank.cap)
		case modeldescriptor.CoordSystemRecurrentStep:
			if cfg.RecurrentStateBytes > 0 {
				bank.state = make([]byte, cfg.RecurrentStateBytes)
			}
		case modeldescriptor.CoordSystemBlockIndex:
			bs := sc.EffectiveRetention.WindowSize
			if bs <= 0 {
				bs = 1
			}
			bank.blockSize = bs
		default:
			return nil, fmt.Errorf("generic session: unsupported coord_system %q", sc.CoordSystem)
		}
		s.banks = append(s.banks, bank)
		s.byID[sc.ProducerID] = bank
	}
	return s, nil
}

func normalizeGenericSessionConfig(cfg GenericSessionConfig) (GenericSessionConfig, error) {
	norm, err := validateGenericSessionConfig(cfg)
	if err != nil {
		return GenericSessionConfig{}, err
	}
	cfg.Contracts = norm
	cfg.KVHeads = max(1, cfg.KVHeads)
	cfg.HeadDim = max(1, cfg.HeadDim)
	return cfg, nil
}

func (s *GenericResidentSession) mutex() *sync.Mutex {
	if s.pool != nil {
		return &s.pool.mu
	}
	return &s.mu
}

// extendGenericPrompt binds every token even when all banks discard old tokens.
func extendGenericPrompt(prompt [sha256.Size]byte, tokens []int) [sha256.Size]byte {
	var block [sha256.Size + 8]byte
	for _, token := range tokens {
		copy(block[:sha256.Size], prompt[:])
		binary.LittleEndian.PutUint64(block[sha256.Size:], uint64(token))
		prompt = sha256.Sum256(block[:])
	}
	return prompt
}

func (s *GenericResidentSession) ID() string { return s.id }

func (s *GenericResidentSession) Pos() int {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	return s.pos
}

func (s *GenericResidentSession) Contracts() []modeldescriptor.StateContract {
	return cloneStateContracts(s.contracts)
}

func (s *GenericResidentSession) Advance(tokens []int) error {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	if s.execution != nil && len(tokens) != 0 {
		return fmt.Errorf("generic session: advance a bound session through its bridge")
	}
	return s.advanceLocked(tokens)
}

func (s *GenericResidentSession) advanceLocked(tokens []int) error {
	if len(tokens) == 0 {
		return nil
	}
	if len(tokens) > math.MaxInt-s.pos || (s.cfg.MaxSeqLen > 0 && len(tokens) > s.cfg.MaxSeqLen-s.pos) {
		return fmt.Errorf("generic session: advance %d tokens from pos %d exceeds max_seq_len %d", len(tokens), s.pos, s.cfg.MaxSeqLen)
	}
	startPos := s.pos
	if err := s.checkBudgetLocked(s.liveBytes(s.pos+len(tokens), false, nil, 0)); err != nil {
		return err
	}
	s.pos += len(tokens)
	s.prompt = extendGenericPrompt(s.prompt, tokens)
	for _, b := range s.banks {
		switch b.contract.CoordSystem {
		case modeldescriptor.CoordSystemTokenPosition:
			b.tokens = append(b.tokens, tokens...)
			switch b.contract.EffectiveRetention.Kind {
			case modeldescriptor.RetentionWindow:
				if w := b.contract.EffectiveRetention.WindowSize; len(b.tokens) > w {
					b.tokens = slices.Clone(b.tokens[len(b.tokens)-w:])
				}
			case modeldescriptor.RetentionNewestOnly:
				if len(b.tokens) > 1 {
					b.tokens = []int{b.tokens[len(b.tokens)-1]}
				}
			}
		case modeldescriptor.CoordSystemWindowOffset:
			for i, tok := range tokens {
				b.ring[(startPos+i)%b.cap] = tok
			}
		case modeldescriptor.CoordSystemRecurrentStep:
			b.step += int64(len(tokens))
		case modeldescriptor.CoordSystemBlockIndex:
			b.blockTokens = append(b.blockTokens, tokens...)
			b.closedBlocks = s.pos / b.blockSize
		}
	}
	return nil
}

func (s *GenericResidentSession) WriteRecurrentState(producerID string, payload []byte) error {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	b, ok := s.byID[producerID]
	if !ok {
		return fmt.Errorf("generic session: unknown producer %q", producerID)
	}
	if b.contract.CoordSystem != modeldescriptor.CoordSystemRecurrentStep {
		return fmt.Errorf("generic session: producer %q has coord_system %q, not recurrent_step", producerID, b.contract.CoordSystem)
	}
	if s.cfg.RecurrentStateBytes > 0 && len(payload) > s.cfg.RecurrentStateBytes {
		return fmt.Errorf("generic session: producer %q payload %d bytes exceeds recurrent_state_bytes %d", producerID, len(payload), s.cfg.RecurrentStateBytes)
	}
	if err := s.checkBudgetLocked(s.liveBytes(s.pos, false, b, len(payload))); err != nil {
		return err
	}
	b.state = slices.Clone(payload)
	return nil
}

func (s *GenericResidentSession) ReadRecurrentState(producerID string) ([]byte, error) {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	b, ok := s.byID[producerID]
	if !ok {
		return nil, fmt.Errorf("generic session: unknown producer %q", producerID)
	}
	if b.contract.CoordSystem != modeldescriptor.CoordSystemRecurrentStep {
		return nil, fmt.Errorf("generic session: producer %q has coord_system %q, not recurrent_step", producerID, b.contract.CoordSystem)
	}
	return slices.Clone(b.state), nil
}

func (s *GenericResidentSession) WindowTokens(producerID string) ([]int, error) {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	b, ok := s.byID[producerID]
	if !ok {
		return nil, fmt.Errorf("generic session: unknown producer %q", producerID)
	}
	if b.contract.CoordSystem != modeldescriptor.CoordSystemWindowOffset {
		return nil, fmt.Errorf("generic session: producer %q has coord_system %q, not window_offset", producerID, b.contract.CoordSystem)
	}
	lo := max(0, s.pos-b.window)
	out := make([]int, s.pos-lo)
	for _, sp := range RingSpans(lo, s.pos, b.cap) {
		copy(out[sp.Off:sp.Off+sp.N], b.ring[sp.Ring:sp.Ring+sp.N])
	}
	return out, nil
}

func (s *GenericResidentSession) Checkpoint(horizon int) error {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	if horizon < 0 {
		return fmt.Errorf("%w: negative horizon %d", ErrCheckpointUnavailable, horizon)
	}
	for _, b := range s.banks {
		if b.contract.CoordSystem == modeldescriptor.CoordSystemBlockIndex || b.contract.RecoverabilityKind == modeldescriptor.RecoverabilityClosedBlockBoundary {
			bs := b.blockSize
			if bs <= 0 {
				bs = 1
			}
			if s.pos%bs != 0 {
				return fmt.Errorf("%w: %w: producer %q pos %d not aligned to block_size %d", ErrCheckpointUnavailable, ErrUnalignedBlockBoundary, b.contract.ProducerID, s.pos, bs)
			}
		}
	}
	if s.execution != nil {
		restore, err := s.execution.CaptureExecution(s.pos)
		if err != nil {
			return fmt.Errorf("%w: %w", ErrCheckpointUnavailable, err)
		}
		s.restoreExecution = restore
	}
	s.ckValid = true
	s.ckPos = s.pos
	s.ckHorizon = horizon
	s.ckPrompt = s.prompt
	for _, b := range s.banks {
		switch b.contract.CoordSystem {
		case modeldescriptor.CoordSystemTokenPosition:
			b.ckTokens = slices.Clone(b.tokens)
		case modeldescriptor.CoordSystemWindowOffset:
			lo, hi := SavedRingSpan(s.pos, b.window, b.cap, horizon)
			b.ckLo = lo
			b.ckHi = hi
			b.saved = make([]int, hi-lo)
			for _, sp := range RingSpans(lo, hi, b.cap) {
				copy(b.saved[sp.Off:sp.Off+sp.N], b.ring[sp.Ring:sp.Ring+sp.N])
			}
		case modeldescriptor.CoordSystemRecurrentStep:
			b.ckState = slices.Clone(b.state)
			b.ckStep = b.step
		case modeldescriptor.CoordSystemBlockIndex:
			b.ckClosedBlocks = b.closedBlocks
			b.ckBlockTokens = slices.Clone(b.blockTokens)
		}
	}
	return nil
}

func (s *GenericResidentSession) Restore() error {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	if !s.ckValid || s.pos < s.ckPos || s.pos-s.ckPos > s.ckHorizon {
		return ErrNoCheckpoint
	}
	if err := s.checkBudgetLocked(s.liveBytes(s.ckPos, true, nil, 0)); err != nil {
		return err
	}
	if s.restoreExecution != nil {
		s.restoreExecution()
	}
	for _, b := range s.banks {
		switch b.contract.CoordSystem {
		case modeldescriptor.CoordSystemTokenPosition:
			b.tokens = slices.Clone(b.ckTokens)
		case modeldescriptor.CoordSystemWindowOffset:
			for _, sp := range RingSpans(b.ckLo, b.ckHi, b.cap) {
				copy(b.ring[sp.Ring:sp.Ring+sp.N], b.saved[sp.Off:sp.Off+sp.N])
			}
		case modeldescriptor.CoordSystemRecurrentStep:
			b.state = slices.Clone(b.ckState)
			b.step = b.ckStep
		case modeldescriptor.CoordSystemBlockIndex:
			b.closedBlocks = b.ckClosedBlocks
			b.blockTokens = slices.Clone(b.ckBlockTokens)
		}
	}
	s.pos = s.ckPos
	s.prompt = s.ckPrompt
	return nil
}

func (s *GenericResidentSession) Reset() error {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	if s.execution != nil {
		s.execution.Reset()
		s.restoreExecution = nil
	}
	s.pos = 0
	s.prompt = [sha256.Size]byte{}
	s.ckPrompt = [sha256.Size]byte{}
	s.ckValid = false
	s.ckPos = 0
	s.ckHorizon = 0
	for _, b := range s.banks {
		b.tokens = nil
		b.ckTokens = nil
		clear(b.ring)
		b.ckLo = 0
		b.ckHi = 0
		b.saved = nil
		if s.cfg.RecurrentStateBytes > 0 && b.contract.CoordSystem == modeldescriptor.CoordSystemRecurrentStep {
			b.state = make([]byte, s.cfg.RecurrentStateBytes)
		} else {
			b.state = nil
		}
		b.step = 0
		b.ckState = nil
		b.ckStep = 0
		b.closedBlocks = 0
		b.blockTokens = nil
		b.ckClosedBlocks = 0
		b.ckBlockTokens = nil
	}
	return nil
}

func (s *GenericResidentSession) Fork(newID string) (*GenericResidentSession, error) {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	return s.forkLocked(newID, true), nil
}

func (s *GenericResidentSession) forkLocked(newID string, checkpoint bool) *GenericResidentSession {
	cp := &GenericResidentSession{
		id:        newID,
		cfg:       s.cfg,
		contracts: s.contracts,
		banks:     make([]*genericStateBank, len(s.banks)),
		byID:      make(map[string]*genericStateBank, len(s.banks)),
		pos:       s.pos,
		prompt:    s.prompt,
	}
	if checkpoint {
		cp.ckValid = s.ckValid
		cp.ckPos = s.ckPos
		cp.ckHorizon = s.ckHorizon
		cp.ckPrompt = s.ckPrompt
	}
	for i, b := range s.banks {
		bc := b.clone(checkpoint)
		cp.banks[i] = bc
		cp.byID[bc.contract.ProducerID] = bc
	}
	return cp
}

func (s *GenericResidentSession) MemoryBytes() int64 {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	return s.memoryBytesLocked()
}

func (s *GenericResidentSession) memoryBytesLocked() int64 {
	return s.liveBytes(s.pos, false, nil, 0)
}

// liveBytes applies the pool's resident-state accounting to the given position
// and to the recurrent payload that will be installed by the pending operation.
func (s *GenericResidentSession) liveBytes(pos int, checkpoint bool, recurrent *genericStateBank, payloadBytes int) int64 {
	var total int64
	bpe := s.cfg.KVDType.BytesPerElement()
	for _, b := range s.banks {
		var bankBytes int64
		switch b.contract.CoordSystem {
		case modeldescriptor.CoordSystemTokenPosition:
			n := pos
			switch b.contract.EffectiveRetention.Kind {
			case modeldescriptor.RetentionWindow:
				n = min(n, b.contract.EffectiveRetention.WindowSize)
			case modeldescriptor.RetentionNewestOnly:
				n = min(n, 1)
			}
			bankBytes = kvTokenBytes(n, s.cfg.KVHeads, s.cfg.HeadDim, bpe)
		case modeldescriptor.CoordSystemWindowOffset:
			bankBytes = kvTokenBytes(b.cap, s.cfg.KVHeads, s.cfg.HeadDim, bpe)
		case modeldescriptor.CoordSystemRecurrentStep:
			n := len(b.state)
			if checkpoint {
				n = len(b.ckState)
			} else if b == recurrent {
				n = payloadBytes
			}
			bankBytes = int64(max(n, s.cfg.RecurrentStateBytes))
		case modeldescriptor.CoordSystemBlockIndex:
			bankBytes = kvTokenBytes(pos, 1, 1, 4)
		}
		total += min(bankBytes, math.MaxInt64-total)
	}
	return total
}

func (s *GenericResidentSession) checkBudgetLocked(bytes int64) error {
	p := s.pool
	if p != nil && p.maxBytes > 0 && p.sessions[s.id] == s && bytes > p.maxBytes-p.bytesLocked(s, nil) {
		return fmt.Errorf("generic session pool: session %q exceeds max_bytes %d", s.id, p.maxBytes)
	}
	return nil
}

// src is an immutable cached snapshot.
func (s *GenericResidentSession) hydrateFrom(src *GenericResidentSession) error {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	if s.execution != nil {
		return fmt.Errorf("%w: cannot restore a coordinate-only prefix into a live executor", ErrPrefixUnrecoverable)
	}
	if !reflect.DeepEqual(s.cfg, src.cfg) {
		return fmt.Errorf("%w: destination configuration differs from cached session", ErrPrefixUnrecoverable)
	}
	if err := s.checkBudgetLocked(src.memoryBytesLocked()); err != nil {
		return err
	}
	for i, sb := range src.banks {
		bc := sb.clone(false)
		s.banks[i] = bc
		s.byID[bc.contract.ProducerID] = bc
	}
	s.pos = src.pos
	s.prompt = src.prompt
	s.ckPrompt = [sha256.Size]byte{}
	s.ckValid = false
	s.ckPos = 0
	s.ckHorizon = 0
	return nil
}

func kvTokenBytes(tokens, kvHeads, headDim int, bytesPerElem float64) int64 {
	if tokens <= 0 {
		return 0
	}
	bytes := math.Ceil(float64(tokens) * 2.0 * float64(kvHeads) * float64(headDim) * bytesPerElem)
	if bytes >= float64(math.MaxInt64) {
		return math.MaxInt64
	}
	return int64(bytes)
}

type GenericSessionPoolStats struct {
	ActiveSessions int
	CachedPrefixes int
	TotalBytes     int64
	Hits           int64
	Misses         int64
}

type cachedPrefixEntry struct {
	tokens   []int
	snapshot *GenericResidentSession
}

type GenericSessionPool struct {
	mu          sync.Mutex
	cfg         GenericSessionConfig
	maxSessions int
	maxBytes    int64
	sessions    map[string]*GenericResidentSession
	prefixes    []cachedPrefixEntry
	hits        int64
	misses      int64
}

func NewGenericSessionPool(cfg GenericSessionConfig, maxSessions int, maxBytes int64) (*GenericSessionPool, error) {
	if maxSessions <= 0 {
		return nil, fmt.Errorf("generic session pool: max_sessions must be positive, got %d", maxSessions)
	}
	if maxBytes < 0 {
		return nil, fmt.Errorf("generic session pool: negative max_bytes %d", maxBytes)
	}
	cfg, err := normalizeGenericSessionConfig(cfg)
	if err != nil {
		return nil, err
	}
	return &GenericSessionPool{
		cfg:         cfg,
		maxSessions: maxSessions,
		maxBytes:    maxBytes,
		sessions:    make(map[string]*GenericResidentSession, maxSessions),
	}, nil
}

func (p *GenericSessionPool) Acquire(id string) (*GenericResidentSession, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return nil, fmt.Errorf("generic session pool: empty session id")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if existing, ok := p.sessions[id]; ok {
		return existing, nil
	}
	if len(p.sessions) >= p.maxSessions {
		return nil, fmt.Errorf("generic session pool: max_sessions %d reached", p.maxSessions)
	}
	s, err := NewGenericResidentSession(p.cfg)
	if err != nil {
		return nil, err
	}
	s.id = id
	if p.maxBytes > 0 && s.memoryBytesLocked() > p.maxBytes-p.bytesLocked(nil, nil) {
		return nil, fmt.Errorf("generic session pool: session %q exceeds max_bytes %d", id, p.maxBytes)
	}
	s.pool = p
	p.sessions[id] = s
	return s, nil
}

func (p *GenericSessionPool) Release(id string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.sessions, strings.TrimSpace(id))
}

func (p *GenericSessionPool) SavePrefix(tokens []int, s *GenericResidentSession) error {
	if s == nil {
		return fmt.Errorf("%w: nil session", ErrPrefixUnrecoverable)
	}
	snap, err := p.snapshotPrefix(tokens, s)
	if err != nil {
		return err
	}
	snapBytes := snap.memoryBytesLocked()

	p.mu.Lock()
	defer p.mu.Unlock()

	for i := range p.prefixes {
		entry := &p.prefixes[i]
		if slices.Equal(entry.tokens, tokens) {
			if p.maxBytes > 0 && snapBytes > p.maxBytes-p.bytesLocked(nil, entry.snapshot) {
				return fmt.Errorf("generic session pool: prefix snapshot (%d bytes) exceeds max_bytes %d", snapBytes, p.maxBytes)
			}
			entry.snapshot = snap
			return nil
		}
	}
	if p.maxBytes > 0 {
		if snapBytes > p.maxBytes-p.activeBytesLocked(nil) {
			return fmt.Errorf("generic session pool: prefix snapshot (%d bytes) exceeds max_bytes %d", snapBytes, p.maxBytes)
		}
		remaining := p.bytesLocked(nil, nil)
		for snapBytes > p.maxBytes-remaining {
			remaining -= p.prefixes[0].snapshot.memoryBytesLocked()
			p.prefixes[0] = cachedPrefixEntry{}
			p.prefixes = p.prefixes[1:]
		}
	}
	p.prefixes = append(p.prefixes, cachedPrefixEntry{
		tokens:   slices.Clone(tokens),
		snapshot: snap,
	})
	return nil
}

func (p *GenericSessionPool) snapshotPrefix(tokens []int, s *GenericResidentSession) (*GenericResidentSession, error) {
	mu := s.mutex()
	mu.Lock()
	defer mu.Unlock()
	if len(tokens) == 0 || s.pos == 0 {
		return nil, fmt.Errorf("%w: empty prefix", ErrPrefixUnrecoverable)
	}
	if len(tokens) != s.pos {
		return nil, fmt.Errorf("%w: token length %d does not match session pos %d", ErrPrefixUnrecoverable, len(tokens), s.pos)
	}
	if !reflect.DeepEqual(p.cfg, s.cfg) {
		return nil, fmt.Errorf("%w: source configuration differs from pool configuration", ErrPrefixUnrecoverable)
	}
	if extendGenericPrompt([sha256.Size]byte{}, tokens) != s.prompt {
		return nil, fmt.Errorf("%w: tokens differ from the session prompt", ErrPrefixUnrecoverable)
	}
	for _, b := range s.banks {
		switch b.contract.RecoverabilityKind {
		case modeldescriptor.RecoverabilityCompleteHistory, modeldescriptor.RecoverabilitySnapshotOnly:
		case modeldescriptor.RecoverabilityClosedBlockBoundary:
			bs := b.blockSize
			if bs <= 0 {
				bs = 1
			}
			if s.pos%bs != 0 {
				return nil, fmt.Errorf("%w: %w: producer %q pos %d not aligned to block_size %d", ErrPrefixUnrecoverable, ErrUnalignedBlockBoundary, b.contract.ProducerID, s.pos, bs)
			}
		default:
			return nil, fmt.Errorf("%w: producer %q has unsupported recoverability %q", ErrPrefixUnrecoverable, b.contract.ProducerID, b.contract.RecoverabilityKind)
		}
	}
	return s.forkLocked("prefix-cache", false), nil
}

func (p *GenericSessionPool) MatchPrefix(tokens []int) (matchedLen int, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	idx := p.bestPrefixIndexLocked(tokens)
	if idx < 0 {
		return 0, false
	}
	return len(p.prefixes[idx].tokens), true
}

func (p *GenericSessionPool) RestorePrefix(tokens []int, dst *GenericResidentSession) (matchedLen int, err error) {
	if dst == nil {
		return 0, fmt.Errorf("generic session pool: nil destination session")
	}
	p.mu.Lock()
	idx := p.bestPrefixIndexLocked(tokens)
	if idx < 0 {
		p.misses++
		p.mu.Unlock()
		return 0, nil
	}
	entry := p.prefixes[idx]
	p.mu.Unlock()

	// The destination may be owned by another pool. Hold only its lock
	// during hydration, using the immutable snapshot read above.
	err = dst.hydrateFrom(entry.snapshot)
	p.mu.Lock()
	defer p.mu.Unlock()
	if err != nil {
		p.misses++
		return 0, err
	}
	p.hits++
	return len(entry.tokens), nil
}

func (p *GenericSessionPool) Stats() GenericSessionPoolStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	return GenericSessionPoolStats{
		ActiveSessions: len(p.sessions),
		CachedPrefixes: len(p.prefixes),
		TotalBytes:     p.bytesLocked(nil, nil),
		Hits:           p.hits,
		Misses:         p.misses,
	}
}

func (p *GenericSessionPool) bestPrefixIndexLocked(tokens []int) int {
	bestIdx := -1
	bestLen := 0
	for i, e := range p.prefixes {
		n := len(e.tokens)
		if n > len(tokens) || n <= bestLen {
			continue
		}
		if slices.Equal(e.tokens, tokens[:n]) {
			bestIdx = i
			bestLen = n
		}
	}
	return bestIdx
}

func (p *GenericSessionPool) activeBytesLocked(exclude *GenericResidentSession) int64 {
	var total int64
	for _, s := range p.sessions {
		if s != exclude {
			total += min(s.memoryBytesLocked(), math.MaxInt64-total)
		}
	}
	return total
}

func (p *GenericSessionPool) bytesLocked(excludeSession, excludePrefix *GenericResidentSession) int64 {
	total := p.activeBytesLocked(excludeSession)
	for _, e := range p.prefixes {
		if e.snapshot != excludePrefix {
			total += min(e.snapshot.memoryBytesLocked(), math.MaxInt64-total)
		}
	}
	return total
}

func cloneStateContract(sc modeldescriptor.StateContract) modeldescriptor.StateContract {
	cp := sc
	cp.Consumers = slices.Clone(sc.Consumers)
	return cp
}

func cloneStateContracts(in []modeldescriptor.StateContract) []modeldescriptor.StateContract {
	if in == nil {
		return nil
	}
	out := make([]modeldescriptor.StateContract, len(in))
	for i, sc := range in {
		out[i] = cloneStateContract(sc)
	}
	return out
}
