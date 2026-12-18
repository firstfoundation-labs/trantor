package modelengine

import (
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"
)

type SlabTier int

const (
	SlabTierHotVRAM SlabTier = iota
	SlabTierWarmPinnedDRAM
	SlabTierCoolDisk
	SlabTierColdZero
)

func (t SlabTier) String() string {
	switch t {
	case SlabTierHotVRAM:
		return "HOT_VRAM"
	case SlabTierWarmPinnedDRAM:
		return "WARM_PINNED_DRAM"
	case SlabTierCoolDisk:
		return "COOL_DISK"
	case SlabTierColdZero:
		return "COLD_ZERO"
	default:
		return fmt.Sprintf("UNKNOWN(%d)", int(t))
	}
}

func (t SlabTier) valid() bool {
	return t >= SlabTierHotVRAM && t <= SlabTierColdZero
}

const (
	DefaultPCIeBandwidthGiBS = 26.91
	slabBytesPerGiB          = 1024 * 1024 * 1024
)

var (
	ErrSlabPoolInvalidBudget     = errors.New("modelengine: slab pool budget must be non-negative and VRAM budget positive")
	ErrSlabPoolInvalidBandwidth  = errors.New("modelengine: slab pool PCIe bandwidth must be positive")
	ErrSlabPoolInvalidModel      = errors.New("modelengine: slab model id must be non-empty and size positive")
	ErrSlabPoolInvalidTier       = errors.New("modelengine: invalid slab tier")
	ErrSlabPoolInvalidTransition = errors.New("modelengine: invalid slab tier transition")
	ErrSlabPoolModelExists       = errors.New("modelengine: slab model already registered")
	ErrSlabPoolModelNotFound     = errors.New("modelengine: slab model not found")
	ErrSlabPoolBudgetExceeded    = errors.New("modelengine: slab tier budget exceeded")
	ErrSlabPoolPinnedModel       = errors.New("modelengine: cannot evict or sleep pinned or active slab model")
)

type TieredSlabPoolConfig struct {
	VRAMBudgetBytes       int64
	PinnedDRAMBudgetBytes int64
	PCIeBandwidthGiBS     float64
	Now                   func() time.Time
}

type SlabEntry struct {
	ID         string
	SizeBytes  int64
	Tier       SlabTier
	Pinned     bool
	Active     bool
	Priority   int
	LastUsedAt time.Time
	LastSeq    uint64
}

type SlabTierUsage struct {
	VRAMUsedBytes         int64
	VRAMBudgetBytes       int64
	PinnedDRAMUsedBytes   int64
	PinnedDRAMBudgetBytes int64
	CoolDiskUsedBytes     int64
	ColdZeroBytes         int64
}

type SlabPoolReceipt struct {
	Action              string
	ModelID             string
	FromTier            SlabTier
	ToTier              SlabTier
	EvictedIDs          []string
	EstimatedTransferMS float64
	Usage               SlabTierUsage
}

type TieredSlabPool struct {
	mu                    sync.Mutex
	vramBudgetBytes       int64
	pinnedDRAMBudgetBytes int64
	pcieBandwidthGiBS     float64
	now                   func() time.Time
	seq                   uint64
	entries               map[string]*SlabEntry
}

func NewTieredSlabPool(cfg TieredSlabPoolConfig) (*TieredSlabPool, error) {
	if cfg.VRAMBudgetBytes <= 0 || cfg.PinnedDRAMBudgetBytes < 0 {
		return nil, ErrSlabPoolInvalidBudget
	}
	bw := cfg.PCIeBandwidthGiBS
	if bw < 0 {
		return nil, ErrSlabPoolInvalidBandwidth
	}
	if bw == 0 {
		bw = DefaultPCIeBandwidthGiBS
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	return &TieredSlabPool{
		vramBudgetBytes:       cfg.VRAMBudgetBytes,
		pinnedDRAMBudgetBytes: cfg.PinnedDRAMBudgetBytes,
		pcieBandwidthGiBS:     bw,
		now:                   nowFn,
		entries:               make(map[string]*SlabEntry),
	}, nil
}

func (p *TieredSlabPool) EstimatePCIeTransferMS(sizeBytes int64) float64 {
	if sizeBytes <= 0 {
		return 0
	}
	return (float64(sizeBytes) / float64(slabBytesPerGiB)) / p.pcieBandwidthGiBS * 1000.0
}

func (p *TieredSlabPool) Register(id string, sizeBytes int64, tier SlabTier, pinned bool) (SlabPoolReceipt, error) {
	if id == "" || sizeBytes <= 0 {
		return SlabPoolReceipt{}, ErrSlabPoolInvalidModel
	}
	if !tier.valid() {
		return SlabPoolReceipt{}, ErrSlabPoolInvalidTier
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	if _, exists := p.entries[id]; exists {
		return SlabPoolReceipt{}, ErrSlabPoolModelExists
	}

	tx := p.beginTx()
	now := p.now()
	tx.seq++
	entry := &SlabEntry{
		ID:         id,
		SizeBytes:  sizeBytes,
		Tier:       SlabTierColdZero,
		Pinned:     pinned,
		LastUsedAt: now,
		LastSeq:    tx.seq,
	}
	tx.entries[id] = entry

	var evicted []string
	var transferBytes int64

	switch tier {
	case SlabTierHotVRAM:
		ev, xfer, err := tx.makeRoomInVRAM(sizeBytes, id)
		if err != nil {
			return SlabPoolReceipt{}, err
		}
		evicted = append(evicted, ev...)
		transferBytes += xfer
		entry.Tier = SlabTierHotVRAM
	case SlabTierWarmPinnedDRAM:
		ev, err := tx.makeRoomInDRAM(sizeBytes, id)
		if err != nil {
			return SlabPoolReceipt{}, err
		}
		evicted = append(evicted, ev...)
		entry.Tier = SlabTierWarmPinnedDRAM
	case SlabTierCoolDisk, SlabTierColdZero:
		entry.Tier = tier
	}

	p.commitTx(tx)
	return SlabPoolReceipt{
		Action:              "register",
		ModelID:             id,
		FromTier:            SlabTierColdZero,
		ToTier:              tier,
		EvictedIDs:          evicted,
		EstimatedTransferMS: p.EstimatePCIeTransferMS(transferBytes),
		Usage:               p.usageLocked(),
	}, nil
}

func (p *TieredSlabPool) Unregister(id string) (SlabPoolReceipt, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	entry, ok := p.entries[id]
	if !ok {
		return SlabPoolReceipt{}, ErrSlabPoolModelNotFound
	}
	if entry.Pinned || entry.Active {
		return SlabPoolReceipt{}, ErrSlabPoolPinnedModel
	}
	fromTier := entry.Tier
	delete(p.entries, id)
	return SlabPoolReceipt{
		Action:   "unregister",
		ModelID:  id,
		FromTier: fromTier,
		ToTier:   SlabTierColdZero,
		Usage:    p.usageLocked(),
	}, nil
}

func (p *TieredSlabPool) SetPinned(id string, pinned bool) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	entry, ok := p.entries[id]
	if !ok {
		return ErrSlabPoolModelNotFound
	}
	entry.Pinned = pinned
	return nil
}

func (p *TieredSlabPool) SetActive(id string, active bool) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	entry, ok := p.entries[id]
	if !ok {
		return ErrSlabPoolModelNotFound
	}
	entry.Active = active
	if active {
		p.touchEntryLocked(entry)
	}
	return nil
}

func (p *TieredSlabPool) SetPriority(id string, priority int) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	entry, ok := p.entries[id]
	if !ok {
		return ErrSlabPoolModelNotFound
	}
	entry.Priority = priority
	return nil
}

func (p *TieredSlabPool) Touch(id string) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	entry, ok := p.entries[id]
	if !ok {
		return ErrSlabPoolModelNotFound
	}
	p.touchEntryLocked(entry)
	return nil
}

func (p *TieredSlabPool) Sleep(id string, targetTier SlabTier) (SlabPoolReceipt, error) {
	if !targetTier.valid() {
		return SlabPoolReceipt{}, ErrSlabPoolInvalidTier
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	cur, ok := p.entries[id]
	if !ok {
		return SlabPoolReceipt{}, ErrSlabPoolModelNotFound
	}
	if targetTier < cur.Tier {
		return SlabPoolReceipt{}, ErrSlabPoolInvalidTransition
	}
	if targetTier == cur.Tier {
		return SlabPoolReceipt{
			Action:   "sleep",
			ModelID:  id,
			FromTier: cur.Tier,
			ToTier:   targetTier,
			Usage:    p.usageLocked(),
		}, nil
	}
	if cur.Pinned || cur.Active {
		return SlabPoolReceipt{}, ErrSlabPoolPinnedModel
	}

	tx := p.beginTx()
	entry := tx.entries[id]
	fromTier := entry.Tier

	var evicted []string
	var transferBytes int64

	if targetTier == SlabTierWarmPinnedDRAM {
		ev, err := tx.makeRoomInDRAM(entry.SizeBytes, id)
		if err != nil {
			return SlabPoolReceipt{}, err
		}
		evicted = append(evicted, ev...)
	}

	if fromTier == SlabTierHotVRAM && (targetTier == SlabTierWarmPinnedDRAM || targetTier == SlabTierCoolDisk) {
		transferBytes += entry.SizeBytes
	}

	entry.Tier = targetTier
	p.commitTx(tx)

	return SlabPoolReceipt{
		Action:              "sleep",
		ModelID:             id,
		FromTier:            fromTier,
		ToTier:              targetTier,
		EvictedIDs:          evicted,
		EstimatedTransferMS: p.EstimatePCIeTransferMS(transferBytes),
		Usage:               p.usageLocked(),
	}, nil
}

func (p *TieredSlabPool) Wake(id string) (SlabPoolReceipt, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	cur, ok := p.entries[id]
	if !ok {
		return SlabPoolReceipt{}, ErrSlabPoolModelNotFound
	}
	if cur.Tier == SlabTierHotVRAM {
		p.touchEntryLocked(cur)
		return SlabPoolReceipt{
			Action:   "wake",
			ModelID:  id,
			FromTier: SlabTierHotVRAM,
			ToTier:   SlabTierHotVRAM,
			Usage:    p.usageLocked(),
		}, nil
	}

	tx := p.beginTx()
	entry := tx.entries[id]
	fromTier := entry.Tier

	entry.Tier = SlabTierColdZero
	evicted, xferBytes, err := tx.makeRoomInVRAM(entry.SizeBytes, id)
	if err != nil {
		return SlabPoolReceipt{}, err
	}
	entry.Tier = SlabTierHotVRAM
	tx.touchEntry(entry)

	xferBytes += entry.SizeBytes
	p.commitTx(tx)

	return SlabPoolReceipt{
		Action:              "wake",
		ModelID:             id,
		FromTier:            fromTier,
		ToTier:              SlabTierHotVRAM,
		EvictedIDs:          evicted,
		EstimatedTransferMS: p.EstimatePCIeTransferMS(xferBytes),
		Usage:               p.usageLocked(),
	}, nil
}

func (p *TieredSlabPool) Switch(fromID, toID string) (SlabPoolReceipt, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if _, ok := p.entries[fromID]; !ok {
		return SlabPoolReceipt{}, ErrSlabPoolModelNotFound
	}
	if _, ok := p.entries[toID]; !ok {
		return SlabPoolReceipt{}, ErrSlabPoolModelNotFound
	}

	tx := p.beginTx()
	fromEntry := tx.entries[fromID]
	toEntry := tx.entries[toID]
	origToTier := toEntry.Tier

	if fromID == toID {
		var evicted []string
		var xferBytes int64
		if toEntry.Tier != SlabTierHotVRAM {
			toEntry.Tier = SlabTierColdZero
			ev, xfer, err := tx.makeRoomInVRAM(toEntry.SizeBytes, toID)
			if err != nil {
				return SlabPoolReceipt{}, err
			}
			evicted = append(evicted, ev...)
			xferBytes += xfer + toEntry.SizeBytes
			toEntry.Tier = SlabTierHotVRAM
		}
		toEntry.Active = true
		tx.touchEntry(toEntry)
		p.commitTx(tx)
		return SlabPoolReceipt{
			Action:              "switch",
			ModelID:             toID,
			FromTier:            origToTier,
			ToTier:              SlabTierHotVRAM,
			EvictedIDs:          evicted,
			EstimatedTransferMS: p.EstimatePCIeTransferMS(xferBytes),
			Usage:               p.usageLocked(),
		}, nil
	}

	var evicted []string
	var xferBytes int64

	fromEntry.Active = false
	if fromEntry.Tier == SlabTierHotVRAM && !fromEntry.Pinned {
		toEntryPrevTier := toEntry.Tier
		if toEntryPrevTier == SlabTierWarmPinnedDRAM {
			toEntry.Tier = SlabTierColdZero
		}
		ev, xfer := tx.demoteFromVRAM(fromEntry, toID)
		evicted = append(evicted, fromEntry.ID)
		evicted = append(evicted, ev...)
		xferBytes += xfer
		if toEntryPrevTier == SlabTierWarmPinnedDRAM {
			toEntry.Tier = toEntryPrevTier
		}
	}

	if toEntry.Tier != SlabTierHotVRAM {
		toEntry.Tier = SlabTierColdZero
		ev, xfer, err := tx.makeRoomInVRAM(toEntry.SizeBytes, toID)
		if err != nil {
			return SlabPoolReceipt{}, err
		}
		evicted = append(evicted, ev...)
		xferBytes += xfer + toEntry.SizeBytes
		toEntry.Tier = SlabTierHotVRAM
	}

	toEntry.Active = true
	tx.touchEntry(toEntry)
	p.commitTx(tx)

	return SlabPoolReceipt{
		Action:              "switch",
		ModelID:             toID,
		FromTier:            origToTier,
		ToTier:              SlabTierHotVRAM,
		EvictedIDs:          evicted,
		EstimatedTransferMS: p.EstimatePCIeTransferMS(xferBytes),
		Usage:               p.usageLocked(),
	}, nil
}

func (p *TieredSlabPool) Usage() SlabTierUsage {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.usageLocked()
}

func (p *TieredSlabPool) Entry(id string) (SlabEntry, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	e, ok := p.entries[id]
	if !ok {
		return SlabEntry{}, false
	}
	return *e, true
}

func (p *TieredSlabPool) Snapshot() []SlabEntry {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]SlabEntry, 0, len(p.entries))
	for _, e := range p.entries {
		out = append(out, *e)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].ID < out[j].ID
	})
	return out
}

func (p *TieredSlabPool) touchEntryLocked(e *SlabEntry) {
	p.seq++
	e.LastUsedAt = p.now()
	e.LastSeq = p.seq
}

func (p *TieredSlabPool) usageLocked() SlabTierUsage {
	u := SlabTierUsage{
		VRAMBudgetBytes:       p.vramBudgetBytes,
		PinnedDRAMBudgetBytes: p.pinnedDRAMBudgetBytes,
	}
	for _, e := range p.entries {
		switch e.Tier {
		case SlabTierHotVRAM:
			u.VRAMUsedBytes += e.SizeBytes
		case SlabTierWarmPinnedDRAM:
			u.PinnedDRAMUsedBytes += e.SizeBytes
		case SlabTierCoolDisk:
			u.CoolDiskUsedBytes += e.SizeBytes
		case SlabTierColdZero:
			u.ColdZeroBytes += e.SizeBytes
		}
	}
	return u
}

type slabPoolTx struct {
	vramBudgetBytes       int64
	pinnedDRAMBudgetBytes int64
	now                   func() time.Time
	seq                   uint64
	entries               map[string]*SlabEntry
}

func (p *TieredSlabPool) beginTx() *slabPoolTx {
	cloned := make(map[string]*SlabEntry, len(p.entries))
	for k, v := range p.entries {
		cp := *v
		cloned[k] = &cp
	}
	return &slabPoolTx{
		vramBudgetBytes:       p.vramBudgetBytes,
		pinnedDRAMBudgetBytes: p.pinnedDRAMBudgetBytes,
		now:                   p.now,
		seq:                   p.seq,
		entries:               cloned,
	}
}

func (p *TieredSlabPool) commitTx(tx *slabPoolTx) {
	p.seq = tx.seq
	p.entries = tx.entries
}

func (tx *slabPoolTx) touchEntry(e *SlabEntry) {
	tx.seq++
	e.LastUsedAt = tx.now()
	e.LastSeq = tx.seq
}

func (tx *slabPoolTx) tierUsed(tier SlabTier) int64 {
	var total int64
	for _, e := range tx.entries {
		if e.Tier == tier {
			total += e.SizeBytes
		}
	}
	return total
}

func (tx *slabPoolTx) evictableCandidates(tier SlabTier, excludeID string) []*SlabEntry {
	var cands []*SlabEntry
	for _, e := range tx.entries {
		if e.Tier != tier || e.ID == excludeID || e.Pinned || e.Active {
			continue
		}
		cands = append(cands, e)
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].Priority != cands[j].Priority {
			return cands[i].Priority < cands[j].Priority
		}
		if !cands[i].LastUsedAt.Equal(cands[j].LastUsedAt) {
			return cands[i].LastUsedAt.Before(cands[j].LastUsedAt)
		}
		return cands[i].LastSeq < cands[j].LastSeq
	})
	return cands
}

func (tx *slabPoolTx) makeRoomInDRAM(needBytes int64, excludeID string) ([]string, error) {
	if needBytes > tx.pinnedDRAMBudgetBytes {
		return nil, ErrSlabPoolBudgetExceeded
	}
	used := tx.tierUsed(SlabTierWarmPinnedDRAM)
	if used+needBytes <= tx.pinnedDRAMBudgetBytes {
		return nil, nil
	}
	cands := tx.evictableCandidates(SlabTierWarmPinnedDRAM, excludeID)
	var reclaimable int64
	for _, c := range cands {
		reclaimable += c.SizeBytes
	}
	if used-reclaimable+needBytes > tx.pinnedDRAMBudgetBytes {
		return nil, ErrSlabPoolBudgetExceeded
	}
	var evicted []string
	for _, c := range cands {
		c.Tier = SlabTierCoolDisk
		used -= c.SizeBytes
		evicted = append(evicted, c.ID)
		if used+needBytes <= tx.pinnedDRAMBudgetBytes {
			return evicted, nil
		}
	}
	return nil, ErrSlabPoolBudgetExceeded
}

func (tx *slabPoolTx) demoteFromVRAM(victim *SlabEntry, excludeID string) ([]string, int64) {
	ev, err := tx.makeRoomInDRAM(victim.SizeBytes, excludeID)
	if err == nil {
		victim.Tier = SlabTierWarmPinnedDRAM
		return ev, victim.SizeBytes
	}
	victim.Tier = SlabTierCoolDisk
	return nil, victim.SizeBytes
}

func (tx *slabPoolTx) makeRoomInVRAM(needBytes int64, excludeID string) ([]string, int64, error) {
	if needBytes > tx.vramBudgetBytes {
		return nil, 0, ErrSlabPoolBudgetExceeded
	}
	used := tx.tierUsed(SlabTierHotVRAM)
	if used+needBytes <= tx.vramBudgetBytes {
		return nil, 0, nil
	}
	cands := tx.evictableCandidates(SlabTierHotVRAM, excludeID)
	var evicted []string
	var xferBytes int64
	for _, c := range cands {
		dramEv, xfer := tx.demoteFromVRAM(c, excludeID)
		used -= c.SizeBytes
		evicted = append(evicted, c.ID)
		evicted = append(evicted, dramEv...)
		xferBytes += xfer
		if used+needBytes <= tx.vramBudgetBytes {
			return evicted, xferBytes, nil
		}
	}
	return nil, 0, ErrSlabPoolBudgetExceeded
}
