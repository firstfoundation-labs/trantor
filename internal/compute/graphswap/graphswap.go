package graphswap

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
)

type ModuleHandle uintptr
type FenceHandle uintptr
type StreamHandle uintptr

type Route uint8

const (
	RouteNone Route = iota
	RouteRegionIn
	RouteWorkspace
	RouteRegionOut
	RouteRegionMid
)

type PatchOp struct {
	Region         string
	Layer          int32
	SubSlot        uint32
	Enable         bool
	Image          []byte
	Entry          string
	Grid           [3]uint32
	Block          [3]uint32
	SharedMemBytes uint32
	InRoute        Route
	OutRoute       Route
}

type ResolvedOp struct {
	RegionID       uint32
	Layer          int32
	SubSlot        uint32
	Enable         bool
	Func           uintptr
	Grid           [3]uint32
	Block          [3]uint32
	SharedMemBytes uint32
	InRoute        Route
	OutRoute       Route
}

type Parity struct {
	GreedyTokensMatched int
	GreedyTokensTotal   int
	MaxKL               float64
}

type Metrics struct {
	P50Micros float64
	P95Micros float64
}

type Driver interface {
	LoadModule(image []byte, entry string, threads, dynSmem uint32) (ModuleHandle, uintptr, error)
	UnloadModule(ModuleHandle) error
	CloneBank(bucket, from, to int) error
	ApplyShadow(bucket, bank int, ops []ResolvedOp) error
	ProbeShadow(ctx context.Context, bank int, probes []string, maxKL float64) (Parity, Metrics, error)
	LaunchBank(bucket, bank int, stream StreamHandle) error
	RecordFence(StreamHandle) (FenceHandle, error)
	FenceDone(FenceHandle) bool
	DestroyFence(FenceHandle)
}

type Epoch struct {
	Generation uint64
	Bank       int
	Digest     string
	Metrics    Metrics
	Modules    []ModuleHandle
}

type retiredEpoch struct {
	epoch *Epoch
	fence FenceHandle
}

var ErrStaged = errors.New("graphswap")

type Manager struct {
	active  atomic.Pointer[Epoch]
	prev    *Epoch
	serveMu sync.RWMutex
	stageMu sync.Mutex

	driver  Driver
	regions map[string]uint32
	buckets []int
	stream  StreamHandle
	retired []retiredEpoch
}

func New(d Driver, regions map[string]uint32, buckets []int, stream StreamHandle, base Metrics) *Manager {
	m := &Manager{driver: d, regions: regions, buckets: append([]int(nil), buckets...), stream: stream}
	m.active.Store(&Epoch{Generation: 1, Digest: "genesis", Metrics: base})
	return m
}

func (m *Manager) Active() Epoch { return *m.active.Load() }

func (m *Manager) PrevGeneration() uint64 {
	m.serveMu.RLock()
	defer m.serveMu.RUnlock()
	if m.prev == nil {
		return 0
	}
	return m.prev.Generation
}

func (m *Manager) Launch(bucket int) (uint64, error) {
	m.serveMu.RLock()
	defer m.serveMu.RUnlock()
	ep := m.active.Load()
	if err := m.driver.LaunchBank(bucket, ep.Bank, m.stream); err != nil {
		return 0, err
	}
	return ep.Generation, nil
}

type Staged struct {
	m       *Manager
	bank    int
	digest  string
	modules []ModuleHandle
	parity  Parity
	metrics Metrics
	done    bool
}

func (s *Staged) Digest() string   { return s.digest }
func (s *Staged) Parity() Parity   { return s.parity }
func (s *Staged) Metrics() Metrics { return s.metrics }

func (m *Manager) Stage(ctx context.Context, ops []PatchOp, probes []string, maxKL float64) (*Staged, error) {
	m.stageMu.Lock()
	m.reapLocked()
	cur := m.active.Load()
	shadow := 1 - cur.Bank
	var loaded []ModuleHandle
	fail := func(err error) (*Staged, error) {
		m.unload(loaded)
		m.stageMu.Unlock()
		return nil, err
	}
	resolved := make([]ResolvedOp, 0, len(ops))
	h := sha256.New()
	for _, op := range ops {
		id, ok := m.regions[op.Region]
		if !ok {
			return fail(fmt.Errorf("%w: unknown region %q", ErrStaged, op.Region))
		}
		r := ResolvedOp{RegionID: id, Layer: op.Layer, SubSlot: op.SubSlot, Enable: op.Enable,
			Grid: op.Grid, Block: op.Block, SharedMemBytes: op.SharedMemBytes, InRoute: op.InRoute, OutRoute: op.OutRoute}
		var hdr [13]byte
		binary.LittleEndian.PutUint32(hdr[0:4], id)
		binary.LittleEndian.PutUint32(hdr[4:8], uint32(op.Layer))
		binary.LittleEndian.PutUint32(hdr[8:12], op.SubSlot)
		if op.Enable {
			hdr[12] = 1
		}
		h.Write(hdr[:])
		if op.Enable {
			if _, err := cubinelf.VerifyImageSlotABI(op.Image, op.Entry); err != nil {
				return fail(err)
			}
			threads := op.Block[0] * max1(op.Block[1]) * max1(op.Block[2])
			mod, fn, err := m.driver.LoadModule(op.Image, op.Entry, threads, op.SharedMemBytes)
			if err != nil {
				return fail(err)
			}
			loaded = append(loaded, mod)
			r.Func = fn
			sum := sha256.Sum256(op.Image)
			h.Write(sum[:])
		}
		resolved = append(resolved, r)
	}
	for _, b := range m.buckets {
		if err := m.driver.CloneBank(b, cur.Bank, shadow); err != nil {
			return fail(fmt.Errorf("%w: clone bucket %d: %v", ErrStaged, b, err))
		}
		if err := m.driver.ApplyShadow(b, shadow, resolved); err != nil {
			return fail(fmt.Errorf("%w: apply bucket %d: %v", ErrStaged, b, err))
		}
	}
	parity, metrics, err := m.driver.ProbeShadow(ctx, shadow, probes, maxKL)
	if err != nil {
		return fail(err)
	}
	return &Staged{m: m, bank: shadow, digest: hex.EncodeToString(h.Sum(nil)), modules: loaded, parity: parity, metrics: metrics}, nil
}

func (s *Staged) Activate() (uint64, error) {
	if s.done {
		return 0, fmt.Errorf("%w: staged bundle already finalized", ErrStaged)
	}
	s.done = true
	m := s.m
	defer m.stageMu.Unlock()
	m.serveMu.Lock()
	defer m.serveMu.Unlock()
	old := m.active.Load()
	next := &Epoch{Generation: old.Generation + 1, Bank: s.bank, Digest: s.digest, Metrics: s.metrics,
		Modules: append(append([]ModuleHandle(nil), old.Modules...), s.modules...)}
	if m.prev != nil {
		m.retireLocked(m.prev)
	}
	m.prev = old
	m.active.Store(next)
	return next.Generation, nil
}

func (s *Staged) Discard() {
	if s.done {
		return
	}
	s.done = true
	s.m.unload(s.modules)
	s.m.stageMu.Unlock()
}

func (m *Manager) Rollback() (uint64, error) {
	m.stageMu.Lock()
	defer m.stageMu.Unlock()
	m.serveMu.Lock()
	defer m.serveMu.Unlock()
	if m.prev == nil {
		return 0, fmt.Errorf("%w: no retained rollback bank", ErrStaged)
	}
	bad := m.active.Load()
	restored := &Epoch{Generation: bad.Generation + 1, Bank: m.prev.Bank, Digest: m.prev.Digest,
		Metrics: m.prev.Metrics, Modules: m.prev.Modules}
	m.retireLocked(bad)
	m.prev = nil
	m.active.Store(restored)
	return restored.Generation, nil
}

func (m *Manager) retireLocked(e *Epoch) {
	if f, err := m.driver.RecordFence(m.stream); err == nil {
		m.retired = append(m.retired, retiredEpoch{epoch: e, fence: f})
	}
}

func (m *Manager) Reap() {
	m.stageMu.Lock()
	defer m.stageMu.Unlock()
	m.reapLocked()
}

func (m *Manager) reapLocked() {
	live := map[ModuleHandle]struct{}{}
	for _, mod := range m.active.Load().Modules {
		live[mod] = struct{}{}
	}
	if m.prev != nil {
		for _, mod := range m.prev.Modules {
			live[mod] = struct{}{}
		}
	}
	var keep []retiredEpoch
	pending := map[ModuleHandle]struct{}{}
	for _, r := range m.retired {
		if !m.driver.FenceDone(r.fence) {
			keep = append(keep, r)
			for _, mod := range r.epoch.Modules {
				pending[mod] = struct{}{}
			}
		}
	}
	for _, r := range m.retired {
		if !m.driver.FenceDone(r.fence) {
			continue
		}
		m.driver.DestroyFence(r.fence)
		for _, mod := range r.epoch.Modules {
			_, inLive := live[mod]
			_, inPending := pending[mod]
			if !inLive && !inPending {
				_ = m.driver.UnloadModule(mod)
				live[mod] = struct{}{}
			}
		}
	}
	m.retired = keep
}

func (m *Manager) unload(mods []ModuleHandle) {
	for _, mod := range mods {
		_ = m.driver.UnloadModule(mod)
	}
}

func max1(v uint32) uint32 {
	if v == 0 {
		return 1
	}
	return v
}
