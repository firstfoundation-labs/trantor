package graphswap

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
)

var (
	ErrEpochRCUUnknownBucket = errors.New("graphswap: unknown epoch-RCU bucket")
	ErrEpochRCUDriverNil     = errors.New("graphswap: nil epoch-RCU driver")
)

type EpochKernelNodeParams struct {
	Slot                 int
	Func                 uintptr
	Module               uintptr
	Grid                 [3]uint32
	Block                [3]uint32
	SharedMemBytes       uint32
	ABIIdentical         bool
	StaticSMEMDeltaBytes int
}

type EpochRCUDriver interface {
	GraphExecKernelNodeSetParams(bucket, bank int, params EpochKernelNodeParams) error
	GraphLaunch(bucket, bank int, stream uintptr) error
	RecordFenceEvent(stream uintptr) (uintptr, error)
	EventQueryReady(event uintptr) bool
	DestroyEvent(event uintptr)
	ModuleUnload(mod uintptr) error
}

type bucketRCUState struct {
	mu           sync.Mutex
	activeBank   int
	appliedEpoch uint64
	activeMods   map[int]uintptr
}

type retiredModule struct {
	module uintptr
	event  uintptr
}

type EpochLaunchReceipt struct {
	Bucket      int    `json:"bucket"`
	Bank        int    `json:"bank"`
	Epoch       uint64 `json:"epoch"`
	LazySwapped bool   `json:"lazy_swapped"`
	ReapedMods  int    `json:"reaped_mods"`
}

type EpochRCURing struct {
	driver      EpochRCUDriver
	globalEpoch atomic.Uint64

	specMu     sync.RWMutex
	latestSpec map[int]EpochKernelNodeParams
	slotEpoch  map[int]uint64

	buckets map[int]*bucketRCUState

	retireMu sync.Mutex
	retired  []retiredModule
}

func NewEpochRCURing(driver EpochRCUDriver, buckets []int) (*EpochRCURing, error) {
	if driver == nil {
		return nil, ErrEpochRCUDriverNil
	}
	r := &EpochRCURing{
		driver:     driver,
		latestSpec: make(map[int]EpochKernelNodeParams),
		slotEpoch:  make(map[int]uint64),
		buckets:    make(map[int]*bucketRCUState, len(buckets)),
	}
	for _, b := range buckets {
		r.buckets[b] = &bucketRCUState{
			activeBank: 0,
			activeMods: make(map[int]uintptr),
		}
	}
	return r, nil
}

func (r *EpochRCURing) GlobalEpoch() uint64 {
	return r.globalEpoch.Load()
}

func (r *EpochRCURing) Publish(params EpochKernelNodeParams) uint64 {
	r.specMu.Lock()
	next := r.globalEpoch.Add(1)
	r.latestSpec[params.Slot] = params
	r.slotEpoch[params.Slot] = next
	r.specMu.Unlock()
	return next
}

func (r *EpochRCURing) TouchAndLaunch(bucket int, stream uintptr) (EpochLaunchReceipt, error) {
	st, ok := r.buckets[bucket]
	if !ok {
		return EpochLaunchReceipt{}, fmt.Errorf("%w: %d", ErrEpochRCUUnknownBucket, bucket)
	}

	st.mu.Lock()
	defer st.mu.Unlock()

	targetEpoch := r.globalEpoch.Load()
	lazySwapped := false
	var modsToRetire []uintptr

	if st.appliedEpoch < targetEpoch {
		shadowBank := 1 - st.activeBank
		r.specMu.RLock()
		specs := make([]EpochKernelNodeParams, 0, len(r.latestSpec))
		for slot, sp := range r.latestSpec {
			if r.slotEpoch[slot] > st.appliedEpoch {
				specs = append(specs, sp)
			}
		}
		r.specMu.RUnlock()

		for _, sp := range specs {
			if err := r.driver.GraphExecKernelNodeSetParams(bucket, shadowBank, sp); err != nil {
				return EpochLaunchReceipt{}, err
			}
			if prevMod, existed := st.activeMods[sp.Slot]; existed && prevMod != 0 && prevMod != sp.Module {
				modsToRetire = append(modsToRetire, prevMod)
			}
			st.activeMods[sp.Slot] = sp.Module
		}
		st.activeBank = shadowBank
		st.appliedEpoch = targetEpoch
		lazySwapped = true
	}

	if err := r.driver.GraphLaunch(bucket, st.activeBank, stream); err != nil {
		return EpochLaunchReceipt{}, err
	}

	if len(modsToRetire) > 0 {
		if ev, err := r.driver.RecordFenceEvent(stream); err == nil {
			r.retireMu.Lock()
			for _, mod := range modsToRetire {
				r.retired = append(r.retired, retiredModule{module: mod, event: ev})
			}
			r.retireMu.Unlock()
		}
	}

	reaped := r.ReapDeferred()
	return EpochLaunchReceipt{
		Bucket:      bucket,
		Bank:        st.activeBank,
		Epoch:       st.appliedEpoch,
		LazySwapped: lazySwapped,
		ReapedMods:  reaped,
	}, nil
}

func (r *EpochRCURing) ReapDeferred() int {
	live := r.collectLiveModules()

	r.retireMu.Lock()
	defer r.retireMu.Unlock()
	if len(r.retired) == 0 {
		return 0
	}

	var keep []retiredModule
	unloaded := make(map[uintptr]struct{})
	destroyedEvents := make(map[uintptr]struct{})
	reaped := 0

	for _, item := range r.retired {
		if !r.driver.EventQueryReady(item.event) {
			keep = append(keep, item)
			continue
		}
		if _, done := destroyedEvents[item.event]; !done {
			r.driver.DestroyEvent(item.event)
			destroyedEvents[item.event] = struct{}{}
		}
		if _, stillLive := live[item.module]; stillLive {
			continue
		}
		if _, already := unloaded[item.module]; already {
			continue
		}
		if err := r.driver.ModuleUnload(item.module); err == nil {
			unloaded[item.module] = struct{}{}
			reaped++
		}
	}
	r.retired = keep
	return reaped
}

func (r *EpochRCURing) PendingRetiredCount() int {
	r.retireMu.Lock()
	defer r.retireMu.Unlock()
	return len(r.retired)
}

func (r *EpochRCURing) collectLiveModules() map[uintptr]struct{} {
	live := make(map[uintptr]struct{})
	r.specMu.RLock()
	for _, sp := range r.latestSpec {
		if sp.Module != 0 {
			live[sp.Module] = struct{}{}
		}
	}
	r.specMu.RUnlock()
	return live
}
