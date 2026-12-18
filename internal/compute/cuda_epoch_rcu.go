package compute

import (
	"sync"
	"sync/atomic"

	"firstfoundation.si/trantor/internal/compute/graphswap"
)

const (
	cudaEpochRCUDefaultBucket = 1
	cudaHRArgPackBase         = 1024
	StudySwapGateSchemaV1     = "trantor.tir/study-swapgate/v1"
)

type SwapGateDecision struct {
	Schema               string `json:"schema,omitempty"`
	ABIIdentical         bool   `json:"abi_identical"`
	StaticSMEMDeltaBytes int    `json:"static_smem_delta_bytes"`
}

func (s SwapGateDecision) AllowsInPlaceGraphExec() bool {
	return s.ABIIdentical && s.StaticSMEMDeltaBytes <= 0
}

var (
	cudaEpochRCUBuckets = []int{1, 4, 8, 16}

	cudaHREpochRCUMu   sync.RWMutex
	cudaHREpochRCURing *graphswap.EpochRCURing
)

type cudaEpochRCUHooks struct {
	graphReset   func()
	eventCreate  func() (uintptr, error)
	eventReady   func(event uintptr) bool
	eventDestroy func(event uintptr)
	moduleUnload func(mod uintptr) error
}

type cudaEpochRCUStats struct {
	SetParams      uint64
	InPlaceUpdates uint64
	Launches       uint64
	Resets         uint64
	Reaped         uint64
}

type cudaEpochRCUDriver struct {
	mu           sync.Mutex
	hooks        cudaEpochRCUHooks
	pendingReset map[int]bool
	activeBank   map[int]int
	slotParams   map[int]graphswap.EpochKernelNodeParams
	events       map[uintptr]uint64
	nextEvent    atomic.Uintptr
	fenceGen     atomic.Uint64
	stats        cudaEpochRCUStats
}

func newCUDAEpochRCUDriver(hooks cudaEpochRCUHooks) *cudaEpochRCUDriver {
	return &cudaEpochRCUDriver{
		hooks:        hooks,
		pendingReset: make(map[int]bool),
		activeBank:   make(map[int]int),
		slotParams:   make(map[int]graphswap.EpochKernelNodeParams),
		events:       make(map[uintptr]uint64),
	}
}

func (d *cudaEpochRCUDriver) GraphExecKernelNodeSetParams(bucket, bank int, params graphswap.EpochKernelNodeParams) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.slotParams[params.Slot] = params
	d.activeBank[bucket] = bank
	if params.ABIIdentical && params.StaticSMEMDeltaBytes <= 0 {
		d.stats.InPlaceUpdates++
	} else {
		d.pendingReset[bucket] = true
	}
	d.stats.SetParams++
	return nil
}

func (d *cudaEpochRCUDriver) GraphLaunch(bucket, bank int, _ uintptr) error {
	d.mu.Lock()
	needsReset := d.pendingReset[bucket]
	if needsReset {
		d.pendingReset[bucket] = false
		d.stats.Resets++
	}
	d.activeBank[bucket] = bank
	d.stats.Launches++
	resetFn := d.hooks.graphReset
	d.mu.Unlock()

	if needsReset && resetFn != nil {
		resetFn()
	}
	d.fenceGen.Add(1)
	return nil
}

func (d *cudaEpochRCUDriver) RecordFenceEvent(_ uintptr) (uintptr, error) {
	if d.hooks.eventCreate != nil {
		return d.hooks.eventCreate()
	}
	ev := d.nextEvent.Add(1)
	d.mu.Lock()
	d.events[ev] = d.fenceGen.Load()
	d.mu.Unlock()
	return ev, nil
}

func (d *cudaEpochRCUDriver) EventQueryReady(event uintptr) bool {
	if d.hooks.eventReady != nil {
		return d.hooks.eventReady(event)
	}
	d.mu.Lock()
	recordedGen, ok := d.events[event]
	d.mu.Unlock()
	if !ok {
		return true
	}
	return d.fenceGen.Load() > recordedGen
}

func (d *cudaEpochRCUDriver) DestroyEvent(event uintptr) {
	if d.hooks.eventDestroy != nil {
		d.hooks.eventDestroy(event)
		return
	}
	d.mu.Lock()
	delete(d.events, event)
	d.mu.Unlock()
}

func (d *cudaEpochRCUDriver) ModuleUnload(mod uintptr) error {
	if mod == 0 {
		return nil
	}
	if d.hooks.moduleUnload != nil {
		if err := d.hooks.moduleUnload(mod); err != nil {
			return err
		}
	}
	d.mu.Lock()
	d.stats.Reaped++
	d.mu.Unlock()
	return nil
}

func (d *cudaEpochRCUDriver) MarkFenceCompleted() {
	d.fenceGen.Add(1)
}

func (d *cudaEpochRCUDriver) Stats() cudaEpochRCUStats {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.stats
}

func AttachCUDAHotReloadEpochRCU(ring *graphswap.EpochRCURing) {
	cudaHREpochRCUMu.Lock()
	cudaHREpochRCURing = ring
	cudaHREpochRCUMu.Unlock()
}

func initCUDAEpochRCU(hooks cudaEpochRCUHooks) (*graphswap.EpochRCURing, *cudaEpochRCUDriver, error) {
	driver := newCUDAEpochRCUDriver(hooks)
	ring, err := graphswap.NewEpochRCURing(driver, cudaEpochRCUBuckets)
	if err != nil {
		return nil, nil, err
	}
	AttachCUDAHotReloadEpochRCU(ring)
	return ring, driver, nil
}

func publishHotReloadEpochRCU(slot int, blockDim, sharedMem int) bool {
	return publishHotReloadEpochRCUWithSwapGate(slot, blockDim, sharedMem, SwapGateDecision{})
}

func publishHotReloadEpochRCUWithSwapGate(slot int, blockDim, sharedMem int, gate SwapGateDecision) bool {
	cudaHREpochRCUMu.RLock()
	ring := cudaHREpochRCURing
	cudaHREpochRCUMu.RUnlock()
	if ring == nil {
		return false
	}
	ring.Publish(graphswap.EpochKernelNodeParams{
		Slot:                 slot,
		Block:                [3]uint32{uint32(max(1, blockDim)), 1, 1},
		SharedMemBytes:       uint32(max(0, sharedMem)),
		ABIIdentical:         gate.ABIIdentical,
		StaticSMEMDeltaBytes: gate.StaticSMEMDeltaBytes,
	})
	ring.ReapDeferred()
	return true
}

func reconcileCUDAHotReloadEpochRCU(bucket int) (graphswap.EpochLaunchReceipt, bool, error) {
	cudaHREpochRCUMu.RLock()
	ring := cudaHREpochRCURing
	cudaHREpochRCUMu.RUnlock()
	if ring == nil {
		return graphswap.EpochLaunchReceipt{}, false, nil
	}
	rec, err := ring.TouchAndLaunch(bucket, 0)
	return rec, true, err
}

func reapCUDAHotReloadEpochRCU() int {
	cudaHREpochRCUMu.RLock()
	ring := cudaHREpochRCURing
	cudaHREpochRCUMu.RUnlock()
	if ring == nil {
		return 0
	}
	return ring.ReapDeferred()
}
