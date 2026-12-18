package v41offload

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
)

type TokenExpertBatch struct {
	TokenIdx int
	Experts  []int32
}

type ExpertPayload struct {
	Key     ExpertKey
	Meta    ExpertCatalogEntry
	Packed  []byte
	GateRaw []byte
	UpRaw   []byte
	DownRaw []byte
}

func buildExpertPayload(meta ExpertCatalogEntry, packed []byte) ExpertPayload {
	return ExpertPayload{
		Key:     meta.Key,
		Meta:    meta,
		Packed:  packed[:meta.PackedBytes],
		GateRaw: packed[meta.GatePackOffset : meta.GatePackOffset+meta.Gate.Span.ByteLen],
		UpRaw:   packed[meta.UpPackOffset : meta.UpPackOffset+meta.Up.Span.ByteLen],
		DownRaw: packed[meta.DownPackOffset : meta.DownPackOffset+meta.Down.Span.ByteLen],
	}
}

type MoELayerCallbacks struct {
	RunL1GPU         func(ctx context.Context, ref ExpertSlotRef, tokens []int) error
	UploadL2ToL1     func(ctx context.Context, slotID int32, deviceOffset int64, payload ExpertPayload) error
	RunL2CPU         func(ctx context.Context, ref ExpertSlotRef, payload ExpertPayload, tokens []int) error
	PredictNextLayer func(layer int32) (nextLayer int32, expertIDs []int32)
}

type TieredExpertControllerConfig struct {
	Catalog           *GGUFShardCatalog
	L1                *L1LRU
	L1BudgetBytes     int64
	L1MaxBudgetBytes  int64
	L1SlotBaseOffset  int64
	L2BudgetBytes     int64
	L2MaxBudgetBytes  int64
	EngramBudgetBytes int64
	EngramMaxBytes    int64
	SplitConfig       SplitPlannerConfig
	NVMeQueueDepth    int
	PrefetchQueue     int
	PrefetchWorkers   int
	RequireDirectIO   bool
	AllowFallback     bool
	AsyncL1Promote    bool
}

type RuntimeControllerConfig = TieredExpertControllerConfig

type ControllerTelemetry struct {
	L1Hits           uint64
	L2GPUHits        uint64
	L2CPUHits        uint64
	L3NVMeReads      uint64
	NVMeBytes        uint64
	EngramHits       uint64
	EngramNVMeReads  uint64
	PeakL1Bytes      int64
	PeakL2Bytes      int64
	LayersExecuted   uint64
	BatchDedupSaved  uint64
	AsyncL1Promotes  uint64
	PrefetchEnqueued uint64
	PrefetchCanceled uint64
	DirectIOActive   bool
}

type directIOJob struct {
	ctx  context.Context
	fn   func(ctx context.Context, scratch []byte) ([]byte, error)
	err  *error
	done *sync.WaitGroup
}

type TieredExpertController struct {
	catalog        *GGUFShardCatalog
	l1             *L1LRU
	l2             *L2Cache
	planner        *SplitPlanner
	prefetcher     *LookaheadPrefetcher
	engramCache    *EngramNVMeCache
	shardFiles     []*os.File
	directActive   bool
	asyncL1Promote atomic.Bool
	tuningGen      atomic.Uint64
	splitPlanPool  sync.Pool

	ioJobs    chan directIOJob
	ioWG      sync.WaitGroup
	closeMu   sync.RWMutex
	closeOnce sync.Once
	closed    bool

	l1Hits           atomic.Uint64
	l2GPUHits        atomic.Uint64
	l2CPUHits        atomic.Uint64
	l3NVMeReads      atomic.Uint64
	nvmeBytes        atomic.Uint64
	engramHits       atomic.Uint64
	engramNVMeReads  atomic.Uint64
	peakL1Bytes      atomic.Int64
	peakL2Bytes      atomic.Int64
	layersExecuted   atomic.Uint64
	batchDedupSaved  atomic.Uint64
	asyncL1Promotes  atomic.Uint64
	prefetchEnqueued atomic.Uint64
	prefetchCanceled atomic.Uint64
}

type RuntimeController = TieredExpertController

func NewRuntimeController(cfg RuntimeControllerConfig) (*RuntimeController, error) {
	return NewTieredExpertController(cfg)
}

func NewTieredExpertController(cfg TieredExpertControllerConfig) (*TieredExpertController, error) {
	if cfg.Catalog == nil {
		return nil, fmt.Errorf("%w: nil catalog", ErrInvalidConfig)
	}
	if len(cfg.Catalog.ShardPaths) == 0 {
		return nil, fmt.Errorf("%w: catalog has no shards", ErrInvalidConfig)
	}

	l1Max := cfg.L1MaxBudgetBytes
	if l1Max <= 0 {
		l1Max = DefaultAegisL1MaxBytes
	}

	l1 := cfg.L1
	if l1 != nil {
		st := l1.Stats()
		if st.VRAMBudgetBytes > l1Max {
			return nil, fmt.Errorf("%w: L1 VRAM budget %d > max %d", ErrL1BudgetExceeded, st.VRAMBudgetBytes, l1Max)
		}
	} else if cfg.L1BudgetBytes > 0 {
		if cfg.L1BudgetBytes > l1Max {
			return nil, fmt.Errorf("%w: L1 budget %d > max %d", ErrL1BudgetExceeded, cfg.L1BudgetBytes, l1Max)
		}
		if cfg.Catalog.MaxExpertBytes() <= 0 {
			return nil, fmt.Errorf("%w: L1BudgetBytes set but catalog has no experts", ErrInvalidConfig)
		}
		var err error
		l1, err = NewL1LRU(L1LRUConfig{
			FreeVRAMBytes:  cfg.L1BudgetBytes,
			MaxVRAMBytes:   l1Max,
			ExpertBytes:    cfg.Catalog.MaxExpertBytes(),
			SlotBaseOffset: cfg.L1SlotBaseOffset,
		})
		if err != nil {
			return nil, err
		}
	}

	qd := cfg.NVMeQueueDepth
	if qd <= 0 {
		qd = DefaultL3QueueDepth
	}

	files := make([]*os.File, len(cfg.Catalog.ShardPaths))
	allDirect := true
	for i, path := range cfg.Catalog.ShardPaths {
		f, direct, err := openShardFile(path, cfg.RequireDirectIO, cfg.AllowFallback)
		if err != nil {
			for j := 0; j < i; j++ {
				_ = files[j].Close()
			}
			return nil, err
		}
		files[i] = f
		if !direct {
			allDirect = false
		}
	}

	closeFiles := func() {
		for _, f := range files {
			if f != nil {
				_ = f.Close()
			}
		}
	}

	var l2 *L2Cache
	if cfg.Catalog.MaxExpertBytes() > 0 {
		l2Max := cfg.L2MaxBudgetBytes
		if l2Max <= 0 {
			l2Max = DefaultAegisL2MaxBytes
		}
		if l2Max > DefaultAegisL2MaxBytes {
			closeFiles()
			return nil, fmt.Errorf("%w: L2 max budget %d > hard cap %d", ErrL2BudgetExceeded, l2Max, DefaultAegisL2MaxBytes)
		}
		l2Budget := cfg.L2BudgetBytes
		if l2Budget <= 0 {
			l2Budget = l2Max
		}
		if l2Budget > l2Max {
			closeFiles()
			return nil, fmt.Errorf("%w: L2 budget %d > max %d", ErrL2BudgetExceeded, l2Budget, l2Max)
		}
		var err error
		l2, err = NewL2Cache(L2CacheConfig{
			BudgetBytes:    l2Budget,
			MaxBudgetBytes: l2Max,
			ExpertBytes:    cfg.Catalog.MaxExpertBytes(),
		})
		if err != nil {
			closeFiles()
			return nil, err
		}
		l2.PinArena()
	}

	var engramCache *EngramNVMeCache
	if maxEngramRow := cfg.Catalog.MaxEngramRowBytes(); maxEngramRow > 0 {
		eMax := cfg.EngramMaxBytes
		if eMax <= 0 {
			eMax = DefaultEngramCacheBytes
		}
		eBudget := cfg.EngramBudgetBytes
		if eBudget <= 0 {
			eBudget = eMax
		}
		var err error
		engramCache, err = NewEngramNVMeCache(EngramCacheConfig{
			BudgetBytes:     eBudget,
			MaxBytes:        eMax,
			EntryBytes:      maxEngramRow,
			RequireDirectIO: cfg.RequireDirectIO,
			AllowFallback:   cfg.AllowFallback,
		})
		if err != nil {
			if l2 != nil {
				_ = l2.Close()
			}
			closeFiles()
			return nil, err
		}
	}

	splitCfg := cfg.SplitConfig
	splitCfg.PinL1Hits = true
	splitCfg.PinL2Hits = true
	splitCfg.RunPromotedOnCPU = false

	rc := &TieredExpertController{
		catalog:      cfg.Catalog,
		l1:           l1,
		l2:           l2,
		planner:      NewSplitPlanner(l1, l2, splitCfg),
		engramCache:  engramCache,
		shardFiles:   files,
		directActive: allDirect,
		ioJobs:       make(chan directIOJob, qd*4),
	}
	rc.asyncL1Promote.Store(cfg.AsyncL1Promote)
	rc.splitPlanPool.New = func() any {
		return NewSplitPlan(16)
	}

	initScratch := cfg.Catalog.MaxProjAlignedBytes()
	if initScratch < DirectIOAlign*2 {
		initScratch = DirectIOAlign * 2
	}
	rc.ioWG.Add(qd)
	for i := 0; i < qd; i++ {
		go rc.ioWorker(initScratch)
	}

	if l2 != nil {
		pQueue := cfg.PrefetchQueue
		if pQueue <= 0 {
			pQueue = 32
		}
		pWorkers := cfg.PrefetchWorkers
		if pWorkers <= 0 {
			pWorkers = 4
		}
		pref, err := NewLookaheadPrefetcher(PrefetchConfig{
			QueueDepth: pQueue,
			Workers:    pWorkers,
			L1:         l1,
			L2:         l2,
			Loader: func(ctx context.Context, key ExpertKey) error {
				_, _, err := rc.loadExpertFromNVMeIntoL2(ctx, key)
				if errors.Is(err, ErrAllSlotsPinned) {
					return nil
				}
				return err
			},
		})
		if err != nil {
			_ = rc.Close()
			return nil, err
		}
		rc.prefetcher = pref
	}

	return rc, nil
}

func (rc *TieredExpertController) ioWorker(initialScratchBytes int64) {
	defer rc.ioWG.Done()
	_, scratch := allocAlignedBytes(initialScratchBytes, DirectIOAlign)
	for job := range rc.ioJobs {
		var err error
		scratch, err = job.fn(job.ctx, scratch)
		*job.err = err
		job.done.Done()
	}
}

func (rc *TieredExpertController) submitIOBatch(ctx context.Context, fns []func(ctx context.Context, scratch []byte) ([]byte, error)) []error {
	errs := make([]error, len(fns))
	if len(fns) == 0 {
		return errs
	}
	rc.closeMu.RLock()
	if rc.closed {
		rc.closeMu.RUnlock()
		for i := range errs {
			errs[i] = ErrStreamerClosed
		}
		return errs
	}
	var wg sync.WaitGroup
	wg.Add(len(fns))
	for i := range fns {
		job := directIOJob{
			ctx:  ctx,
			fn:   fns[i],
			err:  &errs[i],
			done: &wg,
		}
		select {
		case rc.ioJobs <- job:
		case <-ctx.Done():
			errs[i] = ctx.Err()
			wg.Done()
		}
	}
	wg.Wait()
	rc.closeMu.RUnlock()
	return errs
}

func (rc *TieredExpertController) observeL1Peak() {
	if rc.l1 == nil {
		return
	}
	st := rc.l1.Stats()
	used := int64(st.Resident) * st.ExpertBytes
	for {
		cur := rc.peakL1Bytes.Load()
		if used <= cur || rc.peakL1Bytes.CompareAndSwap(cur, used) {
			break
		}
	}
}

func (rc *TieredExpertController) observeL2Peak() {
	if rc.l2 == nil {
		return
	}
	st := rc.l2.Stats()
	used := int64(st.Resident) * st.StrideBytes
	for {
		cur := rc.peakL2Bytes.Load()
		if used <= cur || rc.peakL2Bytes.CompareAndSwap(cur, used) {
			break
		}
	}
}

func (rc *TieredExpertController) readExpertPartsInto(c context.Context, meta ExpertCatalogEntry, dstBuf []byte, scratch []byte) ([]byte, error) {
	if cerr := c.Err(); cerr != nil {
		return scratch, cerr
	}
	var totalRead int64
	parts := [3]struct {
		span DirectSliceSpan
		off  int64
	}{
		{meta.Gate.Span, meta.GatePackOffset},
		{meta.Up.Span, meta.UpPackOffset},
		{meta.Down.Span, meta.DownPackOffset},
	}
	for _, part := range parts {
		if int(part.span.ShardIdx) >= len(rc.shardFiles) {
			return scratch, ErrShardOutOfRange
		}
		n, nextScratch, rerr := readDirectSpanInto(
			rc.shardFiles[part.span.ShardIdx],
			part.span,
			scratch,
			dstBuf[part.off:part.off+part.span.ByteLen],
		)
		scratch = nextScratch
		totalRead += n
		if rerr != nil {
			return scratch, rerr
		}
	}
	rc.l3NVMeReads.Add(1)
	rc.nvmeBytes.Add(uint64(totalRead))
	return scratch, nil
}

func (rc *TieredExpertController) loadExpertFromNVMeIntoL2(ctx context.Context, key ExpertKey) (int32, bool, error) {
	if rc.l2 == nil {
		return -1, false, ErrInvalidConfig
	}
	meta, ok := rc.catalog.Expert(key)
	if !ok {
		return -1, false, fmt.Errorf("%w: %+v", ErrExpertNotMapped, key)
	}
	slotID, buf, _, _, alreadyHit, err := rc.l2.AcquireWriteSlab(key)
	if err != nil {
		return -1, false, err
	}
	if alreadyHit {
		return slotID, true, nil
	}

	readErrs := rc.submitIOBatch(ctx, []func(context.Context, []byte) ([]byte, error){
		func(c context.Context, scratch []byte) ([]byte, error) {
			return rc.readExpertPartsInto(c, meta, buf, scratch)
		},
	})
	if readErrs[0] != nil {
		rc.l2.CommitWriteSlab(slotID, false)
		return -1, false, readErrs[0]
	}
	rc.l2.CommitWriteSlab(slotID, true)
	rc.observeL2Peak()
	return slotID, false, nil
}

func (rc *TieredExpertController) CancelPrefetchLayer(layer int32) {
	if rc.prefetcher == nil {
		return
	}
	before := rc.prefetcher.Stats().Canceled
	rc.prefetcher.CancelLayer(layer)
	after := rc.prefetcher.Stats().Canceled
	if after > before {
		rc.prefetchCanceled.Add(after - before)
	}
}

func (rc *TieredExpertController) EnqueuePrefetch(layer int32, expertIDs []int32) (queued, deduped, dropped int) {
	if rc.prefetcher == nil || len(expertIDs) == 0 {
		return 0, 0, 0
	}
	q, d, dr := rc.prefetcher.Enqueue(layer, expertIDs)
	if q > 0 {
		rc.prefetchEnqueued.Add(uint64(q))
	}
	return q, d, dr
}

func (rc *TieredExpertController) WaitPrefetchLayer(ctx context.Context, layer int32) error {
	if rc.prefetcher == nil {
		return nil
	}
	return rc.prefetcher.WaitLayer(ctx, layer)
}

func (rc *TieredExpertController) PrefetchStats() PrefetchStats {
	if rc.prefetcher == nil {
		return PrefetchStats{}
	}
	return rc.prefetcher.Stats()
}

func (rc *TieredExpertController) ExecuteMoELayer(
	ctx context.Context,
	layer int32,
	activeExperts []int32,
	tokenBatches []TokenExpertBatch,
	callbacks MoELayerCallbacks,
) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	uniqueIDs, tokensByExpert, dedupSaved := deduplicateMoEBatches(activeExperts, tokenBatches)
	if len(uniqueIDs) == 0 {
		return nil
	}
	if dedupSaved > 0 {
		rc.batchDedupSaved.Add(uint64(dedupSaved))
	}
	rc.layersExecuted.Add(1)

	plan := rc.splitPlanPool.Get().(*SplitPlan)
	rc.planner.PlanInto(plan, layer, uniqueIDs)
	defer rc.splitPlanPool.Put(plan)

	var prefetchedNextLayer int32 = -1
	triggerPrefetch := func() {
		if prefetchedNextLayer >= 0 || callbacks.PredictNextLayer == nil || rc.prefetcher == nil {
			return
		}
		if nextLayer, predExperts := callbacks.PredictNextLayer(layer); len(predExperts) > 0 {
			rc.EnqueuePrefetch(nextLayer, predExperts)
			prefetchedNextLayer = nextLayer
		}
	}
	if len(plan.L3Misses) == 0 {
		triggerPrefetch()
	}

	var (
		l1PinMu      sync.Mutex
		l1Pins       []int32
		failedL1Keys []ExpertKey
		l2Pins       []int32
		l2PinsActive = true
	)
	addL1Pin := func(sid int32) {
		l1PinMu.Lock()
		l1Pins = append(l1Pins, sid)
		l1PinMu.Unlock()
	}
	markL1Failed := func(key ExpertKey) {
		l1PinMu.Lock()
		failedL1Keys = append(failedL1Keys, key)
		l1PinMu.Unlock()
	}

	for _, ref := range plan.L1GPUHits {
		l1Pins = append(l1Pins, ref.SlotID)
	}
	for _, ref := range plan.L2Promotes {
		l2Pins = append(l2Pins, ref.SlotID)
	}
	for _, ref := range plan.L2CPUHits {
		l2Pins = append(l2Pins, ref.SlotID)
	}

	releaseL2Pins := func() {
		if !l2PinsActive || rc.l2 == nil {
			return
		}
		for _, sid := range l2Pins {
			rc.l2.UnpinSlot(sid)
		}
		l2Pins = nil
		l2PinsActive = false
	}

	defer func() {
		if rc.l1 != nil {
			l1PinMu.Lock()
			for _, sid := range l1Pins {
				rc.l1.UnpinSlot(sid)
			}
			for _, key := range failedL1Keys {
				rc.l1.Evict(key)
			}
			l1PinMu.Unlock()
		}
		releaseL2Pins()
	}()

	var (
		wg       sync.WaitGroup
		errMu    sync.Mutex
		firstErr error
	)
	recordErr := func(err error) {
		if err == nil {
			return
		}
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		errMu.Unlock()
	}
	hasErr := func() bool {
		errMu.Lock()
		h := firstErr != nil
		errMu.Unlock()
		return h
	}

	type gpuPromoteTarget struct {
		ref         ExpertSlotRef
		l2SlotID    int32
		meta        ExpertCatalogEntry
		needsUpload bool
	}
	var gpuPromotes []gpuPromoteTarget
	var l2PromoteFallbackCPU []ExpertSlotRef

	for _, ref := range plan.L2Promotes {
		if rc.l1 != nil && callbacks.UploadL2ToL1 != nil && callbacks.RunL1GPU != nil && rc.l2 != nil {
			meta, ok := rc.catalog.Expert(ref.Key)
			if !ok {
				return fmt.Errorf("%w: %+v", ErrExpertNotMapped, ref.Key)
			}
			l1Slot, devOff, _, _, alreadyHit, aerr := rc.l1.Allocate(ref.Key, true)
			if aerr == nil {
				addL1Pin(l1Slot)
				rc.observeL1Peak()
				gpuPromotes = append(gpuPromotes, gpuPromoteTarget{
					ref: ExpertSlotRef{
						Key:          ref.Key,
						SlotID:       l1Slot,
						DeviceOffset: devOff,
						HitCount:     ref.HitCount,
					},
					l2SlotID:    ref.SlotID,
					meta:        meta,
					needsUpload: !alreadyHit,
				})
				continue
			}
		}
		l2PromoteFallbackCPU = append(l2PromoteFallbackCPU, ref)
	}

	cpuTargets := make([]ExpertSlotRef, 0, len(plan.L2CPUHits)+len(l2PromoteFallbackCPU))
	cpuTargets = append(cpuTargets, plan.L2CPUHits...)
	cpuTargets = append(cpuTargets, l2PromoteFallbackCPU...)

	if len(plan.L1GPUHits) > 0 {
		rc.l1Hits.Add(uint64(len(plan.L1GPUHits)))
		rc.observeL1Peak()
	}

	if (len(plan.L1GPUHits) > 0 || len(gpuPromotes) > 0) && callbacks.RunL1GPU != nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for _, ref := range plan.L1GPUHits {
				if err := callbacks.RunL1GPU(ctx, ref, tokensByExpert[ref.Key.ExpertID]); err != nil {
					recordErr(err)
					return
				}
			}
			for _, prom := range gpuPromotes {
				if prom.needsUpload {
					slab := rc.l2.SlabSlice(prom.l2SlotID)
					if err := callbacks.UploadL2ToL1(ctx, prom.ref.SlotID, prom.ref.DeviceOffset, buildExpertPayload(prom.meta, slab)); err != nil {
						markL1Failed(prom.ref.Key)
						recordErr(err)
						return
					}
				}
				rc.l2GPUHits.Add(1)
				if err := callbacks.RunL1GPU(ctx, prom.ref, tokensByExpert[prom.ref.Key.ExpertID]); err != nil {
					recordErr(err)
					return
				}
			}
		}()
	}

	if len(cpuTargets) > 0 && callbacks.RunL2CPU != nil && rc.l2 != nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for _, ref := range cpuTargets {
				meta, ok := rc.catalog.Expert(ref.Key)
				if !ok {
					recordErr(fmt.Errorf("%w: %+v", ErrExpertNotMapped, ref.Key))
					return
				}
				slab := rc.l2.SlabSlice(ref.SlotID)
				rc.l2CPUHits.Add(1)
				if err := callbacks.RunL2CPU(ctx, ref, buildExpertPayload(meta, slab), tokensByExpert[ref.Key.ExpertID]); err != nil {
					recordErr(err)
					return
				}
			}
		}()
	}

	if len(plan.L3Misses) > 0 {
		if rc.l2 == nil {
			wg.Wait()
			return fmt.Errorf("%w: L3 miss requires L2 cache", ErrInvalidConfig)
		}
		if err := rc.executeL3Misses(ctx, layer, prefetchedNextLayer, plan.L3Misses, tokensByExpert, callbacks, &wg, releaseL2Pins, addL1Pin, markL1Failed, recordErr, hasErr); err != nil {
			recordErr(err)
		}
		if !hasErr() {
			triggerPrefetch()
		}
	}

	wg.Wait()
	return firstErr
}

func (rc *TieredExpertController) executeL3Misses(
	ctx context.Context,
	layer int32,
	prefetchedNextLayer int32,
	misses []ExpertKey,
	tokensByExpert map[int32][]int,
	callbacks MoELayerCallbacks,
	parentWG *sync.WaitGroup,
	releaseL2Pins func(),
	addL1Pin func(int32),
	markL1Failed func(ExpertKey),
	recordErr func(error),
	hasErr func() bool,
) error {
	type l3WaveItem struct {
		key      ExpertKey
		meta     ExpertCatalogEntry
		l2Slot   int32
		hitL2    bool
		pinnedL2 bool
	}

	var asyncWG sync.WaitGroup
	var asyncPins []int32
	defer func() {
		asyncWG.Wait()
		for _, sid := range asyncPins {
			rc.l2.UnpinSlot(sid)
		}
	}()

	pos := 0
	for pos < len(misses) && !hasErr() {
		var wave []l3WaveItem
		var fetchFns []func(context.Context, []byte) ([]byte, error)
		var fetchWaveIdx []int

		for pos < len(misses) {
			key := misses[pos]
			meta, ok := rc.catalog.Expert(key)
			if !ok {
				for _, prev := range wave {
					if prev.hitL2 && prev.pinnedL2 {
						rc.l2.UnpinSlot(prev.l2Slot)
					} else if !prev.hitL2 && prev.l2Slot >= 0 {
						rc.l2.CommitWriteSlab(prev.l2Slot, false)
					}
				}
				return fmt.Errorf("%w: %+v", ErrExpertNotMapped, key)
			}

			slotID, buf, _, _, alreadyHit, err := rc.l2.AcquireWriteSlabPinned(key)
			if errors.Is(err, ErrAllSlotsPinned) {
				if len(wave) > 0 {
					break
				}
				if rc.prefetcher != nil {
					_ = rc.prefetcher.WaitLayer(ctx, layer)
					slotID, buf, _, _, alreadyHit, err = rc.l2.AcquireWriteSlabPinned(key)
				}
				if errors.Is(err, ErrAllSlotsPinned) && prefetchedNextLayer >= 0 && rc.prefetcher != nil {
					rc.CancelPrefetchLayer(prefetchedNextLayer)
					_ = rc.prefetcher.WaitLayer(ctx, prefetchedNextLayer)
					slotID, buf, _, _, alreadyHit, err = rc.l2.AcquireWriteSlabPinned(key)
				}
				if errors.Is(err, ErrAllSlotsPinned) {
					asyncWG.Wait()
					for _, sid := range asyncPins {
						rc.l2.UnpinSlot(sid)
					}
					asyncPins = asyncPins[:0]
					parentWG.Wait()
					releaseL2Pins()
					slotID, buf, _, _, alreadyHit, err = rc.l2.AcquireWriteSlabPinned(key)
				}
				if err != nil {
					return err
				}
			} else if err != nil {
				for _, prev := range wave {
					if prev.hitL2 && prev.pinnedL2 {
						rc.l2.UnpinSlot(prev.l2Slot)
					} else if !prev.hitL2 && prev.l2Slot >= 0 {
						rc.l2.CommitWriteSlab(prev.l2Slot, false)
					}
				}
				return err
			}

			wIdx := len(wave)
			wave = append(wave, l3WaveItem{
				key:      key,
				meta:     meta,
				l2Slot:   slotID,
				hitL2:    alreadyHit,
				pinnedL2: alreadyHit,
			})
			pos++
			if alreadyHit {
				continue
			}

			itemMeta := meta
			dstBuf := buf
			fetchWaveIdx = append(fetchWaveIdx, wIdx)
			fetchFns = append(fetchFns, func(c context.Context, scratch []byte) ([]byte, error) {
				return rc.readExpertPartsInto(c, itemMeta, dstBuf, scratch)
			})
		}

		ioErrs := rc.submitIOBatch(ctx, fetchFns)
		for k, wIdx := range fetchWaveIdx {
			okCommit := ioErrs[k] == nil
			if rc.l2.CommitWriteSlabPinned(wave[wIdx].l2Slot, okCommit) {
				wave[wIdx].pinnedL2 = true
			}
			if !okCommit {
				recordErr(ioErrs[k])
			}
		}
		rc.observeL2Peak()

		for i := range wave {
			item := &wave[i]
			if !item.pinnedL2 {
				continue
			}
			if hasErr() {
				rc.l2.UnpinSlot(item.l2Slot)
				item.pinnedL2 = false
				continue
			}
			slab := rc.l2.SlabSlice(item.l2Slot)
			payload := buildExpertPayload(item.meta, slab)
			tokens := tokensByExpert[item.key.ExpertID]

			if callbacks.RunL2CPU != nil {
				if err := callbacks.RunL2CPU(ctx, ExpertSlotRef{Key: item.key, SlotID: item.l2Slot}, payload, tokens); err != nil {
					rc.l2.UnpinSlot(item.l2Slot)
					item.pinnedL2 = false
					recordErr(err)
					continue
				}
				if rc.asyncL1Promote.Load() && rc.l1 != nil && callbacks.UploadL2ToL1 != nil {
					if l1Slot, devOff, _, _, alreadyHit, aerr := rc.l1.Allocate(item.key, true); aerr == nil {
						addL1Pin(l1Slot)
						rc.observeL1Peak()
						if !alreadyHit {
							pSlot, pOff, pPayload, pKey := l1Slot, devOff, payload, item.key
							asyncPins = append(asyncPins, item.l2Slot)
							item.pinnedL2 = false
							asyncWG.Add(1)
							go func() {
								defer asyncWG.Done()
								if uerr := callbacks.UploadL2ToL1(ctx, pSlot, pOff, pPayload); uerr == nil {
									rc.asyncL1Promotes.Add(1)
								} else {
									markL1Failed(pKey)
								}
							}()
							continue
						}
					}
				}
				rc.l2.UnpinSlot(item.l2Slot)
				item.pinnedL2 = false
			} else if rc.l1 != nil && callbacks.UploadL2ToL1 != nil && callbacks.RunL1GPU != nil {
				l1Slot, devOff, _, _, alreadyHit, aerr := rc.l1.Allocate(item.key, true)
				if aerr != nil {
					rc.l2.UnpinSlot(item.l2Slot)
					item.pinnedL2 = false
					recordErr(aerr)
					continue
				}
				addL1Pin(l1Slot)
				rc.observeL1Peak()
				if !alreadyHit {
					if err := callbacks.UploadL2ToL1(ctx, l1Slot, devOff, payload); err != nil {
						markL1Failed(item.key)
						rc.l2.UnpinSlot(item.l2Slot)
						item.pinnedL2 = false
						recordErr(err)
						continue
					}
				}
				rc.l2.UnpinSlot(item.l2Slot)
				item.pinnedL2 = false
				if err := callbacks.RunL1GPU(ctx, ExpertSlotRef{Key: item.key, SlotID: l1Slot, DeviceOffset: devOff}, tokens); err != nil {
					recordErr(err)
					continue
				}
			} else {
				rc.l2.UnpinSlot(item.l2Slot)
				item.pinnedL2 = false
			}
		}
	}
	return nil
}

func (rc *TieredExpertController) FetchEngramRow(ctx context.Context, layer int32, rowIdx int64, dst []byte) (hit bool, err error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	tbl, ok := rc.catalog.EngramTable(layer)
	if !ok {
		return false, fmt.Errorf("%w: no engram table for layer %d", ErrExpertNotMapped, layer)
	}
	if int64(len(dst)) < tbl.EncodedRowBytes {
		return false, ErrPayloadTooLarge
	}
	key := EngramKey{TableID: uint16(layer), NgramHash: uint64(rowIdx)}
	if rc.engramCache != nil {
		if cached, ok := rc.engramCache.Lookup(key); ok {
			copy(dst[:tbl.EncodedRowBytes], cached[:tbl.EncodedRowBytes])
			rc.engramHits.Add(1)
			return true, nil
		}
	}
	span, err := tbl.RowSpan(rowIdx)
	if err != nil {
		return false, err
	}
	if int(span.ShardIdx) >= len(rc.shardFiles) {
		return false, ErrShardOutOfRange
	}
	rowBuf := dst[:tbl.EncodedRowBytes]
	ioErrs := rc.submitIOBatch(ctx, []func(context.Context, []byte) ([]byte, error){
		func(c context.Context, scratch []byte) ([]byte, error) {
			if cerr := c.Err(); cerr != nil {
				return scratch, cerr
			}
			n, nextScratch, rerr := readDirectSpanInto(rc.shardFiles[span.ShardIdx], span, scratch, rowBuf)
			rc.nvmeBytes.Add(uint64(n))
			if rerr != nil {
				return nextScratch, rerr
			}
			rc.engramNVMeReads.Add(1)
			return nextScratch, nil
		},
	})
	if ioErrs[0] != nil {
		return false, ioErrs[0]
	}
	if rc.engramCache != nil {
		_, _, _ = rc.engramCache.Put(key, rowBuf)
	}
	return false, nil
}

func (rc *TieredExpertController) FetchEngramRows(ctx context.Context, layer int32, rowIndices []int64, dst []byte) (hits int, misses int, err error) {
	if err := ctx.Err(); err != nil {
		return 0, 0, err
	}
	if len(rowIndices) == 0 {
		return 0, 0, nil
	}
	tbl, ok := rc.catalog.EngramTable(layer)
	if !ok {
		return 0, 0, fmt.Errorf("%w: no engram table for layer %d", ErrExpertNotMapped, layer)
	}
	rowBytes := tbl.EncodedRowBytes
	if int64(len(dst)) < int64(len(rowIndices))*rowBytes {
		return 0, 0, ErrPayloadTooLarge
	}

	type missTarget struct {
		rowIdx  int64
		span    DirectSliceSpan
		dstOffs []int64
		tmpBuf  []byte
	}
	missByRow := make(map[int64]int)
	var missList []missTarget

	for i, ridx := range rowIndices {
		off := int64(i) * rowBytes
		key := EngramKey{TableID: uint16(layer), NgramHash: uint64(ridx)}
		if rc.engramCache != nil {
			if cached, ok := rc.engramCache.Lookup(key); ok {
				copy(dst[off:off+rowBytes], cached[:rowBytes])
				rc.engramHits.Add(1)
				hits++
				continue
			}
		}
		if pos, seen := missByRow[ridx]; seen {
			missList[pos].dstOffs = append(missList[pos].dstOffs, off)
			continue
		}
		span, serr := tbl.RowSpan(ridx)
		if serr != nil {
			return hits, misses, serr
		}
		if int(span.ShardIdx) >= len(rc.shardFiles) {
			return hits, misses, ErrShardOutOfRange
		}
		missByRow[ridx] = len(missList)
		missList = append(missList, missTarget{
			rowIdx:  ridx,
			span:    span,
			dstOffs: []int64{off},
			tmpBuf:  make([]byte, rowBytes),
		})
	}

	if len(missList) == 0 {
		return hits, 0, nil
	}

	fns := make([]func(context.Context, []byte) ([]byte, error), len(missList))
	for i := range missList {
		m := &missList[i]
		fns[i] = func(c context.Context, scratch []byte) ([]byte, error) {
			if cerr := c.Err(); cerr != nil {
				return scratch, cerr
			}
			n, nextScratch, rerr := readDirectSpanInto(rc.shardFiles[m.span.ShardIdx], m.span, scratch, m.tmpBuf)
			rc.nvmeBytes.Add(uint64(n))
			if rerr != nil {
				return nextScratch, rerr
			}
			rc.engramNVMeReads.Add(1)
			return nextScratch, nil
		}
	}
	ioErrs := rc.submitIOBatch(ctx, fns)
	for i := range missList {
		if ioErrs[i] != nil {
			return hits, misses, ioErrs[i]
		}
		m := &missList[i]
		misses++
		for _, off := range m.dstOffs {
			copy(dst[off:off+rowBytes], m.tmpBuf)
		}
		if rc.engramCache != nil {
			_, _, _ = rc.engramCache.Put(EngramKey{TableID: uint16(layer), NgramHash: uint64(m.rowIdx)}, m.tmpBuf)
		}
	}
	return hits, misses, nil
}

func (rc *TieredExpertController) Telemetry() ControllerTelemetry {
	return ControllerTelemetry{
		L1Hits:           rc.l1Hits.Load(),
		L2GPUHits:        rc.l2GPUHits.Load(),
		L2CPUHits:        rc.l2CPUHits.Load(),
		L3NVMeReads:      rc.l3NVMeReads.Load(),
		NVMeBytes:        rc.nvmeBytes.Load(),
		EngramHits:       rc.engramHits.Load(),
		EngramNVMeReads:  rc.engramNVMeReads.Load(),
		PeakL1Bytes:      rc.peakL1Bytes.Load(),
		PeakL2Bytes:      rc.peakL2Bytes.Load(),
		LayersExecuted:   rc.layersExecuted.Load(),
		BatchDedupSaved:  rc.batchDedupSaved.Load(),
		AsyncL1Promotes:  rc.asyncL1Promotes.Load(),
		PrefetchEnqueued: rc.prefetchEnqueued.Load(),
		PrefetchCanceled: rc.prefetchCanceled.Load(),
		DirectIOActive:   rc.directActive,
	}
}

func (rc *TieredExpertController) Catalog() *GGUFShardCatalog {
	return rc.catalog
}

func (rc *TieredExpertController) L1() *L1LRU {
	return rc.l1
}

func (rc *TieredExpertController) L2() *L2Cache {
	return rc.l2
}

func (rc *TieredExpertController) EngramCache() *EngramNVMeCache {
	return rc.engramCache
}

type OffloadTuning struct {
	PromoteThreshold    uint32 `json:"promote_threshold"`
	MaxPromotesPerLayer int    `json:"max_promotes_per_layer"`
	AsyncL1Promote      bool   `json:"async_l1_promote"`
}

type OffloadTuningPatch struct {
	PromoteThreshold    *uint32 `json:"promote_threshold,omitempty"`
	MaxPromotesPerLayer *int    `json:"max_promotes_per_layer,omitempty"`
	AsyncL1Promote      *bool   `json:"async_l1_promote,omitempty"`
}

func (rc *TieredExpertController) Tuning() OffloadTuning {
	if rc == nil {
		return OffloadTuning{}
	}
	thresh, maxPer := rc.planner.PromotePolicy()
	return OffloadTuning{
		PromoteThreshold:    thresh,
		MaxPromotesPerLayer: maxPer,
		AsyncL1Promote:      rc.asyncL1Promote.Load(),
	}
}

func (rc *TieredExpertController) UpdateTuning(patch OffloadTuningPatch) (OffloadTuning, OffloadTuning, uint64) {
	if rc == nil {
		return OffloadTuning{}, OffloadTuning{}, 0
	}
	prev := rc.Tuning()
	next := prev
	if patch.PromoteThreshold != nil {
		next.PromoteThreshold = *patch.PromoteThreshold
	}
	if patch.MaxPromotesPerLayer != nil {
		next.MaxPromotesPerLayer = *patch.MaxPromotesPerLayer
	}
	if patch.AsyncL1Promote != nil {
		next.AsyncL1Promote = *patch.AsyncL1Promote
	}
	rc.planner.SetPromotePolicy(next.PromoteThreshold, next.MaxPromotesPerLayer)
	rc.asyncL1Promote.Store(next.AsyncL1Promote)
	gen := rc.tuningGen.Add(1)
	return prev, next, gen
}

var (
	activeCtrlMu sync.RWMutex
	activeCtrl   *TieredExpertController
)

func RegisterActiveController(rc *TieredExpertController) {
	activeCtrlMu.Lock()
	activeCtrl = rc
	activeCtrlMu.Unlock()
}

func UnregisterActiveController(rc *TieredExpertController) {
	activeCtrlMu.Lock()
	if activeCtrl == rc {
		activeCtrl = nil
	}
	activeCtrlMu.Unlock()
}

func ActiveController() *TieredExpertController {
	activeCtrlMu.RLock()
	ctrl := activeCtrl
	activeCtrlMu.RUnlock()
	return ctrl
}

func (rc *TieredExpertController) Close() error {
	var firstErr error
	rc.closeOnce.Do(func() {
		if rc.prefetcher != nil {
			if err := rc.prefetcher.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		rc.closeMu.Lock()
		if !rc.closed {
			rc.closed = true
			close(rc.ioJobs)
		}
		rc.closeMu.Unlock()
		rc.ioWG.Wait()

		if rc.l2 != nil {
			if err := rc.l2.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		if rc.engramCache != nil {
			if err := rc.engramCache.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		for i, f := range rc.shardFiles {
			if f != nil {
				if err := f.Close(); err != nil && firstErr == nil {
					firstErr = err
				}
				rc.shardFiles[i] = nil
			}
		}
	})
	return firstErr
}

func deduplicateMoEBatches(activeExperts []int32, batches []TokenExpertBatch) ([]int32, map[int32][]int, int) {
	tokensByExpert := make(map[int32][]int)
	var unique []int32
	totalSelections := 0

	if len(batches) > 0 {
		for _, b := range batches {
			seenTok := make(map[int32]struct{}, len(b.Experts))
			for _, eid := range b.Experts {
				totalSelections++
				if _, dup := seenTok[eid]; dup {
					continue
				}
				seenTok[eid] = struct{}{}
				if _, exists := tokensByExpert[eid]; !exists {
					unique = append(unique, eid)
				}
				tokensByExpert[eid] = append(tokensByExpert[eid], b.TokenIdx)
			}
		}
	}
	for _, eid := range activeExperts {
		totalSelections++
		if _, exists := tokensByExpert[eid]; !exists {
			unique = append(unique, eid)
			tokensByExpert[eid] = nil
		}
	}
	saved := totalSelections - len(unique)
	if saved < 0 {
		saved = 0
	}
	return unique, tokensByExpert, saved
}
