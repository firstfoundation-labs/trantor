package modelengine

// nativesched.go — native continuous batching for the in-kernel engine lifecycle.
//
// NativeScheduler admits many requests, then a SINGLE scheduler loop advances all live
// non-Q4_K lanes with one model.BatchSession StepBatch call per iteration: the shared
// weight-stream move that continuous batching exists to make. It dynamically admits new
// requests between decode steps, retires finished/cancelled lanes immediately, fans each
// token into that lane's own stream, and drops the lane's KV-bearing Session on terminal.
//
// Honest scope. This is the native in-kernel syscall scheduler, not a vLLM-class
// multi-tenant serving scheduler: paged-KV pressure relief, priority/fairness admission,
// and SLA p99 policy live in the gateway admission/preemption leaves that consume this
// seam. Resident Q4_K decode is preserved by falling back to per-lane Session.Step because
// BatchSession does not yet implement the Q4_K kernel.

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/abi"
	"firstfoundation.si/trantor/internal/enginestep"
	"firstfoundation.si/trantor/internal/kvmmu"
	"firstfoundation.si/trantor/internal/model"
	"firstfoundation.si/trantor/internal/modelperfobs"
	"firstfoundation.si/trantor/internal/radixkv"

	"firstfoundation.si/trantor/internal/refutil"
)

var errSchedClosed = errors.New("modelengine: native scheduler closed")

// prefillDrainPerInterval is the number of waiting lanes one prefill-interval
// window drains: exactly one release step per window, and a release step
// advances one prefill lane. A waiting queue deeper than that outruns the
// interval's drain, so the engine records itself capacity-bound and stops
// throttling (the vLLM prefill_capacity_bound escape, scheduler.py:1562-1564).
const prefillDrainPerInterval = 1

// ErrNativePromptExceedsKVCapacity reports a request whose prompt alone can
// never fit the configured native paged-KV budget. Callers may use errors.Is.
var ErrNativePromptExceedsKVCapacity = errors.New("modelengine: prompt exceeds native KV capacity")

// ErrNativeBatchSequenceNotActive reports a proposed decode batch whose
// sequence id is not a member of the scheduler's active set. Callers may use
// errors.Is; BatchSequenceError names the first offending sequence.
var ErrNativeBatchSequenceNotActive = errors.New("modelengine: batch sequence is not in the active set")

// BatchSequenceError identifies the first proposed-batch sequence id outside
// the scheduler's active set, carrying the offending admission UID
// (schedLane.seqNo). It matches ErrNativeBatchSequenceNotActive via errors.Is.
type BatchSequenceError struct {
	SeqNo int64
}

func (e *BatchSequenceError) Error() string {
	return fmt.Sprintf("modelengine: batch sequence %d is not in the active set", e.SeqNo)
}

// Unwrap matches every BatchSequenceError against ErrNativeBatchSequenceNotActive
// so callers can use errors.Is on the sentinel.
func (e *BatchSequenceError) Unwrap() error { return ErrNativeBatchSequenceNotActive }

type nativeAllocationStatus uint8

const (
	nativeAllocationOK nativeAllocationStatus = iota
	nativeAllocationLater
	nativeAllocationNever
)

type schedPrepare struct {
	prompt []int
	tok    NLTokenizer
	q4k    bool
}

type schedPrepareFunc func(context.Context, *abi.ToolCall, *model.Model) schedPrepare

func defaultSchedPrepare(ctx context.Context, c *abi.ToolCall, m *model.Model) schedPrepare {
	return schedPrepare{prompt: tokenize(c.Tool, refutil.Bytes(ctx, c.Args), m.Cfg.VocabSize)}
}

// NativeScheduler is the continuous-batching LifecycleEngine used by the registered
// in-kernel Engine and by tests that register it under a separate id.
type NativeScheduler struct {
	m       *model.Model
	prepare schedPrepareFunc
	now     func() time.Time
	// modelName is fixed by the owning Engine before the scheduler is published.
	// Empty preserves the Default identity fallback for standalone schedulers.
	modelName string

	cachePhaseLatency modelperfobs.CachePhaseLatencyRecorder

	mu sync.Mutex
	// waiting holds admitted-but-not-yet-running lanes (the WAITING queue); lanes
	// holds the RUNNING set the per-iteration StepBatch advances. Admit enqueues into
	// waiting; run() promotes waiting->lanes between steps, EDF when deadlines exist
	// and otherwise FIFO, up to maxRunning.
	waiting []*schedLane
	lanes   []*schedLane
	// maxQueuedReqs / maxQueuedTokens bound the waiting queue at enqueue (vLLM
	// Rust-frontend queue bounds, PR #3339); 0 disables a bound, the pre-bound
	// behaviour. Set through SetQueueBounds; read under mu.
	maxQueuedReqs, maxQueuedTokens int
	// explicitOffload gates model prefetch; set only from explicit config.
	explicitOffload bool
	// maxRunning caps the running set; 0 = unbounded (every admitted lane runs at once,
	// the pre-queue behaviour). A positive cap is the BARE structural admission knob the
	// issue scopes ("the bare admit/evict loop and queues it sits on") — NOT a priority/
	// fairness/KV-budget policy, which is the sibling issue's job.
	maxRunning       int
	maxTokensPerStep int
	promotionPicker  PromotionPicker
	sessionAffinity  map[string]int
	// longPrefillTokenThreshold caps a lone long prefill's per-step advance
	// while other requests are queued (waiting or preempted); 0 disables it.
	// Guarded by mu; set before publication like maxTokensPerStep.
	longPrefillTokenThreshold int
	// maxObservedRunning is the high-water mark of the running set, written only by the
	// run goroutine under mu. It lets a witness assert the waiting queue actually gated
	// (peak == maxRunning) without racing on a live concurrency count.
	maxObservedRunning   int
	maxObservedKVBlocks  int
	sharedBatchSteps     uint64
	sharedPanels         uint64
	sharedMACs           uint64
	q4kGateUpOutputSlab  bool
	residentQ4K          bool
	metalQ4K             bool
	sessionProfiler      func(NativeSessionLifecycle) *model.PhaseProfiler
	captureQwenState     bool
	qwenStateReceipts    []model.Qwen35MetalStateIdentityReceipt
	qwenPrefillTokens    int
	packedPrefillEnabled bool                 // compile-selected serving lane; fixed before publication
	packedPrefillStats   PackedPrefillReceipt // guarded by mu
	qwenPrefillCap       *residentQ4KPrefillCapability
	closed               bool

	// preemption is disabled until MaxBlocks is set. When enabled it treats MaxBlocks as
	// the live paged-KV block budget and preempts running lanes at scheduler boundaries
	// when the running set exceeds that budget.
	preemption         NativePreemptionPolicy
	hostSwapLimitBytes int64 // protected by mu; zero retains legacy unbounded host swap
	preempted          []*schedLane
	seqNo              int64
	preemptRound       int64
	preemptStats       NativePreemptionStats

	// In-batch cold-prefix dedup (trantor#1914). prefixFlights coalesces concurrent cold
	// admissions whose prompts share a prefix so only one prefill leader runs the shared
	// GEMM; twins adopt its KV. inBatchDedup is the opt-in switch (default false keeps
	// the historical per-lane prefill byte-for-byte). prefixFlightsMu guards lazy init
	// only; inBatchDedup and inBatchDedupStats are guarded by mu.
	// Prefix state belongs to this scheduler, including admissions that are
	// still acquiring their owner when Close returns. Never detach it at Close.
	prefixStateMu sync.RWMutex
	prefixState   *nativePrefixState

	// LoRA slot-cache currency, adapted from llama.cpp's slot reset: the server
	// compares the global adapter configuration and resets slots whose cached
	// prompt was produced under a previous one, because a prefix hit installed
	// from cache replays KV and logits that only the producing adapters justify.
	// loraAdapters is the last-applied global adapter list and loraGeneration
	// bumps once per genuine change; both are guarded by mu (not prefixStateMu).
	// A genuine change invalidates every recorded prefix hit so affected lanes
	// cold-prefill under the new adapters instead of consuming stale KV.
	loraAdapters   []string
	loraGeneration uint64
	wds            atomic.Pointer[model.WeightDeltaSource]

	prefixFlights     *radixkv.PrefixFlightGroup
	prefixFlightsMu   sync.Mutex
	inBatchDedup      bool
	inBatchDedupStats InBatchPrefixDedupStats
	// prefillFlightHook is an unexported test witness; nil in production.
	prefillFlightHook func()

	coupler *WorkerCoupler

	// fwd is the forward-pass slot (Continual Engine phase 0): every decode
	// step loads the live generation once, before its forward call, so the
	// whole step runs on one generation. Initialized with the default
	// (pre-slot) impl; a hot swap never changes this pointer.
	fwd *ForwardSlot

	// elastic is the TRANTOR_NATIVE_KV_ELASTIC_BLOCKS block ledger; nil (default) is off.
	// Set once before the scheduler is published.
	elastic *nativeElasticLedger

	// Spec admission padding, adapted from vLLM's pad_spec_decode (source pin in
	// the commit body). With specPadK > 0, a waiting lane promoted into a
	// spec-carrying decode step reserves specPadK placeholder draft slots so its
	// first decode step rides the same fixed-shape panel as the resident
	// 1+specPadK lanes; a step whose token budget cannot carry the padded cost
	// holds the lane in waiting instead of admitting a short row off the
	// captured bucket. Zero (the default) keeps historical admission
	// byte-for-byte. Guarded by mu; written by SetSpecAdmissionPad, read only
	// by the executor.
	specPadK int
	// specAdmissionPads/specAdmissionPadSlots count pad_spec_decode reservations
	// made at admission time: one reservation per padded promotion, plus the
	// placeholder draft slots it reserved. Guarded by mu; written only by the
	// executor.
	specAdmissionPads     uint64
	specAdmissionPadSlots uint64

	// sessionDecorator decorates every lane session this scheduler mints (fresh
	// and restored) before use — e.g. binding the device backend a P/D decode
	// role resolved. Set once before the first Admit; nil keeps the historical
	// session shape byte-for-byte.
	sessionDecorator func(*model.Session)

	// skipDrafts* carries the vLLM skip_drafts/_drafts_unused adaptation: the
	// per-execution verdicts that tell the MTP self-speculation path to propose
	// K=0 drafts on steps whose drafts are SURE to be unused. Counters are
	// guarded by mu; the observer, when set, is invoked outside it, in
	// execution order.
	skipDraftsObserver       func(SkipDraftsDecision)
	skipDraftsSteps          uint64
	skipDraftsSkipped        uint64
	skipDraftsPrefillChunks  uint64
	skipDraftsTerminalTokens uint64

	wake    chan struct{} // buffered(1): Admit/Close nudge an idle loop
	started sync.Once
	stopped chan struct{}

	runStarted bool

	// executor serializes lane mutation between the ordinary scheduler goroutine and
	// Complete callers that donate their blocked drain to advancing scheduler work.
	// The goroutine remains the fallback whenever donation is disabled or no Complete
	// drain is waiting.
	executor          sync.Mutex
	drainDonation     bool
	overlapScheduling bool
	blockedDrains     int
	donatedIterations uint64
	iteration         uint64

	// Local prefill cadence (vLLM prefill_schedule_interval port, ADAPT): hold
	// prefill to every Nth engine step so decode runs in longer uninterrupted
	// stretches. prefillInterval <= 1 keeps today's mixed-step order bit-for-bit.
	// lastPrefillStep is the executed-step index of the last prefill-carrying
	// step, armed at -prefillInterval so the first step is never gated;
	// executedSteps counts iterations that scheduled tokens; prefillCapacityBound
	// records a backed-up engine whose waiting queue outruns one interval's
	// drain, which stops throttling so the queue cannot grow without bound. All
	// four are written only by runIteration under mu.
	prefillInterval      int
	lastPrefillStep      int
	executedSteps        int
	prefillCapacityBound bool

	// Deferred KV block frees fence (vLLM deferred_frees, Apache-2.0):
	// blocks touched by an in-flight step enter deferredFreeFIFO keyed by
	// fenceSeq and are released in reverse-within-entry order once
	// processedStepSeq >= fenceSeq (or flushed on Close). Disabled by default
	// so historical synchronous tests preserve immediate release.
	deferredFreesEnabled bool
	launchedStepSeq      uint64
	processedStepSeq     uint64
	deferredFreeFIFO     []deferredFreeEntry
	deferredFreeStats    DeferredFreeStats

	// Async output-placeholder scheduling (vLLM AsyncScheduler, Apache-2.0):
	// opt-in double-buffered staging that overlaps step N+1 forward with
	// step N host-side sampling/publication, tracking -1 placeholders until
	// outputs resolve, trimming stop-truncated tails, and retiring both steps
	// cleanly on Close.
	asyncScheduling           bool
	asyncStages               [2]asyncStepStage
	asyncPubActive            bool
	asyncPubCurrent           *asyncStepStage
	asyncPubPending           *asyncStepStage
	asyncPubDone              chan struct{}
	asyncSlotCh               chan struct{}
	asyncStepsOverlapped      uint64
	asyncPlaceholdersStaged   uint64
	asyncPlaceholdersResolved uint64
	asyncStopTruncations      uint64

	closeSession       func(*model.Session)
	observeNativeEvent func(nativeSchedulerEvent)
	beforeModelExecute func(nativeSchedulerEventKind, *schedLane)

	// recorder receives the per-iteration native scheduler boundary (cohort size,
	// decode step, prefill, queue depth) as trantor_engine_* metrics. It defaults to
	// enginestep.Default; a zero-value NativeScheduler leaves it nil and every
	// Observe* call is a no-op (enginestep guards a nil receiver). It is unexported
	// so production callers cannot redirect the process recorder; in-package tests
	// inject a private recorder instead of mutating enginestep.Default.
	recorder *enginestep.Recorder

	kvLoadBookkeeper   *KVLoadBookkeeper
	transferAdmission  *TransferAdmission
	stepLatencyHist    *LatencyHistogram
	inferStats         *InferStatsRegistry
	lastDecodeBucket   int
	lastStepMeta       *StepMetaSnapshot
	lastMixedStepSplit MixedStepSplit
	lastMoENoOp        bool
}

// NativeSessionLifecycle identifies whether a scheduler-created model session is
// the initial owner or a readmitted owner rebuilt around restored KV state.
type NativeSessionLifecycle string

const (
	NativeSessionFresh    NativeSessionLifecycle = "fresh"
	NativeSessionRestored NativeSessionLifecycle = "restored"
)

// NewNativeScheduler builds a scheduler over an already-constructed model (a real
// export or model.NewSynthetic). It is deliberately NOT auto-registered as a second
// kernel engine id; the registered "inkernel" Engine owns its own scheduler.
func NewNativeScheduler(m *model.Model) *NativeScheduler {
	return newNativeScheduler(m, nil)
}

func newNativeScheduler(m *model.Model, prepare schedPrepareFunc) *NativeScheduler {
	if prepare == nil {
		prepare = defaultSchedPrepare
	}
	s := &NativeScheduler{
		m:                 m,
		prepare:           prepare,
		now:               time.Now,
		wake:              make(chan struct{}, 1),
		stopped:           make(chan struct{}),
		drainDonation:     true,
		overlapScheduling: false,
		coupler:           NewDefaultWorkerCoupler(),
		fwd:               NewForwardSlot(DefaultForwardImpl()),
		closeSession:      func(sess *model.Session) { sess.Close() },
		recorder:          enginestep.Default,
		stepLatencyHist:   NewLatencyHistogram("modelengine_step_latency_us", "Native scheduler step latency in microseconds", nil, nil),
		inferStats:        NewInferStatsRegistry(),
	}
	if m != nil && (m.Q4KCount() > 0 || m.Q2Count() > 0) {
		s.qwenPrefillCap = &residentQ4KPrefillCapability{model: m}
		if m.Q2Count() > 0 {
			// A PQ2-only Bonsai checkpoint has no Q4_K weights, but its packed
			// matmuls require the same resident session kernel and Qwen hybrid
			// prefill route. Select that lane from model-owned residency even
			// when the caller did not set the historical Q4K intent flag.
			s.residentQ4K = true
		}
	}
	return s
}

// SetMaxRunning bounds how many admitted lanes run concurrently; the rest wait in the
// waiting queue and are promoted by deadline, or FIFO without deadlines, as slots free. n<=0 means
// unbounded (the default). Set it before the first Admit; it is read by the run loop.
func (s *NativeScheduler) SetMaxRunning(n int) {
	s.mu.Lock()
	s.maxRunning = n
	s.mu.Unlock()
	s.signal()
}

// SetWorkerCoupler installs a custom or reconfigured worker coupler on this scheduler.
func (s *NativeScheduler) SetWorkerCoupler(c *WorkerCoupler) {
	s.mu.Lock()
	s.coupler = c
	s.mu.Unlock()
}

// WorkerCoupler returns the active worker coupler.
func (s *NativeScheduler) WorkerCoupler() *WorkerCoupler {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.coupler
}

// SetSessionDecorator installs the per-lane session decorator applied to every
// fresh and restored lane session before use. Set it before the first Admit;
// like the profiler hook it is read lock-free at mint time, so a post-boot
// write cannot silently change the shape of already-minted sessions. nil
// clears the decorator.
func (s *NativeScheduler) SetSessionDecorator(d func(*model.Session)) {
	s.mu.Lock()
	s.sessionDecorator = d
	s.mu.Unlock()
}

// SetQ4KGateUpOutputSlab selects the explicit session-owned slab for Q4_K lanes.
// Set it before Admit; applying it to every session constructor keeps preemption
// restore and ordinary admission behavior identical.
func (s *NativeScheduler) SetQ4KGateUpOutputSlab(enabled bool) {
	s.mu.Lock()
	s.q4kGateUpOutputSlab = enabled
	s.mu.Unlock()
}

// SetResidentQ4K selects the scheduler-owned resident Q4_K lane and optionally
// its trantor-native Metal backend. Set it before Admit. Restored sessions inherit the
// same ownership; readmission never changes engine or backend.
func (s *NativeScheduler) SetResidentQ4K(metal bool) {
	s.mu.Lock()
	s.residentQ4K = true
	s.metalQ4K = metal
	s.mu.Unlock()
}

// SetSessionProfilerFactory attaches an existing model phase/Metal profiler to
// every fresh and restored session. It is an opt-in witness seam; nil is the
// allocation-free production default.
func (s *NativeScheduler) SetSessionProfilerFactory(factory func(NativeSessionLifecycle) *model.PhaseProfiler) {
	s.mu.Lock()
	s.sessionProfiler = factory
	s.mu.Unlock()
}

// EnableQwen35MetalStateIdentityCapture opts exact P32 Qwen Metal admissions
// into the model-owned state-digest receipt. Unsupported sessions fail Admit
// rather than silently omitting the requested witness.
func (s *NativeScheduler) EnableQwen35MetalStateIdentityCapture() {
	s.mu.Lock()
	s.captureQwenState = true
	s.mu.Unlock()
}

// SetDrainDonation selects whether a blocked Complete drain may execute native
// scheduler iterations while it awaits its own tokens. Enabled by default. Disable
// it before the first Admit to retain the scheduler-goroutine-only oracle/fallback.
func (s *NativeScheduler) SetDrainDonation(enabled bool) {
	s.mu.Lock()
	s.drainDonation = enabled
	s.mu.Unlock()
	s.signal()
}

// SetOverlapScheduling controls deferred-token outbox isolation/buffering for
// newly admitted lanes (sizing each lane's token outbox to its decode budget
// rather than capacity 1 so delayed consumers do not stall concurrent batching
// across single-node C=1..64 lanes). This is distinct from SetAsyncScheduling,
// which enables the opt-in 1-step-lag double-buffered forward/publication
// pipeline with -1 output placeholders. NewNativeScheduler starts false
// (historical capacity-1 outbox), while Engine/applyNativeServeKnobs enables it
// by default unless TRANTOR_NATIVE_OVERLAP_SCHEDULING=0.
func (s *NativeScheduler) SetOverlapScheduling(enabled bool) {
	s.mu.Lock()
	s.overlapScheduling = enabled
	s.mu.Unlock()
	s.signal()
}

// OverlapScheduling reports whether deferred-token outbox isolation/buffering
// is enabled for newly admitted lanes.
func (s *NativeScheduler) OverlapScheduling() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.overlapScheduling
}

// SetExplicitOffload records that layerwise offload was explicitly requested
// by config (SGLang explicit-DiT-offload prefetch gate, PR #3331). The flag is
// threaded from config once and is never touched by warmup, so it persists
// across it. The default (false) keeps prefetch off.
func (s *NativeScheduler) SetExplicitOffload(on bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.explicitOffload = on
}

// prefetchAfterWarmup reports whether model prefetch applies: only when
// offload was explicitly requested and compile warmup has finished. Warmup
// itself is unchanged; it only supplies warmedUp.
func (s *NativeScheduler) prefetchAfterWarmup(warmedUp bool) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.explicitOffload && warmedUp
}

// Caps advertises the lifecycle seam (so a consumer negotiates streaming/cancel
// without a type assertion) plus the scheduler's own id token.
func (s *NativeScheduler) Caps() []abi.Capability {
	return []abi.Capability{"engine.native-sched", "engine.continuous-batching", abi.EngineLifecycleCap}
}

// WeightBearing declares that the native scheduler runs model-forwards.
func (s *NativeScheduler) WeightBearing() bool { return true }

// Complete is the one-shot shim every LifecycleEngine offers so it also satisfies
// the bare EngineDriver: admit, drain the stream, return the assembled turn.
func (s *NativeScheduler) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	donate := s.beginBlockedDrain()
	if donate {
		defer s.endBlockedDrain()
	}
	req, err := s.Admit(ctx, c)
	if err != nil {
		return nil, err
	}
	if donate {
		s.drainWithDonation(req.Tokens())
	} else {
		for range req.Tokens() {
		}
	}
	res, err := req.Result()
	if err != nil {
		return nil, err
	}
	if res != nil && res.Call == nil {
		res.Call = c
	}
	return res, nil
}

// Close aborts every outstanding request and stops the scheduler. It cancels each
// live lane's context so the run loop unblocks — even a lane wedged on an undrained
// send — and exits once the lanes retire, so a non-draining consumer can no longer
// leak the loop. Idempotent. A host that wants in-flight requests to FINISH rather
// than abort must drain them before calling Close.
func (s *NativeScheduler) Close() {
	s.mu.Lock()
	s.closed = true
	for _, ln := range s.lanes {
		ln.cancel() // unblock a lane wedged on an undrained send so run() can exit
	}
	for _, ln := range s.waiting {
		ln.cancel() // a never-promoted waiting lane is aborted too, so run() can exit
	}
	for _, ln := range s.preempted {
		ln.cancel() // a swapped/recompute-held lane is aborted too
	}
	if s.asyncPubPending != nil {
		for _, e := range s.asyncPubPending.entries {
			if e != nil {
				e.truncated = true
			}
		}
	}
	if !s.asyncPubActive {
		s.flushDeferredFreesLocked()
	}
	s.notifyAsyncSlotLocked()
	s.mu.Unlock()
	s.signal()
}

// CloseAndWait closes the scheduler and waits until its loop has retired every
// terminal lane. A scheduler that never admitted work is already stopped.
func (s *NativeScheduler) CloseAndWait(ctx context.Context) error {
	s.Close()
	s.mu.Lock()
	runStarted := s.runStarted
	pubActive := s.asyncPubActive
	pubDone := s.asyncPubDone
	s.mu.Unlock()
	if pubActive && pubDone != nil {
		select {
		case <-pubDone:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if !runStarted {
		return nil
	}
	select {
	case <-s.stopped:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *NativeScheduler) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *NativeScheduler) effectiveMaxRunningLocked() int {
	if s.coupler != nil {
		return s.coupler.CoupledMaxRunning(s.maxRunning)
	}
	return s.maxRunning
}

// SetLoRAAdapters applies the global LoRA adapter configuration to the
// scheduler's prefix-cache currency. A configuration that differs from the
// last-applied one bumps the LoRA generation and invalidates every recorded
// prefix hit, so a lane that would have consumed cached KV or logits produced
// under the previous adapters cold-prefills instead (llama.cpp slot reset:
// common/server.cpp compares the global adapter list per request and resets
// slots whose cached prompt predates the change). Re-applying the identical
// configuration is a no-op that preserves recorded hits. Adapter loading is
// untouched; the shared radix tree's entries are not yet generation-keyed, so
// only the recorded per-slot hits are invalidated here.
func (s *NativeScheduler) SetLoRAAdapters(adapters []string) {
	s.mu.Lock()
	changed := !slices.Equal(s.loraAdapters, adapters)
	if changed {
		s.loraAdapters = append([]string(nil), adapters...)
		s.loraGeneration++
	}
	s.mu.Unlock()
	if changed {
		s.invalidateRecordedPrefixHits()
	}
}

// ErrNoWeightDeltaSource is returned when ApplyWeightDelta or RevertWeightDelta
// is called on a scheduler without an attached WeightDeltaSource.
var ErrNoWeightDeltaSource = errors.New("modelengine: no weight delta source attached")

// SetWeightDeltaSource attaches wds to the scheduler and underlying model and
// invalidates any recorded prefix hits that fail CheckSpanEpoch under the new source.
func (s *NativeScheduler) SetWeightDeltaSource(wds *model.WeightDeltaSource) {
	if s == nil {
		return
	}
	s.wds.Store(wds)
	if s.m != nil {
		s.m.SetWeightDeltaSource(wds)
	}
	s.invalidateStalePrefixHitsByEpoch()
}

// WeightDeltaSource returns the attached WeightDeltaSource, if any.
func (s *NativeScheduler) WeightDeltaSource() *model.WeightDeltaSource {
	if s == nil {
		return nil
	}
	return s.wds.Load()
}

// WeightEpoch returns the live weight-epoch stamp from the attached
// WeightDeltaSource, or the model's base weight epoch when no delta source is set.
func (s *NativeScheduler) WeightEpoch() model.WeightEpochStamp {
	if s == nil {
		return model.WeightEpochStamp{}
	}
	if wds := s.wds.Load(); wds != nil {
		return wds.Stamp()
	}
	if s.m != nil {
		return s.m.WeightEpoch()
	}
	return model.WeightEpochStamp{}
}

func (s *NativeScheduler) checkSpanEpoch(stamped model.WeightEpochStamp) error {
	if s == nil {
		return nil
	}
	if wds := s.wds.Load(); wds != nil {
		return kvmmu.CheckSpanEpoch(stamped, wds.Stamp(), wds.DeclarationsSince(stamped.Generation))
	}
	if s.m != nil && stamped != (model.WeightEpochStamp{}) {
		return kvmmu.CheckSpanEpoch(stamped, s.m.WeightEpoch(), nil)
	}
	return nil
}

// ApplyWeightDelta applies d to the attached WeightDeltaSource and invalidates
// any recorded prefix hits whose stamped epoch is no longer compatible.
func (s *NativeScheduler) ApplyWeightDelta(d model.WeightDelta) (model.WeightDeltaReceipt, error) {
	wds := s.wds.Load()
	if wds == nil {
		return model.WeightDeltaReceipt{}, ErrNoWeightDeltaSource
	}
	rec, err := wds.Apply(d)
	if err != nil {
		return rec, err
	}
	s.invalidateStalePrefixHitsByEpoch()
	return rec, nil
}

// RevertWeightDelta reverts the most recent delta on the attached WeightDeltaSource
// and invalidates any recorded prefix hits that fail CheckSpanEpoch.
func (s *NativeScheduler) RevertWeightDelta() (model.WeightDeltaReceipt, error) {
	wds := s.wds.Load()
	if wds == nil {
		return model.WeightDeltaReceipt{}, ErrNoWeightDeltaSource
	}
	rec, err := wds.Revert()
	if err != nil {
		return rec, err
	}
	s.invalidateStalePrefixHitsByEpoch()
	return rec, nil
}

func (s *NativeScheduler) invalidateStalePrefixHitsByEpoch() {
	st := s.getPrefixState()
	if st == nil {
		return
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	released := make(map[*prefixHitInfo]struct{})
	releaseIfStale := func(info *prefixHitInfo) bool {
		if info == nil || !info.hasWeightEpoch {
			return false
		}
		if err := s.checkSpanEpoch(info.weightEpoch); err == nil {
			return false
		}
		if _, seen := released[info]; !seen {
			released[info] = struct{}{}
			if info.boundary != nil && info.ownerTree != nil {
				info.ownerTree.Done(info.boundary)
				info.boundary = nil
			}
		}
		return true
	}
	for sess, info := range st.holderLookups {
		if releaseIfStale(info) {
			delete(st.holderLookups, sess)
		}
	}
	for ln, info := range st.laneLookups {
		if releaseIfStale(info) {
			delete(st.laneLookups, ln)
		}
	}
}

// LoRAGeneration reports the current LoRA configuration generation: bumped
// exactly once per genuine global adapter-config change and stable across
// identical re-application.
func (s *NativeScheduler) LoRAGeneration() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loraGeneration
}

// invalidateRecordedPrefixHits releases every recorded prefix-hit boundary
// lease and drops the per-session and per-lane hit records, so the next
// prefill iteration cold-prefills instead of consuming KV produced under a
// superseded LoRA configuration. Lane hits alias their holder's record, so
// each distinct record is released exactly once; this mirrors the per-session
// cleanup in clearPrefixLookup at scheduler scope.
func (s *NativeScheduler) invalidateRecordedPrefixHits() {
	st := s.getPrefixState()
	if st == nil {
		return
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	released := make(map[*prefixHitInfo]struct{}, len(st.holderLookups)+len(st.laneLookups))
	for _, info := range st.holderLookups {
		if info == nil {
			continue
		}
		if _, seen := released[info]; seen {
			continue
		}
		released[info] = struct{}{}
		if info.boundary != nil && info.ownerTree != nil {
			info.ownerTree.Done(info.boundary)
			info.boundary = nil
		}
	}
	for _, info := range st.laneLookups {
		if info == nil {
			continue
		}
		if _, seen := released[info]; seen {
			continue
		}
		released[info] = struct{}{}
		if info.boundary != nil && info.ownerTree != nil {
			info.ownerTree.Done(info.boundary)
			info.boundary = nil
		}
	}
	st.holderLookups = make(map[*model.Session]*prefixHitInfo)
	st.laneLookups = make(map[*schedLane]*prefixHitInfo)
}

// nativePrefixKey is a prefix-cache key that carries the LoRA adapter
// generation it was built under (llama.cpp per-entry LoRA settings tracking,
// PR #3324), so identical prompt bytes under different adapters never hit.
type nativePrefixKey struct {
	AdapterGen uint64
	Prompt     string
}

func nativePrefixCacheKey(adapterGen uint64, prompt []int) nativePrefixKey {
	var b strings.Builder
	for i, tok := range prompt {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(tok))
	}
	return nativePrefixKey{AdapterGen: adapterGen, Prompt: b.String()}
}
