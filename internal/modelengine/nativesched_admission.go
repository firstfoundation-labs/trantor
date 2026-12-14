package modelengine

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"

	"firstfoundation.si/trantor/internal/abi"
	"firstfoundation.si/trantor/internal/cachemeta"
	"firstfoundation.si/trantor/internal/dispatchtick"
	"firstfoundation.si/trantor/internal/model"
)

//
// Adapted from TensorRT-LLM's unified KV cache manager, which centralizes block
// (page) ownership, per-request reservations, and storage-layout identity in a
// single resource manager instead of scattered per-path caches:
// NVIDIA/TensorRT-LLM tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py
// AFFILIATES). Go concept adaptation, not copied upstream code. This packet
// introduces the interface and ledger behind the scheduler's call sites; it
// does not migrate the admission/prefill bookkeeping yet.

// NativeKVLayoutVersion numbers the paged-KV block layout generation a manager
// was opened under. Every acquire and release is stamped with the version its
// caller believes current; a mismatch means the caller holds state from before
// a layout change and must be refused rather than mixed into the live pool.
type NativeKVLayoutVersion uint32

// NativeKVLayoutV1 is the first native paged-KV layout: one uniform block size
// for every layer, blocks addressed by dense integer ids.
const NativeKVLayoutV1 NativeKVLayoutVersion = 1

// ErrNativeKVLayoutMismatch reports an acquire or release presented under a
// layout version different from the one the manager was opened with. Callers
// may use errors.Is.
var ErrNativeKVLayoutMismatch = errors.New("modelengine: native KV layout mismatch")

// ErrNativeKVExhausted reports an acquire that would exceed the manager's fixed
// block budget. Callers may use errors.Is.
var ErrNativeKVExhausted = errors.New("modelengine: native KV blocks exhausted")

// NativeKVManager is the unified paged-KV block ledger: one owner of the block
// pool, its versioned layout, and every per-owner reservation. Admission and
// prefill ask the manager for blocks instead of keeping scattered per-path
// caches. All methods are safe for concurrent use.
type NativeKVManager interface {
	// Acquire reserves n blocks for owner and returns the granted block ids
	// plus the manager's layout version. It fails with
	// ErrNativeKVLayoutMismatch when want differs from the manager's layout
	// version and with ErrNativeKVExhausted when the pool cannot cover n.
	// Re-acquiring an owner extends its reservation.
	Acquire(owner string, n int, want NativeKVLayoutVersion) ([]int, NativeKVLayoutVersion, error)
	// Release returns owner's whole reservation to the pool. It fails with
	// ErrNativeKVLayoutMismatch when got differs from the manager's layout
	// version, leaving the reservation intact. Releasing an unknown owner is
	// an idempotent no-op.
	Release(owner string, got NativeKVLayoutVersion) error
	// Layout reports the manager's current layout version.
	Layout() NativeKVLayoutVersion
	// Used reports how many blocks live owners currently hold.
	Used() int
	// Free reports how many blocks are idle in the pool.
	Free() int
}

// SelectNativeKVManager applies the native scheduler's manager-selection rule:
// the unified paged manager always owns the block pool; a non-positive capacity
// selects its zero-budget form, which refuses every acquire with
// ErrNativeKVExhausted until a later packet sizes the pool.
func SelectNativeKVManager(capacity int, layout NativeKVLayoutVersion) NativeKVManager {
	return NewNativePagedKVManager(capacity, layout)
}

// NewNativePagedKVManager opens a unified paged-KV manager over capacity blocks
// (ids 0..capacity-1) under layout version layout. A non-positive capacity
// yields a zero-budget manager whose acquires all fail with
// ErrNativeKVExhausted. Grants come out ascending from the low end of the pool,
// and releases push blocks back so a re-grant round-trips the exact ids.
func NewNativePagedKVManager(capacity int, layout NativeKVLayoutVersion) *nativePagedKVManager {
	if capacity < 0 {
		capacity = 0
	}
	m := &nativePagedKVManager{cap: capacity, layout: layout, owners: make(map[string][]int)}
	for i := capacity - 1; i >= 0; i-- {
		m.free = append(m.free, i)
	}
	return m
}

// nativePagedKVManager is the default NativeKVManager: a fixed pool of block
// ids doled out from a free stack, with per-owner reservations tracked so
// Release returns exactly what Acquire granted.
type nativePagedKVManager struct {
	mu     sync.Mutex
	cap    int
	layout NativeKVLayoutVersion
	free   []int // idle block ids, top of stack last
	owners map[string][]int
	used   int
}

func (m *nativePagedKVManager) Acquire(owner string, n int, want NativeKVLayoutVersion) ([]int, NativeKVLayoutVersion, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if want != m.layout {
		return nil, m.layout, ErrNativeKVLayoutMismatch
	}
	if n <= 0 {
		return nil, m.layout, nil
	}
	if m.used+n > m.cap {
		return nil, m.layout, ErrNativeKVExhausted
	}
	blocks := make([]int, n)
	for i := range blocks {
		top := len(m.free) - 1
		blocks[i] = m.free[top]
		m.free = m.free[:top]
	}
	m.owners[owner] = append(m.owners[owner], blocks...)
	m.used += n
	return blocks, m.layout, nil
}

func (m *nativePagedKVManager) Release(owner string, got NativeKVLayoutVersion) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if got != m.layout {
		return ErrNativeKVLayoutMismatch
	}
	blocks, ok := m.owners[owner]
	if !ok {
		return nil
	}
	delete(m.owners, owner)
	// Push back reversed so the next grant of the same count recovers the
	// original ascending ids: the pool round-trips.
	for i := len(blocks) - 1; i >= 0; i-- {
		m.free = append(m.free, blocks[i])
	}
	m.used -= len(blocks)
	return nil
}

func (m *nativePagedKVManager) Layout() NativeKVLayoutVersion {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.layout
}

func (m *nativePagedKVManager) Used() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.used
}

func (m *nativePagedKVManager) Free() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.cap - m.used
}

// Admit registers one request. By default it preserves the historical synchronous
// prefill-before-enqueue path. A qualification-selected dense host packed lane or
// an explicitly enabled, supported Qwen Q4_K lane instead
// enters WAITING in PREFILLING state and lets runIteration advance one bounded prompt
// chunk before returning to decode work. A surviving lane's output remains independent
// of promotion timing because each lane owns its KV and decode state.
// Optional c.Meta["priority"] is a signed decimal integer (lower is more important),
// captured at admission. Missing, malformed, or out-of-range values default to 0.
// Priority is metadata only; it does not change promotion or preemption policy.
func (s *NativeScheduler) Admit(ctx context.Context, c *abi.ToolCall) (abi.EngineRequest, error) {
	return s.AdmitWithHint(ctx, c, dispatchtick.WaveHint{})
}

func (s *NativeScheduler) AdmitWithHint(ctx context.Context, c *abi.ToolCall, hint dispatchtick.WaveHint) (abi.EngineRequest, error) {
	s.mu.Lock()
	closed := s.closed
	s.mu.Unlock()
	if closed {
		return nil, errSchedClosed
	}
	return s.admitPrepared(ctx, c, hint, s.prepare(ctx, c, s.m))
}

// AdmitTokenIDs admits one exact token sequence through the ordinary native
// scheduler lifecycle. It exists for modelbench and deterministic engine
// witnesses that must bind exact artifact token IDs instead of byte tokenization.
func (s *NativeScheduler) AdmitTokenIDs(ctx context.Context, name string, prompt []int) (abi.EngineRequest, error) {
	call := &abi.ToolCall{Tool: name}
	return s.admitPrepared(ctx, call, dispatchtick.WaveHint{}, schedPrepare{prompt: append([]int(nil), prompt...)})
}

func (s *NativeScheduler) admitPrepared(ctx context.Context, c *abi.ToolCall, hint dispatchtick.WaveHint, prep schedPrepare) (request abi.EngineRequest, admissionErr error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, errSchedClosed
	}
	overlap := s.overlapScheduling
	ta := s.transferAdmission
	s.mu.Unlock()

	if strings.TrimSpace(c.Meta["swa_bounded_replay"]) == "1" || os.Getenv("TRANTOR_MODELENGINE_SWA_REPLAY") == "1" {
		if err := SwaBoundedReplayGate(SwaBoundedReplayConfig{
			PromptLogprobs:   strings.TrimSpace(c.Meta["prompt_logprobs"]) == "1",
			PrefillCudaGraph: strings.TrimSpace(c.Meta["prefill_cuda_graph"]) == "1",
			DPAttention:      strings.TrimSpace(c.Meta["dp_attention"]) == "1",
		}); err != nil {
			return nil, err
		}
	}

	var transferExecSlot, transferSlot bool
	if ta != nil {
		dec := ta.TryAdmit(TransferRequest{
			ID:            c.Tool,
			NeedsTransfer: strings.TrimSpace(c.Meta["kv_transfer"]) == "1",
		})
		if dec.Verdict == cachemeta.AdmissionDefer {
			return nil, ErrTransferAdmissionDeferred
		}
		transferExecSlot = dec.ExecutionSlot
		transferSlot = dec.TransferSlot
	}

	prompt := prep.prompt
	if len(prompt) == 0 {
		prompt = []int{0}
	}
	q4k := prep.q4k || s.residentQ4K
	kvReuseHits, kvPinned, kvPinUntil := nativeKVBMHintsFromMeta(c.Meta)
	priority, err := strconv.Atoi(strings.TrimSpace(c.Meta["priority"]))
	if err != nil {
		priority = 0
	}
	var kvCont *kvContinuation
	if nativeEnvOn("TRANTOR_MODELENGINE_KV_CONTINUATION") {
		if h, herr := strconv.ParseUint(strings.TrimSpace(c.Meta["kv_continuation_handle"]), 10, 64); herr == nil && h > 0 {
			if d, derr := strconv.Atoi(strings.TrimSpace(c.Meta["kv_continuation_depth"])); derr == nil && d > 0 {
				kvCont = &kvContinuation{Handle: h, Depth: d}
			}
		}
	}

	cctx, cancel := context.WithCancel(ctx)
	ln := &schedLane{
		sched:            s,
		ctx:              cctx,
		cancel:           cancel,
		tool:             c.Tool,
		prompt:           append([]int(nil), prompt...),
		putCtx:           ctx,
		tok:              prep.tok,
		q4k:              q4k,
		prefillQ4K:       prep.q4k,
		kvReuseHits:      kvReuseHits,
		kvPinned:         kvPinned,
		kvPinUntil:       kvPinUntil,
		kvCont:           kvCont,
		tokens:           newNativeRequestOutboxForLane(overlap, 0),
		done:             make(chan struct{}),
		hint:             hint,
		priority:         priority,
		transferExecSlot: transferExecSlot,
		transferSlot:     transferSlot,
	}

	defer func() {
		if admissionErr != nil {
			s.releaseLaneBookkeeping(ln)
			cancel()
		}
	}()

	s.mu.Lock()
	if err := s.queueBoundsRejectLocked(len(prompt)); err != nil {
		s.mu.Unlock()
		return nil, err
	}
	if s.qwenPrefillTokens >= nativeQwenPrefillMinChunkTokens &&
		prep.q4k &&
		q4k &&
		s.qwenPrefillCap != nil &&
		s.qwenPrefillCap.model == s.m &&
		nativeQwenResidentAppendEligible(s.m.Cfg, len(prompt)) {
		ln.prefillChunkTokens = s.qwenPrefillTokens
	}
	if s.packedPrefillCandidateLocked(ln) {
		ln.packedPrefill = true
		ln.prefillChunkTokens = model.PackedPrefillMaxTokens
	}
	capacityGateEnabled := s.effectiveMaxRunningLocked() > 0 && s.preemptionEnabledLocked()
	if capacityGateEnabled {
		allocation := s.canMaterializeLaneLocked(ln)
		if allocation == nativeAllocationNever {
			s.mu.Unlock()
			return nil, ErrNativePromptExceedsKVCapacity
		}
		deferredAhead := len(s.preempted) > 0
		for _, waitingLane := range s.waiting {
			if !waitingLane.materializing && waitingLane.sess == nil {
				deferredAhead = true
			}
		}
		deferMaterialization := deferredAhead || allocation == nativeAllocationLater
		if deferMaterialization {
			if s.closed {
				s.mu.Unlock()
				return nil, errSchedClosed
			}
			if err := ctx.Err(); err != nil {
				s.mu.Unlock()
				return nil, err
			}
			s.seqNo++
			ln.seqNo = s.seqNo
			s.enqueueNewWaitingLocked(ln)
			materializationPending := false
			for _, waitingLane := range s.waiting {
				if waitingLane.materializing {
					materializationPending = true
					break
				}
			}
			s.mu.Unlock()
			if !materializationPending {
				s.started.Do(func() {
					s.mu.Lock()
					s.runStarted = true
					s.mu.Unlock()
					go s.run()
				})
			}
			s.signal()
			return ln, nil
		}
		ln.materializing = true
		s.seqNo++
		ln.seqNo = s.seqNo
		s.enqueueNewWaitingLocked(ln)
		s.mu.Unlock()

		candidate := *ln
		initializationErr := s.initializeLaneExecution(&candidate)
		s.mu.Lock()
		removeReservation := func() {
			for index, waitingLane := range s.waiting {
				if waitingLane == ln {
					s.waiting = append(s.waiting[:index], s.waiting[index+1:]...)
					return
				}
			}
		}
		switch {
		case initializationErr != nil:
			removeReservation()
		case s.closed:
			removeReservation()
			s.closeLaneSession(candidate.sess)
			initializationErr = errSchedClosed
		case ctx.Err() != nil:
			removeReservation()
			s.closeLaneSession(candidate.sess)
			initializationErr = ctx.Err()
		default:
			switch s.canMaterializeLaneLocked(ln) {
			case nativeAllocationNever:
				removeReservation()
				s.closeLaneSession(candidate.sess)
				initializationErr = ErrNativePromptExceedsKVCapacity
			case nativeAllocationLater:
				s.closeLaneSession(candidate.sess)
				ln.materializing = false
			default:
				ln.sess = candidate.sess
				ln.logits = candidate.logits
				ln.state = candidate.state
				ln.promptCursor = candidate.promptCursor
				ln.promptLen = candidate.promptLen
				ln.prefillChunkTokens = candidate.prefillChunkTokens
				ln.packedPrefill = candidate.packedPrefill
				ln.materializing = false
			}
		}
		waitingRemains := len(s.waiting) > 0
		s.mu.Unlock()
		if initializationErr != nil {
			if waitingRemains {
				s.started.Do(func() {
					s.mu.Lock()
					s.runStarted = true
					s.mu.Unlock()
					go s.run()
				})
				s.signal()
			}
			return nil, initializationErr
		}
		s.started.Do(func() {
			s.mu.Lock()
			s.runStarted = true
			s.mu.Unlock()
			go s.run()
		})
		s.signal()
		return ln, nil
	}
	s.mu.Unlock()

	if err := s.initializeLaneExecution(ln); err != nil {
		return nil, err
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		// A shutdown that began during synchronous prefill has already retired the
		// run loop; publishing this lane would orphan its request and KV-bearing
		// session. Reject it and release the freshly created session exactly once.
		s.closeLaneSession(ln.sess)
		return nil, errSchedClosed
	}
	if err := ctx.Err(); err != nil {
		s.mu.Unlock()
		s.closeLaneSession(ln.sess)
		return nil, err
	}
	s.seqNo++
	ln.seqNo = s.seqNo
	s.enqueueNewWaitingLocked(ln)
	s.mu.Unlock()

	s.started.Do(func() {
		s.mu.Lock()
		s.runStarted = true
		s.mu.Unlock()
		go s.run()
	})
	s.signal()
	return ln, nil
}

// enqueueNewWaitingLocked publishes a fresh lane's first queue entry. The
// timestamp belongs to this transition, not request arrival or synchronous
// prefill before enqueue. Caller holds mu; requeues must not call this helper.
func (s *NativeScheduler) enqueueNewWaitingLocked(ln *schedLane) {
	if s.recorder != nil {
		ln.queueEnteredAt = s.now()
		ln.queueWaitPending = true
	}
	if bookkeeper := s.kvLoadBookkeeper; bookkeeper != nil && ln.kvLoadOwner == nil {
		reqID := fmt.Sprintf("lane-%d", ln.seqNo)
		if err := bookkeeper.StartLoad(reqID, max(1, nativePromptBlocks(len(ln.prompt), nativeKVDefaultBlockTokens))); err == nil {
			ln.kvLoadOwner = bookkeeper
			ln.kvLoadReqID = reqID
		}
	}
	s.waiting = append(s.waiting, ln)
}

func (s *NativeScheduler) initializeLaneExecution(ln *schedLane) error {
	prefillTokens, restoredDepth := planKVContinuation(nativeEnvOn("TRANTOR_MODELENGINE_KV_CONTINUATION"), ln.kvCont, len(ln.prompt))
	if restoredDepth > 0 && prefillTokens >= 0 {
		ln.kvReuseHits += restoredDepth
	}
	sess := s.newLaneSession(ln.q4k, NativeSessionFresh)
	if s.captureQwenState {
		if err := sess.EnableQwen35MetalStateIdentityReceipt(ln.prompt); err != nil {
			sess.Close()
			return err
		}
	}
	prefillChunkTokens := s.qwenPrefillChunkBudget(schedPrepare{prompt: ln.prompt, tok: ln.tok, q4k: ln.prefillQ4K}, sess, len(ln.prompt))
	if ln.packedPrefill {
		if sess.PackedPrefillEligible() {
			prefillChunkTokens = model.PackedPrefillMaxTokens
		} else {
			ln.packedPrefill = false
		}
	}
	state := schedLaneDecode
	promptCursor := len(ln.prompt)
	promptLen := len(ln.prompt)
	var logits []float32
	if prefillChunkTokens == 0 {
		if s.inBatchDedupEligible(sess, ln.prompt) {
			var err error
			logits, err = s.prefillCoalesced(ln.ctx, sess, ln.prompt)
			if err != nil {
				s.closeLaneSession(sess)
				return err
			}
		} else {
			logits = s.coldPrefillSync(sess, ln.prompt)
		}
		if s.captureQwenState {
			executed, err := sess.FinalizeQwen35MetalStateIdentityReceipt()
			if err != nil || !executed {
				sess.Close()
				if err == nil {
					err = errors.New("modelengine: Qwen Metal state identity was not executed")
				}
				return err
			}
			receipt, ok := sess.Qwen35MetalStateIdentityReceipt()
			if !ok {
				sess.Close()
				return errors.New("modelengine: Qwen Metal state identity receipt unavailable")
			}
			s.mu.Lock()
			s.qwenStateReceipts = append(s.qwenStateReceipts, receipt)
			s.mu.Unlock()
		}
	} else {
		state = schedLanePrefilling
		promptCursor = 0
		promptLen = 0
	}
	ln.sess = sess
	ln.logits = logits
	ln.state = state
	ln.promptCursor = promptCursor
	ln.promptLen = promptLen
	ln.prefillChunkTokens = prefillChunkTokens
	s.elastic.laneStarted(ln, len(ln.prompt))
	return nil
}

func nativePromptBlocks(promptTokens, blockTokens int) int {
	if promptTokens <= 0 {
		promptTokens = 1
	}
	if blockTokens <= 0 {
		blockTokens = 1
	}
	return 1 + (promptTokens-1)/blockTokens
}

func (s *NativeScheduler) lanePromptBlocksLocked(ln *schedLane) int {
	if ln == nil {
		return 0
	}
	return nativePromptBlocks(len(ln.prompt), s.blockTokensLocked())
}

// canMaterializeLaneLocked combines the scheduler's state-slot and paged-KV
// capacity checks. Preempted lanes are intentionally absent: their resident KV
// has already been swapped or dropped. The candidate is excluded from existing
// reservations so this works both before enqueue and during promotion rechecks.
func (s *NativeScheduler) canMaterializeLaneLocked(candidate *schedLane) nativeAllocationStatus {
	maxRun := s.effectiveMaxRunningLocked()
	if maxRun <= 0 {
		return nativeAllocationOK
	}
	need := s.lanePromptBlocksLocked(candidate)
	if s.preemption.Mode == NativePreemptRecompute && need > s.preemption.MaxBlocks {
		return nativeAllocationNever
	}

	stateReservations := 0
	reservedBlocks := 0
	seen := make(map[*schedLane]struct{}, len(s.lanes)+len(s.waiting))
	reserve := func(ln *schedLane) {
		if ln == nil || ln == candidate || ln.terminal {
			return
		}
		if _, duplicate := seen[ln]; duplicate {
			return
		}
		seen[ln] = struct{}{}
		stateReservations++
		blocks := s.laneKVBlocksLocked(ln)
		if ln.numOutputPlaceholders > 0 {
			if withPlaceholders := s.laneKVBlocksWithPlaceholdersLocked(ln); withPlaceholders > blocks {
				blocks = withPlaceholders
			}
		}
		if ln.materializing || ln.sess == nil || (ln.packedPrefill && ln.state == schedLanePrefilling) {
			// Selected empty/partial packed owners retain their full prompt reservation
			// until DECODE; resident bytes alone undercount unfinished growth.
			blocks = s.lanePromptBlocksLocked(ln)
		}
		reservedBlocks += blocks
	}
	for _, ln := range s.lanes {
		reserve(ln)
	}
	for _, ln := range s.waiting {
		if ln.materializing || ln.sess != nil {
			reserve(ln)
		}
	}
	if nativeEnvBool("TRANTOR_MODELENGINE_ATOMIC_KV_ADMISSION", true) {
		maxBlocks := max(need, reservedBlocks+need)
		freeBlocks := need
		if s.preemption.Mode == NativePreemptRecompute {
			maxBlocks = s.preemption.MaxBlocks
			freeBlocks = s.preemption.MaxBlocks - reservedBlocks
		}
		dec, err := PlanCoherentPromptAdmission(DPAdmissionRequest{
			PromptTokens:     len(candidate.prompt),
			NeededBlocks:     need,
			FreeBlocks:       freeBlocks,
			MaxBlocks:        maxBlocks,
			NeededStateSlots: 1,
			FreeStateSlots:   maxRun - stateReservations,
			MaxStateSlots:    maxRun,
		})
		if err != nil {
			return nativeAllocationNever
		}
		if dec.Defer {
			return nativeAllocationLater
		}
		return nativeAllocationOK
	}
	if maxRun > 0 && stateReservations >= maxRun {
		return nativeAllocationLater
	}
	// Swap policies deliberately materialize overlapping lanes, then relieve
	// pressure through their configured backing store. Recompute has no backing
	// allocation, so it uses the hard prompt-capacity decision.
	if s.preemption.Mode != NativePreemptRecompute {
		return nativeAllocationOK
	}
	if reservedBlocks > s.preemption.MaxBlocks-need {
		return nativeAllocationLater
	}
	return nativeAllocationOK
}

// ErrNativeQueueBound is the sentinel every queue-bound rejection unwraps to.
var ErrNativeQueueBound = errors.New("modelengine: native scheduler queue bound exceeded")

// NativeQueueBoundError is the typed rejection returned at enqueue once the
// waiting queue holds max requests or tokens.
type NativeQueueBoundError struct {
	Reason string // "requests" or "tokens"
	Limit  int
	Queued int // queued before the rejected request, plus that request for tokens
}

func (e *NativeQueueBoundError) Error() string {
	return ErrNativeQueueBound.Error() + ": " + e.Reason + " " + strconv.Itoa(e.Queued) + " > limit " + strconv.Itoa(e.Limit)
}

func (e *NativeQueueBoundError) Unwrap() error { return ErrNativeQueueBound }

// SetQueueBounds bounds the waiting queue at admission: reqs caps queued
// requests, tokens caps queued prompt tokens including the new request. A
// value <= 0 disables that bound (the default, today's behaviour). Running
// lanes and preemption are untouched.
func (s *NativeScheduler) SetQueueBounds(reqs, tokens int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.maxQueuedReqs, s.maxQueuedTokens = max(reqs, 0), max(tokens, 0)
}

// queueBoundsRejectLocked reports the typed rejection for a new request of
// promptTokens, or nil when admitted. Caller holds mu.
func (s *NativeScheduler) queueBoundsRejectLocked(promptTokens int) error {
	if s.maxQueuedReqs > 0 && len(s.waiting) >= s.maxQueuedReqs {
		return &NativeQueueBoundError{Reason: "requests", Limit: s.maxQueuedReqs, Queued: len(s.waiting) + 1}
	}
	if s.maxQueuedTokens > 0 {
		queued := promptTokens
		for _, ln := range s.waiting {
			queued += len(ln.prompt)
		}
		if queued > s.maxQueuedTokens {
			return &NativeQueueBoundError{Reason: "tokens", Limit: s.maxQueuedTokens, Queued: queued}
		}
	}
	return nil
}

var ErrTransferAdmissionDeferred = errors.New("modelengine: transfer admission deferred")

func (s *NativeScheduler) EnableKVLoadBookkeeping(poolSize int) error {
	bk, err := NewKVLoadBookkeeper(poolSize)
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.kvLoadBookkeeper = bk
	s.mu.Unlock()
	return nil
}

func (s *NativeScheduler) KVLoadAggregates() (KVLoadAggregates, bool) {
	s.mu.Lock()
	bk := s.kvLoadBookkeeper
	s.mu.Unlock()
	if bk == nil {
		return KVLoadAggregates{}, false
	}
	return bk.Aggregates(), true
}

func (s *NativeScheduler) SetTransferAdmission(executionSlots, transferSlots int) error {
	ta, err := NewTransferAdmission(executionSlots, transferSlots)
	if err != nil {
		return err
	}
	s.mu.Lock()
	if current := s.transferAdmission; current != nil {
		current.mu.Lock()
		current.execCap, current.transferCap = executionSlots, transferSlots
		current.mu.Unlock()
	} else {
		s.transferAdmission = ta
	}
	s.mu.Unlock()
	return nil
}

func (s *NativeScheduler) TransferAdmissionStats() (TransferAdmissionStats, bool) {
	s.mu.Lock()
	ta := s.transferAdmission
	s.mu.Unlock()
	if ta == nil {
		return TransferAdmissionStats{}, false
	}
	return ta.Stats(), true
}

func (s *NativeScheduler) releaseLaneBookkeeping(ln *schedLane) {
	if ln == nil {
		return
	}
	if bookkeeper := ln.kvLoadOwner; bookkeeper != nil {
		_ = bookkeeper.FinishLoad(ln.kvLoadReqID)
		_ = bookkeeper.ReleaseLoad(ln.kvLoadReqID)
		ln.kvLoadOwner = nil
		ln.kvLoadReqID = ""
	}
	if ln.transferSlot {
		s.transferAdmission.ReleaseTransfer()
		ln.transferSlot = false
	}
	if ln.transferExecSlot {
		s.transferAdmission.ReleaseExecution()
		ln.transferExecSlot = false
	}
}
