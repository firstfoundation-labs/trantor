package modelengine

import (
	"errors"
	"fmt"
	"slices"
)

// ValidateBatchSequences checks a caller-composed decode batch against the
// scheduler's active set BEFORE dispatch: every sequence id must belong to a
// non-terminal lane this scheduler admitted — running (lanes), waiting, or
// preempted. The first unknown sequence in input order is refused with a
// BatchSequenceError, and no slot, queue, counter, or session state changes on
// refusal. Known sequences pass in their given order; the check reorders
// nothing and assigns no slots.
//
// llama_batch_allocr::init at pinned revision
// allocated set is refused before the allocator touches slot state instead of
// corrupting it. Concept adaptation, not copied code: the upstream guard
// protects per-token sequence-set bookkeeping; here the active set is the
// scheduler's live lane population keyed by the stable admission UID
// (schedLane.seqNo).
func (s *NativeScheduler) ValidateBatchSequences(seqNos []int64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	active := make(map[int64]struct{}, len(s.lanes)+len(s.waiting)+len(s.preempted))
	for _, ln := range s.lanes {
		if !ln.terminal {
			active[ln.seqNo] = struct{}{}
		}
	}
	for _, ln := range s.waiting {
		if !ln.terminal {
			active[ln.seqNo] = struct{}{}
		}
	}
	for _, ln := range s.preempted {
		if !ln.terminal {
			active[ln.seqNo] = struct{}{}
		}
	}
	for _, seqNo := range seqNos {
		if _, ok := active[seqNo]; !ok {
			return &BatchSequenceError{SeqNo: seqNo}
		}
	}
	return nil
}

// SkipDraftsReason is the closed vocabulary for a skip=true verdict: why the
// drafts a drafter would stage after the step are SURE to be unused.
type SkipDraftsReason string

const (
	// SkipDraftsPrefillChunk marks a prefill execution that ran only
	// non-final chunks: every scheduled lane sampled nothing, so no next
	// decode step exists to verify drafts against.
	SkipDraftsPrefillChunk SkipDraftsReason = "prefill_chunk"
	// SkipDraftsTerminalToken marks a step after which every scheduled lane
	// left without a draft-consuming next step: each lane either retired or
	// staged its last output token (EOS observed, or the genTokens cap
	// reached even if every draft rejects). Stop tokens and strings cannot
	// be known in advance, so no other ground earns skip=true.
	SkipDraftsTerminalToken SkipDraftsReason = "terminal_token"
)

// SkipDraftsDecision is one completed model execution's skip-drafts verdict.
// Skip=true tells the MTP self-speculation path to propose K=0 drafts: the
// drafts it would stage after this execution are SURE to be unused, so the
// drafter forward and the draft KV writes it would make are skipped entirely.
// Acceptance accounting of previously staged drafts is unaffected.
type SkipDraftsDecision struct {
	Iteration uint64
	Skip      bool
	Reason    SkipDraftsReason // zero when Skip is false
}

// SkipDraftsReceipt counts skip-drafts verdicts since scheduler construction.
// Steps counts every prefill/decode phase that produced a verdict; Skipped
// counts the skip=true subset, split by the closed reason vocabulary.
type SkipDraftsReceipt struct {
	Steps          uint64
	Skipped        uint64
	PrefillChunks  uint64
	TerminalTokens uint64
}

// SetSkipDraftsObserver installs the per-execution verdict sink the MTP
// self-speculation path consumes to skip the drafter forward (K=0 drafts).
// Verdicts arrive in execution order, outside the scheduler mutex. Nil
// (default) keeps the scheduler allocation-free; in-package tests inject a
// witness instead.
func (s *NativeScheduler) SetSkipDraftsObserver(obs func(SkipDraftsDecision)) {
	s.mu.Lock()
	s.skipDraftsObserver = obs
	s.mu.Unlock()
}

// SkipDraftsReceipt reports the skip-drafts verdict ledger.
func (s *NativeScheduler) SkipDraftsReceipt() SkipDraftsReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return SkipDraftsReceipt{
		Steps:          s.skipDraftsSteps,
		Skipped:        s.skipDraftsSkipped,
		PrefillChunks:  s.skipDraftsPrefillChunks,
		TerminalTokens: s.skipDraftsTerminalTokens,
	}
}

// laneDraftsUnusedLocked reports whether drafts proposed after the execution
// that just completed are SURE to be unused for this lane. Adaptation of
// vLLM's _drafts_unused predicate (vllm/v1/core/sched/scheduler.py:483-525,
// with the can_skip_drafts gate :311-315 @ae065918, Apache-2.0): drafts are
// verified in the lane's next decode step, and that step either never samples
// (a non-final prefill chunk, num_computed+num_new < num_tokens) or publishes
// the lane's last output token. Caller holds s.mu.
func (s *NativeScheduler) laneDraftsUnusedLocked(ln *schedLane, prefillPhase bool) (bool, SkipDraftsReason) {
	if ln.terminal {
		return true, SkipDraftsTerminalToken
	}
	if prefillPhase {
		// Still PREFILLING after its chunk: the cursor sits short of the
		// prompt tail, so the step sampled nothing. A lane that transitioned
		// to DECODE (final chunk, or a full prefix-cache hit that consumed
		// the whole prompt without a forward) keeps its draft opportunity in
		// the decode phase and reports not-unused here — conservative, never
		// a missed skip.
		return ln.state == schedLanePrefilling, SkipDraftsPrefillChunk
	}
	// Decode phase: the step's sampled token is the freshly staged deferred
	// token; done marks the last output token (EOS or the genTokens cap).
	return ln.deferredToken != nil && ln.deferredToken.done, SkipDraftsTerminalToken
}

// noteStepSkipDrafts evaluates and records the skip-drafts verdict for one
// completed model execution over its scheduled lane set. prefillPhase marks
// an execution that carried only prefill chunks; otherwise it is a decode
// step. The verdict is the AND over scheduled lanes of
// laneDraftsUnusedLocked — vLLM proposes K=0 drafts only when the predicate
// holds for EVERY scheduled request (scheduler.py:1528-1530 per-request OR
// into drafts_needed, :1693 skip_drafts=not drafts_needed @ae065918).
// Caller must not hold s.mu; the observer, when set, is invoked outside it.
func (s *NativeScheduler) noteStepSkipDrafts(iteration uint64, prefillPhase bool, lanes []*schedLane) {
	if len(lanes) == 0 {
		return
	}
	s.mu.Lock()
	skip := true
	var reason SkipDraftsReason
	for _, ln := range lanes {
		unused, r := s.laneDraftsUnusedLocked(ln, prefillPhase)
		if !unused {
			skip = false
			reason = "" // a keep-drafts verdict carries no reason
			break
		}
		if reason == "" {
			reason = r
		}
	}
	s.skipDraftsSteps++
	if skip {
		s.skipDraftsSkipped++
		switch reason {
		case SkipDraftsPrefillChunk:
			s.skipDraftsPrefillChunks++
		case SkipDraftsTerminalToken:
			s.skipDraftsTerminalTokens++
		}
	}
	obs := s.skipDraftsObserver
	s.mu.Unlock()
	if obs != nil {
		obs(SkipDraftsDecision{Iteration: iteration, Skip: skip, Reason: reason})
	}
}

// noteQwenPrefillSkipDrafts records the verdict for the qwen bounded-prefill
// route once advanceQwenPrefill returns. The chunk counts as executed only
// when the lane's cursor actually advanced (budget-starved steps yield
// unchanged; error paths finish the lane without moving it), so no verdict
// is minted for a step that ran no forward. Caller must not hold s.mu.
func (s *NativeScheduler) noteQwenPrefillSkipDrafts(iteration uint64, ln *schedLane, cursorBefore int) {
	s.mu.Lock()
	advanced := ln.promptCursor > cursorBefore
	s.mu.Unlock()
	if advanced {
		s.noteStepSkipDrafts(iteration, true, []*schedLane{ln})
	}
}

// notePackedPrefillSkipDrafts records the verdict for a packed-prefill
// execution over the lanes whose cursors advanced; declined batches move no
// cursor and mint no verdict. cursors parallels candidates. Caller must not
// hold s.mu.
func (s *NativeScheduler) notePackedPrefillSkipDrafts(iteration uint64, candidates []*schedLane, cursors []int) {
	s.mu.Lock()
	advanced := make([]*schedLane, 0, len(candidates))
	for i, ln := range candidates {
		if ln.promptCursor > cursors[i] {
			advanced = append(advanced, ln)
		}
	}
	s.mu.Unlock()
	s.noteStepSkipDrafts(iteration, true, advanced)
}

// SetMaxTokensPerStep bounds the tokens one scheduler step may spend: every running
// decode lane costs 1 and a prefilling lane costs its next prompt chunk. Waiting lanes
// that do not fit the remaining budget are skipped, not blocking later lanes that do.
// n<=0 disables the budget (the default; promotion is then gated by maxRunning only).
func (s *NativeScheduler) SetMaxTokensPerStep(n int) {
	s.mu.Lock()
	s.maxTokensPerStep = n
	s.mu.Unlock()
	s.signal()
}

// SetSpecAdmissionPad arms vLLM's pad_spec_decode admission padding
// reserves k placeholder draft slots, so its first decode step rides the same
// fixed-shape panel as the resident 1+k lanes; a step whose token budget cannot
// carry the padded cost holds the lane in waiting rather than admitting a short
// row off the captured bucket. k <= 0 disables the pad (the default). Set it
// before the first Admit.
func (s *NativeScheduler) SetSpecAdmissionPad(k int) {
	if k < 0 {
		k = 0
	}
	s.mu.Lock()
	s.specPadK = k
	s.mu.Unlock()
	s.signal()
}

// SetPrefillInterval holds prefill to every Nth engine step so decode runs in
// longer uninterrupted stretches (vLLM local prefill cadence). n<=1 disables
// the hold and keeps today's mixed-step order bit-for-bit. A deferred step
// carries no prefill at all, including chunks of an already-admitted prompt,
// so a long prompt can take up to N times as many steps to finish prefilling.
// Set it before the first Admit; the run loop reads it each iteration.
func (s *NativeScheduler) SetPrefillInterval(n int) {
	if n < 1 {
		n = 1
	}
	s.mu.Lock()
	s.prefillInterval = n
	s.lastPrefillStep = -n
	s.mu.Unlock()
}

// SetLongPrefillTokenThreshold arms the cross-request fairness cap on a lone
// long prefill: while other requests are queued (waiting or preempted), that
// prefill advances at most n prompt tokens per scheduler step. The clamp lands
// on the step's chunk without touching the p0-prefill-budget resumable
// chunking: the admission-time nominal chunk is restored after each step, and
// the clamped cursor simply resumes next step. n<=0 disables the cap (the
// default). A positive n below the resident minimum chunk is refused and
// leaves the cap disabled rather than starving the lane into sub-minimum
// chunks. Source: vllm-project/vllm, vllm/config/scheduler.py:79-90 and
// vllm/v1/core/sched/scheduler.py:728-742, revision
// Adapted for Trantor as idiomatic Go (no upstream code blocks copied): only the
// queued-others trigger and the min(chunk, threshold) clamp are ported; the
// adaptive fair-share floor arrives with the serve-knob wiring leaf.
func (s *NativeScheduler) SetLongPrefillTokenThreshold(n int) error {
	if n > 0 && n < nativeQwenPrefillMinChunkTokens {
		s.mu.Lock()
		s.longPrefillTokenThreshold = 0
		s.mu.Unlock()
		return fmt.Errorf("modelengine: long prefill token threshold %d is below resident minimum %d", n, nativeQwenPrefillMinChunkTokens)
	}
	if n < 0 {
		n = 0
	}
	s.mu.Lock()
	s.longPrefillTokenThreshold = n
	s.mu.Unlock()
	s.signal()
	return nil
}

// longPrefillStepCapLocked reports this step's cross-request fairness cap for
// the running prefill lane: the armed threshold while other requests are
// queued (waiting or preempted), zero when nobody waits or the cap is
// disabled. Caller holds s.mu.
func (s *NativeScheduler) longPrefillStepCapLocked() int {
	if s.longPrefillTokenThreshold <= 0 || len(s.waiting)+len(s.preempted) == 0 {
		return 0
	}
	return s.longPrefillTokenThreshold
}

// clampLongPrefillStep bounds one prefill step's chunk to the cross-request
// fairness cap by temporarily lowering the lane's nominal chunk for the
// duration of a single advanceQwenPrefill call, and returns the values needed
// to undo it. The admission-time nominal survives the resume, so the
// p0-prefill-budget resumable chunking keeps its own economics and the
// clamped cursor resumes from where the clamped chunk stopped - no token
// dropped or replayed. A cap below the resident minimum chunk floors at the
// minimum so the lane stays live instead of tripping the not-decode-ready
// guard. limit<=0 or a nominal already within the cap leaves the lane
// untouched. Caller holds the executor lock; the brief s.mu takes fence the
// shared queue and lane-field access against Admit-side publishers.
func (s *NativeScheduler) clampLongPrefillStep(ln *schedLane, limit int) (orig, clamped int) {
	orig = ln.prefillChunkTokens
	if limit <= 0 || orig <= limit {
		return orig, orig
	}
	if limit < nativeQwenPrefillMinChunkTokens {
		limit = nativeQwenPrefillMinChunkTokens
	}
	if orig <= limit {
		return orig, orig
	}
	s.mu.Lock()
	ln.prefillChunkTokens = limit
	s.mu.Unlock()
	return orig, limit
}

// restoreLongPrefillStep undoes clampLongPrefillStep once the step's model
// call has published its cursor, restoring the admission-time nominal
// unconditionally: the clamp never permanently alters the lane's chunk plan.
// For a lane that left PREFILLING this step - a final clamped chunk, or a
// full prefix hit's explicit zero - the field is inert afterwards: every
// reader (laneStepTokens, the prefill advance, dedup donor/twin matching)
// gates on schedLanePrefilling before consulting it. No-op when the clamp
// left the lane untouched. Caller holds the executor lock.
func (s *NativeScheduler) restoreLongPrefillStep(ln *schedLane, orig, clamped int) {
	if clamped == orig {
		return
	}
	s.mu.Lock()
	ln.prefillChunkTokens = orig
	s.mu.Unlock()
}

// laneStepTokens is a lane's per-step token cost under maxTokensPerStep.
func laneStepTokens(ln *schedLane) int {
	if ln.state != schedLanePrefilling && (ln.sess != nil || ln.prefillChunkTokens == 0) {
		return 1
	}
	chunk := len(ln.prompt) - ln.promptCursor
	if ln.prefillChunkTokens > 0 && ln.prefillChunkTokens < chunk {
		chunk = ln.prefillChunkTokens
	}
	if chunk < 1 {
		return 1
	}
	return chunk
}

// specStepCarriesLocked reports whether this step is a spec-carrying decode step
// for pad_spec_decode purposes: at least one running lane has computed context
// (materialized and decoding), and no running lane still prefills a chunk this
// step. Caller holds s.mu.
func (s *NativeScheduler) specStepCarriesLocked() bool {
	carrying := false
	for _, ln := range s.lanes {
		switch ln.state {
		case schedLanePrefilling:
			return false // a prefill chunk rides this step: not a pure decode step
		case schedLaneDecode:
			if ln.sess != nil {
				carrying = true
			}
		}
	}
	return carrying
}

// specStepPanelLocked returns the fixed per-row token shape a spec-carrying
// decode step rides: 1 target token plus specPadK draft slots for every row,
// residents and padded newcomers alike. ok=false when the step is not a
// spec-carrying decode step. Caller holds s.mu.
func (s *NativeScheduler) specStepPanelLocked() (int, bool) {
	if s.specPadK <= 0 || !s.specStepCarriesLocked() {
		return 0, false
	}
	return 1 + s.specPadK, true
}

// kvResumeMerge orders the lanes of one resume step (vLLM offloading-scheduler
// same-step resume guard, PR #3338). With a resume active and preserveNew set,
// restored lanes come first and the same-step arrivals are re-admitted after
// them, so none is dropped; with preserveNew unset the arrivals are lost, the
// defect the guard exists to prevent. With no resume active the arrivals keep
// their order untouched.
func kvResumeMerge(restored, arrivals []*schedLane, resumeActive, preserveNew bool) []*schedLane {
	if !resumeActive {
		return append([]*schedLane(nil), arrivals...)
	}
	out := append([]*schedLane(nil), restored...)
	if preserveNew {
		out = append(out, arrivals...)
	}
	return out
}

// kvContinuation is a waiting lane's carried KV handle: Handle names the saved
// KV and Depth is how many prompt tokens it covers.
type kvContinuation struct {
	Handle uint64
	Depth  int
}

// planKVContinuation decides how many prompt tokens a waiting lane must
// prefill (vLLM generate-input KV continuation, PR #3337). Disabled (the
// default) or without a valid handle it recomputes the whole prompt, today's
// path; with a valid handle (nonzero, depth within the prompt) it restores the
// handle's depth and prefills only the tail.
func planKVContinuation(enabled bool, c *kvContinuation, promptTokens int) (prefillTokens, restoredDepth int) {
	if !enabled || c == nil || c.Handle == 0 || c.Depth <= 0 || c.Depth > promptTokens {
		return promptTokens, 0
	}
	return promptTokens - c.Depth, c.Depth
}

// holdDecodePromotion reports whether decode promotion must wait because one
// uncapped prefill chunk is the only prefill running (vLLM lone-prefill-chunk
// guard, PR #3335): letting later decodes jump ahead of it starves it. A
// capped chunk (prefillChunkTokens > 0) never holds decodes, and the guard is
// a no-op when disabled.
func holdDecodePromotion(enabled bool, running []*schedLane) bool {
	if !enabled {
		return false
	}
	var lone *schedLane
	for _, ln := range running {
		if ln.state != schedLanePrefilling {
			continue
		}
		if lone != nil {
			return false
		}
		lone = ln
	}
	return lone != nil && lone.prefillChunkTokens <= 0
}

// DPPhase represents the collective execution phase agreed upon across all
// data-parallel ranks so no rank's local queue choice desynchronizes the group.
type DPPhase uint8

const (
	DPPhaseIdle DPPhase = iota
	DPPhasePrefill
	DPPhaseDecode
)

func (p DPPhase) String() string {
	switch p {
	case DPPhasePrefill:
		return "prefill"
	case DPPhaseDecode:
		return "decode"
	default:
		return "idle"
	}
}

// DPRankVote is one data-parallel rank's local queue state submitted to the
// collective phase vote.
type DPRankVote struct {
	Rank              int
	HasWaitingPrefill bool
	HasRunningDecode  bool
	WaitingTokens     int
	RunningTokens     int
}

// VoteDPPhase selects a single coherent phase across all DP ranks: if any rank
// has waiting prefill work, the collective steps prefill together; otherwise if
// any rank has running decode work, the collective steps decode; otherwise idle.
func VoteDPPhase(votes []DPRankVote) DPPhase {
	hasDecode := false
	for _, v := range votes {
		if v.HasWaitingPrefill {
			return DPPhasePrefill
		}
		if v.HasRunningDecode {
			hasDecode = true
		}
	}
	if hasDecode {
		return DPPhaseDecode
	}
	return DPPhaseIdle
}

// ErrDPImpossibleAllocation is returned when a request's block or state slot
// requirement exceeds the rank's total capacity and can never fit.
var ErrDPImpossibleAllocation = errors.New("modelengine: request exceeds total block or state capacity")

// ImageSpan marks a half-open token range [Start, End) belonging to one
// multimodal image input that must never be split across prefill chunks.
type ImageSpan struct {
	Start int
	End   int
}

// DPAdmissionRequest describes a prompt admission candidate together with both
// block and per-sequence state slot capacity so admission is decided atomically.
type DPAdmissionRequest struct {
	RequestID           string
	PromptTokens        int
	PrefetchedTokens    int
	PartiallyPrefetched bool
	TokenBudget         int
	MaxChunkTokens      int
	ImageSpans          []ImageSpan
	NeededBlocks        int
	FreeBlocks          int
	MaxBlocks           int
	NeededStateSlots    int
	FreeStateSlots      int
	MaxStateSlots       int
}

// DPAdmissionDecision records the atomic block+state admission verdict and the
// image-span-aligned token chunk to schedule.
type DPAdmissionDecision struct {
	Admitted         bool
	Defer            bool
	ChunkStart       int
	ChunkEnd         int
	AdmitTokens      int
	ReservedBlocks   int
	ReservedStates   int
	AdjustedForImage bool
	HeadPriority     bool
}

// PlanCoherentPromptAdmission checks block and state capacity as one atomic
// admission decision, rejects impossible allocations, adjusts chunk boundaries
// so no ImageSpan is split, and marks partially prefetched requests for head
// continuation priority.
func PlanCoherentPromptAdmission(req DPAdmissionRequest) (DPAdmissionDecision, error) {
	if req.PromptTokens < 0 || req.PrefetchedTokens < 0 || req.PrefetchedTokens > req.PromptTokens {
		return DPAdmissionDecision{}, fmt.Errorf("modelengine: invalid prompt/prefetched bounds (%d/%d)", req.PrefetchedTokens, req.PromptTokens)
	}
	if req.NeededBlocks > req.MaxBlocks || req.NeededStateSlots > req.MaxStateSlots {
		return DPAdmissionDecision{}, ErrDPImpossibleAllocation
	}
	if req.NeededBlocks > req.FreeBlocks || req.NeededStateSlots > req.FreeStateSlots {
		return DPAdmissionDecision{
			Admitted:     false,
			Defer:        true,
			HeadPriority: req.PartiallyPrefetched,
		}, nil
	}

	start := req.PrefetchedTokens
	remaining := req.PromptTokens - start
	if remaining == 0 {
		return DPAdmissionDecision{
			Admitted:       true,
			ChunkStart:     start,
			ChunkEnd:       start,
			AdmitTokens:    0,
			ReservedBlocks: req.NeededBlocks,
			ReservedStates: req.NeededStateSlots,
			HeadPriority:   req.PartiallyPrefetched,
		}, nil
	}

	budget := req.TokenBudget
	if budget <= 0 || budget > remaining {
		budget = remaining
	}
	maxChunk := req.MaxChunkTokens
	if maxChunk <= 0 {
		maxChunk = remaining
	}
	if budget > maxChunk {
		budget = maxChunk
	}

	end := start + budget
	adjusted := false
	for _, span := range req.ImageSpans {
		if span.End <= span.Start {
			continue
		}
		if span.Start < end && end < span.End {
			if span.Start > start {
				end = span.Start
				adjusted = true
			} else if span.End <= start+maxChunk {
				end = span.End
				adjusted = true
			} else {
				return DPAdmissionDecision{}, ErrDPImpossibleAllocation
			}
		}
	}
	if end <= start {
		return DPAdmissionDecision{}, ErrDPImpossibleAllocation
	}

	return DPAdmissionDecision{
		Admitted:         true,
		ChunkStart:       start,
		ChunkEnd:         end,
		AdmitTokens:      end - start,
		ReservedBlocks:   req.NeededBlocks,
		ReservedStates:   req.NeededStateSlots,
		AdjustedForImage: adjusted,
		HeadPriority:     req.PartiallyPrefetched,
	}, nil
}

// SortDPWaitingQueue orders waiting admission requests so partially prefetched
// requests stay at the head for continuation while preserving relative order.
func SortDPWaitingQueue(reqs []DPAdmissionRequest) []DPAdmissionRequest {
	out := slices.Clone(reqs)
	slices.SortStableFunc(out, func(a, b DPAdmissionRequest) int {
		if a.PartiallyPrefetched == b.PartiallyPrefetched {
			return 0
		}
		if a.PartiallyPrefetched {
			return -1
		}
		return 1
	})
	return out
}

// ContextTier defines a prefill worker pool's context-length bucket and
// remaining compute quota.
type ContextTier struct {
	Name         string
	MaxTokens    int
	ComputeQuota int64
}

// PrefillWorkerLoad describes one prefill worker's tier assignment and load.
type PrefillWorkerLoad struct {
	WorkerID      string
	Tier          ContextTier
	QueuedTokens  int64
	ActivePrefill int
}

// SelectPrefillWorker picks the least-loaded prefill worker whose context-length
// tier fits promptTokens and whose remaining compute quota covers the request.
func SelectPrefillWorker(workers []PrefillWorkerLoad, promptTokens int, computeCost int64) (PrefillWorkerLoad, bool) {
	var best PrefillWorkerLoad
	found := false
	for _, w := range workers {
		if promptTokens > w.Tier.MaxTokens {
			continue
		}
		if w.QueuedTokens+computeCost > w.Tier.ComputeQuota {
			continue
		}
		if !found || w.Tier.MaxTokens < best.Tier.MaxTokens ||
			(w.Tier.MaxTokens == best.Tier.MaxTokens && (w.QueuedTokens < best.QueuedTokens ||
				(w.QueuedTokens == best.QueuedTokens && w.ActivePrefill < best.ActivePrefill))) {
			best = w
			found = true
		}
	}
	return best, found
}

// DecodeWorkerLoad describes one decode worker's active request count and total
// resident KV token length for joint P/D load balancing.
type DecodeWorkerLoad struct {
	WorkerID       string
	ActiveRequests int
	MaxRequests    int
	TotalKVTokens  int64
	MaxKVTokens    int64
}

// SelectDecodeWorker balances both active request count and total KV length,
// selecting the worker with capacity that minimizes normalized combined load.
func SelectDecodeWorker(workers []DecodeWorkerLoad, requestKVTokens int64) (DecodeWorkerLoad, bool) {
	var best DecodeWorkerLoad
	bestScore := 0.0
	found := false
	for _, w := range workers {
		if w.MaxRequests <= 0 || w.MaxKVTokens <= 0 {
			continue
		}
		if w.ActiveRequests+1 > w.MaxRequests || w.TotalKVTokens+requestKVTokens > w.MaxKVTokens {
			continue
		}
		reqFrac := float64(w.ActiveRequests) / float64(w.MaxRequests)
		kvFrac := float64(w.TotalKVTokens) / float64(w.MaxKVTokens)
		score := reqFrac + kvFrac
		if !found || score < bestScore {
			best = w
			bestScore = score
			found = true
		}
	}
	return best, found
}
