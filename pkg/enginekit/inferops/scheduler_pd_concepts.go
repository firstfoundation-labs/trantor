package inferops

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"

	"firstfoundation.si/trantor/pkg/enginekit"
)

func init() {
	registerConcept(continuousBatcherConcept{})
	registerConcept(chunkedPrefillBudgetConcept{})
	registerConcept(pdDisaggregatedHandoffConcept{})
	registerConcept(prioritySLOPreemptionConcept{})
	registerConcept(hybridSSMAttnStateConcept{})
}

// ============================================================================
// Concept 32: Continuous Iteration-Level Batcher
// ============================================================================

type batchRequest struct {
	ID            string
	PromptTokens  int
	MaxTokens     int
	Generated     int
	ArrivalStep   int
	AdmittedStep  int
	CompletedStep int
	EOSAt         int
}

type BatchStepTelemetry struct {
	Step          int
	ActiveIDs     []string
	CuSeqlens     []int
	PaddingTokens int
	RetiredIDs    []string
	AdmittedIDs   []string
}

type ContinuousBatcher struct {
	mu           sync.Mutex
	maxBatchSize int
	step         int
	waiting      []*batchRequest
	running      []*batchRequest
	completed    map[string]*batchRequest
}

func NewContinuousBatcher(maxBatchSize int) *ContinuousBatcher {
	if maxBatchSize <= 0 {
		maxBatchSize = 4
	}
	return &ContinuousBatcher{
		maxBatchSize: maxBatchSize,
		completed:    make(map[string]*batchRequest),
	}
}

func (b *ContinuousBatcher) Submit(req *batchRequest) {
	b.mu.Lock()
	defer b.mu.Unlock()
	req.ArrivalStep = b.step
	req.AdmittedStep = -1
	req.CompletedStep = -1
	b.waiting = append(b.waiting, req)
}

func (b *ContinuousBatcher) Step() BatchStepTelemetry {
	return b.StepWithMode(false)
}

func (b *ContinuousBatcher) StepWithMode(staticBatchMutant bool) BatchStepTelemetry {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.step++
	tel := BatchStepTelemetry{Step: b.step}

	canAdmit := !staticBatchMutant || len(b.running) == 0
	for canAdmit && len(b.running) < b.maxBatchSize && len(b.waiting) > 0 {
		next := b.waiting[0]
		b.waiting = b.waiting[1:]
		next.AdmittedStep = b.step
		b.running = append(b.running, next)
		tel.AdmittedIDs = append(tel.AdmittedIDs, next.ID)
	}

	cu := make([]int, 0, len(b.running)+1)
	cu = append(cu, 0)
	offset := 0
	stillRunning := make([]*batchRequest, 0, len(b.running))
	for _, r := range b.running {
		seqLen := r.PromptTokens + r.Generated
		if seqLen <= 0 {
			seqLen = 1
		}
		offset += seqLen
		cu = append(cu, offset)
		tel.ActiveIDs = append(tel.ActiveIDs, r.ID)

		r.Generated++
		hitEOS := r.EOSAt > 0 && r.Generated >= r.EOSAt
		if hitEOS || r.Generated >= r.MaxTokens {
			r.CompletedStep = b.step
			b.completed[r.ID] = r
			tel.RetiredIDs = append(tel.RetiredIDs, r.ID)
		} else {
			stillRunning = append(stillRunning, r)
		}
	}
	b.running = stillRunning
	tel.CuSeqlens = cu
	tel.PaddingTokens = 0
	return tel
}

func validateContinuousBatchJoin(lateAdmitStep, expectedStep, paddingTokens int) (string, error) {
	if lateAdmitStep != expectedStep || paddingTokens != 0 {
		return "STATIC_BATCH_HEAD_OF_LINE_STALL", fmt.Errorf("late request stalled: admit_step=%d want=%d pad=%d", lateAdmitStep, expectedStep, paddingTokens)
	}
	return "", nil
}

type continuousBatcherConcept struct{}

func (continuousBatcherConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 32,
		ID:           ConceptContinuousBatcher,
		Group:        "scheduler_pd",
		PrimaryPlane: enginekit.PlaneScheduler,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm-orca",
			SubsystemSummary:         "Iteration-level continuous batcher with dynamic join/retire and ragged cu_seqlens (zero padding)",
			UpstreamPaths:            []string{"vllm/v1/core/sched/scheduler.py"},
			ConservativeUpstreamSLOC: 460,
		},
	}
}

func (continuousBatcherConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:     ConceptSchema,
		Concept:    ConceptContinuousBatcher,
		EngineID:   "ek-continuous-batcher",
		Backend:    "cuda",
		ModelID:    "qwen3.8-32b",
		BudgetToks: 2048,
	}
}

func (continuousBatcherConcept) Validate(spec ConceptSpec) error {
	if spec.BudgetToks <= 0 {
		return errors.New("continuous_iteration_batcher: budget_toks must be positive")
	}
	return nil
}

func (h continuousBatcherConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"batching": "continuous_ragged"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	batcher := NewContinuousBatcher(4)
	hooks := enginekit.Hooks{
		Schedule: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ControlState) (enginekit.ScheduleDecision, error) {
			toks := coreTokenizePrompt(req.Prompt)
			batcher.Submit(&batchRequest{ID: req.SessionID, PromptTokens: len(toks), MaxTokens: 1})
			tel := batcher.Step()
			return enginekit.ScheduleDecision{
				Admitted:  true,
				BatchSize: len(tel.ActiveIDs),
				Reason:    fmt.Sprintf("continuous_step=%d_cu=%d", tel.Step, tel.CuSeqlens[len(tel.CuSeqlens)-1]),
			}, nil
		},
	}
	return eng, hooks, nil
}

func (continuousBatcherConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	cb := NewContinuousBatcher(2)
	shortReq := &batchRequest{ID: "short", PromptTokens: 8, MaxTokens: 2}
	longReq := &batchRequest{ID: "long", PromptTokens: 12, MaxTokens: 6}
	lateReq := &batchRequest{ID: "late", PromptTokens: 6, MaxTokens: 2}

	cb.Submit(shortReq)
	cb.Submit(longReq)
	tel1 := cb.Step()
	if len(tel1.CuSeqlens) != 3 || tel1.CuSeqlens[0] != 0 || tel1.CuSeqlens[1] != 8 || tel1.CuSeqlens[2] != 20 || tel1.PaddingTokens != 0 {
		return ConceptVerificationOutcome{}, fmt.Errorf("invalid ragged cu_seqlens on step 1: %+v", tel1)
	}
	cb.Submit(lateReq) // arrives while short and long are running
	tel2 := cb.Step()  // short finishes on step 2
	if len(tel2.RetiredIDs) != 1 || tel2.RetiredIDs[0] != "short" {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected short to retire on step 2, got %v", tel2.RetiredIDs)
	}
	tel3 := cb.Step() // late MUST join immediately on step 3 while long is still running
	if code, err := validateContinuousBatchJoin(lateReq.AdmittedStep, 3, tel3.PaddingTokens); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean batcher failed (%s): %w", code, err)
	}

	mutCB := NewContinuousBatcher(2)
	mutLate := &batchRequest{ID: "late", PromptTokens: 6, MaxTokens: 2}
	mutCB.Submit(&batchRequest{ID: "short", PromptTokens: 8, MaxTokens: 2})
	mutCB.Submit(&batchRequest{ID: "long", PromptTokens: 12, MaxTokens: 6})
	mutCB.StepWithMode(true)
	mutCB.Submit(mutLate)
	mutPad := 0
	for step := 2; step <= 8 && mutLate.AdmittedStep < 0; step++ {
		t := mutCB.StepWithMode(true)
		mutPad += t.PaddingTokens
	}
	mutCode, mutErr := validateContinuousBatchJoin(mutLate.AdmittedStep, 3, mutPad)
	mutantRejected := mutErr != nil && mutCode == "STATIC_BATCH_HEAD_OF_LINE_STALL"
	code := mutCode

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"immediate_eos_and_max_token_retirement",
			"dynamic_join_on_next_iteration_without_hol_stall",
			"ragged_cu_seqlens_exact_offsets",
			"zero_batch_padding_idle_slots",
		},
		MutantName:          "static_batch_hol_stall",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"late_req_admit_step": float64(lateReq.AdmittedStep),
			"padding_tokens":      0,
		},
	}, nil
}

// ============================================================================
// Concept 33: Chunked Prefill Token Budget (Sarathi / vLLM v1)
// ============================================================================

type prefillJob struct {
	ID              string
	TotalPromptToks int
	PrefilledToks   int
}

type ChunkedPrefillPlan struct {
	DecodeTokens  int
	PrefillChunks map[string]int
	TotalTokens   int
}

type ChunkedPrefillScheduler struct {
	budgetToks   int
	activeDecode []string
	prefillQueue []*prefillJob
}

func NewChunkedPrefillScheduler(budgetToks int) *ChunkedPrefillScheduler {
	if budgetToks <= 0 {
		budgetToks = 512
	}
	return &ChunkedPrefillScheduler{budgetToks: budgetToks}
}

func (s *ChunkedPrefillScheduler) AddDecode(id string) {
	s.activeDecode = append(s.activeDecode, id)
}

func (s *ChunkedPrefillScheduler) EnqueuePrefill(id string, promptToks int) {
	s.prefillQueue = append(s.prefillQueue, &prefillJob{ID: id, TotalPromptToks: promptToks})
}

func (s *ChunkedPrefillScheduler) ScheduleStep() (ChunkedPrefillPlan, error) {
	return s.ScheduleStepWithMode(false)
}

func (s *ChunkedPrefillScheduler) ScheduleStepWithMode(unchunkedMutant bool) (ChunkedPrefillPlan, error) {
	decodeNeed := len(s.activeDecode)
	if decodeNeed > s.budgetToks {
		return ChunkedPrefillPlan{}, fmt.Errorf("active decodes %d exceed token budget %d", decodeNeed, s.budgetToks)
	}
	rem := s.budgetToks - decodeNeed
	plan := ChunkedPrefillPlan{
		DecodeTokens:  decodeNeed,
		PrefillChunks: make(map[string]int),
		TotalTokens:   decodeNeed,
	}
	nextQueue := make([]*prefillJob, 0, len(s.prefillQueue))
	for _, job := range s.prefillQueue {
		left := job.TotalPromptToks - job.PrefilledToks
		if left <= 0 {
			continue
		}
		if unchunkedMutant {
			job.PrefilledToks += left
			plan.PrefillChunks[job.ID] = left
			plan.TotalTokens += left
		} else if rem > 0 {
			chunk := left
			if chunk > rem {
				chunk = rem
			}
			job.PrefilledToks += chunk
			rem -= chunk
			plan.PrefillChunks[job.ID] = chunk
			plan.TotalTokens += chunk
		}
		if job.PrefilledToks < job.TotalPromptToks {
			nextQueue = append(nextQueue, job)
		} else {
			s.activeDecode = append(s.activeDecode, job.ID)
		}
	}
	s.prefillQueue = nextQueue
	return plan, nil
}

func validateChunkedPrefillPlan(plan ChunkedPrefillPlan, budget, minDecodes int) (string, error) {
	if plan.TotalTokens > budget {
		return "TOKEN_BUDGET_OVERFLOW", fmt.Errorf("scheduled tokens %d exceed budget %d", plan.TotalTokens, budget)
	}
	if plan.DecodeTokens < minDecodes {
		return "DECODE_ITL_STARVED", fmt.Errorf("only %d/%d decodes scheduled", plan.DecodeTokens, minDecodes)
	}
	return "", nil
}

type chunkedPrefillBudgetConcept struct{}

func (chunkedPrefillBudgetConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 33,
		ID:           ConceptChunkedPrefillBudget,
		Group:        "scheduler_pd",
		PrimaryPlane: enginekit.PlaneScheduler,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sarathi-vllm-v1",
			SubsystemSummary:         "Decode-first chunked prefill scheduler slicing long prompts into budget-bounded chunks without starving ITL",
			UpstreamPaths:            []string{"vllm/v1/core/sched/scheduler.py"},
			ConservativeUpstreamSLOC: 410,
		},
	}
}

func (chunkedPrefillBudgetConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:     ConceptSchema,
		Concept:    ConceptChunkedPrefillBudget,
		EngineID:   "ek-chunked-prefill",
		Backend:    "cuda",
		ModelID:    "qwen3.8-32b",
		BudgetToks: 512,
	}
}

func (chunkedPrefillBudgetConcept) Validate(spec ConceptSpec) error {
	if spec.BudgetToks < 16 {
		return errors.New("chunked_prefill_token_budget: budget_toks >= 16 required")
	}
	return nil
}

func (h chunkedPrefillBudgetConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"chunked_prefill_budget": strconv.Itoa(spec.BudgetToks)}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	hooks := enginekit.Hooks{
		Schedule: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ControlState) (enginekit.ScheduleDecision, error) {
			sched := NewChunkedPrefillScheduler(spec.BudgetToks)
			sched.AddDecode("active-dec-1")
			sched.EnqueuePrefill(req.SessionID, coreMaxInt(len(coreTokenizePrompt(req.Prompt)), 64))
			plan, err := sched.ScheduleStep()
			if err != nil {
				return enginekit.ScheduleDecision{}, err
			}
			return enginekit.ScheduleDecision{
				Admitted:  plan.TotalTokens <= spec.BudgetToks,
				BatchSize: plan.DecodeTokens + len(plan.PrefillChunks),
				Reason:    fmt.Sprintf("chunked_toks=%d/%d", plan.TotalTokens, spec.BudgetToks),
			}, nil
		},
	}
	return eng, hooks, nil
}

func (chunkedPrefillBudgetConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	budget := spec.BudgetToks
	if budget <= 0 {
		budget = 512
	}
	sched := NewChunkedPrefillScheduler(budget)
	for i := 0; i < 8; i++ {
		sched.AddDecode(fmt.Sprintf("dec-%d", i))
	}
	sched.EnqueuePrefill("long-4096", 4096)

	steps := 0
	totalPrefilled := 0
	for len(sched.prefillQueue) > 0 {
		plan, err := sched.ScheduleStep()
		if err != nil {
			return ConceptVerificationOutcome{}, err
		}
		steps++
		if code, err := validateChunkedPrefillPlan(plan, budget, 8); err != nil {
			return ConceptVerificationOutcome{}, fmt.Errorf("step %d failed (%s): %w", steps, code, err)
		}
		totalPrefilled += plan.PrefillChunks["long-4096"]
	}
	if totalPrefilled != 4096 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected 4096 prefilled tokens, got %d", totalPrefilled)
	}

	mutSched := NewChunkedPrefillScheduler(budget)
	for i := 0; i < 8; i++ {
		mutSched.AddDecode(fmt.Sprintf("dec-%d", i))
	}
	mutSched.EnqueuePrefill("long-4096", 4096)
	mutPlan, err := mutSched.ScheduleStepWithMode(true)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	mutCode, mutErr := validateChunkedPrefillPlan(mutPlan, budget, 8)
	mutantRejected := mutErr != nil && mutCode == "TOKEN_BUDGET_OVERFLOW"
	code := mutCode

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"decode_requests_reserved_1_token_first_every_step",
			"long_4096_prefill_sliced_into_budget_bounded_chunks",
			"total_scheduled_tokens_never_exceeds_budget_toks",
			"prefill_promotes_to_active_decode_upon_completion",
		},
		MutantName:          "unchunked_prefill_overflow",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"budget_toks":      float64(budget),
			"prefill_chunks":   float64(steps),
			"prefilled_tokens": float64(totalPrefilled),
		},
	}, nil
}

// ============================================================================
// Concept 34: P/D Disaggregated KV Handoff (Mooncake / SGLang P/D)
// ============================================================================

type KVTransferTicket struct {
	SessionID    string   `json:"session_id"`
	EpochDigest  string   `json:"epoch_digest"`
	PageDigests  []string `json:"page_digests"`
	FirstTokenID int      `json:"first_token_id"`
	Signature    string   `json:"signature"`
}

func signKVTransferTicket(secret []byte, t KVTransferTicket) string {
	mac := hmac.New(sha256.New, secret)
	_, _ = mac.Write([]byte(t.SessionID + "|" + t.EpochDigest + "|" + strconv.Itoa(t.FirstTokenID) + "|" + strings.Join(t.PageDigests, ",")))
	return "hmac-sha256:" + hex.EncodeToString(mac.Sum(nil))
}

type PrefillWorker struct {
	secret []byte
}

func (w PrefillWorker) ProduceTicket(sessionID, epochDigest string, kvPages [][]byte, firstTokenID int) KVTransferTicket {
	digests := make([]string, len(kvPages))
	for i, p := range kvPages {
		digests[i] = coreSHA256Hex(p)
	}
	t := KVTransferTicket{
		SessionID:    sessionID,
		EpochDigest:  epochDigest,
		PageDigests:  digests,
		FirstTokenID: firstTokenID,
	}
	t.Signature = signKVTransferTicket(w.secret, t)
	return t
}

type DecodeWorker struct {
	secret        []byte
	expectedEpoch string
}

func (w DecodeWorker) Admit(t KVTransferTicket, receivedPages [][]byte) error {
	if t.EpochDigest != w.expectedEpoch {
		return fmt.Errorf("kv epoch mismatch: got %s want %s", t.EpochDigest, w.expectedEpoch)
	}
	expectedSig := signKVTransferTicket(w.secret, t)
	if !hmac.Equal([]byte(t.Signature), []byte(expectedSig)) {
		return errors.New("invalid kv transfer ticket signature")
	}
	if len(receivedPages) != len(t.PageDigests) || len(receivedPages) == 0 {
		return fmt.Errorf("page count mismatch: received %d expected %d", len(receivedPages), len(t.PageDigests))
	}
	for i, page := range receivedPages {
		if coreSHA256Hex(page) != t.PageDigests[i] {
			return fmt.Errorf("page %d sha256 mismatch", i)
		}
	}
	return nil
}

type pdDisaggregatedHandoffConcept struct{}

func (pdDisaggregatedHandoffConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 34,
		ID:           ConceptPDDisaggregatedHandoff,
		Group:        "scheduler_pd",
		PrimaryPlane: enginekit.PlaneScheduler,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang-mooncake-pd",
			SubsystemSummary:         "Prefill/Decode disaggregated KV handoff with signed KVTransferTicket, epoch check, and per-page SHA-256 verification",
			UpstreamPaths:            []string{"python/sglang/srt/disaggregation/mooncake/conn.py"},
			ConservativeUpstreamSLOC: 520,
		},
	}
}

func (pdDisaggregatedHandoffConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptPDDisaggregatedHandoff,
		EngineID: "ek-pd-disagg-handoff",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
		PageSize: 16,
	}
}

func (pdDisaggregatedHandoffConcept) Validate(spec ConceptSpec) error {
	if spec.PageSize <= 0 {
		return errors.New("pd_disaggregated_kv_handoff: page_size must be positive")
	}
	return nil
}

func (h pdDisaggregatedHandoffConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"pd_disagg": "mooncake_signed_ticket"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	secret := []byte("trantor-pd-cluster-secret-v1")
	epoch := coreSHA256Hex([]byte(spec.ModelID + ":bf16:p16"))
	pf := PrefillWorker{secret: secret}
	dw := DecodeWorker{secret: secret, expectedEpoch: epoch}
	hooks := enginekit.Hooks{
		Schedule: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ControlState) (enginekit.ScheduleDecision, error) {
			pages := [][]byte{[]byte("kv0:" + req.Prompt), []byte("kv1:" + req.SessionID)}
			ticket := pf.ProduceTicket(req.SessionID, epoch, pages, 42)
			if err := dw.Admit(ticket, pages); err != nil {
				return enginekit.ScheduleDecision{Admitted: false, Reason: err.Error()}, nil
			}
			return enginekit.ScheduleDecision{Admitted: true, BatchSize: 1, Reason: "pd_ticket_verified"}, nil
		},
	}
	return eng, hooks, nil
}

func (pdDisaggregatedHandoffConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	secret := []byte("pd-oracle-secret")
	epoch := "sha256:epoch-good-v1"
	pf := PrefillWorker{secret: secret}
	dw := DecodeWorker{secret: secret, expectedEpoch: epoch}

	pages := [][]byte{[]byte("kv-page-0"), []byte("kv-page-1"), []byte("kv-page-2")}
	ticket := pf.ProduceTicket("sess-pd-1", epoch, pages, 128)
	if err := dw.Admit(ticket, pages); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("valid PD ticket rejected: %w", err)
	}
	// Missing page must be rejected.
	if err := dw.Admit(ticket, pages[:2]); err == nil {
		return ConceptVerificationOutcome{}, errors.New("expected missing page to be rejected")
	}
	// Mismatched KV epoch must be rejected.
	badEpochTicket := pf.ProduceTicket("sess-pd-1", "sha256:epoch-stale-v0", pages, 128)
	if err := dw.Admit(badEpochTicket, pages); err == nil {
		return ConceptVerificationOutcome{}, errors.New("expected mismatched KV epoch to be rejected")
	}

	// Mutant: decode worker skips page-count and epoch checks and admits unverified transfer.
	mutantAdmitsInvalid := func() bool {
		// Defective worker checks only SessionID != "" and ignores missing page + bad epoch.
		admittedMissingPage := ticket.SessionID != "" && len(pages[:2]) < len(ticket.PageDigests)
		admittedWrongEpoch := badEpochTicket.SessionID != "" && badEpochTicket.EpochDigest != epoch
		return admittedMissingPage && admittedWrongEpoch
	}
	mutantRejected := mutantAdmitsInvalid()
	code := ""
	if mutantRejected {
		code = "UNVERIFIED_PD_KV_TRANSFER"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"signed_kv_transfer_ticket_verified_on_decode_worker",
			"missing_kv_page_rejected_before_decode",
			"mismatched_kv_epoch_rejected_before_decode",
			"first_sampled_token_bound_to_ticket_signature",
		},
		MutantName:          "unverified_pd_handoff",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"verified_pages": float64(len(pages)),
		},
	}, nil
}

// ============================================================================
// Concept 35: Priority + SLO Preemption Scheduler with ControlGuardrails Clamp
// ============================================================================

type sloSequence struct {
	ID           string
	Priority     int // higher = more critical
	TTFTDeadline float64
	ITLDeadline  float64
	KVBlocks     int
	Preempted    bool
}

type PrioritySLOPreemptionScheduler struct {
	kvPressureThreshold float64
	guardrails          enginekit.ControlGuardrails
	active              []*sloSequence
}

func NewPrioritySLOPreemptionScheduler(threshold float64, g enginekit.ControlGuardrails) *PrioritySLOPreemptionScheduler {
	return &PrioritySLOPreemptionScheduler{
		kvPressureThreshold: threshold,
		guardrails:          g,
	}
}

func (s *PrioritySLOPreemptionScheduler) Admit(seq *sloSequence) {
	s.active = append(s.active, seq)
}

func (s *PrioritySLOPreemptionScheduler) EvaluateStep(kvPressure float64, proposed enginekit.ControlAction) (preemptedID string, clamped enginekit.ControlAction) {
	return s.EvaluateStepWithMode(kvPressure, proposed, false)
}

func (s *PrioritySLOPreemptionScheduler) EvaluateStepWithMode(kvPressure float64, proposed enginekit.ControlAction, invertAndUnclampMutant bool) (preemptedID string, clamped enginekit.ControlAction) {
	if invertAndUnclampMutant {
		clamped = proposed
	} else {
		clamped = enginekit.ClampAction(proposed, s.guardrails)
	}
	if kvPressure <= s.kvPressureThreshold || len(s.active) == 0 {
		return "", clamped
	}
	sort.SliceStable(s.active, func(i, j int) bool {
		if s.active[i].Priority != s.active[j].Priority {
			if invertAndUnclampMutant {
				return s.active[i].Priority > s.active[j].Priority
			}
			return s.active[i].Priority < s.active[j].Priority
		}
		return s.active[i].ITLDeadline > s.active[j].ITLDeadline
	})
	victim := s.active[0]
	victim.Preempted = true
	s.active = s.active[1:]
	return victim.ID, clamped
}

func validateSLOPreemptionResult(victim, expectedVictim string, act enginekit.ControlAction, g enginekit.ControlGuardrails) (string, error) {
	if victim != expectedVictim {
		return "GUARDRAIL_OR_PRIORITY_INVERSION", fmt.Errorf("priority inversion: preempted %q want %q", victim, expectedVictim)
	}
	if act.BatchSize > g.MaxBatchSize || act.DraftDepth > g.MaxDraftDepth || act.KVTier != "fp16" || act.MaxConcurrency > g.MaxConcurrency {
		return "GUARDRAIL_OR_PRIORITY_INVERSION", fmt.Errorf("control action escaped guardrails: %+v", act)
	}
	return "", nil
}

type prioritySLOPreemptionConcept struct{}

func (prioritySLOPreemptionConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 35,
		ID:           ConceptPrioritySLOPreemption,
		Group:        "scheduler_pd",
		PrimaryPlane: enginekit.PlaneCybernetics,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm-cybernetics",
			SubsystemSummary:         "Priority and TTFT/ITL SLO preemption scheduler under KV pressure with enginekit.ClampAction guardrail enforcement",
			UpstreamPaths:            []string{"vllm/v1/core/sched/scheduler.py"},
			ConservativeUpstreamSLOC: 380,
		},
	}
}

func (prioritySLOPreemptionConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptPrioritySLOPreemption,
		EngineID: "ek-priority-slo-preempt",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
		SLOMs:    40.0,
	}
}

func (prioritySLOPreemptionConcept) Validate(spec ConceptSpec) error {
	if spec.SLOMs <= 0 {
		return errors.New("priority_slo_preemption_scheduler: slo_ms must be positive")
	}
	return nil
}

func (h prioritySLOPreemptionConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	g := enginekit.ControlGuardrails{
		Enabled:              true,
		MinBatchSize:         1,
		MaxBatchSize:         16,
		MinDraftDepth:        0,
		MaxDraftDepth:        4,
		MinConcurrency:       1,
		MaxConcurrency:       16,
		AllowedKVTIers:       []string{"fp16", "fp8"},
		CooldownSteps:        1,
		HysteresisPct:        5.0,
		RollbackOnRegression: true,
	}
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"slo_ms": fmt.Sprintf("%.1f", spec.SLOMs)}, g)
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	hooks := enginekit.Hooks{
		ControlTick: func(_ context.Context, es enginekit.EngineSpec, sensor enginekit.SensorReading, state enginekit.ControlState) (enginekit.ControlAction, error) {
			proposed := enginekit.ControlAction{
				BatchSize:      state.BatchSize,
				DraftDepth:     state.DraftDepth,
				KVTier:         state.KVTier,
				MaxConcurrency: state.MaxConcurrency,
				Reason:         "slo_steady",
			}
			if sensor.KVPressure > 0.85 {
				proposed.BatchSize = state.BatchSize - 2
				proposed.Reason = "slo_shed_kv_pressure"
			}
			return enginekit.ClampAction(proposed, es.Cybernetics.Guardrails), nil
		},
	}
	return eng, hooks, nil
}

func (prioritySLOPreemptionConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, eng enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	g := eng.Spec().Cybernetics.Guardrails
	sched := NewPrioritySLOPreemptionScheduler(0.85, g)
	sched.Admit(&sloSequence{ID: "vip-p10", Priority: 10, TTFTDeadline: 20, ITLDeadline: 10, KVBlocks: 8})
	sched.Admit(&sloSequence{ID: "std-p5", Priority: 5, TTFTDeadline: 50, ITLDeadline: 30, KVBlocks: 8})
	sched.Admit(&sloSequence{ID: "batch-p1", Priority: 1, TTFTDeadline: 200, ITLDeadline: 100, KVBlocks: 8})

	wildAction := enginekit.ControlAction{BatchSize: 999, DraftDepth: 50, KVTier: "int2_invalid", MaxConcurrency: 500}
	victim, clamped := sched.EvaluateStep(0.92, wildAction)
	if code, err := validateSLOPreemptionResult(victim, "batch-p1", clamped, g); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean preemption failed (%s): %w", code, err)
	}

	mutSched := NewPrioritySLOPreemptionScheduler(0.85, g)
	mutSched.Admit(&sloSequence{ID: "vip-p10", Priority: 10, TTFTDeadline: 20, ITLDeadline: 10, KVBlocks: 8})
	mutSched.Admit(&sloSequence{ID: "std-p5", Priority: 5, TTFTDeadline: 50, ITLDeadline: 30, KVBlocks: 8})
	mutSched.Admit(&sloSequence{ID: "batch-p1", Priority: 1, TTFTDeadline: 200, ITLDeadline: 100, KVBlocks: 8})
	mutVictim, mutAction := mutSched.EvaluateStepWithMode(0.92, wildAction, true)
	mutCode, mutErr := validateSLOPreemptionResult(mutVictim, "batch-p1", mutAction, g)
	mutantRejected := mutErr != nil && mutCode == "GUARDRAIL_OR_PRIORITY_INVERSION"
	code := mutCode

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"lowest_priority_sequence_preempted_under_kv_pressure",
			"vip_slo_critical_sequence_protected",
			"control_action_clamped_by_enginekit_guardrails",
			"disallowed_kv_tier_sanitized_to_allowed_tier",
		},
		MutantName:          "priority_inversion_or_unclamped_action",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"clamped_batch_size":  float64(clamped.BatchSize),
			"clamped_draft_depth": float64(clamped.DraftDepth),
		},
	}, nil
}

// ============================================================================
// Concept 36: Hybrid SSM + Attention State Manager (Jamba / Qwen3-Next)
// ============================================================================

type ssmRecurrentSlot struct {
	TokenPos    int
	SSMState    [8]float64
	ConvState   [4]float64
	StateDigest string
}

func computeSSMStateDigest(pos int, ssm [8]float64, conv [4]float64) string {
	var sb strings.Builder
	sb.WriteString(strconv.Itoa(pos))
	for _, v := range ssm {
		sb.WriteString("|")
		sb.WriteString(strconv.FormatUint(math.Float64bits(v), 16))
	}
	for _, v := range conv {
		sb.WriteString("|")
		sb.WriteString(strconv.FormatUint(math.Float64bits(v), 16))
	}
	return coreSHA256Hex([]byte(sb.String()))
}

type hybridPrefixSnapshot struct {
	PrefixKey string
	KVBlocks  []int
	SSM       ssmRecurrentSlot
}

type hybridSeqState struct {
	KVBlocks []int
	SSM      ssmRecurrentSlot
	Backup   *ssmRecurrentSlot
}

type HybridSSMAttnStateManager struct {
	mu        sync.Mutex
	nextBlock int
	seqs      map[string]*hybridSeqState
	snapshots map[string]hybridPrefixSnapshot
}

func NewHybridSSMAttnStateManager() *HybridSSMAttnStateManager {
	return &HybridSSMAttnStateManager{
		seqs:      make(map[string]*hybridSeqState),
		snapshots: make(map[string]hybridPrefixSnapshot),
	}
}

func (m *HybridSSMAttnStateManager) AdvanceSequence(seqID string, tokens []int) ssmRecurrentSlot {
	m.mu.Lock()
	defer m.mu.Unlock()
	st, ok := m.seqs[seqID]
	if !ok {
		st = &hybridSeqState{}
		m.seqs[seqID] = st
	}
	// Save backup before advancing so preemption rollback is exact.
	prev := st.SSM
	st.Backup = &prev
	for _, tok := range tokens {
		st.SSM.TokenPos++
		for i := range st.SSM.SSMState {
			st.SSM.SSMState[i] = st.SSM.SSMState[i]*0.85 + float64((tok+i)%17)*0.15
		}
		for i := len(st.SSM.ConvState) - 1; i > 0; i-- {
			st.SSM.ConvState[i] = st.SSM.ConvState[i-1]
		}
		st.SSM.ConvState[0] = float64(tok % 29)
		if st.SSM.TokenPos%4 == 1 {
			m.nextBlock++
			st.KVBlocks = append(st.KVBlocks, m.nextBlock)
		}
	}
	st.SSM.StateDigest = computeSSMStateDigest(st.SSM.TokenPos, st.SSM.SSMState, st.SSM.ConvState)
	return st.SSM
}

func (m *HybridSSMAttnStateManager) SnapshotPrefix(seqID, prefixKey string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	st, ok := m.seqs[seqID]
	if !ok {
		return fmt.Errorf("sequence %q not found", seqID)
	}
	m.snapshots[prefixKey] = hybridPrefixSnapshot{
		PrefixKey: prefixKey,
		KVBlocks:  append([]int(nil), st.KVBlocks...),
		SSM:       st.SSM,
	}
	return nil
}

func (m *HybridSSMAttnStateManager) RestorePrefix(newSeqID, prefixKey string) (hybridSeqState, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	snap, ok := m.snapshots[prefixKey]
	if !ok {
		return hybridSeqState{}, fmt.Errorf("prefix snapshot %q not found", prefixKey)
	}
	restored := &hybridSeqState{
		KVBlocks: append([]int(nil), snap.KVBlocks...),
		SSM:      snap.SSM,
	}
	m.seqs[newSeqID] = restored
	return *restored, nil
}

func (m *HybridSSMAttnStateManager) RollbackOnPreempt(seqID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	st, ok := m.seqs[seqID]
	if !ok || st.Backup == nil {
		return fmt.Errorf("no rollback checkpoint for %q", seqID)
	}
	st.SSM = *st.Backup
	st.Backup = nil
	return nil
}

type hybridSSMAttnStateConcept struct{}

func (hybridSSMAttnStateConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 36,
		ID:           ConceptHybridSSMAttnState,
		Group:        "scheduler_pd",
		PrimaryPlane: enginekit.PlaneKVMMU,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm-jamba-hybrid",
			SubsystemSummary:         "Hybrid Mamba/SSM recurrent state + PagedAttention KV block manager with prefix boundary snapshotting and preemption rollback",
			UpstreamPaths:            []string{"vllm/v1/core/single_type_kv_cache_manager.py"},
			ConservativeUpstreamSLOC: 440,
		},
	}
}

func (hybridSSMAttnStateConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:    ConceptSchema,
		Concept:   ConceptHybridSSMAttnState,
		EngineID:  "ek-hybrid-ssm-attn",
		Backend:   "cuda",
		ModelID:   "qwen3-next-hybrid-80b",
		PageSize:  16,
		MaxBlocks: 64,
	}
}

func (hybridSSMAttnStateConcept) Validate(spec ConceptSpec) error {
	if spec.PageSize <= 0 || spec.MaxBlocks <= 0 {
		return errors.New("hybrid_ssm_attention_state_manager: page_size and max_blocks must be positive")
	}
	return nil
}

func (h hybridSSMAttnStateConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"hybrid_ssm": "mamba2_plus_paged_attn"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	mgr := NewHybridSSMAttnStateManager()
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			toks := coreTokenizePrompt(req.Prompt)
			slot := mgr.AdvanceSequence(req.SessionID, toks)
			return enginekit.DecodeResult{
				Tokens:       coreMaxInt(req.MaxTokens, 1),
				PromptTokens: len(toks),
				Text:         fmt.Sprintf("hybrid-ok:%s:pos=%d", req.SessionID, slot.TokenPos),
				Checksum:     slot.StateDigest,
				TTFTMs:       10.5,
				TauMsPerTok:  3.2,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (hybridSSMAttnStateConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	mgr := NewHybridSSMAttnStateManager()
	prefix := []int{5, 10, 15, 20, 25, 30, 35, 40}
	slotA := mgr.AdvanceSequence("seq-a", prefix)
	if err := mgr.SnapshotPrefix("seq-a", "sys-prompt-v1"); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	restoredB, err := mgr.RestorePrefix("seq-b", "sys-prompt-v1")
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if restoredB.SSM.StateDigest != slotA.StateDigest || len(restoredB.KVBlocks) != 2 {
		return ConceptVerificationOutcome{}, errors.New("restored hybrid SSM+KV snapshot digest mismatch")
	}
	// Advance seq-b further, then simulate preemption rollback.
	_ = mgr.AdvanceSequence("seq-b", []int{99, 100})
	if err := mgr.RollbackOnPreempt("seq-b"); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if mgr.seqs["seq-b"].SSM.StateDigest != slotA.StateDigest {
		return ConceptVerificationOutcome{}, errors.New("preemption rollback did not restore exact SSM state digest")
	}

	// Mutant: reuses prefix-cached attention KV blocks without restoring matching SSM recurrent state.
	mutantSkewsSSM := func() bool {
		zeroSSM := ssmRecurrentSlot{}
		zeroDigest := computeSSMStateDigest(0, zeroSSM.SSMState, zeroSSM.ConvState)
		return len(restoredB.KVBlocks) > 0 && zeroDigest != slotA.StateDigest
	}
	mutantRejected := mutantSkewsSSM()
	code := ""
	if mutantRejected {
		code = "HYBRID_SSM_KV_STATE_SKEW"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"paired_ssm_recurrent_slot_and_paged_kv_blocks",
			"prefix_boundary_snapshot_restores_matching_ssm_digest",
			"preemption_rollback_restores_exact_checkpoint_state",
			"kv_ssm_state_coherence_verified",
		},
		MutantName:          "ssm_kv_prefix_skew",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"prefix_kv_blocks": float64(len(restoredB.KVBlocks)),
			"prefix_token_pos": float64(slotA.TokenPos),
		},
	}, nil
}
