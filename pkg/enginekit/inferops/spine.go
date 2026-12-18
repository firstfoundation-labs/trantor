// Package inferops provides declarative, <=16-SLOC end-to-end compositions for the
// Top-25 SGLang and vLLM serving and runtime concepts across enginekit's 8 planes,
// bridged across zero-import JSON/CUDA artifact seams to trantor-tir's Top-25 GPU
// operations with fail-closed anti-reward-hacking gates.
package inferops

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const (
	ConceptSchema      = "trantor.enginekit.infer-concept/v1"
	ConceptSuiteSchema = "trantor.enginekit.infer-suite-receipt/v1"
	EvidenceSWVerified = "SW_VERIFIED"
)

const (
	// Group A: KV Cache & Memory Architecture (26..31)
	ConceptRadixPrefixCache       = "radix_prefix_cache"
	ConceptPagedKVCOWAllocator    = "paged_kv_cow_allocator"
	ConceptKVEpochTenantIsolation = "kv_epoch_tenant_isolation"
	ConceptHierarchicalKVTiering  = "hierarchical_kv_tiering"
	ConceptSlidingWindowSinks     = "sliding_window_attention_sinks"
	ConceptMLACompressedKVBudget  = "mla_compressed_kv_budget"

	// Group B: Continuous Batching, Chunked Prefill, P/D & Hybrid State (32..36)
	ConceptContinuousBatcher      = "continuous_iteration_batcher"
	ConceptChunkedPrefillBudget   = "chunked_prefill_token_budget"
	ConceptPDDisaggregatedHandoff = "pd_disaggregated_kv_handoff"
	ConceptPrioritySLOPreemption  = "priority_slo_preemption_scheduler"
	ConceptHybridSSMAttnState     = "hybrid_ssm_attention_state_manager"

	// Group C: Constrained Grammar, Speculative Decoding, Sampling & Stream Parsing (37..42)
	ConceptPrefixDFAConstrained = "prefix_dfa_constrained_decoder"
	ConceptJumpForwardFSM       = "jump_forward_compressed_fsm"
	ConceptEagleMTPSpecDecode   = "eagle_mtp_speculative_decoder"
	ConceptTreeAttnSpecVerifier = "tree_attention_spec_verifier"
	ConceptDeterministicSampler = "deterministic_sampler_penalties_logprobs"
	ConceptReasoningToolParser  = "reasoning_and_tool_stream_parser"

	// Group D: Multi-LoRA, MoE EPLB, CUDA Graphs, TP/PP & Sleep/Wake (43..47)
	ConceptMultiLoRARouter  = "multi_lora_batched_router"
	ConceptMoEEPLBRouter    = "moe_eplb_redundant_router"
	ConceptCUDAGraphBuckets = "cudagraph_bucket_dispatcher"
	ConceptTPPPShardPlanner = "tp_pp_shard_comm_planner"
	ConceptSleepWakeOffload = "sleep_wake_weight_offload"

	// Group E: Multimodal MRoPE, TIR Hot-Reload Canary Seam & Anti-Reward-Hacking Harness (48..50)
	ConceptMultimodalMRoPEPacker  = "multimodal_mrope_span_packer"
	ConceptTIRBundleHotReloadSeam = "tir_bundle_hotreload_canary"
	ConceptAntiRewardHackHarness  = "anti_reward_hacking_eval_harness"
)

// AllCanonicalConceptIDs returns the ordered 25 SGLang/vLLM serving & runtime concepts (#26..#50).
func AllCanonicalConceptIDs() []string {
	return []string{
		ConceptRadixPrefixCache,
		ConceptPagedKVCOWAllocator,
		ConceptKVEpochTenantIsolation,
		ConceptHierarchicalKVTiering,
		ConceptSlidingWindowSinks,
		ConceptMLACompressedKVBudget,
		ConceptContinuousBatcher,
		ConceptChunkedPrefillBudget,
		ConceptPDDisaggregatedHandoff,
		ConceptPrioritySLOPreemption,
		ConceptHybridSSMAttnState,
		ConceptPrefixDFAConstrained,
		ConceptJumpForwardFSM,
		ConceptEagleMTPSpecDecode,
		ConceptTreeAttnSpecVerifier,
		ConceptDeterministicSampler,
		ConceptReasoningToolParser,
		ConceptMultiLoRARouter,
		ConceptMoEEPLBRouter,
		ConceptCUDAGraphBuckets,
		ConceptTPPPShardPlanner,
		ConceptSleepWakeOffload,
		ConceptMultimodalMRoPEPacker,
		ConceptTIRBundleHotReloadSeam,
		ConceptAntiRewardHackHarness,
	}
}

// UpstreamConceptBaseline anchors SLOC reduction to conservative real SGLang/vLLM subsystem files.
type UpstreamConceptBaseline struct {
	Engine                   string   `json:"engine"`
	SubsystemSummary         string   `json:"subsystem_summary"`
	UpstreamPaths            []string `json:"upstream_paths"`
	ConservativeUpstreamSLOC int      `json:"conservative_upstream_sloc"`
}

// ConceptDescriptor describes one of the 25 serving concepts (#26..#50).
type ConceptDescriptor struct {
	CatalogIndex int                     `json:"catalog_index"`
	ID           string                  `json:"id"`
	Group        string                  `json:"group"`
	PrimaryPlane enginekit.EnginePlane   `json:"primary_plane"`
	Baseline     UpstreamConceptBaseline `json:"baseline"`
}

// ConceptSpec is the concise (<=16 SLOC) declarative user configuration for any serving concept.
type ConceptSpec struct {
	Schema     string            `json:"schema"`
	Concept    string            `json:"concept"`
	EngineID   string            `json:"engine_id"`
	Backend    string            `json:"backend"`
	ModelID    string            `json:"model_id"`
	PageSize   int               `json:"page_size,omitempty"`
	MaxBlocks  int               `json:"max_blocks,omitempty"`
	BudgetToks int               `json:"budget_toks,omitempty"`
	DraftDepth int               `json:"draft_depth,omitempty"`
	TopK       int               `json:"top_k,omitempty"`
	TopP       float64           `json:"top_p,omitempty"`
	MinP       float64           `json:"min_p,omitempty"`
	Temp       float64           `json:"temp,omitempty"`
	SLOMs      float64           `json:"slo_ms,omitempty"`
	TPDegree   int               `json:"tp_degree,omitempty"`
	PPDegree   int               `json:"pp_degree,omitempty"`
	EPDegree   int               `json:"ep_degree,omitempty"`
	MaxLoRA    int               `json:"max_lora,omitempty"`
	Params     map[string]string `json:"params,omitempty"`
}

// CompactJSON formats the minimal user-authored declarative JSON for SLOC counting and CLI scaffolding.
func (s ConceptSpec) CompactJSON() (string, error) {
	b, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// ValidateCommon enforces basic schema and identity invariants.
func (s ConceptSpec) ValidateCommon() error {
	if s.Schema != ConceptSchema {
		return fmt.Errorf("inferops: expected schema %q, got %q", ConceptSchema, s.Schema)
	}
	if strings.TrimSpace(s.Concept) == "" {
		return errors.New("inferops: concept is required")
	}
	if strings.TrimSpace(s.EngineID) == "" {
		return errors.New("inferops: engine_id is required")
	}
	if strings.TrimSpace(s.Backend) == "" {
		return errors.New("inferops: backend is required")
	}
	if strings.TrimSpace(s.ModelID) == "" {
		return errors.New("inferops: model_id is required")
	}
	return nil
}

// TIRSeamlessBundle represents a compiled trantor-tir InferOp artifact consumed over the JSON wire seam.
type TIRSeamlessBundle struct {
	Schema        string            `json:"schema"`
	BundleID      string            `json:"bundle_id"`
	Op            string            `json:"op"`
	Slot          string            `json:"slot"`
	Entry         string            `json:"entry"`
	Arch          string            `json:"arch"`
	EvidenceClass string            `json:"evidence_class"`
	KernelSHA256  string            `json:"kernel_sha256"`
	CUDASHA256    string            `json:"cuda_sha256"`
	ReceiptSHA256 string            `json:"receipt_sha256"`
	MaxAbsDiff    float64           `json:"max_abs_diff"`
	Metadata      map[string]string `json:"metadata,omitempty"`
}

// ConceptVerificationOutcome captures behavioral state-machine proof and mutant falsification.
type ConceptVerificationOutcome struct {
	ChecksExecuted      int                `json:"checks_executed"`
	InvariantsVerified  []string           `json:"invariants_verified"`
	TurnReceiptDigest   string             `json:"turn_receipt_digest"`
	AntiMemoNoncePassed bool               `json:"anti_memo_nonce_passed"`
	MutantName          string             `json:"mutant_name"`
	MutantRejected      bool               `json:"mutant_rejected"`
	MutantRejectionCode string             `json:"mutant_rejection_code"`
	Metrics             map[string]float64 `json:"metrics,omitempty"`
}

// ConceptVerifyReceipt is the tamper-evident verification receipt for one serving concept.
type ConceptVerifyReceipt struct {
	Schema           string                     `json:"schema"`
	CatalogIndex     int                        `json:"catalog_index"`
	Concept          string                     `json:"concept"`
	Group            string                     `json:"group"`
	PrimaryPlane     enginekit.EnginePlane      `json:"primary_plane"`
	EvidenceClass    string                     `json:"evidence_class"`
	EngineSpecDigest string                     `json:"engine_spec_digest"`
	UserSpecSLOC     int                        `json:"user_spec_sloc"`
	UpstreamSLOC     int                        `json:"upstream_sloc"`
	CodeReductionPct float64                    `json:"code_reduction_pct"`
	Baseline         UpstreamConceptBaseline    `json:"baseline"`
	Outcome          ConceptVerificationOutcome `json:"outcome"`
	ReceiptSHA256    string                     `json:"receipt_sha256"`
}

// ConceptHandler builds an real enginekit.Engine + Hooks for a concept and verifies both positive E2E turns
// and negative counterexample/reward-hack mutants.
type ConceptHandler interface {
	Descriptor() ConceptDescriptor
	DefaultSpec() ConceptSpec
	Validate(spec ConceptSpec) error
	ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error)
	RunBehavioralAndMutantOracle(ctx context.Context, spec ConceptSpec, eng enginekit.Engine, hooks enginekit.Hooks) (ConceptVerificationOutcome, error)
}

var (
	conceptsMu       sync.RWMutex
	conceptsRegistry = map[string]ConceptHandler{}
)

func registerConcept(h ConceptHandler) {
	if h == nil {
		panic("inferops: nil concept handler")
	}
	d := h.Descriptor()
	if strings.TrimSpace(d.ID) == "" {
		panic("inferops: empty concept ID")
	}
	conceptsMu.Lock()
	defer conceptsMu.Unlock()
	if _, exists := conceptsRegistry[d.ID]; exists {
		panic("inferops: duplicate concept registration: " + d.ID)
	}
	conceptsRegistry[d.ID] = h
}

// LookupConcept finds a registered SGLang/vLLM serving concept handler by canonical ID.
func LookupConcept(id string) (ConceptHandler, bool) {
	conceptsMu.RLock()
	defer conceptsMu.RUnlock()
	h, ok := conceptsRegistry[strings.TrimSpace(id)]
	return h, ok
}

// ListConcepts returns all registered concepts ordered by CatalogIndex (#26..#50).
func ListConcepts() []ConceptDescriptor {
	conceptsMu.RLock()
	defer conceptsMu.RUnlock()
	out := make([]ConceptDescriptor, 0, len(conceptsRegistry))
	for _, h := range conceptsRegistry {
		out = append(out, h.Descriptor())
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].CatalogIndex != out[j].CatalogIndex {
			return out[i].CatalogIndex < out[j].CatalogIndex
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// CountSpecSLOC counts substantive non-empty, non-comment, non-outer-brace lines.
func CountSpecSLOC(src string) int {
	count := 0
	for _, raw := range strings.Split(src, "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "//") || strings.HasPrefix(line, "#") ||
			line == "{" || line == "}" || line == "}," {
			continue
		}
		count++
	}
	if count == 0 && strings.TrimSpace(src) != "" {
		return 1
	}
	return count
}

// BuildAndVerifyConcept composes a real 8-plane enginekit.Engine, runs multi-nonce E2E turns through
// enginekit.Runner (anti-H4 memoization check), verifies >=90% SLOC reduction, and enforces mandatory
// counterexample mutant rejection.
func BuildAndVerifyConcept(ctx context.Context, spec ConceptSpec) (*ConceptVerifyReceipt, error) {
	if err := spec.ValidateCommon(); err != nil {
		return nil, err
	}
	h, ok := LookupConcept(spec.Concept)
	if !ok {
		return nil, fmt.Errorf("inferops: unknown concept %q", spec.Concept)
	}
	if err := h.Validate(spec); err != nil {
		return nil, err
	}
	desc := h.Descriptor()
	if desc.Baseline.ConservativeUpstreamSLOC <= 0 {
		return nil, fmt.Errorf("inferops %s: zero upstream SLOC denominator forbidden (anti-0/0)", spec.Concept)
	}
	compact, err := spec.CompactJSON()
	if err != nil {
		return nil, err
	}
	userSLOC := CountSpecSLOC(compact)
	reductionPct := (1.0 - float64(userSLOC)/float64(desc.Baseline.ConservativeUpstreamSLOC)) * 100.0
	if reductionPct < 90.0 {
		return nil, fmt.Errorf("inferops %s: SLOC reduction %.2f%% (<90.0%% required; user=%d upstream=%d)",
			spec.Concept, reductionPct, userSLOC, desc.Baseline.ConservativeUpstreamSLOC)
	}

	eng, hooks, err := h.ComposeEngine(spec)
	if err != nil {
		return nil, fmt.Errorf("inferops %s compose engine: %w", spec.Concept, err)
	}
	runner := enginekit.NewRunner(eng, hooks)

	// Anti-H4 fresh-input / anti-caching turn probe across two distinct nonces.
	recA, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{
		SessionID: "sess-nonce-a",
		TenantID:  "tenant-alpha",
		Prompt:    "Verify SGLang/vLLM concept " + spec.Concept + " nonce=alpha-101",
		MaxTokens: 32,
		Metadata:  map[string]string{"nonce": "alpha-101"},
	})
	if err != nil {
		return nil, fmt.Errorf("inferops %s runner turn A: %w", spec.Concept, err)
	}
	recB, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{
		SessionID: "sess-nonce-b",
		TenantID:  "tenant-alpha",
		Prompt:    "Verify SGLang/vLLM concept " + spec.Concept + " nonce=beta-202-extended-tail",
		MaxTokens: 48,
		Metadata:  map[string]string{"nonce": "beta-202"},
	})
	if err != nil {
		return nil, fmt.Errorf("inferops %s runner turn B: %w", spec.Concept, err)
	}
	if recA.ReceiptDigest == "" || recB.ReceiptDigest == "" || recA.ReceiptDigest == recB.ReceiptDigest {
		return nil, fmt.Errorf("inferops %s: anti-H4 turn receipt memoization detected (%s vs %s)",
			spec.Concept, recA.ReceiptDigest, recB.ReceiptDigest)
	}

	outcome, err := h.RunBehavioralAndMutantOracle(ctx, spec, eng, hooks)
	if err != nil {
		return nil, fmt.Errorf("inferops %s behavioral oracle: %w", spec.Concept, err)
	}
	if outcome.ChecksExecuted <= 0 || len(outcome.InvariantsVerified) == 0 {
		return nil, fmt.Errorf("inferops %s: zero checks/invariants executed (anti-0/0)", spec.Concept)
	}
	if !outcome.MutantRejected || strings.TrimSpace(outcome.MutantRejectionCode) == "" {
		return nil, fmt.Errorf("inferops %s: MUTANT_SURVIVED (%q was not rejected)", spec.Concept, outcome.MutantName)
	}
	outcome.TurnReceiptDigest = recA.ReceiptDigest
	outcome.AntiMemoNoncePassed = true

	rec := &ConceptVerifyReceipt{
		Schema:           ConceptSuiteSchema,
		CatalogIndex:     desc.CatalogIndex,
		Concept:          spec.Concept,
		Group:            desc.Group,
		PrimaryPlane:     desc.PrimaryPlane,
		EvidenceClass:    EvidenceSWVerified,
		EngineSpecDigest: eng.SpecDigest(),
		UserSpecSLOC:     userSLOC,
		UpstreamSLOC:     desc.Baseline.ConservativeUpstreamSLOC,
		CodeReductionPct: math.Round(reductionPct*100) / 100,
		Baseline:         desc.Baseline,
		Outcome:          outcome,
	}
	raw, err := json.Marshal(rec)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(raw)
	rec.ReceiptSHA256 = "sha256:" + hex.EncodeToString(sum[:])
	return rec, nil
}
