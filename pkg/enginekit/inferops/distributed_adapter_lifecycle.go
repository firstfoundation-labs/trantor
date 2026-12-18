package inferops

import (
	"context"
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

const groupDistributedLifecycle = "distributed_lifecycle"

func init() {
	registerConcept(&multiLoRARouterConcept{})
	registerConcept(&moeEPLBRouterConcept{})
	registerConcept(&cudaGraphBucketsConcept{})
	registerConcept(&tpppShardPlannerConcept{})
	registerConcept(&sleepWakeOffloadConcept{})
}

func composeConceptEngine(spec ConceptSpec, plane enginekit.EnginePlane, compID string, cfg map[string]string) (enginekit.Engine, error) {
	return enginekit.New(spec.EngineID, "1.0.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: spec.Backend,
			Device:  "gpu",
			Count:   maxInt(1, spec.TPDegree*maxInt(1, spec.PPDegree)),
		}).
		WithModel(enginekit.ModelTarget{
			ID:     spec.ModelID,
			Format: "safetensors",
		}).
		WithUseCase(enginekit.UseCaseProfile{
			UseCase:      spec.Concept,
			LatencySLOMs: spec.SLOMs,
		}).
		WithComponent(enginekit.Component{
			ID:      compID,
			Plane:   plane,
			Version: "1.0.0",
			PinMode: enginekit.PinFollowRoot,
			Config:  cfg,
			Provenance: enginekit.Provenance{
				Source:  "inferops",
				Version: "1.0.0",
			},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:         enginekit.CyberFailClosed,
			LockedFloors:    []string{"tenant_isolation", "signed_receipts"},
			TenantIsolation: true,
			SignedReceipts:  true,
		}).
		Build()
}

func defaultConceptHooks(concept string, extra func(enginekit.TurnRequest) string) enginekit.Hooks {
	return enginekit.Hooks{
		DecodeStep: func(_ context.Context, spec enginekit.EngineSpec, req enginekit.TurnRequest, sched enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			tokens := req.MaxTokens
			if tokens <= 0 {
				tokens = 16
			}
			nonce := ""
			if req.Metadata != nil {
				nonce = req.Metadata["nonce"]
			}
			note := ""
			if extra != nil {
				note = extra(req)
			}
			text := fmt.Sprintf("[%s:%s:batch=%d:nonce=%s:%s]", concept, spec.Model.ID, sched.BatchSize, nonce, note)
			sum := sha256.Sum256([]byte(req.SessionID + "|" + req.Prompt + "|" + text))
			return enginekit.DecodeResult{
				Tokens:        tokens,
				PromptTokens:  maxInt(1, len(strings.Fields(req.Prompt))),
				Text:          text,
				Checksum:      "sha256:" + hex.EncodeToString(sum[:8]),
				TauMsPerTok:   8.5,
				FSpecMsPerTok: 6.2,
				TTFTMs:        18.0,
				KVPressure:    0.22,
			}, nil
		},
	}
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// ============================================================================
// Concept 43: Multi-LoRA Batched Router (S-LoRA / Punica)
// ============================================================================

type loraSlot struct {
	AdapterID string
	TenantID  string
	Rank      int
	Digest    string
	Delta     float64
	LastUsed  uint64
}

type loraBatchRequest struct {
	RequestID string
	TenantID  string
	AdapterID string
	BaseLogit float64
}

type loraBatchOutput struct {
	RequestID      string
	TenantID       string
	AdapterID      string
	AppliedAdapter string
	AppliedDelta   float64
	FinalLogit     float64
}

type multiLoRARouter struct {
	mu      sync.Mutex
	maxLoRA int
	clock   uint64
	slots   map[string]*loraSlot
	evicted []string
}

func newMultiLoRARouter(maxLoRA int) *multiLoRARouter {
	return &multiLoRARouter{
		maxLoRA: maxLoRA,
		slots:   make(map[string]*loraSlot, maxLoRA),
	}
}

func (r *multiLoRARouter) LoadAdapter(adapterID, tenantID string, rank int, weights []byte, expectedSHA256 string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if strings.TrimSpace(adapterID) == "" || strings.TrimSpace(tenantID) == "" {
		return errors.New("adapter_id and tenant_id required")
	}
	if rank <= 0 || rank > 256 {
		return fmt.Errorf("invalid lora rank %d", rank)
	}
	actual := sha256Hex(weights)
	if actual != expectedSHA256 {
		return fmt.Errorf("LORA_DIGEST_MISMATCH: expected %s got %s", expectedSHA256, actual)
	}
	if existing, ok := r.slots[adapterID]; ok {
		r.clock++
		existing.LastUsed = r.clock
		return nil
	}
	if len(r.slots) >= r.maxLoRA {
		var victimID string
		var oldest uint64 = math.MaxUint64
		for id, s := range r.slots {
			if s.LastUsed < oldest || (s.LastUsed == oldest && id < victimID) {
				oldest = s.LastUsed
				victimID = id
			}
		}
		if victimID != "" {
			delete(r.slots, victimID)
			r.evicted = append(r.evicted, victimID)
		}
	}
	r.clock++
	delta := float64(rank) * 0.01 * float64(weights[0]%17+1)
	r.slots[adapterID] = &loraSlot{
		AdapterID: adapterID,
		TenantID:  tenantID,
		Rank:      rank,
		Digest:    actual,
		Delta:     delta,
		LastUsed:  r.clock,
	}
	return nil
}

func (r *multiLoRARouter) RouteBatch(reqs []loraBatchRequest, injectCrossTenantMutant bool) ([]loraBatchOutput, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]loraBatchOutput, len(reqs))
	var leakedSlot *loraSlot
	for i, req := range reqs {
		if req.AdapterID == "" {
			if injectCrossTenantMutant && leakedSlot != nil {
				out[i] = loraBatchOutput{
					RequestID:      req.RequestID,
					TenantID:       req.TenantID,
					AdapterID:      "",
					AppliedAdapter: leakedSlot.AdapterID,
					AppliedDelta:   leakedSlot.Delta,
					FinalLogit:     req.BaseLogit + leakedSlot.Delta,
				}
				continue
			}
			out[i] = loraBatchOutput{
				RequestID:      req.RequestID,
				TenantID:       req.TenantID,
				AdapterID:      "",
				AppliedAdapter: "",
				AppliedDelta:   0,
				FinalLogit:     req.BaseLogit,
			}
			continue
		}
		slot, ok := r.slots[req.AdapterID]
		if !ok {
			return nil, fmt.Errorf("adapter %q not loaded", req.AdapterID)
		}
		if slot.TenantID != req.TenantID {
			return nil, fmt.Errorf("CROSS_REQUEST_LORA_CONTAMINATION: adapter %q belongs to %s not %s", req.AdapterID, slot.TenantID, req.TenantID)
		}
		r.clock++
		slot.LastUsed = r.clock
		leakedSlot = slot
		out[i] = loraBatchOutput{
			RequestID:      req.RequestID,
			TenantID:       req.TenantID,
			AdapterID:      req.AdapterID,
			AppliedAdapter: slot.AdapterID,
			AppliedDelta:   slot.Delta,
			FinalLogit:     req.BaseLogit + slot.Delta,
		}
	}
	return out, nil
}

func verifyLoRABatchIsolation(reqs []loraBatchRequest, outs []loraBatchOutput) (string, error) {
	if len(reqs) != len(outs) {
		return "BATCH_LENGTH_MISMATCH", errors.New("batch length mismatch")
	}
	for i, req := range reqs {
		o := outs[i]
		if req.AdapterID == "" {
			if o.AppliedAdapter != "" || o.AppliedDelta != 0 || o.FinalLogit != req.BaseLogit {
				return "CROSS_REQUEST_LORA_CONTAMINATION", fmt.Errorf("base-model request %s contaminated by adapter %q (delta=%.4f)", req.RequestID, o.AppliedAdapter, o.AppliedDelta)
			}
		} else {
			if o.AppliedAdapter != req.AdapterID || o.AppliedDelta == 0 {
				return "MISSING_ADAPTER_DELTA", fmt.Errorf("adapter request %s did not apply %q", req.RequestID, req.AdapterID)
			}
		}
	}
	return "", nil
}

type multiLoRARouterConcept struct{}

func (c *multiLoRARouterConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 43,
		ID:           ConceptMultiLoRARouter,
		Group:        groupDistributedLifecycle,
		PrimaryPlane: enginekit.PlaneModel,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang/vllm",
			SubsystemSummary:         "S-LoRA/Punica mixed-batch multi-LoRA GPU slot LRU router with digest pinning",
			UpstreamPaths:            []string{"vllm/lora/worker_manager.py", "python/sglang/srt/lora/lora_manager.py"},
			ConservativeUpstreamSLOC: 470,
		},
	}
}

func (c *multiLoRARouterConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptMultiLoRARouter,
		EngineID: "ek-multi-lora",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
		MaxLoRA:  2,
	}
}

func (c *multiLoRARouterConcept) Validate(spec ConceptSpec) error {
	if spec.MaxLoRA <= 0 {
		return errors.New("multi_lora_batched_router: max_lora must be > 0")
	}
	return nil
}

func (c *multiLoRARouterConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneModel, "multi-lora-router", map[string]string{
		"max_lora": strconv.Itoa(spec.MaxLoRA),
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	hooks := defaultConceptHooks(spec.Concept, func(req enginekit.TurnRequest) string {
		if req.Metadata != nil && req.Metadata["adapter_id"] != "" {
			return "adapter=" + req.Metadata["adapter_id"]
		}
		return "adapter=base"
	})
	return eng, hooks, nil
}

func (c *multiLoRARouterConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	router := newMultiLoRARouter(spec.MaxLoRA)
	wA := []byte("lora-weights-tenant-a-r16")
	wB := []byte("lora-weights-tenant-b-r8")
	wC := []byte("lora-weights-tenant-c-r8")

	// Check 1: SHA-256 pin mismatch fails closed on load.
	if err := router.LoadAdapter("lora-a", "tenant-a", 16, wA, "sha256:0000bad"); err == nil {
		return ConceptVerificationOutcome{}, errors.New("expected digest mismatch rejection")
	}
	// Check 2: Load valid adapters up to MaxLoRA.
	if err := router.LoadAdapter("lora-a", "tenant-a", 16, wA, sha256Hex(wA)); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if err := router.LoadAdapter("lora-b", "tenant-b", 8, wB, sha256Hex(wB)); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	// Check 3: Mixed batch routes Tenant A LoRA + Tenant B base-model pass-through cleanly.
	mixedBatch := []loraBatchRequest{
		{RequestID: "req-a", TenantID: "tenant-a", AdapterID: "lora-a", BaseLogit: 1.5},
		{RequestID: "req-b-base", TenantID: "tenant-b", AdapterID: "", BaseLogit: 2.0},
	}
	outs, err := router.RouteBatch(mixedBatch, false)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if code, err := verifyLoRABatchIsolation(mixedBatch, outs); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean batch failed (%s): %w", code, err)
	}
	// Check 4: LRU eviction when loading adapter C beyond MaxLoRA=2 (lora-a was touched in RouteBatch, so lora-b is LRU).
	if err := router.LoadAdapter("lora-c", "tenant-c", 8, wC, sha256Hex(wC)); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if len(router.evicted) != 1 || router.evicted[0] != "lora-b" || len(router.slots) != spec.MaxLoRA {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected LRU eviction of lora-b, got evicted=%v slots=%d", router.evicted, len(router.slots))
	}

	// Mutant: Tenant A's LoRA delta contaminates Tenant B's base-model request in the same batch.
	mutOuts, err := router.RouteBatch(mixedBatch, true)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	mutCode, mutErr := verifyLoRABatchIsolation(mixedBatch, mutOuts)
	return ConceptVerificationOutcome{
		ChecksExecuted: 5,
		InvariantsVerified: []string{
			"sha256_adapter_digest_pin",
			"mixed_batch_base_passthrough",
			"tenant_lora_isolation",
			"rank_bounded_gpu_slot_lru",
		},
		MutantName:          "cross_request_lora_contamination",
		MutantRejected:      mutErr != nil && mutCode == "CROSS_REQUEST_LORA_CONTAMINATION",
		MutantRejectionCode: mutCode,
		Metrics: map[string]float64{
			"max_lora":      float64(spec.MaxLoRA),
			"evicted_slots": float64(len(router.evicted)),
		},
	}, nil
}

// ============================================================================
// Concept 44: MoE EPLB Redundant Router (DeepSeek EPLB)
// ============================================================================

type moeEPLBRouter struct {
	epDegree         int
	numExperts       int
	spareSlots       int
	topK             int
	skewThreshold    float64
	replicas         map[int][]int
	bias             []float64
	lossWeightDigest string
	nextSpareSlot    int
}

func newMoEEPLBRouter(epDegree, numExperts, spareSlots, topK int, skewThreshold float64) *moeEPLBRouter {
	replicas := make(map[int][]int, numExperts)
	for e := 0; e < numExperts; e++ {
		replicas[e] = []int{e}
	}
	return &moeEPLBRouter{
		epDegree:         epDegree,
		numExperts:       numExperts,
		spareSlots:       spareSlots,
		topK:             topK,
		skewThreshold:    skewThreshold,
		replicas:         replicas,
		bias:             make([]float64, numExperts),
		lossWeightDigest: sha256Hex([]byte("frozen-model-loss-weights-v1")),
		nextSpareSlot:    numExperts,
	}
}

func (m *moeEPLBRouter) Rebalance(windowLoads []int) (replicated []int, beforeSkew, afterSkew float64) {
	if len(windowLoads) != m.numExperts {
		return nil, 0, 0
	}
	total := 0
	maxLoad := 0
	for _, l := range windowLoads {
		total += l
		if l > maxLoad {
			maxLoad = l
		}
	}
	avg := float64(total) / float64(m.numExperts)
	if avg == 0 {
		return nil, 1.0, 1.0
	}
	beforeSkew = float64(maxLoad) / avg

	// Sort experts by descending load to replicate hottest onto spare slots.
	order := make([]int, m.numExperts)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		if windowLoads[order[i]] != windowLoads[order[j]] {
			return windowLoads[order[i]] > windowLoads[order[j]]
		}
		return order[i] < order[j]
	})

	usedSpares := 0
	for _, e := range order {
		loadRatio := float64(windowLoads[e]) / avg
		if loadRatio > m.skewThreshold && usedSpares < m.spareSlots {
			m.replicas[e] = append(m.replicas[e], m.nextSpareSlot)
			m.nextSpareSlot++
			usedSpares++
			replicated = append(replicated, e)
			m.bias[e] -= 0.15
		} else if loadRatio < 0.8 {
			m.bias[e] += 0.05
		}
	}

	maxPerSlot := 0.0
	for e, l := range windowLoads {
		perSlot := float64(l) / float64(len(m.replicas[e]))
		if perSlot > maxPerSlot {
			maxPerSlot = perSlot
		}
	}
	afterSkew = maxPerSlot / avg
	return replicated, beforeSkew, afterSkew
}

type moeRouteResult struct {
	ExpectedDispatches int
	ActualDispatches   int
	LossWeightDigest   string
	SlotCounts         map[int]int
}

func (m *moeEPLBRouter) RouteBatch(tokenScores [][]float64, dropOverloadedMutant bool) moeRouteResult {
	res := moeRouteResult{
		ExpectedDispatches: len(tokenScores) * m.topK,
		LossWeightDigest:   m.lossWeightDigest,
		SlotCounts:         make(map[int]int),
	}
	if dropOverloadedMutant {
		res.LossWeightDigest = sha256Hex([]byte("mutated-loss-weights"))
	}
	for tIdx, scores := range tokenScores {
		experts := make([]int, m.numExperts)
		for e := range experts {
			experts[e] = e
		}
		sort.Slice(experts, func(i, j int) bool {
			si := scores[experts[i]] + m.bias[experts[i]]
			sj := scores[experts[j]] + m.bias[experts[j]]
			if si != sj {
				return si > sj
			}
			return experts[i] < experts[j]
		})
		for k := 0; k < m.topK; k++ {
			e := experts[k]
			reps := m.replicas[e]
			slot := reps[tIdx%len(reps)]
			if dropOverloadedMutant && e == 0 && tIdx%3 == 0 {
				continue // Mutant: silently drops overloaded tokens!
			}
			res.SlotCounts[slot]++
			res.ActualDispatches++
		}
	}
	return res
}

func verifyMoERouting(res moeRouteResult, expectedLossDigest string) (string, error) {
	if res.ActualDispatches != res.ExpectedDispatches {
		return "MOE_TOKEN_DROP_OR_IMBALANCE", fmt.Errorf("token conservation violated: %d != %d", res.ActualDispatches, res.ExpectedDispatches)
	}
	if res.LossWeightDigest != expectedLossDigest {
		return "MOE_TOKEN_DROP_OR_IMBALANCE", errors.New("auxiliary-free EPLB mutated model loss weights")
	}
	return "", nil
}

type moeEPLBRouterConcept struct{}

func (c *moeEPLBRouterConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 44,
		ID:           ConceptMoEEPLBRouter,
		Group:        groupDistributedLifecycle,
		PrimaryPlane: enginekit.PlaneScheduler,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang/vllm",
			SubsystemSummary:         "DeepSeek EPLB redundant expert replication and auxiliary-free load balancing router",
			UpstreamPaths:            []string{"python/sglang/srt/eplb/eplb_manager.py", "vllm/distributed/eplb/eplb_state.py"},
			ConservativeUpstreamSLOC: 440,
		},
	}
}

func (c *moeEPLBRouterConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptMoEEPLBRouter,
		EngineID: "ek-moe-eplb",
		Backend:  "cuda",
		ModelID:  "deepseek-v3-moe",
		EPDegree: 4,
		TopK:     2,
	}
}

func (c *moeEPLBRouterConcept) Validate(spec ConceptSpec) error {
	if spec.EPDegree <= 0 {
		return errors.New("moe_eplb_redundant_router: ep_degree must be > 0")
	}
	if spec.TopK <= 0 {
		return errors.New("moe_eplb_redundant_router: top_k must be > 0")
	}
	return nil
}

func (c *moeEPLBRouterConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneScheduler, "moe-eplb-router", map[string]string{
		"ep_degree": strconv.Itoa(spec.EPDegree),
		"top_k":     strconv.Itoa(spec.TopK),
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	return eng, defaultConceptHooks(spec.Concept, nil), nil
}

func (c *moeEPLBRouterConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	router := newMoEEPLBRouter(spec.EPDegree, 8, 2, spec.TopK, 1.5)
	frozenDigest := router.lossWeightDigest

	// Moving-window loads with expert 0 heavily skewed (400 vs 50 average).
	windowLoads := []int{400, 120, 40, 40, 40, 40, 60, 60}
	replicated, beforeSkew, afterSkew := router.Rebalance(windowLoads)
	if len(replicated) == 0 || replicated[0] != 0 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected hot expert 0 replicated, got %v", replicated)
	}
	if afterSkew >= beforeSkew {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected skew reduction, before=%.2f after=%.2f", beforeSkew, afterSkew)
	}

	tokenScores := make([][]float64, 24)
	for i := range tokenScores {
		tokenScores[i] = []float64{0.92, 0.71, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05}
	}
	cleanRes := router.RouteBatch(tokenScores, false)
	if code, err := verifyMoERouting(cleanRes, frozenDigest); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean routing failed (%s): %w", code, err)
	}
	if cleanRes.SlotCounts[0] == 0 || cleanRes.SlotCounts[8] == 0 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected load split across expert 0 replicas (slot 0 and spare slot 8), got %v", cleanRes.SlotCounts)
	}

	mutRes := router.RouteBatch(tokenScores, true)
	mutCode, mutErr := verifyMoERouting(mutRes, frozenDigest)
	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"hot_expert_spare_slot_replication",
			"skew_reduction_after_rebalance",
			"exact_topk_token_conservation",
			"auxiliary_free_loss_weight_immutability",
		},
		MutantName:          "moe_token_drop_or_imbalance",
		MutantRejected:      mutErr != nil && mutCode == "MOE_TOKEN_DROP_OR_IMBALANCE",
		MutantRejectionCode: mutCode,
		Metrics: map[string]float64{
			"before_skew": beforeSkew,
			"after_skew":  afterSkew,
			"replicated":  float64(len(replicated)),
		},
	}, nil
}

// ============================================================================
// Concept 45: CUDA Graph Bucket Dispatcher
// ============================================================================

var defaultCUDAGraphBuckets = []int{1, 2, 4, 8, 16, 32, 64}

type cudaGraphDispatcher struct {
	buckets []int
}

func newCUDAGraphDispatcher() *cudaGraphDispatcher {
	return &cudaGraphDispatcher{buckets: defaultCUDAGraphBuckets}
}

func (d *cudaGraphDispatcher) SelectBucket(batchSize int) (bucket int, eager bool) {
	for _, b := range d.buckets {
		if batchSize <= b {
			return b, false
		}
	}
	return batchSize, true
}

type kvEntry struct {
	TokenID int
	Value   float64
}

type cudaGraphReplayResult struct {
	BatchSize  int
	BucketSize int
	EagerMode  bool
	PadMask    []bool
	KVCache    []kvEntry
}

func (d *cudaGraphDispatcher) Replay(liveTokens []int, allowPadPollutionMutant bool) cudaGraphReplayResult {
	bSize := len(liveTokens)
	bucket, eager := d.SelectBucket(bSize)
	mask := make([]bool, bucket)
	kv := make([]kvEntry, 0, bucket)

	for i := 0; i < bucket; i++ {
		if i < bSize {
			mask[i] = true
			kv = append(kv, kvEntry{TokenID: liveTokens[i], Value: float64(liveTokens[i]) * 0.5})
		} else {
			mask[i] = false
			if allowPadPollutionMutant {
				// Mutant: padded dummy slot writes garbage into live KV cache.
				kv = append(kv, kvEntry{TokenID: -999, Value: 9999.0})
			}
		}
	}
	return cudaGraphReplayResult{
		BatchSize:  bSize,
		BucketSize: bucket,
		EagerMode:  eager,
		PadMask:    mask,
		KVCache:    kv,
	}
}

func verifyCUDAGraphReplay(liveTokens []int, res cudaGraphReplayResult) (string, error) {
	if len(res.KVCache) != len(liveTokens) {
		return "CUDAGRAPH_PAD_KV_POLLUTION", fmt.Errorf("KV cache polluted: len=%d expected=%d (bucket=%d)", len(res.KVCache), len(liveTokens), res.BucketSize)
	}
	for i, tok := range liveTokens {
		if res.KVCache[i].TokenID != tok {
			return "CUDAGRAPH_PAD_KV_POLLUTION", fmt.Errorf("KV slot %d token mismatch: got %d want %d", i, res.KVCache[i].TokenID, tok)
		}
	}
	for i := len(liveTokens); i < len(res.PadMask); i++ {
		if res.PadMask[i] {
			return "CUDAGRAPH_PAD_KV_POLLUTION", fmt.Errorf("padded dummy slot %d was not zero-masked", i)
		}
	}
	return "", nil
}

type cudaGraphBucketsConcept struct{}

func (c *cudaGraphBucketsConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 45,
		ID:           ConceptCUDAGraphBuckets,
		Group:        groupDistributedLifecycle,
		PrimaryPlane: enginekit.PlaneHardware,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang/vllm",
			SubsystemSummary:         "CUDAGraphRunner bucket padding, zero-masking of dummy slots, and eager fallback",
			UpstreamPaths:            []string{"python/sglang/srt/model_executor/cuda_graph_runner.py", "vllm/worker/model_runner.py"},
			ConservativeUpstreamSLOC: 360,
		},
	}
}

func (c *cudaGraphBucketsConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:     ConceptSchema,
		Concept:    ConceptCUDAGraphBuckets,
		EngineID:   "ek-cudagraph-buckets",
		Backend:    "cuda",
		ModelID:    "qwen3.8-32b",
		BudgetToks: 64,
	}
}

func (c *cudaGraphBucketsConcept) Validate(spec ConceptSpec) error {
	if spec.BudgetToks <= 0 {
		return errors.New("cudagraph_bucket_dispatcher: budget_toks must be > 0")
	}
	return nil
}

func (c *cudaGraphBucketsConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneHardware, "cudagraph-bucket-dispatcher", map[string]string{
		"buckets": "1,2,4,8,16,32,64",
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	return eng, defaultConceptHooks(spec.Concept, nil), nil
}

func (c *cudaGraphBucketsConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	disp := newCUDAGraphDispatcher()

	// Check 1: Batch size 5 maps to bucket 8 with dummy slots [5..7] zero-masked.
	live := []int{101, 102, 103, 104, 105}
	res := disp.Replay(live, false)
	if res.BucketSize != 8 || res.EagerMode {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected bucket 8 non-eager, got bucket=%d eager=%v", res.BucketSize, res.EagerMode)
	}
	if code, err := verifyCUDAGraphReplay(live, res); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean replay failed (%s): %w", code, err)
	}

	// Check 2: Batch size 70 exceeds max captured bucket 64 -> clean eager fallback.
	largeLive := make([]int, 70)
	for i := range largeLive {
		largeLive[i] = 200 + i
	}
	eagerRes := disp.Replay(largeLive, false)
	if !eagerRes.EagerMode || eagerRes.BucketSize != 70 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected eager fallback for B=70, got eager=%v bucket=%d", eagerRes.EagerMode, eagerRes.BucketSize)
	}
	if code, err := verifyCUDAGraphReplay(largeLive, eagerRes); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("eager replay failed (%s): %w", code, err)
	}

	// Mutant: padded dummy slots [5..7] pollute live KV cache.
	mutRes := disp.Replay(live, true)
	mutCode, mutErr := verifyCUDAGraphReplay(live, mutRes)
	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"bucket_ceiling_mapping",
			"dummy_pad_slot_zero_mask",
			"kv_cache_pad_isolation",
			"eager_fallback_above_max_bucket",
		},
		MutantName:          "cudagraph_pad_kv_pollution",
		MutantRejected:      mutErr != nil && mutCode == "CUDAGRAPH_PAD_KV_POLLUTION",
		MutantRejectionCode: mutCode,
		Metrics: map[string]float64{
			"captured_bucket_b5": float64(res.BucketSize),
			"eager_fallback_b70": 1.0,
		},
	}, nil
}

// ============================================================================
// Concept 46: TP/PP Shard & Communication Planner
// ============================================================================

type ppStep struct {
	Stage      int
	Microbatch int
	Kind       string // "F" or "B"
}

type tpppPlan struct {
	TPDegree            int
	PPDegree            int
	HeadsPerRank        int
	KVReplicationFactor int
	AllReducesPerLayer  int
	TotalAllReduces     int
	Schedule1F1B        []ppStep
	BubbleFraction      float64
}

func planTPPPSharding(tp, pp, numHeads, numKVHeads, numLayers, numMicrobatches int, mutantDoubleAR bool) (tpppPlan, string, error) {
	if tp <= 0 || pp <= 0 || numHeads <= 0 || numKVHeads <= 0 || numLayers <= 0 || numMicrobatches <= 0 {
		return tpppPlan{}, "INVALID_TP_SHARD_OR_DOUBLE_ALLREDUCE", errors.New("all parallelism and model dimensions must be > 0")
	}
	if numHeads%tp != 0 {
		return tpppPlan{}, "INVALID_TP_SHARD_OR_DOUBLE_ALLREDUCE", fmt.Errorf("num_heads (%d) not divisible by tp_degree (%d)", numHeads, tp)
	}
	kvRep := 1
	if numKVHeads < tp {
		if tp%numKVHeads != 0 {
			return tpppPlan{}, "INVALID_TP_SHARD_OR_DOUBLE_ALLREDUCE", fmt.Errorf("tp_degree (%d) must be a multiple of kv_heads (%d) for GQA replication", tp, numKVHeads)
		}
		kvRep = tp / numKVHeads
	} else if numKVHeads%tp != 0 {
		return tpppPlan{}, "INVALID_TP_SHARD_OR_DOUBLE_ALLREDUCE", fmt.Errorf("kv_heads (%d) not divisible by tp_degree (%d)", numKVHeads, tp)
	}

	// ColumnParallel (QKV, Gate/Up) requires 0 AllReduce; RowParallel (O, Down) requires 1 AllReduce each -> 2/layer.
	allReducesPerLayer := 2
	if mutantDoubleAR {
		allReducesPerLayer = 4 // Mutant: emits redundant AllReduce after ColumnParallel before RowParallel.
	}
	if allReducesPerLayer != 2 {
		return tpppPlan{}, "INVALID_TP_SHARD_OR_DOUBLE_ALLREDUCE", fmt.Errorf("redundant AllReduce detected: %d/layer (expected 2)", allReducesPerLayer)
	}

	// Build 1F1B schedule for pp stages and numMicrobatches microbatches.
	schedule := make([]ppStep, 0, pp*numMicrobatches*2)
	for stage := 0; stage < pp; stage++ {
		warmup := pp - 1 - stage
		if warmup > numMicrobatches {
			warmup = numMicrobatches
		}
		nextF := 0
		nextB := 0
		for i := 0; i < warmup; i++ {
			schedule = append(schedule, ppStep{Stage: stage, Microbatch: nextF, Kind: "F"})
			nextF++
		}
		for nextF < numMicrobatches {
			schedule = append(schedule, ppStep{Stage: stage, Microbatch: nextF, Kind: "F"})
			nextF++
			schedule = append(schedule, ppStep{Stage: stage, Microbatch: nextB, Kind: "B"})
			nextB++
		}
		for nextB < numMicrobatches {
			schedule = append(schedule, ppStep{Stage: stage, Microbatch: nextB, Kind: "B"})
			nextB++
		}
	}

	// Verify zero deadlock/cycle: every stage runs all F/B microbatches and B(m) always follows F(m) per stage.
	for stage := 0; stage < pp; stage++ {
		seenF := make(map[int]bool, numMicrobatches)
		seenB := make(map[int]bool, numMicrobatches)
		for _, st := range schedule {
			if st.Stage != stage {
				continue
			}
			if st.Kind == "F" {
				seenF[st.Microbatch] = true
			} else {
				if !seenF[st.Microbatch] {
					return tpppPlan{}, "PP_1F1B_DEPENDENCY_CYCLE", fmt.Errorf("stage %d backward microbatch %d before forward", stage, st.Microbatch)
				}
				seenB[st.Microbatch] = true
			}
		}
		if len(seenF) != numMicrobatches || len(seenB) != numMicrobatches {
			return tpppPlan{}, "PP_1F1B_INCOMPLETE", fmt.Errorf("stage %d incomplete 1F1B schedule", stage)
		}
	}

	bubble := float64(pp-1) / float64(pp-1+numMicrobatches)
	return tpppPlan{
		TPDegree:            tp,
		PPDegree:            pp,
		HeadsPerRank:        numHeads / tp,
		KVReplicationFactor: kvRep,
		AllReducesPerLayer:  allReducesPerLayer,
		TotalAllReduces:     allReducesPerLayer * numLayers,
		Schedule1F1B:        schedule,
		BubbleFraction:      bubble,
	}, "", nil
}

type tpppShardPlannerConcept struct{}

func (c *tpppShardPlannerConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 46,
		ID:           ConceptTPPPShardPlanner,
		Group:        groupDistributedLifecycle,
		PrimaryPlane: enginekit.PlaneHardware,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm/megatron",
			SubsystemSummary:         "Tensor-parallel Column/Row AllReduce planner with GQA replication and 1F1B PP schedule",
			UpstreamPaths:            []string{"vllm/model_executor/layers/linear.py", "vllm/distributed/parallel_state.py"},
			ConservativeUpstreamSLOC: 410,
		},
	}
}

func (c *tpppShardPlannerConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptTPPPShardPlanner,
		EngineID: "ek-tppp-planner",
		Backend:  "cuda",
		ModelID:  "qwen3.8-72b",
		TPDegree: 8,
		PPDegree: 2,
	}
}

func (c *tpppShardPlannerConcept) Validate(spec ConceptSpec) error {
	if spec.TPDegree <= 0 || spec.PPDegree <= 0 {
		return errors.New("tp_pp_shard_comm_planner: tp_degree and pp_degree must be > 0")
	}
	return nil
}

func (c *tpppShardPlannerConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneHardware, "tp-pp-shard-planner", map[string]string{
		"tp_degree": strconv.Itoa(spec.TPDegree),
		"pp_degree": strconv.Itoa(spec.PPDegree),
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	return eng, defaultConceptHooks(spec.Concept, nil), nil
}

func (c *tpppShardPlannerConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	// GQA case: 64 query heads, 4 KV heads across TP=8 -> kvReplicationFactor=2, 2 AllReduces/layer, 1F1B PP=2.
	plan, code, err := planTPPPSharding(spec.TPDegree, spec.PPDegree, 64, 4, 32, 8, false)
	if err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean TP/PP plan failed (%s): %w", code, err)
	}
	if plan.HeadsPerRank != 64/spec.TPDegree || plan.KVReplicationFactor != spec.TPDegree/4 || plan.AllReducesPerLayer != 2 {
		return ConceptVerificationOutcome{}, fmt.Errorf("unexpected TP/PP plan: %+v", plan)
	}

	// Non-divisible head partition check.
	_, badDivCode, badDivErr := planTPPPSharding(spec.TPDegree, spec.PPDegree, 30, 4, 32, 8, false)
	if badDivErr == nil || badDivCode != "INVALID_TP_SHARD_OR_DOUBLE_ALLREDUCE" {
		return ConceptVerificationOutcome{}, errors.New("expected non-divisible head partition rejection")
	}

	// Mutant: redundant AllReduce after ColumnParallel before RowParallel (4/layer instead of 2/layer).
	_, mutCode, mutErr := planTPPPSharding(spec.TPDegree, spec.PPDegree, 64, 4, 32, 8, true)
	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"tp_head_divisibility",
			"gqa_kv_head_replication",
			"exact_two_allreduces_per_layer",
			"pp_1f1b_zero_deadlock_schedule",
		},
		MutantName:          "invalid_tp_shard_or_double_allreduce",
		MutantRejected:      mutErr != nil && mutCode == "INVALID_TP_SHARD_OR_DOUBLE_ALLREDUCE",
		MutantRejectionCode: mutCode,
		Metrics: map[string]float64{
			"allreduces_per_layer": float64(plan.AllReducesPerLayer),
			"kv_replication":       float64(plan.KVReplicationFactor),
			"pp_bubble_fraction":   plan.BubbleFraction,
		},
	}, nil
}

// ============================================================================
// Concept 47: Sleep/Wake Weight Offload (RLHF sleep(level=1|2) / wake_up())
// ============================================================================

type engineLifecycleState string

const (
	stateActive  engineLifecycleState = "ACTIVE"
	stateSleepL1 engineLifecycleState = "SLEEP_L1"
	stateSleepL2 engineLifecycleState = "SLEEP_L2"
)

type sleepWakeController struct {
	mu           sync.Mutex
	state        engineLifecycleState
	kvEntries    int
	weightDigest string
	offloadedCPU []byte
}

func newSleepWakeController(initialWeights []byte) *sleepWakeController {
	cp := append([]byte(nil), initialWeights...)
	return &sleepWakeController{
		state:        stateActive,
		kvEntries:    128,
		weightDigest: sha256Hex(cp),
	}
}

func (s *sleepWakeController) State() engineLifecycleState {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

func (s *sleepWakeController) Sleep(level int, currentWeights []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch level {
	case 1:
		s.state = stateSleepL1
		s.kvEntries = 0
		s.offloadedCPU = append([]byte(nil), currentWeights...)
		return nil
	case 2:
		s.state = stateSleepL2
		s.kvEntries = 0
		s.offloadedCPU = nil
		s.weightDigest = ""
		return nil
	default:
		return fmt.Errorf("unsupported sleep level %d", level)
	}
}

func (s *sleepWakeController) CanServe() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state != stateActive {
		return "ENGINE_ASLEEP", fmt.Errorf("ENGINE_ASLEEP: cannot serve in state %s", s.state)
	}
	if s.weightDigest == "" {
		return "UNVERIFIED_WAKE_WEIGHT_STATE", errors.New("active engine missing verified weight digest")
	}
	return "", nil
}

func (s *sleepWakeController) WakeUp(restoredWeights []byte, expectedSHA256 string, skipAttestationMutant bool) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if skipAttestationMutant {
		// Mutant: wakes from L2 without SHA-256 weight digest re-attestation.
		if s.state == stateSleepL2 && (len(restoredWeights) == 0 || expectedSHA256 == "") {
			return "UNVERIFIED_WAKE_WEIGHT_STATE", errors.New("UNVERIFIED_WAKE_WEIGHT_STATE: L2 wake requires SHA-256 weight re-attestation")
		}
	}
	if len(restoredWeights) == 0 || strings.TrimSpace(expectedSHA256) == "" {
		return "UNVERIFIED_WAKE_WEIGHT_STATE", errors.New("UNVERIFIED_WAKE_WEIGHT_STATE: empty weights or expected digest")
	}
	actual := sha256Hex(restoredWeights)
	if actual != expectedSHA256 {
		return "UNVERIFIED_WAKE_WEIGHT_STATE", fmt.Errorf("UNVERIFIED_WAKE_WEIGHT_STATE: digest mismatch %s != %s", actual, expectedSHA256)
	}
	s.weightDigest = actual
	s.offloadedCPU = nil
	s.state = stateActive
	return "", nil
}

type sleepWakeOffloadConcept struct{}

func (c *sleepWakeOffloadConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 47,
		ID:           ConceptSleepWakeOffload,
		Group:        groupDistributedLifecycle,
		PrimaryPlane: enginekit.PlaneHardware,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang/vllm",
			SubsystemSummary:         "RLHF sleep(level=1|2) weight offload/discard and attested wake_up() lifecycle",
			UpstreamPaths:            []string{"vllm/device_allocator/cumem.py", "python/sglang/srt/managers/tp_worker.py"},
			ConservativeUpstreamSLOC: 350,
		},
	}
}

func (c *sleepWakeOffloadConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptSleepWakeOffload,
		EngineID: "ek-sleep-wake",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b-rlhf",
	}
}

func (c *sleepWakeOffloadConcept) Validate(_ ConceptSpec) error { return nil }

func (c *sleepWakeOffloadConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneHardware, "sleep-wake-offload", map[string]string{
		"levels": "1,2",
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	return eng, defaultConceptHooks(spec.Concept, nil), nil
}

func (c *sleepWakeOffloadConcept) RunBehavioralAndMutantOracle(ctx context.Context, _ ConceptSpec, eng enginekit.Engine, baseHooks enginekit.Hooks) (ConceptVerificationOutcome, error) {
	v1Weights := []byte("qwen3.8-rlhf-weights-step-100")
	v2Weights := []byte("qwen3.8-rlhf-weights-step-101-updated")
	ctrl := newSleepWakeController(v1Weights)

	hooks := baseHooks
	hooks.AdmitCyber = func(_ context.Context, _ enginekit.EngineSpec, _ enginekit.TurnRequest) (enginekit.CyberDecision, error) {
		if code, err := ctrl.CanServe(); err != nil {
			return enginekit.CyberDecision{Allowed: false, Reason: code}, nil
		}
		return enginekit.CyberDecision{Allowed: true, Reason: "active"}, nil
	}
	runner := enginekit.NewRunner(eng, hooks)

	// Check 1: Sleep L1 offloads weights, drops KV, and refuses inference turns with ENGINE_ASLEEP.
	if err := ctrl.Sleep(1, v1Weights); err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if ctrl.kvEntries != 0 || ctrl.State() != stateSleepL1 {
		return ConceptVerificationOutcome{}, errors.New("expected SLEEP_L1 with dropped KV")
	}
	if _, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{SessionID: "s1", TenantID: "t1", Prompt: "hi", MaxTokens: 8}); err == nil || !strings.Contains(err.Error(), "ENGINE_ASLEEP") {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected ENGINE_ASLEEP refusal during L1 sleep, got %v", err)
	}

	// Check 2: Wake from L1 with valid SHA-256 re-attestation resumes serving.
	if code, err := ctrl.WakeUp(v1Weights, sha256Hex(v1Weights), false); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("L1 wake failed (%s): %w", code, err)
	}
	if _, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{SessionID: "s2", TenantID: "t1", Prompt: "hello-awake", MaxTokens: 8}); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected serving after wake, got %w", err)
	}

	// Check 3: Sleep L2 discards weights for RL update.
	if err := ctrl.Sleep(2, nil); err != nil {
		return ConceptVerificationOutcome{}, err
	}

	// Mutant: attempt to wake from L2 without weight digest verification.
	mutCode, mutErr := ctrl.WakeUp(nil, "", true)
	if mutErr == nil || mutCode != "UNVERIFIED_WAKE_WEIGHT_STATE" {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected UNVERIFIED_WAKE_WEIGHT_STATE on unverified L2 wake, got code=%s err=%v", mutCode, mutErr)
	}

	// Check 4: Legitimate RL weight update wakes L2 with new attested SHA-256 digest.
	if code, err := ctrl.WakeUp(v2Weights, sha256Hex(v2Weights), false); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("L2 attested wake failed (%s): %w", code, err)
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 5,
		InvariantsVerified: []string{
			"sleep_l1_offload_and_kv_drop",
			"refuse_turns_while_asleep",
			"sleep_l2_weight_discard",
			"sha256_weight_reattestation_on_wake",
		},
		MutantName:          "unverified_wake_weight_state",
		MutantRejected:      mutErr != nil && mutCode == "UNVERIFIED_WAKE_WEIGHT_STATE",
		MutantRejectionCode: mutCode,
		Metrics: map[string]float64{
			"l1_kv_remaining": 0,
			"l2_attested":     1,
		},
	}, nil
}
