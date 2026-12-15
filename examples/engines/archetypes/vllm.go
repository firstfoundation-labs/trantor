package archetypes

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

// PagedBlockTable models PagedAttention virtual-to-physical KV block allocation.
type PagedBlockTable struct {
	mu          sync.Mutex
	blockSize   int
	totalBlocks int
	freeBlocks  []int
	allocations map[string][]int
	allocOrder  []string
	preemptions uint64
	peakUsed    int
	totalAllocs uint64
}

func newPagedBlockTable(blockSize, totalBlocks int) *PagedBlockTable {
	free := make([]int, totalBlocks)
	for i := range free {
		free[i] = i
	}
	return &PagedBlockTable{
		blockSize:   blockSize,
		totalBlocks: totalBlocks,
		freeBlocks:  free,
		allocations: map[string][]int{},
	}
}

func (p *PagedBlockTable) blocksNeeded(tokens int) int {
	if tokens <= 0 {
		return 1
	}
	return (tokens + p.blockSize - 1) / p.blockSize
}

func (p *PagedBlockTable) Allocate(reqID string, tokens int) ([]int, float64, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	need := p.blocksNeeded(tokens)
	for len(p.freeBlocks) < need {
		if !p.preemptOldestLocked() {
			return nil, p.usageLocked(), fmt.Errorf("pagedattention: out of blocks (need %d, free %d)", need, len(p.freeBlocks))
		}
	}
	assigned := append([]int(nil), p.freeBlocks[:need]...)
	p.freeBlocks = p.freeBlocks[need:]
	p.allocations[reqID] = assigned
	p.allocOrder = append(p.allocOrder, reqID)
	p.totalAllocs += uint64(need)
	if used := p.totalBlocks - len(p.freeBlocks); used > p.peakUsed {
		p.peakUsed = used
	}
	return assigned, p.usageLocked(), nil
}

func (p *PagedBlockTable) Free(reqID string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	blocks, ok := p.allocations[reqID]
	if !ok {
		return
	}
	p.freeBlocks = append(p.freeBlocks, blocks...)
	delete(p.allocations, reqID)
	for i, id := range p.allocOrder {
		if id == reqID {
			p.allocOrder = append(p.allocOrder[:i], p.allocOrder[i+1:]...)
			break
		}
	}
}

func (p *PagedBlockTable) PreemptOldest() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.preemptOldestLocked()
}

func (p *PagedBlockTable) preemptOldestLocked() bool {
	if len(p.allocOrder) == 0 {
		return false
	}
	victim := p.allocOrder[0]
	p.allocOrder = p.allocOrder[1:]
	blocks := p.allocations[victim]
	delete(p.allocations, victim)
	p.freeBlocks = append(p.freeBlocks, blocks...)
	p.preemptions++
	return true
}

func (p *PagedBlockTable) usageLocked() float64 {
	if p.totalBlocks <= 0 {
		return 0
	}
	used := p.totalBlocks - len(p.freeBlocks)
	return float64(used) / float64(p.totalBlocks)
}

func (p *PagedBlockTable) Stats() (usage float64, peakUsage float64, preemptions uint64, totalAllocs uint64, activeSeqs int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.totalBlocks > 0 {
		peakUsage = float64(p.peakUsed) / float64(p.totalBlocks)
	}
	return p.usageLocked(), peakUsage, p.preemptions, p.totalAllocs, len(p.allocations)
}

// TokenBudgetScheduler enforces continuous-batching token and sequence limits.
type TokenBudgetScheduler struct {
	mu                  sync.Mutex
	maxNumBatchedTokens int
	maxNumSeqs          int
	runningSeqs         int
	waitingSeqs         int
	admittedTokens      int
	rejected            uint64
}

func newTokenBudgetScheduler(maxTokens, maxSeqs int) *TokenBudgetScheduler {
	return &TokenBudgetScheduler{
		maxNumBatchedTokens: maxTokens,
		maxNumSeqs:          maxSeqs,
	}
}

func (s *TokenBudgetScheduler) TryAdmit(promptTokens, maxNewTokens int) (bool, string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cost := promptTokens + maxNewTokens
	if s.runningSeqs >= s.maxNumSeqs {
		s.waitingSeqs++
		s.rejected++
		return false, "max_num_seqs exceeded"
	}
	if s.admittedTokens+cost > s.maxNumBatchedTokens {
		s.waitingSeqs++
		s.rejected++
		return false, "max_num_batched_tokens exceeded"
	}
	s.runningSeqs++
	s.admittedTokens += cost
	return true, fmt.Sprintf("continuous-batch:%d/%d", s.admittedTokens, s.maxNumBatchedTokens)
}

func (s *TokenBudgetScheduler) Release(promptTokens, maxNewTokens int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.runningSeqs > 0 {
		s.runningSeqs--
	}
	s.admittedTokens -= promptTokens + maxNewTokens
	if s.admittedTokens < 0 {
		s.admittedTokens = 0
	}
}

func (s *TokenBudgetScheduler) Stats() (running, waiting int, rejected uint64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.runningSeqs, s.waitingSeqs, s.rejected
}

// VLLMState exposes PagedBlockTable and TokenBudgetScheduler metrics.
type VLLMState struct {
	Blocks    *PagedBlockTable
	Scheduler *TokenBudgetScheduler

	mu         sync.Mutex
	successes  uint64
	lastUsage  float64
	seqCounter uint64
}

func vllmInfo() ArchetypeInfo {
	return ArchetypeInfo{
		ID:         ArchetypeVLLM,
		InspiredBy: "vLLM",
		Summary:    "PagedAttention block table, continuous-batching token-budget scheduler, Prometheus /metrics, and locked tenant isolation.",
		NativeRoutes: []string{
			"GET /health",
			"GET /version",
			"POST /v1/completions",
			"GET /metrics",
		},
		LockedFloors: []string{"tenant_isolation", "signed_receipts"},
		DistinctiveMechanisms: []string{
			"PagedBlockTable allocation and LRU/FIFO preemption",
			"TokenBudgetScheduler with HTTP 429 backpressure",
			"Prometheus vllm:* metrics exposition",
			"Trantor fail_closed tenant isolation + live hot-reload",
		},
		EvidenceClass: EvidenceSWVerified,
	}
}

func buildVLLM() (*Instance, error) {
	state := &VLLMState{
		Blocks:    newPagedBlockTable(16, 256),
		Scheduler: newTokenBudgetScheduler(4096, 32),
	}

	eng, err := enginekit.New(ArchetypeVLLM, "0.1.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: "cuda",
			Device:  "multi-tenant-serving-archetype",
			VRAMGB:  80,
			Count:   1,
		}).
		WithModel(enginekit.ModelTarget{
			ID:            "qwen3.8-8b",
			Family:        "qwen3.8",
			Format:        "safetensors",
			Quantization:  "fp8",
			ContextWindow: 32768,
		}).
		WithUseCase(enginekit.UseCaseProfile{
			Audience:        "platform-serving",
			UseCase:         "vllm-compatible-continuous-batching",
			Workload:        "multi-tenant-throughput",
			LatencySLOMs:    40,
			PrivacyBoundary: "tenant-isolated",
		}).
		WithComponent(enginekit.Component{
			ID:         "paged-block-table",
			Plane:      enginekit.PlaneKVMMU,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "firstfoundation.si/trantor", Version: "v0.1.0"},
		}).
		WithComponent(enginekit.Component{
			ID:         "token-budget-scheduler",
			Plane:      enginekit.PlaneScheduler,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "firstfoundation.si/trantor", Version: "v0.1.0"},
		}).
		WithCybernetics(enginekit.CyberneticsPolicy{
			Enabled:   true,
			Mode:      "bounded-pid",
			Objective: "throughput-with-p99-slo",
			Guardrails: enginekit.ControlGuardrails{
				Enabled:              true,
				MinBatchSize:         1,
				MaxBatchSize:         64,
				MinDraftDepth:        0,
				MaxDraftDepth:        4,
				MinConcurrency:       1,
				MaxConcurrency:       64,
				AllowedKVTIers:       []string{"fp8", "fp16"},
				CooldownSteps:        2,
				HysteresisPct:        5.0,
				RollbackOnRegression: true,
			},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:         enginekit.CyberFailClosed,
			LockedFloors:    []string{"tenant_isolation", "signed_receipts"},
			TenantIsolation: true,
			SignedReceipts:  true,
		}).
		WithEvalGates(
			enginekit.ParityGate{MinGreedyParity: 1.0},
			enginekit.ConcurrencyContextGate{MinContextWindow: 32768, MinConcurrency: 16},
		).
		Build()
	if err != nil {
		return nil, err
	}

	hooks := enginekit.Hooks{
		AdmitCyber: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest) (enginekit.CyberDecision, error) {
			if strings.TrimSpace(req.TenantID) == "" {
				return enginekit.CyberDecision{Allowed: false, Reason: "tenant_id required under tenant_isolation floor"}, nil
			}
			return enginekit.CyberDecision{Allowed: true, Reason: "tenant-admitted:" + req.TenantID}, nil
		},
		Schedule: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ControlState) (enginekit.ScheduleDecision, error) {
			pTok := estimateTokens(req.Prompt)
			maxTok := req.MaxTokens
			if maxTok <= 0 {
				maxTok = 16
			}
			ok, reason := state.Scheduler.TryAdmit(pTok, maxTok)
			if !ok {
				return enginekit.ScheduleDecision{Admitted: false, BatchSize: 0, Reason: reason}, nil
			}
			return enginekit.ScheduleDecision{Admitted: true, BatchSize: 1, Reason: reason}, nil
		},
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			pTok := estimateTokens(req.Prompt)
			maxTok := req.MaxTokens
			if maxTok <= 0 {
				maxTok = 16
			}
			defer state.Scheduler.Release(pTok, maxTok)

			state.mu.Lock()
			state.seqCounter++
			reqID := fmt.Sprintf("seq-%d", state.seqCounter)
			state.mu.Unlock()

			_, usage, err := state.Blocks.Allocate(reqID, pTok+maxTok)
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			defer state.Blocks.Free(reqID)

			state.mu.Lock()
			state.lastUsage = usage
			state.successes++
			state.mu.Unlock()

			text := deterministicReply("vllm-lite", req.Prompt, maxTok)
			return enginekit.DecodeResult{
				Tokens:       estimateTokens(text),
				PromptTokens: pTok,
				Text:         text,
				TauMsPerTok:  4.2,
				TTFTMs:       14.0,
				KVPressure:   usage,
			}, nil
		},
	}

	runner := enginekit.NewRunner(eng, hooks)
	mux := baseMux(runner, ArchetypeVLLM)

	mux.HandleFunc("/health", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		w.WriteHeader(http.StatusOK)
	})

	mux.HandleFunc("/version", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"version": "0.1.0-trantor-vllm-lite"})
	})

	mux.HandleFunc("/v1/completions", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Model     string `json:"model"`
			Prompt    string `json:"prompt"`
			MaxTokens int    `json:"max_tokens,omitempty"`
			User      string `json:"user,omitempty"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		tenant := strings.TrimSpace(req.Header.Get("X-Tenant-ID"))
		if tenant == "" {
			tenant = strings.TrimSpace(body.User)
		}
		maxTok := body.MaxTokens
		if maxTok <= 0 {
			maxTok = 16
		}
		receipt, err := runner.ExecuteTurn(req.Context(), enginekit.TurnRequest{
			SessionID: "vllm-completions",
			TenantID:  tenant,
			Prompt:    body.Prompt,
			MaxTokens: maxTok,
		})
		if err != nil {
			var kerr *enginekit.Error
			if errors.As(err, &kerr) && kerr.Code == enginekit.CodePolicyViolation {
				writeJSON(w, http.StatusForbidden, map[string]any{"error": err.Error()})
				return
			}
			if errors.As(err, &kerr) && kerr.Code == enginekit.CodeConflict {
				writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": err.Error()})
				return
			}
			writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": err.Error()})
			return
		}
		modelName := body.Model
		if modelName == "" {
			modelName = eng.Spec().Model.ID
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeVLLM)
		w.Header().Set("X-Trantor-Receipt-Digest", receipt.ReceiptDigest)
		writeJSON(w, http.StatusOK, map[string]any{
			"id":      fmt.Sprintf("cmpl-%d", time.Now().UnixNano()),
			"object":  "text_completion",
			"created": time.Now().Unix(),
			"model":   modelName,
			"choices": []map[string]any{
				{
					"index":         0,
					"text":          receipt.Decode.Text,
					"finish_reason": "stop",
				},
			},
			"usage": map[string]int{
				"prompt_tokens":     receipt.Decode.PromptTokens,
				"completion_tokens": receipt.Decode.Tokens,
				"total_tokens":      receipt.Decode.PromptTokens + receipt.Decode.Tokens,
			},
			"trantor_receipt_digest": receipt.ReceiptDigest,
		})
	})

	mux.HandleFunc("/metrics", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		_, peakUsage, preemptions, totalAllocs, _ := state.Blocks.Stats()
		running, waiting, _ := state.Scheduler.Stats()
		state.mu.Lock()
		successes := state.successes
		usage := state.lastUsage
		state.mu.Unlock()
		if usage == 0 && peakUsage > 0 {
			usage = peakUsage
		}

		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		fmt.Fprintf(w, "# HELP vllm:num_requests_running Number of requests currently running.\n")
		fmt.Fprintf(w, "# TYPE vllm:num_requests_running gauge\n")
		fmt.Fprintf(w, "vllm:num_requests_running %d\n", running)
		fmt.Fprintf(w, "# HELP vllm:num_requests_waiting Number of requests waiting in queue.\n")
		fmt.Fprintf(w, "# TYPE vllm:num_requests_waiting gauge\n")
		fmt.Fprintf(w, "vllm:num_requests_waiting %d\n", waiting)
		fmt.Fprintf(w, "# HELP vllm:gpu_cache_usage_perc KV-cache block utilization ratio.\n")
		fmt.Fprintf(w, "# TYPE vllm:gpu_cache_usage_perc gauge\n")
		fmt.Fprintf(w, "vllm:gpu_cache_usage_perc %.6f\n", usage)
		fmt.Fprintf(w, "# HELP vllm:num_preemptions_total Total KV block preemptions.\n")
		fmt.Fprintf(w, "# TYPE vllm:num_preemptions_total counter\n")
		fmt.Fprintf(w, "vllm:num_preemptions_total %d\n", preemptions)
		fmt.Fprintf(w, "# HELP vllm:kv_blocks_allocated_total Total KV blocks allocated.\n")
		fmt.Fprintf(w, "# TYPE vllm:kv_blocks_allocated_total counter\n")
		fmt.Fprintf(w, "vllm:kv_blocks_allocated_total %d\n", totalAllocs)
		fmt.Fprintf(w, "# HELP vllm:request_success_total Total completed requests.\n")
		fmt.Fprintf(w, "# TYPE vllm:request_success_total counter\n")
		fmt.Fprintf(w, "vllm:request_success_total %d\n", successes)
	})

	return &Instance{
		Info:    vllmInfo(),
		Engine:  eng,
		Runner:  runner,
		Handler: mux,
		VLLM:    state,
	}, nil
}
