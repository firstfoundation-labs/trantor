package archetypes

import (
	"context"
	"fmt"
	"hash/fnv"
	"net/http"
	"os"
	"strings"
	"sync"

	"firstfoundation.si/trantor/pkg/enginekit"
	"firstfoundation.si/trantor/pkg/enginekit/runtime"
)

type LlamaSlot struct {
	ID               int      `json:"id"`
	IsProcessing     bool     `json:"is_processing"`
	NCtx             int      `json:"n_ctx"`
	NPast            int      `json:"n_past"`
	TokensDecoded    int      `json:"tokens_decoded"`
	SpeculativeDraft int      `json:"speculative_draft_depth"`
	prefixTokens     []string `json:"-"`
}

// SlotPool manages a fixed pool of llama-server style slots with longest-prefix affinity.
type SlotPool struct {
	mu    sync.Mutex
	slots []*LlamaSlot
}

func newSlotPool(totalSlots, nCtx int) *SlotPool {
	slots := make([]*LlamaSlot, totalSlots)
	for i := range slots {
		slots[i] = &LlamaSlot{
			ID:               i,
			NCtx:             nCtx,
			SpeculativeDraft: 4,
		}
	}
	return &SlotPool{slots: slots}
}

func commonPrefixLen(a, b []string) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

func (p *SlotPool) Acquire(promptTokens []string, preferredSlot int) (slotID int, cached int, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if preferredSlot >= 0 && preferredSlot < len(p.slots) && !p.slots[preferredSlot].IsProcessing {
		s := p.slots[preferredSlot]
		s.IsProcessing = true
		cached = commonPrefixLen(s.prefixTokens, promptTokens)
		s.NPast = cached
		return s.ID, cached, true
	}
	bestIdx := -1
	bestMatch := -1
	for i, s := range p.slots {
		if s.IsProcessing {
			continue
		}
		m := commonPrefixLen(s.prefixTokens, promptTokens)
		if m > bestMatch {
			bestMatch = m
			bestIdx = i
		}
	}
	if bestIdx < 0 {
		return -1, 0, false
	}
	s := p.slots[bestIdx]
	s.IsProcessing = true
	s.NPast = bestMatch
	return s.ID, bestMatch, true
}

func (p *SlotPool) Release(slotID int, promptTokens []string, decoded int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if slotID < 0 || slotID >= len(p.slots) {
		return
	}
	s := p.slots[slotID]
	s.IsProcessing = false
	s.NPast = len(promptTokens)
	s.TokensDecoded += decoded
	s.prefixTokens = append([]string(nil), promptTokens...)
}

func (p *SlotPool) Snapshot() []LlamaSlot {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]LlamaSlot, len(p.slots))
	for i, s := range p.slots {
		cp := *s
		cp.prefixTokens = nil
		out[i] = cp
	}
	return out
}

func (p *SlotPool) Counts() (idle, processing int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, s := range p.slots {
		if s.IsProcessing {
			processing++
		} else {
			idle++
		}
	}
	return idle, processing
}

type LlamaCppState struct {
	Slots       *SlotPool
	RuntimeMode string
	mu          sync.Mutex
	idToWord    map[int]string
	wordToID    map[string]int
}

func (s *LlamaCppState) Tokenize(content string) []int {
	words := tokenizeWords(content)
	if len(words) == 0 {
		return []int{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	ids := make([]int, 0, len(words))
	for _, wd := range words {
		id, ok := s.wordToID[wd]
		if !ok {
			h := fnv.New32a()
			_, _ = h.Write([]byte(wd))
			id = int(h.Sum32() % 65536)
			if id == 0 {
				id = 1
			}
			s.wordToID[wd] = id
			s.idToWord[id] = wd
		}
		ids = append(ids, id)
	}
	return ids
}

func (s *LlamaCppState) Detokenize(ids []int) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	parts := make([]string, 0, len(ids))
	for _, id := range ids {
		if wd, ok := s.idToWord[id]; ok {
			parts = append(parts, wd)
		} else {
			parts = append(parts, fmt.Sprintf("<tok:%d>", id))
		}
	}
	return strings.Join(parts, " ")
}

func llamacppInfo() ArchetypeInfo {
	return ArchetypeInfo{
		ID:         ArchetypeLlamaCpp,
		InspiredBy: "llama.cpp (llama-server)",
		Summary:    "Fixed slot pool with prefix affinity, /completion with n_probs, /props, /slots, /tokenize, /detokenize, and optional real GGUF binding.",
		NativeRoutes: []string{
			"GET /health",
			"GET /props",
			"GET /slots",
			"POST /tokenize",
			"POST /detokenize",
			"POST /completion",
		},
		LockedFloors: []string{"zero_egress"},
		DistinctiveMechanisms: []string{
			"SlotPool longest-prefix affinity reuse",
			"llama-server /completion with completion_probabilities",
			"Optional pkg/enginekit/runtime GGUF binding via TRANTOR_GGUF_PATH",
			"Trantor locked zero_egress + live hot-reload",
		},
		EvidenceClass: EvidenceSWVerified,
	}
}

func buildLlamaCpp(ctx context.Context, opts Options) (*Instance, error) {
	const totalSlots = 4
	const nCtx = 32768

	ggufPath := strings.TrimSpace(opts.GGUFPath)
	if ggufPath == "" {
		ggufPath = strings.TrimSpace(os.Getenv("TRANTOR_GGUF_PATH"))
	}
	if ggufPath == "" {
		ggufPath = strings.TrimSpace(os.Getenv("TRANTOR_GGUF_PATH"))
	}

	var (
		rt          *runtime.Runtime
		rtDecodeFn  func(context.Context, enginekit.EngineSpec, enginekit.TurnRequest, enginekit.ScheduleDecision, enginekit.ControlState) (enginekit.DecodeResult, error)
		runtimeMode = "offline-synthetic"
		closeFn     func() error
	)
	if ggufPath != "" {
		opened, err := runtime.Open(ctx, runtime.Config{
			Backend:       runtime.BackendAuto,
			GGUFPath:      ggufPath,
			ContextWindow: nCtx,
			MaxBatchSize:  totalSlots,
		})
		if err != nil {
			return nil, fmt.Errorf("llamacpp-lite: open gguf %q: %w", ggufPath, err)
		}
		rt = opened
		rtDecodeFn = rt.Hooks().DecodeStep
		closeFn = rt.Close
		runtimeMode = fmt.Sprintf("gguf-runtime:%s", rt.Backend())
	}

	state := &LlamaCppState{
		Slots:       newSlotPool(totalSlots, nCtx),
		RuntimeMode: runtimeMode,
		idToWord:    map[int]string{},
		wordToID:    map[string]int{},
	}

	eng, err := enginekit.New(ArchetypeLlamaCpp, "0.1.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: "cuda",
			Device:  "rtx-16gb-archetype",
			VRAMGB:  16,
			Count:   1,
		}).
		WithModel(enginekit.ModelTarget{
			ID:            "qwen3.8-8b-gguf",
			Family:        "qwen3.8",
			Format:        "gguf",
			Quantization:  "Q4_K_M",
			ContextWindow: nCtx,
		}).
		WithUseCase(enginekit.UseCaseProfile{
			Audience:        "local-inference",
			UseCase:         "llama-server-compatible-serving",
			Workload:        "slot-pooled-local",
			LatencySLOMs:    45,
			PrivacyBoundary: "zero-egress-local",
		}).
		WithComponent(enginekit.Component{
			ID:         "llama-slot-pool",
			Plane:      enginekit.PlaneScheduler,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "firstfoundation.si/trantor", Version: "v0.1.0"},
		}).
		WithCybernetics(enginekit.CyberneticsPolicy{
			Enabled:   true,
			Mode:      "bounded-pid",
			Objective: "latency-and-vram-cap",
			Guardrails: enginekit.ControlGuardrails{
				Enabled:              true,
				MinBatchSize:         1,
				MaxBatchSize:         16,
				MinDraftDepth:        0,
				MaxDraftDepth:        6,
				MinConcurrency:       1,
				MaxConcurrency:       totalSlots,
				AllowedKVTIers:       []string{"f16", "q8_0", "fp8"},
				CooldownSteps:        2,
				HysteresisPct:        5.0,
				RollbackOnRegression: true,
			},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:        enginekit.CyberDefaultOpen,
			LockedFloors:   []string{"zero_egress"},
			ZeroEgress:     true,
			SignedReceipts: true,
		}).
		WithEvalGates(
			enginekit.MemoryEnvelopeGate{MaxVRAMGB: 16.0},
		).
		Build()
	if err != nil {
		if closeFn != nil {
			_ = closeFn()
		}
		return nil, err
	}

	hooks := enginekit.Hooks{
		DecodeStep: func(dctx context.Context, spec enginekit.EngineSpec, req enginekit.TurnRequest, sched enginekit.ScheduleDecision, cstate enginekit.ControlState) (enginekit.DecodeResult, error) {
			if rtDecodeFn != nil {
				return rtDecodeFn(dctx, spec, req, sched, cstate)
			}
			maxTok := req.MaxTokens
			if maxTok <= 0 {
				maxTok = 16
			}
			text := deterministicReply("llamacpp-lite", req.Prompt, maxTok)
			return enginekit.DecodeResult{
				Tokens:       estimateTokens(text),
				PromptTokens: estimateTokens(req.Prompt),
				Text:         text,
				TauMsPerTok:  7.8,
				TTFTMs:       16.0,
				KVPressure:   0.22,
			}, nil
		},
	}

	runner := enginekit.NewRunner(eng, hooks)
	mux := baseMux(runner, ArchetypeLlamaCpp)

	mux.HandleFunc("/health", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		idle, proc := state.Slots.Counts()
		writeJSON(w, http.StatusOK, map[string]any{
			"status":           "ok",
			"slots_idle":       idle,
			"slots_processing": proc,
		})
	})

	mux.HandleFunc("/props", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeLlamaCpp)
		writeJSON(w, http.StatusOK, map[string]any{
			"total_slots":      totalSlots,
			"endpoint_metrics": true,
			"model_alias":      eng.Spec().Model.ID,
			"runtime_mode":     state.RuntimeMode,
			"default_generation_settings": map[string]any{
				"n_ctx": nCtx,
			},
		})
	})

	mux.HandleFunc("/slots", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeLlamaCpp)
		writeJSON(w, http.StatusOK, state.Slots.Snapshot())
	})

	mux.HandleFunc("/tokenize", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Content string `json:"content"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"tokens": state.Tokenize(body.Content)})
	})

	mux.HandleFunc("/detokenize", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Tokens []int `json:"tokens"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"content": state.Detokenize(body.Tokens)})
	})

	mux.HandleFunc("/completion", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Prompt      string `json:"prompt"`
			NPredict    int    `json:"n_predict,omitempty"`
			NProbs      int    `json:"n_probs,omitempty"`
			CachePrompt *bool  `json:"cache_prompt,omitempty"`
			IDSlot      *int   `json:"id_slot,omitempty"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		prefSlot := -1
		if body.IDSlot != nil {
			prefSlot = *body.IDSlot
		}
		pWords := tokenizeWords(body.Prompt)
		slotID, cached, ok := state.Slots.Acquire(pWords, prefSlot)
		if !ok {
			writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": "no idle slots"})
			return
		}
		maxTok := body.NPredict
		if maxTok <= 0 {
			maxTok = 16
		}
		receipt, err := runner.ExecuteTurn(req.Context(), enginekit.TurnRequest{
			SessionID: fmt.Sprintf("llama-slot-%d", slotID),
			TenantID:  "local",
			Prompt:    body.Prompt,
			MaxTokens: maxTok,
		})
		cachePrompt := body.CachePrompt == nil || *body.CachePrompt
		if cachePrompt {
			state.Slots.Release(slotID, pWords, receipt.Decode.Tokens)
		} else {
			state.Slots.Release(slotID, nil, receipt.Decode.Tokens)
		}
		if err != nil {
			writeJSON(w, http.StatusForbidden, map[string]any{"error": err.Error()})
			return
		}
		resp := map[string]any{
			"content":                receipt.Decode.Text,
			"tokens_predicted":       receipt.Decode.Tokens,
			"tokens_evaluated":       len(pWords),
			"tokens_cached":          cached,
			"slot_id":                slotID,
			"stopped_eos":            true,
			"trantor_receipt_digest": receipt.ReceiptDigest,
		}
		if body.NProbs > 0 {
			outWords := tokenizeWords(receipt.Decode.Text)
			probs := make([]map[string]any, 0, len(outWords))
			for _, wd := range outWords {
				top := make([]map[string]any, 0, body.NProbs)
				for k := 0; k < body.NProbs; k++ {
					prob := 0.72
					tokStr := wd
					if k == 1 {
						prob = 0.18
						tokStr = wd + "_alt1"
					} else if k >= 2 {
						prob = 0.10 / float64(body.NProbs-1)
						tokStr = fmt.Sprintf("%s_alt%d", wd, k)
					}
					top = append(top, map[string]any{"tok_str": tokStr, "prob": prob})
				}
				probs = append(probs, map[string]any{
					"content": wd,
					"probs":   top,
				})
			}
			resp["completion_probabilities"] = probs
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeLlamaCpp)
		w.Header().Set("X-Trantor-Receipt-Digest", receipt.ReceiptDigest)
		writeJSON(w, http.StatusOK, resp)
	})

	return &Instance{
		Info:     llamacppInfo(),
		Engine:   eng,
		Runner:   runner,
		Handler:  mux,
		Close:    closeFn,
		LlamaCpp: state,
	}, nil
}
