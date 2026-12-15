package archetypes

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

type SpecialistDrafter struct {
	Domain                 string `json:"domain"`
	DraftDepth             int    `json:"draft_depth"`
	MemoryMB               int    `json:"memory_mb"`
	Dispatches             uint64 `json:"dispatches"`
	AcceptedTokens         uint64 `json:"accepted_tokens"`
	ZeroDivergenceVerified bool   `json:"zero_divergence_verified"`
}

// DrafterPool models a hot pool of domain-specialist drafters paired with a lightweight proposer router.
type DrafterPool struct {
	mu       sync.Mutex
	drafters map[string]*SpecialistDrafter
	order    []string
}

func newDrafterPool() *DrafterPool {
	order := []string{"code", "prose", "json_tool", "math"}
	drafters := map[string]*SpecialistDrafter{
		"code":      {Domain: "code", DraftDepth: 6, MemoryMB: 381, ZeroDivergenceVerified: true},
		"prose":     {Domain: "prose", DraftDepth: 4, MemoryMB: 381, ZeroDivergenceVerified: true},
		"json_tool": {Domain: "json_tool", DraftDepth: 7, MemoryMB: 381, ZeroDivergenceVerified: true},
		"math":      {Domain: "math", DraftDepth: 5, MemoryMB: 381, ZeroDivergenceVerified: true},
	}
	return &DrafterPool{drafters: drafters, order: order}
}

// Route selects the specialist drafter using deterministic lexical features.
func (p *DrafterPool) Route(prompt string, predictedTokens int) SpecialistDrafter {
	domain := classifyDomain(prompt)
	p.mu.Lock()
	defer p.mu.Unlock()
	d := p.drafters[domain]
	d.Dispatches++
	if predictedTokens > 0 {
		d.AcceptedTokens += uint64(predictedTokens)
	}
	return *d
}

func (p *DrafterPool) Snapshot() []SpecialistDrafter {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]SpecialistDrafter, 0, len(p.order))
	for _, k := range p.order {
		out = append(out, *p.drafters[k])
	}
	return out
}

func classifyDomain(prompt string) string {
	low := strings.ToLower(prompt)
	codeScore := 0
	for _, kw := range []string{"```", "func ", "def ", "class ", "struct ", "#include", "return ", "package ", "import "} {
		if strings.Contains(low, kw) {
			codeScore += 2
		}
	}
	if strings.Contains(prompt, "=>") || strings.Contains(prompt, "::") {
		codeScore++
	}

	jsonScore := 0
	for _, kw := range []string{"json_schema", "tool_call", "parameters", "properties", `"type":`} {
		if strings.Contains(low, kw) {
			jsonScore += 2
		}
	}
	if strings.Contains(prompt, "{") && strings.Contains(prompt, "}") && strings.Contains(prompt, `"`) {
		jsonScore += 2
	}

	mathScore := 0
	for _, kw := range []string{"theorem", "proof", "equation", "integral", "matrix", "eigenvalue", "derive", "∑", "∫"} {
		if strings.Contains(low, kw) {
			mathScore += 2
		}
	}

	switch {
	case jsonScore >= codeScore && jsonScore >= mathScore && jsonScore >= 2:
		return "json_tool"
	case codeScore >= mathScore && codeScore >= 2:
		return "code"
	case mathScore >= 2:
		return "math"
	default:
		return "prose"
	}
}

type PrefixStateEntry struct {
	StateID      string `json:"state_id"`
	PrefixDigest string `json:"prefix_digest"`
	TokensCached int    `json:"tokens_cached"`
	SavedAt      string `json:"saved_at"`
}

// PrefixStateStore persists and restores named warm prefix checkpoints.
type PrefixStateStore struct {
	mu      sync.Mutex
	entries map[string]PrefixStateEntry
}

func newPrefixStateStore() *PrefixStateStore {
	return &PrefixStateStore{entries: map[string]PrefixStateEntry{}}
}

func (s *PrefixStateStore) Save(stateID, prefix string) PrefixStateEntry {
	sum := sha256.Sum256([]byte(prefix))
	entry := PrefixStateEntry{
		StateID:      strings.TrimSpace(stateID),
		PrefixDigest: "sha256:" + hex.EncodeToString(sum[:]),
		TokensCached: estimateTokens(prefix),
		SavedAt:      time.Now().UTC().Format(time.RFC3339),
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.entries[entry.StateID] = entry
	return entry
}

func (s *PrefixStateStore) Restore(stateID string) (PrefixStateEntry, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entry, ok := s.entries[strings.TrimSpace(stateID)]
	return entry, ok
}

type AldriseState struct {
	Drafters *DrafterPool
	States   *PrefixStateStore
}

func aldriseInfo() ArchetypeInfo {
	return ArchetypeInfo{
		ID:         ArchetypeAldrise,
		InspiredBy: "ALDRISE Engine V8.0 (Apache-2.0 architectural archetype)",
		Summary:    "Single-node bespoke 1-model/1-hardware archetype with Anthropic /v1/messages (JSON+SSE), 4-domain specialist drafter pool, warm prefix state save/restore, and exact speculative parity gate.",
		NativeRoutes: []string{
			"POST /v1/messages",
			"GET /v1/drafters",
			"POST /v1/state/save",
			"POST /v1/state/restore",
		},
		LockedFloors: []string{"zero_egress", "signed_receipts"},
		DistinctiveMechanisms: []string{
			"Anthropic /v1/messages API with SSE streaming",
			"DrafterPool (code/prose/json_tool/math) + feature proposer router",
			"PrefixStateStore warm checkpoint save/restore",
			"ParityGate{MinGreedyParity: 1.0} + Trantor live hot-reload",
		},
		EvidenceClass: EvidenceSWVerified,
	}
}

func buildAldrise() (*Instance, error) {
	state := &AldriseState{
		Drafters: newDrafterPool(),
		States:   newPrefixStateStore(),
	}

	eng, err := enginekit.New(ArchetypeAldrise, "0.1.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: "cuda",
			Device:  "single-node-blackwell-archetype",
			VRAMGB:  128,
			Count:   1,
		}).
		WithModel(enginekit.ModelTarget{
			ID:            "qwen4-35b-a3b-archetype",
			Family:        "qwen4-moe",
			Format:        "gguf",
			Quantization:  "nvfp4-archetype",
			ContextWindow: 1048576,
		}).
		WithUseCase(enginekit.UseCaseProfile{
			Audience:        "single-node-specialist",
			UseCase:         "bespoke-model-hardware-engine-archetype",
			Workload:        "long-context-coding-and-agents",
			LatencySLOMs:    40,
			PrivacyBoundary: "zero-egress-local",
		}).
		WithComponent(enginekit.Component{
			ID:         "domain-specialist-drafters",
			Plane:      enginekit.PlaneDecoding,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "firstfoundation.si/trantor", Version: "v0.1.0"},
		}).
		WithComponent(enginekit.Component{
			ID:         "warm-prefix-state-store",
			Plane:      enginekit.PlaneKVMMU,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "firstfoundation.si/trantor", Version: "v0.1.0"},
		}).
		WithCybernetics(enginekit.CyberneticsPolicy{
			Enabled:   true,
			Mode:      "bounded-proposer-depth",
			Objective: "exact-speculative-throughput",
			Guardrails: enginekit.ControlGuardrails{
				Enabled:              true,
				MinBatchSize:         1,
				MaxBatchSize:         8,
				MinDraftDepth:        1,
				MaxDraftDepth:        8,
				MinConcurrency:       1,
				MaxConcurrency:       64,
				AllowedKVTIers:       []string{"nvfp4", "fp8"},
				CooldownSteps:        2,
				HysteresisPct:        5.0,
				RollbackOnRegression: true,
			},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:        enginekit.CyberDefaultOpen,
			LockedFloors:   []string{"zero_egress", "signed_receipts"},
			ZeroEgress:     true,
			SignedReceipts: true,
		}).
		WithEvalGates(
			enginekit.ParityGate{MinGreedyParity: 1.0},
		).
		Build()
	if err != nil {
		return nil, err
	}

	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			maxTok := req.MaxTokens
			if maxTok <= 0 {
				maxTok = 32
			}
			text := deterministicReply("aldrise-lite", req.Prompt, maxTok)
			tokCount := estimateTokens(text)
			drafter := state.Drafters.Route(req.Prompt, tokCount)
			return enginekit.DecodeResult{
				Tokens:       tokCount,
				PromptTokens: estimateTokens(req.Prompt),
				Text:         fmt.Sprintf("[specialist=%s depth=%d] %s", drafter.Domain, drafter.DraftDepth, text),
				TauMsPerTok:  3.1,
				TTFTMs:       12.0,
				KVPressure:   0.08,
			}, nil
		},
	}

	runner := enginekit.NewRunner(eng, hooks)
	mux := baseMux(runner, ArchetypeAldrise)

	mux.HandleFunc("/v1/drafters", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeAldrise)
		writeJSON(w, http.StatusOK, map[string]any{
			"engine":         ArchetypeAldrise,
			"evidence_class": EvidenceSWVerified,
			"drafters":       state.Drafters.Snapshot(),
		})
	})

	mux.HandleFunc("/v1/state/save", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			StateID string `json:"state_id"`
			Prefix  string `json:"prefix"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		if strings.TrimSpace(body.StateID) == "" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "state_id is required"})
			return
		}
		entry := state.States.Save(body.StateID, body.Prefix)
		w.Header().Set("X-Trantor-Archetype", ArchetypeAldrise)
		writeJSON(w, http.StatusOK, entry)
	})

	mux.HandleFunc("/v1/state/restore", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			StateID string `json:"state_id"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		entry, ok := state.States.Restore(body.StateID)
		if !ok {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": fmt.Sprintf("state_id %q not found", body.StateID)})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeAldrise)
		writeJSON(w, http.StatusOK, map[string]any{
			"state_id":        entry.StateID,
			"prefix_digest":   entry.PrefixDigest,
			"tokens_cached":   entry.TokensCached,
			"restored":        true,
			"warm_ttft_ready": true,
		})
	})

	mux.HandleFunc("/v1/messages", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Model     string `json:"model"`
			MaxTokens int    `json:"max_tokens"`
			System    string `json:"system,omitempty"`
			Stream    bool   `json:"stream,omitempty"`
			Messages  []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		prompt := extractChatPrompt(body.Messages)
		if strings.TrimSpace(body.System) != "" {
			prompt = body.System + "\n" + prompt
		}
		maxTok := body.MaxTokens
		if maxTok <= 0 {
			maxTok = 32
		}
		domain := classifyDomain(prompt)
		receipt, err := runner.ExecuteTurn(req.Context(), enginekit.TurnRequest{
			SessionID: "aldrise-messages",
			TenantID:  "local",
			Prompt:    prompt,
			MaxTokens: maxTok,
		})
		if err != nil {
			writeJSON(w, http.StatusForbidden, map[string]any{"error": err.Error()})
			return
		}
		modelName := body.Model
		if modelName == "" {
			modelName = eng.Spec().Model.ID
		}
		msgID := fmt.Sprintf("msg_%d", time.Now().UnixNano())
		w.Header().Set("X-Trantor-Archetype", ArchetypeAldrise)
		w.Header().Set("X-Trantor-Receipt-Digest", receipt.ReceiptDigest)

		var draftDepth int
		for _, d := range state.Drafters.Snapshot() {
			if d.Domain == domain {
				draftDepth = d.DraftDepth
				break
			}
		}

		if !body.Stream {
			writeJSON(w, http.StatusOK, map[string]any{
				"id":          msgID,
				"type":        "message",
				"role":        "assistant",
				"model":       modelName,
				"stop_reason": "end_turn",
				"content": []map[string]string{
					{"type": "text", "text": receipt.Decode.Text},
				},
				"usage": map[string]int{
					"input_tokens":  receipt.Decode.PromptTokens,
					"output_tokens": receipt.Decode.Tokens,
				},
				"trantor_specialist": map[string]any{
					"drafter":      domain,
					"draft_depth":  draftDepth,
					"exact_verify": true,
				},
				"trantor_receipt_digest": receipt.ReceiptDigest,
			})
			return
		}

		flusher, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		emit := func(event string, payload any) {
			raw, _ := json.Marshal(payload)
			fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, raw)
			if flusher != nil {
				flusher.Flush()
			}
		}
		emit("message_start", map[string]any{
			"type": "message_start",
			"message": map[string]any{
				"id":    msgID,
				"type":  "message",
				"role":  "assistant",
				"model": modelName,
				"usage": map[string]int{"input_tokens": receipt.Decode.PromptTokens, "output_tokens": 0},
			},
		})
		emit("content_block_start", map[string]any{
			"type":          "content_block_start",
			"index":         0,
			"content_block": map[string]string{"type": "text", "text": ""},
		})
		emit("content_block_delta", map[string]any{
			"type":  "content_block_delta",
			"index": 0,
			"delta": map[string]string{"type": "text_delta", "text": receipt.Decode.Text},
		})
		emit("content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
		emit("message_delta", map[string]any{
			"type":  "message_delta",
			"delta": map[string]string{"stop_reason": "end_turn"},
			"usage": map[string]int{"output_tokens": receipt.Decode.Tokens},
		})
		emit("message_stop", map[string]any{"type": "message_stop"})
	})

	return &Instance{
		Info:    aldriseInfo(),
		Engine:  eng,
		Runner:  runner,
		Handler: mux,
		Aldrise: state,
	}, nil
}
