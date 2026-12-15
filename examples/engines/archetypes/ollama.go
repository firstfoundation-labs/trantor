package archetypes

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const defaultOllamaKeepAlive = 5 * time.Minute

type OllamaModel struct {
	Name              string    `json:"name"`
	Model             string    `json:"model"`
	ModifiedAt        string    `json:"modified_at"`
	Size              int64     `json:"size"`
	Digest            string    `json:"digest"`
	ParameterSize     string    `json:"parameter_size"`
	QuantizationLevel string    `json:"quantization_level"`
	Family            string    `json:"family"`
	SystemPrompt      string    `json:"system_prompt,omitempty"`
	Template          string    `json:"template,omitempty"`
	Loaded            bool      `json:"loaded"`
	ExpiresAt         time.Time `json:"expires_at,omitempty"`
}

type OllamaRegistry struct {
	mu     sync.Mutex
	models map[string]*OllamaModel
	nowFn  func() time.Time
}

func newOllamaRegistry(nowFn func() time.Time) *OllamaRegistry {
	if nowFn == nil {
		nowFn = time.Now
	}
	nowStr := nowFn().UTC().Format(time.RFC3339)
	return &OllamaRegistry{
		nowFn: nowFn,
		models: map[string]*OllamaModel{
			"qwen3.8:8b": {
				Name:              "qwen3.8:8b",
				Model:             "qwen3.8:8b",
				ModifiedAt:        nowStr,
				Size:              4920753328,
				Digest:            "sha256:01a2b3c4d5e6f708",
				ParameterSize:     "8B",
				QuantizationLevel: "Q4_K_M",
				Family:            "qwen3.8",
				SystemPrompt:      "You are a concise local assistant running on ollama-lite.",
				Template:          "{{ if .System }}<|system|>\n{{ .System }}\n{{ end }}<|user|>\n{{ .Prompt }}\n<|assistant|>\n",
			},
			"smollm2:135m": {
				Name:              "smollm2:135m",
				Model:             "smollm2:135m",
				ModifiedAt:        nowStr,
				Size:              145210880,
				Digest:            "sha256:88f7e6d5c4b3a201",
				ParameterSize:     "135M",
				QuantizationLevel: "Q8_0",
				Family:            "smollm2",
				SystemPrompt:      "You are a fast edge assistant running on ollama-lite.",
				Template:          "{{ .Prompt }}",
			},
		},
	}
}

func (r *OllamaRegistry) List() []OllamaModel {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]OllamaModel, 0, len(r.models))
	for _, m := range r.models {
		out = append(out, *m)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func (r *OllamaRegistry) Get(name string) (OllamaModel, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, ok := r.models[strings.TrimSpace(name)]
	if !ok {
		return OllamaModel{}, false
	}
	return *m, true
}

func (r *OllamaRegistry) TouchKeepAlive(name string, ttl time.Duration) (OllamaModel, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	key := strings.TrimSpace(name)
	if key == "" {
		key = "qwen3.8:8b"
	}
	m, ok := r.models[key]
	if !ok {
		return OllamaModel{}, false
	}
	now := r.nowFn().UTC()
	if ttl <= 0 {
		m.Loaded = false
		m.ExpiresAt = time.Time{}
	} else {
		m.Loaded = true
		m.ExpiresAt = now.Add(ttl)
	}
	return *m, true
}

func (r *OllamaRegistry) Resident() []OllamaModel {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.nowFn().UTC()
	var out []OllamaModel
	for _, m := range r.models {
		if m.Loaded && m.ExpiresAt.After(now) {
			out = append(out, *m)
		} else if m.Loaded && !m.ExpiresAt.After(now) {
			m.Loaded = false
			m.ExpiresAt = time.Time{}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func parseKeepAlive(raw string) time.Duration {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return defaultOllamaKeepAlive
	}
	if raw == "0" || raw == "0s" {
		return 0
	}
	if d, err := time.ParseDuration(raw); err == nil {
		return d
	}
	return defaultOllamaKeepAlive
}

func ollamaInfo() ArchetypeInfo {
	return ArchetypeInfo{
		ID:         ArchetypeOllama,
		InspiredBy: "Ollama",
		Summary:    "Local-first model registry with keep_alive residency tracking, Modelfile metadata, and NDJSON streaming.",
		NativeRoutes: []string{
			"GET /api/version",
			"GET /api/tags",
			"POST /api/show",
			"GET /api/ps",
			"POST /api/generate",
			"POST /api/chat",
		},
		LockedFloors: []string{"zero_egress"},
		DistinctiveMechanisms: []string{
			"OllamaRegistry keep_alive TTL residency",
			"Modelfile template and system metadata",
			"NDJSON streaming (/api/generate, /api/chat)",
			"Trantor live hot-reload + locked zero_egress",
		},
		EvidenceClass: EvidenceSWVerified,
	}
}

func buildOllama() (*Instance, error) {
	reg := newOllamaRegistry(time.Now)
	eng, err := enginekit.New(ArchetypeOllama, "0.1.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: "cpu-offline",
			Device:  "local-workstation-archetype",
			VRAMGB:  16,
			Count:   1,
		}).
		WithModel(enginekit.ModelTarget{
			ID:            "qwen3.8:8b",
			Family:        "qwen3.8",
			Format:        "gguf",
			Quantization:  "Q4_K_M",
			ContextWindow: 32768,
		}).
		WithUseCase(enginekit.UseCaseProfile{
			Audience:        "local-dev",
			UseCase:         "ollama-compatible-local-serving",
			Workload:        "interactive",
			LatencySLOMs:    50,
			PrivacyBoundary: "zero-egress-local",
		}).
		WithComponent(enginekit.Component{
			ID:         "ollama-registry",
			Plane:      enginekit.PlaneModel,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "firstfoundation.si/trantor", Version: "v0.1.0"},
		}).
		WithComponent(enginekit.Component{
			ID:         "ollama-ndjson-surface",
			Plane:      enginekit.PlaneSurface,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "firstfoundation.si/trantor", Version: "v0.1.0"},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:        enginekit.CyberDefaultOpen,
			LockedFloors:   []string{"zero_egress"},
			ZeroEgress:     true,
			SignedReceipts: true,
		}).
		Build()
	if err != nil {
		return nil, err
	}

	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			maxTok := req.MaxTokens
			if maxTok <= 0 {
				maxTok = 16
			}
			text := deterministicReply("ollama-lite", req.Prompt, maxTok)
			return enginekit.DecodeResult{
				Tokens:       estimateTokens(text),
				PromptTokens: estimateTokens(req.Prompt),
				Text:         text,
				TauMsPerTok:  8.5,
				TTFTMs:       18.0,
				KVPressure:   0.14,
			}, nil
		},
	}

	runner := enginekit.NewRunner(eng, hooks)
	mux := baseMux(runner, ArchetypeOllama)

	mux.HandleFunc("/api/version", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeOllama)
		writeJSON(w, http.StatusOK, map[string]string{"version": "0.1.0-trantor-ollama-lite"})
	})

	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeOllama)
		list := reg.List()
		models := make([]map[string]any, 0, len(list))
		for _, m := range list {
			models = append(models, map[string]any{
				"name":        m.Name,
				"model":       m.Model,
				"modified_at": m.ModifiedAt,
				"size":        m.Size,
				"digest":      m.Digest,
				"details": map[string]any{
					"family":             m.Family,
					"parameter_size":     m.ParameterSize,
					"quantization_level": m.QuantizationLevel,
				},
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{"models": models})
	})

	mux.HandleFunc("/api/show", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Name  string `json:"name"`
			Model string `json:"model"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		target := body.Name
		if target == "" {
			target = body.Model
		}
		m, ok := reg.Get(target)
		if !ok {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": fmt.Sprintf("model %q not found", target)})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeOllama)
		writeJSON(w, http.StatusOK, map[string]any{
			"modelfile": fmt.Sprintf("FROM %s\nSYSTEM %s\n", m.Name, m.SystemPrompt),
			"template":  m.Template,
			"details": map[string]any{
				"family":             m.Family,
				"parameter_size":     m.ParameterSize,
				"quantization_level": m.QuantizationLevel,
			},
		})
	})

	mux.HandleFunc("/api/ps", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeOllama)
		resident := reg.Resident()
		models := make([]map[string]any, 0, len(resident))
		for _, m := range resident {
			models = append(models, map[string]any{
				"name":       m.Name,
				"model":      m.Model,
				"size":       m.Size,
				"digest":     m.Digest,
				"expires_at": m.ExpiresAt.UTC().Format(time.RFC3339),
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{"models": models})
	})

	mux.HandleFunc("/api/generate", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Model     string `json:"model"`
			Prompt    string `json:"prompt"`
			Stream    *bool  `json:"stream,omitempty"`
			KeepAlive string `json:"keep_alive,omitempty"`
			Options   struct {
				NumPredict int `json:"num_predict,omitempty"`
			} `json:"options,omitempty"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		modelName := body.Model
		if modelName == "" {
			modelName = "qwen3.8:8b"
		}
		ttl := parseKeepAlive(body.KeepAlive)
		if _, ok := reg.TouchKeepAlive(modelName, ttl); !ok {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": fmt.Sprintf("model %q not found", modelName)})
			return
		}
		maxTok := body.Options.NumPredict
		if maxTok <= 0 {
			maxTok = 16
		}
		receipt, err := runner.ExecuteTurn(req.Context(), enginekit.TurnRequest{
			SessionID: "ollama-generate",
			TenantID:  "local",
			Prompt:    body.Prompt,
			MaxTokens: maxTok,
		})
		if err != nil {
			writeJSON(w, http.StatusForbidden, map[string]any{"error": err.Error()})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeOllama)
		w.Header().Set("X-Trantor-Receipt-Digest", receipt.ReceiptDigest)
		createdAt := time.Now().UTC().Format(time.RFC3339)
		stream := body.Stream == nil || *body.Stream
		if !stream {
			writeJSON(w, http.StatusOK, map[string]any{
				"model":              modelName,
				"created_at":         createdAt,
				"response":           receipt.Decode.Text,
				"done":               true,
				"prompt_eval_count":  receipt.Decode.PromptTokens,
				"eval_count":         receipt.Decode.Tokens,
				"trantor_generation": receipt.Generation,
			})
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		enc := json.NewEncoder(w)
		words := strings.Fields(receipt.Decode.Text)
		for i, wd := range words {
			chunk := wd
			if i < len(words)-1 {
				chunk += " "
			}
			_ = enc.Encode(map[string]any{
				"model":      modelName,
				"created_at": createdAt,
				"response":   chunk,
				"done":       false,
			})
		}
		_ = enc.Encode(map[string]any{
			"model":              modelName,
			"created_at":         createdAt,
			"response":           "",
			"done":               true,
			"prompt_eval_count":  receipt.Decode.PromptTokens,
			"eval_count":         receipt.Decode.Tokens,
			"trantor_generation": receipt.Generation,
		})
	})

	mux.HandleFunc("/api/chat", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		var body struct {
			Model    string `json:"model"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
			Stream    *bool  `json:"stream,omitempty"`
			KeepAlive string `json:"keep_alive,omitempty"`
		}
		if !decodeJSON(w, req, &body) {
			return
		}
		modelName := body.Model
		if modelName == "" {
			modelName = "qwen3.8:8b"
		}
		if _, ok := reg.TouchKeepAlive(modelName, parseKeepAlive(body.KeepAlive)); !ok {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": fmt.Sprintf("model %q not found", modelName)})
			return
		}
		prompt := extractChatPrompt(body.Messages)
		receipt, err := runner.ExecuteTurn(req.Context(), enginekit.TurnRequest{
			SessionID: "ollama-chat",
			TenantID:  "local",
			Prompt:    prompt,
			MaxTokens: 16,
		})
		if err != nil {
			writeJSON(w, http.StatusForbidden, map[string]any{"error": err.Error()})
			return
		}
		w.Header().Set("X-Trantor-Archetype", ArchetypeOllama)
		createdAt := time.Now().UTC().Format(time.RFC3339)
		stream := body.Stream == nil || *body.Stream
		if !stream {
			writeJSON(w, http.StatusOK, map[string]any{
				"model":      modelName,
				"created_at": createdAt,
				"message": map[string]string{
					"role":    "assistant",
					"content": receipt.Decode.Text,
				},
				"done":              true,
				"prompt_eval_count": receipt.Decode.PromptTokens,
				"eval_count":        receipt.Decode.Tokens,
			})
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		enc := json.NewEncoder(w)
		_ = enc.Encode(map[string]any{
			"model":      modelName,
			"created_at": createdAt,
			"message": map[string]string{
				"role":    "assistant",
				"content": receipt.Decode.Text,
			},
			"done": false,
		})
		_ = enc.Encode(map[string]any{
			"model":             modelName,
			"created_at":        createdAt,
			"message":           map[string]string{"role": "assistant", "content": ""},
			"done":              true,
			"prompt_eval_count": receipt.Decode.PromptTokens,
			"eval_count":        receipt.Decode.Tokens,
		})
	})

	return &Instance{
		Info:    ollamaInfo(),
		Engine:  eng,
		Runner:  runner,
		Handler: mux,
		Ollama:  reg,
	}, nil
}
