package archetypes

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"strings"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const (
	ArchetypeOllama   = "ollama-lite"
	ArchetypeVLLM     = "vllm-lite"
	ArchetypeSGLang   = "sglang-lite"
	ArchetypeLlamaCpp = "llamacpp-lite"
	ArchetypeAldrise  = "aldrise-lite"

	EvidenceSWVerified = "SW-VERIFIED"
	maxArchetypeBody   = 1 << 20
)

// Options configures an archetype engine instance.
type Options struct {
	KernelCacheDir string
	GGUFPath       string
}

// ArchetypeInfo describes one recreated inference engine archetype.
type ArchetypeInfo struct {
	ID                    string   `json:"id"`
	InspiredBy            string   `json:"inspired_by"`
	Summary               string   `json:"summary"`
	NativeRoutes          []string `json:"native_routes"`
	LockedFloors          []string `json:"locked_floors"`
	DistinctiveMechanisms []string `json:"distinctive_mechanisms"`
	EvidenceClass         string   `json:"evidence_class"`
}

// Instance holds a live, self-contained archetype engine composed on pkg/enginekit.
type Instance struct {
	Info    ArchetypeInfo
	Engine  enginekit.Engine
	Runner  *enginekit.Runner
	Handler http.Handler
	Close   func() error

	Ollama   *OllamaRegistry
	VLLM     *VLLMState
	SGLang   *SGLangState
	LlamaCpp *LlamaCppState
	Aldrise  *AldriseState
}

// Catalog returns all 5 archetypes in deterministic display order.
func Catalog() []ArchetypeInfo {
	return []ArchetypeInfo{
		ollamaInfo(),
		vllmInfo(),
		sglangInfo(),
		llamacppInfo(),
		aldriseInfo(),
	}
}

// Build constructs one runnable archetype instance backed purely by public pkg/enginekit.
func Build(ctx context.Context, id string, opts Options) (*Instance, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	var (
		inst *Instance
		err  error
	)
	switch strings.ToLower(strings.TrimSpace(id)) {
	case ArchetypeOllama, "ollama":
		inst, err = buildOllama()
	case ArchetypeVLLM, "vllm":
		inst, err = buildVLLM()
	case ArchetypeSGLang, "sglang":
		inst, err = buildSGLang()
	case ArchetypeLlamaCpp, "llamacpp", "llama.cpp":
		inst, err = buildLlamaCpp(ctx, opts)
	case ArchetypeAldrise, "aldrise":
		inst, err = buildAldrise()
	default:
		return nil, fmt.Errorf("archetypes: unknown archetype %q (valid: %s, %s, %s, %s, %s)",
			id, ArchetypeOllama, ArchetypeVLLM, ArchetypeSGLang, ArchetypeLlamaCpp, ArchetypeAldrise)
	}
	if err != nil {
		return nil, err
	}

	cacheDir := opts.KernelCacheDir
	if cacheDir != "" {
		cacheDir = filepath.Join(cacheDir, inst.Info.ID)
	}
	reloader := enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{CacheDir: cacheDir})
	inst.Runner.RegisterLoader(enginekit.PlaneHardware, reloader)
	inst.Runner.RegisterLoader(enginekit.PlaneDecoding, reloader)
	return inst, nil
}

func baseMux(r *enginekit.Runner, archetypeID string) *http.ServeMux {
	mux := http.NewServeMux()
	kitHandler := enginekit.NewHTTPHandler(r)
	mux.HandleFunc("/", func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("X-Trantor-Archetype", archetypeID)
		kitHandler.ServeHTTP(w, req)
	})
	return mux
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func decodeJSON(w http.ResponseWriter, req *http.Request, dst any) bool {
	body := http.MaxBytesReader(w, req.Body, maxArchetypeBody)
	defer body.Close()
	dec := json.NewDecoder(body)
	if err := dec.Decode(dst); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": fmt.Sprintf("invalid json: %v", err)})
		return false
	}
	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "unexpected trailing json"})
		return false
	}
	return true
}

func estimateTokens(s string) int {
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return 0
	}
	return len(fields)
}

func tokenizeWords(s string) []string {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	return strings.Fields(s)
}

func deterministicReply(tag, prompt string, maxTokens int) string {
	if maxTokens <= 0 {
		maxTokens = 16
	}
	trimmed := strings.TrimSpace(prompt)
	if len(trimmed) > 80 {
		trimmed = trimmed[:80]
	}
	return fmt.Sprintf("[%s] reply(max=%d): %s", tag, maxTokens, trimmed)
}

func extractChatPrompt(messages []struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}) string {
	var parts []string
	for _, m := range messages {
		if strings.TrimSpace(m.Content) == "" {
			continue
		}
		parts = append(parts, m.Content)
	}
	return strings.Join(parts, "\n")
}
