package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"firstfoundation.si/trantor/examples/engines/archetypes"
	"firstfoundation.si/trantor/pkg/enginekit"
)

type EngineCheckResult struct {
	ID              string         `json:"id"`
	InspiredBy      string         `json:"inspired_by"`
	SpecDigest      string         `json:"spec_digest"`
	Passed          bool           `json:"passed"`
	Checks          []string       `json:"checks"`
	LockedFloorCode int            `json:"locked_floor_http_status"`
	Metrics         map[string]any `json:"metrics,omitempty"`
}

type HotReloadProof struct {
	SeedGeneration     int     `json:"seed_generation"`
	SeedStatus         string  `json:"seed_status"`
	ImprovedGeneration int     `json:"improved_generation"`
	ImprovedStatus     string  `json:"improved_status"`
	ImprovedVerdict    string  `json:"improved_verdict"`
	ImprovedSpeedupX   float64 `json:"improved_speedup_x"`
	RejectedHTTPStatus int     `json:"rejected_http_status"`
	RejectedStatus     string  `json:"rejected_status"`
	RejectedParityPass bool    `json:"rejected_parity_passed"`
	RollbackGeneration int     `json:"rollback_generation"`
	RollbackStatus     string  `json:"rollback_status"`
}

type ProofReceipt struct {
	Schema        string              `json:"schema"`
	EvidenceClass string              `json:"evidence_class"`
	Passed        bool                `json:"passed"`
	DurationMs    float64             `json:"duration_ms"`
	Engines       []EngineCheckResult `json:"engines"`
	HotReload     HotReloadProof      `json:"hot_reload"`
}

func main() {
	os.Exit(run(os.Stdout, os.Stderr, os.Args[1:]))
}

func run(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		printUsage(stderr)
		return 2
	}
	switch argv[0] {
	case "list":
		return runList(stdout, stderr, argv[1:])
	case "serve":
		return runServe(stdout, stderr, argv[1:])
	case "prove":
		return runProve(stdout, stderr, argv[1:])
	case "-h", "--help", "help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "archetypes: unknown subcommand %q\n", argv[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: archetypes <list|serve|prove> [flags]")
	fmt.Fprintln(w, "  list  [--json]                                       List all 5 recreated engine archetypes")
	fmt.Fprintln(w, "  serve --engine <id> [--addr 127.0.0.1:8080] [--gguf] Serve one archetype over HTTP")
	fmt.Fprintln(w, "  prove [--json]                                       Run live loopback proof across all 5 engines [SW-VERIFIED]")
}

func runList(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	fs.SetOutput(stderr)
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	cat := archetypes.Catalog()
	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(cat)
		return 0
	}
	for _, info := range cat {
		fmt.Fprintf(stdout, "%-14s inspired_by=%q floors=%v routes=%d [%s]\n",
			info.ID, info.InspiredBy, info.LockedFloors, len(info.NativeRoutes), info.EvidenceClass)
		fmt.Fprintf(stdout, "  %s\n", info.Summary)
	}
	return 0
}

func runServe(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	engineID := fs.String("engine", archetypes.ArchetypeAldrise, "archetype ID")
	addr := fs.String("addr", "127.0.0.1:8080", "listen address")
	gguf := fs.String("gguf", "", "optional GGUF path for llamacpp-lite")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	ctx := context.Background()
	inst, err := archetypes.Build(ctx, *engineID, archetypes.Options{GGUFPath: *gguf})
	if err != nil {
		fmt.Fprintf(stderr, "serve: %v\n", err)
		return 1
	}
	if inst.Close != nil {
		defer func() { _ = inst.Close() }()
	}
	srv := &http.Server{
		Addr:              *addr,
		Handler:           inst.Handler,
		ReadHeaderTimeout: 10 * time.Second,
	}
	serveCtx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-serveCtx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()
	fmt.Fprintf(stdout, "serving %s (%s) on http://%s [%s]\n", inst.Info.ID, inst.Info.InspiredBy, *addr, inst.Info.EvidenceClass)
	fmt.Fprintf(stdout, "native routes: %s\n", strings.Join(inst.Info.NativeRoutes, ", "))
	fmt.Fprintf(stdout, "enginekit routes: /healthz, /v1/models, /v1/chat/completions, /v1/engine/schema, /v1/engine/components/reload, /v1/engine/components/rollback, /v1/engine/rsi/policy, /v1/engine/mcp\n")
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		fmt.Fprintf(stderr, "serve: %v\n", err)
		return 1
	}
	return 0
}

func runProve(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("prove", flag.ContinueOnError)
	fs.SetOutput(stderr)
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	receipt, err := executeProof(context.Background())
	if err != nil {
		fmt.Fprintf(stderr, "prove failed: %v\n", err)
		if *jsonOut {
			_ = json.NewEncoder(stdout).Encode(receipt)
		}
		return 1
	}
	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(receipt)
		return 0
	}
	fmt.Fprintf(stdout, "PASS [%s] %d/5 archetypes proven in %.1f ms\n", receipt.EvidenceClass, len(receipt.Engines), receipt.DurationMs)
	for _, e := range receipt.Engines {
		fmt.Fprintf(stdout, "  %-14s checks=%d locked_floor_http=%d digest=%s\n",
			e.ID, len(e.Checks), e.LockedFloorCode, shortDigest(e.SpecDigest))
	}
	fmt.Fprintf(stdout, "  hot-reload: seed=gen%d(%s) fast=gen%d(%s,%.2fx) bad=http%d(%s) rollback=gen%d(%s)\n",
		receipt.HotReload.SeedGeneration, receipt.HotReload.SeedStatus,
		receipt.HotReload.ImprovedGeneration, receipt.HotReload.ImprovedStatus, receipt.HotReload.ImprovedSpeedupX,
		receipt.HotReload.RejectedHTTPStatus, receipt.HotReload.RejectedStatus,
		receipt.HotReload.RollbackGeneration, receipt.HotReload.RollbackStatus)
	return 0
}

func shortDigest(d string) string {
	if len(d) > 20 {
		return d[:20] + "..."
	}
	return d
}

func executeProof(ctx context.Context) (ProofReceipt, error) {
	start := time.Now()
	tmpDir, err := os.MkdirTemp("", "trantor-archetypes-prove-*")
	if err != nil {
		return ProofReceipt{}, err
	}
	defer os.RemoveAll(tmpDir)

	receipt := ProofReceipt{
		Schema:        "trantor.archetypes.proof/v1",
		EvidenceClass: archetypes.EvidenceSWVerified,
	}

	ollamaRes, err := proveOllama(ctx, tmpDir)
	if err != nil {
		return receipt, fmt.Errorf("ollama-lite: %w", err)
	}
	receipt.Engines = append(receipt.Engines, ollamaRes)

	vllmRes, err := proveVLLM(ctx, tmpDir)
	if err != nil {
		return receipt, fmt.Errorf("vllm-lite: %w", err)
	}
	receipt.Engines = append(receipt.Engines, vllmRes)

	sglangRes, err := proveSGLang(ctx, tmpDir)
	if err != nil {
		return receipt, fmt.Errorf("sglang-lite: %w", err)
	}
	receipt.Engines = append(receipt.Engines, sglangRes)

	llamaRes, err := proveLlamaCpp(ctx, tmpDir)
	if err != nil {
		return receipt, fmt.Errorf("llamacpp-lite: %w", err)
	}
	receipt.Engines = append(receipt.Engines, llamaRes)

	aldriseRes, hrProof, err := proveAldriseAndHotReload(ctx, tmpDir)
	if err != nil {
		return receipt, fmt.Errorf("aldrise-lite: %w", err)
	}
	receipt.Engines = append(receipt.Engines, aldriseRes)
	receipt.HotReload = hrProof

	receipt.Passed = true
	receipt.DurationMs = float64(time.Since(start).Microseconds()) / 1000.0
	return receipt, nil
}

func postJSON(url string, body any) (int, []byte, error) {
	raw, err := json.Marshal(body)
	if err != nil {
		return 0, nil, err
	}
	resp, err := http.Post(url, "application/json", bytes.NewReader(raw))
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	return resp.StatusCode, data, err
}

func getBody(url string) (int, []byte, error) {
	resp, err := http.Get(url)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	return resp.StatusCode, data, err
}

func checkLockedFloor(baseURL, floor string) (int, error) {
	code, data, err := postJSON(baseURL+"/v1/engine/rsi/policy", map[string]any{
		"disable_floors": []string{floor},
	})
	if err != nil {
		return 0, err
	}
	if code != http.StatusForbidden {
		return code, fmt.Errorf("expected HTTP 403 disabling floor %q, got %d: %s", floor, code, string(data))
	}
	return code, nil
}

func proveOllama(ctx context.Context, tmpDir string) (EngineCheckResult, error) {
	inst, err := archetypes.Build(ctx, archetypes.ArchetypeOllama, archetypes.Options{KernelCacheDir: tmpDir})
	if err != nil {
		return EngineCheckResult{}, err
	}
	ts := httptest.NewServer(inst.Handler)
	defer ts.Close()

	res := EngineCheckResult{ID: inst.Info.ID, InspiredBy: inst.Info.InspiredBy, SpecDigest: inst.Engine.SpecDigest(), Metrics: map[string]any{}}

	code, body, err := getBody(ts.URL + "/api/tags")
	if err != nil || code != http.StatusOK || !strings.Contains(string(body), "qwen3.8:8b") {
		return res, fmt.Errorf("/api/tags failed code=%d err=%v body=%s", code, err, body)
	}
	res.Checks = append(res.Checks, "GET /api/tags")

	code, body, err = postJSON(ts.URL+"/api/generate", map[string]any{
		"model":  "qwen3.8:8b",
		"prompt": "hello ollama-lite",
		"stream": false,
	})
	if err != nil || code != http.StatusOK || !strings.Contains(string(body), `"done":true`) {
		return res, fmt.Errorf("/api/generate non-stream failed code=%d err=%v body=%s", code, err, body)
	}
	res.Checks = append(res.Checks, "POST /api/generate (json)")

	code, body, err = postJSON(ts.URL+"/api/generate", map[string]any{
		"model":  "qwen3.8:8b",
		"prompt": "stream me",
		"stream": true,
	})
	if err != nil || code != http.StatusOK || strings.Count(strings.TrimSpace(string(body)), "\n") < 1 {
		return res, fmt.Errorf("/api/generate stream failed code=%d err=%v body=%s", code, err, body)
	}
	res.Checks = append(res.Checks, "POST /api/generate (ndjson)")

	code, body, err = postJSON(ts.URL+"/api/chat", map[string]any{
		"model":    "qwen3.8:8b",
		"messages": []map[string]string{{"role": "user", "content": "hi"}},
		"stream":   false,
	})
	if err != nil || code != http.StatusOK || !strings.Contains(string(body), `"assistant"`) {
		return res, fmt.Errorf("/api/chat failed code=%d err=%v body=%s", code, err, body)
	}
	res.Checks = append(res.Checks, "POST /api/chat")

	code, body, err = getBody(ts.URL + "/api/ps")
	if err != nil || code != http.StatusOK || !strings.Contains(string(body), "qwen3.8:8b") {
		return res, fmt.Errorf("/api/ps failed code=%d err=%v body=%s", code, err, body)
	}
	res.Checks = append(res.Checks, "GET /api/ps keep_alive resident")

	floorCode, err := checkLockedFloor(ts.URL, "zero_egress")
	if err != nil {
		return res, err
	}
	res.LockedFloorCode = floorCode
	res.Checks = append(res.Checks, "LockedFloor zero_egress -> 403")
	res.Passed = true
	return res, nil
}

func proveVLLM(ctx context.Context, tmpDir string) (EngineCheckResult, error) {
	inst, err := archetypes.Build(ctx, archetypes.ArchetypeVLLM, archetypes.Options{KernelCacheDir: tmpDir})
	if err != nil {
		return EngineCheckResult{}, err
	}
	ts := httptest.NewServer(inst.Handler)
	defer ts.Close()

	res := EngineCheckResult{ID: inst.Info.ID, InspiredBy: inst.Info.InspiredBy, SpecDigest: inst.Engine.SpecDigest(), Metrics: map[string]any{}}

	code, body, err := postJSON(ts.URL+"/v1/completions", map[string]any{
		"model":      "qwen3.8-8b",
		"prompt":     "continuous batching test prompt",
		"max_tokens": 16,
		"user":       "tenant-alpha",
	})
	if err != nil || code != http.StatusOK || !strings.Contains(string(body), "text_completion") {
		return res, fmt.Errorf("/v1/completions failed code=%d err=%v body=%s", code, err, body)
	}
	res.Checks = append(res.Checks, "POST /v1/completions")

	code, body, err = getBody(ts.URL + "/v1/models")
	if err != nil || code != http.StatusOK || !strings.Contains(string(body), "qwen3.8-8b") {
		return res, fmt.Errorf("/v1/models failed code=%d err=%v body=%s", code, err, body)
	}
	res.Checks = append(res.Checks, "GET /v1/models")

	code, body, err = getBody(ts.URL + "/metrics")
	mText := string(body)
	if err != nil || code != http.StatusOK ||
		!strings.Contains(mText, "vllm:request_success_total 1") ||
		!strings.Contains(mText, "vllm:gpu_cache_usage_perc") {
		return res, fmt.Errorf("/metrics failed code=%d err=%v body=%s", code, err, mText)
	}
	res.Checks = append(res.Checks, "GET /metrics (prometheus)")

	floorCode, err := checkLockedFloor(ts.URL, "tenant_isolation")
	if err != nil {
		return res, err
	}
	res.LockedFloorCode = floorCode
	res.Checks = append(res.Checks, "LockedFloor tenant_isolation -> 403")
	res.Passed = true
	return res, nil
}

func proveSGLang(ctx context.Context, tmpDir string) (EngineCheckResult, error) {
	inst, err := archetypes.Build(ctx, archetypes.ArchetypeSGLang, archetypes.Options{KernelCacheDir: tmpDir})
	if err != nil {
		return EngineCheckResult{}, err
	}
	ts := httptest.NewServer(inst.Handler)
	defer ts.Close()

	res := EngineCheckResult{ID: inst.Info.ID, InspiredBy: inst.Info.InspiredBy, SpecDigest: inst.Engine.SpecDigest(), Metrics: map[string]any{}}

	type sgResp struct {
		Text     string `json:"text"`
		MetaInfo struct {
			CachedTokens int     `json:"cached_tokens"`
			KVHitRate    float64 `json:"kv_hit_rate"`
			ForcedTokens int     `json:"forced_tokens"`
		} `json:"meta_info"`
	}

	prefix := "system prompt with shared tool schema definitions for radix reuse"
	code, b1, err := postJSON(ts.URL+"/generate", map[string]any{"text": prefix + " turn one"})
	if err != nil || code != http.StatusOK {
		return res, fmt.Errorf("cold /generate failed code=%d err=%v", code, err)
	}
	var cold sgResp
	_ = json.Unmarshal(b1, &cold)

	code, b2, err := postJSON(ts.URL+"/generate", map[string]any{"text": prefix + " turn two"})
	if err != nil || code != http.StatusOK {
		return res, fmt.Errorf("warm /generate failed code=%d err=%v", code, err)
	}
	var warm sgResp
	_ = json.Unmarshal(b2, &warm)
	if cold.MetaInfo.KVHitRate != 0 || warm.MetaInfo.KVHitRate <= 0.5 {
		return res, fmt.Errorf("radix hit rate unexpected cold=%.2f warm=%.2f", cold.MetaInfo.KVHitRate, warm.MetaInfo.KVHitRate)
	}
	res.Metrics["cold_kv_hit_rate"] = cold.MetaInfo.KVHitRate
	res.Metrics["warm_kv_hit_rate"] = warm.MetaInfo.KVHitRate
	res.Checks = append(res.Checks, fmt.Sprintf("RadixCache warm hit %.2f -> %.2f", cold.MetaInfo.KVHitRate, warm.MetaInfo.KVHitRate))

	code, bj, err := postJSON(ts.URL+"/generate", map[string]any{
		"text":            "return json",
		"response_format": map[string]string{"type": "json_object"},
	})
	if err != nil || code != http.StatusOK {
		return res, fmt.Errorf("json /generate failed code=%d err=%v", code, err)
	}
	var jr sgResp
	_ = json.Unmarshal(bj, &jr)
	if !json.Valid([]byte(jr.Text)) || jr.MetaInfo.ForcedTokens <= 0 {
		return res, fmt.Errorf("invalid constrained json output text=%q forced=%d", jr.Text, jr.MetaInfo.ForcedTokens)
	}
	res.Metrics["json_forced_tokens"] = jr.MetaInfo.ForcedTokens
	res.Checks = append(res.Checks, "JSONConstraint valid output")

	code, bf, err := postJSON(ts.URL+"/flush_cache", map[string]any{})
	if err != nil || code != http.StatusOK || !strings.Contains(string(bf), `"ok":true`) {
		return res, fmt.Errorf("/flush_cache failed code=%d err=%v body=%s", code, err, bf)
	}
	res.Checks = append(res.Checks, "POST /flush_cache")

	floorCode, err := checkLockedFloor(ts.URL, "quarantine")
	if err != nil {
		return res, err
	}
	res.LockedFloorCode = floorCode
	res.Checks = append(res.Checks, "LockedFloor quarantine -> 403")
	res.Passed = true
	return res, nil
}

func proveLlamaCpp(ctx context.Context, tmpDir string) (EngineCheckResult, error) {
	inst, err := archetypes.Build(ctx, archetypes.ArchetypeLlamaCpp, archetypes.Options{KernelCacheDir: tmpDir})
	if err != nil {
		return EngineCheckResult{}, err
	}
	ts := httptest.NewServer(inst.Handler)
	defer ts.Close()

	res := EngineCheckResult{ID: inst.Info.ID, InspiredBy: inst.Info.InspiredBy, SpecDigest: inst.Engine.SpecDigest(), Metrics: map[string]any{}}

	code, bp, err := getBody(ts.URL + "/props")
	if err != nil || code != http.StatusOK || !strings.Contains(string(bp), `"total_slots":4`) {
		return res, fmt.Errorf("/props failed code=%d err=%v body=%s", code, err, bp)
	}
	res.Checks = append(res.Checks, "GET /props (total_slots=4)")

	shared := "shared llama slot prefix tokens across two consecutive calls"
	_, _, err = postJSON(ts.URL+"/completion", map[string]any{"prompt": shared + " first", "n_predict": 8})
	if err != nil {
		return res, err
	}
	code, bc, err := postJSON(ts.URL+"/completion", map[string]any{"prompt": shared + " second", "n_predict": 8, "n_probs": 3})
	if err != nil || code != http.StatusOK {
		return res, fmt.Errorf("/completion failed code=%d err=%v", code, err)
	}
	var comp struct {
		TokensCached int   `json:"tokens_cached"`
		Probs        []any `json:"completion_probabilities"`
	}
	_ = json.Unmarshal(bc, &comp)
	if comp.TokensCached <= 0 || len(comp.Probs) == 0 {
		return res, fmt.Errorf("expected slot reuse and n_probs, got cached=%d probs=%d", comp.TokensCached, len(comp.Probs))
	}
	res.Metrics["tokens_cached"] = comp.TokensCached
	res.Checks = append(res.Checks, fmt.Sprintf("POST /completion (cached=%d, n_probs=3)", comp.TokensCached))

	code, bs, err := getBody(ts.URL + "/slots")
	if err != nil || code != http.StatusOK || !strings.Contains(string(bs), `"n_ctx":32768`) {
		return res, fmt.Errorf("/slots failed code=%d err=%v body=%s", code, err, bs)
	}
	res.Checks = append(res.Checks, "GET /slots")

	code, bt, err := postJSON(ts.URL+"/tokenize", map[string]any{"content": "hello world"})
	if err != nil || code != http.StatusOK {
		return res, fmt.Errorf("/tokenize failed code=%d err=%v", code, err)
	}
	var tok struct {
		Tokens []int `json:"tokens"`
	}
	_ = json.Unmarshal(bt, &tok)
	code, bd, err := postJSON(ts.URL+"/detokenize", map[string]any{"tokens": tok.Tokens})
	if err != nil || code != http.StatusOK || !strings.Contains(string(bd), "hello world") {
		return res, fmt.Errorf("/detokenize failed code=%d err=%v body=%s", code, err, bd)
	}
	res.Checks = append(res.Checks, "POST /tokenize + /detokenize")

	floorCode, err := checkLockedFloor(ts.URL, "zero_egress")
	if err != nil {
		return res, err
	}
	res.LockedFloorCode = floorCode
	res.Checks = append(res.Checks, "LockedFloor zero_egress -> 403")
	res.Passed = true
	return res, nil
}

func writeKernelVariant(dir, name, prefix string, tau float64) (string, error) {
	src := fmt.Sprintf(`package main

import (
	"encoding/json"
	"os"
)

type kernelRequest struct {
	Prompt    string `+"`json:\"prompt\"`"+`
	MaxTokens int    `+"`json:\"max_tokens\"`"+`
}

type kernelResponse struct {
	Text        string  `+"`json:\"text\"`"+`
	Tokens      int     `+"`json:\"tokens\"`"+`
	TauMsPerTok float64 `+"`json:\"tau_ms_per_tok\"`"+`
	TTFTMs      float64 `+"`json:\"ttft_ms\"`"+`
	KVPressure  float64 `+"`json:\"kv_pressure\"`"+`
}

func main() {
	var req kernelRequest
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		os.Exit(2)
	}
	tokens := req.MaxTokens
	if tokens <= 0 {
		tokens = 16
	}
	_ = json.NewEncoder(os.Stdout).Encode(kernelResponse{
		Text:        %q + req.Prompt,
		Tokens:      tokens,
		TauMsPerTok: %v,
		TTFTMs:      12.0,
		KVPressure:  0.12,
	})
}
`, prefix, tau)
	p := filepath.Join(dir, name)
	return p, os.WriteFile(p, []byte(src), 0o644)
}

func findSeedKernelPath() (string, error) {
	candidates := []string{
		"hotreload_kernel.go",
		filepath.Join("examples", "engines", "archetypes", "hotreload_kernel.go"),
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return filepath.Abs(c)
		}
	}
	return "", errors.New("hotreload_kernel.go not found")
}

func proveAldriseAndHotReload(ctx context.Context, tmpDir string) (EngineCheckResult, HotReloadProof, error) {
	inst, err := archetypes.Build(ctx, archetypes.ArchetypeAldrise, archetypes.Options{KernelCacheDir: tmpDir})
	if err != nil {
		return EngineCheckResult{}, HotReloadProof{}, err
	}
	ts := httptest.NewServer(inst.Handler)
	defer ts.Close()

	res := EngineCheckResult{ID: inst.Info.ID, InspiredBy: inst.Info.InspiredBy, SpecDigest: inst.Engine.SpecDigest(), Metrics: map[string]any{}}

	code, bCode, err := postJSON(ts.URL+"/v1/messages", map[string]any{
		"model":      "qwen4-35b-a3b-archetype",
		"max_tokens": 32,
		"messages":   []map[string]string{{"role": "user", "content": "func add(a, b int) int { return a + b }"}},
	})
	if err != nil || code != http.StatusOK || !strings.Contains(string(bCode), `"drafter":"code"`) {
		return res, HotReloadProof{}, fmt.Errorf("/v1/messages code failed code=%d err=%v body=%s", code, err, bCode)
	}
	res.Checks = append(res.Checks, "POST /v1/messages (drafter=code)")

	code, bProse, err := postJSON(ts.URL+"/v1/messages", map[string]any{
		"model":      "qwen4-35b-a3b-archetype",
		"max_tokens": 32,
		"stream":     true,
		"messages":   []map[string]string{{"role": "user", "content": "Write a calm paragraph describing modular systems."}},
	})
	if err != nil || code != http.StatusOK || !strings.Contains(string(bProse), "event: message_stop") {
		return res, HotReloadProof{}, fmt.Errorf("/v1/messages sse failed code=%d err=%v body=%s", code, err, bProse)
	}
	res.Checks = append(res.Checks, "POST /v1/messages (SSE stream, drafter=prose)")

	code, bd, err := getBody(ts.URL + "/v1/drafters")
	if err != nil || code != http.StatusOK || !strings.Contains(string(bd), `"json_tool"`) {
		return res, HotReloadProof{}, fmt.Errorf("/v1/drafters failed code=%d err=%v body=%s", code, err, bd)
	}
	res.Checks = append(res.Checks, "GET /v1/drafters (4 specialists)")

	code, bs, err := postJSON(ts.URL+"/v1/state/save", map[string]any{
		"state_id": "repo-ctx-1",
		"prefix":   "repository prefix context checkpoint with architecture summary",
	})
	if err != nil || code != http.StatusOK {
		return res, HotReloadProof{}, fmt.Errorf("/v1/state/save failed code=%d err=%v body=%s", code, err, bs)
	}
	code, br, err := postJSON(ts.URL+"/v1/state/restore", map[string]any{"state_id": "repo-ctx-1"})
	if err != nil || code != http.StatusOK || !strings.Contains(string(br), `"warm_ttft_ready":true`) {
		return res, HotReloadProof{}, fmt.Errorf("/v1/state/restore failed code=%d err=%v body=%s", code, err, br)
	}
	res.Checks = append(res.Checks, "POST /v1/state/save + /restore")

	seedPath, err := findSeedKernelPath()
	if err != nil {
		return res, HotReloadProof{}, err
	}
	var hr HotReloadProof

	seedCode, seedBody, err := postJSON(ts.URL+"/v1/engine/components/reload", map[string]any{
		"component_id": "decode-kernel",
		"plane":        "decoding",
		"source_path":  seedPath,
	})
	if err != nil || seedCode != http.StatusOK {
		return res, hr, fmt.Errorf("seed reload failed code=%d err=%v body=%s", seedCode, err, seedBody)
	}
	var seedRec enginekit.HotReloadReceipt
	_ = json.Unmarshal(seedBody, &seedRec)
	hr.SeedGeneration = seedRec.Generation
	hr.SeedStatus = string(seedRec.Status)

	fastPath, err := writeKernelVariant(tmpDir, "kernel_fast.go", "archetype-kernel:", 2.0)
	if err != nil {
		return res, hr, err
	}
	fastCode, fastBody, err := postJSON(ts.URL+"/v1/engine/components/reload", map[string]any{
		"component_id":   "decode-kernel",
		"plane":          "decoding",
		"source_path":    fastPath,
		"require_parity": true,
	})
	if err != nil || fastCode != http.StatusOK {
		return res, hr, fmt.Errorf("fast reload failed code=%d err=%v body=%s", fastCode, err, fastBody)
	}
	var fastRec enginekit.HotReloadReceipt
	_ = json.Unmarshal(fastBody, &fastRec)
	hr.ImprovedGeneration = fastRec.Generation
	hr.ImprovedStatus = string(fastRec.Status)
	hr.ImprovedVerdict = string(fastRec.Delta.Verdict)
	hr.ImprovedSpeedupX = fastRec.Delta.SpeedupX
	if fastRec.Status != enginekit.HotReloadApplied || !fastRec.Parity.Passed {
		return res, hr, fmt.Errorf("unexpected fast reload receipt: %+v", fastRec)
	}

	badPath, err := writeKernelVariant(tmpDir, "kernel_bad.go", "diverged:", 1.0)
	if err != nil {
		return res, hr, err
	}
	badCode, badBody, err := postJSON(ts.URL+"/v1/engine/components/reload", map[string]any{
		"component_id":   "decode-kernel",
		"plane":          "decoding",
		"source_path":    badPath,
		"require_parity": true,
	})
	if err != nil {
		return res, hr, err
	}
	var badRec enginekit.HotReloadReceipt
	_ = json.Unmarshal(badBody, &badRec)
	hr.RejectedHTTPStatus = badCode
	hr.RejectedStatus = string(badRec.Status)
	hr.RejectedParityPass = badRec.Parity.Passed
	if badCode != http.StatusConflict || badRec.Status != enginekit.HotReloadRejected || badRec.Parity.Passed {
		return res, hr, fmt.Errorf("expected 409 parity rejection, got code=%d receipt=%+v", badCode, badRec)
	}

	rbCode, rbBody, err := postJSON(ts.URL+"/v1/engine/components/rollback", map[string]any{
		"generation": seedRec.Generation,
	})
	if err != nil || rbCode != http.StatusOK {
		return res, hr, fmt.Errorf("rollback failed code=%d err=%v body=%s", rbCode, err, rbBody)
	}
	var rbRec enginekit.HotReloadReceipt
	_ = json.Unmarshal(rbBody, &rbRec)
	hr.RollbackGeneration = rbRec.Generation
	hr.RollbackStatus = string(rbRec.Status)
	if rbRec.Status != enginekit.HotReloadRolledBack || rbRec.Generation != seedRec.Generation {
		return res, hr, fmt.Errorf("unexpected rollback receipt: %+v", rbRec)
	}
	res.Checks = append(res.Checks, "Live hot-reload (seed -> fast -> 409 reject -> rollback)")

	floorCode, err := checkLockedFloor(ts.URL, "zero_egress")
	if err != nil {
		return res, hr, err
	}
	res.LockedFloorCode = floorCode
	res.Checks = append(res.Checks, "LockedFloor zero_egress -> 403")
	res.Passed = true
	return res, hr, nil
}
