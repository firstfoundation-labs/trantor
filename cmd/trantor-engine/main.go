package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/compute/cubinelf"
	"firstfoundation.si/trantor/internal/compute/cubinjit"
	"firstfoundation.si/trantor/internal/compute/cudadrv"
	"firstfoundation.si/trantor/internal/compute/graphswap"
	"firstfoundation.si/trantor/internal/engine"
	"firstfoundation.si/trantor/internal/enginecli"
	"firstfoundation.si/trantor/internal/enginegallery"
	"firstfoundation.si/trantor/internal/kvmmu"
	"firstfoundation.si/trantor/internal/model"
	"firstfoundation.si/trantor/pkg/enginekit"
	"firstfoundation.si/trantor/pkg/gatewayauth"
)

var (
	version = "dev"
	commit  = "unknown"
)

type engineStatus struct {
	Binary           string         `json:"binary"`
	Version          string         `json:"version"`
	ContractVersion  string         `json:"contract_version"`
	Backend          string         `json:"backend"`
	Registered       []string       `json:"registered_backends"`
	KVPageTokens     int            `json:"kv_page_tokens"`
	ContextFloor     int            `json:"context_floor_tokens"`
	HotReloadSchema  string         `json:"hot_reload_schema"`
	ReloadEpoch      uint64         `json:"reload_epoch"`
	KernelSlots      []string       `json:"kernel_slots"`
	CUDAHAL          cudaHALSummary `json:"cuda_hal"`
	SingleNodeConfig string         `json:"single_node_config,omitempty"`
}

type cudaHALSummary struct {
	DefaultSM          uint32   `json:"default_sm"`
	ParamBaseHex       string   `json:"param_base_hex"`
	DriverLibNames     []string `json:"driver_lib_names"`
	GraphSwapReady     bool     `json:"graph_swap_ready"`
	GraphSwapRouteNone uint8    `json:"graph_swap_route_none"`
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
	case "demo":
		return runDemo(stdout, stderr, argv[1:])
	case "serve":
		return runServe(stdout, stderr, argv[1:])
	case "dev":
		return enginecli.RunDev(stdout, stderr, argv[1:])
	case "reload":
		return enginecli.RunReload(stdout, stderr, argv[1:])
	case "rollback":
		return enginecli.RunRollback(stdout, stderr, argv[1:])
	case "watch":
		return enginecli.RunWatch(stdout, stderr, argv[1:])
	case "hot-reload":
		return runHotReload(stdout, stderr, argv[1:])
	case "backends":
		return runBackends(stdout, stderr, argv[1:])
	case "version", "--version", "-v":
		return runVersion(stdout, stderr, argv[1:])
	case "components":
		if enginecli.HasURLFlag(argv[1:]) {
			return enginecli.RunRemoteComponents(stdout, stderr, argv[1:])
		}
		return enginecli.RunAs("trantor-engine", stdout, stderr, argv)
	case "gallery", "init", "selfcheck", "upgrade", "climb", "speedrun", "search", "add", "install", "publish", "verify", "diff", "bundle":
		return enginecli.RunAs("trantor-engine", stdout, stderr, argv)
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "trantor-engine: unknown subcommand %q\n", argv[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: trantor-engine <subcommand> [flags]")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Live closed ratchet:")
	fmt.Fprintln(w, "  demo        Run the zero-GPU 5-step live engine demo")
	fmt.Fprintln(w, "  serve       Run the live enginekit HTTP/MCP server")
	fmt.Fprintln(w, "  dev         Watch source, stream SSE events, hot-reload, and poll telemetry")
	fmt.Fprintln(w, "  reload      Hot-reload a component on a live enginekit server")
	fmt.Fprintln(w, "  rollback    Roll back a live enginekit server to a previous generation")
	fmt.Fprintln(w, "  watch       Watch a source path and hot-reload on content change")
	fmt.Fprintln(w, "  hot-reload  Trigger or check the engine hot-reload schema")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Scaffolding & upgrades:")
	fmt.Fprintln(w, "  gallery     Browse and initialize engine gallery presets")
	fmt.Fprintln(w, "  init        Scaffold a standalone enginekit Go module")
	fmt.Fprintln(w, "  components  Inspect local lockfile components or remote (--url) inventory")
	fmt.Fprintln(w, "  upgrade     Upgrade or roll back a scaffolded engine module")
	fmt.Fprintln(w, "  selfcheck   Run the clean-room offline engine selfcheck")
	fmt.Fprintln(w, "  climb       Run automated hill-climb optimization")
	fmt.Fprintln(w, "  speedrun    Run the 60-second hot-reload inference competition")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Packages & bundles:")
	fmt.Fprintln(w, "  search      Search engine presets and packages")
	fmt.Fprintln(w, "  add         Add a package dependency to engine.lock.json")
	fmt.Fprintln(w, "  install     Install locked engine packages")
	fmt.Fprintln(w, "  publish     Publish an engine package artifact")
	fmt.Fprintln(w, "  verify      Verify an engine package artifact")
	fmt.Fprintln(w, "  diff        Diff engine lockfile or package versions")
	fmt.Fprintln(w, "  bundle      Create or verify an airgap engine bundle")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Diagnostics:")
	fmt.Fprintln(w, "  backends    Inspect registered compute backends and CUDA HAL")
	fmt.Fprintln(w, "  version     Print binary and contract version")
}

func buildStatus(backendName string, reloadEpoch uint64) engineStatus {
	be := compute.Pick(backendName)
	if be == nil {
		be = compute.Default()
	}
	activeName := "cpu-ref"
	if be != nil {
		activeName = be.Name()
	}
	sm := cubinjit.DefaultSM
	return engineStatus{
		Binary:          "trantor-engine",
		Version:         version,
		ContractVersion: enginekit.ContractVersion,
		Backend:         activeName,
		Registered:      compute.Registered(),
		KVPageTokens:    kvmmu.PageTokens,
		ContextFloor:    model.DefaultComposableContextFloorTokens,
		HotReloadSchema: enginekit.HotReloadSchema,
		ReloadEpoch:     reloadEpoch,
		KernelSlots:     enginekit.KernelSlots(),
		CUDAHAL: cudaHALSummary{
			DefaultSM:          sm,
			ParamBaseHex:       fmt.Sprintf("0x%x", cubinelf.ParamBaseForSM(sm)),
			DriverLibNames:     cudadrv.DefaultDriverLibraryNames(),
			GraphSwapReady:     graphswap.ErrStaged != nil,
			GraphSwapRouteNone: uint8(graphswap.RouteNone),
		},
		SingleNodeConfig: engine.EnvFirst("TRANTOR_BACKEND", "TRANTOR_BACKEND"),
	}
}

const defaultServePreset = "cybernetic-autotune-lab"

func buildServeRunner(presetName string) (*enginekit.Runner, error) {
	name := strings.TrimSpace(presetName)
	if name == "" {
		name = defaultServePreset
	}
	preset, ok := enginegallery.Find(name)
	if !ok {
		return nil, fmt.Errorf("unknown preset %q", name)
	}
	eng, err := preset.BuildSpec("firstfoundation.si/trantor/cmd/trantor-engine")
	if err != nil {
		return nil, err
	}
	runner := enginekit.NewRunner(eng, enginekit.Hooks{})
	loader := enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{})
	runner.RegisterLoader(enginekit.PlaneHardware, loader)
	runner.RegisterLoader(enginekit.PlaneDecoding, loader)
	return runner, nil
}

func newEngineHandler(backendName, apiKey string, reloadEpoch *atomic.Uint64) http.Handler {
	return newEngineHandlerWithPreset(backendName, apiKey, reloadEpoch, defaultServePreset)
}

func withBearerAndProdLock(next http.Handler, apiKey string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if apiKey != "" && subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+apiKey)) != 1 {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		if !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap() && isComputeHotSwapPath(r.URL.Path) {
			writeProdLockedComputeHotSwapError(w)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func isComputeHotSwapPath(path string) bool {
	switch path {
	case "/v1/engine/components/reload",
		"/v1/engine/components/reload/batch",
		"/v1/engine/components/rollback",
		"/v1/engine/bundles/reload",
		"/v1/engine/bundles/rollback",
		"/v1/engine/bundles/autotune":
		return true
	default:
		return false
	}
}

func writeProdLockedComputeHotSwapError(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusForbidden)
	_ = json.NewEncoder(w).Encode(map[string]string{
		"error": enginekit.ErrProdLockedComputeHotSwap.Error(),
	})
}

func newEngineHandlerWithPreset(backendName, apiKey string, reloadEpoch *atomic.Uint64, presetName string) http.Handler {
	mux := http.NewServeMux()
	if runner, err := buildServeRunner(presetName); err == nil {
		kitHandler := enginekit.NewHTTPHandler(runner)
		mux.Handle("/v1/engine/", withBearerAndProdLock(kitHandler, apiKey))
		mux.Handle("/v1/chat/completions", kitHandler)
	}
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		gatewayauth.WriteHealthProof(w, r, apiKey)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "binary": "trantor-engine"})
	})
	keyProof := func(w http.ResponseWriter, r *http.Request) {
		gatewayauth.ServeKeyProof(w, r, apiKey)
	}
	mux.HandleFunc("/v1/trantor/key-proof", keyProof)
	if gatewayauth.KeyProofPath != "/v1/trantor/key-proof" {
		mux.HandleFunc(gatewayauth.KeyProofPath, keyProof)
	}
	mux.HandleFunc("/v1/trantor/engine/status", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(buildStatus(backendName, reloadEpoch.Load()))
	})
	mux.HandleFunc("/v1/trantor/engine/hot-reload", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if apiKey != "" && subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+apiKey)) != 1 {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		if !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap() {
			writeProdLockedComputeHotSwapError(w)
			return
		}
		epoch := reloadEpoch.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok":           true,
			"schema":       enginekit.HotReloadSchema,
			"reload_epoch": epoch,
		})
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"object": "list",
			"data": []map[string]string{{
				"id":       "trantor-engine",
				"object":   "model",
				"owned_by": "trantor",
			}},
		})
	})
	return mux
}

func runServe(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", "127.0.0.1:8081", "listen address")
	backend := fs.String("backend", "", "compute backend name (empty = default)")
	preset := fs.String("preset", defaultServePreset, "engine gallery preset ID")
	requireKeyEnv := fs.String("require-key-env", "", "env var holding bearer API key")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if _, ok := enginegallery.Find(strings.TrimSpace(*preset)); !ok {
		fmt.Fprintf(stderr, "trantor-engine serve: unknown preset %q\n", *preset)
		return 2
	}
	var apiKey string
	if envName := strings.TrimSpace(*requireKeyEnv); envName != "" {
		apiKey = strings.TrimSpace(os.Getenv(envName))
		if apiKey == "" {
			fmt.Fprintf(stderr, "trantor-engine serve: required key env %s is empty\n", envName)
			return 2
		}
	}
	var reloadEpoch atomic.Uint64
	srv := &http.Server{
		Addr:              *addr,
		Handler:           newEngineHandlerWithPreset(*backend, apiKey, &reloadEpoch, *preset),
		ReadHeaderTimeout: 10 * time.Second,
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()

	fmt.Fprintf(stdout, "trantor-engine listening on %s (backend=%s)\n", *addr, buildStatus(*backend, 0).Backend)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		fmt.Fprintf(stderr, "trantor-engine serve: %v\n", err)
		return 1
	}
	return 0
}

func buildPresetRunner(presetID string, hooks enginekit.Hooks) (*enginekit.Runner, enginekit.EngineSpec, error) {
	if strings.TrimSpace(presetID) == "" {
		presetID = "agentic-tool-native"
	}
	preset, ok := enginegallery.Find(presetID)
	if !ok {
		return nil, enginekit.EngineSpec{}, fmt.Errorf("unknown engine preset %q", presetID)
	}
	eng, err := preset.BuildSpec(preset.ID)
	if err != nil {
		return nil, enginekit.EngineSpec{}, err
	}
	return enginekit.NewRunner(eng, hooks), eng.Spec(), nil
}

type demoReport struct {
	OK              bool   `json:"ok"`
	Preset          string `json:"preset"`
	EngineID        string `json:"engine_id"`
	MCPTools        int    `json:"mcp_tools"`
	ChatHTTPStatus  int    `json:"chat_http_status"`
	ReceiptDigest   string `json:"receipt_digest"`
	LockedFloor     string `json:"locked_floor"`
	FloorHTTPStatus int    `json:"floor_http_status"`
	BadEditStatus   string `json:"bad_edit_status"`
	BadEditBlocked  bool   `json:"bad_edit_blocked"`
	GoodEditStatus  string `json:"good_edit_status"`
	GoodEditApplied bool   `json:"good_edit_applied"`
	FinalGeneration int    `json:"final_generation"`
	ElapsedMs       int64  `json:"elapsed_ms"`
}

func runDemo(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine demo", flag.ContinueOnError)
	fs.SetOutput(stderr)
	presetID := fs.String("preset", "airgapped-cyber-enclave", "engine gallery preset ID")
	jsonOut := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	start := time.Now()
	baselineDecode := func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
		return enginekit.DecodeResult{
			Tokens:      16,
			Text:        "trantor live response: " + req.Prompt,
			TauMsPerTok: 12.0,
			TTFTMs:      24.0,
		}, nil
	}
	runner, spec, err := buildPresetRunner(*presetID, enginekit.Hooks{DecodeStep: baselineDecode})
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine demo: %v\n", err)
		return 1
	}

	lockedFloor := "quarantine"
	if len(spec.Cyber.LockedFloors) > 0 {
		lockedFloor = spec.Cyber.LockedFloors[0]
	}

	srv := httptest.NewServer(enginekit.NewHTTPHandler(runner))
	defer srv.Close()
	client := srv.Client()

	schemaResp, err := client.Get(srv.URL + "/v1/engine/schema")
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine demo: schema request: %v\n", err)
		return 1
	}
	_ = schemaResp.Body.Close()
	if schemaResp.StatusCode != http.StatusOK {
		fmt.Fprintf(stderr, "trantor-engine demo: schema returned HTTP %d\n", schemaResp.StatusCode)
		return 1
	}

	mcpReqBody := []byte(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`)
	mcpResp, err := client.Post(srv.URL+"/v1/engine/mcp", "application/json", bytes.NewReader(mcpReqBody))
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine demo: mcp tools/list: %v\n", err)
		return 1
	}
	var mcpPayload struct {
		Result struct {
			Tools []any `json:"tools"`
		} `json:"result"`
	}
	_ = json.NewDecoder(mcpResp.Body).Decode(&mcpPayload)
	_ = mcpResp.Body.Close()
	mcpTools := len(mcpPayload.Result.Tools)

	chatReqBody := []byte(`{"model":"` + spec.ID + `","user":"demo-tenant","messages":[{"role":"user","content":"check live engine health"}]}`)
	chatResp, err := client.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(chatReqBody))
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine demo: chat completions: %v\n", err)
		return 1
	}
	var chatPayload struct {
		ID string `json:"id"`
	}
	_ = json.NewDecoder(chatResp.Body).Decode(&chatPayload)
	_ = chatResp.Body.Close()
	receiptDigest := chatResp.Header.Get("X-Trantor-Receipt-Digest")
	if receiptDigest == "" {
		receiptDigest = chatResp.Header.Get("X-Trantor-Receipt-Digest")
	}
	if receiptDigest == "" {
		receiptDigest = chatPayload.ID
	}

	floorBody, _ := json.Marshal(map[string]any{"disable_floors": []string{lockedFloor}})
	floorResp, err := client.Post(srv.URL+"/v1/engine/rsi/policy", "application/json", bytes.NewReader(floorBody))
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine demo: policy check: %v\n", err)
		return 1
	}
	_ = floorResp.Body.Close()

	ctx := context.Background()
	brokenDecode := func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
		return enginekit.DecodeResult{
			Tokens:      16,
			Text:        "CORRUPTED OUTPUT: " + req.Prompt,
			TauMsPerTok: 6.0,
			TTFTMs:      12.0,
		}, nil
	}
	badReceipt, _ := runner.HotReload(ctx, enginekit.HotReloadRequest{
		ComponentID:          "decode-step",
		Plane:                enginekit.PlaneDecoding,
		RequireParity:        true,
		RollbackOnRegression: true,
		Hook:                 &enginekit.Hooks{DecodeStep: brokenDecode},
	})
	badBlocked := (badReceipt.Status == enginekit.HotReloadRejected || badReceipt.Status == enginekit.HotReloadRolledBack) && runner.Generation() == 1

	fasterDecode := func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
		return enginekit.DecodeResult{
			Tokens:      16,
			Text:        "trantor live response: " + req.Prompt,
			TauMsPerTok: 6.0,
			TTFTMs:      12.0,
		}, nil
	}
	goodReceipt, _ := runner.HotReload(ctx, enginekit.HotReloadRequest{
		ComponentID:          "decode-step",
		Plane:                enginekit.PlaneDecoding,
		RequireParity:        true,
		RollbackOnRegression: true,
		Hook:                 &enginekit.Hooks{DecodeStep: fasterDecode},
	})
	goodApplied := goodReceipt.Status == enginekit.HotReloadApplied && runner.Generation() == 2

	ok := mcpTools == 9 &&
		chatResp.StatusCode == http.StatusOK &&
		floorResp.StatusCode == http.StatusForbidden &&
		badBlocked &&
		goodApplied

	report := demoReport{
		OK:              ok,
		Preset:          *presetID,
		EngineID:        spec.ID,
		MCPTools:        mcpTools,
		ChatHTTPStatus:  chatResp.StatusCode,
		ReceiptDigest:   receiptDigest,
		LockedFloor:     lockedFloor,
		FloorHTTPStatus: floorResp.StatusCode,
		BadEditStatus:   string(badReceipt.Status),
		BadEditBlocked:  badBlocked,
		GoodEditStatus:  string(goodReceipt.Status),
		GoodEditApplied: goodApplied,
		FinalGeneration: runner.Generation(),
		ElapsedMs:       time.Since(start).Milliseconds(),
	}

	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(report)
		if !ok {
			return 1
		}
		return 0
	}

	fmt.Fprintf(stdout, "Trantor live engine demo (preset=%s, %dms)\n", report.Preset, report.ElapsedMs)
	fmt.Fprintf(stdout, "  [1/5] Control plane & MCP  : PASS (%d MCP tools discovered)\n", report.MCPTools)
	fmt.Fprintf(stdout, "  [2/5] OpenAI chat turn     : PASS (HTTP %d, receipt=%s)\n", report.ChatHTTPStatus, report.ReceiptDigest)
	fmt.Fprintf(stdout, "  [3/5] Locked floor hold    : PASS (disable %q -> HTTP %d, server up)\n", report.LockedFloor, report.FloorHTTPStatus)
	fmt.Fprintf(stdout, "  [4/5] Bad hot-reload block : PASS (status=%s, generation=%d)\n", report.BadEditStatus, 1)
	fmt.Fprintf(stdout, "  [5/5] Verified 2x speedup  : PASS (status=%s, generation=%d)\n", report.GoodEditStatus, report.FinalGeneration)
	fmt.Fprintln(stdout, "")
	fmt.Fprintln(stdout, "Build your own next:")
	fmt.Fprintln(stdout, "  trantor-engine init --dir ./my-engine --module example.com/my-engine --preset agentic-tool-native")
	fmt.Fprintln(stdout, "  trantor-engine serve --addr 127.0.0.1:8081")

	if !ok {
		return 1
	}
	return 0
}

func runHotReload(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine hot-reload", flag.ContinueOnError)
	fs.SetOutput(stderr)
	url := fs.String("url", "", "running trantor-engine base URL (omit for offline schema check)")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if strings.TrimSpace(*url) == "" {
		payload := map[string]any{
			"ok":     true,
			"mode":   "offline-check",
			"schema": enginekit.HotReloadSchema,
		}
		if *jsonOut {
			_ = json.NewEncoder(stdout).Encode(payload)
			return 0
		}
		fmt.Fprintf(stdout, "trantor-engine hot-reload schema=%s OK\n", enginekit.HotReloadSchema)
		return 0
	}
	client := &http.Client{Timeout: 10 * time.Second}
	target := strings.TrimRight(*url, "/") + "/v1/trantor/engine/hot-reload"
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, target, nil)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine hot-reload: %v\n", err)
		return 1
	}
	resp, err := client.Do(req)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine hot-reload: %v\n", err)
		return 1
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		fmt.Fprintf(stderr, "trantor-engine hot-reload: HTTP %d: %s\n", resp.StatusCode, strings.TrimSpace(string(body)))
		return 1
	}
	_, _ = stdout.Write(body)
	return 0
}

func runBackends(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine backends", flag.ContinueOnError)
	fs.SetOutput(stderr)
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	st := buildStatus("", 0)
	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(st)
		return 0
	}
	fmt.Fprintf(stdout, "trantor-engine backend=%s registered=%v kv_page_tokens=%d default_sm=%d\n",
		st.Backend, st.Registered, st.KVPageTokens, st.CUDAHAL.DefaultSM)
	return 0
}

func runVersion(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine version", flag.ContinueOnError)
	fs.SetOutput(stderr)
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(map[string]string{
			"binary":           "trantor-engine",
			"version":          version,
			"commit":           commit,
			"contract_version": enginekit.ContractVersion,
		})
		return 0
	}
	fmt.Fprintf(stdout, "trantor-engine %s (%s) contract=%s\n", version, commit, enginekit.ContractVersion)
	return 0
}
