package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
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
		return enginecli.Run(stdout, stderr, argv)
	case "gallery", "init", "selfcheck", "upgrade", "climb", "search", "add", "install", "publish", "verify", "diff", "bundle":
		return enginecli.Run(stdout, stderr, argv)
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

func newEngineHandlerWithPreset(backendName, apiKey string, reloadEpoch *atomic.Uint64, presetName string) http.Handler {
	mux := http.NewServeMux()
	if runner, err := buildServeRunner(presetName); err == nil {
		kitHandler := enginekit.NewHTTPHandler(runner)
		mux.Handle("/v1/engine/", kitHandler)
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
		if apiKey != "" && r.Header.Get("Authorization") != "Bearer "+apiKey {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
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
