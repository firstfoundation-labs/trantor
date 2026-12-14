package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"firstfoundation.si/trantor/internal/adjudicator"
	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/cybermask"
	"firstfoundation.si/trantor/internal/engine"
	"firstfoundation.si/trantor/internal/guard"
	"firstfoundation.si/trantor/internal/policy"
	"firstfoundation.si/trantor/pkg/abi"
	"firstfoundation.si/trantor/pkg/enginekit"
	"firstfoundation.si/trantor/pkg/gatewayauth"
	"firstfoundation.si/trantor/pkg/traceabi"
	"firstfoundation.si/trantor/pkg/trantorclient"
)

const (
	projectRepo        = "firstfoundation-labs/trantor"
	disambiguationNote = "This binary is Trantor Agent Kernel (firstfoundation-labs/trantor), not sashabogi/trantor."
	defaultGuardMode   = "fail_closed"
)

var (
	version = "dev"
	commit  = "unknown"
)

type pathCollisionReport struct {
	CurrentExecutable string   `json:"current_executable,omitempty"`
	MatchesOnPath     []string `json:"matches_on_path"`
	Collision         bool     `json:"collision"`
	Warning           string   `json:"warning,omitempty"`
}

type doctorReport struct {
	OK               bool                `json:"ok"`
	Binary           string              `json:"binary"`
	Project          string              `json:"project"`
	Disambiguation   string              `json:"disambiguation"`
	Version          string              `json:"version"`
	DefaultGuardMode string              `json:"default_guard_mode"`
	ContractVersion  string              `json:"contract_version"`
	TraceSchema      string              `json:"trace_schema"`
	Backend          string              `json:"backend"`
	Registered       []string            `json:"registered_backends"`
	LandlockOptIn    bool                `json:"landlock_opt_in"`
	CybermaskInline  int                 `json:"cybermask_max_inline_bytes"`
	PathCheck        pathCollisionReport `json:"path_check"`
	GatewayHealth    string              `json:"gateway_health,omitempty"`
}

type trantorServer struct {
	adj         *adjudicator.Adjudicator
	vault       *cybermask.SpanVault
	apiKey      string
	posture     string
	backendName string

	mu         sync.Mutex
	changes    []trantorclient.ChangeEvent
	seq        atomic.Uint64
	trustEpoch atomic.Uint64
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
	case "up":
		return runServe(stdout, stderr, argv[1:], true)
	case "serve":
		return runServe(stdout, stderr, argv[1:], false)
	case "guard":
		return runGuard(stdout, stderr, argv[1:])
	case "version", "--version", "-v":
		return runVersion(stdout, stderr, argv[1:])
	case "doctor":
		return runDoctor(stdout, stderr, argv[1:])
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "trantor: unknown subcommand %q\n", argv[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: trantor <up|serve|guard|version|doctor> [flags]")
}

func newTrantorServer(backendName, apiKey, posture string) *trantorServer {
	if posture == "" {
		posture = defaultGuardMode
	}
	p := defaultPolicy()
	s := &trantorServer{
		adj:         adjudicator.New(p),
		vault:       cybermask.NewSpanVault(),
		apiKey:      apiKey,
		posture:     posture,
		backendName: activeBackendName(backendName),
	}
	s.trustEpoch.Store(1)
	return s
}

func defaultPolicy() adjudicator.Policy {
	var p adjudicator.Policy
	_ = policy.ComputeContentDigest([]byte("trantor-default"))
	return p
}

func activeBackendName(requested string) string {
	be := compute.Pick(requested)
	if be == nil {
		be = compute.Default()
	}
	if be != nil {
		return be.Name()
	}
	return "cpu-ref"
}

func (s *trantorServer) evaluateCall(ctx context.Context, req trantorclient.SyscallRequest, posture string) trantorclient.SyscallResponse {
	if posture == "" {
		posture = s.posture
	}
	rawArgs := req.Arguments
	if len(rawArgs) == 0 {
		rawArgs = []byte("{}")
	}
	call := &abi.ToolCall{
		Tool:    req.Tool,
		TraceID: req.TraceID,
		Args: abi.Ref{
			Kind:   abi.RefInline,
			Inline: rawArgs,
			Len:    int64(len(rawArgs)),
		},
	}
	v := s.adj.Adjudicate(ctx, call)
	wire := mapVerdict(v, posture)
	return trantorclient.SyscallResponse{
		Verdict: wire,
		TraceID: req.TraceID,
	}
}

func mapVerdict(v abi.Verdict, posture string) trantorclient.Verdict {
	kind := verdictKindString(v.Kind)
	reason := abi.ReasonName(v.Reason)
	by := v.By
	if v.Kind == abi.VerdictDefer {
		if posture == "default_open" {
			kind = "ALLOW"
			if by == "" {
				by = "trantor.default_open"
			}
		} else {
			kind = "DENY"
			if reason == "" || reason == "NONE" {
				reason = "FAIL_CLOSED_DEFER"
			}
			if by == "" {
				by = "trantor.fail_closed"
			}
		}
	}
	return trantorclient.Verdict{
		Kind:        kind,
		Reason:      reason,
		By:          by,
		Disposition: v.Disposition,
		Detail:      v.Meta,
	}
}

func verdictKindString(k abi.VerdictKind) string {
	switch k {
	case abi.VerdictAllow:
		return "ALLOW"
	case abi.VerdictDeny:
		return "DENY"
	case abi.VerdictTransform:
		return "TRANSFORM"
	case abi.VerdictQuarantine:
		return "QUARANTINE"
	case abi.VerdictRequireWitness:
		return "REQUIRE_WITNESS"
	default:
		return "DEFER"
	}
}

func (s *trantorServer) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		gatewayauth.WriteHealthProof(w, r, s.apiKey)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok":      true,
			"binary":  "trantor",
			"project": projectRepo,
			"backend": s.backendName,
			"posture": s.posture,
		})
	})
	keyProof := func(w http.ResponseWriter, r *http.Request) {
		gatewayauth.ServeKeyProof(w, r, s.apiKey)
	}
	mux.HandleFunc("/v1/trantor/key-proof", keyProof)
	if gatewayauth.KeyProofPath != "/v1/trantor/key-proof" {
		mux.HandleFunc(gatewayauth.KeyProofPath, keyProof)
	}

	adjudicateHandler := func(w http.ResponseWriter, r *http.Request) {
		if !s.authorize(w, r) {
			return
		}
		if r.Method != http.MethodPost {
			writeAPIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST required")
			return
		}
		var req trantorclient.SyscallRequest
		if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&req); err != nil {
			writeAPIError(w, http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
		resp := s.evaluateCall(r.Context(), req, s.posture)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}
	mux.HandleFunc("/v1/trantor/adjudicate", adjudicateHandler)

	admitHandler := func(w http.ResponseWriter, r *http.Request) {
		if !s.authorize(w, r) {
			return
		}
		if r.Method != http.MethodPost {
			writeAPIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST required")
			return
		}
		var req trantorclient.AdmitRequest
		if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&req); err != nil {
			writeAPIError(w, http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
		dist := cybermask.DistillToolOutput(s.vault, req.Tool, string(req.Result), cybermask.DefaultMaxInlineBytes, false)
		seq := s.seq.Add(1)
		s.mu.Lock()
		s.changes = append(s.changes, trantorclient.ChangeEvent{
			Kind:       "admit",
			Seq:        seq,
			Tool:       req.Tool,
			Witness:    req.Witness,
			WorldVer:   seq,
			TrustEpoch: s.trustEpoch.Load(),
		})
		s.mu.Unlock()
		resp := trantorclient.SyscallResponse{
			Verdict: trantorclient.Verdict{Kind: "ALLOW", By: "trantor.cybermask"},
			Result:  &trantorclient.ResultEnvelope{Status: "ok", Content: dist.AdmittedText},
			TraceID: req.TraceID,
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}
	mux.HandleFunc("/v1/trantor/admit", admitHandler)

	changesHandler := func(w http.ResponseWriter, r *http.Request) {
		if !s.authorize(w, r) {
			return
		}
		s.mu.Lock()
		events := append([]trantorclient.ChangeEvent(nil), s.changes...)
		s.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(trantorclient.ChangesResponse{
			Events: events,
			Cursor: s.seq.Load(),
		})
	}
	mux.HandleFunc("/v1/trantor/changes", changesHandler)

	revokeHandler := func(w http.ResponseWriter, r *http.Request) {
		if !s.authorize(w, r) {
			return
		}
		var body struct {
			Witness string `json:"witness"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body); err != nil {
			writeAPIError(w, http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
		epoch := s.trustEpoch.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(trantorclient.RevokeResponse{
			Witness:    body.Witness,
			Evicted:    0,
			TrustEpoch: epoch,
		})
	}
	mux.HandleFunc("/v1/trantor/revoke", revokeHandler)

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(trantorclient.ModelsResponse{
			Object: "list",
			Data:   []trantorclient.Model{{ID: "trantor-local", Object: "model", OwnedBy: "trantor"}},
		})
	})
	return mux
}

func (s *trantorServer) authorize(w http.ResponseWriter, r *http.Request) bool {
	if s.apiKey == "" {
		return true
	}
	if r.Header.Get("Authorization") != "Bearer "+s.apiKey {
		writeAPIError(w, http.StatusUnauthorized, "auth_error", "missing or invalid bearer token")
		return false
	}
	return true
}

func writeAPIError(w http.ResponseWriter, status int, typ, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]string{
			"type":    typ,
			"message": msg,
		},
	})
}

func runServe(stdout, stderr io.Writer, argv []string, unified bool) int {
	name := "trantor serve"
	if unified {
		name = "trantor up"
	}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", "127.0.0.1:8080", "listen address")
	backend := fs.String("backend", engine.EnvFirst("TRANTOR_BACKEND", "TRANTOR_BACKEND"), "compute backend name")
	posture := fs.String("posture", defaultGuardMode, "guard posture (fail_closed|default_open)")
	requireKeyEnv := fs.String("require-key-env", "", "env var holding bearer API key")
	dryRun := fs.Bool("dry-run", false, "print memory probe and model plan without downloading weights or serving")
	jsonOut := fs.Bool("json", false, "emit dry-run plan as JSON")
	memoryGiB := fs.Float64("memory-gib", 0, "override detected memory capacity in GiB")
	modelOverride := fs.String("model", "", "override auto-selected model tier or ref (e.g. 3B, 7B, 27B, 70B)")
	contextOverride := fs.Uint64("context", 0, "override auto-selected context budget tokens")
	kvPrecision := fs.String("kv-precision", "", "KV cache precision (fp32, fp16, bf16, q8_0, q4_0, nvfp4)")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if *dryRun {
		if fs.NArg() > 0 {
			fmt.Fprintf(stderr, "%s: unexpected positional arguments: %s\n", name, strings.Join(fs.Args(), " "))
			return 2
		}
		return runServeDryRun(stdout, stderr, dryRunConfig{
			Command:         name,
			Addr:            *addr,
			Backend:         *backend,
			Posture:         *posture,
			JSON:            *jsonOut,
			MemoryGiB:       *memoryGiB,
			ModelOverride:   *modelOverride,
			ContextOverride: *contextOverride,
			KVPrecision:     *kvPrecision,
		})
	}
	var apiKey string
	if envName := strings.TrimSpace(*requireKeyEnv); envName != "" {
		apiKey = strings.TrimSpace(os.Getenv(envName))
		if apiKey == "" {
			fmt.Fprintf(stderr, "%s: required key env %s is empty\n", name, envName)
			return 2
		}
	}
	ts := newTrantorServer(*backend, apiKey, *posture)
	srv := &http.Server{
		Addr:              *addr,
		Handler:           ts.handler(),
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
	fmt.Fprintf(stdout, "%s listening on %s (backend=%s posture=%s)\n", name, *addr, ts.backendName, ts.posture)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		fmt.Fprintf(stderr, "%s: %v\n", name, err)
		return 1
	}
	return 0
}

func runGuard(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor guard", flag.ContinueOnError)
	fs.SetOutput(stderr)
	posture := fs.String("posture", defaultGuardMode, "guard posture (fail_closed|default_open)")
	tool := fs.String("tool", "", "tool name to adjudicate")
	rawArgs := fs.String("args", "{}", "JSON arguments for the tool call")
	gatewayURL := fs.String("url", "", "optional remote Trantor gateway URL")
	jsonOut := fs.Bool("json", false, "emit JSON verdict")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	mode := strings.TrimSpace(*posture)
	if mode != "fail_closed" && mode != "default_open" {
		fmt.Fprintf(stderr, "trantor guard: invalid --posture %q (want fail_closed or default_open)\n", mode)
		return 2
	}
	if strings.TrimSpace(*tool) == "" {
		payload := map[string]any{
			"binary":          "trantor",
			"posture":         mode,
			"landlock_opt_in": guard.OptedIn(os.Getenv),
			"ready":           true,
		}
		if *jsonOut {
			_ = json.NewEncoder(stdout).Encode(payload)
			return 0
		}
		fmt.Fprintf(stdout, "trantor guard posture=%s landlock_opt_in=%t\n", mode, guard.OptedIn(os.Getenv))
		return 0
	}

	req := trantorclient.SyscallRequest{
		Tool:      *tool,
		Arguments: json.RawMessage(*rawArgs),
	}
	var resp *trantorclient.SyscallResponse
	if strings.TrimSpace(*gatewayURL) != "" {
		client := trantorclient.New(*gatewayURL)
		var err error
		resp, err = client.Adjudicate(context.Background(), req)
		if err != nil {
			if mode == "fail_closed" {
				resp = &trantorclient.SyscallResponse{
					Verdict: trantorclient.Verdict{
						Kind:   "DENY",
						Reason: "FAIL_CLOSED_GATEWAY_ERROR",
						By:     "trantor.guard",
					},
				}
			} else {
				fmt.Fprintf(stderr, "trantor guard: %v\n", err)
				return 1
			}
		}
	} else {
		ts := newTrantorServer("", "", mode)
		r := ts.evaluateCall(context.Background(), req, mode)
		resp = &r
	}

	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(resp)
	} else {
		fmt.Fprintf(stdout, "verdict=%s reason=%s by=%s posture=%s\n", resp.Verdict.Kind, resp.Verdict.Reason, resp.Verdict.By, mode)
	}
	if !resp.Verdict.Allowed() {
		return 3
	}
	return 0
}

func checkPathCollisions(pathEnv, selfPath string) pathCollisionReport {
	rep := pathCollisionReport{
		CurrentExecutable: selfPath,
		MatchesOnPath:     []string{},
	}
	candidates := []string{"trantor"}
	if runtime.GOOS == "windows" {
		candidates = []string{"trantor.exe", "trantor.cmd", "trantor.bat", "trantor"}
	}
	seen := map[string]struct{}{}
	for _, dir := range filepath.SplitList(pathEnv) {
		if dir == "" {
			continue
		}
		for _, name := range candidates {
			full := filepath.Join(dir, name)
			info, err := os.Stat(full)
			if err != nil || info.IsDir() {
				continue
			}
			clean := filepath.Clean(full)
			key := clean
			if runtime.GOOS == "windows" {
				key = strings.ToLower(clean)
			}
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			rep.MatchesOnPath = append(rep.MatchesOnPath, clean)
		}
	}
	if len(rep.MatchesOnPath) > 1 {
		rep.Collision = true
		rep.Warning = fmt.Sprintf("multiple trantor binaries found on PATH (%d); verify none belong to sashabogi/trantor", len(rep.MatchesOnPath))
	} else if len(rep.MatchesOnPath) == 1 && selfPath != "" {
		a := filepath.Clean(rep.MatchesOnPath[0])
		b := filepath.Clean(selfPath)
		if runtime.GOOS == "windows" {
			a = strings.ToLower(a)
			b = strings.ToLower(b)
		}
		if a != b && strings.HasPrefix(strings.ToLower(filepath.Base(b)), "trantor") {
			rep.Collision = true
			rep.Warning = fmt.Sprintf("PATH resolves trantor to %s instead of current binary %s; verify no sashabogi/trantor collision", rep.MatchesOnPath[0], selfPath)
		}
	}
	return rep
}

func runVersion(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor version", flag.ContinueOnError)
	fs.SetOutput(stderr)
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	selfPath, _ := os.Executable()
	pathCheck := checkPathCollisions(os.Getenv("PATH"), selfPath)
	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(map[string]any{
			"binary":           "trantor",
			"project":          projectRepo,
			"disambiguation":   disambiguationNote,
			"version":          version,
			"commit":           commit,
			"contract_version": enginekit.ContractVersion,
			"trace_schema":     traceabi.Schema,
			"path_check":       pathCheck,
		})
		return 0
	}
	fmt.Fprintf(stdout, "trantor %s (%s) — %s\n", version, commit, disambiguationNote)
	if pathCheck.Collision {
		fmt.Fprintf(stdout, "warning: %s\n", pathCheck.Warning)
	}
	return 0
}

func runDoctor(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor doctor", flag.ContinueOnError)
	fs.SetOutput(stderr)
	gatewayURL := fs.String("url", "", "optional gateway URL to health-check")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	selfPath, _ := os.Executable()
	pathCheck := checkPathCollisions(os.Getenv("PATH"), selfPath)
	rep := doctorReport{
		OK:               !pathCheck.Collision,
		Binary:           "trantor",
		Project:          projectRepo,
		Disambiguation:   disambiguationNote,
		Version:          version,
		DefaultGuardMode: defaultGuardMode,
		ContractVersion:  enginekit.ContractVersion,
		TraceSchema:      traceabi.Schema,
		Backend:          activeBackendName(""),
		Registered:       compute.Registered(),
		LandlockOptIn:    guard.OptedIn(os.Getenv),
		CybermaskInline:  cybermask.DefaultMaxInlineBytes,
		PathCheck:        pathCheck,
	}
	if strings.TrimSpace(*gatewayURL) != "" {
		c := trantorclient.New(*gatewayURL)
		if err := c.Health(context.Background()); err != nil {
			rep.GatewayHealth = "error: " + err.Error()
			rep.OK = false
		} else {
			rep.GatewayHealth = "ok"
		}
	}
	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(rep)
		return 0
	}
	fmt.Fprintf(stdout, "trantor doctor | project=%s | guard_default=%s | backend=%s\n", rep.Project, rep.DefaultGuardMode, rep.Backend)
	fmt.Fprintf(stdout, "disambiguation: %s\n", rep.Disambiguation)
	if rep.PathCheck.Collision {
		fmt.Fprintf(stdout, "PATH collision: %s\n", rep.PathCheck.Warning)
	} else {
		fmt.Fprintf(stdout, "PATH check: OK (matches=%d)\n", len(rep.PathCheck.MatchesOnPath))
	}
	if rep.GatewayHealth != "" {
		fmt.Fprintf(stdout, "gateway health: %s\n", rep.GatewayHealth)
	}
	return 0
}
