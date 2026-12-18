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
	"runtime/debug"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"

	"firstfoundation.si/trantor/internal/adjudicator"
	"firstfoundation.si/trantor/internal/agent"
	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/cybermask"
	"firstfoundation.si/trantor/internal/engine"
	"firstfoundation.si/trantor/internal/guard"
	"firstfoundation.si/trantor/internal/macfit"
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
	defaultGuardMode   = "default_open"
)

var (
	version = "dev"
	commit  = "unknown"
)

func resolvedCommit() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return resolveCommitFromBuildInfo(commit, nil)
	}
	return resolveCommitFromBuildInfo(commit, info)
}

func resolveCommitFromBuildInfo(base string, info *debug.BuildInfo) string {
	if base != "" && base != "unknown" {
		return base
	}
	if info == nil {
		return "unknown"
	}
	var rev string
	var modified bool
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			rev = strings.TrimSpace(s.Value)
		case "vcs.modified":
			modified = s.Value == "true"
		}
	}
	if rev == "" {
		return "unknown"
	}
	if len(rev) > 12 {
		rev = rev[:12]
	}
	if modified {
		rev += "+dirty"
	}
	return rev
}

type pathCollisionReport struct {
	CurrentExecutable string   `json:"current_executable,omitempty"`
	MatchesOnPath     []string `json:"matches_on_path"`
	Collision         bool     `json:"collision"`
	Warning           string   `json:"warning,omitempty"`
	Remediation       string   `json:"remediation,omitempty"`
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
	adj          *adjudicator.Adjudicator
	vault        *cybermask.SpanVault
	apiKey       string
	posture      string
	backendName  string
	guardEnabled bool
	mock         bool
	modelID      string
	plan         macfit.TurnkeyProfile
	planner      agent.Planner
	closer       func() error

	mu         sync.Mutex
	changes    []trantorclient.ChangeEvent
	seq        atomic.Uint64
	trustEpoch atomic.Uint64
	ready      atomic.Bool
	closeOnce  sync.Once
	closeErr   error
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
	fmt.Fprintln(w, "usage: trantor <serve|up|guard|version|doctor> [flags]")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Trantor — single-binary local AI inference runtime (default_open; opt-in --posture fail_closed).")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Commands:")
	fmt.Fprintln(w, "  serve     Start local OpenAI-compatible inference server (--dry-run probes hardware without downloading)")
	fmt.Fprintln(w, "  up        Start local inference + optional guard stack (--dry-run previews plan; default_open)")
	fmt.Fprintln(w, "  version   Print build version and check PATH for duplicate trantor binaries")
	fmt.Fprintln(w, "  doctor    Inspect runtime backend, single-binary PATH hygiene, and guard defaults")
	fmt.Fprintln(w, "  guard     Optional tool-call guard (default: default_open; --posture fail_closed for strict allowlist)")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Install rule: keep a single trantor binary on PATH in Go's bin dir ($(go env GOPATH)/bin).")
}

func newTrantorServer(backendName, apiKey, posture string) *trantorServer {
	return newTrantorServerWithConfig(serveServerConfig{
		BackendName:  backendName,
		APIKey:       apiKey,
		Posture:      posture,
		GuardEnabled: true,
		Mock:         true,
		ModelID:      "trantor-local",
	})
}

func newTrantorServerWithConfig(cfg serveServerConfig) *trantorServer {
	posture := cfg.Posture
	if posture == "" {
		posture = defaultGuardMode
	}
	backendName := cfg.BackendName
	if backendName == "" {
		backendName = activeBackendName("")
	}
	modelID := strings.TrimSpace(cfg.ModelID)
	if modelID == "" {
		modelID = "trantor-local"
	}
	planner := cfg.Planner
	if planner == nil {
		planner = newTrantorMockPlanner(modelID, backendName, posture, cfg.Plan)
	}
	adj := cfg.Adjudicator
	if adj == nil {
		adj = adjudicator.New(defaultPolicyForPosture(posture))
	}
	s := &trantorServer{
		adj:          adj,
		vault:        cybermask.NewSpanVault(),
		apiKey:       cfg.APIKey,
		posture:      posture,
		backendName:  backendName,
		guardEnabled: cfg.GuardEnabled,
		mock:         cfg.Mock,
		modelID:      modelID,
		plan:         cfg.Plan,
		planner:      planner,
		closer:       cfg.Closer,
	}
	s.trustEpoch.Store(1)
	s.ready.Store(true)
	return s
}

func (s *trantorServer) servedModelID() string {
	if s != nil && strings.TrimSpace(s.modelID) != "" {
		return s.modelID
	}
	return "trantor-local"
}

func (s *trantorServer) modeName() string {
	if s != nil && s.guardEnabled {
		return "up"
	}
	return "serve"
}

func (s *trantorServer) close() error {
	if s == nil {
		return nil
	}
	s.closeOnce.Do(func() {
		if s.closer != nil {
			s.closeErr = s.closer()
		}
	})
	return s.closeErr
}

func defaultPolicyForPosture(posture string) adjudicator.Policy {
	var p adjudicator.Policy
	if posture == "default_open" {
		p = adjudicator.DefaultPolicy()
		p.Posture = adjudicator.PostureDefaultOpen
	} else {
		p.Posture = adjudicator.PostureFailClosed
	}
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
			"ok":            s.ready.Load(),
			"ready":         s.ready.Load(),
			"binary":        "trantor",
			"project":       projectRepo,
			"mode":          s.modeName(),
			"backend":       s.backendName,
			"model":         s.servedModelID(),
			"mock":          s.mock,
			"guard_enabled": s.guardEnabled,
			"posture":       s.posture,
		})
	})
	mux.HandleFunc("/readyz", s.handleReadyz)
	keyProof := func(w http.ResponseWriter, r *http.Request) {
		gatewayauth.ServeKeyProof(w, r, s.apiKey)
	}
	mux.HandleFunc("/v1/trantor/key-proof", keyProof)
	if gatewayauth.KeyProofPath != "/v1/trantor/key-proof" {
		mux.HandleFunc(gatewayauth.KeyProofPath, keyProof)
	}

	if s.guardEnabled {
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
	}

	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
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
	stdio := fs.Bool("stdio", false, "serve MCP over stdin/stdout (newline-delimited JSON-RPC) instead of HTTP")
	policyPath := fs.String("policy", "", "policy JSON path for adjudication (optional)")
	sessionState := fs.String("session-state", "", "Trantor session-state snapshot path (default: user config dir/trantor/session-state.snap; \"off\" disables)")
	backend := fs.String("backend", engine.EnvFirst("TRANTOR_BACKEND", "TRANTOR_BACKEND"), "compute backend name")
	posture := fs.String("posture", defaultGuardMode, "optional guard posture (default_open|fail_closed)")
	requireKeyEnv := fs.String("require-key-env", "", "env var holding bearer API key")
	dryRun := fs.Bool("dry-run", false, "print memory probe and model plan without downloading weights or serving")
	mock := fs.Bool("mock", false, "serve offline deterministic completions without downloading weights or loading a model")
	jsonOut := fs.Bool("json", false, "emit dry-run plan as JSON")
	memoryGiB := fs.Float64("memory-gib", 0, "override detected memory capacity in GiB")
	modelOverride := fs.String("model", "", "override auto-selected model tier or ref (e.g. 3B, 7B, 27B, 70B)")
	ggufPath := fs.String("gguf", "", "alias for --model pointing to a local GGUF file")
	contextOverride := fs.Uint64("context", 0, "override auto-selected context budget tokens")
	kvPrecision := fs.String("kv-precision", "", "KV cache precision (fp32, fp16, bf16, q8_0, q4_0, nvfp4)")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "%s: unexpected positional arguments: %s\n", name, strings.Join(fs.Args(), " "))
		return 2
	}
	postureMode := strings.TrimSpace(*posture)
	if postureMode == "" {
		postureMode = defaultGuardMode
	}
	if postureMode != "fail_closed" && postureMode != "default_open" {
		fmt.Fprintf(stderr, "%s: invalid --posture %q (want fail_closed or default_open)\n", name, postureMode)
		return 2
	}
	if *stdio {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		return runServeStdio(ctx, os.Stdin, stdout, stderr, *policyPath, postureMode, *sessionState, true)
	}
	resolvedModel := strings.TrimSpace(*modelOverride)
	resolvedGGUF := strings.TrimSpace(*ggufPath)
	if resolvedModel != "" && resolvedGGUF != "" && resolvedModel != resolvedGGUF {
		fmt.Fprintf(stderr, "%s: cannot specify both --model and --gguf with different values\n", name)
		return 2
	}
	if resolvedModel == "" && resolvedGGUF != "" {
		resolvedModel = resolvedGGUF
	}
	if *dryRun {
		return runServeDryRun(stdout, stderr, dryRunConfig{
			Command:         name,
			Addr:            *addr,
			Backend:         *backend,
			Posture:         postureMode,
			JSON:            *jsonOut,
			MemoryGiB:       *memoryGiB,
			ModelOverride:   resolvedModel,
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
	return runServeLive(stdout, stderr, serveRunConfig{
		Command:         name,
		Unified:         unified,
		Mock:            *mock,
		Addr:            *addr,
		Backend:         *backend,
		Posture:         postureMode,
		PolicyPath:      *policyPath,
		APIKey:          apiKey,
		MemoryGiB:       *memoryGiB,
		ModelOverride:   resolvedModel,
		ContextOverride: *contextOverride,
		KVPrecision:     *kvPrecision,
	})
}

func runGuard(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor guard", flag.ContinueOnError)
	fs.SetOutput(stderr)
	posture := fs.String("posture", defaultGuardMode, "guard posture: default_open (default) or fail_closed")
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
		rep.Remediation = pathCollisionRemediation(rep.MatchesOnPath)
	} else if len(rep.MatchesOnPath) == 1 && selfPath != "" {
		a := filepath.Clean(rep.MatchesOnPath[0])
		b := filepath.Clean(selfPath)
		if runtime.GOOS == "windows" {
			a = strings.ToLower(a)
			b = strings.ToLower(b)
		}
		if a != b && strings.HasPrefix(strings.ToLower(filepath.Base(b)), "trantor") {
			same := false
			if fiA, errA := os.Stat(rep.MatchesOnPath[0]); errA == nil {
				if fiB, errB := os.Stat(selfPath); errB == nil && os.SameFile(fiA, fiB) {
					same = true
				}
			}
			if !same {
				rep.Collision = true
				rep.Warning = fmt.Sprintf("PATH resolves trantor to %s instead of current binary %s; verify no sashabogi/trantor collision", rep.MatchesOnPath[0], selfPath)
				rep.Remediation = fmt.Sprintf("invoke the installed binary at %s or reinstall cleanly via make install-trantor", rep.MatchesOnPath[0])
			}
		}
	}
	return rep
}

func pathCollisionRemediation(matches []string) string {
	if len(matches) <= 1 {
		return ""
	}
	keep := matches[0]
	for _, m := range matches {
		norm := filepath.ToSlash(strings.ToLower(filepath.Dir(m)))
		if strings.HasSuffix(norm, "/go/bin") {
			keep = m
			break
		}
	}
	var dups []string
	for _, m := range matches {
		if m != keep {
			dups = append(dups, m)
		}
	}
	return fmt.Sprintf("keep single Go-installed binary %s and remove duplicate(s): %s", keep, strings.Join(dups, ", "))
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
	buildCommit := resolvedCommit()
	if *jsonOut {
		_ = json.NewEncoder(stdout).Encode(map[string]any{
			"binary":           "trantor",
			"project":          projectRepo,
			"disambiguation":   disambiguationNote,
			"version":          version,
			"commit":           buildCommit,
			"contract_version": enginekit.ContractVersion,
			"trace_schema":     traceabi.Schema,
			"path_check":       pathCheck,
		})
		return 0
	}
	fmt.Fprintf(stdout, "trantor %s (%s) — %s\n", version, buildCommit, disambiguationNote)
	if pathCheck.Collision {
		fmt.Fprintf(stdout, "warning: %s\n", pathCheck.Warning)
		if pathCheck.Remediation != "" {
			fmt.Fprintf(stdout, "remediation: %s\n", pathCheck.Remediation)
		}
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
		if rep.PathCheck.Remediation != "" {
			fmt.Fprintf(stdout, "PATH remediation: %s\n", rep.PathCheck.Remediation)
		}
	} else {
		fmt.Fprintf(stdout, "PATH check: OK (matches=%d)\n", len(rep.PathCheck.MatchesOnPath))
	}
	if rep.GatewayHealth != "" {
		fmt.Fprintf(stdout, "gateway health: %s\n", rep.GatewayHealth)
	}
	return 0
}
