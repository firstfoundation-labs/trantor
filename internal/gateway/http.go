package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/agent"
	"firstfoundation.si/trantor/internal/cacheobs"
	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/pkg/deploykit/probe"
	"firstfoundation.si/trantor/pkg/enginekit"
	"firstfoundation.si/trantor/pkg/gatewayauth"
)

const maxBody = 4 << 20

const maxTokenizeBody = 1 << 20

const (
	healthAuthChallengeHeader = "X-Trantor-Auth-Challenge"
	healthAuthProofHeader     = "X-Trantor-Auth-Proof"
	healthAuthProofDomain     = "trantor-health-v1\x00"
	healthAuthNonceBytes      = 32
)

type nativePromptEncoder interface {
	EncodePrompt(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (agent.PromptEncoding, error)
}

const (
	// HeaderNativeCohortID names the coordinator cohort that served the turn.
	HeaderNativeCohortID = "x-trantor-native-cohort-id"
	// HeaderNativeCohortSize names the coordinator membership of that cohort.
	HeaderNativeCohortSize = "x-trantor-native-cohort-size"
	// HeaderNativeSharedPanels names how many panels the cohort shared.
	HeaderNativeSharedPanels = "x-trantor-native-shared-panels"
)

const maxTranscriptBody = 32 << 20

type gatewayRoute struct {
	pattern string
	handler http.HandlerFunc
}

func (s *Server) routeTable() []gatewayRoute {
	return []gatewayRoute{
		{"/v1/trantor/features", s.handleFeatures},
		{"/v1/trantor/features/proof", s.handleFeatureProof},
		{"/v1/trantor/tokenize", s.handleFakTokenize},
		{"/", s.handleHome},
		// A2A Agent-to-Agent protocol surface (#1019).
		{"/a2a/v1/messages", s.handleA2ASendMessage},
		{"/a2a/v1/tasks", s.handleA2AListTasks},
		{"/a2a/v1/agent-card", s.handleA2AGetExtendedAgentCard},
		// /a2a/v1/tasks/{id} subtree: GET reads one task, POST /cancel cancels it.
		{"/a2a/v1/tasks/", s.handleA2ATask},
		// OpenAI-compatible surface.
		{"/v1/chat/completions", s.handleChatCompletions},
		{"/v1/completions", s.handleCompletions},
		{"/v1/responses", s.handleResponses},
		{"/v1/responses/", s.handleResponsesRetrieve},
		{"/v1/embeddings", s.handleEmbeddings},
		{"/v1/moderations", s.handleModerations},
		{"/v1/decisions", s.handleDecisions},
		// Anthropic Messages surface.
		{"/v1/messages", s.handleAnthropicMessages},
		{"/v1/messages/count_tokens", s.handleAnthropicCountTokens},
		// Native Gemini generateContent surface (/v1beta/models/{model}:{method}).
		{"/v1beta/", s.handleGeminiGenerateContent},
		// trantor-native surface â€” one POST, one verdict.
		{"/v1/trantor/syscall", s.handleFakSyscall},
		{"/v1/trantor/adjudicate", s.handleFakAdjudicate},
		{"/v1/trantor/admit", s.handleFakAdmit},
		{"/v1/trantor/changes", s.handleFakChanges},
		{"/v1/trantor/events", s.handleFakEvents},
		{"/v1/trantor/mcp", s.handleFakControlMCP},
		{"/v1/trantor/vcache/score", s.handleFakVCacheScore},
		{"/v1/trantor/vcache/actions", s.handleFakVCacheActions},
		{"/v1/trantor/usage/cache-alignment", s.handleFakUsageCacheAlignment},
		{"/v1/trantor/usage/ledger", s.handleFakUsageLedger},
		{"/v1/trantor/session-audit/actions", s.handleFakSessionAuditActions},
		{"/v1/trantor/ctxvalue", s.handleFakCtxValue},
		{"/v1/trantor/revoke", s.handleFakRevoke},
		{"/v1/trantor/context/change", s.handleFakContextChange},
		// Tier 0 hot-swap control plane: dynamic scalar configuration table (#10867).
		{"/v1/control/config", s.handleControlConfig},
		{"/v1/trantor/control/config", s.handleControlConfig},
		// Shift-left dry-run validation, relational invariants, and canary auto-rollback (#10869).
		{"/v1/control/apply", s.handleControlApply},
		{"/v1/trantor/control/apply", s.handleControlApply},
		{"/v1/control/events", s.handleControlEvents},
		{"/v1/trantor/control/events", s.handleControlEvents},
		{"/v1/control/telemetry", s.handleControlTelemetry},
		{"/v1/trantor/control/telemetry", s.handleControlTelemetry},
		{"/v1/control/keyset", s.handleControlKeyset},
		{"/v1/trantor/control/keyset", s.handleControlKeyset},
		{"/v1/trantor/control/directives", s.handleControlDirectives},
		{"/v1/trantor/control/directives/", s.handleControlDirectives},
		{"/v1/trantor/policy", s.handleFakPolicyObserve},
		{"/v1/trantor/policy/reload", s.handleFakPolicyReload},
		{"/v1/trantor/policy/rollback", s.handleFakPolicyRollback},
		{"/v1/trantor/cache/posture", s.handleFakCachePosture},
		{"/v1/trantor/route/reload", s.handleFakRouteReload},
		{"/v1/trantor/kv/reload", s.handleFakKVReload},
		{"/v1/trantor/components", s.handleFakComponents},
		{"/v1/trantor/components/reload", s.requireLiveComputeHotSwap(s.handleFakComponentsReload)},
		{"/v1/trantor/components/rollback", s.requireLiveComputeHotSwap(s.handleFakComponentsRollback)},
		{"/v1/trantor/trace/reset", s.handleFakTraceReset},
		{"/v1/trantor/trace/", s.handleFakTraceObserve},
		{"/v1/trantor/discovery/", s.handleFakSessionDiscovery},
		{"/v1/trantor/session/changes", s.handleFakSessionChanges},
		{"/v1/trantor/session/", s.handleFakSession},
		{"/v1/trantor/sessions", s.handleFakSessions},
		{"/v1/trantor/observation", s.handleFakObservation},
		{"/v1/trantor/observation/requests", s.handleFakObservationRequests},
		{"/v1/trantor/observation/engine", s.handleFakObservationEngine},
		{"/v1/trantor/perf/recent", s.handleFakPerfRecent},
		{"/v1/trantor/perf/phases", s.handleFakPerfPhases},
		{"/v1/trantor/fleet", s.handleFakFleet},
		{"/v1/trantor/capacity/tiers", s.handleFakCapacityTiers},
		{"/v1/trantor/tasks", s.handleFakTasks},
		{"/v1/trantor/sharedtask/", s.handleFakSharedTask},
		{"/v1/trantor/agent/sessions", s.handleFakAgentSessions},
		{"/v1/trantor/loops", s.handleFakLoops},
		{"/v1/trantor/account/rehome", s.handleFakAccountRehome},
		{"/v1/router/status", s.handleRouterStatus},
		{"/v1/models", s.handleModels},
		{"/v1/leases", s.handleLeases},
		{"/v1/leases/", s.handleLeaseWrite},
		{"/v1/sessions", s.handleLeaseSessions},
		// MCP-over-HTTP, operational endpoints.
		{"/mcp", s.handleAuthenticatedMCPHTTP},
		{gatewayauth.KeyProofPath, s.handleKeyProof},
		{"/healthz", s.handleHealthWithAuthProof},
		{"/health", s.handleHealthWithAuthProof},
		{"/v1/health", s.handleHealthWithAuthProof},
		{"/metrics", s.handleMetrics},
		{"/props", s.handleProps},
		{"/slots", s.handleSlots},
		{"/v1/serve/status", s.handleServeStatus},
		{"/debug/vars", s.handleDebugVars},
		{"/debug/guard-audit", handleGuardAuditDebug},
	}
}

func isControlDirectivePath(path string) bool {
	return path == durableControlDirectivePath || strings.HasPrefix(path, durableControlDirectivePath+"/")
}

func (s *Server) handleControlDirectives(w http.ResponseWriter, r *http.Request) {
	if s.controlIngress == nil || (s.requireKey == "" && s.activeKeyset() == nil) {
		writeControlReceipt(w, http.StatusServiceUnavailable,
			rejectedControlReceipt(ControlDirective{}, "unavailable", "journal_unavailable"))
		return
	}
	s.controlIngress.ServeHTTP(w, r)
}

func (s *Server) handleKeyProof(w http.ResponseWriter, r *http.Request) {
	gatewayauth.ServeKeyProof(w, r, s.requireKey)
}

func (s *Server) handleHealthWithAuthProof(w http.ResponseWriter, r *http.Request) {
	gatewayauth.WriteHealthProof(w, r, s.requireKey)
	s.handleHealth(w, r)
}

func isV41ComputeMutatingPath(path string) bool {
	switch path {
	case "/v1/trantor/v41/components/reload",
		"/v1/trantor/v41/components/reload-batch",
		"/v1/trantor/v41/components/rollback":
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

func (s *Server) requireLiveComputeHotSwap(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap() {
			writeProdLockedComputeHotSwapError(w)
			return
		}
		next(w, r)
	}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	for _, rt := range s.routeTable() {
		mux.HandleFunc(rt.pattern, rt.handler)
	}
	if err := probe.Mount(mux, probe.Hooks{Ready: s.handleReady, Version: probe.SelfVersion}); err != nil {
		panic("gateway: mount probe routes: " + err.Error())
	}
	mux.HandleFunc("/v1/trantor/arms", s.handleFakArms)
	mux.HandleFunc("/v1/trantor/arms/traffic", s.handleFakArmsTraffic)
	mux.HandleFunc("/v1/trantor/arms/lease", s.handleFakArmsLease)
	mux.HandleFunc("/v1/trantor/arms/limits", s.handleFakArmsLimits)
	mux.HandleFunc("/a2a/v1/director/digest", s.handleA2AGetDirectorDigest)
	mux.HandleFunc("/v1/control/capabilities", s.handleControlCapabilities)
	mux.HandleFunc("/v1/trantor/control/capabilities", s.handleControlCapabilities)
	mux.HandleFunc("/v1/control/grammar", s.handleControlGrammar)
	mux.HandleFunc("/v1/trantor/control/grammar", s.handleControlGrammar)
	mux.HandleFunc("/v1/control/grammar/rollback", s.handleControlGrammarRollback)
	mux.HandleFunc("/v1/trantor/control/grammar/rollback", s.handleControlGrammarRollback)
	mux.HandleFunc("/v1/control/checkpoint/export", s.handleControlCheckpointExport)
	mux.HandleFunc("/v1/trantor/control/checkpoint/export", s.handleControlCheckpointExport)
	mux.HandleFunc("/v1/control/checkpoint/import", s.handleControlCheckpointImport)
	mux.HandleFunc("/v1/trantor/control/checkpoint/import", s.handleControlCheckpointImport)
	v41Mux := http.NewServeMux()
	compute.RegisterV41HotReloadRoutes(v41Mux)
	mux.Handle("/v1/trantor/v41/", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap() && isV41ComputeMutatingPath(r.URL.Path) {
			writeProdLockedComputeHotSwapError(w)
			return
		}
		v41Mux.ServeHTTP(w, r)
	}))
	if s.richDashboards != nil && s.richDashboards.proxyGrafana && s.richDashboards.proxy != nil {
		prefix := s.richDashboards.proxyPrefix
		if prefix == "" {
			prefix = "/grafana"
		}
		prefix = "/" + strings.Trim(prefix, "/")
		mux.Handle(prefix+"/", s.richDashboards.proxy)
	}
	return s.withFeatureActivations(s.withMetrics(s.withAuth(s.withNativeFeatureProof(mux))))
}

func (s *Server) ListenAndServe(ctx context.Context, addr string) error {
	if s.requireKey == "" && !loopbackOnly(addr) {
		s.logf("WARNING: binding %s with NO --require-key set â€” the kernel gateway is exposed without authentication", addr)
	}
	tBind := time.Now()
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	s.startup.phase("listener-bind", time.Since(tBind))
	return s.Serve(ctx, ln)
}

func (s *Server) Serve(ctx context.Context, ln net.Listener) error {
	return s.ServeWrapped(ctx, ln, nil)
}

// ServeWrapped is Serve with an optional handler decorator. The decorated
// handler still runs through the gateway's own lifecycle (MarkReady, background
// loops, drain on shutdown), so /readyz reflects real startup state. wrap may
// be nil to serve the gateway handler unchanged.
func (s *Server) ServeWrapped(ctx context.Context, ln net.Listener, wrap func(http.Handler) http.Handler) error {
	handler := s.Handler()
	if wrap != nil {
		handler = wrap(handler)
	}
	writeTimeout := durEnv("TRANTOR_HTTP_WRITE_TIMEOUT_S", serveWriteTimeoutDefault(plannerKind(s.planner)))
	drainTimeout := s.httpDrainTimeout
	if drainTimeout <= 0 {
		drainTimeout = defaultHTTPDrainTimeout(writeTimeout)
	}
	if a := ln.Addr(); a != nil {
		addr := a.String()
		s.boundAddr.Store(&addr)
	}
	hs := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       durEnv("TRANTOR_HTTP_READ_TIMEOUT_S", 30*time.Second),
		WriteTimeout:      writeTimeout,
		IdleTimeout:       durEnv("TRANTOR_HTTP_IDLE_TIMEOUT_S", 120*time.Second),
		ErrorLog:          log.New(logfWriter{logf: s.logf}, "", 0),
	}
	if s.richDashboards != nil {
		defer s.richDashboards.close()
	}
	s.metrics.setHTTPWriteTimeout(hs.WriteTimeout)
	errc := make(chan error, 1)
	go func() { errc <- hs.Serve(nodelayListener(ln)) }()
	s.MarkReady()
	s.startLoops(ctx)
	if s.logf != nil {
		s.logf("trantor gateway listening on http://%s (planner=%s engine=%s model=%s vdso=%v auth=%v)",
			ln.Addr(), plannerKind(s.planner), s.engineID, s.model, s.k.VDSOEnabled(), s.requireKey != "")
		if !s.warmup.pending() {
			s.logf("[READY] trantor gateway is ready to accept requests on http://%s", ln.Addr())
		}
		s.logf("trantor cache: %s", cacheBootSummary(cacheobs.Default.Snapshot()))
	}
	select {
	case <-ctx.Done():
		s.stopping.Store(true)
		if s.logf != nil {
			var inflight int64
			if s.metrics != nil {
				inflight = atomic.LoadInt64(&s.metrics.inflight)
			}
			s.logf("trantor gateway shutdown: drain_timeout=%s inflight_requests=%d", drainTimeout, inflight)
		}
		s.stopLoops()
		shctx, cancel := context.WithTimeout(context.Background(), drainTimeout)
		defer cancel()
		return hs.Shutdown(shctx)
	case err := <-errc:
		return err
	}
}

func defaultHTTPDrainTimeout(writeTimeout time.Duration) time.Duration {
	if writeTimeout <= 0 {
		return 120 * time.Second
	}
	return writeTimeout + 10*time.Second
}

func parseHTTPDrainTimeout(raw string, def time.Duration) time.Duration {
	n, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || n <= 0 || n > int64((1<<63-1)/time.Second) {
		return def
	}
	return time.Duration(n) * time.Second
}

type logfWriter struct {
	logf func(format string, args ...any)
}

func (w logfWriter) Write(p []byte) (int, error) {
	if w.logf != nil {
		w.logf("%s", strings.TrimRight(string(p), "\n"))
	}
	return len(p), nil
}

func cacheBootSummary(s cacheobs.Stats) string {
	if s.Turns == 0 {
		return "idle â€” realized KV-prefix reuse appears here per in-kernel turn (scrape /metrics trantor_gateway_kv_prefix_* for the full family)"
	}
	return fmt.Sprintf("reuse %.0f%% (saved=%d tok) over %d turns (frozen=%d partial=%d cold=%d) â€” WITNESSED, by=vdso",
		s.ReuseRatio*100, s.ReusedTokens, s.Turns, s.FrozenTurns, s.PartialTurns, s.ColdTurns)
}

func nodelayListener(ln net.Listener) net.Listener {
	return &noDelayTCPListener{Listener: ln}
}

type noDelayTCPListener struct {
	net.Listener
}

// Accept returns the next connection from the wrapped listener with Nagle disabled (TCP_NODELAY) on any *net.TCPConn, best-effort.
func (l *noDelayTCPListener) Accept() (net.Conn, error) {
	c, err := l.Listener.Accept()
	if err != nil {
		return c, err
	}
	if tc, ok := c.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}
	return c, nil
}

func (s *Server) decodeSyscall(w http.ResponseWriter, r *http.Request) (SyscallRequest, bool) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use POST")
		return SyscallRequest{}, false
	}
	var req SyscallRequest
	if !decodeRequestBody(w, r, &req) {
		return SyscallRequest{}, false
	}
	req.TraceID = s.useHTTPTrace(w, r, req.TraceID)
	return req, true
}

func (s *Server) handleFakTokenize(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	encoder, ok := s.planner.(nativePromptEncoder)
	if !ok {
		writeErr(w, http.StatusNotImplemented, "native prompt encoding unavailable")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, maxTokenizeBody)
	decoder := json.NewDecoder(r.Body)
	var req ChatRequest
	if err := decoder.Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return
	}
	normalizeChatMaxTokens(&req)
	var trailing any
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			err = errors.New("multiple JSON values")
		}
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return
	}

	servedModel := strings.TrimSpace(s.model)
	if requested := strings.TrimSpace(req.Model); requested != "" && !sameServedModel(requested, servedModel) {
		writeErrCode(w, http.StatusBadRequest, "model_mismatch", "requested model does not match the loaded native model")
		return
	}
	encoding, err := encoder.EncodePrompt(r.Context(), req.Messages, req.Tools, nativeTokenizeSampleOpts(req)...)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "native prompt encoding failed")
		return
	}
	if strings.TrimSpace(encoding.ModelID) != servedModel {
		writeErr(w, http.StatusInternalServerError, "native prompt encoding model identity mismatch")
		return
	}
	writeJSON(w, http.StatusOK, encoding)
}

func nativeTokenizeSampleOpts(req ChatRequest) []agent.SampleOpt {
	return []agent.SampleOpt{
		agent.WithModel(req.Model),
		agent.WithMaxTokens(req.MaxTokens),
		agent.WithTemperature(req.Temperature),
		agent.WithTopP(req.TopP),
		agent.WithStop(normalizeStop(req.Stop)),
		agent.WithResponseFormat(req.ResponseFormat),
		agent.WithToolChoice(req.ToolChoice),
		agent.WithLogitBias(req.LogitBias),
		agent.WithGuidedDecode(req.GuidedDecodeFields()),
		agent.WithFrequencyPenalty(req.FrequencyPenalty),
		agent.WithPresencePenalty(req.PresencePenalty),
		agent.WithReasoningEffort(req.ReasoningEffort),
		agent.WithMultimodalMode(req.DeclaredMultimodalMode()),
	}
}
