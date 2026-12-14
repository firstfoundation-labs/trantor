package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"firstfoundation.si/trantor/internal/adjudicator"
	"firstfoundation.si/trantor/internal/agent"
	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/gateway"
	"firstfoundation.si/trantor/internal/ggufload"
	"firstfoundation.si/trantor/internal/hfhub"
	"firstfoundation.si/trantor/internal/macfit"
	"firstfoundation.si/trantor/internal/metalgemm"
	"firstfoundation.si/trantor/internal/model"
	"firstfoundation.si/trantor/internal/modelengine"
	"firstfoundation.si/trantor/internal/modelreg"
	"firstfoundation.si/trantor/internal/pathutil"
	"firstfoundation.si/trantor/internal/policy"
	"firstfoundation.si/trantor/internal/tokenizer"
	"firstfoundation.si/trantor/pkg/trantorclient"
)

const (
	defaultChatMaxOutputTokens = 1024
	maxChatRequestBodyBytes    = 4 << 20
)

type serveRunConfig struct {
	Command         string
	Unified         bool
	Mock            bool
	Addr            string
	Backend         string
	Posture         string
	PolicyPath      string
	APIKey          string
	MemoryGiB       float64
	ModelOverride   string
	ContextOverride uint64
	KVPrecision     string
}

type serveServerConfig struct {
	BackendName  string
	APIKey       string
	Posture      string
	GuardEnabled bool
	Mock         bool
	ModelID      string
	Plan         macfit.TurnkeyProfile
	Planner      agent.Planner
	Adjudicator  *adjudicator.Adjudicator
	Closer       func() error
}

// Test seams for live serving startup, artifact fetch, and engine load.
var (
	serveListenFn        = net.Listen
	serveResolveBackend  = resolveServeComputeBackend
	serveFetchArtifactFn = fetchServeModelArtifact
	serveLoadEngineFn    = loadInKernelModelAndPlanner
)

func runServeLive(stdout, stderr io.Writer, cfg serveRunConfig) int {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return runServeLiveWithContext(ctx, stdout, stderr, cfg)
}

func runServeLiveWithContext(ctx context.Context, stdout, stderr io.Writer, cfg serveRunConfig) int {
	ts, code, err := prepareServeServer(ctx, cfg, stderr)
	if err != nil {
		fmt.Fprintf(stderr, "%s: %v\n", cfg.Command, err)
		return code
	}
	defer func() {
		_ = ts.close()
	}()

	ln, err := serveListenFn("tcp", cfg.Addr)
	if err != nil {
		fmt.Fprintf(stderr, "%s: listen %s: %v\n", cfg.Command, cfg.Addr, err)
		return 1
	}
	boundAddr := ln.Addr().String()

	srv := &http.Server{
		Handler:           ts.handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Serve(ln)
	}()

	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()

	printServeReadyBanner(stdout, cfg.Command, boundAddr, ts)
	if f, ok := stdout.(*os.File); ok {
		_ = f.Sync()
	}

	if err := <-errCh; err != nil && !errors.Is(err, http.ErrServerClosed) {
		fmt.Fprintf(stderr, "%s: %v\n", cfg.Command, err)
		return 1
	}
	return 0
}

func prepareServeServer(ctx context.Context, cfg serveRunConfig, progress io.Writer) (*trantorServer, int, error) {
	rep, code, err := buildServeDryRunReport(dryRunConfig{
		Command:         cfg.Command,
		Addr:            cfg.Addr,
		Backend:         cfg.Backend,
		Posture:         cfg.Posture,
		MemoryGiB:       cfg.MemoryGiB,
		ModelOverride:   cfg.ModelOverride,
		ContextOverride: cfg.ContextOverride,
		KVPrecision:     cfg.KVPrecision,
	})
	if err != nil {
		return nil, code, err
	}

	backendName, backend, metal, err := serveResolveBackend(cfg.Backend)
	if err != nil {
		return nil, 2, err
	}

	modelID := strings.TrimSpace(rep.Plan.Tier.ModelID)
	if modelID == "" {
		modelID = strings.TrimSpace(rep.ModelRef)
	}
	if modelID == "" {
		modelID = "trantor-local"
	}

	var adj *adjudicator.Adjudicator
	if p := strings.TrimSpace(cfg.PolicyPath); p != "" {
		rt, err := policy.LoadRuntime(p)
		if err != nil {
			return nil, 1, fmt.Errorf("load policy %s: %w", p, err)
		}
		adj = adjudicator.New(rt.Adjudicator)
	}

	if cfg.Mock {
		planner := newTrantorMockPlanner(modelID, backendName, rep.Posture, rep.Plan)
		ts := newTrantorServerWithConfig(serveServerConfig{
			BackendName:  backendName,
			APIKey:       cfg.APIKey,
			Posture:      rep.Posture,
			GuardEnabled: cfg.Unified,
			Mock:         true,
			ModelID:      modelID,
			Plan:         rep.Plan,
			Planner:      planner,
			Adjudicator:  adj,
		})
		return ts, 0, nil
	}

	localPath, err := serveFetchArtifactFn(ctx, rep, progress)
	if err != nil {
		return nil, 1, err
	}

	planner, closer, err := serveLoadEngineFn(ctx, localPath, modelID, rep.Plan, backend, metal, cfg.KVPrecision, progress)
	if err != nil {
		return nil, 1, err
	}

	ts := newTrantorServerWithConfig(serveServerConfig{
		BackendName:  backendName,
		APIKey:       cfg.APIKey,
		Posture:      rep.Posture,
		GuardEnabled: cfg.Unified,
		Mock:         false,
		ModelID:      modelID,
		Plan:         rep.Plan,
		Planner:      planner,
		Adjudicator:  adj,
		Closer:       closer,
	})
	return ts, 0, nil
}

func printServeReadyBanner(w io.Writer, cmdName, boundAddr string, s *trantorServer) {
	modeLabel := "live"
	if s.mock {
		modeLabel = "mock"
	}
	fmt.Fprintf(w, "%s listening on http://%s (mode=%s model=%s backend=%s",
		cmdName, boundAddr, modeLabel, s.servedModelID(), s.backendName)
	if s.guardEnabled {
		fmt.Fprintf(w, " posture=%s", s.posture)
	}
	fmt.Fprintln(w, ")")
	fmt.Fprintf(w, "  OpenAI API : http://%s/v1/chat/completions\n", boundAddr)
	fmt.Fprintf(w, "  Models     : http://%s/v1/models\n", boundAddr)
	if s.guardEnabled {
		fmt.Fprintf(w, "  Guard API  : http://%s/v1/trantor/adjudicate (posture=%s)\n", boundAddr, s.posture)
	}
	fmt.Fprintf(w, "  Health     : http://%s/healthz\n", boundAddr)
}

func fetchServeModelArtifact(ctx context.Context, rep serveDryRunReport, progress io.Writer) (string, error) {
	uri := strings.TrimSpace(rep.ResolvedURI)
	if uri == "" {
		uri = strings.TrimSpace(rep.ModelRef)
	}
	if uri == "" {
		return "", errors.New("no model reference resolved")
	}

	if hfhub.IsURI(uri) {
		if local, ok := modelreg.LocalMacDefaultArtifact(uri); ok {
			if err := modelreg.VerifyLocalArtifact(uri, local); err != nil {
				return "", err
			}
			if progress != nil {
				fmt.Fprintf(progress, "using local model copy: %s\n", local)
			}
			fetchCompanionsBestEffort(ctx, uri, local, progress)
			return local, nil
		}
		if rep.ArtifactOnDisk && rep.ArtifactLocalPath != "" {
			if _, pinned := modelreg.PinnedArtifact(uri); pinned {
				if err := modelreg.VerifyLocalArtifact(uri, rep.ArtifactLocalPath); err != nil {
					return "", err
				}
				if progress != nil {
					fmt.Fprintf(progress, "using cached verified model: %s\n", rep.ArtifactLocalPath)
				}
				fetchCompanionsBestEffort(ctx, uri, rep.ArtifactLocalPath, progress)
				return rep.ArtifactLocalPath, nil
			}
		}
		if progress != nil {
			fmt.Fprintf(progress, "fetching model artifact %s...\n", uri)
		}
		resolved, err := modelreg.FetchVerified(ctx, hfhub.NewClient(), uri, progress)
		if err != nil {
			return "", fmt.Errorf("fetch %s: %w", uri, err)
		}
		fetchCompanionsBestEffort(ctx, uri, resolved, progress)
		return resolved, nil
	}

	local := pathutil.ExpandTilde(uri)
	if _, err := os.Stat(local); err != nil {
		return "", fmt.Errorf("model %q (%s) is not a known alias, an hf:// URI, or an existing local path: %w", rep.ModelRef, local, err)
	}
	return local, nil
}

func fetchCompanionsBestEffort(ctx context.Context, uri, artifactPath string, progress io.Writer) {
	if err := modelreg.FetchCompanions(ctx, uri, artifactPath, progress); err != nil && progress != nil {
		fmt.Fprintf(progress, "warning: optional companion fetch failed: %v\n", err)
	}
}

func resolveServeComputeBackend(requested string) (string, compute.Backend, bool, error) {
	req := strings.ToLower(strings.TrimSpace(requested))
	if req == "" || req == "auto" {
		if dryRunGOOS() == "darwin" {
			if metalgemm.Available() {
				return "metal", nil, true, nil
			}
			return "cpu-ref", nil, false, nil
		}
		if cuda, ok := compute.Lookup("cuda"); ok && cuda != nil {
			if receipt, ok := compute.CUDADeviceReceiptOf(cuda); ok && receipt.Coverage != compute.CUDAUncovered {
				return "cuda", cuda, false, nil
			}
		}
		if vk, ok := compute.Lookup("vulkan"); ok && vk != nil {
			return "vulkan", vk, false, nil
		}
		return "cpu-ref", nil, false, nil
	}

	switch req {
	case "cpu", "cpu-ref":
		return "cpu-ref", nil, false, nil
	case "metal":
		if dryRunGOOS() != "darwin" || !metalgemm.Available() {
			return "", nil, false, fmt.Errorf("backend %q is unavailable on %s/%s", req, runtime.GOOS, runtime.GOARCH)
		}
		return "metal", nil, true, nil
	default:
		be, ok := compute.Lookup(req)
		if !ok || be == nil {
			return "", nil, false, fmt.Errorf("backend %q is not registered (registered: %v)", req, compute.Registered())
		}
		return be.Name(), be, false, nil
	}
}

func resolveRuntimeKVPrecision(flagValue string, backend compute.Backend, metal bool) (model.KVPrecision, error) {
	raw := strings.TrimSpace(flagValue)
	if raw == "" {
		raw, _ = lookupDryRunEnv("TRANTOR_UP_KV_PRECISION", "TRANTOR_UP_KV_PRECISION")
	}
	if raw == "" {
		return model.KVPrecisionFP32, nil
	}
	prec, err := model.ParseKVPrecision(raw)
	if err != nil {
		return "", err
	}
	_ = backend
	_ = metal
	return prec, nil
}

func loadInKernelModelAndPlanner(ctx context.Context, modelPath, modelID string, plan macfit.TurnkeyProfile, backend compute.Backend, metal bool, explicitKVPrec string, stderr io.Writer) (agent.Planner, func() error, error) {
	info, err := os.Stat(modelPath)
	if err != nil {
		return nil, nil, err
	}

	if info.IsDir() {
		return loadDirectoryModelAndPlanner(modelPath, modelID, plan, backend, metal, explicitKVPrec)
	}

	if arch, ok := detectInkling2GGUFArch(modelPath); ok {
		return loadInkling2ModelAndPlanner(modelPath, modelID, arch, backend, metal)
	}

	ws, err := ggufload.OpenWeights(modelPath)
	if err != nil {
		return nil, nil, fmt.Errorf("open gguf %s: %w", modelPath, err)
	}
	artifactQuant := ggufload.ClassifyTensorQuant(ws.File.Tensors)
	_ = ws.Close()

	q4k := false
	if (backend != nil && backend.Caps().UploadDtype) || metal {
		q4k = artifactQuant.Q4KResident || artifactQuant.Recipe == "UD-Q2_K_XL"
	} else if os.Getenv("TRANTOR_Q4K") != "" && os.Getenv("TRANTOR_Q4K") != "0" && artifactQuant.Q4KResident {
		q4k = true
	}

	prof := ggufload.NewLoadProfiler()
	if stderr != nil {
		prof.AlertWriter = stderr
	}

	var m *model.Model
	if q4k {
		m, err = ggufload.LoadModelQ4KProfileOptionsContext(ctx, modelPath, prof)
		if err == nil {
			modelengine.PreloadQ4K(m)
		}
	} else {
		m, err = ggufload.LoadModelQuantProfile(modelPath, prof)
		if err == nil {
			modelengine.Preload(m)
		}
	}
	if err != nil {
		return nil, nil, fmt.Errorf("load model %s: %w", modelPath, err)
	}

	quantBackend := "cpu"
	if backend == nil && metal {
		quantBackend = "metal"
	}
	if refusal := m.RefuseUnsupportedQuants(quantBackend); refusal != nil {
		_ = m.CloseWeights()
		return nil, nil, refusal
	}
	if backend != nil {
		m.BindHALLMHeadBackend(backend)
	}
	if metal {
		if err := m.EagerMetalQ8Residency(); err != nil && stderr != nil {
			fmt.Fprintf(stderr, "trantor: eager Metal Q8 residency skipped: %v\n", err)
		}
	}

	tok, err := loadEmbeddedGGUFTokenizer(modelPath)
	if err != nil {
		_ = m.CloseWeights()
		return nil, nil, fmt.Errorf("load embedded tokenizer from %s: %w", modelPath, err)
	}
	modelengine.SetTokenizer(tok)

	return buildInKernelPlanner(m, tok, modelID, q4k, backend, metal, plan.ContextBudgetTokens, explicitKVPrec)
}

func loadDirectoryModelAndPlanner(dirPath, modelID string, plan macfit.TurnkeyProfile, backend compute.Backend, metal bool, explicitKVPrec string) (agent.Planner, func() error, error) {
	var m *model.Model
	var err error
	if _, ok, cfgErr := model.ReadModelOptNVFP4Config(dirPath); cfgErr == nil && ok {
		m, err = model.LoadModelOptNVFP4Dir(dirPath, backend)
	} else {
		m, err = model.LoadSafetensorsQuantConfigDir(dirPath)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("load directory model %s: %w", dirPath, err)
	}

	tok, err := tokenizer.LoadJSON(filepath.Join(dirPath, "tokenizer.json"))
	if err != nil {
		_ = m.CloseWeights()
		return nil, nil, fmt.Errorf("load tokenizer.json from %s: %w", dirPath, err)
	}
	modelengine.SetTokenizer(tok)

	return buildInKernelPlanner(m, tok, modelID, false, backend, metal, plan.ContextBudgetTokens, explicitKVPrec)
}

func buildInKernelPlanner(m *model.Model, tok *tokenizer.Tokenizer, modelID string, q4k bool, backend compute.Backend, metal bool, contextBudgetTokens uint64, explicitKVPrec string) (agent.Planner, func() error, error) {
	kvPrec, err := resolveRuntimeKVPrecision(explicitKVPrec, backend, metal)
	if err != nil {
		_ = m.CloseWeights()
		return nil, nil, err
	}
	ctxTokens := clampContextTokens(contextBudgetTokens)
	planner := agent.NewInKernelPlannerWithConfig(m, tok, modelID, q4k, backend, metal, agent.InKernelPlannerConfig{
		ContextTokens:        ctxTokens,
		CompactHistoryBudget: agent.DeriveCompactHistoryBudget(ctxTokens, 0),
		KVPrecision:          kvPrec,
		BatchDecode:          true,
		IncrementalContext:   true,
	})
	if err := planner.KVPrecisionConfigError(); err != nil {
		planner.Close()
		_ = m.CloseWeights()
		return nil, nil, err
	}
	closer := func() error {
		planner.Close()
		return m.CloseWeights()
	}
	return planner, closer, nil
}

func detectInkling2GGUFArch(path string) (string, bool) {
	shards := ggufload.ShardFiles(path)
	if len(shards) == 0 {
		shards = []string{path}
	}
	f, err := ggufload.Open(shards[0])
	if err != nil {
		return "", false
	}
	arch, ok := f.String("general.architecture")
	if !ok {
		return "", false
	}
	if arch == "inkling2_loop" || arch == "inkling2" {
		return arch, true
	}
	return "", false
}

func loadInkling2ModelAndPlanner(path, modelID, arch string, backend compute.Backend, metal bool) (agent.Planner, func() error, error) {
	shards := ggufload.ShardFiles(path)
	if len(shards) == 0 {
		shards = []string{path}
	}
	f, err := ggufload.Open(shards[0])
	if err != nil {
		return nil, nil, err
	}
	table, ok := f.GGMLTokenizer()
	if !ok || table.EOS < 0 {
		return nil, nil, fmt.Errorf("inkling2 checkpoint %s lacks an embedded BPE tokenizer and EOS", path)
	}
	tok, err := tokenizer.FromGGML(table.Tokens, table.Merges, table.TokenTypes, table.Pre)
	if err != nil {
		return nil, nil, err
	}

	var loopModel *ggufload.Inkling2LoopModel
	switch {
	case backend != nil && backend.Name() == "cuda":
		loopModel, err = ggufload.OpenInkling2LoopDevice(path, backend)
	case metal:
		if err := model.RefuseInkling2LoopBackend("metal"); err != nil {
			return nil, nil, err
		}
		loopModel, err = ggufload.OpenInkling2LoopMetal(path)
	default:
		loopModel, err = ggufload.OpenInkling2Loop(path)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("open %s model %s: %w", arch, path, err)
	}

	var planner agent.Planner
	if backend != nil {
		planner = agent.NewInkling2DeviceRunPlanner(modelID, loopModel, backend, tok, table.EOS)
	} else {
		planner = agent.NewInkling2RunPlanner(modelID, loopModel, tok, table.EOS)
	}
	return planner, loopModel.Close, nil
}

func loadEmbeddedGGUFTokenizer(ggufPath string) (*tokenizer.Tokenizer, error) {
	f, err := ggufload.Open(ggufPath)
	if err != nil {
		return nil, err
	}
	if gt, ok := f.GGMLTokenizer(); ok {
		return tokenizer.FromGGML(gt.Tokens, gt.Merges, gt.TokenTypes, gt.Pre)
	}
	if sp, ok := f.GGMLSPMTokenizer(); ok {
		return tokenizer.FromGGMLSPM(sp.Tokens, sp.Scores, sp.TokenTypes, tokenizer.SPMOptions{
			BOS:            sp.BOS,
			EOS:            sp.EOS,
			AddBOS:         sp.AddBOS,
			AddEOS:         sp.AddEOS,
			AddSpacePrefix: sp.AddSpacePrefix,
		})
	}
	return nil, fmt.Errorf("no embedded BPE or SPM tokenizer in %s", filepath.Base(ggufPath))
}

func clampContextTokens(tokens uint64) int {
	maxInt := uint64(^uint(0) >> 1)
	if tokens > maxInt {
		return int(maxInt)
	}
	return int(tokens)
}

func (s *trantorServer) handleModels(w http.ResponseWriter, r *http.Request) {
	if !s.authorize(w, r) {
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeAPIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "GET required")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if r.Method == http.MethodHead {
		w.WriteHeader(http.StatusOK)
		return
	}
	_ = json.NewEncoder(w).Encode(trantorclient.ModelsResponse{
		Object: "list",
		Data: []trantorclient.Model{{
			ID:      s.servedModelID(),
			Object:  "model",
			OwnedBy: "trantor",
		}},
	})
}

func (s *trantorServer) handleReadyz(w http.ResponseWriter, _ *http.Request) {
	ready := s.ready.Load()
	w.Header().Set("Content-Type", "application/json")
	if !ready {
		w.WriteHeader(http.StatusServiceUnavailable)
	} else {
		w.WriteHeader(http.StatusOK)
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"ready": ready,
		"model": s.servedModelID(),
		"mode":  s.modeName(),
		"mock":  s.mock,
	})
}

func (s *trantorServer) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if !s.authorize(w, r) {
		return
	}
	if r.Method != http.MethodPost {
		writeAPIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST required")
		return
	}
	if !s.ready.Load() || s.planner == nil {
		writeAPIError(w, http.StatusServiceUnavailable, "server_unavailable", "inference planner not ready")
		return
	}

	var req gateway.ChatRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, maxChatRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "bad request: "+err.Error())
		return
	}
	if req.MaxTokens == 0 && req.MaxCompletionTokens > 0 {
		req.MaxTokens = req.MaxCompletionTokens
	}
	if msg := validateOpenAIChatRequest(req); msg != "" {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", msg)
		return
	}

	respModel := s.servedModelID()
	if m := strings.TrimSpace(req.Model); m != "" && !strings.EqualFold(m, "default") {
		respModel = m
	}

	opts := buildChatSampleOpts(req, s.plan.ContextBudgetTokens)
	if req.Stream {
		s.serveChatCompletionStream(w, r, req, respModel, opts)
		return
	}

	comp, err := s.planner.Complete(r.Context(), req.Messages, req.Tools, opts...)
	if err != nil {
		writeAPIError(w, http.StatusBadGateway, "inference_error", err.Error())
		return
	}
	if comp.ToolCallsDropped && len(comp.Message.ToolCalls) == 0 {
		writeAPIError(w, http.StatusBadGateway, "tool_call_conformance", "upstream tool-call format not recognized; refusing to skip adjudication")
		return
	}

	asst, finishReason, adjs := s.finalizeAssistantMessage(r.Context(), comp)
	if comp.Model != "" {
		respModel = comp.Model
	}

	resp := gateway.ChatResponse{
		ID:      "chatcmpl-trantor-" + strconv.FormatInt(time.Now().UnixNano(), 10),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   respModel,
		Choices: []gateway.ChatChoice{
			{
				Index:        0,
				Message:      asst,
				FinishReason: finishReason,
			},
		},
		Usage:   comp.Usage,
		Timings: comp.Timings,
	}
	if len(adjs) > 0 {
		resp.Trantor = &gateway.FakExt{Adjudications: adjs}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *trantorServer) serveChatCompletionStream(w http.ResponseWriter, r *http.Request, req gateway.ChatRequest, respModel string, opts []agent.SampleOpt) {
	cmplID := "chatcmpl-trantor-" + strconv.FormatInt(time.Now().UnixNano(), 10)
	created := time.Now().Unix()
	includeUsage := req.DeclaredStreamUsage()
	flusher, _ := w.(http.Flusher)

	var (
		streamMu   sync.Mutex
		opened     bool
		emittedAny bool
	)
	openSSE := func() {
		if opened {
			return
		}
		opened = true
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")
		w.WriteHeader(http.StatusOK)
	}
	emitChunk := func(delta gateway.ChatDelta, finish *string, usage *agent.Usage, fakExt *gateway.FakExt) error {
		chunk := gateway.ChatStreamResponse{
			ID:           cmplID,
			Object:       "chat.completion.chunk",
			Created:      created,
			Model:        respModel,
			Choices:      []gateway.ChatStreamChoice{{Index: 0, Delta: delta, FinishReason: finish}},
			Usage:        usage,
			UsageEmitted: includeUsage && usage == nil,
			Trantor:          fakExt,
		}
		raw, err := json.Marshal(chunk)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", raw); err != nil {
			return err
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	}
	ensureRole := func() error {
		if !opened {
			openSSE()
			return emitChunk(gateway.ChatDelta{Role: agent.RoleAssistant}, nil, nil, nil)
		}
		return nil
	}

	var comp *agent.Completion
	var err error
	if sp, ok := s.planner.(agent.StreamingPlanner); ok && sp.StreamingSupported() {
		streamOpts := append(append([]agent.SampleOpt(nil), opts...), agent.WithPerTokenStream(true))
		comp, err = sp.CompleteStream(r.Context(), func(delta string) error {
			if delta == "" {
				return nil
			}
			streamMu.Lock()
			defer streamMu.Unlock()
			if err := ensureRole(); err != nil {
				return err
			}
			emittedAny = true
			return emitChunk(gateway.ChatDelta{Content: delta}, nil, nil, nil)
		}, req.Messages, req.Tools, streamOpts...)
	} else {
		comp, err = s.planner.Complete(r.Context(), req.Messages, req.Tools, opts...)
	}

	streamMu.Lock()
	defer streamMu.Unlock()

	if err != nil {
		if !opened {
			writeAPIError(w, http.StatusBadGateway, "inference_error", err.Error())
			return
		}
		errPayload, _ := json.Marshal(map[string]any{
			"error": map[string]string{
				"type":    "inference_error",
				"message": err.Error(),
			},
		})
		_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", errPayload)
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	if comp.ToolCallsDropped && len(comp.Message.ToolCalls) == 0 {
		if !opened {
			writeAPIError(w, http.StatusBadGateway, "tool_call_conformance", "upstream tool-call format not recognized; refusing to skip adjudication")
			return
		}
		stop := "stop"
		_ = emitChunk(gateway.ChatDelta{}, &stop, nil, nil)
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	asst, finishReason, adjs := s.finalizeAssistantMessage(r.Context(), comp)
	if comp.Model != "" && !opened {
		respModel = comp.Model
	}
	if err := ensureRole(); err != nil {
		return
	}
	if asst.ReasoningContent != "" {
		if err := emitChunk(gateway.ChatDelta{ReasoningContent: asst.ReasoningContent}, nil, nil, nil); err != nil {
			return
		}
	}
	if !emittedAny && asst.Content != "" {
		for _, seg := range splitStreamSegments(asst.Content) {
			if err := emitChunk(gateway.ChatDelta{Content: seg}, nil, nil, nil); err != nil {
				return
			}
		}
	}
	if len(asst.ToolCalls) > 0 {
		calls := make([]gateway.ChatDeltaToolCall, 0, len(asst.ToolCalls))
		for i, tc := range asst.ToolCalls {
			calls = append(calls, gateway.ChatDeltaToolCall{
				Index:    i,
				ID:       tc.ID,
				Type:     tc.Type,
				Function: tc.Function,
			})
		}
		if err := emitChunk(gateway.ChatDelta{ToolCalls: calls}, nil, nil, nil); err != nil {
			return
		}
	}

	var fakExt *gateway.FakExt
	if len(adjs) > 0 {
		fakExt = &gateway.FakExt{Adjudications: adjs}
	}
	if err := emitChunk(gateway.ChatDelta{}, &finishReason, nil, fakExt); err != nil {
		return
	}
	if includeUsage {
		usage := comp.Usage
		usageChunk := gateway.ChatStreamResponse{
			ID:      cmplID,
			Object:  "chat.completion.chunk",
			Created: created,
			Model:   respModel,
			Choices: []gateway.ChatStreamChoice{},
			Usage:   &usage,
		}
		raw, _ := json.Marshal(usageChunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *trantorServer) finalizeAssistantMessage(ctx context.Context, comp *agent.Completion) (agent.Message, string, []gateway.ToolAdjudication) {
	asst := comp.Message
	if asst.Role == "" {
		asst.Role = agent.RoleAssistant
	}
	finishReason := comp.FinishReason
	if finishReason == "" {
		finishReason = "stop"
	}
	var adjs []gateway.ToolAdjudication
	if s.guardEnabled && len(asst.ToolCalls) > 0 {
		kept := make([]agent.ToolCall, 0, len(asst.ToolCalls))
		for _, tc := range asst.ToolCalls {
			rawArgs := json.RawMessage(tc.Function.Arguments)
			if len(strings.TrimSpace(tc.Function.Arguments)) == 0 {
				rawArgs = json.RawMessage("{}")
			}
			res := s.evaluateCall(ctx, trantorclient.SyscallRequest{
				Tool:      tc.Function.Name,
				Arguments: rawArgs,
			}, s.posture)
			adjs = append(adjs, gateway.ToolAdjudication{
				ToolCallID: tc.ID,
				Tool:       tc.Function.Name,
				Verdict: gateway.WireVerdict{
					Kind:        res.Verdict.Kind,
					Reason:      res.Verdict.Reason,
					By:          res.Verdict.By,
					Disposition: res.Verdict.Disposition,
					Detail:      res.Verdict.Detail,
				},
			})
			if res.Verdict.Allowed() {
				kept = append(kept, tc)
			}
		}
		asst.ToolCalls = kept
		if len(kept) > 0 {
			finishReason = "tool_calls"
		} else {
			finishReason = "stop"
			if strings.TrimSpace(asst.Content) == "" && len(adjs) > 0 {
				asst.Content = fmt.Sprintf("Blocked %d tool call(s) under %s posture.", len(adjs), s.posture)
			}
		}
	} else if len(asst.ToolCalls) > 0 {
		finishReason = "tool_calls"
	}
	return asst, finishReason, adjs
}

func validateOpenAIChatRequest(req gateway.ChatRequest) string {
	if len(req.Messages) == 0 {
		return "messages: field required"
	}
	if req.MaxTokens < 0 {
		return "max_tokens: must be non-negative"
	}
	if req.Temperature != nil && (*req.Temperature < 0 || *req.Temperature > 2) {
		return "temperature: must be in [0, 2]"
	}
	if req.TopP != nil && (*req.TopP < 0 || *req.TopP > 1) {
		return "top_p: must be in [0, 1]"
	}
	if req.MinP != nil && (*req.MinP < 0 || *req.MinP > 1) {
		return "min_p: must be in [0, 1]"
	}
	if req.FrequencyPenalty != nil && (*req.FrequencyPenalty < -2 || *req.FrequencyPenalty > 2) {
		return "frequency_penalty: must be in [-2, 2]"
	}
	if req.PresencePenalty != nil && (*req.PresencePenalty < -2 || *req.PresencePenalty > 2) {
		return "presence_penalty: must be in [-2, 2]"
	}
	if err := gateway.ValidateStopLimits(req.DeclaredStop()); err != nil {
		return err.Error()
	}
	return ""
}

func buildChatSampleOpts(req gateway.ChatRequest, contextTokens uint64) []agent.SampleOpt {
	var opts []agent.SampleOpt
	if req.MaxTokens > 0 {
		maxOut := defaultChatMaxOutputTokens
		if contextTokens > 0 && contextTokens < uint64(maxOut) {
			maxOut = int(contextTokens)
		}
		opts = append(opts, agent.WithMaxTokens(min(req.MaxTokens, maxOut)))
	}
	if req.Temperature != nil {
		opts = append(opts, agent.WithTemperature(req.Temperature))
	}
	if req.Seed != nil {
		opts = append(opts, agent.WithSeed(req.Seed))
	}
	return append(opts,
		agent.WithTopP(req.TopP),
		agent.WithMinP(req.MinP),
		agent.WithStop(req.DeclaredStop()),
		agent.WithToolChoice(req.ToolChoice),
		agent.WithResponseFormat(req.ResponseFormat),
		agent.WithGuidedDecode(req.GuidedDecodeFields()),
		agent.WithLogitBias(req.LogitBias),
		agent.WithFrequencyPenalty(req.FrequencyPenalty),
		agent.WithPresencePenalty(req.PresencePenalty),
	)
}

func splitStreamSegments(content string) []string {
	if content == "" {
		return nil
	}
	parts := strings.SplitAfter(content, " ")
	out := parts[:0]
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

type trantorMockPlanner struct {
	modelID       string
	backendName   string
	posture       string
	contextTokens uint64
	headroomRatio float64
	toolPlanner   *agent.MockPlanner
}

func newTrantorMockPlanner(modelID, backendName, posture string, plan macfit.TurnkeyProfile) *trantorMockPlanner {
	return &trantorMockPlanner{
		modelID:       modelID,
		backendName:   backendName,
		posture:       posture,
		contextTokens: plan.ContextBudgetTokens,
		headroomRatio: plan.HeadroomRatio,
		toolPlanner:   agent.NewMockPlanner(modelID),
	}
}

func (p *trantorMockPlanner) Model() string { return p.modelID }

func (p *trantorMockPlanner) StreamingSupported() bool { return true }

func (p *trantorMockPlanner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(tools) > 0 {
		comp, err := p.toolPlanner.Complete(ctx, messages, tools, opts...)
		if comp != nil && comp.Model == "" {
			comp.Model = p.modelID
		}
		return comp, err
	}

	promptTokens := 0
	lastUser := ""
	for _, m := range messages {
		words := len(strings.Fields(m.Content))
		promptTokens += words + 4
		if m.Role == agent.RoleUser {
			lastUser = strings.TrimSpace(m.Content)
		}
	}
	if promptTokens == 0 {
		promptTokens = 8
	}

	var content string
	if lastUser != "" {
		content = fmt.Sprintf("Trantor mock completion (%s, backend=%s, context=%d). Processed: %s",
			p.modelID, p.backendName, p.contextTokens, lastUser)
	} else {
		content = fmt.Sprintf("Trantor mock completion (%s, backend=%s, context=%d). Ready.",
			p.modelID, p.backendName, p.contextTokens)
	}
	compTokens := max(len(strings.Fields(content)), 1)
	return &agent.Completion{
		Model:        p.modelID,
		Message:      agent.Message{Role: agent.RoleAssistant, Content: content},
		FinishReason: "stop",
		Usage: agent.Usage{
			PromptTokens:     promptTokens,
			CompletionTokens: compTokens,
			TotalTokens:      promptTokens + compTokens,
		},
	}, nil
}

func (p *trantorMockPlanner) CompleteStream(ctx context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	comp, err := p.Complete(ctx, messages, tools, opts...)
	if err != nil {
		return comp, err
	}
	if sink != nil && comp.Message.Content != "" {
		for _, seg := range splitStreamSegments(comp.Message.Content) {
			if err := sink(seg); err != nil {
				return comp, err
			}
		}
	}
	return comp, nil
}
