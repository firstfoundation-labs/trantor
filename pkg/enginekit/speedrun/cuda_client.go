package speedrun

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type CUDASpeedrunConfig struct {
	URL           string
	Op            string
	Candidates    []CandidateInput
	Tournament    bool
	Concurrency   int
	TargetX       float64
	Budget        time.Duration
	LlamaURL      string
	LlamaRefTokS  float64
	ModelID       string
	ParityPrompts []string
	HardwareLabel string
	Label         string
	Technique     string
	HTTPClient    *http.Client
}

type cudaSlotReloadReceipt struct {
	Op                 string  `json:"op"`
	Symbol             string  `json:"symbol"`
	Generation         int     `json:"generation"`
	PreviousGeneration int     `json:"previous_generation"`
	Status             string  `json:"status"`
	ArtifactDigest     string  `json:"artifact_digest,omitempty"`
	CompileMs          float64 `json:"compile_ms,omitempty"`
	EvalMs             float64 `json:"eval_ms,omitempty"`
	ParityChecked      bool    `json:"parity_checked"`
	ParityPassed       bool    `json:"parity_passed"`
	MaxAbsDiff         float64 `json:"max_abs_diff"`
	BaselineUs         float64 `json:"baseline_us,omitempty"`
	SwappedUs          float64 `json:"swapped_us,omitempty"`
	SpeedupX           float64 `json:"speedup_x,omitempty"`
	Launches           uint64  `json:"launches"`
	Reason             string  `json:"reason,omitempty"`
}

type cudaSlotBatchReceipt struct {
	Op               string                  `json:"op"`
	WinnerIndex      int                     `json:"winner_index"`
	WinnerGeneration int                     `json:"winner_generation"`
	BaselineCached   bool                    `json:"baseline_cached"`
	TotalWallMs      float64                 `json:"total_wall_ms"`
	CompileWallMs    float64                 `json:"compile_wall_ms"`
	Results          []cudaSlotReloadReceipt `json:"results"`
}

type gatewayReloadEnvelope struct {
	ComponentID string `json:"component_id"`
	Plane       string `json:"plane"`
	Generation  int    `json:"generation"`
	Reloaded    bool   `json:"reloaded"`
	Source      string `json:"source"`
	Summary     string `json:"summary"`
	Digest      string `json:"digest"`
}

func normalizeBaseURL(raw string) string {
	u := strings.TrimRight(strings.TrimSpace(raw), "/")
	if u != "" && !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
		u = "http://" + u
	}
	return u
}

func doJSONCall(ctx context.Context, client *http.Client, method, url string, body any) (int, []byte, error) {
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return 0, nil, err
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, url, r)
	if err != nil {
		return 0, nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	return resp.StatusCode, raw, err
}

func probeOpenAIGreedy(ctx context.Context, client *http.Client, baseURL, modelID, prompt string, maxTokens int) (text string, tokS float64, err error) {
	if modelID == "" {
		modelID = "default"
	}
	if maxTokens <= 0 {
		maxTokens = 32
	}
	payload := map[string]any{
		"model":       modelID,
		"messages":    []map[string]string{{"role": "user", "content": prompt}},
		"max_tokens":  maxTokens,
		"temperature": 0,
	}
	t0 := time.Now()
	status, raw, err := doJSONCall(ctx, client, http.MethodPost, baseURL+"/v1/chat/completions", payload)
	dt := time.Since(t0).Seconds()
	if err != nil {
		return "", 0, err
	}
	if status < 200 || status >= 300 {
		return "", 0, fmt.Errorf("chat HTTP %d: %s", status, strings.TrimSpace(string(raw)))
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", 0, err
	}
	if len(parsed.Choices) > 0 {
		text = parsed.Choices[0].Message.Content
	}
	toks := parsed.Usage.CompletionTokens
	if toks <= 0 {
		toks = maxTokens
	}
	if dt <= 0 {
		dt = 1e-6
	}
	return text, float64(toks) / dt, nil
}

func RunCUDASpeedrun(ctx context.Context, cfg CUDASpeedrunConfig) (SpeedrunReceipt, error) {
	baseURL := normalizeBaseURL(cfg.URL)
	if baseURL == "" {
		return SpeedrunReceipt{}, errors.New("speedrun: --url is required for cuda-ptx track")
	}
	op := strings.TrimSpace(cfg.Op)
	if op == "" {
		op = "q8_0_gemv"
	}
	if cfg.TargetX <= 0 {
		cfg.TargetX = DefaultTargetX
	}
	if cfg.Budget <= 0 {
		cfg.Budget = DefaultBudget
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 60 * time.Second}
	}
	hwLabel := cfg.HardwareLabel
	if hwLabel == "" {
		hwLabel = "cuda-gateway"
	}

	tStart := time.Now()
	startedAt := tStart.UTC().Format(time.RFC3339Nano)

	status, compRaw, err := doJSONCall(ctx, client, http.MethodGet, baseURL+"/v1/trantor/components", nil)
	if err != nil {
		return SpeedrunReceipt{}, fmt.Errorf("probe /v1/trantor/components: %w", err)
	}
	if status < 200 || status >= 300 {
		return SpeedrunReceipt{}, fmt.Errorf("probe /v1/trantor/components HTTP %d: %s", status, strings.TrimSpace(string(compRaw)))
	}

	refTokS := cfg.LlamaRefTokS
	refLabel := ""
	llamaURL := normalizeBaseURL(cfg.LlamaURL)
	if llamaURL != "" {
		_, lTokS, lErr := probeOpenAIGreedy(ctx, client, llamaURL, cfg.ModelID, "Write a short deterministic check.", 32)
		if lErr == nil && lTokS > 0 {
			refTokS = lTokS
			refLabel = "paired llama.cpp (" + llamaURL + ")"
		}
	} else if refTokS > 0 {
		refLabel = "configured llama.cpp reference tok/s"
	}

	jSum := sha256.Sum256([]byte(fmt.Sprintf("%s|op=%s|url=%s|ref=%.4f", TrackCUDAPTX, op, baseURL, refTokS)))
	judgeSHA := hex.EncodeToString(jSum[:])

	var attempts []AttemptReceipt
	applied := 0
	rejected := 0
	rolled := 0
	peakX := 1.0
	bestX := 1.0
	bestTokS := 0.0
	baseTokS := 0.0
	timeToTarget := 0.0
	crossed := false
	winnerName := ""
	winnerSHA := ""

	loaded := make([]struct {
		name string
		path string
		code string
		sha  string
	}, 0, len(cfg.Candidates))
	for _, c := range cfg.Candidates {
		code := c.SourceCode
		name := c.Name
		if code == "" && c.SourcePath != "" {
			b, rerr := os.ReadFile(c.SourcePath)
			if rerr != nil {
				return SpeedrunReceipt{}, fmt.Errorf("read candidate %s: %w", c.SourcePath, rerr)
			}
			code = string(b)
			if name == "" {
				name = filepath.Base(c.SourcePath)
			}
		}
		if name == "" {
			name = "candidate.cu"
		}
		sum := sha256.Sum256([]byte(code))
		loaded = append(loaded, struct {
			name string
			path string
			code string
			sha  string
		}{name: name, path: c.SourcePath, code: code, sha: hex.EncodeToString(sum[:])})
	}

	if cfg.Tournament && len(loaded) > 1 {
		candsPayload := make([]map[string]any, 0, len(loaded))
		for _, c := range loaded {
			candsPayload = append(candsPayload, map[string]any{
				"op":                     op,
				"source_path":            c.path,
				"source_code":            c.code,
				"parity":                 true,
				"rollback_on_regression": true,
			})
		}
		payload := map[string]any{
			"op":                op,
			"candidates":        candsPayload,
			"continue_on_error": true,
		}
		if cfg.Concurrency > 0 {
			payload["max_concurrency"] = cfg.Concurrency
		}
		body := map[string]any{
			"component_id": "cuda-kernel",
			"plane":        "hardware",
			"payload":      payload,
		}
		st, raw, rerr := doJSONCall(ctx, client, http.MethodPost, baseURL+"/v1/trantor/components/reload", body)
		if rerr != nil {
			return SpeedrunReceipt{}, rerr
		}
		if st < 200 || st >= 300 {
			return SpeedrunReceipt{}, fmt.Errorf("tournament reload HTTP %d: %s", st, strings.TrimSpace(string(raw)))
		}
		var env gatewayReloadEnvelope
		_ = json.Unmarshal(raw, &env)
		var batch cudaSlotBatchReceipt
		if env.Summary != "" {
			_ = json.Unmarshal([]byte(env.Summary), &batch)
		} else {
			_ = json.Unmarshal(raw, &batch)
		}
		for i, cr := range batch.Results {
			name := fmt.Sprintf("candidate-%d", i)
			srcPath := ""
			srcSHA := ""
			if i < len(loaded) {
				name = loaded[i].name
				srcPath = loaded[i].path
				srcSHA = loaded[i].sha
			}
			ar := convertCUDAAttempt(len(attempts), name, srcPath, srcSHA, cr, elapsedMs(tStart))
			if ar.Status == "applied" {
				applied++
				if ar.SpeedupX > peakX {
					peakX = ar.SpeedupX
					bestX = ar.SpeedupX
					winnerName = name
					winnerSHA = srcSHA
				}
				if !crossed && ar.SpeedupX >= cfg.TargetX {
					crossed = true
					timeToTarget = ar.ElapsedMs
				}
			} else if ar.Status == "rolled_back" {
				rolled++
			} else {
				rejected++
			}
			attempts = append(attempts, ar)
		}
	} else {
		for _, c := range loaded {
			body := map[string]any{
				"component_id": "cuda-kernel",
				"plane":        "hardware",
				"payload": map[string]any{
					"op":                     op,
					"source_path":            c.path,
					"source_code":            c.code,
					"parity":                 true,
					"rollback_on_regression": true,
				},
			}
			st, raw, rerr := doJSONCall(ctx, client, http.MethodPost, baseURL+"/v1/trantor/components/reload", body)
			var cr cudaSlotReloadReceipt
			if rerr != nil {
				cr = cudaSlotReloadReceipt{Op: op, Status: "rejected", Reason: rerr.Error()}
			} else if st < 200 || st >= 300 {
				cr = cudaSlotReloadReceipt{Op: op, Status: "rejected", Reason: strings.TrimSpace(string(raw))}
			} else {
				var env gatewayReloadEnvelope
				if json.Unmarshal(raw, &env) == nil && env.Summary != "" {
					_ = json.Unmarshal([]byte(env.Summary), &cr)
				} else {
					_ = json.Unmarshal(raw, &cr)
				}
				if cr.Status == "" {
					cr.Status = "applied"
				}
			}
			ar := convertCUDAAttempt(len(attempts), c.name, c.path, c.sha, cr, elapsedMs(tStart))
			if ar.Status == "applied" {
				applied++
				if ar.SpeedupX > peakX {
					peakX = ar.SpeedupX
					bestX = ar.SpeedupX
					winnerName = c.name
					winnerSHA = c.sha
				}
				if !crossed && ar.SpeedupX >= cfg.TargetX {
					crossed = true
					timeToTarget = ar.ElapsedMs
				}
			} else if ar.Status == "rolled_back" {
				rolled++
			} else {
				rejected++
			}
			attempts = append(attempts, ar)
		}
	}

	if llamaURL != "" && refTokS > 0 {
		if _, liveTokS, perr := probeOpenAIGreedy(ctx, client, baseURL, cfg.ModelID, "Write a short deterministic check.", 32); perr == nil && liveTokS > 0 {
			bestTokS = liveTokS
			baseTokS = refTokS
			ratio := liveTokS / refTokS
			if ratio > peakX {
				peakX = ratio
				bestX = ratio
			}
			if !crossed && ratio >= cfg.TargetX {
				crossed = true
				timeToTarget = elapsedMs(tStart)
			}
		}
	}

	totalS := elapsedMs(tStart) / 1000.0
	nominalPct := 0.0
	if refTokS > 0 && bestTokS > 0 {
		nominalPct = 100.0 * (bestTokS / refTokS)
	}
	r := SpeedrunReceipt{
		Schema:              ReceiptSchema,
		Track:               TrackCUDAPTX,
		JudgeSHA256:         judgeSHA,
		HardwareLabel:       hwLabel,
		Label:               cfg.Label,
		Technique:           cfg.Technique,
		StartedAt:           startedAt,
		CompletedAt:         time.Now().UTC().Format(time.RFC3339Nano),
		TargetX:             cfg.TargetX,
		BudgetMs:            float64(cfg.Budget.Milliseconds()),
		BaselineTokS:        baseTokS,
		BestTokS:            bestTokS,
		BestSpeedupX:        bestX,
		PeakSpeedupX:        peakX,
		TimeToTargetMs:      timeToTarget,
		TargetCrossed:       crossed,
		WeightReuploadBytes: 0,
		DroppedRequests:     0,
		TotalReloads:        len(attempts),
		AppliedReloads:      applied,
		RejectedReloads:     rejected,
		RolledBackReloads:   rolled,
		WinnerName:          winnerName,
		WinnerSourceSHA256:  winnerSHA,
		Anchors: Anchors3{
			ObservedTokS:    bestTokS,
			BaselineTokS:    baseTokS,
			NominalRefTokS:  refTokS,
			NominalRefLabel: refLabel,
			NominalPct:      nominalPct,
			PerfRegime:      ClassifyPerfRegime(0, nominalPct),
			EvidenceClass:   "HW-WITNESSED",
		},
		ColdRestart: ComputeColdRestartRef(totalS, len(attempts), DefaultColdRestartS),
		Attempts:    attempts,
	}
	r.Medals = ComputeMedals(r)
	SignReceipt(&r)
	return r, nil
}

func convertCUDAAttempt(idx int, name, path, sha string, cr cudaSlotReloadReceipt, elapsed float64) AttemptReceipt {
	speedup := cr.SpeedupX
	if speedup <= 0 && cr.BaselineUs > 0 && cr.SwappedUs > 0 {
		speedup = cr.BaselineUs / cr.SwappedUs
	}
	if speedup <= 0 {
		speedup = 1.0
	}
	st := cr.Status
	if st == "evaluated" {
		st = "evaluated"
	}
	rolledBack := st == "rejected" || st == "rolled_back"
	return AttemptReceipt{
		Index:          idx,
		Name:           name,
		SourcePath:     path,
		SourceSHA256:   sha,
		Status:         st,
		Generation:     cr.Generation,
		CompileMs:      cr.CompileMs,
		EvalMs:         cr.EvalMs,
		ElapsedMs:      elapsed,
		BaselineMsTok:  cr.BaselineUs / 1000.0,
		CandidateMsTok: cr.SwappedUs / 1000.0,
		SpeedupX:       speedup,
		AutoRolledBack: rolledBack,
		Parity: ParityDetail{
			Checked:    cr.ParityChecked,
			Passed:     cr.ParityPassed,
			MaxAbsDiff: cr.MaxAbsDiff,
			Reason:     cr.Reason,
		},
		WeightReuploadB: 0,
		Reason:          cr.Reason,
		Timestamp:       time.Now().UTC().Format(time.RFC3339Nano),
	}
}
