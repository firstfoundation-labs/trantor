package rsi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

type OpenAICompatProposer struct {
	AgentURL    string
	APIKey      string
	Model       string
	HTTP        *http.Client
	once        sync.Once
	defaultHTTP *http.Client
}

func (p *OpenAICompatProposer) Name() string {
	if p.Model != "" {
		return "openai-compat:" + p.Model
	}
	return "openai-compat"
}

func (p *OpenAICompatProposer) httpClient() *http.Client {
	if p.HTTP != nil {
		return p.HTTP
	}
	p.once.Do(func() {
		p.defaultHTTP = &http.Client{Timeout: 30 * time.Second}
	})
	return p.defaultHTTP
}

func (p *OpenAICompatProposer) Propose(ctx context.Context, input ProposalInput) (Proposal, error) {
	sysPrompt := "You are an external RSI optimizer for a live pkg/enginekit inference deployment. Respond with a single JSON object containing hypothesis, rationale, and policy (workload_rules, control_overrides, custom_params). Ground your proposal in best_policy, bottleneck_hints, and failure_lessons, and avoid seen_digests. Never attempt to disable locked cyber floors."
	content, err := p.callChatCompletion(ctx, sysPrompt, input, 512)
	if err != nil {
		return Proposal{}, err
	}
	var prop Proposal
	if err := json.Unmarshal([]byte(content), &prop); err != nil {
		return Proposal{}, fmt.Errorf("parse proposal JSON: %w", err)
	}
	return prop, nil
}

func (p *OpenAICompatProposer) ProposeBatch(ctx context.Context, input ProposalInput, k int) ([]Proposal, error) {
	if k <= 1 {
		prop, err := p.Propose(ctx, input)
		if err != nil {
			return nil, err
		}
		return []Proposal{prop}, nil
	}
	sysPrompt := fmt.Sprintf(
		"You are an external RSI optimizer for a live pkg/enginekit inference deployment. Respond with a JSON array of %d diverse proposal objects, each containing hypothesis, rationale, and policy (workload_rules, control_overrides, custom_params). Ground all candidates in best_policy, bottleneck_hints, and failure_lessons, and avoid repeating seen_digests. Never attempt to disable locked cyber floors.",
		k,
	)
	content, err := p.callChatCompletion(ctx, sysPrompt, input, 512*k)
	if err != nil {
		return nil, err
	}
	var batch []Proposal
	if err := json.Unmarshal([]byte(content), &batch); err == nil && len(batch) > 0 {
		if len(batch) > k {
			batch = batch[:k]
		}
		return batch, nil
	}
	var single Proposal
	if err := json.Unmarshal([]byte(content), &single); err == nil {
		return []Proposal{single}, nil
	}
	return nil, fmt.Errorf("parse batch proposal JSON: invalid array or object")
}

type MultiTurnRefinementConfig struct {
	MaxTurns             int
	MinSpeedupPct        float64
	MaxCoTSummaryChars   int
	ArchCaps             string
	Archive              *SteppingStoneArchive
	SteppingStoneK       int
	Seed                 int64
	StopOnNoImproveTurns int
}

type MultiTurnEvalOutcome struct {
	BaselineUS      float64
	CandidateUS     float64
	CUPTI           CUPTIStallReport
	ArchCaps        string
	OpFamily        string
	KernelBefore    string
	KernelAfter     string
	Backend         string
	SourceRef       string
	CandidateDigest string
	BitExactSafe    bool
	Error           string
}

type MultiTurnEvalFunc func(ctx context.Context, turn int, prop Proposal) (MultiTurnEvalOutcome, error)

type MultiTurnProposalResult struct {
	BestProposal     Proposal              `json:"best_proposal"`
	HasQualifiedBest bool                  `json:"has_qualified_best"`
	BestSpeedupPct   float64               `json:"best_speedup_pct,omitempty"`
	BestReward       float64               `json:"best_reward,omitempty"`
	Turns            []RefinementTurnTrace `json:"turns,omitempty"`
	CoTSummary       string                `json:"cot_summary,omitempty"`
	EarlyStopped     bool                  `json:"early_stopped,omitempty"`
}

func (p *OpenAICompatProposer) ProposeMultiTurn(
	ctx context.Context,
	input ProposalInput,
	cfg MultiTurnRefinementConfig,
	evalFn MultiTurnEvalFunc,
) (MultiTurnProposalResult, error) {
	if evalFn == nil {
		return MultiTurnProposalResult{}, errors.New("evalFn is required")
	}
	if cfg.MaxTurns <= 0 {
		cfg.MaxTurns = DefaultRefinementTurns
	}
	if cfg.MinSpeedupPct <= 0 {
		cfg.MinSpeedupPct = DefaultMinSpeedupPct
	}
	if cfg.MaxCoTSummaryChars <= 0 {
		cfg.MaxCoTSummaryChars = DefaultMaxCoTSummaryChar
	}
	if cfg.SteppingStoneK <= 0 {
		cfg.SteppingStoneK = DefaultSteppingStoneK
	}

	sysPrompt := "You are an external multi-turn RSI kernel and policy optimizer for pkg/enginekit. Use cot_history, last_cupti stall counters, and stepping_stones from MAP-Elites to propose a targeted refinement that exceeds min_speedup_pct. Respond with a single JSON object containing hypothesis, rationale, and policy (workload_rules, control_overrides, custom_params). Never attempt to disable locked cyber floors."

	var (
		res             MultiTurnProposalResult
		lastCUPTI       *CUPTIStallReport
		noImproveStreak int
	)

	for turn := 1; turn <= cfg.MaxTurns; turn++ {
		if err := ctx.Err(); err != nil {
			res.CoTSummary = SummarizeRefinementHistory(res.Turns, cfg.MaxCoTSummaryChars)
			return res, err
		}

		cotHistory := SummarizeRefinementHistory(res.Turns, cfg.MaxCoTSummaryChars)
		var stones []SteppingStone
		if cfg.Archive != nil {
			stones = cfg.Archive.SampleSteppingStones(cfg.ArchCaps, cfg.SteppingStoneK, cfg.Seed+int64(turn))
		}

		turnPayload := struct {
			Input          ProposalInput     `json:"input"`
			Turn           int               `json:"turn"`
			MaxTurns       int               `json:"max_turns"`
			MinSpeedupPct  float64           `json:"min_speedup_pct"`
			CoTHistory     string            `json:"cot_history,omitempty"`
			LastCUPTI      *CUPTIStallReport `json:"last_cupti,omitempty"`
			SteppingStones []SteppingStone   `json:"stepping_stones,omitempty"`
		}{
			Input:          input,
			Turn:           turn,
			MaxTurns:       cfg.MaxTurns,
			MinSpeedupPct:  cfg.MinSpeedupPct,
			CoTHistory:     cotHistory,
			LastCUPTI:      lastCUPTI,
			SteppingStones: stones,
		}

		content, err := p.callChatCompletionPayload(ctx, sysPrompt, turnPayload, 768)
		if err != nil {
			res.CoTSummary = SummarizeRefinementHistory(res.Turns, cfg.MaxCoTSummaryChars)
			return res, fmt.Errorf("turn %d propose: %w", turn, err)
		}
		var prop Proposal
		if err := json.Unmarshal([]byte(content), &prop); err != nil {
			res.CoTSummary = SummarizeRefinementHistory(res.Turns, cfg.MaxCoTSummaryChars)
			return res, fmt.Errorf("turn %d parse proposal JSON: %w", turn, err)
		}

		outcome, evalErr := evalFn(ctx, turn, prop)
		if evalErr != nil {
			res.CoTSummary = SummarizeRefinementHistory(res.Turns, cfg.MaxCoTSummaryChars)
			return res, fmt.Errorf("turn %d evaluate: %w", turn, evalErr)
		}

		cuptiCopy := outcome.CUPTI
		dominantStall := cuptiCopy.DominantStallPipe()
		lastCUPTI = &cuptiCopy

		speedupPct, reward, qualified := AntiOutlierSpeedupReward(outcome.BaselineUS, outcome.CandidateUS, cfg.MinSpeedupPct)
		if outcome.Error != "" {
			qualified = false
			reward = 0
		}

		decision := "filtered"
		improved := false
		if outcome.Error != "" {
			decision = "error"
		} else if qualified {
			decision = "qualified"
			if cfg.Archive != nil {
				arch := outcome.ArchCaps
				if arch == "" {
					arch = cfg.ArchCaps
				}
				cfg.Archive.Insert(SteppingStone{
					ID:              fmt.Sprintf("mt-turn-%d", turn),
					ArchCaps:        arch,
					OpFamily:        outcome.OpFamily,
					KernelBefore:    outcome.KernelBefore,
					KernelAfter:     outcome.KernelAfter,
					Backend:         outcome.Backend,
					Hypothesis:      prop.Hypothesis,
					Rationale:       prop.Rationale,
					CoTSummary:      prop.Rationale,
					SourceRef:       outcome.SourceRef,
					CandidateDigest: outcome.CandidateDigest,
					BaselineUS:      outcome.BaselineUS,
					CandidateUS:     outcome.CandidateUS,
					SpeedupPct:      speedupPct,
					Reward:          reward,
					BitExactSafe:    outcome.BitExactSafe,
					CUPTI:           cuptiCopy,
					InsertedTurn:    turn,
				})
			}
			if !res.HasQualifiedBest || reward > res.BestReward || (reward == res.BestReward && speedupPct > res.BestSpeedupPct) {
				res.BestProposal = prop
				res.HasQualifiedBest = true
				res.BestSpeedupPct = speedupPct
				res.BestReward = reward
				improved = true
			}
		}

		res.Turns = append(res.Turns, RefinementTurnTrace{
			Turn:          turn,
			Hypothesis:    prop.Hypothesis,
			Rationale:     prop.Rationale,
			CoTSummary:    prop.Rationale,
			BaselineUS:    outcome.BaselineUS,
			CandidateUS:   outcome.CandidateUS,
			SpeedupPct:    speedupPct,
			Reward:        reward,
			Qualified:     qualified,
			DominantStall: dominantStall,
			CUPTI:         &cuptiCopy,
			Decision:      decision,
			Error:         outcome.Error,
		})

		if improved {
			noImproveStreak = 0
		} else {
			noImproveStreak++
			if cfg.StopOnNoImproveTurns > 0 && noImproveStreak >= cfg.StopOnNoImproveTurns {
				res.EarlyStopped = true
				break
			}
		}
	}

	res.CoTSummary = SummarizeRefinementHistory(res.Turns, cfg.MaxCoTSummaryChars)
	return res, nil
}

func (p *OpenAICompatProposer) callChatCompletion(ctx context.Context, systemPrompt string, input ProposalInput, maxTokens int) (string, error) {
	return p.callChatCompletionPayload(ctx, systemPrompt, input, maxTokens)
}

func (p *OpenAICompatProposer) callChatCompletionPayload(ctx context.Context, systemPrompt string, payload any, maxTokens int) (string, error) {
	if strings.TrimSpace(p.AgentURL) == "" {
		return "", errors.New("AgentURL is required")
	}
	model := p.Model
	if model == "" {
		model = "qwen3.8-8b"
	}
	inputJSON, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}
	reqBody := map[string]any{
		"model": model,
		"messages": []map[string]string{
			{
				"role":    "system",
				"content": systemPrompt,
			},
			{
				"role":    "user",
				"content": string(inputJSON),
			},
		},
		"max_tokens": maxTokens,
	}
	rawReq, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}
	endpoint := strings.TrimRight(strings.TrimSpace(p.AgentURL), "/") + "/v1/chat/completions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawReq))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.APIKey)
	}
	resp, err := p.httpClient().Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	rawResp, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("agent endpoint HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(rawResp)))
	}
	var chatResp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rawResp, &chatResp); err != nil {
		return "", fmt.Errorf("decode chat completion: %w", err)
	}
	if len(chatResp.Choices) == 0 {
		return "", errors.New("agent returned zero choices")
	}
	return stripJSONFence(chatResp.Choices[0].Message.Content), nil
}

func stripJSONFence(s string) string {
	trimmed := strings.TrimSpace(s)
	if strings.HasPrefix(trimmed, "```") {
		if idx := strings.Index(trimmed, "\n"); idx >= 0 {
			trimmed = trimmed[idx+1:]
		}
		if end := strings.LastIndex(trimmed, "```"); end >= 0 {
			trimmed = trimmed[:end]
		}
	}
	return strings.TrimSpace(trimmed)
}
