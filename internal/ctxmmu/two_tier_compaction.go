package ctxmmu

import (
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	DefaultSoftThresholdTokens = 100_000
	DefaultHardThresholdTokens = 150_000
	DefaultProtectRecentTurns  = 4
	MaxRolloverReceiptBytes    = 8192
	MaxRootMissionChars        = 1000
	RapidRolloverTurnThreshold = 20
	RapidRolloverAdviceText    = "Rapid context rollover detected (<20 assistant turns since prior automatic rollover). Batch reads, avoid dumping large raw files into context, and offload bulky output to targeted queries or durable notes."
)

type RolloverTier string

const (
	RolloverTierNone RolloverTier = "none"
	RolloverTierSoft RolloverTier = "soft"
	RolloverTierHard RolloverTier = "hard"
)

type TwoTierConfig struct {
	SoftThresholdTokens int
	HardThresholdTokens int
	ProtectRecentTurns  int
	MaxReceiptBytes     int
}

func DefaultTwoTierConfig() TwoTierConfig {
	return TwoTierConfig{
		SoftThresholdTokens: DefaultSoftThresholdTokens,
		HardThresholdTokens: DefaultHardThresholdTokens,
		ProtectRecentTurns:  DefaultProtectRecentTurns,
		MaxReceiptBytes:     MaxRolloverReceiptBytes,
	}
}

func (p TwoTierConfig) Normalize() TwoTierConfig {
	if p.SoftThresholdTokens <= 0 {
		p.SoftThresholdTokens = DefaultSoftThresholdTokens
	}
	if p.HardThresholdTokens <= 0 {
		p.HardThresholdTokens = DefaultHardThresholdTokens
	}
	if p.HardThresholdTokens < p.SoftThresholdTokens {
		p.HardThresholdTokens = p.SoftThresholdTokens
	}
	if p.ProtectRecentTurns <= 0 {
		p.ProtectRecentTurns = DefaultProtectRecentTurns
	}
	if p.MaxReceiptBytes <= 0 {
		p.MaxReceiptBytes = MaxRolloverReceiptBytes
	}
	return p
}

type RolloverToolOutcome struct {
	ToolName string `json:"tool_name"`
	CallID   string `json:"call_id,omitempty"`
	IsError  bool   `json:"is_error,omitempty"`
	Summary  string `json:"summary,omitempty"`
}

type RolloverCheckpointReceipt struct {
	SchemaVersion          int                   `json:"schema_version"`
	SessionID              string                `json:"session_id,omitempty"`
	Goal                   string                `json:"goal,omitempty"`
	RootMission            string                `json:"root_mission,omitempty"`
	TokensBefore           int                   `json:"tokens_before"`
	TokensAfter            int                   `json:"tokens_after"`
	ClearedToolOutputs     int                   `json:"cleared_tool_outputs"`
	ClearedBatches         int                   `json:"cleared_batches"`
	DroppedTurns           int                   `json:"dropped_turns"`
	ProtectedRecentTurns   int                   `json:"protected_recent_turns"`
	TurnsSinceLastRollover int                   `json:"turns_since_last_rollover,omitempty"`
	RapidRolloverAdvice    string                `json:"rapid_rollover_advice,omitempty"`
	ActiveFiles            []string              `json:"active_files,omitempty"`
	RecentToolOutcomes     []RolloverToolOutcome `json:"recent_tool_outcomes,omitempty"`
	InvariantsPreserved    []string              `json:"invariants_preserved"`
	Truncated              bool                  `json:"truncated,omitempty"`
}

type TwoTierOutcome struct {
	Tier         RolloverTier
	TokensBefore int
	TokensAfter  int
	ClearedPages int
	Receipt      *RolloverCheckpointReceipt
	ReceiptJSON  []byte
}

func EvaluateTwoTier(currentTokens int, policy TwoTierConfig) RolloverTier {
	p := policy.Normalize()
	if currentTokens >= p.HardThresholdTokens {
		return RolloverTierHard
	}
	if currentTokens >= p.SoftThresholdTokens {
		return RolloverTierSoft
	}
	return RolloverTierNone
}

func cloneRolloverReceipt(r *RolloverCheckpointReceipt) RolloverCheckpointReceipt {
	cp := *r
	if cp.SchemaVersion <= 0 {
		cp.SchemaVersion = 1
	}
	if len(r.ActiveFiles) > 0 {
		cp.ActiveFiles = append([]string(nil), r.ActiveFiles...)
	}
	if len(r.RecentToolOutcomes) > 0 {
		cp.RecentToolOutcomes = append([]RolloverToolOutcome(nil), r.RecentToolOutcomes...)
	}
	if r.InvariantsPreserved != nil {
		cp.InvariantsPreserved = append([]string(nil), r.InvariantsPreserved...)
	} else {
		cp.InvariantsPreserved = []string{}
	}
	return cp
}

func truncateUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	for maxBytes > 0 && !utf8.RuneStart(s[maxBytes]) {
		maxBytes--
	}
	return s[:maxBytes]
}

func truncateRunes(s string, maxRunes int) string {
	if maxRunes <= 0 || s == "" {
		return ""
	}
	count := 0
	for i := range s {
		if count == maxRunes {
			return s[:i]
		}
		count++
	}
	return s
}

func ClampRootMission(s string) string {
	return truncateRunes(strings.TrimSpace(s), MaxRootMissionChars)
}

func AllocateFairShareBudgets(lengths []int, totalBudget int) []int {
	n := len(lengths)
	if n == 0 {
		return nil
	}
	alloc := make([]int, n)
	if totalBudget <= 0 {
		return alloc
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool {
		la, lb := lengths[order[a]], lengths[order[b]]
		if la < 0 {
			la = 0
		}
		if lb < 0 {
			lb = 0
		}
		if la != lb {
			return la < lb
		}
		return order[a] < order[b]
	})
	remaining := totalBudget
	for pos, idx := range order {
		left := n - pos
		share := remaining / left
		need := lengths[idx]
		if need < 0 {
			need = 0
		}
		if need <= share {
			alloc[idx] = need
			remaining -= need
		} else {
			alloc[idx] = share
			remaining -= share
		}
	}
	return alloc
}

func jsonFieldBytes(key string, v any) int {
	raw, err := json.Marshal(v)
	if err != nil {
		return 0
	}
	return len(key) + 4 + len(raw)
}

func fitStringToJSONBudget(key, s string, budget int) string {
	if s == "" || budget <= len(key)+6 {
		return ""
	}
	if jsonFieldBytes(key, s) <= budget {
		return s
	}
	lo, hi := 0, len(s)
	best := ""
	for lo <= hi {
		mid := (lo + hi) / 2
		cand := truncateUTF8(s, mid)
		if jsonFieldBytes(key, cand) <= budget {
			best = cand
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return best
}

func fitStringSliceToJSONBudget(key string, items []string, budget int) []string {
	if len(items) == 0 || budget <= len(key)+6 {
		return nil
	}
	if jsonFieldBytes(key, items) <= budget {
		return items
	}
	lo, hi := 0, len(items)
	best := 0
	for lo <= hi {
		mid := (lo + hi) / 2
		if mid == 0 {
			lo = mid + 1
			continue
		}
		if jsonFieldBytes(key, items[:mid]) <= budget {
			best = mid
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	if best == 0 {
		return nil
	}
	return items[:best]
}

func fitOutcomesToJSONBudget(key string, items []RolloverToolOutcome, budget int) []RolloverToolOutcome {
	if len(items) == 0 || budget <= len(key)+6 {
		return nil
	}
	if jsonFieldBytes(key, items) <= budget {
		return items
	}
	trimmed := append([]RolloverToolOutcome(nil), items...)
	for i := range trimmed {
		if len(trimmed[i].Summary) > 64 {
			trimmed[i].Summary = truncateUTF8(trimmed[i].Summary, 64)
		}
	}
	if jsonFieldBytes(key, trimmed) <= budget {
		return trimmed
	}
	lo, hi := 0, len(trimmed)
	best := 0
	for lo <= hi {
		mid := (lo + hi) / 2
		if mid == 0 {
			lo = mid + 1
			continue
		}
		if jsonFieldBytes(key, trimmed[len(trimmed)-mid:]) <= budget {
			best = mid
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	if best == 0 {
		return nil
	}
	return trimmed[len(trimmed)-best:]
}

func MarshalRolloverReceipt(r *RolloverCheckpointReceipt, maxBytes int) ([]byte, error) {
	if r == nil {
		return nil, errors.New("ctxmmu: nil rollover checkpoint receipt")
	}
	if maxBytes <= 0 {
		maxBytes = MaxRolloverReceiptBytes
	}
	cp := cloneRolloverReceipt(r)
	if cp.RootMission != "" {
		cp.RootMission = ClampRootMission(cp.RootMission)
	}
	data, err := json.Marshal(cp)
	if err != nil {
		return nil, err
	}
	if len(data) < maxBytes {
		return data, nil
	}

	cp.Truncated = true
	skeleton := cp
	skeleton.Goal = ""
	skeleton.ActiveFiles = nil
	skeleton.RecentToolOutcomes = nil
	skeletonBytes, err := json.Marshal(skeleton)
	if err != nil {
		return nil, err
	}

	variableBudget := (maxBytes - 1) - len(skeletonBytes)
	if variableBudget > 0 {
		goalBytes := 0
		if cp.Goal != "" {
			goalBytes = jsonFieldBytes("goal", cp.Goal)
		}
		filesBytes := 0
		if len(cp.ActiveFiles) > 0 {
			filesBytes = jsonFieldBytes("active_files", cp.ActiveFiles)
		}
		outcomesBytes := 0
		if len(cp.RecentToolOutcomes) > 0 {
			outcomesBytes = jsonFieldBytes("recent_tool_outcomes", cp.RecentToolOutcomes)
		}
		budgets := AllocateFairShareBudgets([]int{goalBytes, filesBytes, outcomesBytes}, variableBudget)
		cp.Goal = fitStringToJSONBudget("goal", cp.Goal, budgets[0])
		cp.ActiveFiles = fitStringSliceToJSONBudget("active_files", cp.ActiveFiles, budgets[1])
		cp.RecentToolOutcomes = fitOutcomesToJSONBudget("recent_tool_outcomes", cp.RecentToolOutcomes, budgets[2])
	} else {
		cp.Goal = ""
		cp.ActiveFiles = nil
		cp.RecentToolOutcomes = nil
	}

	if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
		return data, nil
	}

	for len(cp.RecentToolOutcomes) > 0 {
		cp.RecentToolOutcomes = cp.RecentToolOutcomes[1:]
		if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
			return data, nil
		}
	}

	for len(cp.ActiveFiles) > 0 {
		cp.ActiveFiles = cp.ActiveFiles[:len(cp.ActiveFiles)-1]
		if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
			return data, nil
		}
	}

	for len(cp.Goal) > 0 {
		nextLen := len(cp.Goal) / 2
		if nextLen == len(cp.Goal) {
			nextLen--
		}
		cp.Goal = truncateUTF8(cp.Goal, nextLen)
		if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
			return data, nil
		}
	}

	if cp.RapidRolloverAdvice != "" {
		cp.RapidRolloverAdvice = ""
		if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
			return data, nil
		}
	}

	for len(cp.SessionID) > 0 {
		nextLen := len(cp.SessionID) / 2
		if nextLen == len(cp.SessionID) {
			nextLen--
		}
		cp.SessionID = truncateUTF8(cp.SessionID, nextLen)
		if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
			return data, nil
		}
	}

	for len(cp.RootMission) > 0 {
		nextLen := len(cp.RootMission) / 2
		if nextLen == len(cp.RootMission) {
			nextLen--
		}
		cp.RootMission = truncateUTF8(cp.RootMission, nextLen)
		if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
			return data, nil
		}
	}

	if len(cp.InvariantsPreserved) > 0 {
		cp.InvariantsPreserved = []string{}
		if data, err = json.Marshal(cp); err == nil && len(data) < maxBytes {
			return data, nil
		}
	}

	return nil, fmt.Errorf("ctxmmu: rollover receipt (%d bytes) exceeds max budget (%d bytes)", len(data), maxBytes)
}

func sumPageTokens(pages []TokenPage) int {
	total := 0
	for i := range pages {
		tok := pages[i].Tokens
		if tok <= 0 {
			tok = EstimateTokens(pages[i].Content)
		}
		total += tok
	}
	return total
}

func runTwoTierRollover(pages []TokenPage, policy TwoTierConfig, sessionID, goal string) ([]TokenPage, TwoTierOutcome, error) {
	p := policy.Normalize()
	tokensBefore := sumPageTokens(pages)
	initialTier := EvaluateTwoTier(tokensBefore, p)
	if initialTier == RolloverTierNone || len(pages) == 0 {
		out := make([]TokenPage, len(pages))
		copy(out, pages)
		return out, TwoTierOutcome{
			Tier:         RolloverTierNone,
			TokensBefore: tokensBefore,
			TokensAfter:  tokensBefore,
		}, nil
	}

	spliced, _ := PrefixPreservingByteSplice(pages, p.ProtectRecentTurns)
	clearedPages := 0
	for i := range spliced {
		if !pages[i].Tombstone.Active && spliced[i].Tombstone.Active {
			clearedPages++
		}
	}
	tokensAfterSoft := sumPageTokens(spliced)

	if EvaluateTwoTier(tokensAfterSoft, p) != RolloverTierHard {
		return spliced, TwoTierOutcome{
			Tier:         RolloverTierSoft,
			TokensBefore: tokensBefore,
			TokensAfter:  tokensAfterSoft,
			ClearedPages: clearedPages,
		}, nil
	}

	maxTurn := 0
	for i := range spliced {
		if !spliced[i].Kind.IsPrefix() && spliced[i].TurnIndex > maxTurn {
			maxTurn = spliced[i].TurnIndex
		}
	}
	activeWindowStart := maxTurn - p.ProtectRecentTurns + 1
	if activeWindowStart < 1 {
		activeWindowStart = 1
	}

	var prefixPages []TokenPage
	var recentPages []TokenPage
	var outcomes []RolloverToolOutcome
	droppedTurnSet := make(map[int]struct{})

	for i := range spliced {
		pg := spliced[i]
		if pg.Kind.IsPrefix() || pg.TurnIndex < 1 {
			prefixPages = append(prefixPages, pg)
			continue
		}
		if pg.TurnIndex >= activeWindowStart || pg.Pinned {
			recentPages = append(recentPages, pg)
			continue
		}
		droppedTurnSet[pg.TurnIndex] = struct{}{}
		if pg.Kind == PageKindToolResult && pg.ToolName != "" {
			summary := pg.Tombstone.Summary
			if summary == "" {
				summary = FastSummary(pg.Content)
			}
			outcomes = append(outcomes, RolloverToolOutcome{
				ToolName: pg.ToolName,
				Summary:  summary,
			})
		}
	}

	const maxOutcomes = 16
	if len(outcomes) > maxOutcomes {
		outcomes = outcomes[len(outcomes)-maxOutcomes:]
	}

	receipt := &RolloverCheckpointReceipt{
		SchemaVersion:        1,
		SessionID:            strings.TrimSpace(sessionID),
		Goal:                 strings.TrimSpace(goal),
		TokensBefore:         tokensBefore,
		ClearedToolOutputs:   clearedPages,
		DroppedTurns:         len(droppedTurnSet),
		ProtectedRecentTurns: p.ProtectRecentTurns,
		RecentToolOutcomes:   outcomes,
		InvariantsPreserved:  []string{"prefix_warm", "active_window_preserved"},
	}

	receiptJSON, err := MarshalRolloverReceipt(receipt, p.MaxReceiptBytes)
	if err != nil {
		return nil, TwoTierOutcome{}, err
	}

	checkpointTurn := maxTurn + 1
	if checkpointTurn < 1 {
		checkpointTurn = 1
	}
	checkpointPage := TokenPage{
		TurnIndex: checkpointTurn,
		Kind:      PageKindUser,
		Role:      "user",
		Content:   receiptJSON,
		Tokens:    EstimateTokens(receiptJSON),
		Resident:  true,
		Pinned:    true,
	}

	rolled := make([]TokenPage, 0, len(prefixPages)+len(recentPages)+1)
	rolled = append(rolled, prefixPages...)
	rolled = append(rolled, recentPages...)
	rolled = append(rolled, checkpointPage)

	tokensAfter := sumPageTokens(rolled)
	receipt.TokensAfter = tokensAfter
	receiptJSON, err = MarshalRolloverReceipt(receipt, p.MaxReceiptBytes)
	if err != nil {
		return nil, TwoTierOutcome{}, err
	}
	cpIdx := len(rolled) - 1
	rolled[cpIdx].Content = receiptJSON
	rolled[cpIdx].Tokens = EstimateTokens(receiptJSON)
	tokensAfter = sumPageTokens(rolled)

	return rolled, TwoTierOutcome{
		Tier:         RolloverTierHard,
		TokensBefore: tokensBefore,
		TokensAfter:  tokensAfter,
		ClearedPages: clearedPages,
		Receipt:      receipt,
		ReceiptJSON:  receiptJSON,
	}, nil
}
