package agent

import (
	"errors"
	"fmt"
	"strings"

	"firstfoundation.si/trantor/internal/ctxmmu"
)

const (
	Tier1ClearedToolStub     = "[Old tool result content cleared]"
	RolloverCheckpointPrefix = "[trantor:rollover-checkpoint]\n"
)

var (
	ErrBatchAtomicityViolation   = errors.New("agent: tool-call batch atomicity violation")
	ErrToolCallMatchingViolation = errors.New("agent: tool-call matching violation")
)

type TwoTierCompactResult struct {
	Tier               ctxmmu.RolloverTier
	TokensBefore       int
	TokensAfter        int
	ClearedToolOutputs int
	ClearedBatches     int
	DroppedTurns       int
	Receipt            *ctxmmu.RolloverCheckpointReceipt
	ReceiptJSON        []byte
}

type messageUnit struct {
	start   int
	end     int
	isBatch bool
}

func VerifyToolCallInvariants(messages []Message) error {
	for i := 0; i < len(messages); i++ {
		msg := messages[i]
		if len(msg.ToolCalls) > 0 {
			expected := make(map[string]struct{}, len(msg.ToolCalls))
			for _, tc := range msg.ToolCalls {
				if strings.TrimSpace(tc.ID) == "" {
					return fmt.Errorf("%w: assistant message %d has empty tool_call id", ErrToolCallMatchingViolation, i)
				}
				expected[tc.ID] = struct{}{}
			}
			seen := make(map[string]struct{}, len(expected))
			j := i + 1
			for j < len(messages) && isMessageToolResult(messages[j]) {
				callID := messages[j].ToolCallID
				if _, ok := expected[callID]; !ok {
					return fmt.Errorf("%w: tool result %d has unmatched tool_call_id %q", ErrToolCallMatchingViolation, j, callID)
				}
				if _, dup := seen[callID]; dup {
					return fmt.Errorf("%w: tool result %d duplicates tool_call_id %q", ErrToolCallMatchingViolation, j, callID)
				}
				seen[callID] = struct{}{}
				j++
			}
			if len(seen) != len(expected) {
				return fmt.Errorf("%w: assistant message %d declared %d tool calls, got %d contiguous tool results", ErrBatchAtomicityViolation, i, len(expected), len(seen))
			}
			i = j - 1
			continue
		}
		if isMessageToolResult(msg) {
			return fmt.Errorf("%w: orphan tool result at index %d (tool_call_id=%q)", ErrToolCallMatchingViolation, i, msg.ToolCallID)
		}
	}
	return nil
}

func leadingSystemPrefixEnd(messages []Message) int {
	pfxEnd := -1
	for i := 0; i < len(messages); i++ {
		if messages[i].Role == RoleSystem || messages[i].Role == "system" {
			pfxEnd = i
		} else {
			break
		}
	}
	return pfxEnd
}

func groupAtomicUnits(messages []Message, start int) []messageUnit {
	var units []messageUnit
	for i := start; i < len(messages); {
		if len(messages[i].ToolCalls) > 0 {
			j := i + 1
			for j < len(messages) && isMessageToolResult(messages[j]) {
				j++
			}
			units = append(units, messageUnit{start: i, end: j, isBatch: j > i+1})
			i = j
			continue
		}
		units = append(units, messageUnit{start: i, end: i + 1, isBatch: false})
		i++
	}
	return units
}

func ClearToolOutputsTier1(messages []Message, policy ctxmmu.TwoTierConfig) ([]Message, TwoTierCompactResult) {
	policy = policy.Normalize()
	tokensBefore := EstimateMessagesTokens(messages)
	if len(messages) == 0 || tokensBefore < policy.SoftThresholdTokens {
		return messages, TwoTierCompactResult{
			Tier:         ctxmmu.RolloverTierNone,
			TokensBefore: tokensBefore,
			TokensAfter:  tokensBefore,
		}
	}

	compactStart := leadingSystemPrefixEnd(messages) + 1
	units := groupAtomicUnits(messages, compactStart)
	if len(units) <= policy.ProtectRecentTurns {
		return messages, TwoTierCompactResult{
			Tier:         ctxmmu.RolloverTierSoft,
			TokensBefore: tokensBefore,
			TokensAfter:  tokensBefore,
		}
	}

	clearUnitLimit := len(units) - policy.ProtectRecentTurns
	out := append([]Message(nil), messages...)
	clearedOutputs := 0
	clearedBatches := 0

	for uIdx := 0; uIdx < clearUnitLimit; uIdx++ {
		u := units[uIdx]
		if !u.isBatch {
			continue
		}
		batchNeedsClear := false
		for i := u.start + 1; i < u.end; i++ {
			if out[i].Content != "" && out[i].Content != Tier1ClearedToolStub && !isCompactGoalText(out[i].Content) {
				batchNeedsClear = true
				break
			}
		}
		if !batchNeedsClear {
			continue
		}
		clearedBatches++
		for i := u.start + 1; i < u.end; i++ {
			if out[i].Content != Tier1ClearedToolStub {
				out[i].Content = Tier1ClearedToolStub
				clearedOutputs++
			}
		}
	}

	tokensAfter := EstimateMessagesTokens(out)
	return out, TwoTierCompactResult{
		Tier:               ctxmmu.RolloverTierSoft,
		TokensBefore:       tokensBefore,
		TokensAfter:        tokensAfter,
		ClearedToolOutputs: clearedOutputs,
		ClearedBatches:     clearedBatches,
	}
}

func RunTwoTierRollover(messages []Message, policy ctxmmu.TwoTierConfig, sessionID, goal string) ([]Message, TwoTierCompactResult, error) {
	policy = policy.Normalize()
	tokensBefore := EstimateMessagesTokens(messages)
	tier := ctxmmu.EvaluateTwoTier(tokensBefore, policy)
	if tier == ctxmmu.RolloverTierNone {
		return messages, TwoTierCompactResult{
			Tier:         ctxmmu.RolloverTierNone,
			TokensBefore: tokensBefore,
			TokensAfter:  tokensBefore,
		}, nil
	}

	afterT1, res := ClearToolOutputsTier1(messages, policy)
	if res.TokensAfter < policy.HardThresholdTokens {
		if err := VerifyToolCallInvariants(afterT1); err != nil {
			return nil, TwoTierCompactResult{}, err
		}
		return afterT1, res, nil
	}

	compactStart := leadingSystemPrefixEnd(afterT1) + 1
	units := groupAtomicUnits(afterT1, compactStart)
	if len(units) <= policy.ProtectRecentTurns {
		if err := VerifyToolCallInvariants(afterT1); err != nil {
			return nil, TwoTierCompactResult{}, err
		}
		return afterT1, res, nil
	}

	dropUnitLimit := len(units) - policy.ProtectRecentTurns
	protectStart := units[dropUnitLimit].start
	goalIdx := lastMessageGoalInRange(afterT1, compactStart, protectStart)

	activeFiles, recentOutcomes := extractRolloverMetadata(messages, compactStart, protectStart)
	if strings.TrimSpace(goal) == "" {
		if goalIdx >= 0 {
			goal = strings.TrimSpace(afterT1[goalIdx].Content)
		} else if compactStart < protectStart {
			goal = strings.TrimSpace(afterT1[compactStart].Content)
		}
	}
	if len(goal) > 256 {
		goal = goal[:256]
	}

	droppedTurns := 0
	for i := compactStart; i < protectStart; i++ {
		if i == goalIdx {
			continue
		}
		droppedTurns++
	}

	receipt := ctxmmu.RolloverCheckpointReceipt{
		SchemaVersion:        1,
		SessionID:            sessionID,
		Goal:                 goal,
		TokensBefore:         tokensBefore,
		ClearedToolOutputs:   res.ClearedToolOutputs,
		ClearedBatches:       res.ClearedBatches,
		DroppedTurns:         droppedTurns,
		ProtectedRecentTurns: policy.ProtectRecentTurns,
		ActiveFiles:          activeFiles,
		RecentToolOutcomes:   recentOutcomes,
		InvariantsPreserved:  []string{"BatchAtomicity", "ToolCallMatching"},
	}

	receiptJSON, err := ctxmmu.MarshalRolloverReceipt(&receipt, policy.MaxReceiptBytes)
	if err != nil {
		return nil, TwoTierCompactResult{}, err
	}

	buildOut := func(raw []byte) []Message {
		cpMsg := Message{
			Role:    RoleUser,
			Content: RolloverCheckpointPrefix + string(raw),
		}
		out := make([]Message, 0, compactStart+2+len(afterT1)-protectStart)
		if compactStart > 0 {
			out = append(out, afterT1[:compactStart]...)
		}
		if goalIdx >= 0 {
			out = append(out, afterT1[goalIdx])
		}
		out = append(out, cpMsg)
		out = append(out, afterT1[protectStart:]...)
		return out
	}

	out := buildOut(receiptJSON)
	receipt.TokensAfter = EstimateMessagesTokens(out)
	receiptJSON, err = ctxmmu.MarshalRolloverReceipt(&receipt, policy.MaxReceiptBytes)
	if err != nil {
		return nil, TwoTierCompactResult{}, err
	}
	out = buildOut(receiptJSON)

	if err := VerifyToolCallInvariants(out); err != nil {
		return nil, TwoTierCompactResult{}, err
	}

	receiptCopy := receipt
	return out, TwoTierCompactResult{
		Tier:               ctxmmu.RolloverTierHard,
		TokensBefore:       tokensBefore,
		TokensAfter:        EstimateMessagesTokens(out),
		ClearedToolOutputs: res.ClearedToolOutputs,
		ClearedBatches:     res.ClearedBatches,
		DroppedTurns:       droppedTurns,
		Receipt:            &receiptCopy,
		ReceiptJSON:        receiptJSON,
	}, nil
}

func extractRolloverMetadata(messages []Message, start, end int) ([]string, []ctxmmu.RolloverToolOutcome) {
	seenFiles := make(map[string]struct{})
	var files []string
	var outcomes []ctxmmu.RolloverToolOutcome

	for i := start; i < end && i < len(messages); i++ {
		msg := messages[i]
		for _, tc := range msg.ToolCalls {
			for _, p := range decodedToolPaths(tc.Function.Arguments) {
				if _, ok := seenFiles[p]; !ok {
					seenFiles[p] = struct{}{}
					files = append(files, p)
				}
			}
		}
		if isMessageToolResult(msg) {
			summary := strings.TrimSpace(msg.Content)
			if len(summary) > 120 {
				summary = summary[:120]
			}
			outcomes = append(outcomes, ctxmmu.RolloverToolOutcome{
				ToolName: msg.Name,
				CallID:   msg.ToolCallID,
				IsError:  msg.ToolResultIsError,
				Summary:  summary,
			})
		}
	}
	if len(outcomes) > 16 {
		outcomes = outcomes[len(outcomes)-16:]
	}
	return files, outcomes
}
