package cybermask

import (
	"errors"
	"fmt"
	"strings"
)

const (
	MaxContrastiveLedgerTokens = 28
	bitsPerInt32Word           = 32
)

var (
	ErrBitmaskShapeMismatch = errors.New("cybermask: bitmask length does not match vocabulary")
	ErrInvalidForcedStop    = errors.New("cybermask: forced stop token out of vocabulary range")
	ErrMidCacheExcision     = errors.New("cybermask: mid-cache KV excision forbidden; only tail-only rewind preserves exact RoPE")
	ErrInvalidRewindPos     = errors.New("cybermask: invalid KV rewind position")
)

func BitmaskWordCount(vocabSize int) int {
	if vocabSize <= 0 {
		return 0
	}
	return (vocabSize + bitsPerInt32Word - 1) / bitsPerInt32Word
}

func IngestFactoredBitmask(dst, policyMask, factoredMask []int32, vocabSize, forcedStop int) ([]int32, error) {
	if vocabSize <= 0 {
		return nil, ErrBitmaskShapeMismatch
	}
	words := BitmaskWordCount(vocabSize)
	if len(factoredMask) != words {
		return nil, fmt.Errorf("%w: factored len=%d want=%d", ErrBitmaskShapeMismatch, len(factoredMask), words)
	}
	if len(policyMask) != 0 && len(policyMask) != words {
		return nil, fmt.Errorf("%w: policy len=%d want=%d", ErrBitmaskShapeMismatch, len(policyMask), words)
	}
	if forcedStop < -1 || forcedStop >= vocabSize {
		return nil, fmt.Errorf("%w: %d not in [-1,%d)", ErrInvalidForcedStop, forcedStop, vocabSize)
	}

	if cap(dst) < words {
		dst = make([]int32, words)
	} else {
		dst = dst[:words]
	}

	var anySet uint32
	if len(policyMask) == 0 {
		for i := 0; i < words; i++ {
			w := uint32(factoredMask[i])
			dst[i] = int32(w)
			anySet |= w
		}
	} else {
		for i := 0; i < words; i++ {
			w := uint32(policyMask[i]) & uint32(factoredMask[i])
			dst[i] = int32(w)
			anySet |= w
		}
	}

	if tail := vocabSize & 31; tail != 0 {
		tailMask := uint32(1)<<uint(tail) - 1
		last := uint32(dst[words-1]) & tailMask
		dst[words-1] = int32(last)
		anySet = 0
		for i := 0; i < words; i++ {
			anySet |= uint32(dst[i])
		}
	}

	if anySet == 0 && forcedStop >= 0 {
		dst[forcedStop>>5] = int32(uint32(1) << uint(forcedStop&31))
	}
	return dst, nil
}

func AlignRooflineSpanBucket(span int) int {
	switch {
	case span <= 1:
		return 1
	case span <= 4:
		return 4
	case span <= 8:
		return 8
	default:
		return 16
	}
}

type TailRewindPlan struct {
	OldPosition     int  `json:"old_position"`
	NewPosition     int  `json:"new_position"`
	TruncatedTokens int  `json:"truncated_tokens"`
	RoPEExact       bool `json:"rope_exact"`
}

func PlanTailOnlyRewind(currentPos, rewindTo int, excisedStart, excisedEnd int) (TailRewindPlan, error) {
	if currentPos < 0 || rewindTo < 0 || rewindTo > currentPos {
		return TailRewindPlan{}, fmt.Errorf("%w: current=%d rewind_to=%d", ErrInvalidRewindPos, currentPos, rewindTo)
	}
	if excisedStart >= 0 && excisedEnd >= 0 && excisedEnd < currentPos {
		return TailRewindPlan{}, fmt.Errorf("%w: range [%d,%d) precedes tail %d", ErrMidCacheExcision, excisedStart, excisedEnd, currentPos)
	}
	return TailRewindPlan{
		OldPosition:     currentPos,
		NewPosition:     rewindTo,
		TruncatedTokens: currentPos - rewindTo,
		RoPEExact:       true,
	}, nil
}

func AppendContrastiveLedgerLine(ledger []string, stage, code, detail string, maxTokens int) ([]string, string) {
	if maxTokens <= 0 || maxTokens > MaxContrastiveLedgerTokens {
		maxTokens = MaxContrastiveLedgerTokens
	}
	cleanStage := sanitizeLedgerAtom(stage, "stage")
	cleanCode := sanitizeLedgerAtom(code, "err")
	prefix := fmt.Sprintf("FAIL %s %s:", cleanStage, cleanCode)
	tokens := strings.Fields(prefix)

	detailFields := strings.Fields(strings.TrimSpace(detail))
	remaining := maxTokens - len(tokens)
	if remaining > 0 && len(detailFields) > 0 {
		if len(detailFields) > remaining {
			detailFields = detailFields[:remaining]
		}
		tokens = append(tokens, detailFields...)
	}
	if len(tokens) > maxTokens {
		tokens = tokens[:maxTokens]
	}
	line := strings.Join(tokens, " ")
	return append(ledger, line), line
}

func sanitizeLedgerAtom(v, fallback string) string {
	v = strings.TrimSpace(v)
	if v == "" {
		return fallback
	}
	fields := strings.Fields(v)
	if len(fields) == 0 {
		return fallback
	}
	return fields[0]
}
