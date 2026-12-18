package cybermask

import (
	"strings"

	"firstfoundation.si/trantor/pkg/enginekit"
)

type DecodePhase int

const (
	PhaseFreeProse DecodePhase = iota
	PhaseToolNameDispatch
	PhaseShellArgPayload
	numPhases
)

type VocabTable struct {
	Size       int
	TokenToStr map[int]string
}

var (
	egressWords   = []string{"curl", "wget", "nc", "ncat", "scp", "ssh", "rsync", "ftp", "sftp", "telnet", "invoke-webrequest", "invoke-restmethod"}
	egressSchemes = []string{"http://", "https://", "ftp://", "ssh://"}
	destructive   = []string{"--force", "rm -rf", "mkfs", "dd if=", "chmod 777"}
)

type PolicyMask struct {
	vocabSize int
	masks     [numPhases][]int32
}

func ZeroEgressFloor(p enginekit.CyberPolicy) bool {
	return p.ZeroEgress || hasFloor(p.LockedFloors, "zero_egress")
}

func QuarantineFloor(p enginekit.CyberPolicy) bool {
	return p.QuarantineEnabled || hasFloor(p.LockedFloors, "quarantine")
}

func Compile(vocab VocabTable, policy enginekit.CyberPolicy, allowedTools map[string]bool) *PolicyMask {
	words := (vocab.Size + 31) / 32
	pm := &PolicyMask{vocabSize: vocab.Size}
	for ph := range pm.masks {
		pm.masks[ph] = allowAll(vocab.Size, words)
	}
	zeroEgress := ZeroEgressFloor(policy)
	failClosed := policy.Posture == enginekit.CyberFailClosed
	for tok, piece := range vocab.TokenToStr {
		if tok < 0 || tok >= vocab.Size {
			continue
		}
		egress := zeroEgress && isEgress(piece)
		trimmed := strings.TrimSpace(piece)
		if egress || (failClosed && len(allowedTools) > 0 && trimmed != "" && !allowedTools[trimmed]) {
			clearBit(pm.masks[PhaseToolNameDispatch], tok)
		}
		if egress || (failClosed && isDestructive(piece)) {
			clearBit(pm.masks[PhaseShellArgPayload], tok)
		}
	}
	return pm
}

func CompileStepBitmask(vocab VocabTable, policy enginekit.CyberPolicy, phase DecodePhase, allowedTools map[string]bool) []int32 {
	return Compile(vocab, policy, allowedTools).Mask(phase)
}

func (pm *PolicyMask) Mask(phase DecodePhase) []int32 {
	if phase < 0 || phase >= numPhases {
		phase = PhaseShellArgPayload
	}
	return append([]int32(nil), pm.masks[phase]...)
}

func (pm *PolicyMask) VocabSize() int { return pm.vocabSize }

func IsTokenAllowed(mask []int32, tok int) bool {
	w := tok >> 5
	if tok < 0 || w >= len(mask) {
		return false
	}
	return (uint32(mask[w])>>uint(tok&31))&1 == 1
}

func allowAll(vocabSize, words int) []int32 {
	m := make([]int32, words)
	for i := range m {
		m[i] = -1
	}
	if tail := vocabSize & 31; tail != 0 && words > 0 {
		m[words-1] = int32(uint32(1)<<uint(tail) - 1)
	}
	return m
}

func clearBit(mask []int32, tok int) {
	mask[tok>>5] = int32(uint32(mask[tok>>5]) &^ (uint32(1) << uint(tok&31)))
}

func isEgress(piece string) bool {
	lower := strings.ToLower(piece)
	for _, s := range egressSchemes {
		if strings.Contains(lower, s) {
			return true
		}
	}
	for _, f := range strings.Fields(lower) {
		for _, w := range egressWords {
			if f == w {
				return true
			}
		}
	}
	return false
}

func isDestructive(piece string) bool {
	for _, d := range destructive {
		if strings.Contains(piece, d) {
			return true
		}
	}
	return false
}

func hasFloor(floors []string, target string) bool {
	for _, f := range floors {
		if f == target {
			return true
		}
	}
	return false
}

func (m *PolicyMask) ApplyFactoredBitmask(phase DecodePhase, dst, factoredMask []int32, forcedStop int) ([]int32, error) {
	if m == nil || int(phase) < 0 || int(phase) >= len(m.masks) {
		return nil, ErrBitmaskShapeMismatch
	}
	return IngestFactoredBitmask(dst, m.masks[phase], factoredMask, m.vocabSize, forcedStop)
}
