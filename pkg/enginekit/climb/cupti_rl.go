package climb

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const (
	DefaultMinSpeedupPct      = 5.0
	MaxAntiOutlierReward      = 10.0
	DefaultMaxRefinementTurns = 8
	DefaultCoTSummaryMaxChars = 4096
)

var ErrStopRefinement = errors.New("climb: stop refinement")

type CUPTIStallCounters struct {
	StallLongScoreboardPct   float64 `json:"stall_long_scoreboard_pct,omitempty"`
	StallShortScoreboardPct  float64 `json:"stall_short_scoreboard_pct,omitempty"`
	StallWaitPct             float64 `json:"stall_wait_pct,omitempty"`
	StallBarrierPct          float64 `json:"stall_barrier_pct,omitempty"`
	StallMIOThrottlePct      float64 `json:"stall_mio_throttle_pct,omitempty"`
	StallMathPipeThrottlePct float64 `json:"stall_math_pipe_throttle_pct,omitempty"`
	StallMemThrottlePct      float64 `json:"stall_mem_throttle_pct,omitempty"`
	StallNotSelectedPct      float64 `json:"stall_not_selected_pct,omitempty"`
	SMOccupancyPct           float64 `json:"sm_occupancy_pct,omitempty"`
	RegCount                 int     `json:"reg_count,omitempty"`
	SharedMemBytes           int     `json:"shared_mem_bytes,omitempty"`
	LocalMemBytes            int     `json:"local_mem_bytes,omitempty"`
	LatencyUS                float64 `json:"latency_us,omitempty"`
}

func (c CUPTIStallCounters) DominantStallPipe() string {
	type pipeVal struct {
		name string
		val  float64
	}
	pipes := []pipeVal{
		{name: "long_scoreboard", val: c.StallLongScoreboardPct},
		{name: "short_scoreboard", val: c.StallShortScoreboardPct},
		{name: "wait", val: c.StallWaitPct},
		{name: "barrier", val: c.StallBarrierPct},
		{name: "mio_throttle", val: c.StallMIOThrottlePct},
		{name: "math_pipe_throttle", val: c.StallMathPipeThrottlePct},
		{name: "mem_throttle", val: c.StallMemThrottlePct},
		{name: "not_selected", val: c.StallNotSelectedPct},
	}
	bestName := "none"
	bestVal := 0.0
	for _, p := range pipes {
		if math.IsNaN(p.val) || math.IsInf(p.val, 0) || p.val <= 0 {
			continue
		}
		if p.val > bestVal {
			bestVal = p.val
			bestName = p.name
		}
	}
	return bestName
}

func (c CUPTIStallCounters) Summary() string {
	parts := []string{
		fmt.Sprintf("stall=%s", c.DominantStallPipe()),
	}
	if !math.IsNaN(c.SMOccupancyPct) && !math.IsInf(c.SMOccupancyPct, 0) && c.SMOccupancyPct > 0 {
		parts = append(parts, fmt.Sprintf("occ=%.1f%%", c.SMOccupancyPct))
	}
	if c.RegCount > 0 {
		parts = append(parts, fmt.Sprintf("regs=%d", c.RegCount))
	}
	if c.SharedMemBytes > 0 {
		parts = append(parts, fmt.Sprintf("smem=%dB", c.SharedMemBytes))
	}
	if c.LocalMemBytes > 0 {
		parts = append(parts, fmt.Sprintf("lmem=%dB", c.LocalMemBytes))
	}
	if !math.IsNaN(c.LatencyUS) && !math.IsInf(c.LatencyUS, 0) && c.LatencyUS > 0 {
		parts = append(parts, fmt.Sprintf("lat=%.2fus", c.LatencyUS))
	}
	return strings.Join(parts, " ")
}

func AntiOutlierSpeedupReward(baselineUS, candidateUS, minSpeedupPct float64) (speedupPct float64, reward float64, qualified bool) {
	if math.IsNaN(baselineUS) || math.IsInf(baselineUS, 0) || baselineUS <= 0 {
		return 0, 0, false
	}
	if math.IsNaN(candidateUS) || math.IsInf(candidateUS, 0) || candidateUS <= 0 {
		return 0, 0, false
	}
	if math.IsNaN(minSpeedupPct) || math.IsInf(minSpeedupPct, 0) || minSpeedupPct <= 0 {
		minSpeedupPct = DefaultMinSpeedupPct
	}
	if minSpeedupPct >= 100.0 {
		return 0, 0, false
	}

	speedupPct = ((baselineUS - candidateUS) / baselineUS) * 100.0
	if speedupPct <= minSpeedupPct {
		return speedupPct, 0, false
	}

	ratio := baselineUS / candidateUS
	minRatio := 1.0 / (1.0 - minSpeedupPct/100.0)
	excess := ratio - minRatio
	if excess <= 0 {
		return speedupPct, 0, false
	}
	reward = math.Log1p(excess)
	if reward > MaxAntiOutlierReward {
		reward = MaxAntiOutlierReward
	}
	return speedupPct, reward, true
}

type RefinementTurn struct {
	Turn            int                 `json:"turn"`
	CandidateName   string              `json:"candidate_name"`
	Hypothesis      string              `json:"hypothesis,omitempty"`
	Status          string              `json:"status"`
	Reason          string              `json:"reason,omitempty"`
	StaticFindings  []string            `json:"static_findings,omitempty"`
	BaselineUS      float64             `json:"baseline_us,omitempty"`
	CandidateUS     float64             `json:"candidate_us,omitempty"`
	SpeedupPct      float64             `json:"speedup_pct,omitempty"`
	Reward          float64             `json:"reward,omitempty"`
	Qualified       bool                `json:"qualified"`
	Counters        *CUPTIStallCounters `json:"counters,omitempty"`
	SteppingStoneID string              `json:"stepping_stone_id,omitempty"`
}

func SummarizeCoTTurns(turns []RefinementTurn, maxChars int) string {
	if len(turns) == 0 {
		return ""
	}
	if maxChars <= 0 {
		maxChars = DefaultCoTSummaryMaxChars
	}

	lines := make([]string, len(turns))
	for i, t := range turns {
		var b strings.Builder
		fmt.Fprintf(&b, "T%d [%s] %s", t.Turn, t.Status, t.CandidateName)
		if t.SpeedupPct != 0 || t.Qualified {
			fmt.Fprintf(&b, " speedup=%+.2f%% reward=%.3f qual=%t", t.SpeedupPct, t.Reward, t.Qualified)
		}
		if t.Counters != nil {
			fmt.Fprintf(&b, " | cupti: %s", t.Counters.Summary())
		}
		if len(t.StaticFindings) > 0 {
			fmt.Fprintf(&b, " | static: %s", strings.Join(t.StaticFindings, "; "))
		}
		if t.Reason != "" {
			fmt.Fprintf(&b, " | reason: %s", strings.TrimSpace(t.Reason))
		}
		if t.Hypothesis != "" {
			fmt.Fprintf(&b, " | hyp: %s", strings.TrimSpace(t.Hypothesis))
		}
		lines[i] = b.String()
	}

	selected := make([]string, 0, len(lines))
	used := 0
	for i := len(lines) - 1; i >= 0; i-- {
		line := lines[i]
		addLen := len(line)
		if len(selected) > 0 {
			addLen++
		}
		if used+addLen > maxChars {
			if len(selected) == 0 && maxChars > 0 {
				if maxChars <= 3 {
					selected = append(selected, line[:maxChars])
				} else {
					selected = append(selected, line[:maxChars-3]+"...")
				}
			}
			break
		}
		selected = append(selected, line)
		used += addLen
	}

	for i, j := 0, len(selected)-1; i < j; i, j = i+1, j-1 {
		selected[i], selected[j] = selected[j], selected[i]
	}
	return strings.Join(selected, "\n")
}

type ProposeRequest struct {
	Turn           int                   `json:"turn"`
	MaxTurns       int                   `json:"max_turns"`
	ComponentID    string                `json:"component_id"`
	Plane          enginekit.EnginePlane `json:"plane"`
	Arch           string                `json:"arch,omitempty"`
	BaselineUS     float64               `json:"baseline_us,omitempty"`
	BestUS         float64               `json:"best_us,omitempty"`
	CoTSummary     string                `json:"cot_summary,omitempty"`
	History        []RefinementTurn      `json:"history,omitempty"`
	SteppingStones []MAPElitesEntry      `json:"stepping_stones,omitempty"`
}

type MultiTurnProposer interface {
	Propose(ctx context.Context, req ProposeRequest) (HotReloadCandidate, string, error)
}

type CUPTIProfiler interface {
	Profile(ctx context.Context, cand HotReloadCandidate, rec enginekit.HotReloadReceipt) (CUPTIStallCounters, error)
}
