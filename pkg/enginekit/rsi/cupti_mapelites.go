package rsi

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"sync"

	"firstfoundation.si/trantor/pkg/enginekit/climb"
)

const (
	DefaultRefinementTurns   = 8
	DefaultMinSpeedupPct     = 5.0
	DefaultMaxCoTSummaryChar = 1600
	DefaultSteppingStoneK    = 3
)

type CUPTIStallReport struct {
	LongScoreboardPct  float64 `json:"long_scoreboard_pct,omitempty"`
	ShortScoreboardPct float64 `json:"short_scoreboard_pct,omitempty"`
	WaitPct            float64 `json:"wait_pct,omitempty"`
	BarrierPct         float64 `json:"barrier_pct,omitempty"`
	MIOThrottlePct     float64 `json:"mio_throttle_pct,omitempty"`
	MathPipePct        float64 `json:"math_pipe_pct,omitempty"`
	MemThrottlePct     float64 `json:"mem_throttle_pct,omitempty"`
	NotSelectedPct     float64 `json:"not_selected_pct,omitempty"`
	SMOccupancyPct     float64 `json:"sm_occupancy_pct,omitempty"`
	RegCount           int     `json:"reg_count,omitempty"`
	SharedMemBytes     int     `json:"shared_mem_bytes,omitempty"`
	LocalMemBytes      int     `json:"local_mem_bytes,omitempty"`
	LatencyUS          float64 `json:"latency_us,omitempty"`
}

func (r CUPTIStallReport) DominantStallPipe() string {
	pipes := []struct {
		name string
		val  float64
	}{
		{"long_scoreboard", r.LongScoreboardPct},
		{"short_scoreboard", r.ShortScoreboardPct},
		{"wait", r.WaitPct},
		{"barrier", r.BarrierPct},
		{"mio_throttle", r.MIOThrottlePct},
		{"math_pipe", r.MathPipePct},
		{"mem_throttle", r.MemThrottlePct},
		{"not_selected", r.NotSelectedPct},
	}
	bestName := "none"
	bestVal := 0.0
	for _, p := range pipes {
		if p.val > bestVal {
			bestVal = p.val
			bestName = p.name
		}
	}
	return bestName
}

func (r CUPTIStallReport) Summary() string {
	return fmt.Sprintf(
		"stall=%s occ=%.1f%% regs=%d smem=%dB lmem=%dB lat=%.2fus",
		r.DominantStallPipe(),
		r.SMOccupancyPct,
		r.RegCount,
		r.SharedMemBytes,
		r.LocalMemBytes,
		r.LatencyUS,
	)
}

type CUPTIProfiler interface {
	Profile(ctx context.Context, round int, prop JointProposal, eval EvalResult) (CUPTIStallReport, error)
}

func AntiOutlierSpeedupReward(baselineUS, candidateUS, minSpeedupPct float64) (speedupPct float64, reward float64, qualified bool) {
	if minSpeedupPct <= 0 {
		minSpeedupPct = DefaultMinSpeedupPct
	}
	if baselineUS <= 0 || candidateUS <= 0 ||
		math.IsNaN(baselineUS) || math.IsInf(baselineUS, 0) ||
		math.IsNaN(candidateUS) || math.IsInf(candidateUS, 0) {
		return 0, 0, false
	}
	speedupPct = ((baselineUS - candidateUS) / baselineUS) * 100.0
	if math.IsNaN(speedupPct) || math.IsInf(speedupPct, 0) || speedupPct <= minSpeedupPct {
		return speedupPct, 0, false
	}
	excess := speedupPct - minSpeedupPct
	denom := math.Log1p(100.0 - minSpeedupPct)
	if denom <= 0 {
		denom = math.Log1p(95.0)
	}
	reward = math.Log1p(excess) / denom
	if reward > 1.0 {
		reward = 1.0
	}
	return speedupPct, reward, true
}

type RefinementTurnTrace struct {
	Turn          int               `json:"turn"`
	Hypothesis    string            `json:"hypothesis,omitempty"`
	Rationale     string            `json:"rationale,omitempty"`
	CoTSummary    string            `json:"cot_summary,omitempty"`
	BaselineUS    float64           `json:"baseline_us,omitempty"`
	CandidateUS   float64           `json:"candidate_us,omitempty"`
	SpeedupPct    float64           `json:"speedup_pct,omitempty"`
	Reward        float64           `json:"reward,omitempty"`
	Qualified     bool              `json:"qualified,omitempty"`
	DominantStall string            `json:"dominant_stall,omitempty"`
	CUPTI         *CUPTIStallReport `json:"cupti,omitempty"`
	Decision      string            `json:"decision,omitempty"`
	Error         string            `json:"error,omitempty"`
}

func SummarizeRefinementHistory(turns []RefinementTurnTrace, maxChars int) string {
	if len(turns) == 0 {
		return ""
	}
	if maxChars <= 0 {
		maxChars = DefaultMaxCoTSummaryChar
	}
	lines := make([]string, 0, len(turns))
	for _, t := range turns {
		stall := t.DominantStall
		if stall == "" && t.CUPTI != nil {
			stall = t.CUPTI.DominantStallPipe()
		}
		if stall == "" {
			stall = "none"
		}
		decision := t.Decision
		if decision == "" {
			if t.Error != "" {
				decision = "error"
			} else if t.Qualified {
				decision = "qualified"
			} else {
				decision = "filtered"
			}
		}
		detail := strings.TrimSpace(t.CoTSummary)
		if detail == "" {
			detail = strings.TrimSpace(t.Hypothesis)
		}
		if t.Error != "" {
			if detail != "" {
				detail += " | err=" + strings.TrimSpace(t.Error)
			} else {
				detail = "err=" + strings.TrimSpace(t.Error)
			}
		}
		if len(detail) > 140 {
			detail = detail[:137] + "..."
		}
		line := fmt.Sprintf("T%d [%s] speedup=%.2f%% reward=%.3f stall=%s", t.Turn, decision, t.SpeedupPct, t.Reward, stall)
		if t.CUPTI != nil && (t.CUPTI.RegCount > 0 || t.CUPTI.SMOccupancyPct > 0) {
			line += fmt.Sprintf(" regs=%d occ=%.1f%%", t.CUPTI.RegCount, t.CUPTI.SMOccupancyPct)
		}
		if detail != "" {
			line += " :: " + detail
		}
		lines = append(lines, line)
	}

	selected := make([]string, 0, len(lines))
	totalLen := 0
	for i := len(lines) - 1; i >= 0; i-- {
		addLen := len(lines[i])
		if len(selected) > 0 {
			addLen++
		}
		if totalLen+addLen > maxChars {
			if len(selected) == 0 {
				if maxChars <= 3 {
					return lines[i][:maxChars]
				}
				return lines[i][:maxChars-3] + "..."
			}
			break
		}
		selected = append(selected, lines[i])
		totalLen += addLen
	}
	for i, j := 0, len(selected)-1; i < j; i, j = i+1, j-1 {
		selected[i], selected[j] = selected[j], selected[i]
	}
	return strings.Join(selected, "\n")
}

func RegBucket(regCount int) string {
	switch {
	case regCount <= 0:
		return "reg_unknown"
	case regCount <= 32:
		return "reg_le32"
	case regCount <= 64:
		return "reg_33_64"
	case regCount <= 96:
		return "reg_65_96"
	case regCount <= 128:
		return "reg_97_128"
	default:
		return "reg_gt128"
	}
}

type NicheKey struct {
	ArchCaps      string `json:"arch_caps"`
	RegBucket     string `json:"reg_bucket"`
	DominantStall string `json:"dominant_stall"`
}

func (k NicheKey) String() string {
	return k.ArchCaps + "|" + k.RegBucket + "|" + k.DominantStall
}

type SteppingStone struct {
	ID              string           `json:"id,omitempty"`
	ArchCaps        string           `json:"arch_caps,omitempty"`
	OpFamily        string           `json:"op_family,omitempty"`
	KernelBefore    string           `json:"kernel_before,omitempty"`
	KernelAfter     string           `json:"kernel_after,omitempty"`
	Backend         string           `json:"backend,omitempty"`
	Hypothesis      string           `json:"hypothesis,omitempty"`
	Rationale       string           `json:"rationale,omitempty"`
	CoTSummary      string           `json:"cot_summary,omitempty"`
	SourceRef       string           `json:"source_ref,omitempty"`
	CandidateDigest string           `json:"candidate_digest,omitempty"`
	BeforeSASSOrIR  []string         `json:"before_sass_or_ir,omitempty"`
	AfterSASSOrIR   []string         `json:"after_sass_or_ir,omitempty"`
	BaselineUS      float64          `json:"baseline_us,omitempty"`
	CandidateUS     float64          `json:"candidate_us,omitempty"`
	SpeedupPct      float64          `json:"speedup_pct,omitempty"`
	Reward          float64          `json:"reward,omitempty"`
	BitExactSafe    bool             `json:"bit_exact_safe,omitempty"`
	CUPTI           CUPTIStallReport `json:"cupti,omitempty"`
	Niche           NicheKey         `json:"niche,omitempty"`
	InsertedTurn    int              `json:"inserted_turn,omitempty"`
}

type SteppingStoneArchive struct {
	mu            sync.RWMutex
	minSpeedupPct float64
	elites        map[NicheKey]SteppingStone
}

func NewSteppingStoneArchive(minSpeedupPct float64) *SteppingStoneArchive {
	if minSpeedupPct <= 0 {
		minSpeedupPct = DefaultMinSpeedupPct
	}
	return &SteppingStoneArchive{
		minSpeedupPct: minSpeedupPct,
		elites:        make(map[NicheKey]SteppingStone),
	}
}

func normalizeArchCaps(arch string) string {
	a := strings.ToLower(strings.TrimSpace(arch))
	if a == "" {
		return "generic"
	}
	return a
}

func (a *SteppingStoneArchive) Insert(stone SteppingStone) (admitted bool, replaced bool) {
	if a == nil {
		return false, false
	}
	minPct := a.minSpeedupPct
	if minPct <= 0 {
		minPct = DefaultMinSpeedupPct
	}
	speedupPct, reward, qualified := AntiOutlierSpeedupReward(stone.BaselineUS, stone.CandidateUS, minPct)
	if !qualified {
		return false, false
	}
	stone.SpeedupPct = speedupPct
	stone.Reward = reward
	stone.ArchCaps = normalizeArchCaps(stone.ArchCaps)
	stone.Niche = NicheKey{
		ArchCaps:      stone.ArchCaps,
		RegBucket:     RegBucket(stone.CUPTI.RegCount),
		DominantStall: stone.CUPTI.DominantStallPipe(),
	}

	a.mu.Lock()
	defer a.mu.Unlock()
	if a.elites == nil {
		a.elites = make(map[NicheKey]SteppingStone)
	}
	existing, exists := a.elites[stone.Niche]
	if !exists {
		a.elites[stone.Niche] = stone
		return true, false
	}
	if stone.Reward > existing.Reward || (stone.Reward == existing.Reward && stone.SpeedupPct > existing.SpeedupPct) {
		a.elites[stone.Niche] = stone
		return true, true
	}
	return false, false
}

func (a *SteppingStoneArchive) Len() int {
	if a == nil {
		return 0
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	return len(a.elites)
}

func (a *SteppingStoneArchive) Elites() []SteppingStone {
	if a == nil {
		return nil
	}
	a.mu.RLock()
	out := make([]SteppingStone, 0, len(a.elites))
	for _, s := range a.elites {
		out = append(out, s)
	}
	a.mu.RUnlock()

	sort.Slice(out, func(i, j int) bool {
		if out[i].Reward != out[j].Reward {
			return out[i].Reward > out[j].Reward
		}
		if out[i].SpeedupPct != out[j].SpeedupPct {
			return out[i].SpeedupPct > out[j].SpeedupPct
		}
		return out[i].Niche.String() < out[j].Niche.String()
	})
	return out
}

func (a *SteppingStoneArchive) SampleSteppingStones(arch string, k int, seed int64) []SteppingStone {
	if a == nil || k <= 0 {
		return nil
	}
	wantArch := strings.ToLower(strings.TrimSpace(arch))

	a.mu.RLock()
	matched := make([]SteppingStone, 0, len(a.elites))
	all := make([]SteppingStone, 0, len(a.elites))
	for _, s := range a.elites {
		all = append(all, s)
		if wantArch != "" && s.ArchCaps == wantArch {
			matched = append(matched, s)
		}
	}
	a.mu.RUnlock()

	pool := matched
	if len(pool) == 0 {
		pool = all
	}
	if len(pool) == 0 {
		return nil
	}

	sort.Slice(pool, func(i, j int) bool {
		return pool[i].Niche.String() < pool[j].Niche.String()
	})

	rng := rand.New(rand.NewSource(seed))
	rng.Shuffle(len(pool), func(i, j int) {
		pool[i], pool[j] = pool[j], pool[i]
	})
	if len(pool) > k {
		pool = pool[:k]
	}
	return pool
}

func (a *SteppingStoneArchive) ExportWinnerPairs(ctx context.Context, sink climb.WinnerPairSink) (int, error) {
	if a == nil || sink == nil {
		return 0, nil
	}
	elites := a.Elites()
	exported := 0
	for i, s := range elites {
		if err := ctx.Err(); err != nil {
			return exported, err
		}
		id := s.ID
		if id == "" {
			id = fmt.Sprintf("mapelites-%d-%s", i+1, s.Niche.String())
		}
		kernelBefore := s.KernelBefore
		if kernelBefore == "" {
			kernelBefore = "baseline"
		}
		kernelAfter := s.KernelAfter
		if kernelAfter == "" {
			kernelAfter = s.Hypothesis
		}
		if kernelAfter == "" {
			kernelAfter = id
		}
		opFamily := s.OpFamily
		if opFamily == "" {
			opFamily = "kernel_refinement"
		}
		fixSummary := s.Hypothesis
		if fixSummary == "" {
			fixSummary = s.CoTSummary
		}
		pair := climb.WinnerClimbPair{
			Schema:         climb.WinnerClimbPairSchema,
			ID:             id,
			OpFamily:       opFamily,
			KernelBefore:   kernelBefore,
			KernelAfter:    kernelAfter,
			Backend:        s.Backend,
			TargetArch:     s.ArchCaps,
			RootCausePipe:  s.Niche.DominantStall,
			BeforeSASSOrIR: s.BeforeSASSOrIR,
			AfterSASSOrIR:  s.AfterSASSOrIR,
			BeforeMetric:   fmt.Sprintf("latency_us=%.4f", s.BaselineUS),
			AfterMetric:    fmt.Sprintf("latency_us=%.4f", s.CandidateUS),
			SpeedupNote:    fmt.Sprintf("%.2f%% speedup (reward=%.3f, niche=%s)", s.SpeedupPct, s.Reward, s.Niche.String()),
			FixSummary:     fixSummary,
			BitExactSafe:   s.BitExactSafe,
			ProvenanceTag:  "rsi-map-elites",
			LessonOrCommit: s.CandidateDigest,
			SourceRef:      s.SourceRef,
		}
		if err := sink.RecordWinnerPair(ctx, pair); err != nil {
			return exported, err
		}
		exported++
	}
	return exported, nil
}
