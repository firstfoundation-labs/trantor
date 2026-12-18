package climb

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"strings"
	"sync"
)

type MAPElitesNiche struct {
	ArchCaps  string `json:"arch_caps"`
	RegBucket string `json:"reg_bucket"`
	StallPipe string `json:"stall_pipe"`
}

func (n MAPElitesNiche) Key() string {
	return n.ArchCaps + "|" + n.RegBucket + "|" + n.StallPipe
}

func RegBucket(regCount int) string {
	switch {
	case regCount <= 0:
		return "reg_unknown"
	case regCount <= 32:
		return "reg<=32"
	case regCount <= 64:
		return "reg33-64"
	case regCount <= 96:
		return "reg65-96"
	case regCount <= 128:
		return "reg97-128"
	default:
		return "reg>128"
	}
}

func normalizeArchCaps(arch string) string {
	trimmed := strings.ToLower(strings.TrimSpace(arch))
	if trimmed == "" {
		return "unknown"
	}
	return trimmed
}

func normalizeNiche(n MAPElitesNiche, cand HotReloadCandidate, counters CUPTIStallCounters) MAPElitesNiche {
	if strings.TrimSpace(n.ArchCaps) == "" {
		n.ArchCaps = normalizeArchCaps(cand.Arch)
	} else {
		n.ArchCaps = normalizeArchCaps(n.ArchCaps)
	}
	if strings.TrimSpace(n.RegBucket) == "" {
		regs := counters.RegCount
		if regs <= 0 {
			regs = cand.RegCount
		}
		n.RegBucket = RegBucket(regs)
	}
	if strings.TrimSpace(n.StallPipe) == "" {
		n.StallPipe = counters.DominantStallPipe()
	} else {
		n.StallPipe = strings.ToLower(strings.TrimSpace(n.StallPipe))
	}
	return n
}

type MAPElitesEntry struct {
	ID             string             `json:"id"`
	ParentID       string             `json:"parent_id,omitempty"`
	Turn           int                `json:"turn"`
	Niche          MAPElitesNiche     `json:"niche"`
	Candidate      HotReloadCandidate `json:"candidate"`
	Counters       CUPTIStallCounters `json:"counters"`
	BaselineUS     float64            `json:"baseline_us"`
	CandidateUS    float64            `json:"candidate_us"`
	SpeedupPct     float64            `json:"speedup_pct"`
	Reward         float64            `json:"reward"`
	Qualified      bool               `json:"qualified"`
	KernelBefore   string             `json:"kernel_before,omitempty"`
	KernelAfter    string             `json:"kernel_after,omitempty"`
	BeforeSASSOrIR []string           `json:"before_sass_or_ir,omitempty"`
	AfterSASSOrIR  []string           `json:"after_sass_or_ir,omitempty"`
	Backend        string             `json:"backend,omitempty"`
	FixSummary     string             `json:"fix_summary,omitempty"`
	BitExactSafe   bool               `json:"bit_exact_safe"`
	ProvenanceTag  string             `json:"provenance_tag,omitempty"`
	SourceRef      string             `json:"source_ref,omitempty"`
}

func cloneMAPElitesEntry(e MAPElitesEntry) MAPElitesEntry {
	e.Candidate.Config = maps.Clone(e.Candidate.Config)
	e.Candidate.BuildCmd = slices.Clone(e.Candidate.BuildCmd)
	e.BeforeSASSOrIR = slices.Clone(e.BeforeSASSOrIR)
	e.AfterSASSOrIR = slices.Clone(e.AfterSASSOrIR)
	return e
}

type MAPElitesArchive struct {
	mu     sync.RWMutex
	niches map[MAPElitesNiche]MAPElitesEntry
}

func NewMAPElitesArchive() *MAPElitesArchive {
	return &MAPElitesArchive{
		niches: make(map[MAPElitesNiche]MAPElitesEntry),
	}
}

func (a *MAPElitesArchive) Insert(entry MAPElitesEntry) bool {
	if a == nil {
		return false
	}
	if !entry.Qualified || math.IsNaN(entry.Reward) || math.IsInf(entry.Reward, 0) || entry.Reward <= 0 {
		return false
	}

	entry.Niche = normalizeNiche(entry.Niche, entry.Candidate, entry.Counters)
	if entry.ID == "" {
		if entry.Candidate.Name != "" {
			entry.ID = entry.Candidate.Name
		} else {
			entry.ID = fmt.Sprintf("elite-t%d-%s", entry.Turn, entry.Niche.Key())
		}
	}

	a.mu.Lock()
	defer a.mu.Unlock()
	if a.niches == nil {
		a.niches = make(map[MAPElitesNiche]MAPElitesEntry)
	}
	if incumbent, exists := a.niches[entry.Niche]; exists && entry.Reward <= incumbent.Reward {
		return false
	}
	a.niches[entry.Niche] = cloneMAPElitesEntry(entry)
	return true
}

func (a *MAPElitesArchive) Len() int {
	if a == nil {
		return 0
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	return len(a.niches)
}

func (a *MAPElitesArchive) Elites() []MAPElitesEntry {
	if a == nil {
		return nil
	}
	a.mu.RLock()
	out := make([]MAPElitesEntry, 0, len(a.niches))
	for _, entry := range a.niches {
		out = append(out, cloneMAPElitesEntry(entry))
	}
	a.mu.RUnlock()

	sort.Slice(out, func(i, j int) bool {
		if out[i].Reward != out[j].Reward {
			return out[i].Reward > out[j].Reward
		}
		return out[i].Niche.Key() < out[j].Niche.Key()
	})
	return out
}

func (a *MAPElitesArchive) SampleSteppingStones(arch string, k int, seed int64) []MAPElitesEntry {
	if a == nil || k <= 0 {
		return nil
	}
	filterArch := strings.ToLower(strings.TrimSpace(arch))

	a.mu.RLock()
	pool := make([]MAPElitesEntry, 0, len(a.niches))
	for _, entry := range a.niches {
		if filterArch != "" && entry.Niche.ArchCaps != filterArch {
			continue
		}
		pool = append(pool, cloneMAPElitesEntry(entry))
	}
	a.mu.RUnlock()

	if len(pool) == 0 {
		return nil
	}

	sort.Slice(pool, func(i, j int) bool {
		return pool[i].Niche.Key() < pool[j].Niche.Key()
	})

	rng := rand.New(rand.NewPCG(uint64(seed), uint64(seed)^0x9e3779b97f4a7c15))
	rng.Shuffle(len(pool), func(i, j int) {
		pool[i], pool[j] = pool[j], pool[i]
	})

	if k < len(pool) {
		pool = pool[:k]
	}
	return pool
}

func (a *MAPElitesArchive) ExportWinners(ctx context.Context, sink WinnerPairSink) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if a == nil {
		return 0, nil
	}
	if sink == nil {
		return 0, errors.New("climb: winner pair sink is nil")
	}

	elites := a.Elites()
	exported := 0
	for _, e := range elites {
		if err := ctx.Err(); err != nil {
			return exported, err
		}
		pair := winnerPairFromMAPElitesEntry(e)
		if err := sink.RecordWinnerPair(ctx, pair); err != nil {
			return exported, err
		}
		exported++
	}
	return exported, nil
}

func winnerPairFromMAPElitesEntry(e MAPElitesEntry) WinnerClimbPair {
	kernelBefore := e.KernelBefore
	if kernelBefore == "" {
		kernelBefore = "baseline"
	}
	kernelAfter := e.KernelAfter
	if kernelAfter == "" {
		kernelAfter = e.Candidate.KernelName
	}
	if kernelAfter == "" {
		kernelAfter = e.Candidate.Name
	}
	if kernelAfter == "" {
		kernelAfter = e.ID
	}
	beforeSASS := e.BeforeSASSOrIR
	if beforeSASS == nil {
		beforeSASS = []string{}
	}
	afterSASS := e.AfterSASSOrIR
	if len(afterSASS) == 0 && strings.TrimSpace(e.Candidate.Disasm) != "" {
		afterSASS = splitDisasmLines(e.Candidate.Disasm)
	}
	if afterSASS == nil {
		afterSASS = []string{}
	}
	speedupNote := fmt.Sprintf("+%.2f%% speedup (reward=%.3f, %.2f -> %.2f us)", e.SpeedupPct, e.Reward, e.BaselineUS, e.CandidateUS)
	fixSummary := e.FixSummary
	if fixSummary == "" {
		fixSummary = fmt.Sprintf("map-elites turn=%d niche=%s", e.Turn, e.Niche.Key())
	}
	provenance := e.ProvenanceTag
	if provenance == "" {
		provenance = "map-elites-cupti-rl"
	}
	sourceRef := e.SourceRef
	if sourceRef == "" {
		sourceRef = e.Candidate.SourcePath
	}

	return WinnerClimbPair{
		Schema:         WinnerClimbPairSchema,
		ID:             "mapelites-" + e.ID,
		OpFamily:       e.Candidate.OpFamily,
		KernelBefore:   kernelBefore,
		KernelAfter:    kernelAfter,
		Backend:        e.Backend,
		TargetArch:     e.Niche.ArchCaps,
		RootCausePipe:  e.Niche.StallPipe,
		BeforeSASSOrIR: beforeSASS,
		AfterSASSOrIR:  afterSASS,
		BeforeMetric:   fmt.Sprintf("latency_us=%.2f", e.BaselineUS),
		AfterMetric:    fmt.Sprintf("latency_us=%.2f", e.CandidateUS),
		SpeedupNote:    speedupNote,
		FixSummary:     fixSummary,
		BitExactSafe:   e.BitExactSafe,
		ProvenanceTag:  provenance,
		LessonOrCommit: e.ID,
		SourceRef:      sourceRef,
	}
}
