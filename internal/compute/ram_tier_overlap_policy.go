package compute

import (
	"fmt"
	"sort"
	"sync"
)

// RAMTierOverlapMode describes the execution mode selected for a MoE layer step
// that may contain both VRAM-resident and RAM-tier routed experts.
type RAMTierOverlapMode uint8

const (
	// OverlapModeDisabled indicates CPU/GPU overlap is disabled by policy.
	OverlapModeDisabled RAMTierOverlapMode = iota
	// OverlapModeGPUOnly indicates all routed experts stay on the GPU path
	// (either because no RAM-tier experts are active or a fallback guard triggered).
	OverlapModeGPUOnly
	// OverlapModeCPUOverlap indicates a grouped CPU lane computes RAM-tier
	// routed experts concurrently with GPU grouped gate/up and shared expert
	// execution, copying lane_p to device memory before GPU down projection.
	OverlapModeCPUOverlap
)

// String returns a human-readable label for RAMTierOverlapMode.
func (m RAMTierOverlapMode) String() string {
	switch m {
	case OverlapModeDisabled:
		return "disabled"
	case OverlapModeGPUOnly:
		return "gpu_only"
	case OverlapModeCPUOverlap:
		return "cpu_overlap"
	default:
		return "unknown"
	}
}

// RAMTierOverlapStageKind identifies an execution stage in a RAMTierOverlapPlan.
type RAMTierOverlapStageKind uint8

const (
	// StageGPUGateUp runs grouped gate/up projections for VRAM-resident routed experts.
	StageGPUGateUp RAMTierOverlapStageKind = iota
	// StageGPUSharedExpert runs the shared expert on the GPU stream.
	StageGPUSharedExpert
	// StageCPURAMTierLane runs grouped RAM-tier routed experts on the CPU lane,
	// writing partial outputs into the host lane_p buffer.
	StageCPURAMTierLane
	// StageJoinCPULane synchronizes on completion of the grouped CPU lane.
	StageJoinCPULane
	// StageCopyLanePH2D copies the host lane_p buffer to device memory before GPU down.
	StageCopyLanePH2D
	// StageGPUDown runs GPU down projection and combines routed + shared outputs.
	StageGPUDown
)

// String returns a human-readable label for RAMTierOverlapStageKind.
func (k RAMTierOverlapStageKind) String() string {
	switch k {
	case StageGPUGateUp:
		return "gpu_gate_up"
	case StageGPUSharedExpert:
		return "gpu_shared_expert"
	case StageCPURAMTierLane:
		return "cpu_ram_tier_lane"
	case StageJoinCPULane:
		return "join_cpu_lane"
	case StageCopyLanePH2D:
		return "copy_lane_p_h2d"
	case StageGPUDown:
		return "gpu_down"
	default:
		return "unknown"
	}
}

// RAMTierOverlapStage describes a single scheduled stage in an overlap execution plan.
type RAMTierOverlapStage struct {
	Kind       RAMTierOverlapStageKind
	Concurrent bool // true when this stage overlaps with sibling concurrent stages
	Barrier    bool // true when this stage acts as a synchronization or transfer barrier
}

// RAMTierOverlapConfig configures when a grouped CPU lane for RAM-tier routed
// experts should overlap with GPU grouped gate/up and shared expert execution.
type RAMTierOverlapConfig struct {
	// Enabled toggles CPU/GPU overlap policy selection.
	Enabled bool
	// MinRAMTierExperts is the minimum number of distinct RAM-tier routed experts
	// required to launch the grouped CPU lane. Values <= 0 default to 1.
	MinRAMTierExperts int
	// MaxRAMTierExperts caps the number of distinct RAM-tier routed experts
	// handled by the CPU lane. Zero means no upper bound.
	MaxRAMTierExperts int
	// MaxBatchTokens caps the token batch size eligible for CPU lane overlap.
	// Zero means no upper bound.
	MaxBatchTokens int
	// MinCPUThreads is the minimum available host CPU threads required to run
	// the grouped CPU lane. Values <= 0 default to 1.
	MinCPUThreads int
	// MaxLanePBytes caps the host-to-device transfer size of lane_p in bytes.
	// Zero means no upper bound.
	MaxLanePBytes int64
	// RequireGPUOverlapWork requires at least one VRAM-resident routed expert or
	// an active shared expert on the GPU so that CPU execution genuinely overlaps
	// with GPU compute.
	RequireGPUOverlapWork bool
}

// RAMTierOverlapRequest describes the per-layer routing and resource state
// evaluated by RAMTierOverlapPolicy.
type RAMTierOverlapRequest struct {
	LayerID             int
	BatchTokens         int
	VRAMExpertIDs       []int
	RAMExpertIDs        []int
	HasSharedExpert     bool
	AvailableCPUThreads int
	HiddenDim           int
	LanePElementBytes   int
}

// RAMTierOverlapPlan is the deterministic scheduling decision for one MoE layer step.
type RAMTierOverlapPlan struct {
	LayerID                int
	Mode                   RAMTierOverlapMode
	Reason                 string
	GPURoutedExperts       []int
	CPULaneExperts         []int
	IncludeSharedExpert    bool
	LanePBytes             int64
	CopyLanePBeforeGPUDown bool
	Stages                 []RAMTierOverlapStage
}

// RAMTierOverlapStats tracks cumulative policy selection outcomes.
type RAMTierOverlapStats struct {
	Evaluations             int64
	OverlapSelected         int64
	GPUOnlySelected         int64
	DisabledSelected        int64
	TotalCPULaneExperts     int64
	TotalLanePCopyBytes     int64
	FallbackBatchTooLarge   int64
	FallbackTooFewThreads   int64
	FallbackLanePBudget     int64
	FallbackNoGPUOverlap    int64
	FallbackRAMExpertBounds int64
}

// RAMTierOverlapPolicy is a host-testable policy that decides whether to overlap
// a grouped CPU lane for RAM-tier routed experts with GPU grouped gate/up and
// shared expert execution, ensuring lane_p is copied before GPU down.
type RAMTierOverlapPolicy struct {
	mu    sync.Mutex
	cfg   RAMTierOverlapConfig
	stats RAMTierOverlapStats
}

// NewRAMTierOverlapPolicy constructs a validated RAMTierOverlapPolicy.
func NewRAMTierOverlapPolicy(cfg RAMTierOverlapConfig) (*RAMTierOverlapPolicy, error) {
	if cfg.MinRAMTierExperts < 0 {
		return nil, fmt.Errorf("ram_tier_overlap_policy: MinRAMTierExperts must be >= 0, got %d", cfg.MinRAMTierExperts)
	}
	if cfg.MaxRAMTierExperts < 0 {
		return nil, fmt.Errorf("ram_tier_overlap_policy: MaxRAMTierExperts must be >= 0, got %d", cfg.MaxRAMTierExperts)
	}
	if cfg.MaxBatchTokens < 0 {
		return nil, fmt.Errorf("ram_tier_overlap_policy: MaxBatchTokens must be >= 0, got %d", cfg.MaxBatchTokens)
	}
	if cfg.MinCPUThreads < 0 {
		return nil, fmt.Errorf("ram_tier_overlap_policy: MinCPUThreads must be >= 0, got %d", cfg.MinCPUThreads)
	}
	if cfg.MaxLanePBytes < 0 {
		return nil, fmt.Errorf("ram_tier_overlap_policy: MaxLanePBytes must be >= 0, got %d", cfg.MaxLanePBytes)
	}
	if cfg.MinRAMTierExperts == 0 {
		cfg.MinRAMTierExperts = 1
	}
	if cfg.MaxRAMTierExperts > 0 && cfg.MaxRAMTierExperts < cfg.MinRAMTierExperts {
		return nil, fmt.Errorf("ram_tier_overlap_policy: MaxRAMTierExperts (%d) < MinRAMTierExperts (%d)", cfg.MaxRAMTierExperts, cfg.MinRAMTierExperts)
	}
	if cfg.MinCPUThreads == 0 {
		cfg.MinCPUThreads = 1
	}
	return &RAMTierOverlapPolicy{cfg: cfg}, nil
}

// Stats returns a snapshot of cumulative policy selection counters.
func (p *RAMTierOverlapPolicy) Stats() RAMTierOverlapStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.stats
}

// Select evaluates req and returns a deterministic RAMTierOverlapPlan.
func (p *RAMTierOverlapPolicy) Select(req RAMTierOverlapRequest) (RAMTierOverlapPlan, error) {
	if req.BatchTokens <= 0 {
		return RAMTierOverlapPlan{}, fmt.Errorf("ram_tier_overlap_policy: BatchTokens must be > 0, got %d", req.BatchTokens)
	}
	if req.AvailableCPUThreads < 0 {
		return RAMTierOverlapPlan{}, fmt.Errorf("ram_tier_overlap_policy: AvailableCPUThreads must be >= 0, got %d", req.AvailableCPUThreads)
	}
	if req.HiddenDim < 0 {
		return RAMTierOverlapPlan{}, fmt.Errorf("ram_tier_overlap_policy: HiddenDim must be >= 0, got %d", req.HiddenDim)
	}
	if req.LanePElementBytes < 0 {
		return RAMTierOverlapPlan{}, fmt.Errorf("ram_tier_overlap_policy: LanePElementBytes must be >= 0, got %d", req.LanePElementBytes)
	}

	vramExperts := normalizeExpertIDs(req.VRAMExpertIDs)
	ramExperts := normalizeExpertIDs(req.RAMExpertIDs)

	elemBytes := req.LanePElementBytes
	if elemBytes == 0 {
		elemBytes = 2 // default FP16/BF16 lane_p element width
	}
	var lanePBytes int64
	if req.HiddenDim > 0 && len(ramExperts) > 0 {
		lanePBytes = int64(req.BatchTokens) * int64(req.HiddenDim) * int64(elemBytes)
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	p.stats.Evaluations++

	basePlan := RAMTierOverlapPlan{
		LayerID:             req.LayerID,
		GPURoutedExperts:    vramExperts,
		IncludeSharedExpert: req.HasSharedExpert,
	}

	if !p.cfg.Enabled {
		p.stats.DisabledSelected++
		basePlan.Mode = OverlapModeDisabled
		basePlan.Reason = "policy_disabled"
		basePlan.Stages = buildGPUOnlyStages(len(vramExperts) > 0 || len(ramExperts) > 0, req.HasSharedExpert)
		return basePlan, nil
	}

	if len(ramExperts) == 0 {
		p.stats.GPUOnlySelected++
		basePlan.Mode = OverlapModeGPUOnly
		basePlan.Reason = "no_ram_tier_experts"
		basePlan.Stages = buildGPUOnlyStages(len(vramExperts) > 0, req.HasSharedExpert)
		return basePlan, nil
	}

	if len(ramExperts) < p.cfg.MinRAMTierExperts {
		p.stats.GPUOnlySelected++
		p.stats.FallbackRAMExpertBounds++
		basePlan.Mode = OverlapModeGPUOnly
		basePlan.Reason = "below_min_ram_experts"
		basePlan.Stages = buildGPUOnlyStages(true, req.HasSharedExpert)
		return basePlan, nil
	}

	if p.cfg.MaxRAMTierExperts > 0 && len(ramExperts) > p.cfg.MaxRAMTierExperts {
		p.stats.GPUOnlySelected++
		p.stats.FallbackRAMExpertBounds++
		basePlan.Mode = OverlapModeGPUOnly
		basePlan.Reason = "above_max_ram_experts"
		basePlan.Stages = buildGPUOnlyStages(true, req.HasSharedExpert)
		return basePlan, nil
	}

	if p.cfg.MaxBatchTokens > 0 && req.BatchTokens > p.cfg.MaxBatchTokens {
		p.stats.GPUOnlySelected++
		p.stats.FallbackBatchTooLarge++
		basePlan.Mode = OverlapModeGPUOnly
		basePlan.Reason = "batch_exceeds_max_tokens"
		basePlan.Stages = buildGPUOnlyStages(true, req.HasSharedExpert)
		return basePlan, nil
	}

	if req.AvailableCPUThreads < p.cfg.MinCPUThreads {
		p.stats.GPUOnlySelected++
		p.stats.FallbackTooFewThreads++
		basePlan.Mode = OverlapModeGPUOnly
		basePlan.Reason = "insufficient_cpu_threads"
		basePlan.Stages = buildGPUOnlyStages(true, req.HasSharedExpert)
		return basePlan, nil
	}

	if p.cfg.MaxLanePBytes > 0 && lanePBytes > p.cfg.MaxLanePBytes {
		p.stats.GPUOnlySelected++
		p.stats.FallbackLanePBudget++
		basePlan.Mode = OverlapModeGPUOnly
		basePlan.Reason = "lane_p_exceeds_budget"
		basePlan.Stages = buildGPUOnlyStages(true, req.HasSharedExpert)
		return basePlan, nil
	}

	hasGPUOverlapWork := len(vramExperts) > 0 || req.HasSharedExpert
	if p.cfg.RequireGPUOverlapWork && !hasGPUOverlapWork {
		p.stats.GPUOnlySelected++
		p.stats.FallbackNoGPUOverlap++
		basePlan.Mode = OverlapModeGPUOnly
		basePlan.Reason = "no_gpu_overlap_work"
		basePlan.Stages = buildGPUOnlyStages(true, req.HasSharedExpert)
		return basePlan, nil
	}

	p.stats.OverlapSelected++
	p.stats.TotalCPULaneExperts += int64(len(ramExperts))
	p.stats.TotalLanePCopyBytes += lanePBytes

	basePlan.Mode = OverlapModeCPUOverlap
	basePlan.Reason = "overlap_enabled"
	basePlan.CPULaneExperts = ramExperts
	basePlan.LanePBytes = lanePBytes
	basePlan.CopyLanePBeforeGPUDown = true
	basePlan.Stages = buildOverlapStages(len(vramExperts) > 0, req.HasSharedExpert)
	return basePlan, nil
}

// ValidateRAMTierOverlapPlan verifies structural invariants of a RAMTierOverlapPlan, including
// that when CPU overlap is active, the CPU lane runs concurrently with GPU
// gate/up or shared expert work and lane_p is copied H2D strictly before GPU down.
func ValidateRAMTierOverlapPlan(plan RAMTierOverlapPlan) error {
	if plan.Mode != OverlapModeCPUOverlap {
		if plan.CopyLanePBeforeGPUDown {
			return fmt.Errorf("ram_tier_overlap_policy: CopyLanePBeforeGPUDown must be false in mode %s", plan.Mode)
		}
		if len(plan.CPULaneExperts) > 0 {
			return fmt.Errorf("ram_tier_overlap_policy: CPULaneExperts must be empty in mode %s", plan.Mode)
		}
		return nil
	}

	if len(plan.CPULaneExperts) == 0 {
		return fmt.Errorf("ram_tier_overlap_policy: overlap mode requires at least one CPU lane expert")
	}
	if !plan.CopyLanePBeforeGPUDown {
		return fmt.Errorf("ram_tier_overlap_policy: overlap mode requires CopyLanePBeforeGPUDown=true")
	}

	cpuIdx, joinIdx, copyIdx, downIdx := -1, -1, -1, -1
	for i, st := range plan.Stages {
		switch st.Kind {
		case StageCPURAMTierLane:
			cpuIdx = i
		case StageJoinCPULane:
			joinIdx = i
		case StageCopyLanePH2D:
			copyIdx = i
		case StageGPUDown:
			downIdx = i
		}
	}
	if cpuIdx < 0 || joinIdx < 0 || copyIdx < 0 || downIdx < 0 {
		return fmt.Errorf("ram_tier_overlap_policy: missing required overlap stages (cpu=%d join=%d copy=%d down=%d)", cpuIdx, joinIdx, copyIdx, downIdx)
	}
	if !(cpuIdx < joinIdx && joinIdx < copyIdx && copyIdx < downIdx) {
		return fmt.Errorf("ram_tier_overlap_policy: invalid stage ordering (cpu=%d join=%d copy=%d down=%d)", cpuIdx, joinIdx, copyIdx, downIdx)
	}
	return nil
}

func buildGPUOnlyStages(hasRouted bool, hasShared bool) []RAMTierOverlapStage {
	stages := make([]RAMTierOverlapStage, 0, 3)
	if hasRouted {
		stages = append(stages, RAMTierOverlapStage{Kind: StageGPUGateUp})
	}
	if hasShared {
		stages = append(stages, RAMTierOverlapStage{Kind: StageGPUSharedExpert})
	}
	stages = append(stages, RAMTierOverlapStage{Kind: StageGPUDown})
	return stages
}

func buildOverlapStages(hasVRAMRouted bool, hasShared bool) []RAMTierOverlapStage {
	stages := make([]RAMTierOverlapStage, 0, 6)
	stages = append(stages, RAMTierOverlapStage{Kind: StageCPURAMTierLane, Concurrent: true})
	if hasVRAMRouted {
		stages = append(stages, RAMTierOverlapStage{Kind: StageGPUGateUp, Concurrent: true})
	}
	if hasShared {
		stages = append(stages, RAMTierOverlapStage{Kind: StageGPUSharedExpert, Concurrent: true})
	}
	stages = append(stages,
		RAMTierOverlapStage{Kind: StageJoinCPULane, Barrier: true},
		RAMTierOverlapStage{Kind: StageCopyLanePH2D, Barrier: true},
		RAMTierOverlapStage{Kind: StageGPUDown},
	)
	return stages
}

func normalizeExpertIDs(ids []int) []int {
	if len(ids) == 0 {
		return nil
	}
	cp := make([]int, len(ids))
	copy(cp, ids)
	sort.Ints(cp)
	out := cp[:0]
	for _, id := range cp {
		if len(out) == 0 || out[len(out)-1] != id {
			out = append(out, id)
		}
	}
	return out
}
