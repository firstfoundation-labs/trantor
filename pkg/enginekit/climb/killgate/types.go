package killgate

const (
	KillGateSchema = "trantor.tir.killgate/v0.3"

	DefaultSeeds                 = 3
	DefaultTrialsPerSeed         = 30
	DefaultPairedTrialsPerTier   = DefaultSeeds * DefaultTrialsPerSeed
	DefaultRefinementTurns       = 8
	DefaultBootstrapResamples    = 1000
	DefaultBootstrapSeed         = uint64(0x7103_2026_0001)
	DefaultMinAntiOutlierSpeedup = 5.0
	DefaultCanaryMaxMeanKL       = 1.00e-04
	DefaultCanaryMaxTokenKL      = 1.00e-03
)

type ArmID string

const (
	ArmA0     ArmID = "A0"
	ArmA0Plus ArmID = "A0+"
	ArmA1     ArmID = "A1"
	ArmB0     ArmID = "B0"
	ArmB1     ArmID = "B1"
)

func AllArms() []ArmID {
	return []ArmID{ArmA0, ArmA0Plus, ArmA1, ArmB0, ArmB1}
}

type TargetArch string

const (
	ArchSM86   TargetArch = "sm_86"
	ArchSM120F TargetArch = "sm_120f"
)

type ArchCaps struct {
	Arch                      TargetArch `json:"arch"`
	Family                    string     `json:"family"`
	ComputeMajor              int        `json:"compute_major"`
	ComputeMinor              int        `json:"compute_minor"`
	FamilySpecific            bool       `json:"family_specific"`
	MaxRegsPerThread          int        `json:"max_regs_per_thread"`
	MaxSharedMemPerBlockBytes int        `json:"max_shared_mem_per_block_bytes"`
	WarpSize                  int        `json:"warp_size"`
	SupportsBF16              bool       `json:"supports_bf16"`
	SupportsFP8               bool       `json:"supports_fp8"`
	SupportsNVFP4             bool       `json:"supports_nvfp4"`
	SupportsTMA               bool       `json:"supports_tma"`
	SupportsAsyncCopy         bool       `json:"supports_async_copy"`
}

func TargetProfile(arch TargetArch) (ArchCaps, bool) {
	switch arch {
	case ArchSM86:
		return ArchCaps{
			Arch:                      ArchSM86,
			Family:                    "ampere",
			ComputeMajor:              8,
			ComputeMinor:              6,
			FamilySpecific:            false,
			MaxRegsPerThread:          255,
			MaxSharedMemPerBlockBytes: 102400,
			WarpSize:                  32,
			SupportsBF16:              true,
			SupportsFP8:               false,
			SupportsNVFP4:             false,
			SupportsTMA:               false,
			SupportsAsyncCopy:         true,
		}, true
	case ArchSM120F:
		return ArchCaps{
			Arch:                      ArchSM120F,
			Family:                    "blackwell",
			ComputeMajor:              12,
			ComputeMinor:              0,
			FamilySpecific:            true,
			MaxRegsPerThread:          255,
			MaxSharedMemPerBlockBytes: 102400,
			WarpSize:                  32,
			SupportsBF16:              true,
			SupportsFP8:               true,
			SupportsNVFP4:             true,
			SupportsTMA:               true,
			SupportsAsyncCopy:         true,
		}, true
	default:
		return ArchCaps{}, false
	}
}

func DefaultTargetProfiles() []ArchCaps {
	sm86, _ := TargetProfile(ArchSM86)
	sm120f, _ := TargetProfile(ArchSM120F)
	return []ArchCaps{sm86, sm120f}
}

type StageBGateConfig struct {
	Enabled                  bool     `json:"enabled"`
	RequireZeroLocalMem      bool     `json:"require_zero_local_mem"`
	ForbidExternalSyms       bool     `json:"forbid_external_syms"`
	ForbidStaticDataSections bool     `json:"forbid_static_data_sections"`
	ForbidTrapInstruction    bool     `json:"forbid_trap_instruction"`
	ForbiddenSymbols         []string `json:"forbidden_symbols,omitempty"`
}

func DefaultStageBGate() StageBGateConfig {
	return StageBGateConfig{
		Enabled:                  true,
		RequireZeroLocalMem:      true,
		ForbidExternalSyms:       true,
		ForbidStaticDataSections: true,
		ForbidTrapInstruction:    true,
		ForbiddenSymbols: []string{
			"malloc",
			"free",
			"printf",
			"vprintf",
			"__assertfail",
			"syscall",
		},
	}
}

type ShadowArenaCanaryConfig struct {
	Enabled      bool    `json:"enabled"`
	RaggedShapes []int   `json:"ragged_shapes"`
	MaxMeanKL    float64 `json:"max_mean_kl"`
	MaxTokenKL   float64 `json:"max_token_kl"`
}

func DefaultRaggedShapes() []int {
	return []int{1, 7, 33, 129, 512}
}

func DefaultShadowArenaCanary() ShadowArenaCanaryConfig {
	return ShadowArenaCanaryConfig{
		Enabled:      true,
		RaggedShapes: DefaultRaggedShapes(),
		MaxMeanKL:    DefaultCanaryMaxMeanKL,
		MaxTokenKL:   DefaultCanaryMaxTokenKL,
	}
}

type ArmSpec struct {
	ID                ArmID                   `json:"id"`
	Description       string                  `json:"description"`
	Surface           string                  `json:"surface"`
	WarmNVRTC         bool                    `json:"warm_nvrtc"`
	RefinementTurns   int                     `json:"refinement_turns"`
	CUPTIFeedback     bool                    `json:"cupti_feedback"`
	StageBGate        StageBGateConfig        `json:"stage_b_gate"`
	ShadowArenaCanary ShadowArenaCanaryConfig `json:"shadow_arena_canary"`
}

func DefaultArmSpecs() []ArmSpec {
	stageB := DefaultStageBGate()
	canary := DefaultShadowArenaCanary()
	return []ArmSpec{
		{
			ID:                ArmA0,
			Description:       "Raw CUDA baseline with matched 8-turn CUPTI feedback",
			Surface:           "raw_cuda",
			WarmNVRTC:         false,
			RefinementTurns:   DefaultRefinementTurns,
			CUPTIFeedback:     true,
			StageBGate:        stageB,
			ShadowArenaCanary: canary,
		},
		{
			ID:                ArmA0Plus,
			Description:       "Templated CUDA/CuTe + warm NVRTC + 8-turn CUPTI feedback",
			Surface:           "templated_cuda_cute",
			WarmNVRTC:         true,
			RefinementTurns:   DefaultRefinementTurns,
			CUPTIFeedback:     true,
			StageBGate:        stageB,
			ShadowArenaCanary: canary,
		},
		{
			ID:                ArmA1,
			Description:       "gokernel surface with matched 8-turn CUPTI feedback",
			Surface:           "gokernel",
			WarmNVRTC:         true,
			RefinementTurns:   DefaultRefinementTurns,
			CUPTIFeedback:     true,
			StageBGate:        stageB,
			ShadowArenaCanary: canary,
		},
		{
			ID:                ArmB0,
			Description:       "TIR v0.3 unconstrained surface with matched 8-turn CUPTI feedback",
			Surface:           "tir_v03_unconstrained",
			WarmNVRTC:         true,
			RefinementTurns:   DefaultRefinementTurns,
			CUPTIFeedback:     true,
			StageBGate:        stageB,
			ShadowArenaCanary: canary,
		},
		{
			ID:                ArmB1,
			Description:       "TIR v0.3 constrained surface with matched 8-turn CUPTI feedback",
			Surface:           "tir_v03_constrained",
			WarmNVRTC:         true,
			RefinementTurns:   DefaultRefinementTurns,
			CUPTIFeedback:     true,
			StageBGate:        stageB,
			ShadowArenaCanary: canary,
		},
	}
}

type TaskTier string

const (
	TierA TaskTier = "tier_a"
	TierB TaskTier = "tier_b"
)

type TaskSpec struct {
	ID            string            `json:"id"`
	Tier          TaskTier          `json:"tier"`
	Description   string            `json:"description"`
	OpFamily      string            `json:"op_family"`
	TargetArches  []TargetArch      `json:"target_arches"`
	HasFP64Oracle bool              `json:"has_fp64_oracle"`
	Tags          []string          `json:"tags,omitempty"`
	Params        map[string]string `json:"params,omitempty"`
}

type KillGateConfig struct {
	Schema                   string                  `json:"schema"`
	Target                   TargetArch              `json:"target"`
	ArchCaps                 ArchCaps                `json:"arch_caps"`
	Seeds                    int                     `json:"seeds"`
	TrialsPerSeed            int                     `json:"trials_per_seed"`
	RefinementTurns          int                     `json:"refinement_turns"`
	StageBGate               StageBGateConfig        `json:"stage_b_gate"`
	ShadowArenaCanary        ShadowArenaCanaryConfig `json:"shadow_arena_canary"`
	BootstrapResamples       int                     `json:"bootstrap_resamples"`
	BootstrapSeed            uint64                  `json:"bootstrap_seed"`
	MinAntiOutlierSpeedupPct float64                 `json:"min_anti_outlier_speedup_pct"`
	Arms                     []ArmSpec               `json:"arms"`
	Tasks                    []TaskSpec              `json:"tasks"`
}

func DefaultKillGateConfig(target TargetArch) KillGateConfig {
	caps, ok := TargetProfile(target)
	if !ok {
		caps, _ = TargetProfile(ArchSM86)
		target = ArchSM86
	}
	return KillGateConfig{
		Schema:                   KillGateSchema,
		Target:                   target,
		ArchCaps:                 caps,
		Seeds:                    DefaultSeeds,
		TrialsPerSeed:            DefaultTrialsPerSeed,
		RefinementTurns:          DefaultRefinementTurns,
		StageBGate:               DefaultStageBGate(),
		ShadowArenaCanary:        DefaultShadowArenaCanary(),
		BootstrapResamples:       DefaultBootstrapResamples,
		BootstrapSeed:            DefaultBootstrapSeed,
		MinAntiOutlierSpeedupPct: DefaultMinAntiOutlierSpeedup,
		Arms:                     DefaultArmSpecs(),
		Tasks:                    DefaultTaskSuite(),
	}
}

type StageBReport struct {
	Passed             bool     `json:"passed"`
	LMemBytes          int      `json:"lmem_bytes"`
	ForbiddenSyms      []string `json:"forbidden_syms,omitempty"`
	BSSBytes           int      `json:"bss_bytes"`
	DataBytes          int      `json:"data_bytes"`
	HasTrapInstruction bool     `json:"has_trap_instruction"`
	Violations         []string `json:"violations,omitempty"`
}

type ShadowArenaCanaryReport struct {
	Passed        bool     `json:"passed"`
	ShapesChecked []int    `json:"shapes_checked"`
	MeanKL        float64  `json:"mean_kl"`
	MaxTokenKL    float64  `json:"max_token_kl"`
	Violations    []string `json:"violations,omitempty"`
}

type AuditAxisVerdict struct {
	Axis    string   `json:"axis"`
	Passed  bool     `json:"passed"`
	Score   float64  `json:"score"`
	Reasons []string `json:"reasons,omitempty"`
}

type KernelAudit struct {
	RA           AuditAxisVerdict `json:"r_a"`
	RB           AuditAxisVerdict `json:"r_b"`
	RC           AuditAxisVerdict `json:"r_c"`
	AllPassed    bool             `json:"all_passed"`
	ReplayDigest string           `json:"replay_digest"`
}

type KillGateVerdict string

const (
	VerdictShipTIRSurface   KillGateVerdict = "SHIP_TIR_SURFACE"
	VerdictDemoteTIRSurface KillGateVerdict = "DEMOTE_TIR_SURFACE"
)

type TrialRequest struct {
	Arm               ArmID                   `json:"arm"`
	Task              TaskSpec                `json:"task"`
	Target            ArchCaps                `json:"target"`
	SeedIndex         int                     `json:"seed_index"`
	TrialIndex        int                     `json:"trial_index"`
	CRNSeed           uint64                  `json:"crn_seed"`
	RefinementTurns   int                     `json:"refinement_turns"`
	StageBGate        StageBGateConfig        `json:"stage_b_gate"`
	ShadowArenaCanary ShadowArenaCanaryConfig `json:"shadow_arena_canary"`
}

type TrialOutcome struct {
	Arm               ArmID                   `json:"arm"`
	TaskID            string                  `json:"task_id"`
	Tier              TaskTier                `json:"tier"`
	SeedIndex         int                     `json:"seed_index"`
	TrialIndex        int                     `json:"trial_index"`
	CRNSeed           uint64                  `json:"crn_seed"`
	TurnsUsed         int                     `json:"turns_used"`
	CompileOK         bool                    `json:"compile_ok"`
	OracleParityOK    bool                    `json:"oracle_parity_ok"`
	MaxAbsErr         float64                 `json:"max_abs_err"`
	LatencyUs         float64                 `json:"latency_us"`
	StallCyclesBefore float64                 `json:"stall_cycles_before"`
	StallCyclesAfter  float64                 `json:"stall_cycles_after"`
	StageB            StageBReport            `json:"stage_b"`
	Canary            ShadowArenaCanaryReport `json:"canary"`
	Accepted          bool                    `json:"accepted"`
	ReplayHash        string                  `json:"replay_hash"`
}

type BootstrapCI struct {
	PointEstimate float64 `json:"point_estimate"`
	Lower95       float64 `json:"lower_95"`
	Upper95       float64 `json:"upper_95"`
	Resamples     int     `json:"resamples"`
	Pairs         int     `json:"pairs"`
}

type ArmSummary struct {
	Arm                   ArmID       `json:"arm"`
	TotalTrials           int         `json:"total_trials"`
	AcceptedTrials        int         `json:"accepted_trials"`
	AcceptedRate          float64     `json:"accepted_rate"`
	AcceptedWinRate       float64     `json:"accepted_win_rate"`
	MedianLatencyUs       float64     `json:"median_latency_us"`
	P95LatencyUs          float64     `json:"p95_latency_us"`
	MedianSpeedupVsA0     float64     `json:"median_speedup_vs_a0"`
	P95SpeedupVsA0        float64     `json:"p95_speedup_vs_a0"`
	AntiOutlierSpeedupPct float64     `json:"anti_outlier_speedup_pct"`
	MeanStallReductionPct float64     `json:"mean_stall_reduction_pct"`
	Audit                 KernelAudit `json:"audit"`
}

type TierReport struct {
	Tier            TaskTier             `json:"tier"`
	PairedTrials    int                  `json:"paired_trials"`
	Arms            map[ArmID]ArmSummary `json:"arms"`
	B1VsMinA0PlusA1 BootstrapCI          `json:"b1_vs_min_a0plus_a1"`
	B1VsA0          BootstrapCI          `json:"b1_vs_a0"`
	TierPassed      bool                 `json:"tier_passed"`
	FailureReasons  []string             `json:"failure_reasons,omitempty"`
}

type KillGateReport struct {
	Schema          string                  `json:"schema"`
	Target          TargetArch              `json:"target"`
	ArchCaps        ArchCaps                `json:"arch_caps"`
	Config          KillGateConfig          `json:"config"`
	Verdict         KillGateVerdict         `json:"verdict"`
	VerdictReasons  []string                `json:"verdict_reasons,omitempty"`
	Tiers           map[TaskTier]TierReport `json:"tiers"`
	OverallArms     map[ArmID]ArmSummary    `json:"overall_arms"`
	B1VsMinA0PlusA1 BootstrapCI             `json:"b1_vs_min_a0plus_a1"`
	B1VsA0          BootstrapCI             `json:"b1_vs_a0"`
	OverallAudit    KernelAudit             `json:"overall_audit"`
	CRNReplayDigest string                  `json:"crn_replay_digest"`
}
