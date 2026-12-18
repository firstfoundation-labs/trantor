package enginekit

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

type LiveUpdateMechanism string

const (
	UpdatePlaneParametric      LiveUpdateMechanism = "plane_parametric_reload"
	UpdateKernelBundleStage    LiveUpdateMechanism = "kernel_bundle_stage"
	UpdateCUDASlotHotSwap      LiveUpdateMechanism = "cuda_slot_hotswap"
	UpdateDualBankGraphSwap    LiveUpdateMechanism = "dual_bank_graph_swap"
	UpdateCartridgeProcessSwap LiveUpdateMechanism = "cartridge_process_swap"
)

type LiveUpdateSpec struct {
	Mechanism          LiveUpdateMechanism `json:"mechanism"`
	Planes             []EnginePlane       `json:"planes"`
	TouchesVRAM        bool                `json:"touches_vram"`
	LiveServingLock    bool                `json:"live_serving_lock"`
	Synchronization    string              `json:"synchronization"`
	TargetLatencyMs    float64             `json:"target_latency_ms"`
	WarmCacheLatencyMs float64             `json:"warm_cache_latency_ms,omitempty"`
	RollbackLatencyMs  float64             `json:"rollback_latency_ms,omitempty"`
	RollbackStrategy   string              `json:"rollback_strategy"`
	Summary            string              `json:"summary"`
}

func SupportedLiveUpdateMechanisms() []LiveUpdateMechanism {
	return []LiveUpdateMechanism{
		UpdatePlaneParametric,
		UpdateKernelBundleStage,
		UpdateCUDASlotHotSwap,
		UpdateDualBankGraphSwap,
		UpdateCartridgeProcessSwap,
	}
}

func (m LiveUpdateMechanism) Valid() bool {
	return slices.Contains(SupportedLiveUpdateMechanisms(), m)
}

func DescribeLiveUpdateMechanism(m LiveUpdateMechanism) (LiveUpdateSpec, bool) {
	switch m {
	case UpdatePlaneParametric:
		return LiveUpdateSpec{
			Mechanism:        UpdatePlaneParametric,
			Planes:           []EnginePlane{PlaneDecoding, PlaneCybernetics, PlaneCyber, PlaneScheduler, PlaneSurface},
			TouchesVRAM:      false,
			LiveServingLock:  false,
			Synchronization:  "snapshot_mutex",
			TargetLatencyMs:  1.0,
			RollbackStrategy: "snapshot_restore",
			Summary:          "Declarative config, policy, and FSM reload via HotReloader with zero VRAM mutation.",
		}, true
	case UpdateKernelBundleStage:
		return LiveUpdateSpec{
			Mechanism:        UpdateKernelBundleStage,
			Planes:           []EnginePlane{PlaneHardware, PlaneDecoding},
			TouchesVRAM:      false,
			LiveServingLock:  false,
			Synchronization:  "out_of_process_staging",
			TargetLatencyMs:  50.0,
			RollbackStrategy: "discard_staged_bundle",
			Summary:          "Out-of-process or persistent-worker source-to-bundle staging via SourceKernelReloader/KernelBundleStager with zero live serving lock during build.",
		}, true
	case UpdateCUDASlotHotSwap:
		return LiveUpdateSpec{
			Mechanism:          UpdateCUDASlotHotSwap,
			Planes:             []EnginePlane{PlaneHardware},
			TouchesVRAM:        true,
			LiveServingLock:    true,
			Synchronization:    "global_slot_mutex_and_graph_recapture_fence",
			TargetLatencyMs:    10.0,
			WarmCacheLatencyMs: 0.1,
			RollbackLatencyMs:  0.1,
			RollbackStrategy:   "lkg_pointer_restore",
			Summary:            "In-process GPU kernel slot replacement on PlaneHardware with warm LRU cache and <=0.1ms LKG pointer rollback.",
		}, true
	case UpdateDualBankGraphSwap:
		return LiveUpdateSpec{
			Mechanism:         UpdateDualBankGraphSwap,
			Planes:            []EnginePlane{PlaneHardware},
			TouchesVRAM:       true,
			LiveServingLock:   false,
			Synchronization:   "epoch_rcu_off_path_capture_atomic_flip_reader_drain",
			TargetLatencyMs:   1.0,
			RollbackLatencyMs: 0.1,
			RollbackStrategy:  "atomic_bank_pointer_revert",
			Summary:           "Zero-drop Epoch-RCU dual-bank graph shadow-arena swap on PlaneHardware via off-path capture and atomic epoch flip.",
		}, true
	case UpdateCartridgeProcessSwap:
		return LiveUpdateSpec{
			Mechanism:        UpdateCartridgeProcessSwap,
			Planes:           SupportedPlanes(),
			TouchesVRAM:      true,
			LiveServingLock:  false,
			Synchronization:  "cross_process_flock_standby_socket_handoff",
			TargetLatencyMs:  100.0,
			RollbackStrategy: "standby_drain_and_previous_process_retain",
			Summary:          "Cross-process flock whole-cartridge or lock-v2 standby handoff across all engine planes.",
		}, true
	default:
		return LiveUpdateSpec{}, false
	}
}

type CompilerRoute string

const (
	CompilerRouteStrictNativeTIR   CompilerRoute = "strict_native_tir"
	CompilerRouteGoKernelDSL       CompilerRoute = "go_kernel_dsl"
	CompilerRouteTIRVendorLowering CompilerRoute = "tir_vendor_lowering"
	CompilerRouteHostToolchain     CompilerRoute = "host_app_toolchain"
)

func SupportedCompilerRoutes() []CompilerRoute {
	return []CompilerRoute{
		CompilerRouteStrictNativeTIR,
		CompilerRouteGoKernelDSL,
		CompilerRouteTIRVendorLowering,
		CompilerRouteHostToolchain,
	}
}

func (r CompilerRoute) Valid() bool {
	return slices.Contains(SupportedCompilerRoutes(), r)
}

type CompilationMode string

const (
	CompileModeStrictNative CompilationMode = "strict_native"
	CompileModeComparison   CompilationMode = "comparison"
)

func (m CompilationMode) Valid() bool {
	return m == CompileModeStrictNative || m == CompileModeComparison
}

type CompileOutcome string

const (
	CompileOutcomePass        CompileOutcome = "pass"
	CompileOutcomeUnsupported CompileOutcome = "unsupported"
	CompileOutcomeFailed      CompileOutcome = "failed"
	CompileOutcomeUnverified  CompileOutcome = "unverified"
)

func (o CompileOutcome) Valid() bool {
	switch o {
	case CompileOutcomePass, CompileOutcomeUnsupported, CompileOutcomeFailed, CompileOutcomeUnverified:
		return true
	default:
		return false
	}
}

type EnforcementPhase string

const (
	PhaseRepoBuildGate        EnforcementPhase = "repo_build_gate"
	PhaseAuthoringBudget      EnforcementPhase = "authoring_search_budget"
	PhaseCompileStageA        EnforcementPhase = "compile_stage_a"
	PhaseBinaryStageB         EnforcementPhase = "binary_stage_b"
	PhasePreAdmissionCanary   EnforcementPhase = "preadmission_canary"
	PhaseSwapActivation       EnforcementPhase = "swap_activation"
	PhaseRuntimeWatchdog      EnforcementPhase = "runtime_canary_watchdog"
	PhaseSecurityAdjudication EnforcementPhase = "security_adjudication"
)

func SupportedEnforcementPhases() []EnforcementPhase {
	return []EnforcementPhase{
		PhaseRepoBuildGate,
		PhaseAuthoringBudget,
		PhaseCompileStageA,
		PhaseBinaryStageB,
		PhasePreAdmissionCanary,
		PhaseSwapActivation,
		PhaseRuntimeWatchdog,
		PhaseSecurityAdjudication,
	}
}

func (p EnforcementPhase) Valid() bool {
	return slices.Contains(SupportedEnforcementPhases(), p)
}

type CrossingAction string

const (
	ActionRefuseBuild       CrossingAction = "refuse_build"
	ActionBrakeSearch       CrossingAction = "brake_search"
	ActionRejectPreserveLKG CrossingAction = "reject_preserve_lkg"
	ActionInvalidateKVEpoch CrossingAction = "invalidate_kv_epoch"
	ActionRollbackToLKG     CrossingAction = "rollback_to_lkg"
	ActionQuarantineOrDeny  CrossingAction = "quarantine_or_deny"
)

func SupportedCrossingActions() []CrossingAction {
	return []CrossingAction{
		ActionRefuseBuild,
		ActionBrakeSearch,
		ActionRejectPreserveLKG,
		ActionInvalidateKVEpoch,
		ActionRollbackToLKG,
		ActionQuarantineOrDeny,
	}
}

func (a CrossingAction) Valid() bool {
	return slices.Contains(SupportedCrossingActions(), a)
}

type BoundRefusalToken string

const (
	TokenStrictNativeBoundaryCrossed BoundRefusalToken = "STRICT_NATIVE_BOUNDARY_CROSSED"
	TokenStrictNativeUnverified      BoundRefusalToken = "STRICT_NATIVE_UNVERIFIED"
	TokenCompilerRouteUnsupported    BoundRefusalToken = "COMPILER_ROUTE_UNSUPPORTED"
	TokenBoundInvalidMeasurement     BoundRefusalToken = "BOUND_INVALID_MEASUREMENT"
	TokenRootModuleZipExceeded       BoundRefusalToken = "ROOT_MODULE_ZIP_EXCEEDED"
	TokenExploreTrialsExceeded       BoundRefusalToken = "EXPLORE_TRIALS_EXCEEDED"
	TokenPreflightDigestExceeded     BoundRefusalToken = "PREFLIGHT_DIGEST_EXCEEDED"
	TokenDiscoveryCostRatioExceeded  BoundRefusalToken = "DISCOVERY_COST_RATIO_EXCEEDED"
	TokenStageAVerifyBudgetExceeded  BoundRefusalToken = "STAGE_A_VERIFY_BUDGET_EXCEEDED"
	TokenPrefixDFACompileExceeded    BoundRefusalToken = "PREFIX_DFA_COMPILE_EXCEEDED"
	TokenStageBAuditBudgetExceeded   BoundRefusalToken = "STAGE_B_AUDIT_BUDGET_EXCEEDED"
	TokenCubinSpillFrameNonZero      BoundRefusalToken = "CUBIN_SPILL_FRAME_NONZERO"
	TokenCubinCbankExceeded          BoundRefusalToken = "CUBIN_CBANK_EXCEEDED"
	TokenTierC1RelL2Exceeded         BoundRefusalToken = "TIER_C1_REL_L2_EXCEEDED"
	TokenTierC1AATimingExceeded      BoundRefusalToken = "TIER_C1_AA_TIMING_EXCEEDED"
	TokenLosslessMeanKLExceeded      BoundRefusalToken = "LOSSLESS_MEAN_KL_EXCEEDED"
	TokenMaxTokenKLExceeded          BoundRefusalToken = "MAX_TOKEN_KL_EXCEEDED"
	TokenGreedyParityBelowFloor      BoundRefusalToken = "GREEDY_PARITY_BELOW_FLOOR"
	TokenHotReloadRegressionExceeded BoundRefusalToken = "HOTRELOAD_REGRESSION_EXCEEDED"
	TokenCanaryErrorRateExceeded     BoundRefusalToken = "CANARY_ERROR_RATE_EXCEEDED"
	TokenLKGRollbackBudgetExceeded   BoundRefusalToken = "LKG_ROLLBACK_BUDGET_EXCEEDED"
)

func ClassifyCompilerRoute(cp CompilerProvenance, mode CompilationMode, launchViaDriverPTXJIT bool) (CompilerRoute, CompileOutcome, BoundRefusalToken) {
	if !mode.Valid() {
		return "", CompileOutcomeFailed, TokenCompilerRouteUnsupported
	}

	compiler := strings.ToLower(strings.TrimSpace(cp.Compiler))
	format := strings.ToLower(strings.TrimSpace(cp.ArtifactFormat))
	digest := strings.TrimSpace(cp.SourceDigest)
	ptxJIT := launchViaDriverPTXJIT || format == "ptx"

	switch {
	case compiler == "tir":
		if format == "cubin" && !launchViaDriverPTXJIT {
			if digest == "" {
				return CompilerRouteStrictNativeTIR, CompileOutcomeUnverified, TokenStrictNativeUnverified
			}
			return CompilerRouteStrictNativeTIR, CompileOutcomePass, ""
		}
		if mode == CompileModeStrictNative {
			if ptxJIT {
				return CompilerRouteTIRVendorLowering, CompileOutcomeFailed, TokenStrictNativeBoundaryCrossed
			}
			return CompilerRouteTIRVendorLowering, CompileOutcomeUnsupported, TokenStrictNativeBoundaryCrossed
		}
		if isSupportedComparisonArtifact(format) || ptxJIT {
			return CompilerRouteTIRVendorLowering, CompileOutcomePass, ""
		}
		return CompilerRouteTIRVendorLowering, CompileOutcomeUnsupported, TokenCompilerRouteUnsupported

	case isGoKernelDSLCompiler(compiler):
		if mode == CompileModeStrictNative {
			if ptxJIT {
				return CompilerRouteGoKernelDSL, CompileOutcomeFailed, TokenStrictNativeBoundaryCrossed
			}
			return CompilerRouteGoKernelDSL, CompileOutcomeUnsupported, TokenStrictNativeBoundaryCrossed
		}
		return CompilerRouteGoKernelDSL, CompileOutcomePass, ""

	case isVendorGPUCompiler(compiler):
		if mode == CompileModeStrictNative {
			if ptxJIT {
				return CompilerRouteTIRVendorLowering, CompileOutcomeFailed, TokenStrictNativeBoundaryCrossed
			}
			return CompilerRouteTIRVendorLowering, CompileOutcomeUnsupported, TokenStrictNativeBoundaryCrossed
		}
		return CompilerRouteTIRVendorLowering, CompileOutcomePass, ""

	case isHostToolchainCompiler(compiler):
		if mode == CompileModeStrictNative {
			if ptxJIT {
				return CompilerRouteHostToolchain, CompileOutcomeFailed, TokenStrictNativeBoundaryCrossed
			}
			return CompilerRouteHostToolchain, CompileOutcomeUnsupported, TokenStrictNativeBoundaryCrossed
		}
		return CompilerRouteHostToolchain, CompileOutcomePass, ""

	case compiler == "":
		if ptxJIT && mode == CompileModeStrictNative {
			return CompilerRouteTIRVendorLowering, CompileOutcomeFailed, TokenStrictNativeBoundaryCrossed
		}
		return "", CompileOutcomeUnverified, TokenStrictNativeUnverified

	default:
		if mode == CompileModeStrictNative {
			if ptxJIT {
				return CompilerRouteTIRVendorLowering, CompileOutcomeFailed, TokenStrictNativeBoundaryCrossed
			}
			return CompilerRouteHostToolchain, CompileOutcomeUnsupported, TokenStrictNativeBoundaryCrossed
		}
		return CompilerRouteHostToolchain, CompileOutcomeUnsupported, TokenCompilerRouteUnsupported
	}
}

func isGoKernelDSLCompiler(c string) bool {
	switch c {
	case "go_kernel_dsl", "go-kernel-dsl", "gokernel", "go_dsl", "go-dsl", "dsl":
		return true
	default:
		return false
	}
}

func isVendorGPUCompiler(c string) bool {
	switch c {
	case "nvcc", "nvrtc", "ptxas", "libnvjitlink", "opencl", "clbuildprogram":
		return true
	default:
		return false
	}
}

func isHostToolchainCompiler(c string) bool {
	switch c {
	case "clang", "clang++", "gcc", "g++", "go", "gc", "rustc", "zig", "msvc":
		return true
	default:
		return false
	}
}

func isSupportedComparisonArtifact(format string) bool {
	switch format {
	case "cubin", "msl", "spirv", "ptx", "cu":
		return true
	default:
		return false
	}
}

type BoundDirection string

const (
	BoundMax   BoundDirection = "max"
	BoundMin   BoundDirection = "min"
	BoundExact BoundDirection = "exact"
)

func (d BoundDirection) Valid() bool {
	return d == BoundMax || d == BoundMin || d == BoundExact
}

type BoundSpec struct {
	ID           string            `json:"id"`
	Name         string            `json:"name"`
	Phase        EnforcementPhase  `json:"phase"`
	Unit         string            `json:"unit"`
	Direction    BoundDirection    `json:"direction"`
	Limit        float64           `json:"limit"`
	RefusalToken BoundRefusalToken `json:"refusal_token"`
	OnCrossed    CrossingAction    `json:"on_crossed"`
	Summary      string            `json:"summary"`
}

type BoundEvaluation struct {
	Bound        BoundSpec         `json:"bound"`
	Measured     float64           `json:"measured"`
	Passed       bool              `json:"passed"`
	RefusalToken BoundRefusalToken `json:"refusal_token,omitempty"`
	Action       CrossingAction    `json:"action,omitempty"`
	Reason       string            `json:"reason,omitempty"`
}

func CanonicalBoundsCatalog() []BoundSpec {
	return []BoundSpec{
		{
			ID:           "root_module_zip_mib",
			Name:         "Root module zip budget",
			Phase:        PhaseRepoBuildGate,
			Unit:         "MiB",
			Direction:    BoundMax,
			Limit:        5.0,
			RefusalToken: TokenRootModuleZipExceeded,
			OnCrossed:    ActionRefuseBuild,
			Summary:      "Root Go module zip archive must remain at or below 5.0 MiB.",
		},
		{
			ID:           "row_explore_trials",
			Name:         "Row exploration trial budget",
			Phase:        PhaseAuthoringBudget,
			Unit:         "trials",
			Direction:    BoundMax,
			Limit:        64,
			RefusalToken: TokenExploreTrialsExceeded,
			OnCrossed:    ActionBrakeSearch,
			Summary:      "Authoring search must cap per-row exploration at 64 trials.",
		},
		{
			ID:           "preflight_digest_bytes",
			Name:         "Preflight digest size",
			Phase:        PhaseAuthoringBudget,
			Unit:         "bytes",
			Direction:    BoundMax,
			Limit:        8192,
			RefusalToken: TokenPreflightDigestExceeded,
			OnCrossed:    ActionBrakeSearch,
			Summary:      "Preflight digest payload must stay at or below 8192 bytes.",
		},
		{
			ID:           "discovery_cost_ratio_upper95",
			Name:         "Discovery cost ratio upper 95%",
			Phase:        PhaseAuthoringBudget,
			Unit:         "ratio",
			Direction:    BoundMax,
			Limit:        1.50,
			RefusalToken: TokenDiscoveryCostRatioExceeded,
			OnCrossed:    ActionBrakeSearch,
			Summary:      "Upper 95% CI discovery cost ratio must remain at or below 1.50.",
		},
		{
			ID:           "stage_a_verify_ms",
			Name:         "Stage-A IR verification latency",
			Phase:        PhaseCompileStageA,
			Unit:         "ms",
			Direction:    BoundMax,
			Limit:        1.0,
			RefusalToken: TokenStageAVerifyBudgetExceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Stage-A structural IR verification must complete within 1.0 ms.",
		},
		{
			ID:           "prefix_dfa_compile_us",
			Name:         "Prefix DFA compilation latency",
			Phase:        PhaseCompileStageA,
			Unit:         "us",
			Direction:    BoundMax,
			Limit:        10.0,
			RefusalToken: TokenPrefixDFACompileExceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Prefix DFA compilation must complete within 10.0 us.",
		},
		{
			ID:           "stage_b_audit_us",
			Name:         "Stage-B binary audit latency",
			Phase:        PhaseBinaryStageB,
			Unit:         "us",
			Direction:    BoundMax,
			Limit:        50.0,
			RefusalToken: TokenStageBAuditBudgetExceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Stage-B machine binary audit must complete within 50.0 us.",
		},
		{
			ID:           "cubin_spill_frame_bytes",
			Name:         "CUBIN register spill frame size",
			Phase:        PhaseBinaryStageB,
			Unit:         "bytes",
			Direction:    BoundExact,
			Limit:        0,
			RefusalToken: TokenCubinSpillFrameNonZero,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Hot-path CUBIN kernels must have zero register spill frame bytes.",
		},
		{
			ID:           "cubin_cbank_bytes",
			Name:         "CUBIN constant bank footprint",
			Phase:        PhaseBinaryStageB,
			Unit:         "bytes",
			Direction:    BoundMax,
			Limit:        65536,
			RefusalToken: TokenCubinCbankExceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "CUBIN constant bank footprint must not exceed 65536 bytes.",
		},
		{
			ID:           "tier_c1_rel_l2",
			Name:         "Tier-C1 relative L2 error",
			Phase:        PhasePreAdmissionCanary,
			Unit:         "ratio",
			Direction:    BoundMax,
			Limit:        5e-4,
			RefusalToken: TokenTierC1RelL2Exceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Tier-C1 numerical canary relative L2 error must be at or below 5.00e-04.",
		},
		{
			ID:           "tier_c1_aa_timing_ratio",
			Name:         "Tier-C1 A/A timing ratio",
			Phase:        PhasePreAdmissionCanary,
			Unit:         "ratio",
			Direction:    BoundMax,
			Limit:        1.50,
			RefusalToken: TokenTierC1AATimingExceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Tier-C1 A/A canary timing ratio must remain at or below 1.50.",
		},
		{
			ID:           "lossless_mean_kl_nats",
			Name:         "Lossless mean KL divergence",
			Phase:        PhasePreAdmissionCanary,
			Unit:         "nats",
			Direction:    BoundMax,
			Limit:        1e-4,
			RefusalToken: TokenLosslessMeanKLExceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Lossless mean KL(ref||cand) divergence must remain at or below 1.00e-04 nats.",
		},
		{
			ID:           "max_token_kl_nats",
			Name:         "Max per-token KL divergence",
			Phase:        PhasePreAdmissionCanary,
			Unit:         "nats",
			Direction:    BoundMax,
			Limit:        1e-3,
			RefusalToken: TokenMaxTokenKLExceeded,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Maximum per-token KL(ref||cand) divergence must remain at or below 1.00e-03 nats.",
		},
		{
			ID:           "greedy_parity_ratio",
			Name:         "Greedy argmax parity ratio",
			Phase:        PhasePreAdmissionCanary,
			Unit:         "ratio",
			Direction:    BoundMin,
			Limit:        0.9999,
			RefusalToken: TokenGreedyParityBelowFloor,
			OnCrossed:    ActionRejectPreserveLKG,
			Summary:      "Per-token greedy argmax parity ratio must be at least 0.9999.",
		},
		{
			ID:           "hotreload_regression_tol_pct",
			Name:         "Hot-reload regression tolerance",
			Phase:        PhaseSwapActivation,
			Unit:         "pct",
			Direction:    BoundMax,
			Limit:        defaultRegressionTolPct,
			RefusalToken: TokenHotReloadRegressionExceeded,
			OnCrossed:    ActionRollbackToLKG,
			Summary:      "Hot-reload latency regression must stay within defaultRegressionTolPct (2.0%).",
		},
		{
			ID:           "canary_max_error_rate",
			Name:         "Runtime canary max error rate",
			Phase:        PhaseRuntimeWatchdog,
			Unit:         "ratio",
			Direction:    BoundMax,
			Limit:        defaultCanaryMaxErrorRate,
			RefusalToken: TokenCanaryErrorRateExceeded,
			OnCrossed:    ActionRollbackToLKG,
			Summary:      "Live runtime canary error rate must stay at or below defaultCanaryMaxErrorRate (0.05).",
		},
		{
			ID:           "lkg_rollback_ms",
			Name:         "LKG pointer rollback latency",
			Phase:        PhaseRuntimeWatchdog,
			Unit:         "ms",
			Direction:    BoundMax,
			Limit:        0.1,
			RefusalToken: TokenLKGRollbackBudgetExceeded,
			OnCrossed:    ActionQuarantineOrDeny,
			Summary:      "Last-known-good rollback must complete within 0.1 ms.",
		},
	}
}

func EvaluateBound(id string, measured float64) (BoundEvaluation, error) {
	catalog := CanonicalBoundsCatalog()
	idx := slices.IndexFunc(catalog, func(b BoundSpec) bool {
		return b.ID == id
	})
	if idx < 0 {
		return BoundEvaluation{}, &Error{
			Code: CodeInvalid,
			Op:   "bounds.evaluate",
			Err:  fmt.Errorf("unknown bound id %q", id),
		}
	}
	spec := catalog[idx]
	if math.IsNaN(measured) || math.IsInf(measured, 0) || measured < 0 {
		return BoundEvaluation{
			Bound:        spec,
			Measured:     measured,
			Passed:       false,
			RefusalToken: TokenBoundInvalidMeasurement,
			Action:       spec.OnCrossed,
			Reason:       fmt.Sprintf("bound %s measurement %v is invalid (NaN, Inf, or negative); fails closed", spec.ID, measured),
		}, nil
	}

	var passed bool
	var op string
	switch spec.Direction {
	case BoundMax:
		passed = measured <= spec.Limit
		op = "<="
	case BoundMin:
		passed = measured >= spec.Limit
		op = ">="
	case BoundExact:
		passed = measured == spec.Limit
		op = "=="
	default:
		return BoundEvaluation{}, &Error{
			Code: CodeInvalid,
			Op:   "bounds.evaluate",
			Err:  fmt.Errorf("unsupported bound direction %q for %q", spec.Direction, spec.ID),
		}
	}

	if passed {
		return BoundEvaluation{
			Bound:    spec,
			Measured: measured,
			Passed:   true,
		}, nil
	}
	return BoundEvaluation{
		Bound:        spec,
		Measured:     measured,
		Passed:       false,
		RefusalToken: spec.RefusalToken,
		Action:       spec.OnCrossed,
		Reason:       fmt.Sprintf("bound %s crossed: measured %g %s (required %s %g %s)", spec.ID, measured, spec.Unit, op, spec.Limit, spec.Unit),
	}, nil
}
