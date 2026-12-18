package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

const (
	TIRTurnSchemaV1     = "trantor.tir/turn/v1"
	TIRRowTrialSchemaV1 = "trantor.tir/row-trial/v1"

	TIRScopeCPU    = "cpu"
	TIRScopeDevice = "device"

	DefaultTIRProbeMaxRegs        = 64
	DefaultTIRProbeMaxSharedBytes = 16384
	DefaultTIRProbeEps            = float32(1e-5)
)

var (
	ErrTIRArtifactSchemaInvalid = errors.New("compute: unsupported or invalid TIR artifact schema")
	ErrTIRArtifactStageAFailed  = errors.New("compute: TIR row-trial artifact stage_a did not pass")
	ErrTIRArtifactMissingEntry  = errors.New("compute: TIR row-trial artifact missing kernel entry or digest")
	ErrTIRCubinNotFound         = errors.New("compute: TIR candidate cubin artifact not found")
	ErrTIRCubinDigestMismatch   = errors.New("compute: TIR candidate cubin sha256 mismatch")
	ErrTIRRowExecutorMissing    = errors.New("compute: TIR device probe requires a non-nil RowExecutor")
	ErrTIRCubinResolverMissing  = errors.New("compute: TIR device probe requires a non-nil CubinResolver")
	ErrTIRNoDeviceCandidates    = errors.New("compute: TIR turn artifact has no CPU-passing candidate observations to probe on device")

	tirTurnCanonicalWidths = []int{8192, 16384, 24576, 32768}

	tirTurnQuestionClaims = map[string]string{
		"repair":  "Tile 2 repairs every failed 32-thread tile-1 baseline",
		"explain": "At failed baselines, tile 2 repairs both thread counts and threads alone do not",
		"audit":   "Tile 2 repairs baseline failures and thread count preserves every paired verdict",
	}
)

type TIRTurnPlan struct {
	Questions []string `json:"questions"`
	Limit     int      `json:"limit"`
}

type TIRTurnKey struct {
	Width   int `json:"width"`
	Threads int `json:"threads"`
	Tile    int `json:"tile"`
}

type TIRRowPolicy struct {
	LockedFloors        []string `json:"locked_floors,omitempty"`
	ZDR                 bool     `json:"zdr"`
	TenantIsolation     bool     `json:"tenant_isolation"`
	AllowFallbackEscape bool     `json:"allow_fallback_escape"`
	SignedReceipts      bool     `json:"signed_receipts"`
}

type TIRRowSchedule struct {
	Threads int `json:"threads"`
	Tile    int `json:"tile"`
	Vec     int `json:"vec"`
}

type TIRRowStatic struct {
	OK                 bool     `json:"ok"`
	StaticSMEMBytes    int      `json:"static_smem_bytes"`
	SynthesizedEffects []string `json:"synthesized_effects"`
}

type TIRRowCounterexample struct {
	Output       string   `json:"output,omitempty"`
	Row          int      `json:"row"`
	Column       int      `json:"column"`
	Expected     float64  `json:"expected"`
	Observed     *float64 `json:"observed,omitempty"`
	AllowedError float64  `json:"allowed_error"`
	Reason       string   `json:"reason"`
}

type TIRRowEvidence struct {
	FixtureVersion      string                `json:"fixture_version"`
	FixtureSHA256       string                `json:"fixture_sha256"`
	Rows                int                   `json:"rows"`
	Elements            int                   `json:"elements"`
	ResidualElements    int                   `json:"residual_elements,omitempty"`
	AbsoluteTolerance   float64               `json:"absolute_tolerance"`
	RelativeTolerance   float64               `json:"relative_tolerance"`
	WorstAbsoluteError  float64               `json:"worst_absolute_error"`
	KL0                 bool                  `json:"kl0,omitempty"`
	TwoSeedVerified     bool                  `json:"two_seed_verified,omitempty"`
	UniformRegimes      int                   `json:"uniform_regimes,omitempty"`
	Passed              bool                  `json:"passed"`
	FirstCounterexample *TIRRowCounterexample `json:"first_counterexample,omitempty"`
}

type TIRRowTrialArtifact struct {
	Schema         string         `json:"schema"`
	ContractSHA256 string         `json:"contract_sha256"`
	ParentSHA256   string         `json:"parent_sha256,omitempty"`
	PatchSHA256    string         `json:"patch_sha256,omitempty"`
	Arch           string         `json:"arch"`
	ProfileSHA256  string         `json:"profile_sha256"`
	Policy         TIRRowPolicy   `json:"policy"`
	Schedule       TIRRowSchedule `json:"schedule"`
	KernelSHA256   string         `json:"kernel_sha256"`
	Entry          string         `json:"entry"`
	CUDASHA256     string         `json:"cuda_sha256"`
	StageA         TIRRowStatic   `json:"stage_a"`
	CPU            TIRRowEvidence `json:"cpu"`
	DurationNS     int64          `json:"duration_ns,omitempty"`
	Pending        []string       `json:"pending"`
	Dtype          TIRRowDtype    `json:"dtype,omitempty"`
	CubinPath      string         `json:"cubin_path,omitempty"`
	CubinSHA256    string         `json:"cubin_sha256,omitempty"`
}

type TIRTurnAnswer struct {
	Question string       `json:"question"`
	Claim    string       `json:"claim"`
	Status   string       `json:"status"`
	Found    []int        `json:"found,omitempty"`
	Witness  []TIRTurnKey `json:"witness,omitempty"`
	Missing  []TIRTurnKey `json:"missing,omitempty"`
	New      int          `json:"new"`
	Reused   int          `json:"reused"`
}

type TIRStageBAuditSummary struct {
	Entry       string `json:"entry"`
	SMArch      uint32 `json:"sm_arch"`
	Registers   uint32 `json:"registers"`
	SharedBytes uint64 `json:"shared_bytes"`
	Passed      bool   `json:"passed"`
}

type TIRDeviceProbeReceipt struct {
	Key           TIRTurnKey             `json:"key"`
	Status        string                 `json:"status"`
	Entry         string                 `json:"entry,omitempty"`
	Dtype         TIRRowDtype            `json:"dtype,omitempty"`
	KernelSHA256  string                 `json:"kernel_sha256,omitempty"`
	CubinSHA256   string                 `json:"cubin_sha256,omitempty"`
	StageBAudit   *TIRStageBAuditSummary `json:"stage_b_audit,omitempty"`
	Parity        *TIRRowParityReport    `json:"parity,omitempty"`
	TierC1        *TierC1Report          `json:"tier_c1,omitempty"`
	DurationNS    int64                  `json:"duration_ns,omitempty"`
	Passed        bool                   `json:"passed"`
	FailureReason string                 `json:"failure_reason,omitempty"`
}

type TIRTurnObservation struct {
	Key    TIRTurnKey             `json:"key"`
	Trial  TIRRowTrialArtifact    `json:"trial"`
	Device *TIRDeviceProbeReceipt `json:"device,omitempty"`
}

type TIRTurnArtifact struct {
	Schema              string                  `json:"schema"`
	Scope               string                  `json:"scope"`
	DevicePending       bool                    `json:"device_pending"`
	Plan                TIRTurnPlan             `json:"plan"`
	Spent               int                     `json:"spent"`
	Answers             []TIRTurnAnswer         `json:"answers"`
	Requests            [][]TIRTurnKey          `json:"requests"`
	Observations        []TIRTurnObservation    `json:"observations"`
	DeviceProbes        []TIRDeviceProbeReceipt `json:"device_probes,omitempty"`
	DeviceReceiptDigest string                  `json:"device_receipt_digest,omitempty"`
}

type TIRRowTrialDeviceReceipt struct {
	Schema              string                `json:"schema"`
	Scope               string                `json:"scope"`
	DevicePending       bool                  `json:"device_pending"`
	Key                 TIRTurnKey            `json:"key"`
	Trial               TIRRowTrialArtifact   `json:"trial"`
	Probe               TIRDeviceProbeReceipt `json:"probe"`
	DeviceReceiptDigest string                `json:"device_receipt_digest"`
}

type TIRCubinResolver func(ctx context.Context, key TIRTurnKey, trial TIRRowTrialArtifact) (cubin []byte, dtype TIRRowDtype, err error)

type TIRTurnProbeConfig struct {
	DefaultDtype        TIRRowDtype
	MaxRegs             int
	MaxSharedBytes      int
	Epsilon             float32
	ParityRows          int
	ParityTolerance     float64
	Canary              TierC1Config
	CubinResolver       TIRCubinResolver
	RowExecutor         TIRRowExecutor
	CanaryRunnerFactory func(binding TIRRowKernelBinding, key TIRTurnKey, trial TIRRowTrialArtifact) SlotCanaryRunner
}

func ParseTIRArtifact(raw []byte) (string, *TIRTurnArtifact, *TIRRowTrialArtifact, error) {
	var header struct {
		Schema string `json:"schema"`
	}
	if err := json.Unmarshal(raw, &header); err != nil {
		return "", nil, nil, fmt.Errorf("%w: %v", ErrTIRArtifactSchemaInvalid, err)
	}
	switch strings.TrimSpace(header.Schema) {
	case TIRTurnSchemaV1:
		var turn TIRTurnArtifact
		if err := json.Unmarshal(raw, &turn); err != nil {
			return "", nil, nil, fmt.Errorf("%w: decode %s: %v", ErrTIRArtifactSchemaInvalid, TIRTurnSchemaV1, err)
		}
		return TIRTurnSchemaV1, &turn, nil, nil
	case TIRRowTrialSchemaV1:
		var trial TIRRowTrialArtifact
		if err := json.Unmarshal(raw, &trial); err != nil {
			return "", nil, nil, fmt.Errorf("%w: decode %s: %v", ErrTIRArtifactSchemaInvalid, TIRRowTrialSchemaV1, err)
		}
		return TIRRowTrialSchemaV1, nil, &trial, nil
	default:
		return "", nil, nil, fmt.Errorf("%w: got %q", ErrTIRArtifactSchemaInvalid, header.Schema)
	}
}

func LoadTIRArtifactFile(path string) (string, *TIRTurnArtifact, *TIRRowTrialArtifact, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", nil, nil, err
	}
	return ParseTIRArtifact(raw)
}

func NewFileTIRCubinResolver(cubinDir, overrideCubinPath string, defaultDtype TIRRowDtype) TIRCubinResolver {
	if defaultDtype == "" {
		defaultDtype = TIRRowDtypeBF16
	}
	return func(_ context.Context, key TIRTurnKey, trial TIRRowTrialArtifact) ([]byte, TIRRowDtype, error) {
		dtype := trial.Dtype
		if dtype == "" {
			dtype = defaultDtype
		}
		candidates := make([]string, 0, 5)
		if p := strings.TrimSpace(overrideCubinPath); p != "" {
			candidates = append(candidates, p)
		}
		if p := strings.TrimSpace(trial.CubinPath); p != "" {
			if filepath.IsAbs(p) || cubinDir == "" {
				candidates = append(candidates, p)
			} else {
				candidates = append(candidates, filepath.Join(cubinDir, p))
			}
		}
		if cubinDir != "" {
			if trial.Entry != "" {
				candidates = append(candidates, filepath.Join(cubinDir, trial.Entry+".cubin"))
			}
			if hexDigest := strings.TrimPrefix(strings.TrimSpace(trial.KernelSHA256), "sha256:"); hexDigest != "" {
				candidates = append(candidates, filepath.Join(cubinDir, hexDigest+".cubin"))
			}
			if key.Width > 0 {
				candidates = append(candidates, filepath.Join(cubinDir, fmt.Sprintf("w%d_t%d_tile%d.cubin", key.Width, key.Threads, key.Tile)))
			}
		}
		for _, p := range candidates {
			data, err := os.ReadFile(p)
			if err == nil {
				return data, dtype, nil
			}
			if !errors.Is(err, os.ErrNotExist) {
				return nil, "", err
			}
		}
		return nil, "", fmt.Errorf("%w: entry=%q key=%+v", ErrTIRCubinNotFound, trial.Entry, key)
	}
}

func MakeTIRRowCPUCanaryRunner(dtype TIRRowDtype, eps float32) SlotCanaryRunner {
	if eps <= 0 {
		eps = DefaultTIRProbeEps
	}
	return func(_ context.Context, _ int, T, H int, gamma, x []float32) ([]float32, time.Duration, error) {
		gammaU16 := encodeFloat32SliceToTIRRow(dtype, gamma)
		xU16 := encodeFloat32SliceToTIRRow(dtype, x)
		outU16, err := EvalTIRRowRMSNormCPU(dtype, gammaU16, xU16, T, H, eps)
		if err != nil {
			return nil, 0, err
		}
		return decodeTIRRowToFloat32Slice(dtype, outU16), 0, nil
	}
}

func MakeTIRRowCanaryRunner(binding TIRRowKernelBinding, execFn TIRRowExecutor, eps float32) SlotCanaryRunner {
	if eps <= 0 {
		eps = DefaultTIRProbeEps
	}
	return func(_ context.Context, _ int, T, H int, gamma, x []float32) ([]float32, time.Duration, error) {
		gammaU16 := encodeFloat32SliceToTIRRow(binding.Dtype, gamma)
		xU16 := encodeFloat32SliceToTIRRow(binding.Dtype, x)
		start := time.Now()
		outU16, err := execFn(binding, gammaU16, xU16, T, H, eps)
		elapsed := time.Since(start)
		if err != nil {
			return nil, elapsed, err
		}
		return decodeTIRRowToFloat32Slice(binding.Dtype, outU16), elapsed, nil
	}
}

func ExecuteTIRRowTrialDeviceProbe(ctx context.Context, trial TIRRowTrialArtifact, key TIRTurnKey, cfg TIRTurnProbeConfig) (TIRRowTrialDeviceReceipt, error) {
	if trial.Schema != TIRRowTrialSchemaV1 {
		return TIRRowTrialDeviceReceipt{}, fmt.Errorf("%w: got %q want %q", ErrTIRArtifactSchemaInvalid, trial.Schema, TIRRowTrialSchemaV1)
	}
	if !trial.StageA.OK {
		return TIRRowTrialDeviceReceipt{}, ErrTIRArtifactStageAFailed
	}
	if strings.TrimSpace(trial.Entry) == "" || strings.TrimSpace(trial.KernelSHA256) == "" {
		return TIRRowTrialDeviceReceipt{}, ErrTIRArtifactMissingEntry
	}
	if cfg.CubinResolver == nil {
		return TIRRowTrialDeviceReceipt{}, ErrTIRCubinResolverMissing
	}
	if cfg.RowExecutor == nil {
		return TIRRowTrialDeviceReceipt{}, ErrTIRRowExecutorMissing
	}

	cubin, dtype, err := cfg.CubinResolver(ctx, key, trial)
	if err != nil {
		return TIRRowTrialDeviceReceipt{}, err
	}
	if dtype == "" {
		dtype = cfg.DefaultDtype
	}
	if dtype == "" {
		dtype = TIRRowDtypeBF16
	}

	actualDigest := formatSHA256(cubin)
	if want := strings.TrimSpace(trial.CubinSHA256); want != "" && !strings.EqualFold(want, actualDigest) {
		return TIRRowTrialDeviceReceipt{}, fmt.Errorf("%w: want %s got %s", ErrTIRCubinDigestMismatch, want, actualDigest)
	}

	maxRegs := cfg.MaxRegs
	if maxRegs <= 0 {
		maxRegs = DefaultTIRProbeMaxRegs
	}
	maxShared := cfg.MaxSharedBytes
	if maxShared <= 0 {
		maxShared = max(DefaultTIRProbeMaxSharedBytes, trial.StageA.StaticSMEMBytes)
	}
	eps := cfg.Epsilon
	if eps <= 0 {
		eps = DefaultTIRProbeEps
	}
	parityTol := cfg.ParityTolerance
	if parityTol <= 0 {
		parityTol = DefaultTierC1MaxRelL2
	}

	binding, err := BindTIRRowKernel3Ptr(cubin, trial.Entry, dtype, maxRegs, maxShared)
	if err != nil {
		return TIRRowTrialDeviceReceipt{}, err
	}

	auditSummary := &TIRStageBAuditSummary{
		Entry:       binding.Audit.Entry,
		SMArch:      binding.Audit.SMArch,
		Registers:   binding.Audit.RegCount,
		SharedBytes: binding.Audit.SharedBytes,
		Passed:      binding.Audit.Passed,
	}

	hidden := cfg.Canary.HiddenDim
	if hidden <= 0 {
		if key.Width > 0 {
			hidden = key.Width
		} else if trial.CPU.Rows > 0 && trial.CPU.Elements > 0 && trial.CPU.Elements%trial.CPU.Rows == 0 {
			hidden = trial.CPU.Elements / trial.CPU.Rows
		} else {
			hidden = 128
		}
	}
	parityRows := cfg.ParityRows
	if parityRows <= 0 {
		parityRows = 4
	}

	start := time.Now()
	gammaF32, xF32 := makeRaggedOutlierInputs(parityRows, hidden)
	gammaU16 := encodeFloat32SliceToTIRRow(binding.Dtype, gammaF32)
	xU16 := encodeFloat32SliceToTIRRow(binding.Dtype, xF32)
	parityRep, parityErr := RunTIRRowParityHarness(binding, cfg.RowExecutor, gammaU16, xU16, parityRows, hidden, eps, parityTol)

	c1Cfg := cfg.Canary
	if c1Cfg.HiddenDim <= 0 {
		c1Cfg.HiddenDim = hidden
	}
	if len(c1Cfg.Shapes) == 0 {
		c1Cfg.Shapes = DefaultTierC1Shapes
	}
	if c1Cfg.MaxRelL2 <= 0 {
		c1Cfg.MaxRelL2 = parityTol
	}

	refFn := MakeTIRRowCPUCanaryRunner(binding.Dtype, eps)
	candFn := MakeTIRRowCanaryRunner(binding, cfg.RowExecutor, eps)
	if cfg.CanaryRunnerFactory != nil {
		candFn = cfg.CanaryRunnerFactory(binding, key, trial)
	}

	var c1Rep TierC1Report
	var c1Err error
	if parityErr == nil {
		c1Rep, c1Err = RunTierC1MicroCanary(ctx, c1Cfg, refFn, candFn)
	}
	elapsed := time.Since(start)
	if elapsed <= 0 {
		elapsed = time.Nanosecond
	}

	probe := TIRDeviceProbeReceipt{
		Key:          key,
		Entry:        binding.Entry,
		Dtype:        binding.Dtype,
		KernelSHA256: trial.KernelSHA256,
		CubinSHA256:  actualDigest,
		StageBAudit:  auditSummary,
		Parity:       &parityRep,
		DurationNS:   elapsed.Nanoseconds(),
	}
	if parityErr == nil {
		probe.TierC1 = &c1Rep
	}

	var evalErr error
	switch {
	case parityErr != nil:
		evalErr = parityErr
	case c1Err != nil:
		evalErr = c1Err
	}

	if evalErr != nil {
		probe.Status = "device_failed"
		probe.Passed = false
		probe.FailureReason = evalErr.Error()
	} else {
		probe.Status = "device_passed"
		probe.Passed = true
	}

	updatedTrial := trial
	updatedTrial.Dtype = binding.Dtype
	updatedTrial.CubinSHA256 = actualDigest
	updatedTrial.DurationNS = elapsed.Nanoseconds()
	updatedTrial.Pending = stripResolvedDevicePending(trial.Pending)

	receipt := TIRRowTrialDeviceReceipt{
		Schema:              TIRRowTrialSchemaV1,
		Scope:               TIRScopeDevice,
		DevicePending:       false,
		Key:                 key,
		Trial:               updatedTrial,
		Probe:               probe,
		DeviceReceiptDigest: digestStructJSON(probe),
	}
	if evalErr != nil && !isTIRNumericalOrCanaryFailure(evalErr) {
		return receipt, evalErr
	}
	return receipt, nil
}

func ExecuteTIRTurnDeviceProbe(ctx context.Context, turn TIRTurnArtifact, cfg TIRTurnProbeConfig) (TIRTurnArtifact, error) {
	if turn.Schema != TIRTurnSchemaV1 {
		return TIRTurnArtifact{}, fmt.Errorf("%w: got %q want %q", ErrTIRArtifactSchemaInvalid, turn.Schema, TIRTurnSchemaV1)
	}
	if len(turn.Observations) == 0 {
		return TIRTurnArtifact{}, ErrTIRNoDeviceCandidates
	}

	out := TIRTurnArtifact{
		Schema:        TIRTurnSchemaV1,
		Scope:         TIRScopeCPU,
		DevicePending: true,
		Plan: TIRTurnPlan{
			Questions: slices.Clone(turn.Plan.Questions),
			Limit:     turn.Plan.Limit,
		},
		Spent:        turn.Spent,
		Requests:     make([][]TIRTurnKey, len(turn.Requests)),
		Observations: make([]TIRTurnObservation, len(turn.Observations)),
		DeviceProbes: make([]TIRDeviceProbeReceipt, 0, len(turn.Observations)),
	}
	for i, req := range turn.Requests {
		out.Requests[i] = slices.Clone(req)
	}

	deviceSeen := make(map[TIRTurnKey]bool, len(turn.Observations))
	probedCount := 0

	for i, obs := range turn.Observations {
		outObs := TIRTurnObservation{
			Key:   obs.Key,
			Trial: obs.Trial,
		}
		if !obs.Trial.CPU.Passed || strings.TrimSpace(obs.Trial.Entry) == "" {
			probe := TIRDeviceProbeReceipt{
				Key:          obs.Key,
				Status:       "skipped_cpu_rejected",
				KernelSHA256: obs.Trial.KernelSHA256,
				Passed:       false,
			}
			outObs.Device = &probe
			out.Observations[i] = outObs
			out.DeviceProbes = append(out.DeviceProbes, probe)
			deviceSeen[obs.Key] = false
			continue
		}

		trialReceipt, err := ExecuteTIRRowTrialDeviceProbe(ctx, obs.Trial, obs.Key, cfg)
		if err != nil {
			return TIRTurnArtifact{}, fmt.Errorf("tir device probe %+v: %w", obs.Key, err)
		}
		probeCopy := trialReceipt.Probe
		outObs.Trial = trialReceipt.Trial
		outObs.Device = &probeCopy
		out.Observations[i] = outObs
		out.DeviceProbes = append(out.DeviceProbes, probeCopy)
		deviceSeen[obs.Key] = probeCopy.Passed
		probedCount++
	}

	if probedCount == 0 {
		return TIRTurnArtifact{}, ErrTIRNoDeviceCandidates
	}

	evalWidths := collectTIRTurnWidths(turn.Observations)
	out.Answers = make([]TIRTurnAnswer, len(turn.Plan.Questions))
	for i, q := range turn.Plan.Questions {
		ans := judgeTIRTurnQuestion(q, evalWidths, deviceSeen)
		if i < len(turn.Answers) && turn.Answers[i].Question == q {
			ans.New = turn.Answers[i].New
			ans.Reused = turn.Answers[i].Reused
			ans.Missing = slices.Clone(turn.Answers[i].Missing)
		}
		out.Answers[i] = ans
	}

	out.Scope = TIRScopeDevice
	out.DevicePending = false
	out.DeviceReceiptDigest = digestStructJSON(out.DeviceProbes)
	return out, nil
}

func isTIRNumericalOrCanaryFailure(err error) bool {
	return errors.Is(err, ErrCanaryNonFinite) ||
		errors.Is(err, ErrCanaryInputMutated) ||
		errors.Is(err, ErrCanaryRelL2Exceeded) ||
		errors.Is(err, ErrCanaryStreamDiffFailed) ||
		errors.Is(err, ErrCanaryAATimingUnstable)
}

func stripResolvedDevicePending(pending []string) []string {
	resolved := map[string]bool{
		"cuda_compile":  true,
		"stage_b":       true,
		"device_oracle": true,
		"latency":       true,
		"shadow_canary": true,
	}
	remaining := make([]string, 0, len(pending))
	for _, p := range pending {
		if !resolved[p] {
			remaining = append(remaining, p)
		}
	}
	return remaining
}

func collectTIRTurnWidths(observations []TIRTurnObservation) []int {
	widths := slices.Clone(tirTurnCanonicalWidths)
	for _, obs := range observations {
		if obs.Key.Width > 0 && !slices.Contains(widths, obs.Key.Width) {
			widths = append(widths, obs.Key.Width)
		}
	}
	slices.Sort(widths)
	return widths
}

func judgeTIRTurnQuestion(q string, widths []int, seen map[TIRTurnKey]bool) TIRTurnAnswer {
	a := TIRTurnAnswer{Question: q, Claim: tirTurnQuestionClaims[q]}
	incomplete := false
	for _, w := range widths {
		base, tile := TIRTurnKey{Width: w, Threads: 32, Tile: 1}, TIRTurnKey{Width: w, Threads: 32, Tile: 2}
		thread, both := TIRTurnKey{Width: w, Threads: 64, Tile: 1}, TIRTurnKey{Width: w, Threads: 64, Tile: 2}
		b, hasB := seen[base]
		t, hasT := seen[tile]
		h, hasH := seen[thread]
		d, hasD := seen[both]
		failed := hasB && !b
		if failed {
			a.Found = append(a.Found, w)
		}
		paired := q == "audit" || (q == "explain" && failed)
		if !hasB || (failed && !hasT) || (paired && !(hasT && hasH && hasD)) {
			incomplete = true
		}
		if a.Witness != nil {
			continue
		}
		switch {
		case failed && hasT && !t:
			a.Witness = []TIRTurnKey{base, tile}
		case paired && hasB && hasH && b != h:
			a.Witness = []TIRTurnKey{base, thread}
		case paired && failed && hasD && !d:
			a.Witness = []TIRTurnKey{base, both}
		case q == "audit" && hasT && hasD && t != d:
			a.Witness = []TIRTurnKey{tile, both}
		}
	}
	switch {
	case a.Witness != nil:
		a.Status = "counterexample"
	case incomplete:
		a.Status = "unresolved"
	case len(a.Found) == 0:
		a.Status = "no_baseline_failure"
	default:
		a.Status = "supported"
	}
	return a
}

func encodeFloat32SliceToTIRRow(dtype TIRRowDtype, in []float32) []uint16 {
	out := make([]uint16, len(in))
	if dtype == TIRRowDtypeFP16 {
		for i, v := range in {
			out[i] = Float32ToFP16Bits(v)
		}
		return out
	}
	for i, v := range in {
		out[i] = Float32ToBF16Bits(v)
	}
	return out
}

func decodeTIRRowToFloat32Slice(dtype TIRRowDtype, in []uint16) []float32 {
	out := make([]float32, len(in))
	if dtype == TIRRowDtypeFP16 {
		for i, v := range in {
			out[i] = FP16BitsToFloat32(v)
		}
		return out
	}
	for i, v := range in {
		out[i] = BF16BitsToFloat32(v)
	}
	return out
}

func formatSHA256(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func digestStructJSON(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return formatSHA256(b)
}
