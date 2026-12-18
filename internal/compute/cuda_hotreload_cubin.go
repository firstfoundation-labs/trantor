package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
)

type NVJitLinkPTXToCubinFunc func(ptx []byte, smArch string, flags []string) (cubin []byte, infoLog string, err error)

type PostLoadFuncAttrs struct {
	LocalSizeBytes  int `json:"local_size_bytes"`
	NumRegs         int `json:"num_regs"`
	SharedSizeBytes int `json:"shared_size_bytes"`
}

type SinglePassCubinRequest struct {
	SourceCode     string
	SourcePath     string
	PTX            []byte
	Entry          string
	SMArch         string
	ABI            cubinelf.ABIProfile
	MaxRegs        int
	MaxSharedBytes int
	Headerless     bool
	Flags          []string
}

type SinglePassCubinArtifact struct {
	PTX        []byte                      `json:"-"`
	Cubin      []byte                      `json:"-"`
	InfoLog    string                      `json:"info_log,omitempty"`
	Audit      cubinelf.Cubin7VectorReport `json:"audit"`
	Digest     string                      `json:"digest"`
	SinglePass bool                        `json:"single_pass"`
}

var (
	ErrNVJitLinkNotRegistered = errors.New("compute: nvJitLink PTX->cubin compiler not registered")
	ErrHeaderlessIncludeFound = errors.New("compute: headerless CUDA source must not contain #include directives")

	nvJitLinkHookMu sync.RWMutex
	nvJitLinkHookFn NVJitLinkPTXToCubinFunc
)

func RegisterNVJitLinkPTXToCubin(fn NVJitLinkPTXToCubinFunc) {
	nvJitLinkHookMu.Lock()
	nvJitLinkHookFn = fn
	nvJitLinkHookMu.Unlock()
}

func currentNVJitLinkHook() NVJitLinkPTXToCubinFunc {
	nvJitLinkHookMu.RLock()
	fn := nvJitLinkHookFn
	nvJitLinkHookMu.RUnlock()
	return fn
}

func ValidateHeaderlessCUDA(src []byte) error {
	for _, line := range strings.Split(string(src), "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#include") {
			return fmt.Errorf("%w: %s", ErrHeaderlessIncludeFound, trimmed)
		}
	}
	return nil
}

const (
	DefaultHotReloadMaxRegs        = 255
	DefaultHotReloadMaxSharedBytes = 99 * 1024
)

func EffectiveHotReloadMaxSharedBytes(sharedMem int) int {
	if sharedMem > DefaultHotReloadMaxSharedBytes {
		return sharedMem
	}
	return DefaultHotReloadMaxSharedBytes
}

func alignBlackwellStaticSharedMemBytes(logical uint64) int {
	if logical == 0 {
		return 0
	}
	return int(1024 + ((logical + 127) &^ 127))
}

func ResolveCubinAlignedSharedMemBytes(requested int, audit cubinelf.Cubin7VectorReport, stageBStaticSMEM uint64, arch string) int {
	eff := requested
	if eff < 0 {
		eff = 0
	}
	sm := audit.SMArch
	if sm == 0 {
		sm = parseCUDAHotReloadSMArch(arch)
	}
	staticSMEM := int(audit.SharedBytes + audit.ReservedSmem)
	if staticSMEM == 0 && stageBStaticSMEM > 0 {
		if sm >= 120 {
			staticSMEM = alignBlackwellStaticSharedMemBytes(stageBStaticSMEM)
		} else {
			staticSMEM = int(stageBStaticSMEM)
		}
	}
	if staticSMEM > eff && (requested > 0 || staticSMEM <= 48*1024) {
		eff = staticSMEM
	}
	return eff
}

func IsELFCubinImage(image []byte) bool {
	return len(image) >= 4 && image[0] == 0x7f && image[1] == 'E' && image[2] == 'L' && image[3] == 'F'
}

func ValidateHotReloadImagePreLoad(image []byte, symbol string, sharedMem int) (cubinelf.Cubin7VectorReport, error) {
	if !IsELFCubinImage(image) {
		return cubinelf.Cubin7VectorReport{}, nil
	}
	return cubinelf.AuditCubin7Vector(image, cubinelf.CubinAuditSpec{
		Entry:          symbol,
		MaxRegs:        DefaultHotReloadMaxRegs,
		MaxSharedBytes: uint64(EffectiveHotReloadMaxSharedBytes(sharedMem)),
	})
}

func CrossCheckPostLoadFuncAttrs(attrs PostLoadFuncAttrs, maxRegs, maxSharedBytes int) error {
	if maxRegs <= 0 {
		return fmt.Errorf("compute: post-load max_regs must be > 0 (got %d)", maxRegs)
	}
	if maxSharedBytes <= 0 {
		return fmt.Errorf("compute: post-load max_shared must be > 0 (got %d)", maxSharedBytes)
	}
	if attrs.LocalSizeBytes != 0 {
		return fmt.Errorf("compute: post-load LOCAL_SIZE_BYTES=%d (must be 0)", attrs.LocalSizeBytes)
	}
	if attrs.NumRegs > maxRegs {
		return fmt.Errorf("compute: post-load NUM_REGS=%d exceeds max_regs=%d", attrs.NumRegs, maxRegs)
	}
	if attrs.SharedSizeBytes > maxSharedBytes {
		return fmt.Errorf("compute: post-load SHARED_SIZE_BYTES=%d exceeds max_shared=%d", attrs.SharedSizeBytes, maxSharedBytes)
	}
	return nil
}

func CompileHeaderlessToCubin(ctx context.Context, req SinglePassCubinRequest) (SinglePassCubinArtifact, error) {
	ptx := req.PTX
	if len(ptx) == 0 {
		if req.Headerless && strings.TrimSpace(req.SourceCode) != "" {
			if err := ValidateHeaderlessCUDA([]byte(req.SourceCode)); err != nil {
				return SinglePassCubinArtifact{}, err
			}
		}
		var err error
		ptx, _, err = CompileCUDAHotReloadPTX(ctx, req.SourcePath, req.SourceCode, req.SMArch)
		if err != nil {
			return SinglePassCubinArtifact{}, err
		}
	}

	hook := currentNVJitLinkHook()
	if hook == nil {
		return SinglePassCubinArtifact{}, ErrNVJitLinkNotRegistered
	}

	smArch := strings.TrimSpace(req.SMArch)
	cubin, infoLog, err := hook(ptx, smArch, req.Flags)
	if err != nil {
		return SinglePassCubinArtifact{}, fmt.Errorf("compute: nvJitLink single-pass cubin compile: %w", err)
	}

	var expectedSM uint32
	if strings.HasPrefix(smArch, "sm_") {
		var parsed uint32
		if _, scanErr := fmt.Sscanf(strings.TrimPrefix(smArch, "sm_"), "%d", &parsed); scanErr == nil {
			expectedSM = parsed
		}
	}

	auditReport, auditErr := cubinelf.AuditCubin7Vector(cubin, cubinelf.CubinAuditSpec{
		Entry:          req.Entry,
		ExpectedSM:     expectedSM,
		ABI:            req.ABI,
		MaxRegs:        uint32(max(0, req.MaxRegs)),
		MaxSharedBytes: uint64(max(0, req.MaxSharedBytes)),
		PTXSource:      ptx,
	})
	if auditErr != nil {
		return SinglePassCubinArtifact{
			PTX:        ptx,
			Cubin:      cubin,
			InfoLog:    infoLog,
			Audit:      auditReport,
			Digest:     sha256Digest(cubin),
			SinglePass: true,
		}, auditErr
	}

	return SinglePassCubinArtifact{
		PTX:        ptx,
		Cubin:      cubin,
		InfoLog:    infoLog,
		Audit:      auditReport,
		Digest:     sha256Digest(cubin),
		SinglePass: true,
	}, nil
}

func ValidateTIRRuntimeSeams(
	ctx context.Context,
	cfg TierC1Config,
	refFn, candFn SlotCanaryRunner,
	c2Cfg TierC2Config,
	c2Provider TierC2LogitsProvider,
	binding TIRRowKernelBinding,
	rowExec TIRRowExecutor,
	gamma, x []uint16,
	rows, hidden int,
	eps float32,
) (TierC1Report, <-chan TierC2Report, TIRRowParityReport, error) {
	c1, err := RunTierC1MicroCanary(ctx, cfg, refFn, candFn)
	if err != nil {
		return c1, nil, TIRRowParityReport{}, err
	}
	parity, err := RunTIRRowParityHarness(binding, rowExec, gamma, x, rows, hidden, eps, 1e-2)
	if err != nil {
		return c1, nil, parity, err
	}
	c2Ch := LaunchTierC2KLGateAsync(ctx, c2Cfg, c2Provider)
	return c1, c2Ch, parity, nil
}

func ExecuteIsolatedFallbackEscape(ctx context.Context, req FallbackEscapeRequest) (FallbackEscapeResult, error) {
	return RunFallbackEscapeIsolated(ctx, req)
}

func AuditTIRCubinStageB(cubin []byte, spec cubinelf.CubinAuditSpec) (cubinelf.Cubin7VectorReport, time.Duration, error) {
	if !IsELFCubinImage(cubin) {
		return cubinelf.Cubin7VectorReport{
			Entry:      strings.TrimSpace(spec.Entry),
			ABI:        spec.ABI,
			Violations: []string{ErrTIRBundleNotELFCubin.Error()},
		}, 0, ErrTIRBundleNotELFCubin
	}
	start := time.Now()
	report, err := cubinelf.AuditCubin7Vector(cubin, spec)
	elapsed := time.Since(start)
	if err != nil {
		return report, elapsed, err
	}
	if report.FrameSize != 0 || report.LocalBytes != 0 {
		return report, elapsed, fmt.Errorf("%w: frame_size=%d local_bytes=%d", cubinelf.ErrAuditLocalMemForbidden, report.FrameSize, report.LocalBytes)
	}
	return report, elapsed, nil
}

func VerifyTIRBundleReceipt(env TIRBundleReceiptJSON, image []byte, opts TIRBundleVerifyOptions) (TIRBundleVerification, error) {
	schema, producer, err := resolveBundleSchemaAndProducer(env)
	if err != nil {
		return TIRBundleVerification{}, err
	}
	opID := resolveBundleOpID(env)
	if opID == "" {
		return TIRBundleVerification{Schema: schema, Producer: producer}, fmt.Errorf("%w: empty op_id", ErrTIRBundleInvalid)
	}
	entry := resolveBundleEntry(env, opID)
	arch := resolveBundleArch(env)
	backend := resolveBundleBackend(env)

	ver := TIRBundleVerification{
		Schema:   schema,
		Producer: producer,
		OpID:     opID,
		Entry:    entry,
		Arch:     arch,
		Backend:  backend,
	}

	referrer, err := verifyBundleReceiptReferrer(schema, env, opts)
	if err != nil {
		return ver, err
	}
	ver.ReceiptReferrer = referrer

	if env.LocalSpillBytes != 0 {
		return ver, fmt.Errorf("%w: local_spill_bytes=%d", ErrGenericBridgeLocalSpill, env.LocalSpillBytes)
	}
	if env.StageB != nil {
		if env.StageB.TotalLocalBytes != 0 {
			return ver, fmt.Errorf("%w: stage_b.total_local_bytes=%d", ErrGenericBridgeLocalSpill, env.StageB.TotalLocalBytes)
		}
		if env.StageB.HasTrapInstruction {
			return ver, fmt.Errorf("%w: stage_b.has_trap_instruction=true", cubinelf.ErrAuditTrapStubForbidden)
		}
		if env.StageB.HasCallgraph {
			return ver, fmt.Errorf("%w: stage_b.has_callgraph=true", cubinelf.ErrAuditCallgraphForbidden)
		}
	}

	reqSM := parseCUDAHotReloadSMArch(opts.ExpectedSMArch)
	envSM := parseCUDAHotReloadSMArch(arch)
	if reqSM != 0 && envSM != 0 && reqSM != envSM {
		return ver, fmt.Errorf("%w: expected sm_%d, bundle declares sm_%d", ErrTIRBundleSMMismatch, reqSM, envSM)
	}
	expectedSM := reqSM
	if expectedSM == 0 {
		expectedSM = envSM
	}

	abi, err := resolveBundleABI(schema, env, opts.ABI)
	if err != nil {
		return ver, err
	}
	ver.ABI = abi

	maxRegs := opts.MaxRegs
	if maxRegs <= 0 {
		maxRegs = env.MaxRegs
	}
	if maxRegs <= 0 {
		maxRegs = DefaultHotReloadMaxRegs
	}
	maxShared := opts.MaxSharedBytes
	if maxShared <= 0 {
		maxShared = DefaultHotReloadMaxSharedBytes
		if env.SharedMemBytes > maxShared {
			maxShared = env.SharedMemBytes
		}
		if env.SharedBytes > maxShared {
			maxShared = env.SharedBytes
		}
		if int(env.DynSmem) > maxShared {
			maxShared = int(env.DynSmem)
		}
	}

	if schema == TIRBundleSchemaMicroIRV1 {
		micro := TIRMicroIRBundleV1{
			Schema:              schema,
			OpID:                opID,
			DType:               env.DType,
			Layout:              env.Layout,
			Arch:                arch,
			Schedule:            env.Schedule,
			CUDASource:          env.CUDASource,
			PTX:                 env.PTX,
			MSLSource:           env.MSLSource,
			SPIRVB64:            env.SPIRVB64,
			CPUSource:           env.CPUSource,
			ABISignature:        env.ABISignature,
			StageBDigest:        env.StageBDigest,
			OracleReceiptSHA256: env.OracleReceiptSHA256,
			Entry:               entry,
			Backend:             env.Backend,
			Threads:             env.Threads,
			DynSmem:             env.DynSmem,
			LocalSpillBytes:     env.LocalSpillBytes,
			Grid:                env.Grid,
			Block:               env.Block,
			ParityTol:           env.ParityTol,
		}
		if micro.OracleReceiptSHA256 == "" {
			micro.OracleReceiptSHA256 = referrer
		}
		if err := ValidateTIRMicroIRBundle(micro); err != nil {
			return ver, err
		}
		if len(image) > 0 {
			if err := verifyBundleImageDigests(env, image, false); err != nil {
				return ver, err
			}
			sum := sha256.Sum256(image)
			ver.ImageSHA256 = "sha256:" + hex.EncodeToString(sum[:])
			if IsELFCubinImage(image) {
				rep, elapsed, auditErr := AuditTIRCubinStageB(image, cubinelf.CubinAuditSpec{
					Entry:          entry,
					ExpectedSM:     expectedSM,
					ABI:            abi,
					MaxRegs:        uint32(maxRegs),
					MaxSharedBytes: uint64(maxShared),
					PTXSource:      []byte(env.PTX),
				})
				ver.StageBAudited = true
				ver.StageBAuditUs = float64(elapsed.Nanoseconds()) / 1000.0
				ver.Audit = rep
				if auditErr != nil {
					return ver, auditErr
				}
				if err := checkStageBAuditBudget(elapsed, opts); err != nil {
					return ver, err
				}
			}
			return ver, nil
		}
		present := micro.PresentBackends()
		primary := selectPrimaryMicroIRBackend(micro.Backend, present)
		art, err := micro.ToTIRBundleArtifact(primary)
		if err != nil {
			return ver, err
		}
		ver.Backend = art.Backend
		ver.Entry = art.Entry
		ver.ImageSHA256 = "sha256:" + art.ImageSHA256
		if primary == OpBackendCUDA && strings.TrimSpace(micro.PTX) != "" {
			if stub := cubinelf.DetectPTXTrapStub([]byte(micro.PTX)); stub != "" {
				return ver, fmt.Errorf("%w: PTX contains forbidden %q", cubinelf.ErrAuditTrapStubForbidden, stub)
			}
		}
		return ver, nil
	}

	if len(image) == 0 {
		return ver, fmt.Errorf("%w: empty cubin image payload", ErrTIRBundleInvalid)
	}
	if env.CubinBytes > 0 && len(image) != env.CubinBytes {
		return ver, fmt.Errorf("%w: cubin_bytes=%d != image_len=%d", ErrTIRBundleInvalid, env.CubinBytes, len(image))
	}
	if err := verifyBundleImageDigests(env, image, true); err != nil {
		return ver, err
	}
	sum := sha256.Sum256(image)
	ver.ImageSHA256 = "sha256:" + hex.EncodeToString(sum[:])

	if backend == OpBackendCUDA {
		rep, elapsed, auditErr := AuditTIRCubinStageB(image, cubinelf.CubinAuditSpec{
			Entry:          entry,
			ExpectedSM:     expectedSM,
			ABI:            abi,
			MaxRegs:        uint32(maxRegs),
			MaxSharedBytes: uint64(maxShared),
		})
		ver.StageBAudited = true
		ver.StageBAuditUs = float64(elapsed.Nanoseconds()) / 1000.0
		ver.Audit = rep
		if auditErr != nil {
			return ver, auditErr
		}
		if err := checkStageBAuditBudget(elapsed, opts); err != nil {
			return ver, err
		}
	}

	return ver, nil
}

func verifyBundleImageDigests(env TIRBundleReceiptJSON, image []byte, requireDigest bool) error {
	sum := sha256.Sum256(image)
	actualHex := hex.EncodeToString(sum[:])

	imgDigestRaw := strings.TrimSpace(env.ImageSHA256)
	kernDigestRaw := strings.TrimSpace(env.KernelSHA256)
	if requireDigest && imgDigestRaw == "" && kernDigestRaw == "" {
		return fmt.Errorf("%w: missing image_sha256 or kernel_sha256", ErrTIRBundleDigestMismatch)
	}
	if imgDigestRaw != "" {
		wantHex, ok := normalizeDigestHex(imgDigestRaw)
		if !ok || wantHex != actualHex {
			return fmt.Errorf("%w: image_sha256 expected %q got sha256:%s", ErrTIRBundleDigestMismatch, imgDigestRaw, actualHex)
		}
	}
	if kernDigestRaw != "" {
		wantHex, ok := normalizeDigestHex(kernDigestRaw)
		if !ok || wantHex != actualHex {
			return fmt.Errorf("%w: kernel_sha256 expected %q got sha256:%s", ErrTIRBundleDigestMismatch, kernDigestRaw, actualHex)
		}
	}
	return nil
}

func checkStageBAuditBudget(elapsed time.Duration, opts TIRBundleVerifyOptions) error {
	if !opts.EnforceStageBBudget {
		return nil
	}
	budget := opts.MaxStageBAuditLatency
	if budget <= 0 {
		budget = DefaultStageBAuditBudget
	}
	if elapsed > budget {
		return fmt.Errorf("%w: elapsed=%s > budget=%s", ErrTIRBundleStageBBudget, elapsed, budget)
	}
	return nil
}
