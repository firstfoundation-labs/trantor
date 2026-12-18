package compute

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
	"firstfoundation.si/trantor/pkg/enginekit"
)

const (
	TIRBundleSchemaExternalCubinV1 = "trantor.tir/external-cubin/v1"

	TIRProducerCuteDSL    = "cutedsl"
	TIRProducerTriton     = "triton"
	TIRProducerFlashInfer = "flashinfer"
	TIRProducerNVCC       = "nvcc"
	TIRProducerTIRNative  = "tir-native"

	DefaultStageBAuditBudget = 50 * time.Microsecond
)

var (
	ErrTIRBundleInvalid          = errors.New("compute: invalid tir bundle")
	ErrTIRBundleUnknownSchema    = errors.New("compute: unknown tir bundle schema")
	ErrTIRBundleUnknownProducer  = errors.New("compute: unknown tir bundle producer")
	ErrTIRBundleMissingReferrer  = errors.New("compute: receipt_referrer must be a canonical sha256 digest")
	ErrTIRBundleReferrerMismatch = errors.New("compute: receipt_referrer digest mismatch")
	ErrTIRBundleDigestMismatch   = errors.New("compute: tir bundle image/kernel sha256 digest mismatch")
	ErrTIRBundleSMMismatch       = errors.New("compute: tir bundle SM architecture mismatch")
	ErrTIRBundleABIMismatch      = errors.New("compute: tir bundle ABI profile mismatch")
	ErrTIRBundleNotELFCubin      = errors.New("compute: tir bundle payload is not a valid ELF cubin image")
	ErrTIRBundleStageBBudget     = errors.New("compute: Stage-B cubin audit exceeded latency budget")
)

type TIRBundleStageBJSON struct {
	Entry                string `json:"entry,omitempty"`
	SMArch               uint32 `json:"sm_arch,omitempty"`
	KParamCount          int    `json:"kparam_count,omitempty"`
	TotalLocalBytes      uint64 `json:"total_local_bytes,omitempty"`
	TotalStaticSMEMBytes uint64 `json:"total_static_smem_bytes,omitempty"`
	RegCount             uint32 `json:"reg_count,omitempty"`
	HasCallgraph         bool   `json:"has_callgraph,omitempty"`
	HasTrapInstruction   bool   `json:"has_trap_instruction,omitempty"`
	TextBytes            uint64 `json:"text_bytes,omitempty"`
	TextNonZero          bool   `json:"text_non_zero,omitempty"`
	TextHasPositiveWork  bool   `json:"text_has_positive_work,omitempty"`
}

type TIRBundleReceiptJSON struct {
	Schema              string               `json:"schema"`
	Producer            string               `json:"producer,omitempty"`
	Slot                string               `json:"slot,omitempty"`
	OpID                OpID                 `json:"op_id,omitempty"`
	Op                  string               `json:"op,omitempty"`
	DType               OpDType              `json:"dtype,omitempty"`
	Layout              OpLayoutContract     `json:"layout,omitempty"`
	Backend             OpBackend            `json:"backend,omitempty"`
	Arch                string               `json:"arch,omitempty"`
	SMArch              string               `json:"sm_arch,omitempty"`
	Entry               string               `json:"entry,omitempty"`
	Symbol              string               `json:"symbol,omitempty"`
	Region              string               `json:"region,omitempty"`
	Layer               int32                `json:"layer,omitempty"`
	SubSlot             uint32               `json:"sub_slot,omitempty"`
	ABI                 cubinelf.ABIProfile  `json:"abi,omitempty"`
	ABISignature        string               `json:"abi_signature,omitempty"`
	CubinPath           string               `json:"cubin_path,omitempty"`
	CubinBytes          int                  `json:"cubin_bytes,omitempty"`
	ImageBase64         string               `json:"image_base64,omitempty"`
	Image               []byte               `json:"image,omitempty"`
	ImageSHA256         string               `json:"image_sha256,omitempty"`
	KernelSHA256        string               `json:"kernel_sha256,omitempty"`
	StageBDigest        string               `json:"stage_b_digest,omitempty"`
	StageB              *TIRBundleStageBJSON `json:"stage_b,omitempty"`
	ReceiptReferrer     string               `json:"receipt_referrer,omitempty"`
	OracleReceiptSHA256 string               `json:"oracle_receipt_sha256,omitempty"`
	Threads             uint32               `json:"threads,omitempty"`
	BlockDim            int                  `json:"block_dim,omitempty"`
	DynSmem             uint32               `json:"dyn_smem,omitempty"`
	SharedBytes         int                  `json:"shared_bytes,omitempty"`
	SharedMemBytes      int                  `json:"shared_mem_bytes,omitempty"`
	MaxRegs             int                  `json:"max_regs,omitempty"`
	LocalSpillBytes     uint32               `json:"local_spill_bytes,omitempty"`
	Grid                [3]uint32            `json:"grid,omitempty"`
	Block               [3]uint32            `json:"block,omitempty"`
	ParityTol           float64              `json:"parity_tol,omitempty"`
	Schedule            map[string]any       `json:"schedule,omitempty"`
	CUDASource          string               `json:"cuda_source,omitempty"`
	PTX                 string               `json:"ptx,omitempty"`
	MSLSource           string               `json:"msl_source,omitempty"`
	SPIRVB64            string               `json:"spirv_b64,omitempty"`
	CPUSource           string               `json:"cpu_source,omitempty"`
}

type TIRBundleVerifyOptions struct {
	ExpectedSMArch        string
	ABI                   cubinelf.ABIProfile
	MaxRegs               int
	MaxSharedBytes        int
	ReceiptReferrer       string
	ReceiptBytes          []byte
	EnforceStageBBudget   bool
	MaxStageBAuditLatency time.Duration
}

type TIRBundleVerification struct {
	Schema          string                      `json:"schema"`
	Producer        string                      `json:"producer"`
	OpID            OpID                        `json:"op_id"`
	Entry           string                      `json:"entry"`
	Arch            string                      `json:"arch,omitempty"`
	Backend         OpBackend                   `json:"backend"`
	ABI             cubinelf.ABIProfile         `json:"abi,omitempty"`
	ImageSHA256     string                      `json:"image_sha256"`
	ReceiptReferrer string                      `json:"receipt_referrer"`
	StageBAudited   bool                        `json:"stage_b_audited"`
	StageBAuditUs   float64                     `json:"stage_b_audit_us"`
	Audit           cubinelf.Cubin7VectorReport `json:"audit"`
}

type HotReloadTIRBundleRequest struct {
	BundleDir             string
	BundlePath            string
	RawJSON               []byte
	Envelope              *TIRBundleReceiptJSON
	Cubin                 []byte
	ReceiptReferrer       string
	ReceiptBytes          []byte
	ExpectedSMArch        string
	ABI                   cubinelf.ABIProfile
	MaxRegs               int
	MaxSharedBytes        int
	EnforceStageBBudget   bool
	MaxStageBAuditLatency time.Duration
	Bridge                *HotReloadGenericBridge
	Registry              *OpDispatchRegistry
	Invoke                OpKernelInvokeFunc
	ApplyCUDASlot         bool
	CUDASlotParity        *bool
	CUDASlotParityTol     float64
	CUDASlotBenchIters    int
	RollbackOnRegression  bool
	DryRun                bool
}

type HotReloadTIRBundleReceipt struct {
	Schema          string                      `json:"schema"`
	Producer        string                      `json:"producer"`
	OpID            OpID                        `json:"op_id"`
	Entry           string                      `json:"entry"`
	Arch            string                      `json:"arch,omitempty"`
	Backend         OpBackend                   `json:"backend,omitempty"`
	Status          string                      `json:"status"`
	HTTPStatus      int                         `json:"http_status"`
	ImageSHA256     string                      `json:"image_sha256,omitempty"`
	ReceiptReferrer string                      `json:"receipt_referrer,omitempty"`
	StageBAudited   bool                        `json:"stage_b_audited"`
	StageBAuditUs   float64                     `json:"stage_b_audit_us,omitempty"`
	Audit           cubinelf.Cubin7VectorReport `json:"audit,omitempty"`
	BridgeReceipt   *HotReloadBridgeReceipt     `json:"bridge_receipt,omitempty"`
	CUDAReceipt     *CUDAHotReloadReceipt       `json:"cuda_receipt,omitempty"`
	RegisteredKeys  []OpDispatchKey             `json:"registered_keys,omitempty"`
	Reason          string                      `json:"reason,omitempty"`
}

func IsValidTIRBundleProducer(producer string) bool {
	switch strings.ToLower(strings.TrimSpace(producer)) {
	case TIRProducerCuteDSL, TIRProducerTriton, TIRProducerFlashInfer, TIRProducerNVCC, TIRProducerTIRNative:
		return true
	default:
		return false
	}
}

func isCanonicalSHA256Digest(s string) bool {
	if !strings.HasPrefix(s, "sha256:") || len(s) != len("sha256:")+64 {
		return false
	}
	for _, c := range s[len("sha256:"):] {
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

func normalizeDigestHex(raw string) (string, bool) {
	s := strings.ToLower(strings.TrimSpace(raw))
	s = strings.TrimPrefix(s, "sha256:")
	if len(s) != 64 {
		return "", false
	}
	if _, err := hex.DecodeString(s); err != nil {
		return "", false
	}
	return s, true
}

func resolveBundleSchemaAndProducer(env TIRBundleReceiptJSON) (string, string, error) {
	schema := strings.TrimSpace(env.Schema)
	producer := strings.ToLower(strings.TrimSpace(env.Producer))

	if schema == "" && producer != "" {
		schema = TIRBundleSchemaExternalCubinV1
	}

	switch schema {
	case TIRBundleSchemaRuntimeSlotV1, TIRBundleSchemaNativeRowV1, TIRBundleSchemaMicroIRV1:
		if producer == "" {
			producer = TIRProducerTIRNative
		}
		if !IsValidTIRBundleProducer(producer) {
			return "", "", fmt.Errorf("%w: %q", ErrTIRBundleUnknownProducer, env.Producer)
		}
		return schema, producer, nil
	case TIRBundleSchemaExternalCubinV1:
		if producer == "" || !IsValidTIRBundleProducer(producer) {
			return "", "", fmt.Errorf("%w: %q", ErrTIRBundleUnknownProducer, env.Producer)
		}
		return schema, producer, nil
	default:
		return "", "", fmt.Errorf("%w: %q", ErrTIRBundleUnknownSchema, env.Schema)
	}
}

func resolveBundleOpID(env TIRBundleReceiptJSON) OpID {
	if s := strings.TrimSpace(string(env.OpID)); s != "" {
		return OpID(strings.ToLower(s))
	}
	if s := strings.TrimSpace(env.Op); s != "" {
		return OpID(strings.ToLower(s))
	}
	if s := strings.TrimSpace(env.Slot); s != "" {
		return OpID(strings.ToLower(s))
	}
	return ""
}

func resolveBundleEntry(env TIRBundleReceiptJSON, opID OpID) string {
	if s := strings.TrimSpace(env.Entry); s != "" {
		return s
	}
	if s := strings.TrimSpace(env.Symbol); s != "" {
		return s
	}
	if opID != "" {
		switch strings.ToLower(strings.TrimSpace(string(opID))) {
		case string(OpQ3KGEMV):
			return "tir_runtime_q3k_gemv_sm120"
		case string(OpNVFP4GEMV):
			return "tir_runtime_nvfp4_gemv_sm120"
		case string(OpMXFP8GEMV):
			return "tir_runtime_mxfp8_gemv_sm120"
		case string(OpDecodeAttnGQA):
			return "tir_runtime_decode_attn_gqa_sm120"
		}
		return defaultCUDAHotReloadSymbol(string(opID))
	}
	return ""
}

func resolveBundleArch(env TIRBundleReceiptJSON) string {
	if s := strings.TrimSpace(env.Arch); s != "" {
		return strings.ToLower(s)
	}
	return strings.ToLower(strings.TrimSpace(env.SMArch))
}

func resolveBundleBackend(env TIRBundleReceiptJSON) OpBackend {
	if s := strings.ToLower(strings.TrimSpace(string(env.Backend))); s != "" {
		return OpBackend(s)
	}
	return OpBackendCUDA
}

func resolveBundleABI(schema string, env TIRBundleReceiptJSON, reqABI cubinelf.ABIProfile) (cubinelf.ABIProfile, error) {
	envABI := env.ABI
	if envABI == cubinelf.ABIProfileAny {
		sig := strings.ToLower(strings.TrimSpace(env.ABISignature))
		switch {
		case strings.Contains(sig, string(cubinelf.ABIProfileRuntimeFusedResidualRMSNorm)):
			envABI = cubinelf.ABIProfileRuntimeFusedResidualRMSNorm
		case strings.Contains(sig, string(cubinelf.ABIProfileRuntimeQ8_0GEMV)):
			envABI = cubinelf.ABIProfileRuntimeQ8_0GEMV
		case strings.Contains(sig, string(cubinelf.ABIProfileRuntimeQ4KGEMV)):
			envABI = cubinelf.ABIProfileRuntimeQ4KGEMV
		case strings.Contains(sig, string(cubinelf.ABIProfileRuntimeRMSNorm)):
			envABI = cubinelf.ABIProfileRuntimeRMSNorm
		case strings.Contains(sig, string(cubinelf.ABIProfileRuntimeAdd3)):
			envABI = cubinelf.ABIProfileRuntimeAdd3
		case strings.Contains(sig, string(cubinelf.ABIProfileRuntimeAdd)):
			envABI = cubinelf.ABIProfileRuntimeAdd
		case strings.Contains(sig, string(cubinelf.ABIProfileSlot8)):
			envABI = cubinelf.ABIProfileSlot8
		case strings.Contains(sig, string(cubinelf.ABIProfileRow4Ptr)):
			envABI = cubinelf.ABIProfileRow4Ptr
		case strings.Contains(sig, string(cubinelf.ABIProfileRow3Ptr)):
			envABI = cubinelf.ABIProfileRow3Ptr
		}
	}
	if reqABI != cubinelf.ABIProfileAny && envABI != cubinelf.ABIProfileAny && reqABI != envABI {
		return "", fmt.Errorf("%w: request wants %q, bundle declares %q", ErrTIRBundleABIMismatch, reqABI, envABI)
	}
	if reqABI != cubinelf.ABIProfileAny {
		return reqABI, nil
	}
	if envABI != cubinelf.ABIProfileAny {
		return envABI, nil
	}
	switch schema {
	case TIRBundleSchemaNativeRowV1:
		return cubinelf.ABIProfileRow3Ptr, nil
	case TIRBundleSchemaRuntimeSlotV1:
		if prof, ok := cubinelf.RuntimeSlotABIProfile(env.Slot); ok {
			return prof, nil
		}
		if strings.HasPrefix(strings.ToLower(strings.TrimSpace(env.Entry)), "tir_runtime_") {
			if prof, ok := cubinelf.RuntimeSlotABIProfile(string(resolveBundleOpID(env))); ok {
				return prof, nil
			}
		}
		slotName := strings.ToLower(strings.TrimSpace(env.Slot))
		if slotName == "" {
			slotName = strings.ToLower(strings.TrimSpace(string(resolveBundleOpID(env))))
		}
		switch slotName {
		case string(OpQ3KGEMV), string(OpNVFP4GEMV), string(OpMXFP8GEMV):
			return cubinelf.ABIProfileRuntimeQ4KGEMV, nil
		case string(OpDecodeAttnGQA):
			return cubinelf.ABIProfileAny, nil
		}
		return cubinelf.ABIProfileSlot8, nil
	default:
		return cubinelf.ABIProfileAny, nil
	}
}

func parseNativeGraphSM120EntryDims(entry string) (rows, dim int, ok bool) {
	const prefix = "tir_native_graph_sm120_"
	s := strings.ToLower(strings.TrimSpace(entry))
	if !strings.HasPrefix(s, prefix) {
		return 0, 0, false
	}
	rest := s[len(prefix):]
	parts := strings.Split(rest, "_")
	if len(parts) < 2 {
		return 0, 0, false
	}
	r, err1 := strconv.Atoi(parts[0])
	d, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil || r <= 0 || d < 2 || d%2 != 0 {
		return 0, 0, false
	}
	return r, d, true
}

func ResolveMicroIRNativeGraphLaunch(
	entry string,
	grid, block [3]uint32,
	threads uint32,
	schedule map[string]any,
	reqRows, reqCols int,
) ([3]uint32, [3]uint32, uint32) {
	outGrid := grid
	outBlock := block
	outThreads := threads

	rows := reqRows
	dim := reqCols
	if rows <= 0 {
		rows = microIRScheduleInt(schedule, "rows", 0)
	}
	if dim <= 0 {
		dim = microIRScheduleInt(schedule, "dim", 0)
	}
	if rows <= 0 || dim <= 0 {
		if er, ed, ok := parseNativeGraphSM120EntryDims(entry); ok {
			if rows <= 0 {
				rows = er
			}
			if dim <= 0 {
				dim = ed
			}
		}
	}

	if reqRows > 0 {
		outGrid = [3]uint32{uint32(reqRows), 1, 1}
	} else if outGrid[0] == 0 && rows > 0 {
		outGrid = [3]uint32{uint32(rows), 1, 1}
	}
	if outGrid[0] > 0 {
		if outGrid[1] == 0 {
			outGrid[1] = 1
		}
		if outGrid[2] == 0 {
			outGrid[2] = 1
		}
	}

	if reqCols >= 2 && reqCols%2 == 0 {
		half := uint32(reqCols / 2)
		outBlock = [3]uint32{half, 1, 1}
		outThreads = half
	} else {
		if outBlock[0] == 0 && dim >= 2 && dim%2 == 0 {
			outBlock = [3]uint32{uint32(dim / 2), 1, 1}
		}
		if outThreads == 0 {
			if outBlock[0] > 0 {
				outThreads = outBlock[0]
			} else if dim >= 2 && dim%2 == 0 {
				outThreads = uint32(dim / 2)
			}
		}
	}
	if outBlock[0] > 0 {
		if outBlock[1] == 0 {
			outBlock[1] = 1
		}
		if outBlock[2] == 0 {
			outBlock[2] = 1
		}
	}
	return outGrid, outBlock, outThreads
}

func resolveTIRBundleCUDASlotOp(opID OpID, abi cubinelf.ABIProfile) (string, error) {
	op := strings.ToLower(strings.TrimSpace(string(opID)))
	switch op {
	case "add3", "fused_residual_rmsnorm", "q3k_gemv", "nvfp4_gemv", "mxfp8_gemv", "decode_attn_gqa":
		return "", fmt.Errorf("%w: slot %q has no dedicated CUDA C hotreload slot; install via generic bridge", ErrTIRBundleInvalid, op)
	case "rmsnorm":
		if abi != cubinelf.ABIProfileAny && abi != cubinelf.ABIProfileRuntimeRMSNorm {
			return "", fmt.Errorf("%w: cuda slot rmsnorm requires %s, got %s", ErrTIRBundleABIMismatch, cubinelf.ABIProfileRuntimeRMSNorm, abi)
		}
		return "rmsnorm", nil
	case "add":
		if abi != cubinelf.ABIProfileAny && abi != cubinelf.ABIProfileRuntimeAdd {
			return "", fmt.Errorf("%w: cuda slot add requires %s, got %s", ErrTIRBundleABIMismatch, cubinelf.ABIProfileRuntimeAdd, abi)
		}
		return "add", nil
	case "q8_0_gemv":
		if abi != cubinelf.ABIProfileAny && abi != cubinelf.ABIProfileRuntimeQ8_0GEMV {
			return "", fmt.Errorf("%w: cuda slot q8_0_gemv requires %s, got %s", ErrTIRBundleABIMismatch, cubinelf.ABIProfileRuntimeQ8_0GEMV, abi)
		}
		return "q8_0_gemv", nil
	case "q4k_gemv":
		if abi != cubinelf.ABIProfileAny && abi != cubinelf.ABIProfileRuntimeQ4KGEMV {
			return "", fmt.Errorf("%w: cuda slot q4k_gemv requires %s, got %s", ErrTIRBundleABIMismatch, cubinelf.ABIProfileRuntimeQ4KGEMV, abi)
		}
		return "q4k_gemv", nil
	}
	if _, canonical, ok := parseCUDAHotReloadArgPackSlot(op); ok {
		return canonical, nil
	}
	if _, canonical, err := parseCUDAHotReloadSlot(op); err == nil {
		return canonical, nil
	}
	return "", fmt.Errorf("%w: op %q is not a live CUDA hotreload slot", ErrTIRBundleInvalid, opID)
}

func verifyBundleReceiptReferrer(schema string, env TIRBundleReceiptJSON, opts TIRBundleVerifyOptions) (string, error) {
	reqRef := strings.TrimSpace(opts.ReceiptReferrer)
	envRef := strings.TrimSpace(env.ReceiptReferrer)
	if envRef == "" && schema == TIRBundleSchemaMicroIRV1 {
		oracle := strings.TrimSpace(env.OracleReceiptSHA256)
		if oracle != "" {
			if isCanonicalSHA256Digest(oracle) {
				envRef = oracle
			} else if hexStr, ok := normalizeDigestHex(oracle); ok {
				envRef = "sha256:" + hexStr
			}
		}
	}

	if reqRef != "" && !isCanonicalSHA256Digest(reqRef) {
		return "", fmt.Errorf("%w: request receipt_referrer %q", ErrTIRBundleMissingReferrer, reqRef)
	}
	if envRef != "" && !isCanonicalSHA256Digest(envRef) {
		return "", fmt.Errorf("%w: bundle receipt_referrer %q", ErrTIRBundleMissingReferrer, envRef)
	}
	if reqRef != "" && envRef != "" && reqRef != envRef {
		return "", fmt.Errorf("%w: request %q != bundle %q", ErrTIRBundleReferrerMismatch, reqRef, envRef)
	}

	effective := reqRef
	if effective == "" {
		effective = envRef
	}
	if effective == "" {
		return "", ErrTIRBundleMissingReferrer
	}
	if len(opts.ReceiptBytes) > 0 {
		actual := sha256Digest(opts.ReceiptBytes)
		if actual != effective {
			return "", fmt.Errorf("%w: receipt payload %q != referrer %q", ErrTIRBundleReferrerMismatch, actual, effective)
		}
	}
	return effective, nil
}

func resolveBundlePathInsideDir(baseDir, relPath string) (string, error) {
	cleanRel := filepath.Clean(strings.TrimSpace(relPath))
	if cleanRel == "" || cleanRel == "." {
		return "", fmt.Errorf("%w: empty cubin_path", ErrTIRBundleInvalid)
	}
	if filepath.IsAbs(cleanRel) {
		return cleanRel, nil
	}
	joined := filepath.Join(baseDir, cleanRel)
	rel, err := filepath.Rel(baseDir, joined)
	if err != nil || strings.HasPrefix(rel, "..") {
		return "", fmt.Errorf("%w: cubin_path %q escapes bundle directory", ErrTIRBundleInvalid, relPath)
	}
	return joined, nil
}

func loadTIRBundleSource(req HotReloadTIRBundleRequest) (TIRBundleReceiptJSON, []byte, []byte, error) {
	var (
		env     TIRBundleReceiptJSON
		rawJSON []byte
		baseDir string
		err     error
	)

	switch {
	case req.Envelope != nil:
		env = *req.Envelope
		rawJSON = req.RawJSON
	case len(req.RawJSON) > 0:
		rawJSON = req.RawJSON
		if err = json.Unmarshal(rawJSON, &env); err != nil {
			return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: decode json: %v", ErrTIRBundleInvalid, err)
		}
	case strings.TrimSpace(req.BundlePath) != "":
		p := strings.TrimSpace(req.BundlePath)
		info, statErr := os.Stat(p)
		if statErr != nil {
			return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: stat %s: %v", ErrTIRBundleInvalid, p, statErr)
		}
		if info.IsDir() {
			req.BundleDir = p
		} else {
			rawJSON, err = os.ReadFile(p)
			if err != nil {
				return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: read %s: %v", ErrTIRBundleInvalid, p, err)
			}
			if err = json.Unmarshal(rawJSON, &env); err != nil {
				return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: decode %s: %v", ErrTIRBundleInvalid, p, err)
			}
			baseDir = filepath.Dir(p)
		}
	}

	if len(rawJSON) == 0 && req.Envelope == nil && strings.TrimSpace(req.BundleDir) != "" {
		baseDir = strings.TrimSpace(req.BundleDir)
		var manifestPath string
		for _, name := range []string{"receipt.json", "bundle.json", "manifest.json"} {
			candidate := filepath.Join(baseDir, name)
			if st, statErr := os.Stat(candidate); statErr == nil && !st.IsDir() {
				manifestPath = candidate
				break
			}
		}
		if manifestPath == "" {
			return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: no receipt.json, bundle.json, or manifest.json in %s", ErrTIRBundleInvalid, baseDir)
		}
		rawJSON, err = os.ReadFile(manifestPath)
		if err != nil {
			return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: read %s: %v", ErrTIRBundleInvalid, manifestPath, err)
		}
		if err = json.Unmarshal(rawJSON, &env); err != nil {
			return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: decode %s: %v", ErrTIRBundleInvalid, manifestPath, err)
		}
	}

	if req.Envelope == nil && len(rawJSON) == 0 {
		return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: bundle_dir, bundle_path, raw_json, or envelope is required", ErrTIRBundleInvalid)
	}

	image := req.Cubin
	if len(image) == 0 && len(env.Image) > 0 {
		image = env.Image
	}
	if len(image) == 0 && strings.TrimSpace(env.ImageBase64) != "" {
		decoded, decErr := base64.StdEncoding.DecodeString(strings.TrimSpace(env.ImageBase64))
		if decErr != nil || len(decoded) == 0 {
			return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: invalid image_base64", ErrTIRBundleInvalid)
		}
		image = decoded
	}
	if len(image) == 0 && strings.TrimSpace(env.CubinPath) != "" {
		cubinPath := strings.TrimSpace(env.CubinPath)
		if baseDir != "" {
			cubinPath, err = resolveBundlePathInsideDir(baseDir, cubinPath)
			if err != nil {
				return TIRBundleReceiptJSON{}, nil, nil, err
			}
		}
		image, err = os.ReadFile(cubinPath)
		if err != nil {
			return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: read cubin %s: %v", ErrTIRBundleInvalid, cubinPath, err)
		}
	}
	if len(image) == 0 && baseDir != "" {
		opID := resolveBundleOpID(env)
		entry := resolveBundleEntry(env, opID)
		for _, name := range []string{"kernel.cubin", entry + ".cubin"} {
			if name == ".cubin" {
				continue
			}
			candidate := filepath.Join(baseDir, name)
			if st, statErr := os.Stat(candidate); statErr == nil && !st.IsDir() {
				image, err = os.ReadFile(candidate)
				if err != nil {
					return TIRBundleReceiptJSON{}, nil, nil, fmt.Errorf("%w: read cubin %s: %v", ErrTIRBundleInvalid, candidate, err)
				}
				break
			}
		}
	}

	return env, image, rawJSON, nil
}

func HotReloadTIRBundleDir(ctx context.Context, dir string, opts HotReloadTIRBundleRequest) (HotReloadTIRBundleReceipt, error) {
	opts.BundleDir = dir
	return HotReloadTIRBundle(ctx, opts)
}

func HotReloadTIRBundleJSON(ctx context.Context, rawJSON, cubin []byte, opts HotReloadTIRBundleRequest) (HotReloadTIRBundleReceipt, error) {
	opts.RawJSON = rawJSON
	if len(cubin) > 0 {
		opts.Cubin = cubin
	}
	return HotReloadTIRBundle(ctx, opts)
}

func HotReloadTIRBundle(ctx context.Context, req HotReloadTIRBundleRequest) (HotReloadTIRBundleReceipt, error) {
	if !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap() {
		return HotReloadTIRBundleReceipt{
			Status:     "rejected",
			HTTPStatus: http.StatusForbidden,
			Reason:     enginekit.ErrProdLockedComputeHotSwap.Error(),
		}, enginekit.ErrProdLockedComputeHotSwap
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return HotReloadTIRBundleReceipt{
				Status:     "rejected",
				HTTPStatus: http.StatusRequestTimeout,
				Reason:     err.Error(),
			}, err
		}
	}

	env, image, rawJSON, err := loadTIRBundleSource(req)
	if err != nil {
		return HotReloadTIRBundleReceipt{
			Status:     "rejected",
			HTTPStatus: http.StatusBadRequest,
			Reason:     err.Error(),
		}, err
	}

	verifyOpts := TIRBundleVerifyOptions{
		ExpectedSMArch:        req.ExpectedSMArch,
		ABI:                   req.ABI,
		MaxRegs:               req.MaxRegs,
		MaxSharedBytes:        req.MaxSharedBytes,
		ReceiptReferrer:       req.ReceiptReferrer,
		ReceiptBytes:          req.ReceiptBytes,
		EnforceStageBBudget:   req.EnforceStageBBudget,
		MaxStageBAuditLatency: req.MaxStageBAuditLatency,
	}

	verifyEnv := env
	if strings.TrimSpace(verifyEnv.Schema) == TIRBundleSchemaMicroIRV1 && len(image) > 0 && IsELFCubinImage(image) {
		if verifyEnv.DType == "" {
			verifyEnv.DType = OpDTypeFP32
		}
		if verifyEnv.Layout == "" {
			verifyEnv.Layout = OpLayoutRowMajor
		}
		if strings.TrimSpace(verifyEnv.Arch) == "" && strings.TrimSpace(verifyEnv.SMArch) == "" && strings.TrimSpace(req.ExpectedSMArch) != "" {
			verifyEnv.Arch = strings.TrimSpace(req.ExpectedSMArch)
		}
		if strings.TrimSpace(verifyEnv.ABISignature) == "" {
			verifyEnv.ABISignature = "tir_native_graph_sm120"
		}
		if strings.TrimSpace(verifyEnv.StageBDigest) == "" {
			verifyEnv.StageBDigest = sha256Digest(image)
		}
		if strings.TrimSpace(verifyEnv.PTX) == "" && strings.TrimSpace(verifyEnv.CUDASource) == "" {
			verifyEnv.PTX = ".version 8.5\n.target sm_120\n// precompiled-cubin"
		}
	}

	ver, err := VerifyTIRBundleReceipt(verifyEnv, image, verifyOpts)
	if err == nil {
		err = validateExtendedRuntimeSlotABI(ver.Schema, verifyEnv, ver)
	}
	if err != nil {
		return HotReloadTIRBundleReceipt{
			Schema:          ver.Schema,
			Producer:        ver.Producer,
			OpID:            ver.OpID,
			Entry:           ver.Entry,
			Arch:            ver.Arch,
			Backend:         ver.Backend,
			Status:          "rejected",
			HTTPStatus:      http.StatusUnprocessableEntity,
			ImageSHA256:     ver.ImageSHA256,
			ReceiptReferrer: ver.ReceiptReferrer,
			StageBAudited:   ver.StageBAudited,
			StageBAuditUs:   ver.StageBAuditUs,
			Audit:           ver.Audit,
			Reason:          err.Error(),
		}, err
	}

	receipt := HotReloadTIRBundleReceipt{
		Schema:          ver.Schema,
		Producer:        ver.Producer,
		OpID:            ver.OpID,
		Entry:           ver.Entry,
		Arch:            ver.Arch,
		Backend:         ver.Backend,
		Status:          "admitted",
		HTTPStatus:      http.StatusOK,
		ImageSHA256:     ver.ImageSHA256,
		ReceiptReferrer: ver.ReceiptReferrer,
		StageBAudited:   ver.StageBAudited,
		StageBAuditUs:   ver.StageBAuditUs,
		Audit:           ver.Audit,
	}

	if req.DryRun {
		return receipt, nil
	}

	if ver.Schema == TIRBundleSchemaMicroIRV1 && (req.Bridge != nil || req.Registry != nil) {
		if len(image) > 0 && IsELFCubinImage(image) {
			sum := sha256.Sum256(image)
			dtype := verifyEnv.DType
			if dtype == "" {
				dtype = OpDTypeFP32
			}
			layout := verifyEnv.Layout
			if layout == "" {
				layout = OpLayoutRowMajor
			}
			arch := ver.Arch
			if arch == "" && ver.Audit.SMArch > 0 {
				arch = fmt.Sprintf("sm_%d", ver.Audit.SMArch)
			}
			var stageBStatic uint64
			if env.StageB != nil {
				stageBStatic = env.StageB.TotalStaticSMEMBytes
			}
			dynSmem := env.DynSmem
			if dynSmem == 0 && env.SharedMemBytes > 0 {
				dynSmem = uint32(env.SharedMemBytes)
			} else if dynSmem == 0 && env.SharedBytes > 0 {
				dynSmem = uint32(env.SharedBytes)
			}
			dynSmem = uint32(ResolveCubinAlignedSharedMemBytes(int(dynSmem), ver.Audit, stageBStatic, arch))
			grid, block, threads := ResolveMicroIRNativeGraphLaunch(
				ver.Entry, env.Grid, env.Block, env.Threads, env.Schedule, 0, 0,
			)
			if threads == 0 && env.BlockDim > 0 {
				threads = uint32(env.BlockDim)
			}
			artifact := TIRBundleArtifact{
				Schema:          TIRBundleSchemaRuntimeSlotV1,
				OpID:            ver.OpID,
				DType:           dtype,
				Layout:          layout,
				Backend:         ver.Backend,
				Arch:            arch,
				Entry:           ver.Entry,
				Region:          env.Region,
				Layer:           env.Layer,
				SubSlot:         env.SubSlot,
				Image:           append([]byte(nil), image...),
				ImageSHA256:     hex.EncodeToString(sum[:]),
				Threads:         threads,
				DynSmem:         dynSmem,
				LocalSpillBytes: 0,
				Grid:            grid,
				Block:           block,
				ParityTol:       env.ParityTol,
			}
			key := OpDispatchKey{
				OpID:    artifact.OpID,
				DType:   artifact.DType,
				Layout:  artifact.Layout,
				Backend: artifact.Backend,
				Arch:    artifact.Arch,
			}.Normalized()
			if req.Bridge != nil {
				br, brErr := req.Bridge.HotReloadBundle(ctx, artifact, req.Invoke)
				if brErr != nil {
					receipt.Status = "rejected"
					receipt.HTTPStatus = http.StatusUnprocessableEntity
					receipt.Reason = brErr.Error()
					return receipt, brErr
				}
				receipt.BridgeReceipt = &br
				key = br.Key
			}
			if req.Registry != nil && (req.Bridge == nil || req.Bridge.Registry() != req.Registry) {
				fn := req.Invoke
				if fn == nil {
					fn = defaultMicroIRInvokeFunc(artifact, verifyEnv.StageBDigest)
				}
				if _, regErr := req.Registry.Register(OpKernelEntry{
					Key:          key,
					Symbol:       artifact.Entry,
					Source:       TIRBundleSchemaMicroIRV1,
					BundleDigest: artifact.ImageSHA256,
					Invoke:       fn,
				}); regErr != nil {
					receipt.Status = "rejected"
					receipt.HTTPStatus = http.StatusUnprocessableEntity
					receipt.Reason = regErr.Error()
					return receipt, regErr
				}
			}
			BumpTIRGraphSwapGeneration()
			receipt.Status = "applied"
			receipt.RegisteredKeys = []OpDispatchKey{key}
			return receipt, nil
		}
		if len(rawJSON) == 0 {
			rawJSON, err = json.Marshal(env)
			if err != nil {
				receipt.Status = "rejected"
				receipt.HTTPStatus = http.StatusInternalServerError
				receipt.Reason = err.Error()
				return receipt, err
			}
		}
		regRes, regErr := RegisterTIRMicroIRBundle(ctx, req.Registry, req.Bridge, rawJSON, req.Invoke)
		if regErr != nil {
			receipt.Status = "rejected"
			receipt.HTTPStatus = http.StatusUnprocessableEntity
			receipt.Reason = regErr.Error()
			return receipt, regErr
		}
		BumpTIRGraphSwapGeneration()
		receipt.Status = "applied"
		receipt.BridgeReceipt = regRes.BridgeReceipt
		receipt.RegisteredKeys = regRes.RegisteredKeys
		return receipt, nil
	}

	if req.Bridge != nil {
		bridgeSchema := ver.Schema
		if bridgeSchema == TIRBundleSchemaExternalCubinV1 {
			bridgeSchema = TIRBundleSchemaRuntimeSlotV1
		}
		sum := sha256.Sum256(image)
		dtype := env.DType
		if dtype == "" {
			dtype = OpDTypeBF16
		}
		layout := env.Layout
		if layout == "" {
			layout = OpLayoutRowMajor
		}
		arch := ver.Arch
		if arch == "" && ver.Audit.SMArch > 0 {
			arch = fmt.Sprintf("sm_%d", ver.Audit.SMArch)
		}
		var stageBStatic uint64
		if env.StageB != nil {
			stageBStatic = env.StageB.TotalStaticSMEMBytes
		}
		dynSmem := env.DynSmem
		if dynSmem == 0 && env.SharedMemBytes > 0 {
			dynSmem = uint32(env.SharedMemBytes)
		} else if dynSmem == 0 && env.SharedBytes > 0 {
			dynSmem = uint32(env.SharedBytes)
		}
		dynSmem = uint32(ResolveCubinAlignedSharedMemBytes(int(dynSmem), ver.Audit, stageBStatic, arch))
		threads := env.Threads
		if threads == 0 && env.BlockDim > 0 {
			threads = uint32(env.BlockDim)
		}
		artifact := TIRBundleArtifact{
			Schema:          bridgeSchema,
			OpID:            ver.OpID,
			DType:           dtype,
			Layout:          layout,
			Backend:         ver.Backend,
			Arch:            arch,
			Entry:           ver.Entry,
			Region:          env.Region,
			Layer:           env.Layer,
			SubSlot:         env.SubSlot,
			Image:           append([]byte(nil), image...),
			ImageSHA256:     hex.EncodeToString(sum[:]),
			Threads:         threads,
			DynSmem:         dynSmem,
			LocalSpillBytes: 0,
			Grid:            env.Grid,
			Block:           env.Block,
			ParityTol:       env.ParityTol,
		}
		br, brErr := req.Bridge.HotReloadBundle(ctx, artifact, req.Invoke)
		if brErr != nil {
			receipt.Status = "rejected"
			receipt.HTTPStatus = http.StatusUnprocessableEntity
			receipt.Reason = brErr.Error()
			return receipt, brErr
		}
		receipt.Status = "applied"
		receipt.BridgeReceipt = &br
		receipt.RegisteredKeys = []OpDispatchKey{br.Key}
		BumpTIRGraphSwapGeneration()
	}

	if req.ApplyCUDASlot {
		cudaOp, opErr := resolveTIRBundleCUDASlotOp(ver.OpID, ver.ABI)
		if opErr != nil {
			receipt.Status = "rejected"
			receipt.HTTPStatus = http.StatusUnprocessableEntity
			receipt.Reason = opErr.Error()
			return receipt, opErr
		}
		blockDim := env.BlockDim
		if blockDim <= 0 && env.Threads > 0 {
			blockDim = int(env.Threads)
		}
		if blockDim <= 0 {
			blockDim = 256
		}
		var stageBStatic uint64
		if env.StageB != nil {
			stageBStatic = env.StageB.TotalStaticSMEMBytes
		}
		sharedMemBytes := env.SharedMemBytes
		if sharedMemBytes <= 0 && env.SharedBytes > 0 {
			sharedMemBytes = env.SharedBytes
		}
		if sharedMemBytes <= 0 && env.DynSmem > 0 {
			sharedMemBytes = int(env.DynSmem)
		}
		arch := ver.Arch
		if arch == "" && ver.Audit.SMArch > 0 {
			arch = fmt.Sprintf("sm_%d", ver.Audit.SMArch)
		}
		sharedMemBytes = ResolveCubinAlignedSharedMemBytes(sharedMemBytes, ver.Audit, stageBStatic, arch)
		parityTol := req.CUDASlotParityTol
		if parityTol <= 0 {
			parityTol = env.ParityTol
		}
		cudaRec, cudaErr := HotReloadCUDAKernel(ctx, CUDAHotReloadRequest{
			Op:                   cudaOp,
			PTXBase64:            base64.StdEncoding.EncodeToString(image),
			Symbol:               ver.Entry,
			BlockDim:             blockDim,
			SharedMemBytes:       sharedMemBytes,
			Arch:                 arch,
			Parity:               req.CUDASlotParity,
			ParityTol:            parityTol,
			BenchmarkIters:       req.CUDASlotBenchIters,
			RollbackOnRegression: req.RollbackOnRegression,
		})
		receipt.CUDAReceipt = &cudaRec
		if cudaErr != nil {
			receipt.Status = "rejected"
			receipt.HTTPStatus = http.StatusUnprocessableEntity
			receipt.Reason = cudaErr.Error()
			return receipt, cudaErr
		}
		receipt.Status = "applied"
	}

	return receipt, nil
}

func RollbackTIRBundleCUDASlot(ctx context.Context, op OpID, targetGen int) (CUDAHotReloadReceipt, error) {
	if !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap() {
		return CUDAHotReloadReceipt{
			Op:     string(op),
			Status: "rejected",
			Reason: enginekit.ErrProdLockedComputeHotSwap.Error(),
		}, enginekit.ErrProdLockedComputeHotSwap
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return CUDAHotReloadReceipt{
				Op:     string(op),
				Status: "rejected",
				Reason: err.Error(),
			}, err
		}
	}
	cudaOp, err := resolveTIRBundleCUDASlotOp(op, cubinelf.ABIProfileAny)
	if err != nil {
		return CUDAHotReloadReceipt{
			Op:     string(op),
			Status: "rejected",
			Reason: err.Error(),
		}, err
	}
	rec, err := RollbackCUDAKernel(ctx, cudaOp, targetGen)
	if err == nil {
		BumpTIRGraphSwapGeneration()
	}
	return rec, err
}

func RollbackTIRBundle(ctx context.Context, bridge *HotReloadGenericBridge, key OpDispatchKey) (HotReloadBridgeReceipt, error) {
	if !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap() {
		return HotReloadBridgeReceipt{}, enginekit.ErrProdLockedComputeHotSwap
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return HotReloadBridgeReceipt{}, err
		}
	}
	if bridge == nil {
		return HotReloadBridgeReceipt{}, fmt.Errorf("%w: nil generic bridge", ErrTIRBundleInvalid)
	}
	rec, err := bridge.RollbackBundle(key)
	if err == nil {
		BumpTIRGraphSwapGeneration()
	}
	return rec, err
}

func WriteTIRBundleHotReloadHTTP(w http.ResponseWriter, receipt HotReloadTIRBundleReceipt, err error) {
	w.Header().Set("Content-Type", "application/json")
	if errors.Is(err, enginekit.ErrProdLockedComputeHotSwap) {
		w.WriteHeader(http.StatusForbidden)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error": enginekit.ErrProdLockedComputeHotSwap.Error(),
		})
		return
	}
	status := receipt.HTTPStatus
	if status == 0 {
		if err != nil {
			status = http.StatusUnprocessableEntity
		} else {
			status = http.StatusOK
		}
	}
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(receipt)
}

func TIRRuntimeQ3KGEMVLayout() []cubinelf.SlotParamSpec {
	return []cubinelf.SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "Q3K"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "scales"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "X"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "Y"},
		{Ordinal: 4, Offset: 32, Size: 4, Name: "out"},
		{Ordinal: 5, Offset: 36, Size: 4, Name: "in"},
		{Ordinal: 6, Offset: 40, Size: 4, Name: "P"},
	}
}

func TIRRuntimeNVFP4GEMVLayout() []cubinelf.SlotParamSpec {
	return []cubinelf.SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "W"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "Wscale"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "X"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "Y"},
		{Ordinal: 4, Offset: 32, Size: 4, Name: "out"},
		{Ordinal: 5, Offset: 36, Size: 4, Name: "in"},
		{Ordinal: 6, Offset: 40, Size: 4, Name: "P"},
	}
}

func TIRRuntimeMXFP8GEMVLayout() []cubinelf.SlotParamSpec {
	return []cubinelf.SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "W"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "Wscale"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "X"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "Y"},
		{Ordinal: 4, Offset: 32, Size: 4, Name: "out"},
		{Ordinal: 5, Offset: 36, Size: 4, Name: "in"},
		{Ordinal: 6, Offset: 40, Size: 4, Name: "P"},
	}
}

func TIRRuntimeDecodeAttnGQALayout() []cubinelf.SlotParamSpec {
	return []cubinelf.SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "Q"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "KCache"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "VCache"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "BlockTable"},
		{Ordinal: 4, Offset: 32, Size: 8, Name: "Out"},
		{Ordinal: 5, Offset: 40, Size: 4, Name: "seqLen"},
		{Ordinal: 6, Offset: 44, Size: 4, Name: "headDim"},
		{Ordinal: 7, Offset: 48, Size: 4, Name: "numQHeads"},
		{Ordinal: 8, Offset: 52, Size: 4, Name: "numKVHeads"},
		{Ordinal: 9, Offset: 56, Size: 4, Name: "pageSize"},
		{Ordinal: 10, Offset: 60, Size: 4, Name: "invSqrtD"},
	}
}

func validateExtendedRuntimeSlotABI(schema string, env TIRBundleReceiptJSON, ver TIRBundleVerification) error {
	if schema != TIRBundleSchemaRuntimeSlotV1 || !ver.StageBAudited {
		return nil
	}
	slot := strings.ToLower(strings.TrimSpace(env.Slot))
	if slot == "" {
		slot = strings.ToLower(strings.TrimSpace(string(ver.OpID)))
	}
	if slot != string(OpDecodeAttnGQA) {
		return nil
	}
	want := TIRRuntimeDecodeAttnGQALayout()
	got := ver.Audit.Params
	if len(got) != len(want) {
		return fmt.Errorf("%w: slot %s requires %d params, got %d", cubinelf.ErrAuditABICrossBind, slot, len(want), len(got))
	}
	for i := range want {
		if got[i].Ordinal != want[i].Ordinal || got[i].Offset != want[i].Offset || got[i].Size != want[i].Size {
			return fmt.Errorf("%w: slot %s param[%d] got (ord=%d off=%d sz=%d) want (ord=%d off=%d sz=%d)",
				cubinelf.ErrAuditABICrossBind, slot, i,
				got[i].Ordinal, got[i].Offset, got[i].Size,
				want[i].Ordinal, want[i].Offset, want[i].Size)
		}
	}
	return nil
}
