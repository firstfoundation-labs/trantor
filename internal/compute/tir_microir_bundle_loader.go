package compute

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
	"slices"
	"strings"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
)

const TIRBundleSchemaMicroIRV1 = "trantor.tir/microir-bundle/v1"

const (
	MicroIROpFusedResidualRMSNorm OpID = "fused_residual_rmsnorm"
	MicroIROpSwiGLUBF16GELULUT    OpID = "swiglu_bf16_gelu_lut"
	MicroIROpQuant2RowGEMVQ80     OpID = "quant_2row_gemv_q8_0"
	MicroIROpQuant2RowGEMVQ4K     OpID = "quant_2row_gemv_q4_k"
	MicroIROpRoPEQKNorm           OpID = "rope_qk_norm"
)

var (
	ErrTIRMicroIRInvalidBundle      = errors.New("compute: invalid tir microir bundle")
	ErrTIRMicroIRUnsupportedBackend = errors.New("compute: tir microir bundle missing backend payload")
	ErrTIRMicroIRCUDAUnavailable    = errors.New("compute: tir microir cuda hardware execution unavailable")
	ErrTIRMicroIRUnsupportedOp      = errors.New("compute: tir microir unsupported canonical op")
	ErrTIRMicroIRParityFailed       = errors.New("compute: tir microir cuda parity failed")
)

type TIRMicroIRCUDAHWReceipt struct {
	OpID             OpID                        `json:"op_id"`
	Entry            string                      `json:"entry"`
	Arch             string                      `json:"arch"`
	DeviceSM         int                         `json:"device_sm"`
	Compiler         string                      `json:"compiler"`
	CubinSHA256      string                      `json:"cubin_sha256"`
	CubinBytes       int                         `json:"cubin_bytes"`
	StageBPassed     bool                        `json:"stage_b_passed"`
	EIAttrFrameSize  uint64                      `json:"eiattr_frame_size"`
	LocalSpillBytes  int                         `json:"local_spill_bytes"`
	NumRegs          int                         `json:"num_regs"`
	SharedSizeBytes  int                         `json:"shared_size_bytes"`
	AuditReport      cubinelf.Cubin7VectorReport `json:"audit_report"`
	MaxAbsErr        float64                     `json:"max_abs_err"`
	ParityTol        float64                     `json:"parity_tol"`
	ParityPassed     bool                        `json:"parity_passed"`
	MaxAbsGPUOutput  float64                     `json:"max_abs_gpu_output"`
	NonZeroOutput    bool                        `json:"non_zero_output"`
	OutputDigest     string                      `json:"output_digest"`
	ExecMicroseconds int64                       `json:"exec_us"`
}

type TIRMicroIRBundleV1 struct {
	Schema              string           `json:"schema"`
	OpID                OpID             `json:"op_id"`
	DType               OpDType          `json:"dtype"`
	Layout              OpLayoutContract `json:"layout"`
	Arch                string           `json:"arch"`
	Schedule            map[string]any   `json:"schedule,omitempty"`
	CUDASource          string           `json:"cuda_source,omitempty"`
	PTX                 string           `json:"ptx,omitempty"`
	MSLSource           string           `json:"msl_source,omitempty"`
	SPIRVB64            string           `json:"spirv_b64,omitempty"`
	CPUSource           string           `json:"cpu_source,omitempty"`
	ABISignature        string           `json:"abi_signature"`
	StageBDigest        string           `json:"stage_b_digest"`
	OracleReceiptSHA256 string           `json:"oracle_receipt_sha256"`
	Entry               string           `json:"entry,omitempty"`
	Backend             OpBackend        `json:"backend,omitempty"`
	Threads             uint32           `json:"threads,omitempty"`
	DynSmem             uint32           `json:"dyn_smem,omitempty"`
	LocalSpillBytes     uint32           `json:"local_spill_bytes,omitempty"`
	Grid                [3]uint32        `json:"grid,omitempty"`
	Block               [3]uint32        `json:"block,omitempty"`
	ParityTol           float64          `json:"parity_tol,omitempty"`
}

type MicroIRBundleRegistration struct {
	Bundle         TIRMicroIRBundleV1      `json:"bundle"`
	RegisteredKeys []OpDispatchKey         `json:"registered_keys"`
	PrimaryKey     OpDispatchKey           `json:"primary_key"`
	BridgeReceipt  *HotReloadBridgeReceipt `json:"bridge_receipt,omitempty"`
}

func ParseTIRMicroIRBundle(raw []byte) (TIRMicroIRBundleV1, error) {
	if len(raw) == 0 {
		return TIRMicroIRBundleV1{}, fmt.Errorf("%w: empty json", ErrTIRMicroIRInvalidBundle)
	}
	var b TIRMicroIRBundleV1
	if err := json.Unmarshal(raw, &b); err != nil {
		return TIRMicroIRBundleV1{}, fmt.Errorf("%w: %v", ErrTIRMicroIRInvalidBundle, err)
	}
	if err := ValidateTIRMicroIRBundle(b); err != nil {
		return TIRMicroIRBundleV1{}, err
	}
	return b, nil
}

func LoadTIRMicroIRBundleFile(path string) (TIRMicroIRBundleV1, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return TIRMicroIRBundleV1{}, err
	}
	return ParseTIRMicroIRBundle(raw)
}

func ValidateTIRMicroIRBundle(b TIRMicroIRBundleV1) error {
	if strings.TrimSpace(b.Schema) != TIRBundleSchemaMicroIRV1 {
		return fmt.Errorf("%w: unsupported schema %q", ErrTIRMicroIRInvalidBundle, b.Schema)
	}
	opID := strings.TrimSpace(string(b.OpID))
	if opID == "" || opID == "*" {
		return fmt.Errorf("%w: empty op_id", ErrTIRMicroIRInvalidBundle)
	}
	if hasModelSiloOpPrefix(b.OpID) {
		return fmt.Errorf("%w: %s", ErrGenericBridgeModelSiloOp, b.OpID)
	}
	if strings.TrimSpace(string(b.DType)) == "" {
		return fmt.Errorf("%w: empty dtype", ErrTIRMicroIRInvalidBundle)
	}
	if strings.TrimSpace(string(b.Layout)) == "" {
		return fmt.Errorf("%w: empty layout", ErrTIRMicroIRInvalidBundle)
	}
	if strings.TrimSpace(b.Arch) == "" {
		return fmt.Errorf("%w: empty arch", ErrTIRMicroIRInvalidBundle)
	}
	if strings.TrimSpace(b.ABISignature) == "" {
		return fmt.Errorf("%w: empty abi_signature", ErrTIRMicroIRInvalidBundle)
	}
	if strings.TrimSpace(b.StageBDigest) == "" {
		return fmt.Errorf("%w: empty stage_b_digest", ErrTIRMicroIRInvalidBundle)
	}
	if !isValidSHA256ReceiptDigest(b.OracleReceiptSHA256) {
		return fmt.Errorf("%w: invalid oracle_receipt_sha256 %q", ErrTIRMicroIRInvalidBundle, b.OracleReceiptSHA256)
	}
	if len(b.PresentBackends()) == 0 {
		return fmt.Errorf("%w: at least one backend payload is required", ErrTIRMicroIRInvalidBundle)
	}
	if spirv := strings.TrimSpace(b.SPIRVB64); spirv != "" {
		decoded, err := base64.StdEncoding.DecodeString(spirv)
		if err != nil || len(decoded) == 0 {
			return fmt.Errorf("%w: invalid spirv_b64", ErrTIRMicroIRInvalidBundle)
		}
	}
	return nil
}

func (b TIRMicroIRBundleV1) PresentBackends() []OpBackend {
	out := make([]OpBackend, 0, 4)
	if strings.TrimSpace(b.PTX) != "" || strings.TrimSpace(b.CUDASource) != "" {
		out = append(out, OpBackendCUDA)
	}
	if strings.TrimSpace(b.MSLSource) != "" {
		out = append(out, OpBackendMetal)
	}
	if strings.TrimSpace(b.SPIRVB64) != "" {
		out = append(out, OpBackendVulkan)
	}
	if strings.TrimSpace(b.CPUSource) != "" {
		out = append(out, OpBackendCPU)
	}
	return out
}

func (b TIRMicroIRBundleV1) ToTIRBundleArtifact(backend OpBackend) (TIRBundleArtifact, error) {
	if err := ValidateTIRMicroIRBundle(b); err != nil {
		return TIRBundleArtifact{}, err
	}

	normBackend := OpBackend(strings.ToLower(strings.TrimSpace(string(backend))))
	var payload []byte
	switch normBackend {
	case OpBackendCUDA:
		if strings.TrimSpace(b.PTX) != "" {
			payload = []byte(b.PTX)
		} else if strings.TrimSpace(b.CUDASource) != "" {
			payload = []byte(b.CUDASource)
		}
	case OpBackendMetal:
		if strings.TrimSpace(b.MSLSource) != "" {
			payload = []byte(b.MSLSource)
		}
	case OpBackendVulkan:
		if spirv := strings.TrimSpace(b.SPIRVB64); spirv != "" {
			decoded, err := base64.StdEncoding.DecodeString(spirv)
			if err != nil {
				return TIRBundleArtifact{}, fmt.Errorf("%w: invalid spirv_b64: %v", ErrTIRMicroIRInvalidBundle, err)
			}
			payload = decoded
		}
	case OpBackendCPU:
		if strings.TrimSpace(b.CPUSource) != "" {
			payload = []byte(b.CPUSource)
		}
	}

	if len(payload) == 0 {
		return TIRBundleArtifact{}, fmt.Errorf("%w: %s", ErrTIRMicroIRUnsupportedBackend, normBackend)
	}

	opNorm := OpID(strings.ToLower(strings.TrimSpace(string(b.OpID))))
	dtypeNorm := OpDType(strings.ToLower(strings.TrimSpace(string(b.DType))))
	layoutNorm := OpLayoutContract(strings.ToLower(strings.TrimSpace(string(b.Layout))))
	archNorm := strings.ToLower(strings.TrimSpace(b.Arch))

	entry := strings.TrimSpace(b.Entry)
	if entry == "" {
		entry = fmt.Sprintf("%s_%s", opNorm, normBackend)
	}

	sum := sha256.Sum256(payload)
	return TIRBundleArtifact{
		Schema:          TIRBundleSchemaRuntimeSlotV1,
		OpID:            opNorm,
		DType:           dtypeNorm,
		Layout:          layoutNorm,
		Backend:         normBackend,
		Arch:            archNorm,
		Entry:           entry,
		Region:          string(opNorm),
		Image:           payload,
		ImageSHA256:     hex.EncodeToString(sum[:]),
		Threads:         b.Threads,
		DynSmem:         b.DynSmem,
		LocalSpillBytes: b.LocalSpillBytes,
		Grid:            b.Grid,
		Block:           b.Block,
		ParityTol:       b.ParityTol,
	}, nil
}

func RegisterTIRMicroIRBundle(
	ctx context.Context,
	reg *OpDispatchRegistry,
	bridge *HotReloadGenericBridge,
	raw []byte,
	invoke OpKernelInvokeFunc,
) (MicroIRBundleRegistration, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return MicroIRBundleRegistration{}, err
		}
	}

	bundle, err := ParseTIRMicroIRBundle(raw)
	if err != nil {
		return MicroIRBundleRegistration{}, err
	}

	present := bundle.PresentBackends()
	primaryBackend := selectPrimaryMicroIRBackend(bundle.Backend, present)

	artifacts := make(map[OpBackend]TIRBundleArtifact, len(present))
	for _, be := range present {
		art, err := bundle.ToTIRBundleArtifact(be)
		if err != nil {
			return MicroIRBundleRegistration{}, err
		}
		artifacts[be] = art
	}

	primaryArtifact := artifacts[primaryBackend]
	primaryKey := OpDispatchKey{
		OpID:    primaryArtifact.OpID,
		DType:   primaryArtifact.DType,
		Layout:  primaryArtifact.Layout,
		Backend: primaryArtifact.Backend,
		Arch:    primaryArtifact.Arch,
	}.Normalized()

	var liveCUDAInvoke OpKernelInvokeFunc
	if invoke == nil && slices.Contains(present, OpBackendCUDA) && TIRMicroIRCUDAAvailable() && IsCanonicalMicroIROp(bundle.OpID) {
		if cudaFn, cudaErr := NewTIRMicroIRCUDAInvoker(bundle); cudaErr == nil {
			liveCUDAInvoke = cudaFn
		}
	}

	resolveInvoke := func(be OpBackend, art TIRBundleArtifact) OpKernelInvokeFunc {
		if invoke != nil {
			return invoke
		}
		if be == OpBackendCUDA && liveCUDAInvoke != nil {
			return liveCUDAInvoke
		}
		return defaultMicroIRInvokeFunc(art, bundle.StageBDigest)
	}

	var bridgeReceipt *HotReloadBridgeReceipt
	if bridge != nil {
		primaryInvoke := resolveInvoke(primaryBackend, primaryArtifact)
		receipt, err := bridge.HotReloadBundle(ctx, primaryArtifact, primaryInvoke)
		if err != nil {
			return MicroIRBundleRegistration{}, err
		}
		bridgeReceipt = &receipt
	}

	bridgeOwnsReg := bridge != nil && reg != nil && bridge.Registry() == reg
	registeredKeys := make([]OpDispatchKey, 0, len(present))
	if reg != nil {
		for _, be := range present {
			art := artifacts[be]
			key := OpDispatchKey{
				OpID:    art.OpID,
				DType:   art.DType,
				Layout:  art.Layout,
				Backend: art.Backend,
				Arch:    art.Arch,
			}.Normalized()
			if !(bridgeOwnsReg && be == primaryBackend) {
				fn := resolveInvoke(be, art)
				if _, err := reg.Register(OpKernelEntry{
					Key:          key,
					Symbol:       art.Entry,
					Source:       TIRBundleSchemaMicroIRV1,
					BundleDigest: art.ImageSHA256,
					Invoke:       fn,
				}); err != nil {
					return MicroIRBundleRegistration{}, err
				}
			}
			registeredKeys = append(registeredKeys, key)
		}
	} else if bridge != nil {
		registeredKeys = append(registeredKeys, primaryKey)
	}

	return MicroIRBundleRegistration{
		Bundle:         bundle,
		RegisteredKeys: registeredKeys,
		PrimaryKey:     primaryKey,
		BridgeReceipt:  bridgeReceipt,
	}, nil
}

func selectPrimaryMicroIRBackend(requested OpBackend, present []OpBackend) OpBackend {
	norm := OpBackend(strings.ToLower(strings.TrimSpace(string(requested))))
	if norm != "" && slices.Contains(present, norm) {
		return norm
	}
	return present[0]
}

func defaultMicroIRInvokeFunc(artifact TIRBundleArtifact, stageBDigest string) OpKernelInvokeFunc {
	key := OpDispatchKey{
		OpID:    artifact.OpID,
		DType:   artifact.DType,
		Layout:  artifact.Layout,
		Backend: artifact.Backend,
		Arch:    artifact.Arch,
	}.Normalized()
	symbol := artifact.Entry
	digest := strings.TrimSpace(stageBDigest)
	if digest == "" {
		digest = artifact.ImageSHA256
	}
	return func(_ context.Context, _ OpInvokeRequest) (OpInvokeResult, error) {
		return OpInvokeResult{
			Backend:      key.Backend,
			Arch:         key.Arch,
			Symbol:       symbol,
			Source:       TIRBundleSchemaMicroIRV1,
			OutputDigest: digest,
		}, nil
	}
}

func isValidSHA256ReceiptDigest(raw string) bool {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(strings.ToLower(s), "sha256:") {
		s = s[len("sha256:"):]
	}
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func CanonicalMicroIROpIDs() []OpID {
	return []OpID{
		MicroIROpFusedResidualRMSNorm,
		MicroIROpSwiGLUBF16GELULUT,
		MicroIROpQuant2RowGEMVQ80,
		MicroIROpQuant2RowGEMVQ4K,
		MicroIROpRoPEQKNorm,
	}
}

func IsCanonicalMicroIROp(op OpID) bool {
	norm := OpID(strings.ToLower(strings.TrimSpace(string(op))))
	return slices.Contains(CanonicalMicroIROpIDs(), norm)
}

var (
	microIRCUDAEntryRe = regexp.MustCompile(`__global__[^{]*?\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	microIRPTXEntryRe  = regexp.MustCompile(`\.visible\s+\.entry\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
)

func resolveMicroIRCUDAEntry(bundle TIRMicroIRBundleV1) string {
	if m := microIRCUDAEntryRe.FindStringSubmatch(bundle.CUDASource); len(m) == 2 && m[1] != "" {
		return m[1]
	}
	if m := microIRPTXEntryRe.FindStringSubmatch(bundle.PTX); len(m) == 2 && m[1] != "" {
		return m[1]
	}
	if e := strings.TrimSpace(bundle.Entry); e != "" {
		return e
	}
	return strings.ToLower(strings.TrimSpace(string(bundle.OpID)))
}

func prepareMicroIRCUDASource(src string, forNVRTC bool) string {
	out := strings.ReplaceAll(src, "static const float kBF16GELULUT[257] = {", "static __constant__ float kBF16GELULUT[257] = {")
	out = strings.ReplaceAll(out, "memcpy(&bits, &x, sizeof(bits));", "bits = __float_as_uint(x);")
	out = strings.ReplaceAll(out, "memcpy(&out, &bits, sizeof(out));", "out = __uint_as_float(bits);")
	if !forNVRTC {
		return out
	}
	lines := strings.Split(out, "\n")
	filtered := make([]string, 0, len(lines)+4)
	filtered = append(filtered,
		"typedef signed char int8_t;",
		"typedef unsigned char uint8_t;",
		"typedef unsigned int uint32_t;",
	)
	for _, line := range lines {
		if strings.HasPrefix(strings.TrimSpace(line), "#include") {
			continue
		}
		filtered = append(filtered, line)
	}
	return strings.Join(filtered, "\n")
}

func microIRScheduleInt(sched map[string]any, key string, fallback int) int {
	if sched == nil {
		return fallback
	}
	raw, ok := sched[key]
	if !ok {
		return fallback
	}
	switch v := raw.(type) {
	case int:
		if v > 0 {
			return v
		}
	case int64:
		if v > 0 {
			return int(v)
		}
	case uint32:
		if v > 0 {
			return int(v)
		}
	case float64:
		if v > 0 {
			return int(v)
		}
	}
	return fallback
}

func microIRScheduleBool(sched map[string]any, key string, fallback bool) bool {
	if sched == nil {
		return fallback
	}
	raw, ok := sched[key]
	if !ok {
		return fallback
	}
	if b, ok := raw.(bool); ok {
		return b
	}
	return fallback
}

const (
	microIRGELULUTMin   = -8.0
	microIRGELULUTMax   = 8.0
	microIRGELULUTSteps = 256
)

var microIRBF16GELULUTTable = buildMicroIRBF16GELULUT()

func buildMicroIRBF16GELULUT() [microIRGELULUTSteps + 1]float32 {
	var tbl [microIRGELULUTSteps + 1]float32
	step := (microIRGELULUTMax - microIRGELULUTMin) / float64(microIRGELULUTSteps)
	for i := 0; i <= microIRGELULUTSteps; i++ {
		x := microIRGELULUTMin + float64(i)*step
		tbl[i] = microIRTruncateBF16(microIRExactGELU32(float32(x)))
	}
	return tbl
}

func microIRTruncateBF16(v float32) float32 {
	bits := math.Float32bits(v)
	lsb := (bits >> 16) & 1
	bits += 0x7FFF + lsb
	bits &= 0xFFFF0000
	return math.Float32frombits(bits)
}

func microIRExactGELU32(x float32) float32 {
	xf := float64(x)
	c := math.Sqrt(2.0 / math.Pi)
	inner := c * (xf + 0.044715*xf*xf*xf)
	return float32(0.5 * xf * (1.0 + math.Tanh(inner)))
}

func microIREvalBF16GELULUT(x float32) float32 {
	if x <= microIRGELULUTMin {
		return 0
	}
	if x >= microIRGELULUTMax {
		return microIRTruncateBF16(x)
	}
	pos := (float64(x) - microIRGELULUTMin) / (microIRGELULUTMax - microIRGELULUTMin) * float64(microIRGELULUTSteps)
	idx := int(pos)
	if idx >= microIRGELULUTSteps {
		return microIRBF16GELULUTTable[microIRGELULUTSteps]
	}
	frac := float32(pos - float64(idx))
	y0 := microIRBF16GELULUTTable[idx]
	y1 := microIRBF16GELULUTTable[idx+1]
	return y0 + frac*(y1-y0)
}

func RefMicroIRFusedResidualRMSNormFP64(x, residual, weight []float32, rows, dim int, eps float64) (out, residualOut []float32) {
	out = make([]float32, rows*dim)
	residualOut = make([]float32, rows*dim)
	for r := 0; r < rows; r++ {
		base := r * dim
		var sumSq float64
		for j := 0; j < dim; j++ {
			h := float64(x[base+j]) + float64(residual[base+j])
			residualOut[base+j] = float32(h)
			sumSq += h * h
		}
		invRMS := 1.0 / math.Sqrt(sumSq/float64(dim)+eps)
		for j := 0; j < dim; j++ {
			out[base+j] = float32(float64(residualOut[base+j]) * invRMS * float64(weight[j]))
		}
	}
	return out, residualOut
}

func RefMicroIRSwiGLUBF16GELULUTFP64(gate, up []float32, useLUT bool) []float32 {
	out := make([]float32, len(gate))
	for i := range gate {
		g := float64(gate[i])
		siluG := g / (1.0 + math.Exp(-g))
		var geluU float64
		if useLUT {
			geluU = float64(microIREvalBF16GELULUT(up[i]))
		} else {
			geluU = float64(microIRExactGELU32(up[i]))
		}
		out[i] = float32(siluG * geluU)
	}
	return out
}

func RefMicroIRQuant2RowGEMVQ80FP64(qWeights []int8, scales, x []float32, rows, cols, blockSize int) []float32 {
	out := make([]float32, rows)
	blocksPerRow := (cols + blockSize - 1) / blockSize
	for r := 0; r < rows; r++ {
		var acc float64
		for k := 0; k < cols; k++ {
			blk := k / blockSize
			sc := float64(scales[r*blocksPerRow+blk])
			w := float64(qWeights[r*cols+k]) * sc
			acc += w * float64(x[k])
		}
		out[r] = float32(acc)
	}
	return out
}

func RefMicroIRQuant2RowGEMVQ4KFP64(qWeights []uint8, scales, x []float32, rows, cols, blockSize int) []float32 {
	out := make([]float32, rows)
	blocksPerRow := (cols + blockSize - 1) / blockSize
	for r := 0; r < rows; r++ {
		var acc float64
		for k := 0; k < cols; k++ {
			blk := k / blockSize
			sc := float64(scales[r*blocksPerRow+blk])
			w := float64(int(qWeights[r*cols+k]&0xF)-8) * sc
			acc += w * float64(x[k])
		}
		out[r] = float32(acc)
	}
	return out
}

func RefMicroIRRoPEQKNormFP64(qk, weight, cosTable, sinTable []float32, numHeads, headDim int, eps float64) []float32 {
	out := make([]float32, numHeads*headDim)
	half := headDim / 2
	for h := 0; h < numHeads; h++ {
		base := h * headDim
		var sumSq float64
		for j := 0; j < headDim; j++ {
			v := float64(qk[base+j])
			sumSq += v * v
		}
		invRMS := 1.0 / math.Sqrt(sumSq/float64(headDim)+eps)
		normed := make([]float64, headDim)
		for j := 0; j < headDim; j++ {
			normed[j] = float64(qk[base+j]) * invRMS * float64(weight[j])
		}
		for i := 0; i < half; i++ {
			x0 := normed[2*i]
			x1 := normed[2*i+1]
			c := float64(cosTable[i])
			s := float64(sinTable[i])
			out[base+2*i] = float32(x0*c - x1*s)
			out[base+2*i+1] = float32(x0*s + x1*c)
		}
	}
	return out
}

func microIRPoisonedFloat32(n int, seedOffset int) []float32 {
	pattern := []float32{1.0, 3.0, 0.01, -1.0, 2.25, -0.75, 0.5, -2.0}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		base := pattern[(i+seedOffset)%len(pattern)]
		scale := 1.0 + float32((i/len(pattern))%5)*0.07
		out[i] = base * scale
	}
	return out
}

func microIRCompareFloat32(got, want []float32) (maxAbsErr float64, maxAbsGot float64, err error) {
	if len(got) != len(want) {
		return 0, 0, fmt.Errorf("length mismatch: got=%d want=%d", len(got), len(want))
	}
	for i := range want {
		g := float64(got[i])
		w := float64(want[i])
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return math.NaN(), maxAbsGot, fmt.Errorf("non-finite gpu output at index %d: %v", i, got[i])
		}
		if a := math.Abs(g); a > maxAbsGot {
			maxAbsGot = a
		}
		if d := math.Abs(g - w); d > maxAbsErr {
			maxAbsErr = d
		}
	}
	return maxAbsErr, maxAbsGot, nil
}

func microIRDigestFloat32(slices ...[]float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, s := range slices {
		for _, v := range s {
			binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
			_, _ = h.Write(buf[:])
		}
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}
