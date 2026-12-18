package layoutcontract

import (
	"encoding/binary"
	"fmt"
	"math"
	"reflect"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/kquantbits"
)

// DefaultMicroOracleShape is the standard tiny [2,4,8] tensor geometry for
// fast differential micro-oracle checks.
var DefaultMicroOracleShape = []int{2, 4, 8}

// DefaultMicroOracleTimeout is the hard execution budget for RunMicroOracle.
const DefaultMicroOracleTimeout = 2 * time.Second

// TensorKernelFn evaluates a tensor operation over inputs with the given shape.
type TensorKernelFn func(shape []int, inputs ...[]float32) ([]float32, error)

// MicroOracleConfig configures a differential scalar-vs-candidate micro-oracle
// run.
type MicroOracleConfig struct {
	OpName     string
	Shape      []int
	Inputs     [][]float32
	Tolerances ToleranceSpec
	Timeout    time.Duration
}

// MicroOracleReport summarizes the differential comparison between the scalar
// reference and candidate kernel.
type MicroOracleReport struct {
	OpName           string        `json:"op_name"`
	Shape            []int         `json:"shape"`
	NumElements      int           `json:"num_elements"`
	Passed           bool          `json:"passed"`
	FirstMismatchIdx int           `json:"first_mismatch_idx"`
	MaxAbsErr        float64       `json:"max_abs_err"`
	MaxRelErr        float64       `json:"max_rel_err"`
	MaxULPErr        uint64        `json:"max_ulp_err"`
	Elapsed          time.Duration `json:"elapsed_ns"`
	FailureReason    string        `json:"failure_reason,omitempty"`
}

// Float32ULPDiff returns the IEEE-754 ULP distance between a and b, treating
// +0.0 and -0.0 as distance 0.
func Float32ULPDiff(a, b float32) uint64 {
	if a == b {
		return 0
	}
	oa := float32OrderedBits(a)
	ob := float32OrderedBits(b)
	if oa > ob {
		return uint64(oa - ob)
	}
	return uint64(ob - oa)
}

func float32OrderedBits(x float32) uint32 {
	bits := math.Float32bits(x)
	if bits&0x80000000 != 0 {
		return 0x80000000 - bits
	}
	return bits + 0x80000000
}

// DeterministicMicroInputs generates a deterministic [2,4,8] (or custom shape)
// float32 input tensor covering positive, negative, fractional, and zero values.
func DeterministicMicroInputs(shape []int) []float32 {
	n := 1
	for _, d := range shape {
		n *= d
	}
	out := make([]float32, n)
	for i := range out {
		// Deterministic pattern spanning [-3.75, +3.75] with zero at i==0.
		if i == 0 {
			out[i] = 0
			continue
		}
		sign := float32(1.0)
		if i%2 == 1 {
			sign = -1.0
		}
		out[i] = sign * float32((i%15)+1) * 0.25
	}
	return out
}

// RunMicroOracle executes scalarRef and candidate on the configured shape and
// inputs, compares their outputs element-by-element against cfg.Tolerances, and
// enforces the <2s execution budget.
func RunMicroOracle(cfg MicroOracleConfig, scalarRef, candidate TensorKernelFn) MicroOracleReport {
	start := time.Now()
	shape := cfg.Shape
	if len(shape) == 0 {
		shape = append([]int(nil), DefaultMicroOracleShape...)
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = DefaultMicroOracleTimeout
	}

	report := MicroOracleReport{
		OpName:           cfg.OpName,
		Shape:            append([]int(nil), shape...),
		FirstMismatchIdx: -1,
	}

	if scalarRef == nil || candidate == nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = "scalarRef and candidate must both be non-nil"
		return report
	}
	if SameKernelFn(scalarRef, candidate) {
		report.Elapsed = time.Since(start)
		report.FailureReason = "self-compare refused: scalarRef and candidate refer to the same function"
		return report
	}
	if err := cfg.Tolerances.Validate(); err != nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = err.Error()
		return report
	}
	n := 1
	for _, d := range shape {
		if d <= 0 {
			report.Elapsed = time.Since(start)
			report.FailureReason = fmt.Sprintf("invalid shape dim %d in %v", d, shape)
			return report
		}
		n *= d
	}
	report.NumElements = n

	inputs := cfg.Inputs
	if len(inputs) == 0 {
		inputs = [][]float32{DeterministicMicroInputs(shape)}
	}

	refOut, err := scalarRef(shape, inputs...)
	if err != nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = fmt.Sprintf("scalar reference failed: %v", err)
		return report
	}
	candOut, err := candidate(shape, inputs...)
	if err != nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = fmt.Sprintf("candidate kernel failed: %v", err)
		return report
	}

	if len(refOut) != n {
		report.Elapsed = time.Since(start)
		report.FirstMismatchIdx = 0
		report.FailureReason = fmt.Sprintf("scalar reference output len %d != expected %d", len(refOut), n)
		return report
	}
	if len(candOut) != n {
		report.Elapsed = time.Since(start)
		report.FirstMismatchIdx = 0
		report.FailureReason = fmt.Sprintf("candidate output len %d != expected %d", len(candOut), n)
		return report
	}

	exact := cfg.Tolerances.MaxULP == 0 && cfg.Tolerances.MaxAbs == 0 && cfg.Tolerances.MaxRel == 0
	passed := true

	for i := 0; i < n; i++ {
		r := float64(refOut[i])
		c := float64(candOut[i])

		if math.IsNaN(r) || math.IsNaN(c) || math.IsInf(r, 0) || math.IsInf(c, 0) {
			if math.IsInf(r, 1) && math.IsInf(c, 1) || math.IsInf(r, -1) && math.IsInf(c, -1) {
				continue
			}
			passed = false
			if report.FirstMismatchIdx == -1 {
				report.FirstMismatchIdx = i
				report.FailureReason = fmt.Sprintf("non-finite value at idx %d: ref=%v cand=%v", i, r, c)
			}
			continue
		}

		absErr := math.Abs(r - c)
		relErr := 0.0
		if absErr > 0 {
			denom := math.Abs(r)
			if denom < 1e-12 {
				denom = 1e-12
			}
			relErr = absErr / denom
		}
		ulpErr := Float32ULPDiff(refOut[i], candOut[i])

		if absErr > report.MaxAbsErr {
			report.MaxAbsErr = absErr
		}
		if relErr > report.MaxRelErr {
			report.MaxRelErr = relErr
		}
		if ulpErr > report.MaxULPErr {
			report.MaxULPErr = ulpErr
		}

		elemFail := false
		if exact {
			elemFail = ulpErr > 0
		} else {
			if cfg.Tolerances.MaxULP > 0 && ulpErr > cfg.Tolerances.MaxULP {
				elemFail = true
			}
			if cfg.Tolerances.MaxAbs > 0 && absErr > cfg.Tolerances.MaxAbs {
				elemFail = true
			}
			if cfg.Tolerances.MaxRel > 0 && relErr > cfg.Tolerances.MaxRel {
				elemFail = true
			}
		}

		if elemFail {
			passed = false
			if report.FirstMismatchIdx == -1 {
				report.FirstMismatchIdx = i
			}
		}
	}

	report.Elapsed = time.Since(start)
	if report.Elapsed > timeout {
		passed = false
		if report.FailureReason == "" {
			report.FailureReason = fmt.Sprintf("elapsed %v exceeded budget %v", report.Elapsed, timeout)
		}
	}
	report.Passed = passed
	if !passed && report.FailureReason == "" {
		report.FailureReason = fmt.Sprintf("mismatch at idx %d (max_abs=%g max_rel=%g max_ulp=%d)",
			report.FirstMismatchIdx, report.MaxAbsErr, report.MaxRelErr, report.MaxULPErr)
	}
	return report
}

// SameKernelFn reports whether a and b point to the same underlying function.
func SameKernelFn(a, b TensorKernelFn) bool {
	if a == nil || b == nil {
		return false
	}
	return reflect.ValueOf(a).Pointer() == reflect.ValueOf(b).Pointer()
}

type MicroOracleOpSpec struct {
	Name          string
	Aliases       []string
	Category      string
	DefaultShape  []int
	Tolerances    ToleranceSpec
	GoldenRef     TensorKernelFn
	Candidate     TensorKernelFn
	DefaultInputs func(shape []int) [][]float32
}

type MicroOracleSuiteReport struct {
	Passed    bool                `json:"passed"`
	OpsTotal  int                 `json:"ops_total"`
	OpsPassed int                 `json:"ops_passed"`
	OpsFailed int                 `json:"ops_failed"`
	Elapsed   time.Duration       `json:"elapsed_ns"`
	Reports   []MicroOracleReport `json:"reports"`
}

var microOracleOps = []MicroOracleOpSpec{
	{
		Name:         "identity_f32",
		Aliases:      []string{"identity", "copy_f32"},
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{},
		GoldenRef:    goldenIdentityF32,
		Candidate:    candidateIdentityF32,
	},
	{
		Name:         "silu_f32",
		Aliases:      []string{"silu"},
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{MaxULP: 2, MaxAbs: 1e-6, MaxRel: 1e-5},
		GoldenRef:    goldenSiLUF32,
		Candidate:    candidateSiLUF32,
	},
	{
		Name:         "relu_f32",
		Aliases:      []string{"relu"},
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{},
		GoldenRef:    goldenReLUF32,
		Candidate:    candidateReLUF32,
	},
	{
		Name:         "gelu_f32",
		Aliases:      []string{"gelu"},
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{MaxULP: 2, MaxAbs: 1e-6, MaxRel: 1e-5},
		GoldenRef:    goldenGELUF32,
		Candidate:    candidateGELUF32,
	},
	{
		Name:         "gelu_bf16_lut",
		Aliases:      []string{"gelu_erf_bf16_lut", "gelu_bf16"},
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{MaxULP: 0, MaxAbs: 0, MaxRel: 0},
		GoldenRef:    goldenGELUBF16LUT,
		Candidate:    candidateGELUBF16LUT,
	},
	{
		Name:         "gelu_tanh_bf16_lut",
		Aliases:      []string{"gelu_tanh_bf16"},
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{MaxULP: 0, MaxAbs: 0, MaxRel: 0},
		GoldenRef:    goldenGELUTanhBF16LUT,
		Candidate:    candidateGELUTanhBF16LUT,
	},
	{
		Name:         "rmsnorm_f32",
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{MaxULP: 2, MaxAbs: 1e-6, MaxRel: 1e-5},
		GoldenRef:    goldenRMSNorm,
		Candidate:    candidateRMSNorm,
	},
	{
		Name:         "softmax_f32",
		Aliases:      []string{"softmax"},
		Category:     "scalar",
		DefaultShape: []int{2, 4, 8},
		Tolerances:   ToleranceSpec{MaxULP: 4, MaxAbs: 1e-6, MaxRel: 1e-5},
		GoldenRef:    goldenSoftmaxF32,
		Candidate:    candidateSoftmaxF32,
	},
	{
		Name:          "rmsnorm",
		Category:      "engine",
		DefaultShape:  []int{4, 64},
		Tolerances:    ToleranceSpec{MaxULP: 8, MaxAbs: 1e-5, MaxRel: 1e-5},
		GoldenRef:     goldenRMSNorm,
		Candidate:     candidateRMSNorm,
		DefaultInputs: deterministicRMSNormInputs,
	},
	{
		Name:          "swiglu",
		Category:      "engine",
		DefaultShape:  []int{4, 64},
		Tolerances:    ToleranceSpec{MaxULP: 4, MaxAbs: 1e-5, MaxRel: 1e-5},
		GoldenRef:     goldenSwiGLU,
		Candidate:     candidateSwiGLU,
		DefaultInputs: deterministicPairInputs,
	},
	{
		Name:          "rope",
		Category:      "engine",
		DefaultShape:  []int{4, 64},
		Tolerances:    ToleranceSpec{MaxULP: 64, MaxAbs: 1e-5, MaxRel: 1e-5},
		GoldenRef:     goldenRoPE,
		Candidate:     candidateRoPE,
		DefaultInputs: deterministicRoPEInputs,
	},
	{
		Name:          "gqa_attention",
		Aliases:       []string{"sdpa", "attention"},
		Category:      "engine",
		DefaultShape:  []int{8, 32},
		Tolerances:    ToleranceSpec{MaxULP: 32, MaxAbs: 1e-5, MaxRel: 1e-5},
		GoldenRef:     goldenGQAAttention,
		Candidate:     candidateGQAAttention,
		DefaultInputs: deterministicGQAAttentionDefaultInputs,
	},
	{
		Name:          "q8_0_matvec",
		Aliases:       []string{"q8_0_dot", "q8_0"},
		Category:      "engine",
		DefaultShape:  []int{8},
		Tolerances:    ToleranceSpec{MaxAbs: 0.25, MaxRel: 0.01},
		GoldenRef:     goldenQ8_0MatVec,
		Candidate:     candidateQ8_0MatVec,
		DefaultInputs: deterministicQ8_0DefaultInputs,
	},
	{
		Name:          "q4_k_matvec",
		Aliases:       []string{"q4_k_dot", "q4_k"},
		Category:      "engine",
		DefaultShape:  []int{8},
		Tolerances:    ToleranceSpec{MaxAbs: 2e-3, MaxRel: 1e-4},
		GoldenRef:     goldenQ4_KMatVec,
		Candidate:     candidateQ4_KMatVec,
		DefaultInputs: deterministicQ4_KDefaultInputs,
	},
}

func SupportedMicroOracleOpNames() []string {
	names := make([]string, len(microOracleOps))
	for i, op := range microOracleOps {
		names[i] = op.Name
	}
	return names
}

func LookupMicroOracleOp(name string) (MicroOracleOpSpec, bool) {
	key := strings.ToLower(strings.TrimSpace(name))
	if key == "" {
		return MicroOracleOpSpec{}, false
	}
	for _, op := range microOracleOps {
		if op.Name == key {
			return op, true
		}
		for _, alias := range op.Aliases {
			if alias == key {
				return op, true
			}
		}
	}
	return MicroOracleOpSpec{}, false
}

func RunMicroOracleOp(name string, timeout time.Duration) (MicroOracleReport, error) {
	op, ok := LookupMicroOracleOp(name)
	if !ok {
		return MicroOracleReport{}, fmt.Errorf("unsupported op %q (supported: %s)", name, strings.Join(SupportedMicroOracleOpNames(), ", "))
	}
	if timeout <= 0 {
		timeout = DefaultMicroOracleTimeout
	}
	shape := append([]int(nil), op.DefaultShape...)
	var inputs [][]float32
	if op.DefaultInputs != nil {
		inputs = op.DefaultInputs(shape)
	}
	return RunMicroOracle(MicroOracleConfig{
		OpName:     op.Name,
		Shape:      shape,
		Inputs:     inputs,
		Tolerances: op.Tolerances,
		Timeout:    timeout,
	}, op.GoldenRef, op.Candidate), nil
}

func RunMicroOracleSuite(timeout time.Duration) MicroOracleSuiteReport {
	start := time.Now()
	if timeout <= 0 {
		timeout = DefaultMicroOracleTimeout
	}
	reports := make([]MicroOracleReport, 0, len(microOracleOps))
	passedCount := 0
	failedCount := 0
	for _, op := range microOracleOps {
		rep, _ := RunMicroOracleOp(op.Name, timeout)
		if rep.Passed {
			passedCount++
		} else {
			failedCount++
		}
		reports = append(reports, rep)
	}
	elapsed := time.Since(start)
	passed := failedCount == 0 && elapsed <= timeout
	return MicroOracleSuiteReport{
		Passed:    passed,
		OpsTotal:  len(microOracleOps),
		OpsPassed: passedCount,
		OpsFailed: failedCount,
		Elapsed:   elapsed,
		Reports:   reports,
	}
}

func EncodeBytesAsF32(data []byte) []float32 {
	out := make([]float32, len(data))
	for i, b := range data {
		out[i] = float32(b)
	}
	return out
}

func DecodeF32AsBytes(vals []float32) ([]byte, error) {
	out := make([]byte, len(vals))
	for i, v := range vals {
		if math.IsNaN(float64(v)) || v < 0 || v > 255 || float32(byte(v)) != v {
			return nil, fmt.Errorf("invalid byte value %v at index %d", v, i)
		}
		out[i] = byte(v)
	}
	return out, nil
}

func deterministicOffsetInputs(shape []int, offset int) []float32 {
	n := 1
	for _, d := range shape {
		n *= d
	}
	out := make([]float32, n)
	for i := range out {
		idx := i + offset
		sign := float32(1.0)
		if idx%2 == 1 {
			sign = -1.0
		}
		out[i] = sign * float32(((idx % 13) + 1)) * 0.25
	}
	return out
}

func deterministicRMSNormInputs(shape []int) [][]float32 {
	x := DeterministicMicroInputs(shape)
	dim := shape[len(shape)-1]
	w := make([]float32, dim)
	for j := range w {
		w[j] = 0.75 + float32(j%11)*0.05
	}
	return [][]float32{x, w}
}

func deterministicPairInputs(shape []int) [][]float32 {
	return [][]float32{
		DeterministicMicroInputs(shape),
		deterministicOffsetInputs(shape, 5),
	}
}

func deterministicRoPEInputs(shape []int) [][]float32 {
	return [][]float32{
		DeterministicMicroInputs(shape),
		{7, 1000000},
	}
}

func DeterministicGQAAttentionInputs(nHeads, nKV, kvLen, headDim int) [][]float32 {
	q := DeterministicMicroInputs([]int{nHeads, headDim})
	k := deterministicOffsetInputs([]int{kvLen, nKV, headDim}, 3)
	v := deterministicOffsetInputs([]int{kvLen, nKV, headDim}, 9)
	return [][]float32{q, k, v, {float32(nKV), float32(kvLen)}}
}

func deterministicGQAAttentionDefaultInputs(shape []int) [][]float32 {
	return DeterministicGQAAttentionInputs(shape[0], 2, 6, shape[1])
}

func DeterministicQ8_0MatVecInputs(out, in int) [][]float32 {
	const blkLen = 32
	const blkBytes = 34
	nblk := in / blkLen
	raw := make([]byte, out*nblk*blkBytes)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			off := (o*nblk + b) * blkBytes
			scale := float32(0.03 + float64((o+b)%5)*0.015)
			binary.LittleEndian.PutUint16(raw[off:off+2], goldenF32ToF16(scale))
			for i := 0; i < blkLen; i++ {
				q := int8(((o*7 + b*11 + i*3) % 45) + 8)
				if (o+i)%4 == 0 {
					q = -q / 2
				}
				raw[off+2+i] = byte(q)
			}
		}
	}
	x := make([]float32, in)
	for i := range x {
		v := float32(((i%15)+1))*0.2 + 0.1
		if i%5 == 0 {
			v = -v * 0.5
		}
		x[i] = v
	}
	return [][]float32{x, EncodeBytesAsF32(raw), {float32(out), float32(in)}}
}

func deterministicQ8_0DefaultInputs(shape []int) [][]float32 {
	return DeterministicQ8_0MatVecInputs(shape[0], 128)
}

func DeterministicQ4_KMatVecInputs(out, in int) [][]float32 {
	const superLen = 256
	const superBytes = 144
	nblk := in / superLen
	raw := make([]byte, out*nblk*superBytes)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*superBytes : (o*nblk+b+1)*superBytes]
			d := float32(0.04 + float64((o+b)%4)*0.015)
			dmin := float32(0.01 + float64((o*2+b)%3)*0.005)
			binary.LittleEndian.PutUint16(blk[0:2], goldenF32ToF16(d))
			binary.LittleEndian.PutUint16(blk[2:4], goldenF32ToF16(dmin))
			for i := 0; i < 12; i++ {
				blk[4+i] = byte(((o*13 + b*7 + i*19) % 55) + 5)
			}
			for i := 16; i < superBytes; i++ {
				lo := byte((o*3 + b + i) & 0x0f)
				hi := byte((o*5 + b*2 + i*3) & 0x0f)
				blk[i] = lo | (hi << 4)
			}
		}
	}
	x := DeterministicMicroInputs([]int{in})
	return [][]float32{x, EncodeBytesAsF32(raw), {float32(out), float32(in)}}
}

func deterministicQ4_KDefaultInputs(shape []int) [][]float32 {
	return DeterministicQ4_KMatVecInputs(shape[0], 256)
}

func goldenF32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func goldenF16ToF64(h uint16) float64 {
	sign := uint32(h&0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if frac == 0 {
			return float64(math.Float32frombits(sign))
		}
		exp = -14
		for frac&0x0400 == 0 {
			frac <<= 1
			exp--
		}
		frac &= 0x03ff
		return float64(math.Float32frombits(sign | uint32(exp+127)<<23 | frac<<13))
	case 0x1f:
		return float64(math.Float32frombits(sign | 0x7f800000 | frac<<13))
	default:
		return float64(math.Float32frombits(sign | uint32(exp-15+127)<<23 | frac<<13))
	}
}

func goldenScaleMinK4(j int, sc []byte) (uint8, uint8) {
	if j < 4 {
		return sc[j] & 63, sc[j+4] & 63
	}
	return (sc[j+4] & 0x0f) | ((sc[j-4] >> 6) << 4), (sc[j+4] >> 4) | ((sc[j] >> 6) << 4)
}

func goldenIdentityF32(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("identity_f32: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(float64(v))
	}
	return out, nil
}

func candidateIdentityF32(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("identity_f32: missing input")
	}
	be := compute.Default()
	t := be.Upload(compute.NewF32(be, shape, inputs[0]), compute.F32)
	defer be.Free(t)
	return append([]float32(nil), be.Read(t)...), nil
}

func goldenSiLUF32(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("silu_f32: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		f := float64(v)
		out[i] = float32(f / (1.0 + math.Exp(-f)))
	}
	return out, nil
}

func candidateSiLUF32(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("silu_f32: missing input")
	}
	x := inputs[0]
	ones := make([]float32, len(x))
	for i := range ones {
		ones[i] = 1
	}
	be := compute.Default()
	out := be.SwiGLU(compute.NewF32(be, shape, x), compute.NewF32(be, shape, ones))
	defer be.Free(out)
	return append([]float32(nil), be.Read(out)...), nil
}

func goldenReLUF32(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("relu_f32: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		if float64(v) > 0 {
			out[i] = float32(float64(v))
		}
	}
	return out, nil
}

func candidateReLUF32(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("relu_f32: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		if v > 0 {
			out[i] = v
		}
	}
	return out, nil
}

func goldenGELUF32(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("gelu_f32: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		f := float64(v)
		out[i] = float32(0.5 * f * (1.0 + math.Erf(f*math.Sqrt(0.5))))
	}
	return out, nil
}

func candidateGELUF32(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("gelu_f32: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	invSqrt2 := 1.0 / math.Sqrt2
	for i, v := range x {
		f := float64(v)
		out[i] = float32(0.5) * v * float32(1.0+math.Erf(f*invSqrt2))
	}
	return out, nil
}

func goldenGELUBF16LUT(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("gelu_bf16_lut: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		inBits := Float32ToBF16Bits(v)
		y, _ := evalGELUErf(float64(BF16BitsToFloat32(inBits)))
		out[i] = BF16BitsToFloat32(Float32ToBF16Bits(float32(y)))
	}
	return out, nil
}

func candidateGELUBF16LUT(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("gelu_bf16_lut: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = BF16BitsToFloat32(LookupBF16GELUErf(Float32ToBF16Bits(v)))
	}
	return out, nil
}

func goldenGELUTanhBF16LUT(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("gelu_tanh_bf16_lut: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		inBits := Float32ToBF16Bits(v)
		y, _ := evalGELUTanh(float64(BF16BitsToFloat32(inBits)))
		out[i] = BF16BitsToFloat32(Float32ToBF16Bits(float32(y)))
	}
	return out, nil
}

func candidateGELUTanhBF16LUT(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("gelu_tanh_bf16_lut: missing input")
	}
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = BF16BitsToFloat32(LookupBF16GELUTanh(Float32ToBF16Bits(v)))
	}
	return out, nil
}

func goldenSoftmaxF32(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("softmax_f32: missing input")
	}
	x := inputs[0]
	rowLen := shape[len(shape)-1]
	if rowLen <= 0 || len(x)%rowLen != 0 {
		return nil, fmt.Errorf("softmax_f32: invalid row length %d for %d elements", rowLen, len(x))
	}
	out := make([]float32, len(x))
	for base := 0; base < len(x); base += rowLen {
		maxVal := float64(x[base])
		for j := 1; j < rowLen; j++ {
			if v := float64(x[base+j]); v > maxVal {
				maxVal = v
			}
		}
		var sum float64
		exps := make([]float64, rowLen)
		for j := 0; j < rowLen; j++ {
			e := math.Exp(float64(x[base+j]) - maxVal)
			exps[j] = e
			sum += e
		}
		for j := 0; j < rowLen; j++ {
			out[base+j] = float32(exps[j] / sum)
		}
	}
	return out, nil
}

func candidateSoftmaxF32(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("softmax_f32: missing input")
	}
	x := inputs[0]
	rowLen := shape[len(shape)-1]
	if rowLen <= 0 || len(x)%rowLen != 0 {
		return nil, fmt.Errorf("softmax_f32: invalid row length %d for %d elements", rowLen, len(x))
	}
	out := make([]float32, len(x))
	for base := 0; base < len(x); base += rowLen {
		maxVal := x[base]
		for j := 1; j < rowLen; j++ {
			if x[base+j] > maxVal {
				maxVal = x[base+j]
			}
		}
		var sum float32
		for j := 0; j < rowLen; j++ {
			e := float32(math.Exp(float64(x[base+j] - maxVal)))
			out[base+j] = e
			sum += e
		}
		inv := float32(1.0) / sum
		for j := 0; j < rowLen; j++ {
			out[base+j] *= inv
		}
	}
	return out, nil
}

func rmsNormWeight(rowLen int, inputs [][]float32) ([]float32, error) {
	if len(inputs) >= 2 && len(inputs[1]) > 0 {
		if len(inputs[1]) != rowLen {
			return nil, fmt.Errorf("rmsnorm: weight len %d != row len %d", len(inputs[1]), rowLen)
		}
		return inputs[1], nil
	}
	w := make([]float32, rowLen)
	for i := range w {
		w[i] = 1
	}
	return w, nil
}

func goldenRMSNorm(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("rmsnorm: missing input")
	}
	x := inputs[0]
	rowLen := shape[len(shape)-1]
	if rowLen <= 0 || len(x)%rowLen != 0 {
		return nil, fmt.Errorf("rmsnorm: invalid row length %d for %d elements", rowLen, len(x))
	}
	w, err := rmsNormWeight(rowLen, inputs)
	if err != nil {
		return nil, err
	}
	const eps = 1e-5
	out := make([]float32, len(x))
	for base := 0; base < len(x); base += rowLen {
		var sumSq float64
		for j := 0; j < rowLen; j++ {
			v := float64(x[base+j])
			sumSq += v * v
		}
		invRMS := 1.0 / math.Sqrt(sumSq/float64(rowLen)+eps)
		for j := 0; j < rowLen; j++ {
			out[base+j] = float32(float64(x[base+j]) * invRMS * float64(w[j]))
		}
	}
	return out, nil
}

func candidateRMSNorm(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("rmsnorm: missing input")
	}
	x := inputs[0]
	rowLen := shape[len(shape)-1]
	if rowLen <= 0 || len(x)%rowLen != 0 {
		return nil, fmt.Errorf("rmsnorm: invalid row length %d for %d elements", rowLen, len(x))
	}
	w, err := rmsNormWeight(rowLen, inputs)
	if err != nil {
		return nil, err
	}
	be := compute.Default()
	out := be.RMSNorm(compute.NewF32(be, shape, x), compute.NewF32(be, []int{rowLen}, w), 1e-5)
	defer be.Free(out)
	return append([]float32(nil), be.Read(out)...), nil
}

func goldenSwiGLU(_ []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) < 2 {
		return nil, fmt.Errorf("swiglu: expected gate and up inputs, got %d", len(inputs))
	}
	gate, up := inputs[0], inputs[1]
	if len(gate) != len(up) {
		return nil, fmt.Errorf("swiglu: gate len %d != up len %d", len(gate), len(up))
	}
	out := make([]float32, len(gate))
	for i := range gate {
		g := float64(gate[i])
		u := float64(up[i])
		sig := 1.0 / (1.0 + math.Exp(-g))
		out[i] = float32((g * sig) * u)
	}
	return out, nil
}

func candidateSwiGLU(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) < 2 {
		return nil, fmt.Errorf("swiglu: expected gate and up inputs, got %d", len(inputs))
	}
	gate, up := inputs[0], inputs[1]
	if len(gate) != len(up) {
		return nil, fmt.Errorf("swiglu: gate len %d != up len %d", len(gate), len(up))
	}
	be := compute.Default()
	out := be.SwiGLU(compute.NewF32(be, shape, gate), compute.NewF32(be, shape, up))
	defer be.Free(out)
	return append([]float32(nil), be.Read(out)...), nil
}

func parseRoPEParams(shape []int, inputs [][]float32) (nHeads, headDim, pos int, theta float64, err error) {
	if len(shape) != 2 {
		return 0, 0, 0, 0, fmt.Errorf("rope: expected 2D [nHeads, headDim] shape, got %v", shape)
	}
	nHeads, headDim = shape[0], shape[1]
	if nHeads <= 0 || headDim <= 0 || headDim%2 != 0 {
		return 0, 0, 0, 0, fmt.Errorf("rope: invalid geometry nHeads=%d headDim=%d", nHeads, headDim)
	}
	pos = 7
	theta = 1000000.0
	if len(inputs) >= 2 && len(inputs[1]) >= 2 {
		pos = int(inputs[1][0])
		theta = float64(inputs[1][1])
	}
	if len(inputs[0]) != nHeads*headDim {
		return 0, 0, 0, 0, fmt.Errorf("rope: input len %d != %d", len(inputs[0]), nHeads*headDim)
	}
	return nHeads, headDim, pos, theta, nil
}

func goldenRoPE(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("rope: missing input")
	}
	nHeads, headDim, pos, theta, err := parseRoPEParams(shape, inputs)
	if err != nil {
		return nil, err
	}
	x := inputs[0]
	out := make([]float32, len(x))
	half := headDim / 2
	for j := 0; j < half; j++ {
		invFreq := math.Pow(theta, -float64(2*j)/float64(headDim))
		angle := float64(pos) * invFreq
		c, s := math.Cos(angle), math.Sin(angle)
		for h := 0; h < nHeads; h++ {
			base := h * headDim
			a := float64(x[base+j])
			b := float64(x[base+j+half])
			out[base+j] = float32(a*c - b*s)
			out[base+j+half] = float32(b*c + a*s)
		}
	}
	return out, nil
}

func candidateRoPE(shape []int, inputs ...[]float32) ([]float32, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("rope: missing input")
	}
	nHeads, headDim, pos, theta, err := parseRoPEParams(shape, inputs)
	if err != nil {
		return nil, err
	}
	be := compute.Default()
	out := be.RoPE(compute.NewF32(be, shape, inputs[0]), pos, nHeads, headDim, theta)
	defer be.Free(out)
	return append([]float32(nil), be.Read(out)...), nil
}

func parseGQAParams(shape []int, inputs [][]float32) (nHeads, nKV, kvLen, headDim int, err error) {
	if len(shape) != 2 {
		return 0, 0, 0, 0, fmt.Errorf("gqa_attention: expected 2D [nHeads, headDim] shape, got %v", shape)
	}
	if len(inputs) < 4 || len(inputs[3]) < 2 {
		return 0, 0, 0, 0, fmt.Errorf("gqa_attention: expected [q, kCache, vCache, meta] inputs")
	}
	nHeads, headDim = shape[0], shape[1]
	nKV = int(inputs[3][0])
	kvLen = int(inputs[3][1])
	if nKV <= 0 || kvLen <= 0 || nHeads%nKV != 0 || headDim <= 0 {
		return 0, 0, 0, 0, fmt.Errorf("gqa_attention: invalid geometry nHeads=%d nKV=%d kvLen=%d headDim=%d", nHeads, nKV, kvLen, headDim)
	}
	if len(inputs[0]) != nHeads*headDim {
		return 0, 0, 0, 0, fmt.Errorf("gqa_attention: q len %d != %d", len(inputs[0]), nHeads*headDim)
	}
	wantKV := kvLen * nKV * headDim
	if len(inputs[1]) != wantKV || len(inputs[2]) != wantKV {
		return 0, 0, 0, 0, fmt.Errorf("gqa_attention: kv len (%d, %d) != %d", len(inputs[1]), len(inputs[2]), wantKV)
	}
	return nHeads, nKV, kvLen, headDim, nil
}

func goldenGQAAttention(shape []int, inputs ...[]float32) ([]float32, error) {
	nHeads, nKV, kvLen, hd, err := parseGQAParams(shape, inputs)
	if err != nil {
		return nil, err
	}
	q, kCache, vCache := inputs[0], inputs[1], inputs[2]
	grp := nHeads / nKV
	kvWidth := nKV * hd
	scale := 1.0 / math.Sqrt(float64(hd))
	out := make([]float32, nHeads*hd)
	scores := make([]float64, kvLen)
	for h := 0; h < nHeads; h++ {
		kvh := h / grp
		qh := q[h*hd : (h+1)*hd]
		maxScore := math.Inf(-1)
		for p := 0; p < kvLen; p++ {
			kh := kCache[p*kvWidth+kvh*hd : p*kvWidth+(kvh+1)*hd]
			var dot float64
			for d := 0; d < hd; d++ {
				dot += float64(qh[d]) * float64(kh[d])
			}
			s := dot * scale
			scores[p] = s
			if s > maxScore {
				maxScore = s
			}
		}
		var sumExp float64
		for p := 0; p < kvLen; p++ {
			w := math.Exp(scores[p] - maxScore)
			scores[p] = w
			sumExp += w
		}
		for d := 0; d < hd; d++ {
			var acc float64
			for p := 0; p < kvLen; p++ {
				vh := vCache[p*kvWidth+kvh*hd : p*kvWidth+(kvh+1)*hd]
				acc += (scores[p] / sumExp) * float64(vh[d])
			}
			out[h*hd+d] = float32(acc)
		}
	}
	return out, nil
}

func candidateGQAAttention(shape []int, inputs ...[]float32) ([]float32, error) {
	nHeads, nKV, kvLen, hd, err := parseGQAParams(shape, inputs)
	if err != nil {
		return nil, err
	}
	q, kCache, vCache := inputs[0], inputs[1], inputs[2]
	be := compute.Default()
	kv := be.NewKV(compute.KVConfig{
		NumLayers:  1,
		NumKVHeads: nKV,
		HeadDim:    hd,
		RopeTheta:  1000000.0,
	})
	defer kv.Free()
	kvWidth := nKV * hd
	for p := 0; p < kvLen; p++ {
		kRow := compute.NewF32(be, []int{kvWidth}, kCache[p*kvWidth:(p+1)*kvWidth])
		vRow := compute.NewF32(be, []int{kvWidth}, vCache[p*kvWidth:(p+1)*kvWidth])
		kv.AppendKV(0, kRow, kRow, vRow, p)
	}
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	qT := compute.NewF32(be, []int{nHeads * hd}, q)
	out := be.Attention(qT, kv, 0, true, nHeads/nKV, scale)
	defer be.Free(out)
	return append([]float32(nil), be.Read(out)...), nil
}

func parseMatVecInputs(op string, shape []int, inputs [][]float32, blockLen, blockBytes int) (x []float32, raw []byte, outDim, inDim int, err error) {
	if len(shape) != 1 || shape[0] <= 0 {
		return nil, nil, 0, 0, fmt.Errorf("%s: expected 1D [out] shape, got %v", op, shape)
	}
	if len(inputs) < 3 || len(inputs[2]) < 2 {
		return nil, nil, 0, 0, fmt.Errorf("%s: expected [x, rawBytesAsF32, meta] inputs", op)
	}
	outDim = int(inputs[2][0])
	inDim = int(inputs[2][1])
	if outDim != shape[0] || inDim <= 0 || inDim%blockLen != 0 {
		return nil, nil, 0, 0, fmt.Errorf("%s: invalid dims out=%d in=%d shape=%v", op, outDim, inDim, shape)
	}
	if len(inputs[0]) != inDim {
		return nil, nil, 0, 0, fmt.Errorf("%s: x len %d != %d", op, len(inputs[0]), inDim)
	}
	raw, err = DecodeF32AsBytes(inputs[1])
	if err != nil {
		return nil, nil, 0, 0, fmt.Errorf("%s: %w", op, err)
	}
	wantBytes := outDim * (inDim / blockLen) * blockBytes
	if len(raw) != wantBytes {
		return nil, nil, 0, 0, fmt.Errorf("%s: raw byte len %d != %d", op, len(raw), wantBytes)
	}
	return inputs[0], raw, outDim, inDim, nil
}

func goldenQ8_0MatVec(shape []int, inputs ...[]float32) ([]float32, error) {
	const blkLen = 32
	const blkBytes = 34
	x, raw, outDim, inDim, err := parseMatVecInputs("q8_0_matvec", shape, inputs, blkLen, blkBytes)
	if err != nil {
		return nil, err
	}
	nblk := inDim / blkLen
	rowBytes := nblk * blkBytes
	out := make([]float32, outDim)
	for o := 0; o < outDim; o++ {
		var acc float64
		row := raw[o*rowBytes : (o+1)*rowBytes]
		for b := 0; b < nblk; b++ {
			blk := row[b*blkBytes : (b+1)*blkBytes]
			d := goldenF16ToF64(binary.LittleEndian.Uint16(blk[0:2]))
			xs := x[b*blkLen : (b+1)*blkLen]
			var blockDot float64
			for i := 0; i < blkLen; i++ {
				blockDot += float64(int8(blk[2+i])) * float64(xs[i])
			}
			acc += d * blockDot
		}
		out[o] = float32(acc)
	}
	return out, nil
}

func candidateQ8_0MatVec(shape []int, inputs ...[]float32) ([]float32, error) {
	const blkLen = 32
	const blkBytes = 34
	x, raw, outDim, inDim, err := parseMatVecInputs("q8_0_matvec", shape, inputs, blkLen, blkBytes)
	if err != nil {
		return nil, err
	}
	nblk := inDim / blkLen
	codes := make([]int8, outDim*inDim)
	scales := make([]float32, outDim*nblk)
	for o := 0; o < outDim; o++ {
		for b := 0; b < nblk; b++ {
			off := (o*nblk + b) * blkBytes
			scales[o*nblk+b] = math.Float32frombits(kquantbits.F16BitsToF32Bits(binary.LittleEndian.Uint16(raw[off : off+2])))
			for i := 0; i < blkLen; i++ {
				codes[o*inDim+b*blkLen+i] = int8(raw[off+2+i])
			}
		}
	}
	be := compute.Default()
	w := compute.NewQ8(be, []int{outDim, inDim}, codes, scales, blkLen)
	xT := compute.NewF32(be, []int{inDim}, x)
	y := be.MatMul(w, xT)
	defer be.Free(y)
	return append([]float32(nil), be.Read(y)...), nil
}

func goldenQ4_KMatVec(shape []int, inputs ...[]float32) ([]float32, error) {
	const superLen = 256
	const superBytes = 144
	x, raw, outDim, inDim, err := parseMatVecInputs("q4_k_matvec", shape, inputs, superLen, superBytes)
	if err != nil {
		return nil, err
	}
	nblk := inDim / superLen
	rowBytes := nblk * superBytes
	out := make([]float32, outDim)
	for o := 0; o < outDim; o++ {
		var acc float64
		row := raw[o*rowBytes : (o+1)*rowBytes]
		for b := 0; b < nblk; b++ {
			blk := row[b*superBytes : (b+1)*superBytes]
			d := goldenF16ToF64(binary.LittleEndian.Uint16(blk[0:2]))
			dmin := goldenF16ToF64(binary.LittleEndian.Uint16(blk[2:4]))
			sc := blk[4:16]
			q := blk[16:superBytes]
			xs := x[b*superLen : (b+1)*superLen]
			qi, is := 0, 0
			for j := 0; j < superLen; j += 64 {
				s1, m1 := goldenScaleMinK4(is, sc)
				d1, min1 := d*float64(s1), dmin*float64(m1)
				s2, m2 := goldenScaleMinK4(is+1, sc)
				d2, min2 := d*float64(s2), dmin*float64(m2)
				for l := 0; l < 32; l++ {
					w := d1*float64(q[qi+l]&0x0f) - min1
					acc += w * float64(xs[j+l])
				}
				for l := 0; l < 32; l++ {
					w := d2*float64(q[qi+l]>>4) - min2
					acc += w * float64(xs[j+32+l])
				}
				qi += 32
				is += 2
			}
		}
		out[o] = float32(acc)
	}
	return out, nil
}

func candidateQ4_KMatVec(shape []int, inputs ...[]float32) ([]float32, error) {
	const superLen = 256
	const superBytes = 144
	x, raw, outDim, inDim, err := parseMatVecInputs("q4_k_matvec", shape, inputs, superLen, superBytes)
	if err != nil {
		return nil, err
	}
	be := compute.Default()
	w := compute.NewQ4K(be, []int{outDim, inDim}, raw)
	xT := compute.NewF32(be, []int{inDim}, x)
	y := be.MatMul(w, xT)
	defer be.Free(y)
	return append([]float32(nil), be.Read(y)...), nil
}
