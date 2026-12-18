package compute

import (
	"errors"
	"fmt"
	"math"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
)

type TIRRowDtype string

const (
	TIRRowDtypeBF16 TIRRowDtype = "bf16"
	TIRRowDtypeFP16 TIRRowDtype = "fp16"
)

var (
	ErrTIRRowABIMismatch     = errors.New("compute: TIR 3-ptr Row launcher rejected non-3-ptr or FakSlotArgPack ABI")
	ErrTIRRowDtypeNotAllowed = errors.New("compute: TIR 3-ptr Row launcher only supports bf16/fp16 (separate from fp32 fcuda_hotreload_try_rmsnorm)")
	ErrTIRRowShapeInvalid    = errors.New("compute: invalid TIR row tensor shape")
)

type TIRRowKernelBinding struct {
	Entry     string
	Dtype     TIRRowDtype
	Cubin     []byte
	Audit     cubinelf.Cubin7VectorReport
	MaxRegs   int
	MaxShared int
}

type TIRRowExecutor func(binding TIRRowKernelBinding, gamma, x []uint16, rows, hidden int, eps float32) ([]uint16, error)

func BindTIRRowKernel3Ptr(cubin []byte, entry string, dtype TIRRowDtype, maxRegs, maxShared int) (TIRRowKernelBinding, error) {
	if dtype != TIRRowDtypeBF16 && dtype != TIRRowDtypeFP16 {
		return TIRRowKernelBinding{}, fmt.Errorf("%w: got %q", ErrTIRRowDtypeNotAllowed, dtype)
	}
	rep, err := cubinelf.AuditCubin7Vector(cubin, cubinelf.CubinAuditSpec{
		Entry:          entry,
		ABI:            cubinelf.ABIProfileRow3Ptr,
		MaxRegs:        uint32(max(0, maxRegs)),
		MaxSharedBytes: uint64(max(0, maxShared)),
	})
	if err != nil {
		if errors.Is(err, cubinelf.ErrAuditABICrossBind) || errors.Is(err, cubinelf.ErrSlotABIParamMismatch) {
			return TIRRowKernelBinding{}, fmt.Errorf("%w: %v", ErrTIRRowABIMismatch, err)
		}
		return TIRRowKernelBinding{}, err
	}
	return TIRRowKernelBinding{
		Entry:     rep.Entry,
		Dtype:     dtype,
		Cubin:     append([]byte(nil), cubin...),
		Audit:     rep,
		MaxRegs:   maxRegs,
		MaxShared: maxShared,
	}, nil
}

func ValidateSlot8ArgCubin(cubin []byte, entry string, maxRegs, maxShared int) (cubinelf.Cubin7VectorReport, error) {
	return cubinelf.AuditCubin7Vector(cubin, cubinelf.CubinAuditSpec{
		Entry:          entry,
		ABI:            cubinelf.ABIProfileSlot8,
		MaxRegs:        uint32(max(0, maxRegs)),
		MaxSharedBytes: uint64(max(0, maxShared)),
	})
}

func Float32ToBF16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	if (u & 0x7fffffff) > 0x7f800000 {
		return uint16(u>>16) | 0x0040
	}
	rounding := uint32(0x7fff) + ((u >> 16) & 1)
	return uint16((u + rounding) >> 16)
}

func BF16BitsToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func Float32ToFP16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	sign := uint16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff)
	frac := u & 0x7fffff
	if exp == 0xff {
		if frac != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	exp = exp - 127 + 15
	if exp >= 31 {
		return sign | 0x7c00
	}
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		frac |= 0x800000
		shift := uint(14 - exp)
		return sign | uint16(frac>>shift)
	}
	return sign | uint16(exp<<10) | uint16(frac>>13)
}

func FP16BitsToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1f)
	frac := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		exp = 127 - 14
		for (frac & 0x0400) == 0 {
			frac <<= 1
			exp--
		}
		frac &= 0x03ff
		return math.Float32frombits(sign | (exp << 23) | (frac << 13))
	case 31:
		if frac == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | (frac << 13))
	default:
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
	}
}

func EvalTIRRowRMSNormCPU(dtype TIRRowDtype, gamma, x []uint16, rows, hidden int, eps float32) ([]uint16, error) {
	if dtype != TIRRowDtypeBF16 && dtype != TIRRowDtypeFP16 {
		return nil, fmt.Errorf("%w: got %q", ErrTIRRowDtypeNotAllowed, dtype)
	}
	if rows <= 0 || hidden <= 0 || len(gamma) != hidden || len(x) != rows*hidden {
		return nil, ErrTIRRowShapeInvalid
	}
	decode := BF16BitsToFloat32
	encode := Float32ToBF16Bits
	if dtype == TIRRowDtypeFP16 {
		decode = FP16BitsToFloat32
		encode = Float32ToFP16Bits
	}

	y := make([]uint16, rows*hidden)
	for r := 0; r < rows; r++ {
		base := r * hidden
		var sumSq float64
		for c := 0; c < hidden; c++ {
			v := float64(decode(x[base+c]))
			sumSq += v * v
		}
		invRMS := 1.0 / math.Sqrt(sumSq/float64(hidden)+float64(eps))
		for c := 0; c < hidden; c++ {
			v := float64(decode(x[base+c])) * invRMS * float64(decode(gamma[c]))
			y[base+c] = encode(float32(v))
		}
	}
	return y, nil
}

type TIRRowParityReport struct {
	Dtype          TIRRowDtype `json:"dtype"`
	Rows           int         `json:"rows"`
	Hidden         int         `json:"hidden"`
	RelL2          float64     `json:"rel_l2"`
	NonFiniteCount int         `json:"non_finite_count"`
	Passed         bool        `json:"passed"`
}

func RunTIRRowParityHarness(binding TIRRowKernelBinding, execFn TIRRowExecutor, gamma, x []uint16, rows, hidden int, eps float32, tol float64) (TIRRowParityReport, error) {
	if tol <= 0 {
		tol = DefaultTierC1MaxRelL2
	}
	refBits, err := EvalTIRRowRMSNormCPU(binding.Dtype, gamma, x, rows, hidden, eps)
	if err != nil {
		return TIRRowParityReport{}, err
	}
	candBits, err := execFn(binding, append([]uint16(nil), gamma...), append([]uint16(nil), x...), rows, hidden, eps)
	if err != nil {
		return TIRRowParityReport{}, err
	}
	if len(candBits) != len(refBits) {
		return TIRRowParityReport{}, ErrTIRRowShapeInvalid
	}

	decode := BF16BitsToFloat32
	if binding.Dtype == TIRRowDtypeFP16 {
		decode = FP16BitsToFloat32
	}
	refF32 := make([]float32, len(refBits))
	candF32 := make([]float32, len(candBits))
	for i := range refBits {
		refF32[i] = decode(refBits[i])
		candF32[i] = decode(candBits[i])
	}

	nf := countNonFiniteFloat32(candF32)
	rel := relativeL2Error(refF32, candF32)
	rep := TIRRowParityReport{
		Dtype:          binding.Dtype,
		Rows:           rows,
		Hidden:         hidden,
		RelL2:          rel,
		NonFiniteCount: nf,
		Passed:         nf == 0 && rel <= tol,
	}
	if nf > 0 {
		return rep, ErrCanaryNonFinite
	}
	if rel > tol {
		return rep, fmt.Errorf("%w: rel_L2=%g > %g", ErrCanaryRelL2Exceeded, rel, tol)
	}
	return rep, nil
}
