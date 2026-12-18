package cuda

import (
	"encoding/binary"
	"math"
)

const (
	BF16GELULUTEntries     = 65536
	BF16GELULUTBytes       = BF16GELULUTEntries * 2
	BF16GELUPackedLUTBytes = BF16GELULUTEntries * 8
)

type GELUVariant int

const (
	GELUVariantErf GELUVariant = iota
	GELUVariantTanh
)

func (v GELUVariant) String() string {
	switch v {
	case GELUVariantErf:
		return "gelu_erf"
	case GELUVariantTanh:
		return "gelu_tanh"
	default:
		return "unknown"
	}
}

type BF16GELULUT struct {
	Variant GELUVariant
	Forward []uint16
	Packed  []int64
}

func Float32ToBF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	if bits&0x7F800000 == 0x7F800000 && bits&0x007FFFFF != 0 {
		return uint16(bits>>16) | 0x0040
	}
	roundingBias := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + roundingBias) >> 16)
}

func BF16BitsToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func geluAndDeriv(x float64, variant GELUVariant) (y, dy float64) {
	if math.IsNaN(x) {
		return math.NaN(), math.NaN()
	}
	if math.IsInf(x, 1) {
		return math.Inf(1), 1.0
	}
	if math.IsInf(x, -1) {
		return 0.0, 0.0
	}
	switch variant {
	case GELUVariantTanh:
		const sqrt2OverPi = 0.7978845608028654
		const coeff = 0.044715
		x2 := x * x
		u := sqrt2OverPi * (x + coeff*x*x2)
		t := math.Tanh(u)
		cdf := 0.5 * (1.0 + t)
		y = x * cdf
		sech2 := 1.0 - t*t
		if sech2 == 0 {
			return y, cdf
		}
		du := sqrt2OverPi * (1.0 + 3.0*coeff*x2)
		dy = cdf + 0.5*x*sech2*du
		return y, dy
	default:
		const invSqrt2Pi = 0.3989422804014327
		cdf := 0.5 * (1.0 + math.Erf(x/math.Sqrt2))
		y = x * cdf
		pdf := math.Exp(-0.5*x*x) * invSqrt2Pi
		dy = cdf + x*pdf
		return y, dy
	}
}

func PackBF16GELUEntry(bf16Y uint16, dy float32) int64 {
	return int64(uint64(bf16Y) | (uint64(math.Float32bits(dy)) << 32))
}

func UnpackBF16GELUEntry(packed int64) (bf16Y uint16, dy float32) {
	u := uint64(packed)
	return uint16(u & 0xFFFF), math.Float32frombits(uint32(u >> 32))
}

func BuildBF16GELULUT(variant GELUVariant) *BF16GELULUT {
	fwd := make([]uint16, BF16GELULUTEntries)
	packed := make([]int64, BF16GELULUTEntries)
	for i := 0; i < BF16GELULUTEntries; i++ {
		x := float64(BF16BitsToFloat32(uint16(i)))
		y64, dy64 := geluAndDeriv(x, variant)
		bf16Y := Float32ToBF16Bits(float32(y64))
		dy32 := float32(dy64)
		fwd[i] = bf16Y
		packed[i] = PackBF16GELUEntry(bf16Y, dy32)
	}
	return &BF16GELULUT{
		Variant: variant,
		Forward: fwd,
		Packed:  packed,
	}
}

func (l *BF16GELULUT) ForwardBytes() []byte {
	buf := make([]byte, BF16GELULUTBytes)
	for i, v := range l.Forward {
		binary.LittleEndian.PutUint16(buf[i*2:], v)
	}
	return buf
}

func (l *BF16GELULUT) PackedBytes() []byte {
	buf := make([]byte, BF16GELUPackedLUTBytes)
	for i, v := range l.Packed {
		binary.LittleEndian.PutUint64(buf[i*8:], uint64(v))
	}
	return buf
}

func (l *BF16GELULUT) EvalBF16(xBits uint16) uint16 {
	return l.Forward[xBits]
}

func (l *BF16GELULUT) EvalPacked(xBits uint16) (uint16, float32) {
	return UnpackBF16GELUEntry(l.Packed[xBits])
}

func (l *BF16GELULUT) EvalGatedBF16(gateBits, upBits uint16) uint16 {
	g := BF16BitsToFloat32(l.Forward[gateBits])
	u := BF16BitsToFloat32(upBits)
	return Float32ToBF16Bits(g * u)
}

type HALBackend string

const (
	HALCUDA   HALBackend = "cuda"
	HALMetal  HALBackend = "metal"
	HALVulkan HALBackend = "vulkan"
	HALROCm   HALBackend = "rocm"
)

type BF16GELULUTHALStatus struct {
	Backend        HALBackend
	NativeEpilogue bool
	SharedLUTTable bool
	KernelArtifact string
	ParityNote     string
}

func BF16GELULUTCrossHALParity() []BF16GELULUTHALStatus {
	return []BF16GELULUTHALStatus{
		{
			Backend:        HALCUDA,
			NativeEpilogue: true,
			SharedLUTTable: true,
			KernelArtifact: "internal/compute/cuda/gelu_bf16_lut.cuh",
			ParityNote:     "SM80+ 128 KiB uint16 forward LUT and 512 KiB int64 packed (BF16 GELU, FP32 dGELU) epilogue",
		},
		{
			Backend:        HALMetal,
			NativeEpilogue: true,
			SharedLUTTable: true,
			KernelArtifact: "internal/metalgemm/gelu_bf16_lut.go;internal/metalgemm/q4k.m",
			ParityNote:     "128 KiB uint16 BF16 GELU LUT fused into Q4_K / Q6_K-down MLP epilogue",
		},
		{
			Backend:        HALVulkan,
			NativeEpilogue: false,
			SharedLUTTable: true,
			KernelArtifact: "internal/compute/cuda/gelu_bf16_lut.go",
			ParityNote:     "Uses identical 128 KiB little-endian uint16 LUT buffer contract; SPIR-V epilogue wiring tracked separately",
		},
		{
			Backend:        HALROCm,
			NativeEpilogue: false,
			SharedLUTTable: true,
			KernelArtifact: "internal/compute/cuda/gelu_bf16_lut.go",
			ParityNote:     "Uses identical 128 KiB little-endian uint16 LUT buffer contract; HIP epilogue wiring tracked separately",
		},
	}
}
