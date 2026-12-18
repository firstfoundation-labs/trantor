package metalgemm

import (
	"encoding/binary"
	"math"
	"sync"
)

type FusedActivation int

const (
	ActivationSiLU FusedActivation = iota
	ActivationGeluErf
	ActivationGeluTanh
)

func (a FusedActivation) String() string {
	switch a {
	case ActivationSiLU:
		return "silu"
	case ActivationGeluErf:
		return "gelu_erf"
	case ActivationGeluTanh:
		return "gelu_tanh"
	default:
		return "unknown"
	}
}

func (a FusedActivation) Valid() bool {
	return a == ActivationSiLU || a == ActivationGeluErf || a == ActivationGeluTanh
}

func (a FusedActivation) UsesBF16GELULUT() bool {
	return a == ActivationGeluErf || a == ActivationGeluTanh
}

const (
	BF16GELULUTEntries = 65536
	BF16GELULUTBytes   = BF16GELULUTEntries * 2
)

const MetalBF16GELULUTKernelSource = `
inline ushort mg_f32_to_bf16_bits(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return ushort((bits >> 16) | 0x0040u);
    }
    uint bias = 0x7FFFu + ((bits >> 16) & 1u);
    return ushort((bits + bias) >> 16);
}

inline float mg_bf16_bits_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

kernel void q4k_gelu_lut_gated(device const float*  gate [[buffer(0)]],
                               device const float*  up   [[buffer(1)]],
                               device float*        out  [[buffer(2)]],
                               device const ushort* lut  [[buffer(3)]],
                               constant int&        n    [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= (uint)n) return;
    ushort idx = mg_f32_to_bf16_bits(gate[i]);
    float g = mg_bf16_bits_to_f32(lut[idx]);
    out[i] = g * up[i];
}
`

var (
	bf16GELULUTErfOnce  sync.Once
	bf16GELULUTErf      []uint16
	bf16GELULUTTanhOnce sync.Once
	bf16GELULUTTanh     []uint16
)

func float32ToBF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	if bits&0x7F800000 == 0x7F800000 && bits&0x007FFFFF != 0 {
		return uint16(bits>>16) | 0x0040
	}
	bias := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + bias) >> 16)
}

func bf16BitsToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func evalGELUReference(x float64, act FusedActivation) float64 {
	if math.IsNaN(x) {
		return math.NaN()
	}
	if math.IsInf(x, 1) {
		return math.Inf(1)
	}
	if math.IsInf(x, -1) {
		return 0.0
	}
	if act == ActivationGeluTanh {
		const c = 0.7978845608028654
		return 0.5 * x * (1.0 + math.Tanh(c*(x+0.044715*x*x*x)))
	}
	return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2))
}

func buildBF16GELULUTSlice(act FusedActivation) []uint16 {
	lut := make([]uint16, BF16GELULUTEntries)
	for i := 0; i < BF16GELULUTEntries; i++ {
		x := float64(bf16BitsToFloat32(uint16(i)))
		y := evalGELUReference(x, act)
		lut[i] = float32ToBF16Bits(float32(y))
	}
	return lut
}

func BuildBF16GELULUT(act FusedActivation) ([]uint16, bool) {
	switch act {
	case ActivationGeluErf:
		bf16GELULUTErfOnce.Do(func() { bf16GELULUTErf = buildBF16GELULUTSlice(ActivationGeluErf) })
		return bf16GELULUTErf, true
	case ActivationGeluTanh:
		bf16GELULUTTanhOnce.Do(func() { bf16GELULUTTanh = buildBF16GELULUTSlice(ActivationGeluTanh) })
		return bf16GELULUTTanh, true
	default:
		return nil, false
	}
}

func BF16GELULUTBytesFor(act FusedActivation) ([]byte, bool) {
	lut, ok := BuildBF16GELULUT(act)
	if !ok {
		return nil, false
	}
	buf := make([]byte, BF16GELULUTBytes)
	for i, v := range lut {
		binary.LittleEndian.PutUint16(buf[i*2:], v)
	}
	return buf, true
}

func EvalBF16GELULUT(act FusedActivation, x float32) (float32, bool) {
	lut, ok := BuildBF16GELULUT(act)
	if !ok {
		return 0, false
	}
	idx := float32ToBF16Bits(x)
	return bf16BitsToFloat32(lut[idx]), true
}

func EvalBF16GELULUTGated(act FusedActivation, gate, up float32) (float32, bool) {
	g, ok := EvalBF16GELULUT(act, gate)
	if !ok {
		return 0, false
	}
	return g * up, true
}
