package layoutcontract

import (
	"fmt"
	"math"
	"sync"
)

const (
	BF16GELULUTEntries     = 65536
	BF16GELULUT16Bytes     = BF16GELULUTEntries * 2
	BF16GELUPackedLUTBytes = BF16GELULUTEntries * 8
)

const (
	geluTanhAlpha   = 0.044715
	geluInvSqrt2    = 1.0 / math.Sqrt2
	geluSqrt2OverPi = 0.7978845608028654
	geluInvSqrt2Pi  = 0.3989422804014327
)

type BF16GELUKind string

const (
	BF16GELUErf  BF16GELUKind = "gelu_erf"
	BF16GELUTanh BF16GELUKind = "gelu_tanh"
)

func Float32ToBF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	if bits&0x7fffffff > 0x7f800000 {
		return uint16(bits>>16) | 0x0040
	}
	lsb := (bits >> 16) & 1
	roundingBias := uint32(0x7fff) + lsb
	return uint16((bits + roundingBias) >> 16)
}

func BF16BitsToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func PackBF16GELUEntry(geluBF16 uint16, dgelu float32) int64 {
	return (int64(math.Float32bits(dgelu)) << 32) | int64(geluBF16)
}

func unpackBF16GELUEntry(entry int64) (geluBF16 uint16, dgelu float32) {
	u := uint64(entry)
	return uint16(u & 0xffff), math.Float32frombits(uint32(u >> 32))
}

func evalGELUErf(x float64) (gelu, dgelu float64) {
	if math.IsNaN(x) {
		nan := math.NaN()
		return nan, nan
	}
	if math.IsInf(x, 1) {
		return math.Inf(1), 1.0
	}
	if math.IsInf(x, -1) {
		return 0.0, 0.0
	}
	cdf := 0.5 * (1.0 + math.Erf(x*geluInvSqrt2))
	pdf := math.Exp(-0.5*x*x) * geluInvSqrt2Pi
	return x * cdf, cdf + x*pdf
}

func evalGELUTanh(x float64) (gelu, dgelu float64) {
	if math.IsNaN(x) {
		nan := math.NaN()
		return nan, nan
	}
	if math.IsInf(x, 1) {
		return math.Inf(1), 1.0
	}
	if math.IsInf(x, -1) {
		return 0.0, 0.0
	}
	x2 := x * x
	inner := geluSqrt2OverPi * (x + geluTanhAlpha*x*x2)
	t := math.Tanh(inner)
	cdf := 0.5 * (1.0 + t)
	dInner := geluSqrt2OverPi * (1.0 + 3.0*geluTanhAlpha*x2)
	return x * cdf, cdf + 0.5*x*(1.0-t*t)*dInner
}

func EvalBF16GELURef(kind BF16GELUKind, bf16Bits uint16) (geluBF16 uint16, dgelu float32, err error) {
	x := float64(BF16BitsToFloat32(bf16Bits))
	var y, dy float64
	switch kind {
	case BF16GELUErf:
		y, dy = evalGELUErf(x)
	case BF16GELUTanh:
		y, dy = evalGELUTanh(x)
	default:
		return 0, 0, fmt.Errorf("layoutcontract: unknown BF16 GELU kind %q", kind)
	}
	return Float32ToBF16Bits(float32(y)), float32(dy), nil
}

type bf16GELUTableSet struct {
	once   sync.Once
	lut16  [BF16GELULUTEntries]uint16
	packed [BF16GELULUTEntries]int64
}

func (s *bf16GELUTableSet) init(kind BF16GELUKind) {
	s.once.Do(func() {
		for i := 0; i < BF16GELULUTEntries; i++ {
			bf16Out, dgelu, _ := EvalBF16GELURef(kind, uint16(i))
			s.lut16[i] = bf16Out
			s.packed[i] = PackBF16GELUEntry(bf16Out, dgelu)
		}
	})
}

var (
	geluErfTables  bf16GELUTableSet
	geluTanhTables bf16GELUTableSet
)

func getBF16GELUTableSet(kind BF16GELUKind) (*bf16GELUTableSet, error) {
	switch kind {
	case BF16GELUErf:
		geluErfTables.init(BF16GELUErf)
		return &geluErfTables, nil
	case BF16GELUTanh:
		geluTanhTables.init(BF16GELUTanh)
		return &geluTanhTables, nil
	default:
		return nil, fmt.Errorf("layoutcontract: unknown BF16 GELU kind %q", kind)
	}
}

func bf16GELULUT(kind BF16GELUKind) ([BF16GELULUTEntries]uint16, error) {
	ts, err := getBF16GELUTableSet(kind)
	if err != nil {
		return [BF16GELULUTEntries]uint16{}, err
	}
	return ts.lut16, nil
}

func bf16GELULUTSlice(kind BF16GELUKind) ([]uint16, error) {
	ts, err := getBF16GELUTableSet(kind)
	if err != nil {
		return nil, err
	}
	out := make([]uint16, BF16GELULUTEntries)
	copy(out, ts.lut16[:])
	return out, nil
}

func bf16GELUPackedLUT(kind BF16GELUKind) ([BF16GELULUTEntries]int64, error) {
	ts, err := getBF16GELUTableSet(kind)
	if err != nil {
		return [BF16GELULUTEntries]int64{}, err
	}
	return ts.packed, nil
}

func bf16GELUPackedLUTSlice(kind BF16GELUKind) ([]int64, error) {
	ts, err := getBF16GELUTableSet(kind)
	if err != nil {
		return nil, err
	}
	out := make([]int64, BF16GELULUTEntries)
	copy(out, ts.packed[:])
	return out, nil
}

func LookupBF16GELUErf(bf16Bits uint16) uint16 {
	geluErfTables.init(BF16GELUErf)
	return geluErfTables.lut16[bf16Bits]
}

func LookupBF16GELUTanh(bf16Bits uint16) uint16 {
	geluTanhTables.init(BF16GELUTanh)
	return geluTanhTables.lut16[bf16Bits]
}

func lookupBF16GELU(kind BF16GELUKind, bf16Bits uint16) (uint16, error) {
	ts, err := getBF16GELUTableSet(kind)
	if err != nil {
		return 0, err
	}
	return ts.lut16[bf16Bits], nil
}

func lookupBF16GELUPacked(kind BF16GELUKind, bf16Bits uint16) (int64, error) {
	ts, err := getBF16GELUTableSet(kind)
	if err != nil {
		return 0, err
	}
	return ts.packed[bf16Bits], nil
}

type HALBackend string

const (
	HALBackendCUDA   HALBackend = "cuda"
	HALBackendMetal  HALBackend = "metal"
	HALBackendVulkan HALBackend = "vulkan"
	HALBackendROCm   HALBackend = "rocm"
)

type HALParityStatus string

const (
	HALParityStatusPlanned   HALParityStatus = "planned"
	HALParityStatusReference HALParityStatus = "reference"
	HALParityStatusNative    HALParityStatus = "native"
)

type BF16GELULUTHALDescriptor struct {
	Backend        HALBackend      `json:"backend"`
	Status         HALParityStatus `json:"status"`
	LUT16Bytes     int             `json:"lut16_bytes"`
	PackedLUTBytes int             `json:"packed_lut_bytes"`
	Tolerances     ToleranceSpec   `json:"tolerances"`
	SupportedKinds []BF16GELUKind  `json:"supported_kinds"`
	Source         SourceRef       `json:"source"`
}

func (d BF16GELULUTHALDescriptor) Validate() error {
	switch d.Backend {
	case HALBackendCUDA, HALBackendMetal, HALBackendVulkan, HALBackendROCm:
	default:
		return fmt.Errorf("layoutcontract: unknown HAL backend %q", d.Backend)
	}
	switch d.Status {
	case HALParityStatusPlanned, HALParityStatusReference, HALParityStatusNative:
	default:
		return fmt.Errorf("layoutcontract: %s: unknown HAL parity status %q", d.Backend, d.Status)
	}
	if d.LUT16Bytes != BF16GELULUT16Bytes {
		return fmt.Errorf("layoutcontract: %s: lut16_bytes %d != %d", d.Backend, d.LUT16Bytes, BF16GELULUT16Bytes)
	}
	if d.PackedLUTBytes != BF16GELUPackedLUTBytes {
		return fmt.Errorf("layoutcontract: %s: packed_lut_bytes %d != %d", d.Backend, d.PackedLUTBytes, BF16GELUPackedLUTBytes)
	}
	if d.Tolerances != (ToleranceSpec{MaxULP: 0, MaxAbs: 0, MaxRel: 0}) {
		return fmt.Errorf("layoutcontract: %s: BF16 GELU LUT requires 0-ULP exact tolerance, got %+v", d.Backend, d.Tolerances)
	}
	if len(d.SupportedKinds) == 0 {
		return fmt.Errorf("layoutcontract: %s: missing supported GELU kinds", d.Backend)
	}
	if err := d.Source.validate(string(d.Backend)); err != nil {
		return err
	}
	return nil
}

var sadlGELULUTSource = SourceRef{
	Path: "src/kernels/sadl_gelu_lookup.py",
	Line: 7,
	SHA:  "dc19e23622091251d84ce31cf69b6f8c9e5c493c",
}

var bf16GELULUTHALRegistry = []BF16GELULUTHALDescriptor{
	{
		Backend:        HALBackendCUDA,
		Status:         HALParityStatusNative,
		LUT16Bytes:     BF16GELULUT16Bytes,
		PackedLUTBytes: BF16GELUPackedLUTBytes,
		Tolerances:     ToleranceSpec{MaxULP: 0, MaxAbs: 0, MaxRel: 0},
		SupportedKinds: []BF16GELUKind{BF16GELUErf, BF16GELUTanh},
		Source:         sadlGELULUTSource,
	},
	{
		Backend:        HALBackendMetal,
		Status:         HALParityStatusNative,
		LUT16Bytes:     BF16GELULUT16Bytes,
		PackedLUTBytes: BF16GELUPackedLUTBytes,
		Tolerances:     ToleranceSpec{MaxULP: 0, MaxAbs: 0, MaxRel: 0},
		SupportedKinds: []BF16GELUKind{BF16GELUErf, BF16GELUTanh},
		Source:         sadlGELULUTSource,
	},
	{
		Backend:        HALBackendVulkan,
		Status:         HALParityStatusPlanned,
		LUT16Bytes:     BF16GELULUT16Bytes,
		PackedLUTBytes: BF16GELUPackedLUTBytes,
		Tolerances:     ToleranceSpec{MaxULP: 0, MaxAbs: 0, MaxRel: 0},
		SupportedKinds: []BF16GELUKind{BF16GELUErf, BF16GELUTanh},
		Source:         sadlGELULUTSource,
	},
	{
		Backend:        HALBackendROCm,
		Status:         HALParityStatusPlanned,
		LUT16Bytes:     BF16GELULUT16Bytes,
		PackedLUTBytes: BF16GELUPackedLUTBytes,
		Tolerances:     ToleranceSpec{MaxULP: 0, MaxAbs: 0, MaxRel: 0},
		SupportedKinds: []BF16GELUKind{BF16GELUErf, BF16GELUTanh},
		Source:         sadlGELULUTSource,
	},
}

func bf16GELULUTHALParityRegistry() []BF16GELULUTHALDescriptor {
	out := make([]BF16GELULUTHALDescriptor, len(bf16GELULUTHALRegistry))
	for i, d := range bf16GELULUTHALRegistry {
		d.SupportedKinds = append([]BF16GELUKind(nil), d.SupportedKinds...)
		out[i] = d
	}
	return out
}

func lookupBF16GELULUTHAL(backend HALBackend) (BF16GELULUTHALDescriptor, bool) {
	for _, d := range bf16GELULUTHALRegistry {
		if d.Backend == backend {
			d.SupportedKinds = append([]BF16GELUKind(nil), d.SupportedKinds...)
			return d, true
		}
	}
	return BF16GELULUTHALDescriptor{}, false
}
