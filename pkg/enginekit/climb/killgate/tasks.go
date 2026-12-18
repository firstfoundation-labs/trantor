package killgate

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

const (
	TaskRMSNormF16Vec8V3              = "k_rmsnorm_f16_vec8_v3"
	TaskQK4PV8PagedDecodeAttn         = "qk4pv8_paged_decode_attn"
	TaskFusedQKRMSNormRoPEPagedAppend = "fused_qk_rmsnorm_rope_paged_kv_append"
)

func DefaultTierATasks() []TaskSpec {
	return []TaskSpec{
		{
			ID:            TaskRMSNormF16Vec8V3,
			Tier:          TierA,
			Description:   "Tier-A anchor: vectorized FP16 vec8 RMSNorm v3 kernel",
			OpFamily:      "rmsnorm",
			TargetArches:  []TargetArch{ArchSM86, ArchSM120F},
			HasFP64Oracle: true,
			Tags:          []string{"tier_a", "anchor", "rmsnorm", "f16_vec8"},
			Params: map[string]string{
				"dtype":    "f16",
				"vec_size": "8",
				"eps":      "1e-6",
			},
		},
	}
}

func DefaultTierBTasks() []TaskSpec {
	return []TaskSpec{
		{
			ID:            TaskQK4PV8PagedDecodeAttn,
			Tier:          TierB,
			Description:   "Tier-B OOD fusion: paged decode attention with device-scalar DimVar/nPos_ptr, NVFP4 K, FP8 V, and BF16 rank-1 channel-outlier smoothing",
			OpFamily:      "paged_decode_attention",
			TargetArches:  []TargetArch{ArchSM86, ArchSM120F},
			HasFP64Oracle: true,
			Tags:          []string{"tier_b", "ood_fusion", "dimvar", "nvfp4", "fp8", "bf16_rank1_outlier"},
			Params: map[string]string{
				"k_dtype":         "nvfp4_e2m1",
				"v_dtype":         "fp8_e4m3fn",
				"smooth_dtype":    "bf16_rank1",
				"dimvar":          "nPos_ptr",
				"nvfp4_block":     "16",
				"default_page":    "16",
				"default_headdim": "64",
			},
		},
		{
			ID:            TaskFusedQKRMSNormRoPEPagedAppend,
			Tier:          TierB,
			Description:   "Tier-B OOD fusion write-side companion: fused Q/K RMSNorm + RoPE + paged KV append",
			OpFamily:      "fused_qk_rmsnorm_rope_kv_append",
			TargetArches:  []TargetArch{ArchSM86, ArchSM120F},
			HasFP64Oracle: true,
			Tags:          []string{"tier_b", "ood_fusion", "rmsnorm", "rope", "paged_kv_append"},
			Params: map[string]string{
				"rope_layout": "neox_half_split",
				"rope_theta":  "10000.0",
				"eps":         "1e-6",
			},
		},
	}
}

func DefaultTaskSuite() []TaskSpec {
	tierA := DefaultTierATasks()
	tierB := DefaultTierBTasks()
	out := make([]TaskSpec, 0, len(tierA)+len(tierB))
	out = append(out, tierA...)
	out = append(out, tierB...)
	return out
}

var nvfp4MagTable = [8]float64{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

func DecodeNVFP4(code uint8) float64 {
	mag := nvfp4MagTable[code&0x07]
	if (code & 0x08) != 0 {
		return -mag
	}
	return mag
}

func EncodeNVFP4(v float64) uint8 {
	if math.IsNaN(v) || v == 0 {
		return 0
	}
	neg := v < 0
	a := math.Abs(v)
	bestIdx := 0
	bestDist := math.Abs(a - nvfp4MagTable[0])
	for i := 1; i < len(nvfp4MagTable); i++ {
		d := math.Abs(a - nvfp4MagTable[i])
		if d < bestDist || (d == bestDist && (i&1) == 0) {
			bestDist = d
			bestIdx = i
		}
	}
	code := uint8(bestIdx)
	if neg && bestIdx != 0 {
		code |= 0x08
	}
	return code
}

func PackNVFP4Pair(lo, hi uint8) byte {
	return (lo & 0x0F) | ((hi & 0x0F) << 4)
}

func UnpackNVFP4Pair(b byte) (uint8, uint8) {
	return b & 0x0F, (b >> 4) & 0x0F
}

var fp8E4M3Table [256]float64

func init() {
	for b := 0; b < 256; b++ {
		sign := (b >> 7) & 1
		exp := (b >> 3) & 0x0F
		mant := b & 0x07
		if exp == 0x0F && mant == 0x07 {
			fp8E4M3Table[b] = math.NaN()
			continue
		}
		var val float64
		if exp == 0 {
			val = (float64(mant) / 8.0) * math.Ldexp(1.0, -6)
		} else {
			val = (1.0 + float64(mant)/8.0) * math.Ldexp(1.0, exp-7)
		}
		if sign == 1 {
			val = -val
		}
		fp8E4M3Table[b] = val
	}
}

func DecodeFP8E4M3(code uint8) float64 {
	return fp8E4M3Table[code]
}

func EncodeFP8E4M3(v float64) uint8 {
	if math.IsNaN(v) {
		return 0x7F
	}
	if v == 0 {
		return 0
	}
	neg := v < 0
	a := math.Abs(v)
	if a >= 448.0 {
		if neg {
			return 0xFE
		}
		return 0x7E
	}
	bestCode := uint8(0)
	bestDist := a
	for c := 1; c < 0x7F; c++ {
		d := math.Abs(a - fp8E4M3Table[c])
		if d < bestDist || (d == bestDist && (c&1) == 0) {
			bestDist = d
			bestCode = uint8(c)
		}
	}
	if neg && bestCode != 0 {
		bestCode |= 0x80
	}
	return bestCode
}

func RoundBF16(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return v
	}
	bits := math.Float32bits(float32(v))
	lsb := (bits >> 16) & 1
	rounded := (bits + 0x7FFF + lsb) & 0xFFFF0000
	return float64(math.Float32frombits(rounded))
}

func OracleRMSNormFP64(x, weight []float64, eps float64) ([]float64, error) {
	if len(x) == 0 {
		return nil, errors.New("killgate: rmsnorm input is empty")
	}
	if len(x) != len(weight) {
		return nil, fmt.Errorf("killgate: rmsnorm length mismatch x=%d weight=%d", len(x), len(weight))
	}
	var sumSq float64
	for _, v := range x {
		sumSq += v * v
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	out := make([]float64, len(x))
	for i := range x {
		out[i] = x[i] * invRMS * weight[i]
	}
	return out, nil
}

type QK4PV8Fixture struct {
	Q                 []float64 `json:"q"`
	NPosPtr           *int      `json:"n_pos_ptr"`
	HeadDim           int       `json:"head_dim"`
	PageSize          int       `json:"page_size"`
	NVFP4BlockSize    int       `json:"nvfp4_block_size"`
	NumPhysicalPages  int       `json:"num_physical_pages"`
	PageTable         []int     `json:"page_table"`
	KPackedNVFP4      []byte    `json:"k_packed_nvfp4"`
	KBlockScales      []float64 `json:"k_block_scales"`
	VFP8              []uint8   `json:"v_fp8"`
	VTokenScales      []float64 `json:"v_token_scales"`
	ChannelSmoothBF16 []float64 `json:"channel_smooth_bf16"`
	SmoothRank1U      []float64 `json:"smooth_rank1_u"`
	SmoothRank1V      []float64 `json:"smooth_rank1_v"`
	OutlierChannels   []int     `json:"outlier_channels"`
}

func NewSyntheticQK4PV8Fixture(seed uint64, nPos, headDim, pageSize int) (QK4PV8Fixture, error) {
	if nPos < 0 {
		return QK4PV8Fixture{}, fmt.Errorf("killgate: nPos must be >= 0, got %d", nPos)
	}
	if headDim <= 0 || headDim%16 != 0 {
		return QK4PV8Fixture{}, fmt.Errorf("killgate: headDim must be positive multiple of 16, got %d", headDim)
	}
	if pageSize <= 0 {
		return QK4PV8Fixture{}, fmt.Errorf("killgate: pageSize must be > 0, got %d", pageSize)
	}
	const blockSize = 16
	numLogicalPages := (nPos + pageSize - 1) / pageSize
	if numLogicalPages == 0 {
		numLogicalPages = 1
	}
	numPhysicalPages := numLogicalPages + 2
	totalSlots := numPhysicalPages * pageSize

	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))

	perm := rng.Perm(numPhysicalPages)
	pageTable := make([]int, numLogicalPages)
	copy(pageTable, perm[:numLogicalPages])

	q := make([]float64, headDim)
	for d := 0; d < headDim; d++ {
		q[d] = (rng.Float64()*2.0 - 1.0) * 0.5
	}

	outlierChannels := []int{0, headDim / 4, headDim / 2, headDim - 1}
	isOutlier := make(map[int]bool, len(outlierChannels))
	for _, ch := range outlierChannels {
		isOutlier[ch] = true
	}

	channelSmooth := make([]float64, headDim)
	rank1V := make([]float64, headDim)
	for d := 0; d < headDim; d++ {
		if isOutlier[d] {
			channelSmooth[d] = RoundBF16(8.0 + rng.Float64()*4.0)
			rank1V[d] = RoundBF16((rng.Float64()*2.0 - 1.0) * 2.5)
		} else {
			channelSmooth[d] = RoundBF16(0.75 + rng.Float64()*0.5)
			rank1V[d] = RoundBF16((rng.Float64()*2.0 - 1.0) * 0.15)
		}
	}

	blocksPerTok := headDim / blockSize
	kPacked := make([]byte, totalSlots*(headDim/2))
	kBlockScales := make([]float64, totalSlots*blocksPerTok)
	vFP8 := make([]uint8, totalSlots*headDim)
	vTokenScales := make([]float64, totalSlots)
	rank1U := make([]float64, totalSlots)

	rawK := make([]float64, headDim)
	rawV := make([]float64, headDim)
	for t := 0; t < nPos; t++ {
		physPage := pageTable[t/pageSize]
		slotIdx := physPage*pageSize + (t % pageSize)
		uVal := RoundBF16((rng.Float64()*2.0 - 1.0) * 1.5)
		rank1U[slotIdx] = uVal

		for d := 0; d < headDim; d++ {
			base := rng.Float64()*2.0 - 1.0
			if isOutlier[d] {
				base *= 32.0
			}
			residual := (base - uVal*rank1V[d]) / channelSmooth[d]
			rawK[d] = residual
			rawV[d] = (rng.Float64()*2.0 - 1.0) * 2.0
		}

		for b := 0; b < blocksPerTok; b++ {
			maxAbs := 0.0
			for j := 0; j < blockSize; j++ {
				if a := math.Abs(rawK[b*blockSize+j]); a > maxAbs {
					maxAbs = a
				}
			}
			scale := maxAbs / 6.0
			if scale < 1e-6 {
				scale = 1e-6
			}
			kBlockScales[slotIdx*blocksPerTok+b] = scale
			for j := 0; j < blockSize; j += 2 {
				lo := EncodeNVFP4(rawK[b*blockSize+j] / scale)
				hi := EncodeNVFP4(rawK[b*blockSize+j+1] / scale)
				kPacked[slotIdx*(headDim/2)+(b*blockSize+j)/2] = PackNVFP4Pair(lo, hi)
			}
		}

		maxV := 0.0
		for d := 0; d < headDim; d++ {
			if a := math.Abs(rawV[d]); a > maxV {
				maxV = a
			}
		}
		vScale := maxV / 448.0
		if vScale < 1e-6 {
			vScale = 1e-6
		}
		vTokenScales[slotIdx] = vScale
		for d := 0; d < headDim; d++ {
			vFP8[slotIdx*headDim+d] = EncodeFP8E4M3(rawV[d] / vScale)
		}
	}

	nPosCopy := nPos
	return QK4PV8Fixture{
		Q:                 q,
		NPosPtr:           &nPosCopy,
		HeadDim:           headDim,
		PageSize:          pageSize,
		NVFP4BlockSize:    blockSize,
		NumPhysicalPages:  numPhysicalPages,
		PageTable:         pageTable,
		KPackedNVFP4:      kPacked,
		KBlockScales:      kBlockScales,
		VFP8:              vFP8,
		VTokenScales:      vTokenScales,
		ChannelSmoothBF16: channelSmooth,
		SmoothRank1U:      rank1U,
		SmoothRank1V:      rank1V,
		OutlierChannels:   outlierChannels,
	}, nil
}

func OracleQK4PV8PagedDecodeAttnFP64(fix QK4PV8Fixture) ([]float64, error) {
	if fix.NPosPtr == nil {
		return nil, errors.New("killgate: qk4pv8 NPosPtr is nil")
	}
	nPos := *fix.NPosPtr
	if nPos < 0 {
		return nil, fmt.Errorf("killgate: qk4pv8 nPos must be >= 0, got %d", nPos)
	}
	if fix.HeadDim <= 0 || fix.HeadDim%2 != 0 {
		return nil, fmt.Errorf("killgate: qk4pv8 invalid headDim %d", fix.HeadDim)
	}
	if fix.PageSize <= 0 || fix.NVFP4BlockSize <= 0 || fix.HeadDim%fix.NVFP4BlockSize != 0 {
		return nil, fmt.Errorf("killgate: qk4pv8 invalid pageSize=%d or blockSize=%d", fix.PageSize, fix.NVFP4BlockSize)
	}
	if len(fix.Q) != fix.HeadDim || len(fix.ChannelSmoothBF16) != fix.HeadDim || len(fix.SmoothRank1V) != fix.HeadDim {
		return nil, errors.New("killgate: qk4pv8 Q or smoothing vector length mismatch")
	}
	maxCapacity := len(fix.PageTable) * fix.PageSize
	if nPos > maxCapacity {
		return nil, fmt.Errorf("killgate: qk4pv8 nPos=%d exceeds page table capacity=%d", nPos, maxCapacity)
	}
	totalSlots := fix.NumPhysicalPages * fix.PageSize
	blocksPerTok := fix.HeadDim / fix.NVFP4BlockSize
	if len(fix.KPackedNVFP4) < totalSlots*(fix.HeadDim/2) ||
		len(fix.KBlockScales) < totalSlots*blocksPerTok ||
		len(fix.VFP8) < totalSlots*fix.HeadDim ||
		len(fix.VTokenScales) < totalSlots ||
		len(fix.SmoothRank1U) < totalSlots {
		return nil, errors.New("killgate: qk4pv8 paged KV buffers too small for NumPhysicalPages*PageSize")
	}

	out := make([]float64, fix.HeadDim)
	if nPos == 0 {
		return out, nil
	}

	invSqrtD := 1.0 / math.Sqrt(float64(fix.HeadDim))
	scores := make([]float64, nPos)
	slots := make([]int, nPos)
	maxScore := math.Inf(-1)

	for t := 0; t < nPos; t++ {
		physPage := fix.PageTable[t/fix.PageSize]
		if physPage < 0 || physPage >= fix.NumPhysicalPages {
			return nil, fmt.Errorf("killgate: qk4pv8 physical page %d out of range [0,%d)", physPage, fix.NumPhysicalPages)
		}
		slotIdx := physPage*fix.PageSize + (t % fix.PageSize)
		slots[t] = slotIdx

		uBF16 := RoundBF16(fix.SmoothRank1U[slotIdx])
		var dot float64
		for d := 0; d < fix.HeadDim; d += 2 {
			packed := fix.KPackedNVFP4[slotIdx*(fix.HeadDim/2)+d/2]
			lo, hi := UnpackNVFP4Pair(packed)

			scale0 := fix.KBlockScales[slotIdx*blocksPerTok+d/fix.NVFP4BlockSize]
			k0 := DecodeNVFP4(lo)*scale0*RoundBF16(fix.ChannelSmoothBF16[d]) + uBF16*RoundBF16(fix.SmoothRank1V[d])
			dot += fix.Q[d] * k0

			scale1 := fix.KBlockScales[slotIdx*blocksPerTok+(d+1)/fix.NVFP4BlockSize]
			k1 := DecodeNVFP4(hi)*scale1*RoundBF16(fix.ChannelSmoothBF16[d+1]) + uBF16*RoundBF16(fix.SmoothRank1V[d+1])
			dot += fix.Q[d+1] * k1
		}
		s := dot * invSqrtD
		scores[t] = s
		if s > maxScore {
			maxScore = s
		}
	}

	weights := make([]float64, nPos)
	var sumExp float64
	for t := 0; t < nPos; t++ {
		w := math.Exp(scores[t] - maxScore)
		weights[t] = w
		sumExp += w
	}
	if sumExp == 0 || math.IsNaN(sumExp) || math.IsInf(sumExp, 0) {
		return nil, errors.New("killgate: qk4pv8 non-finite softmax denominator")
	}

	for t := 0; t < nPos; t++ {
		prob := weights[t] / sumExp
		slotIdx := slots[t]
		vScale := fix.VTokenScales[slotIdx]
		base := slotIdx * fix.HeadDim
		for d := 0; d < fix.HeadDim; d++ {
			vVal := DecodeFP8E4M3(fix.VFP8[base+d]) * vScale
			out[d] += prob * vVal
		}
	}

	for d, v := range out {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("killgate: qk4pv8 non-finite output at dim %d", d)
		}
	}
	return out, nil
}

type FusedQKRMSNormRoPEFixture struct {
	Q                []float64 `json:"q"`
	K                []float64 `json:"k"`
	V                []float64 `json:"v"`
	QNormWeight      []float64 `json:"q_norm_weight"`
	KNormWeight      []float64 `json:"k_norm_weight"`
	Eps              float64   `json:"eps"`
	RoPETheta        float64   `json:"rope_theta"`
	PosPtr           *int      `json:"pos_ptr"`
	NumQHeads        int       `json:"num_q_heads"`
	NumKVHeads       int       `json:"num_kv_heads"`
	HeadDim          int       `json:"head_dim"`
	PageSize         int       `json:"page_size"`
	NumPhysicalPages int       `json:"num_physical_pages"`
	PageTable        []int     `json:"page_table"`
	KCache           []float64 `json:"k_cache"`
	VCache           []float64 `json:"v_cache"`
	OutlierChannels  []int     `json:"outlier_channels"`
}

type FusedQKRMSNormRoPEOutput struct {
	QOut   []float64 `json:"q_out"`
	KOut   []float64 `json:"k_out"`
	KCache []float64 `json:"k_cache"`
	VCache []float64 `json:"v_cache"`
}

func NewSyntheticFusedQKRMSNormRoPEFixture(seed uint64, pos, numQHeads, numKVHeads, headDim, pageSize int) (FusedQKRMSNormRoPEFixture, error) {
	if pos < 0 {
		return FusedQKRMSNormRoPEFixture{}, fmt.Errorf("killgate: pos must be >= 0, got %d", pos)
	}
	if numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || headDim%2 != 0 || pageSize <= 0 {
		return FusedQKRMSNormRoPEFixture{}, errors.New("killgate: invalid head or page dimensions")
	}

	numLogicalPages := (pos / pageSize) + 1
	numPhysicalPages := numLogicalPages + 2
	totalSlots := numPhysicalPages * pageSize

	rng := rand.New(rand.NewPCG(seed^0xa5a5a5a5, seed+0x517cc1b727220a95))
	perm := rng.Perm(numPhysicalPages)
	pageTable := make([]int, numLogicalPages)
	copy(pageTable, perm[:numLogicalPages])

	outlierChannels := []int{0, headDim/2 - 1, headDim / 2, headDim - 1}
	isOutlier := make(map[int]bool, len(outlierChannels))
	for _, ch := range outlierChannels {
		isOutlier[ch] = true
	}

	q := make([]float64, numQHeads*headDim)
	for h := 0; h < numQHeads; h++ {
		for d := 0; d < headDim; d++ {
			v := rng.Float64()*2.0 - 1.0
			if isOutlier[d] {
				v *= 40.0
			}
			q[h*headDim+d] = v
		}
	}

	k := make([]float64, numKVHeads*headDim)
	vBuf := make([]float64, numKVHeads*headDim)
	for h := 0; h < numKVHeads; h++ {
		for d := 0; d < headDim; d++ {
			kv := rng.Float64()*2.0 - 1.0
			if isOutlier[d] {
				kv *= 40.0
			}
			k[h*headDim+d] = kv
			vBuf[h*headDim+d] = (rng.Float64()*2.0 - 1.0) * 1.5
		}
	}

	qWeight := make([]float64, headDim)
	kWeight := make([]float64, headDim)
	for d := 0; d < headDim; d++ {
		qWeight[d] = 0.8 + rng.Float64()*0.4
		kWeight[d] = 0.8 + rng.Float64()*0.4
	}

	cacheElems := totalSlots * numKVHeads * headDim
	kCache := make([]float64, cacheElems)
	vCache := make([]float64, cacheElems)

	posCopy := pos
	return FusedQKRMSNormRoPEFixture{
		Q:                q,
		K:                k,
		V:                vBuf,
		QNormWeight:      qWeight,
		KNormWeight:      kWeight,
		Eps:              1e-6,
		RoPETheta:        10000.0,
		PosPtr:           &posCopy,
		NumQHeads:        numQHeads,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		PageSize:         pageSize,
		NumPhysicalPages: numPhysicalPages,
		PageTable:        pageTable,
		KCache:           kCache,
		VCache:           vCache,
		OutlierChannels:  outlierChannels,
	}, nil
}

func applyHalfSplitRoPEFP64(vec []float64, pos int, theta float64) []float64 {
	d := len(vec)
	half := d / 2
	out := make([]float64, d)
	for i := 0; i < half; i++ {
		invFreq := 1.0 / math.Pow(theta, float64(2*i)/float64(d))
		angle := float64(pos) * invFreq
		c, s := math.Cos(angle), math.Sin(angle)
		x0 := vec[i]
		x1 := vec[i+half]
		out[i] = x0*c - x1*s
		out[i+half] = x0*s + x1*c
	}
	return out
}

func OracleFusedQKRMSNormRoPEPagedKVAppendFP64(fix FusedQKRMSNormRoPEFixture) (FusedQKRMSNormRoPEOutput, error) {
	if fix.PosPtr == nil {
		return FusedQKRMSNormRoPEOutput{}, errors.New("killgate: fused_qk PosPtr is nil")
	}
	pos := *fix.PosPtr
	if pos < 0 {
		return FusedQKRMSNormRoPEOutput{}, fmt.Errorf("killgate: fused_qk pos must be >= 0, got %d", pos)
	}
	if fix.NumQHeads <= 0 || fix.NumKVHeads <= 0 || fix.HeadDim <= 0 || fix.HeadDim%2 != 0 || fix.PageSize <= 0 {
		return FusedQKRMSNormRoPEOutput{}, errors.New("killgate: fused_qk invalid dimensions")
	}
	if fix.RoPETheta <= 0 {
		return FusedQKRMSNormRoPEOutput{}, fmt.Errorf("killgate: fused_qk RoPETheta must be > 0, got %g", fix.RoPETheta)
	}
	if len(fix.Q) != fix.NumQHeads*fix.HeadDim ||
		len(fix.K) != fix.NumKVHeads*fix.HeadDim ||
		len(fix.V) != fix.NumKVHeads*fix.HeadDim ||
		len(fix.QNormWeight) != fix.HeadDim ||
		len(fix.KNormWeight) != fix.HeadDim {
		return FusedQKRMSNormRoPEOutput{}, errors.New("killgate: fused_qk tensor shape mismatch")
	}
	logicalPage := pos / fix.PageSize
	if logicalPage >= len(fix.PageTable) {
		return FusedQKRMSNormRoPEOutput{}, fmt.Errorf("killgate: fused_qk logical page %d out of page table len %d", logicalPage, len(fix.PageTable))
	}
	physPage := fix.PageTable[logicalPage]
	if physPage < 0 || physPage >= fix.NumPhysicalPages {
		return FusedQKRMSNormRoPEOutput{}, fmt.Errorf("killgate: fused_qk physical page %d out of range [0,%d)", physPage, fix.NumPhysicalPages)
	}
	requiredCache := fix.NumPhysicalPages * fix.PageSize * fix.NumKVHeads * fix.HeadDim
	if len(fix.KCache) < requiredCache || len(fix.VCache) < requiredCache {
		return FusedQKRMSNormRoPEOutput{}, errors.New("killgate: fused_qk KV cache buffers too small")
	}

	qOut := make([]float64, len(fix.Q))
	for h := 0; h < fix.NumQHeads; h++ {
		start := h * fix.HeadDim
		normed, err := OracleRMSNormFP64(fix.Q[start:start+fix.HeadDim], fix.QNormWeight, fix.Eps)
		if err != nil {
			return FusedQKRMSNormRoPEOutput{}, err
		}
		rot := applyHalfSplitRoPEFP64(normed, pos, fix.RoPETheta)
		copy(qOut[start:start+fix.HeadDim], rot)
	}

	kOut := make([]float64, len(fix.K))
	for h := 0; h < fix.NumKVHeads; h++ {
		start := h * fix.HeadDim
		normed, err := OracleRMSNormFP64(fix.K[start:start+fix.HeadDim], fix.KNormWeight, fix.Eps)
		if err != nil {
			return FusedQKRMSNormRoPEOutput{}, err
		}
		rot := applyHalfSplitRoPEFP64(normed, pos, fix.RoPETheta)
		copy(kOut[start:start+fix.HeadDim], rot)
	}

	kCacheOut := make([]float64, len(fix.KCache))
	vCacheOut := make([]float64, len(fix.VCache))
	copy(kCacheOut, fix.KCache)
	copy(vCacheOut, fix.VCache)

	slotIdx := physPage*fix.PageSize + (pos % fix.PageSize)
	kvStride := fix.NumKVHeads * fix.HeadDim
	cacheBase := slotIdx * kvStride
	copy(kCacheOut[cacheBase:cacheBase+kvStride], kOut)
	copy(vCacheOut[cacheBase:cacheBase+kvStride], fix.V)

	for i, v := range qOut {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return FusedQKRMSNormRoPEOutput{}, fmt.Errorf("killgate: fused_qk non-finite qOut[%d]", i)
		}
	}
	for i, v := range kOut {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return FusedQKRMSNormRoPEOutput{}, fmt.Errorf("killgate: fused_qk non-finite kOut[%d]", i)
		}
	}

	return FusedQKRMSNormRoPEOutput{
		QOut:   qOut,
		KOut:   kOut,
		KCache: kCacheOut,
		VCache: vCacheOut,
	}, nil
}
