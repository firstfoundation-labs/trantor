package kvmmu

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"firstfoundation.si/trantor/internal/compute"
)

// HeteroKVDType names the storage format of one (token, layer, kv-head) KV slot under the 4-zone policy.
type HeteroKVDType string

const (
	HeteroKVBF16      HeteroKVDType = "bf16"
	HeteroKVFP8E4M3   HeteroKVDType = "fp8_e4m3"
	HeteroKVFWHTNVFP4 HeteroKVDType = "fwht_nvfp4"
)

const (
	HeteroFWHTBlock       = 32
	heteroBytesBF16       = 2.0
	heteroBytesFP8        = 1.0
	heteroBytesFWHTNVFP4  = 10.0 / 16.0
	heteroNVFP4GroupElems = compute.CascadeNVFP4BlockLen
)

var (
	ErrHeteroPolicyInvalid = errors.New("kvmmu: invalid hetero KV policy")
	ErrHeteroSpanInvalid   = errors.New("kvmmu: invalid span eviction bounds")
	ErrHeteroSinkEviction  = errors.New("kvmmu: refusing to evict attention-sink tokens")
)

// HeteroKVPolicy configures the 4-zone layout: BF16 sinks, FP8 pinned outlier heads, FWHT-32 NVFP4 cold interior, BF16 local window.
type HeteroKVPolicy struct {
	MaxContextTokens   int     `json:"max_context_tokens"`
	SinkTokens         int     `json:"sink_tokens"`
	LocalWindowTokens  int     `json:"local_window_tokens"`
	PageSizeTokens     int     `json:"page_size_tokens"`
	NumLayers          int     `json:"num_layers"`
	NumKVHeads         int     `json:"num_kv_heads"`
	HeadDim            int     `json:"head_dim"`
	PinnedHeadFraction float64 `json:"pinned_head_fraction"`
	RoPETheta          float64 `json:"rope_theta"`
}

// DefaultHeteroKVPolicy128K is a 128K-context GQA starting point (28 layers, 8 KV heads, head_dim 128).
func DefaultHeteroKVPolicy128K() HeteroKVPolicy {
	return HeteroKVPolicy{
		MaxContextTokens:   131072,
		SinkTokens:         128,
		LocalWindowTokens:  4096,
		PageSizeTokens:     128,
		NumLayers:          28,
		NumKVHeads:         8,
		HeadDim:            128,
		PinnedHeadFraction: 0.25,
		RoPETheta:          1000000.0,
	}
}

func (p HeteroKVPolicy) Validate() error {
	switch {
	case p.SinkTokens < 0 || p.LocalWindowTokens < 0:
		return fmt.Errorf("%w: negative sink/window tokens", ErrHeteroPolicyInvalid)
	case p.NumLayers <= 0 || p.NumKVHeads <= 0:
		return fmt.Errorf("%w: layers=%d kv_heads=%d", ErrHeteroPolicyInvalid, p.NumLayers, p.NumKVHeads)
	case p.HeadDim <= 0 || p.HeadDim%HeteroFWHTBlock != 0:
		return fmt.Errorf("%w: head_dim=%d must be a positive multiple of %d", ErrHeteroPolicyInvalid, p.HeadDim, HeteroFWHTBlock)
	case p.PinnedHeadFraction < 0 || p.PinnedHeadFraction > 1:
		return fmt.Errorf("%w: pinned_head_fraction=%v outside [0,1]", ErrHeteroPolicyInvalid, p.PinnedHeadFraction)
	case p.RoPETheta <= 0:
		return fmt.Errorf("%w: rope_theta=%v", ErrHeteroPolicyInvalid, p.RoPETheta)
	}
	return nil
}

// HeadCalibration carries per-(layer, kv-head) outlier statistics from a calibration prompt.
type HeadCalibration struct {
	Layer       int
	KVHead      int
	CrestFactor float64
	ChannelMean []float32
}

// HeteroFootprint is the modeled KV byte footprint of the 4-zone layout versus uniform BF16.
type HeteroFootprint struct {
	TotalContextTokens int     `json:"total_context_tokens"`
	UniformBF16Bytes   int64   `json:"uniform_bf16_bytes"`
	HeteroTieredBytes  int64   `json:"hetero_tiered_bytes"`
	CompressionRatioX  float64 `json:"compression_ratio_x"`
	FitsBudget         bool    `json:"fits_budget"`
}

// SelectPinnedRetrievalHeads keeps the top PinnedHeadFraction heads by crest factor out of 4-bit storage.
func SelectPinnedRetrievalHeads(policy HeteroKVPolicy, stats []HeadCalibration) map[[2]int]bool {
	pinned := make(map[[2]int]bool)
	if len(stats) == 0 || policy.PinnedHeadFraction <= 0 {
		return pinned
	}
	sorted := append([]HeadCalibration(nil), stats...)
	sort.SliceStable(sorted, func(i, j int) bool {
		return sorted[i].CrestFactor > sorted[j].CrestFactor
	})
	keep := int(math.Ceil(float64(len(sorted)) * policy.PinnedHeadFraction))
	for i := 0; i < keep && i < len(sorted); i++ {
		pinned[[2]int{sorted[i].Layer, sorted[i].KVHead}] = true
	}
	return pinned
}

// ResolveTokenHeadDType assigns one (position, layer, kv-head) slot of a seqLen-token sequence to its zone.
func ResolveTokenHeadDType(policy HeteroKVPolicy, seqLen, tokenPos, layer, kvHead int, pinned map[[2]int]bool) HeteroKVDType {
	if tokenPos < policy.SinkTokens {
		return HeteroKVBF16
	}
	if tokenPos >= seqLen-policy.LocalWindowTokens {
		return HeteroKVBF16
	}
	if pinned[[2]int{layer, kvHead}] {
		return HeteroKVFP8E4M3
	}
	return HeteroKVFWHTNVFP4
}

// EstimateHeteroFootprint models KV bytes for seqLen tokens (seqLen<=0 means MaxContextTokens); FitsBudget compares weightsBytes+KV to budgetBytes.
func EstimateHeteroFootprint(policy HeteroKVPolicy, seqLen int, weightsBytes, budgetBytes int64) HeteroFootprint {
	if seqLen <= 0 {
		seqLen = policy.MaxContextTokens
	}
	elemsPerTok := int64(2 * policy.NumLayers * policy.NumKVHeads * policy.HeadDim)
	uniform := int64(seqLen) * elemsPerTok * 2
	hotTokens := policy.SinkTokens + policy.LocalWindowTokens
	if hotTokens > seqLen {
		hotTokens = seqLen
	}
	coldElems := float64(int64(seqLen-hotTokens) * elemsPerTok)
	hot := float64(int64(hotTokens)*elemsPerTok) * heteroBytesBF16
	coldPinned := coldElems * policy.PinnedHeadFraction * heteroBytesFP8
	coldNVFP4 := coldElems * (1 - policy.PinnedHeadFraction) * heteroBytesFWHTNVFP4
	total := int64(math.Ceil(hot + coldPinned + coldNVFP4))
	ratio := 0.0
	if total > 0 {
		ratio = math.Round(float64(uniform)/float64(total)*100) / 100
	}
	return HeteroFootprint{
		TotalContextTokens: seqLen,
		UniformBF16Bytes:   uniform,
		HeteroTieredBytes:  total,
		CompressionRatioX:  ratio,
		FitsBudget:         budgetBytes > 0 && weightsBytes+total <= budgetBytes,
	}
}

// FWHTNVFP4RoundTrip is the CPU reference of k_kv_compress_fwht_nvfp4 plus its decode: per headDim row, subtract
// mean (nil allowed), FWHT-32 per tile, NVFP4 block-16 quant/dequant, inverse FWHT-32, add mean back.
func FWHTNVFP4RoundTrip(rows []float32, headDim int, mean []float32) ([]float32, error) {
	if headDim <= 0 || headDim%HeteroFWHTBlock != 0 || len(rows)%headDim != 0 {
		return nil, fmt.Errorf("%w: rows=%d head_dim=%d", ErrHeteroPolicyInvalid, len(rows), headDim)
	}
	if mean != nil && len(mean) != headDim {
		return nil, fmt.Errorf("%w: mean len %d != head_dim %d", ErrHeteroPolicyInvalid, len(mean), headDim)
	}
	out := make([]float32, len(rows))
	copy(out, rows)
	packed := make([]uint8, headDim/2)
	scales := make([]float32, headDim/heteroNVFP4GroupElems)
	for base := 0; base < len(out); base += headDim {
		row := out[base : base+headDim]
		if mean != nil {
			for i := range row {
				row[i] -= mean[i]
			}
		}
		if err := compute.BlockDiagonalWHT(row, HeteroFWHTBlock); err != nil {
			return nil, err
		}
		if err := compute.QuantizePrefixNVFP4Row(row, packed, scales); err != nil {
			return nil, err
		}
		if err := compute.DequantizePrefixNVFP4Row(packed, scales, row); err != nil {
			return nil, err
		}
		if err := compute.BlockDiagonalWHTInverse(row, HeteroFWHTBlock); err != nil {
			return nil, err
		}
		if mean != nil {
			for i := range row {
				row[i] += mean[i]
			}
		}
	}
	return out, nil
}

// SpanEvictionPlan is the inverse-RoPE table that re-positions the suffix after excising [EvictStart, EvictEnd).
type SpanEvictionPlan struct {
	EvictStart     int       `json:"evict_start"`
	EvictEnd       int       `json:"evict_end"`
	DeltaPositions int       `json:"delta_positions"`
	SuffixTokens   int       `json:"suffix_tokens"`
	CosSinTable    []float32 `json:"-"`
}

// PlanSpanEviction builds the interleaved [cos(-delta*f_i), sin(-delta*f_i)] table consumed by k_kv_rope_delta_shift_bf16.
func PlanSpanEviction(policy HeteroKVPolicy, currentSeqLen, evictStart, evictEnd int) (SpanEvictionPlan, error) {
	if policy.HeadDim <= 0 || policy.HeadDim%2 != 0 || policy.RoPETheta <= 0 {
		return SpanEvictionPlan{}, fmt.Errorf("%w: head_dim=%d rope_theta=%v", ErrHeteroPolicyInvalid, policy.HeadDim, policy.RoPETheta)
	}
	if evictStart < policy.SinkTokens {
		return SpanEvictionPlan{}, fmt.Errorf("%w: start %d < sink %d", ErrHeteroSinkEviction, evictStart, policy.SinkTokens)
	}
	if evictEnd <= evictStart || evictEnd > currentSeqLen {
		return SpanEvictionPlan{}, fmt.Errorf("%w: [%d,%d) of %d", ErrHeteroSpanInvalid, evictStart, evictEnd, currentSeqLen)
	}
	delta := evictEnd - evictStart
	half := policy.HeadDim / 2
	table := make([]float32, policy.HeadDim)
	for i := 0; i < half; i++ {
		freq := 1.0 / math.Pow(policy.RoPETheta, float64(2*i)/float64(policy.HeadDim))
		angle := -float64(delta) * freq
		table[2*i] = float32(math.Cos(angle))
		table[2*i+1] = float32(math.Sin(angle))
	}
	return SpanEvictionPlan{
		EvictStart:     evictStart,
		EvictEnd:       evictEnd,
		DeltaPositions: delta,
		SuffixTokens:   currentSeqLen - evictEnd,
		CosSinTable:    table,
	}, nil
}

// ApplyRoPEDeltaShift is the CPU reference of k_kv_rope_delta_shift_bf16 (half-split pairing, float32 math, no BF16 rounding).
func ApplyRoPEDeltaShift(keys []float32, headDim int, plan SpanEvictionPlan) error {
	if headDim <= 0 || headDim%2 != 0 || len(plan.CosSinTable) != headDim || len(keys)%headDim != 0 {
		return fmt.Errorf("%w: keys=%d head_dim=%d table=%d", ErrHeteroPolicyInvalid, len(keys), headDim, len(plan.CosSinTable))
	}
	half := headDim / 2
	for base := 0; base < len(keys); base += headDim {
		for i := 0; i < half; i++ {
			c, s := plan.CosSinTable[2*i], plan.CosSinTable[2*i+1]
			k0, k1 := keys[base+i], keys[base+i+half]
			keys[base+i] = k0*c - k1*s
			keys[base+i+half] = k0*s + k1*c
		}
	}
	return nil
}
