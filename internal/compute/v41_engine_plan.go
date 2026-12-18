// SPDX-License-Identifier: Apache-2.0

package compute

import "errors"

const cudaV41MaxLayers = 64

const (
	CUDAV41DtypeF32     = 0
	CUDAV41DtypeBF16    = 1
	CUDAV41DtypeFP8E4M3 = 2
	CUDAV41DtypeMXFP4   = 3
	CUDAV41DtypeQ8_0    = 4
	CUDAV41DtypeIQ2XXS  = 5
	CUDAV41DtypeIQ2XS   = 6
	CUDAV41DtypeIQ1M    = 7
	CUDAV41DtypeQ4K     = 8
	CUDAV41DtypeF16     = 9
	CUDAV41DtypeQ2K     = 10
)

var ErrCUDAV41EngineUnavailable = errors.New("compute: cuda v41 engine unavailable in non-cuda build")

type CUDAV41EngineConfig struct {
	NumLayers          int
	HiddenSize         int
	VocabSize          int
	NumHeads           int
	HeadDim            int
	QLoraRank          int
	KVLoraRank         int
	RopeDim            int
	OGroups            int
	OLoraRank          int
	IndexHeads         int
	IndexHeadDim       int
	IndexTopK          int
	WeightDtype        int
	KVQuantDtype       int
	NumExperts         int
	TopK               int
	MoEInterSize       int
	SharedInterSize    int
	HCMult             int
	HCSinkhornIters    int
	HCEps              float32
	RMSNormEps         float32
	RopeTheta          float32
	CompressRopeTheta  float32
	LogitScale         float32
	RouteScale         float32
	MaxSeqLen          int
	MaxPrefillTokens   int
	DeferRoutedAlloc   bool
	SkipPrefillStage   bool
	StartLayer         int
	EndLayer           int
	VRAMBudgetBytes    int64
	VRAMHeadroomBytes  int64
	NonRoutedBytes     int64
	LayerRoutedBytes   []int64
	LayerWindow        []int32
	LayerRole          []int32
	LayerCompressRatio []int32
	LayerKVSource      []int32
	LayerHasEngram     []int32
}

type CUDAV41EngineStats struct {
	NumLayers           int
	ResidentMoELayers   int
	VRAMTotalBytes      int64
	VRAMUsedBytes       int64
	VRAMFreeBytes       int64
	KVCacheBytes        int64
	ScratchBytes        int64
	RoutedResidentBytes int64
	CurPos              int
}

type CUDAV41EnginePlan struct {
	ResidentLayers      []bool
	ResidentMoELayers   int
	HostMoELayers       int
	StreamsBytes        int64
	KVCacheBytes        int64
	ScratchBytes        int64
	PrefillStageBytes   int64
	NonRoutedBytes      int64
	RoutedResidentBytes int64
	LeftoverVRAMBytes   int64
	LeftoverHotExperts  int
	TotalUsedBytes      int64
}

func (cfg CUDAV41EngineConfig) EffectiveLayerRange() (start, end int) {
	if cfg.NumLayers <= 0 {
		return 0, 0
	}
	start = cfg.StartLayer
	end = cfg.EndLayer
	if end <= 0 || end > cfg.NumLayers {
		end = cfg.NumLayers
	}
	if start < 0 {
		start = 0
	}
	if start >= end {
		return 0, cfg.NumLayers
	}
	return start, end
}

func PlanCUDAV41StaticVRAM(cfg CUDAV41EngineConfig, freeVRAMBytes int64) CUDAV41EnginePlan {
	startLayer, endLayer := cfg.EffectiveLayerRange()
	ownedLayers := endLayer - startLayer
	ownsHead := endLayer == cfg.NumLayers
	is16GBClass := freeVRAMBytes > 0 && freeVRAMBytes <= int64(20)<<30
	maxT := cfg.MaxPrefillTokens
	if maxT <= 0 {
		if is16GBClass {
			maxT = 512
		} else {
			maxT = 1024
		}
	}
	maxSeq := cfg.MaxSeqLen
	if maxSeq <= 0 {
		maxSeq = 4096
	}
	kvRank := cfg.KVLoraRank
	if kvRank <= 0 {
		kvRank = 512
	}
	ropeDim := cfg.RopeDim
	if ropeDim <= 0 {
		ropeDim = 64
	}
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = 128
	}
	idxHeadDim := cfg.IndexHeadDim
	if idxHeadDim <= 0 {
		idxHeadDim = 128
	}
	headroom := cfg.VRAMHeadroomBytes
	if headroom <= 0 {
		if is16GBClass {
			headroom = int64(768) << 20
		} else {
			headroom = int64(2) << 30
		}
	}
	budget := freeVRAMBytes
	if cfg.VRAMBudgetBytes > 0 && cfg.VRAMBudgetBytes < budget {
		budget = cfg.VRAMBudgetBytes
	}

	streamBytes := int64(maxT) * int64(cfg.HiddenSize) * 4
	streamsTotal := streamBytes * 4
	logitsBytes := int64(0)
	if ownsHead {
		logitsBytes = int64(cfg.VocabSize) * 4
	}
	hiddenLogitsIDs := streamBytes*2 + int64(maxT)*24*4 + logitsBytes + int64(maxT)*4

	var kvBytes int64
	kvQuantBytes := func(elems int64) int64 {
		switch cfg.KVQuantDtype {
		case CUDAV41DtypeQ8_0:
			return (elems*34 + 31) / 32
		case CUDAV41DtypeQ4K, CUDAV41DtypeMXFP4:
			return (elems*18 + 31) / 32
		default:
			return elems * 4
		}
	}
	if cfg.KVQuantDtype == 0 {
		kvBytes = int64(ownedLayers) * int64(maxSeq) * int64(kvRank+ropeDim) * 2
	}
	extKVSources := make(map[int]bool)
	for l := startLayer; l < endLayer; l++ {
		kvBytes += int64(128) * int64(headDim) * 4
		hasKVSource := l < len(cfg.LayerKVSource) && cfg.LayerKVSource[l] >= 0
		if !hasKVSource {
			kvBytes += kvQuantBytes(int64(maxSeq) * int64(headDim))
			kvBytes += kvQuantBytes(int64(maxSeq) * int64(idxHeadDim))
			if l < len(cfg.LayerCompressRatio) && cfg.LayerCompressRatio[l] > 1 {
				kvBytes += 2 * int64(cfg.LayerCompressRatio[l]) * int64(headDim) * 4
			}
		} else if src := int(cfg.LayerKVSource[l]); src >= 0 && src < startLayer && !extKVSources[src] {
			extKVSources[src] = true
			kvBytes += kvQuantBytes(int64(maxSeq) * int64(headDim))
			kvBytes += kvQuantBytes(int64(maxSeq) * int64(idxHeadDim))
		}
	}
	scratchBytes := int64(256) << 20

	baseUsed := streamsTotal + hiddenLogitsIDs + kvBytes + scratchBytes
	var prefillStageBytes int64
	if !cfg.SkipPrefillStage && cfg.NumExperts > 0 && cfg.HiddenSize > 0 && cfg.MoEInterSize > 0 && cfg.HiddenSize%256 == 0 && cfg.MoEInterSize%256 == 0 {
		var maxRouted int64
		for l := startLayer; l < endLayer && l < len(cfg.LayerRoutedBytes); l++ {
			if cfg.LayerRoutedBytes[l] > maxRouted {
				maxRouted = cfg.LayerRoutedBytes[l]
			}
		}
		if maxRouted > 0 {
			stageCap := int64(768) << 20
			if maxRouted > stageCap {
				maxRouted = stageCap
			}
			kAct := cfg.TopK
			if kAct <= 0 {
				kAct = 8
			}
			rcap := int64(maxT*kAct) + int64(15*cfg.NumExperts)
			mmqBytes := rcap * (int64(cfg.HiddenSize)*2 + int64(cfg.MoEInterSize)*10 + int64(cfg.HiddenSize)*4)
			avail := budget - baseUsed - cfg.NonRoutedBytes - headroom
			if maxRouted+mmqBytes < avail {
				prefillStageBytes = maxRouted + mmqBytes
				baseUsed += prefillStageBytes
			}
		}
	}

	remaining := budget - baseUsed - cfg.NonRoutedBytes - headroom
	if remaining < 0 {
		remaining = 0
	}

	plan := CUDAV41EnginePlan{
		ResidentLayers:    make([]bool, cfg.NumLayers),
		StreamsBytes:      streamsTotal,
		KVCacheBytes:      kvBytes,
		ScratchBytes:      scratchBytes,
		PrefillStageBytes: prefillStageBytes,
		NonRoutedBytes:    cfg.NonRoutedBytes,
		TotalUsedBytes:    baseUsed + cfg.NonRoutedBytes,
	}
	firstHostLayer := -1
	for l := startLayer; l < endLayer && l < len(cfg.LayerRoutedBytes); l++ {
		lb := cfg.LayerRoutedBytes[l]
		if lb > 0 && lb <= remaining {
			plan.ResidentLayers[l] = true
			plan.ResidentMoELayers++
			plan.RoutedResidentBytes += lb
			plan.TotalUsedBytes += lb
			remaining -= lb
		} else {
			firstHostLayer = l
			break
		}
	}
	plan.HostMoELayers = ownedLayers - plan.ResidentMoELayers
	plan.LeftoverVRAMBytes = remaining
	if plan.HostMoELayers > 0 && cfg.NumExperts > 0 && firstHostLayer >= 0 && firstHostLayer < len(cfg.LayerRoutedBytes) {
		if lb := cfg.LayerRoutedBytes[firstHostLayer]; lb > 0 {
			perExpert := lb / int64(cfg.NumExperts)
			if perExpert > 0 {
				plan.LeftoverHotExperts = int(remaining / perExpert)
			}
		}
	}
	return plan
}
