// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/compute/hostiq"
	"firstfoundation.si/trantor/internal/compute/v41offload"
)

const (
	V41CUDAEngineEnvVar              = "TRANTOR_V41_CUDA_ENGINE"
	V41DenseCompactEnvVar            = "TRANTOR_V41_DENSE_COMPACT"
	V41HostEmbedEnvVar               = "TRANTOR_V41_HOST_EMBED"
	V41KVQuantEnvVar                 = "TRANTOR_V41_KV_QUANT"
	V41OffloadEnvVar                 = "TRANTOR_V41_OFFLOAD"
	V41OffloadL1GiBEnvVar            = "TRANTOR_V41_OFFLOAD_L1_GIB"
	V41OffloadL2GiBEnvVar            = "TRANTOR_V41_OFFLOAD_L2_GIB"
	V41OffloadPromoteThresholdEnvVar = "TRANTOR_V41_OFFLOAD_PROMOTE_THRESHOLD"
)

func V41CUDAEngineEnabled() bool {
	return strings.TrimSpace(os.Getenv(V41CUDAEngineEnvVar)) == "1"
}

func v41DenseCompactNVFP4ForVRAM(freeVRAMBytes int64) bool {
	if v := strings.ToLower(strings.TrimSpace(os.Getenv(V41DenseCompactEnvVar))); v != "" {
		switch v {
		case "0", "bf16", "off", "false", "none":
			return false
		case "1", "nvfp4", "fp4", "on", "true":
			return true
		}
	}
	if v := strings.TrimSpace(os.Getenv(v41FP4Env)); v != "" {
		return v == "1"
	}
	if freeVRAMBytes > 0 && freeVRAMBytes <= int64(24)<<30 {
		return true
	}
	return compute.CUDAV41FP4NativeAvailable()
}

func v41HostEmbedForVRAM(freeVRAMBytes int64) bool {
	if v := strings.ToLower(strings.TrimSpace(os.Getenv(V41HostEmbedEnvVar))); v != "" {
		switch v {
		case "0", "off", "false":
			return false
		case "1", "on", "true":
			return true
		}
	}
	return freeVRAMBytes > 0 && freeVRAMBytes <= int64(24)<<30
}

func v41KVQuantDtypeForVRAM(freeVRAMBytes int64) int {
	if v := strings.ToLower(strings.TrimSpace(os.Getenv(V41KVQuantEnvVar))); v != "" {
		switch v {
		case "q8", "q8_0":
			return compute.CUDAV41DtypeQ8_0
		case "q4", "q4_0", "q4_k":
			return compute.CUDAV41DtypeQ4K
		case "nvfp4", "fp4", "mxfp4":
			return compute.CUDAV41DtypeMXFP4
		case "f32", "off", "none", "0":
			return 0
		}
	}
	if freeVRAMBytes > 0 && freeVRAMBytes <= int64(24)<<30 {
		return compute.CUDAV41DtypeQ8_0
	}
	return 0
}

func v41DenseMatrixDeviceBytes(rows, cols int, compactNVFP4 bool) int64 {
	if rows <= 0 || cols <= 0 {
		return 0
	}
	if compactNVFP4 && cols%16 == 0 {
		kPad := ((cols + 63) / 64) * 64
		return int64(rows) * (int64(kPad)/2 + int64(kPad)/16)
	}
	return int64(rows) * int64(cols) * 2
}

func v41NormalizeLayerRange(numLayers, startLayer, endLayer int) (int, int) {
	if numLayers <= 0 {
		return 0, 0
	}
	if endLayer <= 0 || endLayer > numLayers {
		endLayer = numLayers
	}
	if startLayer < 0 {
		startLayer = 0
	}
	if startLayer >= endLayer {
		return 0, numLayers
	}
	return startLayer, endLayer
}

func v41EstimateNonRoutedDeviceBytes(cfg Config, compactNVFP4 bool, hostEmbed bool, kvSourceCount int) int64 {
	return v41EstimateNonRoutedDeviceBytesForRange(cfg, 0, cfg.NumLayers, compactNVFP4, hostEmbed, kvSourceCount)
}

func v41EstimateNonRoutedDeviceBytesForRange(cfg Config, startLayer, endLayer int, compactNVFP4 bool, hostEmbed bool, kvSourceCount int) int64 {
	h := cfg.HiddenSize
	if h <= 0 || cfg.NumLayers <= 0 {
		return 0
	}
	startLayer, endLayer = v41NormalizeLayerRange(cfg.NumLayers, startLayer, endLayer)
	ownedLayers := endLayer - startLayer
	ownsEmbed := startLayer == 0
	ownsHead := endLayer == cfg.NumLayers

	ds := cfg.DeepSeekV41
	hcMult := 4
	if ds != nil && ds.HCMult > 0 {
		hcMult = ds.HCMult
	}
	kvRank := v41KVLoraRank
	if cfg.HeadDim > 0 && kvRank == 0 {
		kvRank = cfg.HeadDim
	}
	var total int64
	if cfg.VocabSize > 0 {
		if ownsEmbed && !hostEmbed {
			total += int64(cfg.VocabSize) * int64(h) * 2
		}
		if ownsHead {
			total += v41DenseMatrixDeviceBytes(cfg.VocabSize, h, compactNVFP4)
		}
	}
	if ownsHead {
		total += int64(h) * 4
	}

	qOut := cfg.NumHeads * cfg.HeadDim
	woLat := cfg.OGroups * cfg.OLoraRank
	sharedInter := cfg.SharedIntermediateSize
	if sharedInter <= 0 {
		sharedInter = cfg.MoEIntermediateSize
	}

	var perLayer int64
	perLayer += v41DenseMatrixDeviceBytes(cfg.QLoraRank, h, compactNVFP4)
	perLayer += v41DenseMatrixDeviceBytes(qOut, cfg.QLoraRank, compactNVFP4)
	perLayer += v41DenseMatrixDeviceBytes(h, woLat, compactNVFP4)
	perLayer += v41DenseMatrixDeviceBytes(sharedInter, h, compactNVFP4) * 2
	perLayer += v41DenseMatrixDeviceBytes(h, sharedInter, compactNVFP4)
	if cfg.OGroups > 0 && cfg.OLoraRank > 0 && qOut > 0 {
		perLayer += v41DenseMatrixDeviceBytes(woLat, qOut/cfg.OGroups, compactNVFP4)
	}
	perLayer += int64(cfg.NumExperts) * int64(h) * 2
	perLayer += 2 * 24 * int64(hcMult) * int64(h) * 2
	perLayer += int64(h) * 4 * 8
	total += perLayer * int64(ownedLayers)

	if kvSourceCount < 0 {
		kvSourceCount = ownedLayers
	}
	total += v41DenseMatrixDeviceBytes(kvRank, h, compactNVFP4) * int64(kvSourceCount)

	idxLayers := kvSourceCount
	if ds != nil && len(ds.IndexSourceLayerIDs) > 0 {
		idxLayers = 0
		for _, id := range ds.IndexSourceLayerIDs {
			if id >= startLayer && id < endLayer {
				idxLayers++
			}
		}
	}
	if cfg.IndexNHeads > 0 && cfg.IndexHeadDim > 0 && idxLayers > 0 {
		idxPerLayer := int64(cfg.IndexNHeads*cfg.IndexHeadDim)*int64(cfg.QLoraRank)*2 +
			int64(cfg.IndexHeadDim)*int64(h)*2 +
			int64(cfg.IndexNHeads)*int64(h)*2
		total += idxPerLayer * int64(idxLayers)
	}

	if ds != nil && len(ds.EngramLayerIDs) > 0 {
		engramCount := 0
		for _, id := range ds.EngramLayerIDs {
			if id >= startLayer && id < endLayer {
				engramCount++
			}
		}
		if engramCount > 0 {
			engramCols := ds.EngramNHeads
			if engramCols <= 0 {
				engramCols = 8
			}
			maxNgram := ds.EngramMaxNgramSize
			if maxNgram <= 1 {
				maxNgram = 4
			}
			engramDim := ds.EngramHeadDim
			if engramDim <= 0 {
				engramDim = 256
			}
			inDim := engramCols * (maxNgram - 1) * engramDim
			outDim := (hcMult + 1) * h
			perEngram := v41DenseMatrixDeviceBytes(outDim, inDim, compactNVFP4) + int64(hcMult*h)*4
			total += perEngram * int64(engramCount)
		}
	}
	return total
}

type v41DecodeResp struct {
	logits []float32
	err    error
}

type v41DecodeReq struct {
	slot int
	id   int32
	pos  int
	ch   chan v41DecodeResp
}

type v41CUDAEngineState struct {
	eng              *compute.CUDAV41Engine
	plan             compute.CUDAV41EnginePlan
	offloadCtrl      *v41offload.TieredExpertController
	lastExpertsMu    sync.RWMutex
	lastLayerExperts [][]int32
	pinner           runtime.Pinner
	activeTokens     []int
	slotMu           sync.RWMutex
	slotTokens       [16][]int
	activeSlots      atomic.Int32
	decodingSlots    atomic.Int32
	batchCh          chan v41DecodeReq
	stopCh           chan struct{}
}

func (st *v41CUDAEngineState) runDecodeBatcher() {
	vocab := st.eng.VocabSize()
	timer := time.NewTimer(time.Hour)
	if !timer.Stop() {
		select {
		case <-timer.C:
		default:
		}
	}
	defer timer.Stop()
	for {
		var batch []v41DecodeReq
		select {
		case <-st.stopCh:
			return
		case req := <-st.batchCh:
			batch = append(batch, req)
		}
		target := int(st.decodingSlots.Load())
		if target < 1 {
			target = 1
		}
		if target > 16 {
			target = 16
		}
		if len(batch) < target {
			timer.Reset(3 * time.Millisecond)
		collectLoop:
			for len(batch) < target {
				select {
				case req := <-st.batchCh:
					batch = append(batch, req)
				case <-timer.C:
					break collectLoop
				case <-st.stopCh:
					return
				}
			}
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
		}
		slots := make([]int, len(batch))
		ids := make([]int32, len(batch))
		poses := make([]int, len(batch))
		for i, r := range batch {
			slots[i] = r.slot
			ids[i] = r.id
			poses[i] = r.pos
		}
		allLogits, err := st.eng.DecodeBatch(slots, ids, poses)
		for i, r := range batch {
			if err != nil {
				r.ch <- v41DecodeResp{err: err}
				continue
			}
			lo := i * vocab
			hi := lo + vocab
			out := make([]float32, vocab)
			copy(out, allLogits[lo:hi])
			r.ch <- v41DecodeResp{logits: out}
		}
	}
}

func (m *Model) SetNonEngramCheckpointBytes(n int64) {
	if m != nil && n > 0 {
		m.nonEngramCheckpointBytes = n
	}
}

func (m *Model) v41ManifestEngramTableBytes() int64 {
	if m == nil || len(m.manifest) == 0 {
		return 0
	}
	var total int64
	for name, meta := range m.manifest {
		if name == "per_layer_token_embd.weight" ||
			(strings.Contains(name, ".engram") && (strings.HasSuffix(name, "engram_table.weight") || strings.HasSuffix(name, "engram_embd.weight") || strings.HasSuffix(name, "engram_table") || strings.HasSuffix(name, "engram_embd"))) {
			total += int64(meta.Nbytes)
		}
	}
	return total
}

func (m *Model) buildV41CUDAEngineConfig(freeVRAMBytes int64) (compute.CUDAV41EngineConfig, error) {
	if m == nil {
		return compute.CUDAV41EngineConfig{}, fmt.Errorf("model: config is not DeepSeek V4.1")
	}
	return m.buildV41CUDAEngineConfigForRange(freeVRAMBytes, 0, m.Cfg.NumLayers)
}

func (m *Model) buildV41CUDAEngineConfigForRange(freeVRAMBytes int64, startLayer, endLayer int) (compute.CUDAV41EngineConfig, error) {
	if m == nil || !m.Cfg.IsDeepSeekV41() {
		return compute.CUDAV41EngineConfig{}, fmt.Errorf("model: config is not DeepSeek V4.1")
	}
	cfg := m.Cfg
	startLayer, endLayer = v41NormalizeLayerRange(cfg.NumLayers, startLayer, endLayer)
	ownedLayers := endLayer - startLayer
	isSubRange := startLayer > 0 || endLayer < cfg.NumLayers
	ds := cfg.DeepSeekV41
	hcMult := 4
	hcIters := 20
	hcEps := float32(1e-6)
	ropeTheta := float32(cfg.RopeTheta)
	if ropeTheta <= 0 {
		ropeTheta = 10000.0
	}
	compressRopeTheta := ropeTheta
	routeScale := float32(cfg.RoutedScalingFactor)
	if routeScale <= 0 {
		routeScale = 1.0
	}
	indexHeads := cfg.IndexNHeads
	indexHeadDim := cfg.IndexHeadDim
	indexTopK := cfg.IndexTopK
	if ds != nil {
		if ds.HCMult > 0 {
			hcMult = ds.HCMult
		}
		if ds.HCSinkhornIters > 0 {
			hcIters = ds.HCSinkhornIters
		}
		if ds.HCEps > 0 {
			hcEps = float32(ds.HCEps)
		}
		if ds.CompressRopeTheta > 0 {
			compressRopeTheta = float32(ds.CompressRopeTheta)
		}
	}

	layerRouted := make([]int64, cfg.NumLayers)
	var routedTotal int64
	if m.expertCheckpoint != nil {
		ids, bytes := m.expertCheckpoint.ExpertLayerBytes()
		for i, id := range ids {
			if id >= 0 && id < cfg.NumLayers {
				layerRouted[id] = bytes[i]
				routedTotal += bytes[i]
			}
		}
	} else if cfg.NumExperts > 0 && len(m.kqw) > 0 {
		matsFn := m.v41HybridExpertMats()
		for l := 0; l < cfg.NumLayers; l++ {
			var lb int64
			for e := 0; e < cfg.NumExperts; e++ {
				w1, w3, w2, merr := matsFn(l, e)
				if merr != nil {
					lb = 0
					break
				}
				lb += int64(len(w1.Raw) + len(w3.Raw) + len(w2.Raw))
			}
			layerRouted[l] = lb
			routedTotal += lb
		}
	}
	layerWindow := make([]int32, cfg.NumLayers)
	layerCompressRatio := make([]int32, cfg.NumLayers)
	layerKVSource := make([]int32, cfg.NumLayers)
	layerHasEngram := make([]int32, cfg.NumLayers)
	kvRoles := v41AttentionRoles(cfg)
	nearestKVSource := -1
	kvSourceCount := 0
	for l := 0; l < cfg.NumLayers; l++ {
		layerWindow[l] = int32(cfg.windowForLayer(l))
		layerKVSource[l] = -1
		if ds != nil {
			if l < len(ds.CompressRatios) && ds.CompressRatios[l] > 0 {
				layerCompressRatio[l] = int32(ds.CompressRatios[l])
			}
			switch kvRoles[l] {
			case V41AttentionRoleKVSource:
				nearestKVSource = l
			case V41AttentionRoleReader:
				if nearestKVSource >= 0 {
					layerKVSource[l] = int32(nearestKVSource)
				}
			}
			for _, el := range ds.EngramLayerIDs {
				if el == l {
					layerHasEngram[l] = 1
					break
				}
			}
		}
		if l >= startLayer && l < endLayer && layerKVSource[l] < 0 {
			kvSourceCount++
		}
	}

	compactNVFP4 := v41DenseCompactNVFP4ForVRAM(freeVRAMBytes)
	hostEmbed := v41HostEmbedForVRAM(freeVRAMBytes)
	kvQuant := v41KVQuantDtypeForVRAM(freeVRAMBytes)
	estNonRouted := v41EstimateNonRoutedDeviceBytesForRange(cfg, startLayer, endLayer, compactNVFP4, hostEmbed, kvSourceCount)
	var nonRoutedBytes int64
	if m.nonEngramCheckpointBytes > routedTotal {
		nonRoutedBytes = m.nonEngramCheckpointBytes - routedTotal
	} else if m.fileWeightBytes > routedTotal {
		adj := m.fileWeightBytes - m.v41ManifestEngramTableBytes()
		if adj > routedTotal {
			nonRoutedBytes = adj - routedTotal
		}
	}
	if isSubRange && nonRoutedBytes > 0 && cfg.NumLayers > 0 {
		nonRoutedBytes = (nonRoutedBytes * int64(ownedLayers)) / int64(cfg.NumLayers)
	}
	if estNonRouted > 0 {
		if compactNVFP4 || nonRoutedBytes == 0 || estNonRouted > nonRoutedBytes {
			nonRoutedBytes = estNonRouted
		}
	} else if nonRoutedBytes == 0 {
		nonRoutedBytes = int64(6200) << 20
		if isSubRange && cfg.NumLayers > 0 {
			nonRoutedBytes = (nonRoutedBytes * int64(ownedLayers)) / int64(cfg.NumLayers)
		}
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if layerRouted[l] == 0 {
			layerRouted[l] = int64(cfg.NumExperts) * int64(cfg.MoEIntermediateSize) * int64(cfg.HiddenSize) * 3 / 4
		}
	}

	maxPrefillTokens := 2048
	headroomBytes := int64(1) << 30
	if cfg.NumLayers >= 40 {
		headroomBytes = int64(1536) << 20
	}
	if freeVRAMBytes > 0 && freeVRAMBytes <= int64(20)<<30 {
		maxPrefillTokens = 512
		headroomBytes = int64(768) << 20
	}
	if v := strings.TrimSpace(os.Getenv("TRANTOR_V41_MAX_PREFILL_TOKENS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 128 && n <= 4096 {
			maxPrefillTokens = n
		}
	}
	if v := strings.TrimSpace(os.Getenv("TRANTOR_V41_VRAM_HEADROOM_MIB")); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n >= 256 {
			headroomBytes = n << 20
		}
	}

	sharedInterSize := cfg.SharedIntermediateSize
	if sharedInterSize <= 0 {
		sharedInterSize = cfg.MoEIntermediateSize
	}
	return compute.CUDAV41EngineConfig{
		NumLayers:          cfg.NumLayers,
		HiddenSize:         cfg.HiddenSize,
		VocabSize:          cfg.VocabSize,
		NumHeads:           cfg.NumHeads,
		HeadDim:            cfg.HeadDim,
		QLoraRank:          cfg.QLoraRank,
		KVLoraRank:         v41KVLoraRank,
		RopeDim:            cfg.QKRopeHeadDim,
		OGroups:            cfg.OGroups,
		OLoraRank:          cfg.OLoraRank,
		IndexHeads:         indexHeads,
		IndexHeadDim:       indexHeadDim,
		IndexTopK:          indexTopK,
		WeightDtype:        compute.CUDAV41DtypeBF16,
		KVQuantDtype:       kvQuant,
		NumExperts:         cfg.NumExperts,
		TopK:               cfg.NumExpertsPerTok,
		MoEInterSize:       cfg.MoEIntermediateSize,
		SharedInterSize:    sharedInterSize,
		HCMult:             hcMult,
		HCSinkhornIters:    hcIters,
		HCEps:              hcEps,
		RMSNormEps:         float32(cfg.RMSNormEps),
		RopeTheta:          ropeTheta,
		CompressRopeTheta:  compressRopeTheta,
		LogitScale:         float32(cfg.LogitScale),
		RouteScale:         routeScale,
		MaxSeqLen:          4096,
		MaxPrefillTokens:   maxPrefillTokens,
		StartLayer:         startLayer,
		EndLayer:           endLayer,
		VRAMBudgetBytes:    freeVRAMBytes,
		VRAMHeadroomBytes:  headroomBytes,
		NonRoutedBytes:     nonRoutedBytes,
		LayerRoutedBytes:   layerRouted,
		LayerWindow:        layerWindow,
		LayerCompressRatio: layerCompressRatio,
		LayerKVSource:      layerKVSource,
		LayerHasEngram:     layerHasEngram,
	}, nil
}

func (m *Model) V41CUDAEnginePlan(freeVRAMBytes int64) (compute.CUDAV41EnginePlan, error) {
	if m == nil {
		return compute.CUDAV41EnginePlan{}, fmt.Errorf("model: config is not DeepSeek V4.1")
	}
	return m.V41CUDAEnginePlanForRange(freeVRAMBytes, 0, m.Cfg.NumLayers)
}

func (m *Model) V41CUDAEnginePlanForRange(freeVRAMBytes int64, startLayer, endLayer int) (compute.CUDAV41EnginePlan, error) {
	ecfg, err := m.buildV41CUDAEngineConfigForRange(freeVRAMBytes, startLayer, endLayer)
	if err != nil {
		return compute.CUDAV41EnginePlan{}, err
	}
	return compute.PlanCUDAV41StaticVRAM(ecfg, freeVRAMBytes), nil
}

func v41Float32sToBytes(src []float32) []byte {
	if len(src) == 0 {
		return nil
	}
	out := make([]byte, len(src)*4)
	for i, v := range src {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func v41ParallelRows(rows int, fn func(lo, hi int)) {
	if rows <= 0 {
		return
	}
	workers := runtime.GOMAXPROCS(0)
	if workers < 2 || rows < 4 {
		fn(0, rows)
		return
	}
	if workers > rows {
		workers = rows
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		lo := (rows * w) / workers
		hi := (rows * (w + 1)) / workers
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}

func v41Float32sToBF16BytesInto(dst []byte, src []float32) {
	for i, v := range src {
		bits := math.Float32bits(v)
		bits += 0x7fff + ((bits >> 16) & 1)
		binary.LittleEndian.PutUint16(dst[i*2:], uint16(bits>>16))
	}
}

func v41Float32sToBF16Bytes(src []float32) []byte {
	if len(src) == 0 {
		return nil
	}
	out := make([]byte, len(src)*2)
	if len(src) >= 1<<18 {
		v41ParallelRows(len(src), func(lo, hi int) {
			v41Float32sToBF16BytesInto(out[lo*2:hi*2], src[lo:hi])
		})
		return out
	}
	v41Float32sToBF16BytesInto(out, src)
	return out
}

func (m *Model) v41EngineExtractTensorF32(name string) (data []float32, rows, cols int, ok bool) {
	if m == nil || name == "" {
		return nil, 0, 0, false
	}
	if meta, has := m.manifest[name]; has {
		rows, cols = 1, meta.Nbytes/4
		if len(meta.Shape) >= 2 {
			rows, cols = meta.Shape[0], meta.Shape[1]
		} else if len(meta.Shape) == 1 {
			rows, cols = 1, meta.Shape[0]
		}
		return m.tensor(name), rows, cols, true
	}
	if qt := m.q8w[name]; qt != nil {
		out := make([]float32, qt.out*qt.in)
		dequantRows := func(lo, hi int) {
			for r := lo; r < hi; r++ {
				for b := 0; b < qt.nblk; b++ {
					d := qt.d[r*qt.nblk+b]
					base := r*qt.in + b*qBlk
					for i := 0; i < qBlk && b*qBlk+i < qt.in; i++ {
						out[base+i] = float32(qt.q[base+i]) * d
					}
				}
			}
		}
		if qt.out*qt.in >= 1<<16 {
			v41ParallelRows(qt.out, dequantRows)
		} else {
			dequantRows(0, qt.out)
		}
		return out, qt.out, qt.in, true
	}
	if qt := m.q4kw[name]; qt != nil {
		raw, err := qt.materializeRaw()
		if err != nil || len(raw) == 0 {
			return nil, 0, 0, false
		}
		out := make([]float32, qt.out*qt.in)
		blocksPerRow := qt.in / 256
		dequantRows := func(lo, hi int) {
			for r := lo; r < hi; r++ {
				for b := 0; b < blocksPerRow; b++ {
					off := (r*blocksPerRow + b) * q4kBlockBytes
					q4kDequantSuperBlock(out[r*qt.in+b*256:], raw[off:off+q4kBlockBytes])
				}
			}
		}
		if qt.out*qt.in >= 1<<16 {
			v41ParallelRows(qt.out, dequantRows)
		} else {
			dequantRows(0, qt.out)
		}
		return out, qt.out, qt.in, true
	}
	if qt := m.kqw[name]; qt != nil {
		raw, err := qt.materializeRaw()
		if err != nil || len(raw) == 0 {
			return nil, 0, 0, false
		}
		out := make([]float32, qt.out*qt.in)
		bb := qt.kind.blockBytes()
		bs := qt.kind.blockWeights()
		blocksPerRow := qt.in / bs
		dequantRows := func(lo, hi int) {
			for r := lo; r < hi; r++ {
				for b := 0; b < blocksPerRow; b++ {
					off := (r*blocksPerRow + b) * bb
					kQuantDequantSuperBlock(out[r*qt.in+b*bs:], raw[off:off+bb], qt.kind)
				}
			}
		}
		if qt.out*qt.in >= 1<<16 {
			v41ParallelRows(qt.out, dequantRows)
		} else {
			dequantRows(0, qt.out)
		}
		return out, qt.out, qt.in, true
	}
	return nil, 0, 0, false
}

func (m *Model) v41EngineExtractEmbedBF16() (data []byte, rows, cols int, ok bool) {
	if m.Q2KEmbedding != nil {
		vocab := m.Q2KEmbedding.Vocab()
		dim := m.Q2KEmbedding.Hidden()
		out := make([]byte, vocab*dim*2)
		var failed atomic.Bool
		v41ParallelRows(vocab, func(lo, hi int) {
			rowBuf := make([]float32, dim)
			for r := lo; r < hi; r++ {
				if failed.Load() {
					return
				}
				if err := m.Q2KEmbedding.GatherRow(r, rowBuf, 1.0); err != nil {
					failed.Store(true)
					return
				}
				v41Float32sToBF16BytesInto(out[r*dim*2:(r+1)*dim*2], rowBuf)
			}
		})
		if failed.Load() {
			return nil, 0, 0, false
		}
		return out, vocab, dim, true
	}
	if f32, r, c, found := m.v41EngineExtractTensorF32("model.embed_tokens.weight"); found {
		return v41Float32sToBF16Bytes(f32), r, c, true
	}
	return nil, 0, 0, false
}

func v41EngineHostDtype(f hostiq.Format) (int, bool) {
	switch f {
	case hostiq.IQ2XXS:
		return compute.CUDAV41DtypeIQ2XXS, true
	case hostiq.IQ2XS:
		return compute.CUDAV41DtypeIQ2XS, true
	case hostiq.IQ1M:
		return compute.CUDAV41DtypeIQ1M, true
	case hostiq.Q2K:
		return compute.CUDAV41DtypeQ2K, true
	default:
		return 0, false
	}
}

func v41EngineHostFormat(f hostiq.Format) (int, bool) {
	switch f {
	case hostiq.IQ2XXS:
		return 0, true
	case hostiq.IQ2XS:
		return 1, true
	case hostiq.IQ1M:
		return 2, true
	case hostiq.Q2K:
		return 3, true
	default:
		return 0, false
	}
}

func v41OffloadGGUFToCUDADtype(t v41offload.GGUFTensorType) (int, bool) {
	switch t {
	case v41offload.GGUFTensorIQ2_XXS:
		return compute.CUDAV41DtypeIQ2XXS, true
	case v41offload.GGUFTensorIQ2_XS:
		return compute.CUDAV41DtypeIQ2XS, true
	case v41offload.GGUFTensorIQ1_M:
		return compute.CUDAV41DtypeIQ1M, true
	case v41offload.GGUFTensorQ2_K:
		return compute.CUDAV41DtypeQ2K, true
	default:
		return 0, false
	}
}

func v41OffloadGGUFToHostFormat(t v41offload.GGUFTensorType) (int, bool) {
	switch t {
	case v41offload.GGUFTensorIQ2_XXS:
		return 0, true
	case v41offload.GGUFTensorIQ2_XS:
		return 1, true
	case v41offload.GGUFTensorIQ1_M:
		return 2, true
	case v41offload.GGUFTensorQ2_K:
		return 3, true
	default:
		return 0, false
	}
}

func v41OffloadMode(residentLayers, totalLayers int) (enabled, forced bool) {
	if v := strings.ToLower(strings.TrimSpace(os.Getenv(V41OffloadEnvVar))); v != "" {
		switch v {
		case "0", "off", "false", "no":
			return false, false
		case "1", "on", "true", "yes":
			return true, true
		}
	}
	// Opt-in until the Aegis RTX 5080 live parity/bench receipt lands (#14774).
	return false, false
}

func v41OffloadL1Budgets(freeForL1 int64) (arenaCap, maxBudget int64) {
	maxBudget = v41offload.DefaultAegisL1MaxBytes
	arenaCap = freeForL1
	if v := strings.TrimSpace(os.Getenv(V41OffloadL1GiBEnvVar)); v != "" {
		if n, err := strconv.ParseFloat(v, 64); err == nil && n > 0 {
			req := int64(n * float64(v41offload.GiB))
			if req < arenaCap {
				arenaCap = req
			}
			if req > maxBudget {
				maxBudget = req
			}
		}
	}
	if arenaCap > maxBudget {
		arenaCap = maxBudget
	}
	return arenaCap, maxBudget
}

func v41OffloadL2BudgetBytes() int64 {
	budget := int64(10) * v41offload.GiB
	if v := strings.TrimSpace(os.Getenv(V41OffloadL2GiBEnvVar)); v != "" {
		if n, err := strconv.ParseFloat(v, 64); err == nil && n > 0 {
			budget = int64(n * float64(v41offload.GiB))
		}
	}
	if budget > v41offload.DefaultAegisL2MaxBytes {
		budget = v41offload.DefaultAegisL2MaxBytes
	}
	return budget
}

func v41OffloadPromoteThreshold() uint32 {
	if v := strings.TrimSpace(os.Getenv(V41OffloadPromoteThresholdEnvVar)); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return uint32(n)
		}
	}
	return 4
}

func (m *Model) v41OffloadShardPaths() []string {
	if v := strings.TrimSpace(os.Getenv("TRANTOR_V41_OFFLOAD_SHARDS")); v != "" {
		var out []string
		for _, p := range strings.Split(v, ",") {
			if p = strings.TrimSpace(p); p != "" {
				out = append(out, p)
			}
		}
		if len(out) > 0 {
			return out
		}
	}
	if entry := strings.TrimSpace(os.Getenv("TRANTOR_V41_OFFLOAD_GGUF")); entry != "" {
		if paths, err := v41offload.DiscoverGGUFShardPaths(entry); err == nil && len(paths) > 0 {
			return paths
		}
		return []string{entry}
	}
	if m == nil || m.expertCheckpoint == nil {
		return nil
	}
	type namedReader interface{ Name() string }
	seen := make(map[string]struct{})
	var rawPaths []string
	for _, sh := range m.expertCheckpoint.shards {
		if sh == nil || sh.r == nil {
			continue
		}
		if nr, ok := sh.r.(namedReader); ok {
			p := strings.TrimSpace(nr.Name())
			if p != "" {
				if _, dup := seen[p]; !dup {
					seen[p] = struct{}{}
					rawPaths = append(rawPaths, p)
				}
			}
		}
	}
	if len(rawPaths) == 0 {
		for i := 1; i < len(os.Args); i++ {
			arg := os.Args[i]
			var cand string
			if arg == "--gguf" && i+1 < len(os.Args) {
				cand = strings.TrimSpace(os.Args[i+1])
			} else if strings.HasPrefix(arg, "--gguf=") {
				cand = strings.TrimSpace(strings.TrimPrefix(arg, "--gguf="))
			}
			if cand != "" {
				if paths, err := v41offload.DiscoverGGUFShardPaths(cand); err == nil && len(paths) > 0 {
					return paths
				}
				return []string{cand}
			}
		}
		return nil
	}
	if discovered, err := v41offload.DiscoverGGUFShardPaths(rawPaths[0]); err == nil && len(discovered) >= len(rawPaths) {
		return discovered
	}
	return rawPaths
}

func (m *Model) V41OffloadTelemetry() (v41offload.ControllerTelemetry, bool) {
	if m == nil || m.v41CUDAEngine == nil || m.v41CUDAEngine.offloadCtrl == nil {
		return v41offload.ControllerTelemetry{}, false
	}
	return m.v41CUDAEngine.offloadCtrl.Telemetry(), true
}

func (m *Model) InstallV41CUDAEngine(freeVRAMBytes int64) (compute.CUDAV41EnginePlan, bool, error) {
	if m == nil {
		return compute.CUDAV41EnginePlan{}, false, nil
	}
	return m.InstallV41CUDAEngineWithRange(freeVRAMBytes, 0, m.Cfg.NumLayers)
}

func (m *Model) InstallV41CUDAEngineWithRange(freeVRAMBytes int64, startLayer, endLayer int) (compute.CUDAV41EnginePlan, bool, error) {
	if !V41CUDAEngineEnabled() {
		return compute.CUDAV41EnginePlan{}, false, nil
	}
	ecfg, err := m.buildV41CUDAEngineConfigForRange(freeVRAMBytes, startLayer, endLayer)
	if err != nil {
		return compute.CUDAV41EnginePlan{}, false, err
	}
	startLayer, endLayer = ecfg.EffectiveLayerRange()
	ownsEmbed := startLayer == 0
	ownsHead := endLayer == m.Cfg.NumLayers
	ecfg.DeferRoutedAlloc = true
	if wantOffload, _ := v41OffloadMode(0, m.Cfg.NumLayers); wantOffload {
		ecfg.SkipPrefillStage = true
	}
	plan := compute.PlanCUDAV41StaticVRAM(ecfg, freeVRAMBytes)
	eng, err := compute.NewCUDAV41Engine(ecfg)
	if err != nil {
		return plan, false, err
	}
	if stats, serr := eng.Stats(); serr == nil {
		plan.ResidentMoELayers = stats.ResidentMoELayers
		for l := 0; l < len(plan.ResidentLayers); l++ {
			plan.ResidentLayers[l] = l >= startLayer && l < startLayer+stats.ResidentMoELayers && l < endLayer
		}
		var l24, l25 int64
		if len(ecfg.LayerRoutedBytes) > 25 {
			l24, l25 = ecfg.LayerRoutedBytes[24], ecfg.LayerRoutedBytes[25]
		}
		fmt.Fprintf(os.Stderr, "trantor serve: v41 cuda engine created: layers=[%d,%d) resident=%d/%d vram_used=%.2fGiB routed=%.2fGiB layer24=%d layer25=%d\n",
			startLayer, endLayer, stats.ResidentMoELayers, stats.NumLayers,
			float64(stats.VRAMUsedBytes)/(1<<30), float64(stats.RoutedResidentBytes)/(1<<30),
			l24, l25)
	}
	st := &v41CUDAEngineState{
		eng:  eng,
		plan: plan,
	}
	cleanup := func() {
		if st.offloadCtrl != nil {
			v41offload.UnregisterActiveController(st.offloadCtrl)
			_ = st.offloadCtrl.Close()
			st.offloadCtrl = nil
		}
		_ = eng.Close()
		st.pinner.Unpin()
	}

	compactNVFP4 := v41DenseCompactNVFP4ForVRAM(freeVRAMBytes)
	hostEmbed := v41HostEmbedForVRAM(freeVRAMBytes)
	uploadSlotWithFP4 := func(layer int, slot string, asBF16 bool, allowFP4 bool, names ...string) (int, int, bool, error) {
		for _, name := range names {
			if f32, rows, cols, ok := m.v41EngineExtractTensorF32(name); ok {
				if allowFP4 && compactNVFP4 && rows > 0 && cols > 0 && cols%16 == 0 && len(f32) == rows*cols {
					packed, scales, ts := compute.QuantizeNVFP4Rows(f32, rows, cols)
					scaleBuf := make([]byte, len(scales)+4)
					copy(scaleBuf, scales)
					binary.LittleEndian.PutUint32(scaleBuf[len(scales):], math.Float32bits(ts))
					if err := eng.UploadNamedTensor(layer, slot, packed, scaleBuf, compute.CUDAV41DtypeMXFP4, rows, cols); err != nil {
						return 0, 0, false, err
					}
					return rows, cols, true, nil
				}
				var payload []byte
				dtype := compute.CUDAV41DtypeF32
				if asBF16 {
					payload = v41Float32sToBF16Bytes(f32)
					dtype = compute.CUDAV41DtypeBF16
				} else {
					payload = v41Float32sToBytes(f32)
				}
				if err := eng.UploadNamedTensor(layer, slot, payload, nil, dtype, rows, cols); err != nil {
					return 0, 0, false, err
				}
				return rows, cols, true, nil
			}
		}
		if layer >= 0 && layer < 3 && os.Getenv("TRANTOR_V41_DEBUG_NORM") == "1" {
			fmt.Fprintf(os.Stderr, "trantor v41 debug: layer %d missing slot %s (%v)\n", layer, slot, names)
		}
		return 0, 0, false, nil
	}
	uploadSlot := func(layer int, slot string, asBF16 bool, names ...string) (int, int, bool, error) {
		return uploadSlotWithFP4(layer, slot, asBF16, false, names...)
	}

	if ownsEmbed {
		if emb, rows, cols, ok := m.v41EngineExtractEmbedBF16(); ok {
			if hostEmbed {
				hostEmb := emb
				if err := eng.RegisterEmbedGather(func(tokenIDs []int32, outRows []float32) error {
					for t, tok := range tokenIDs {
						dst := outRows[t*cols : (t+1)*cols]
						if int(tok) < 0 || int(tok) >= rows {
							clear(dst)
							continue
						}
						base := int(tok) * cols * 2
						for d := 0; d < cols; d++ {
							u := uint32(binary.LittleEndian.Uint16(hostEmb[base+d*2:])) << 16
							dst[d] = math.Float32frombits(u)
						}
					}
					return nil
				}); err != nil {
					cleanup()
					return plan, false, err
				}
			} else if err := eng.UploadNamedTensor(-1, "embed_w", emb, nil, compute.CUDAV41DtypeBF16, rows, cols); err != nil {
				cleanup()
				return plan, false, err
			}
		}
	}
	if ownsHead {
		if _, _, _, err := uploadSlot(-1, "final_norm_w", false, "model.norm.weight"); err != nil {
			cleanup()
			return plan, false, err
		}
		if _, _, _, err := uploadSlotWithFP4(-1, "head_w", true, compactNVFP4, "lm_head.weight", "model.embed_tokens.weight"); err != nil {
			cleanup()
			return plan, false, err
		}
	}

	type preparedTensor struct {
		slot     string
		payload  []byte
		scaleBuf []byte
		dtype    int
		rows     int
		cols     int
	}
	prepareLayer := func(l int) ([]preparedTensor, error) {
		var out []preparedTensor
		prepSlot := func(slot string, asBF16 bool, allowFP4 bool, names ...string) {
			for _, name := range names {
				if f32, rows, cols, ok := m.v41EngineExtractTensorF32(name); ok {
					if allowFP4 && compactNVFP4 && rows > 0 && cols > 0 && cols%16 == 0 && len(f32) == rows*cols {
						packed, scales, ts := compute.QuantizeNVFP4Rows(f32, rows, cols)
						scaleBuf := make([]byte, len(scales)+4)
						copy(scaleBuf, scales)
						binary.LittleEndian.PutUint32(scaleBuf[len(scales):], math.Float32bits(ts))
						out = append(out, preparedTensor{slot: slot, payload: packed, scaleBuf: scaleBuf, dtype: compute.CUDAV41DtypeMXFP4, rows: rows, cols: cols})
						return
					}
					var payload []byte
					dtype := compute.CUDAV41DtypeF32
					if asBF16 {
						payload = v41Float32sToBF16Bytes(f32)
						dtype = compute.CUDAV41DtypeBF16
					} else {
						payload = v41Float32sToBytes(f32)
					}
					out = append(out, preparedTensor{slot: slot, payload: payload, dtype: dtype, rows: rows, cols: cols})
					return
				}
			}
			if l < 3 && os.Getenv("TRANTOR_V41_DEBUG_NORM") == "1" {
				fmt.Fprintf(os.Stderr, "trantor v41 debug: layer %d missing slot %s (%v)\n", l, slot, names)
			}
		}
		prepSlot("attn_norm", false, false, layerName(l, "attn_norm.weight"))
		prepSlot("ffn_norm", false, false, layerName(l, "ffn_norm.weight"))
		prepSlot("q_norm", false, false, layerName(l, "attn.wq_a_norm.weight"))
		prepSlot("kv_norm", false, false, layerName(l, "attn.kv_norm.weight"))
		prepSlot("attn_sink", false, false, layerName(l, "attn.sink"), layerName(l, "attn.sink.weight"))
		for _, pair := range []struct {
			slot     string
			name     string
			allowFP4 bool
		}{
			{"wq_a", "attn.wq_a.weight", true},
			{"wq_b", "attn.wq_b.weight", true},
			{"wkv", "attn.wkv.weight", true},
			{"wo_a", "attn.wo_a.weight", true},
			{"wo_b", "attn.wo_b.weight", true},
			{"idx_wq_b", "indexer.wq_b.weight", false},
			{"idx_wk", "indexer.wk.weight", false},
			{"idx_weights_proj", "indexer.weights_proj.weight", false},
			{"comp_wkv", "attn.compressor.wkv.weight", false},
			{"comp_score_w", "attn.compressor.wgate.weight", false},
			{"router_w", "ffn.gate.weight", false},
			{"shared_w1", "ffn.shared_experts.w1.weight", true},
			{"shared_w3", "ffn.shared_experts.w3.weight", true},
			{"shared_w2", "ffn.shared_experts.w2.weight", true},
		} {
			prepSlot(pair.slot, true, pair.allowFP4, layerName(l, pair.name))
		}
		for _, pair := range []struct {
			slot string
			name string
		}{
			{"idx_k_norm", "indexer.k_norm.weight"},
			{"comp_norm", "attn.compressor.norm.weight"},
			{"router_bias", "ffn.gate.e_score_correction_bias"},
			{"mhc_scale", "mhc.scale"},
			{"mhc_base", "mhc.base"},
			{"mhc_ffn_scale", "mhc.ffn_scale"},
			{"mhc_ffn_base", "mhc.ffn_base"},
		} {
			prepSlot(pair.slot, false, false, layerName(l, pair.name))
		}
		for _, mhcPair := range []struct {
			slot  string
			names []string
		}{
			{"mhc_mixes", []string{layerName(l, "mhc.mixes.weight"), layerName(l, "mhc.attn_mixes.weight")}},
			{"mhc_ffn_mixes", []string{layerName(l, "mhc.ffn_mixes.weight")}},
		} {
			found := false
			for _, name := range mhcPair.names {
				if f32, rows, cols, ok := m.v41EngineExtractTensorF32(name); ok {
					if rows == 4*m.Cfg.HiddenSize && cols == 24 {
						trans := make([]float32, len(f32))
						for r := 0; r < rows; r++ {
							for c := 0; c < cols; c++ {
								trans[c*rows+r] = f32[r*cols+c]
							}
						}
						f32 = trans
						rows, cols = cols, rows
					}
					out = append(out, preparedTensor{slot: mhcPair.slot, payload: v41Float32sToBF16Bytes(f32), dtype: compute.CUDAV41DtypeBF16, rows: rows, cols: cols})
					found = true
					break
				}
			}
			if !found && l < 3 && os.Getenv("TRANTOR_V41_DEBUG_NORM") == "1" {
				fmt.Fprintf(os.Stderr, "trantor v41 debug: layer %d missing slot %s (%v)\n", l, mhcPair.slot, mhcPair.names)
			}
		}
		return out, nil
	}

	const prepWin = 4
	for base := startLayer; base < endLayer; base += prepWin {
		end := min(base+prepWin, endLayer)
		winLen := end - base
		prepared := make([][]preparedTensor, winLen)
		var prepErr error
		var prepErrOnce sync.Once
		var wg sync.WaitGroup
		wg.Add(winLen)
		for i := 0; i < winLen; i++ {
			go func(idx, l int) {
				defer wg.Done()
				pts, err := prepareLayer(l)
				if err != nil {
					prepErrOnce.Do(func() { prepErr = err })
					return
				}
				prepared[idx] = pts
			}(i, base+i)
		}
		wg.Wait()
		if prepErr != nil {
			cleanup()
			return plan, false, prepErr
		}
		for i := 0; i < winLen; i++ {
			l := base + i
			for _, pt := range prepared[i] {
				if err := eng.UploadNamedTensor(l, pt.slot, pt.payload, pt.scaleBuf, pt.dtype, pt.rows, pt.cols); err != nil {
					cleanup()
					return plan, false, err
				}
			}
			prepared[i] = nil
		}
	}

	wantOffload, forcedOffload := v41OffloadMode(plan.ResidentMoELayers, m.Cfg.NumLayers)
	var offloadShardPaths []string
	if wantOffload && m.Cfg.NumExperts > 0 {
		offloadShardPaths = m.v41OffloadShardPaths()
		if len(offloadShardPaths) == 0 && forcedOffload {
			cleanup()
			return plan, false, fmt.Errorf("cuda v41 engine: %s=1 requested but no GGUF shard paths available", V41OffloadEnvVar)
		}
	}
	useTieredOffload := wantOffload && len(offloadShardPaths) > 0

	if useTieredOffload {
		cat, cerr := v41offload.OpenGGUFShardCatalogPathsWithOptions(offloadShardPaths, v41offload.CatalogOptions{
			RequireEngram: false,
		})
		if cerr != nil {
			if forcedOffload {
				cleanup()
				return plan, false, fmt.Errorf("cuda v41 engine: open offload catalog: %w", cerr)
			}
			fmt.Fprintf(os.Stderr, "trantor serve: v41 tiered offload catalog unavailable (%v), falling back to legacy hostiq\n", cerr)
			useTieredOffload = false
		} else {
			slotBytes := cat.MaxExpertBytes()
			l1Headroom := ecfg.VRAMHeadroomBytes
			if minHeadroom := int64(2) * v41offload.GiB; l1Headroom < minHeadroom {
				l1Headroom = minHeadroom
			}
			var freeForL1 int64
			if stats, serr := eng.Stats(); serr == nil {
				freeForL1 = stats.VRAMFreeBytes - l1Headroom
			} else {
				freeForL1 = freeVRAMBytes - ecfg.NonRoutedBytes - l1Headroom
			}
			freeForL1, l1MaxBudget := v41OffloadL1Budgets(freeForL1)
			if slotBytes <= 0 || freeForL1 < slotBytes {
				if forcedOffload {
					cleanup()
					return plan, false, fmt.Errorf("cuda v41 engine: insufficient VRAM for L1 arena (free=%d slot=%d)", freeForL1, slotBytes)
				}
				useTieredOffload = false
			} else {
				l1Slots := freeForL1 / slotBytes
				l1ArenaBytes := l1Slots * slotBytes
				if err := eng.AllocL1Arena(l1ArenaBytes, slotBytes); err != nil {
					if forcedOffload {
						cleanup()
						return plan, false, err
					}
					fmt.Fprintf(os.Stderr, "trantor serve: v41 L1 arena alloc failed (%v), falling back to legacy hostiq\n", err)
					useTieredOffload = false
				} else {
					l2Budget := v41OffloadL2BudgetBytes()
					ctrl, terr := v41offload.NewTieredExpertController(v41offload.TieredExpertControllerConfig{
						Catalog:           cat,
						L1BudgetBytes:     l1ArenaBytes,
						L1MaxBudgetBytes:  l1MaxBudget,
						L2BudgetBytes:     l2Budget,
						L2MaxBudgetBytes:  v41offload.DefaultAegisL2MaxBytes,
						EngramBudgetBytes: v41offload.DefaultEngramCacheBytes,
						EngramMaxBytes:    v41offload.DefaultEngramCacheBytes,
						SplitConfig: v41offload.SplitPlannerConfig{
							PromoteThreshold:    v41OffloadPromoteThreshold(),
							MaxPromotesPerLayer: 2,
						},
						NVMeQueueDepth:  v41offload.DefaultL3QueueDepth,
						PrefetchQueue:   32,
						PrefetchWorkers: 4,
						RequireDirectIO: true,
						AllowFallback:   true,
						AsyncL1Promote:  strings.TrimSpace(os.Getenv("TRANTOR_V41_OFFLOAD_ASYNC_PROMOTE")) == "1",
					})
					if terr != nil {
						if forcedOffload {
							cleanup()
							return plan, false, fmt.Errorf("cuda v41 engine: tiered controller: %w", terr)
						}
						fmt.Fprintf(os.Stderr, "trantor serve: v41 tiered controller init failed (%v), falling back to legacy hostiq\n", terr)
						useTieredOffload = false
					} else {
						hostIQWorkers := runtime.GOMAXPROCS(0)
						if v := strings.TrimSpace(os.Getenv("TRANTOR_V41_HOSTIQ_WORKERS")); v != "" {
							if n, err := strconv.Atoi(v); err == nil && n > 0 {
								hostIQWorkers = n
							}
						}
						if err := eng.EnableHostIQ(hostIQWorkers, float32(m.Cfg.SwigluLimit)); err != nil {
							_ = ctrl.Close()
							cleanup()
							return plan, false, err
						}
						st.offloadCtrl = ctrl
						v41offload.RegisterActiveController(ctrl)
						st.lastLayerExperts = make([][]int32, m.Cfg.NumLayers)
						if err := eng.RegisterTieredMoE(func(layer, numTokens, topK int, topkIDs []int32, topkWts []float32) (bool, bool, error) {
							type expertTokGroup struct {
								indices []int32
								weights []float32
							}
							byExpert := make(map[int32]*expertTokGroup, topK*2)
							tokenBatches := make([]v41offload.TokenExpertBatch, numTokens)
							for t := 0; t < numTokens; t++ {
								base := t * topK
								rowIDs := topkIDs[base : base+topK]
								tokenBatches[t] = v41offload.TokenExpertBatch{
									TokenIdx: t,
									Experts:  rowIDs,
								}
								for k := 0; k < topK; k++ {
									eid := rowIDs[k]
									wt := topkWts[base+k]
									grp := byExpert[eid]
									if grp == nil {
										grp = &expertTokGroup{
											indices: make([]int32, 0, 2),
											weights: make([]float32, 0, 2),
										}
										byExpert[eid] = grp
									}
									grp.indices = append(grp.indices, int32(t))
									grp.weights = append(grp.weights, wt)
								}
							}

							var hasGPU, hasCPU atomic.Bool
							err := ctrl.ExecuteMoELayer(context.Background(), int32(layer), nil, tokenBatches, v41offload.MoELayerCallbacks{
								UploadL2ToL1: func(_ context.Context, _ int32, deviceOffset int64, payload v41offload.ExpertPayload) error {
									return eng.UploadL1Slot(deviceOffset, payload.Packed)
								},
								RunL1GPU: func(_ context.Context, ref v41offload.ExpertSlotRef, _ []int) error {
									grp := byExpert[ref.Key.ExpertID]
									if grp == nil || len(grp.indices) == 0 {
										return nil
									}
									meta, ok := cat.Expert(ref.Key)
									if !ok {
										return fmt.Errorf("cuda v41 tiered: missing catalog meta for %+v", ref.Key)
									}
									dt1, ok1 := v41OffloadGGUFToCUDADtype(meta.Gate.Type)
									dt3, ok3 := v41OffloadGGUFToCUDADtype(meta.Up.Type)
									dt2, ok2 := v41OffloadGGUFToCUDADtype(meta.Down.Type)
									if !ok1 || !ok3 || !ok2 {
										return fmt.Errorf("cuda v41 tiered: unsupported L1 expert dtype %v/%v/%v", meta.Gate.Type, meta.Up.Type, meta.Down.Type)
									}
									hasGPU.Store(true)
									return eng.RunL1Expert(
										ref.DeviceOffset+meta.GatePackOffset,
										ref.DeviceOffset+meta.UpPackOffset,
										ref.DeviceOffset+meta.DownPackOffset,
										dt1, dt3, dt2,
										grp.indices, grp.weights,
									)
								},
								RunL2CPU: func(_ context.Context, ref v41offload.ExpertSlotRef, payload v41offload.ExpertPayload, _ []int) error {
									grp := byExpert[ref.Key.ExpertID]
									if grp == nil || len(grp.indices) == 0 {
										return nil
									}
									f1, ok1 := v41OffloadGGUFToHostFormat(payload.Meta.Gate.Type)
									f3, ok3 := v41OffloadGGUFToHostFormat(payload.Meta.Up.Type)
									f2, ok2 := v41OffloadGGUFToHostFormat(payload.Meta.Down.Type)
									if !ok1 || !ok3 || !ok2 {
										return fmt.Errorf("cuda v41 tiered: unsupported L2 hostiq dtype %v/%v/%v", payload.Meta.Gate.Type, payload.Meta.Up.Type, payload.Meta.Down.Type)
									}
									hasCPU.Store(true)
									return eng.RunHostIQExpert(
										payload.GateRaw, payload.UpRaw, payload.DownRaw,
										f1, f3, f2,
										payload.Meta.Gate.RowBytes, payload.Meta.Up.RowBytes, payload.Meta.Down.RowBytes,
										grp.indices, grp.weights,
									)
								},
								PredictNextLayer: func(curLayer int32) (int32, []int32) {
									next := int(curLayer) + 1
									if next < startLayer || next >= endLayer || next >= len(st.lastLayerExperts) {
										return -1, nil
									}
									st.lastExpertsMu.RLock()
									prev := st.lastLayerExperts[next]
									if len(prev) == 0 {
										st.lastExpertsMu.RUnlock()
										return -1, nil
									}
									cp := make([]int32, len(prev))
									copy(cp, prev)
									st.lastExpertsMu.RUnlock()
									return int32(next), cp
								},
							})
							if err != nil {
								return false, false, err
							}
							if layer >= 0 && layer < len(st.lastLayerExperts) && numTokens > 0 {
								lastBase := (numTokens - 1) * topK
								st.lastExpertsMu.Lock()
								st.lastLayerExperts[layer] = append(st.lastLayerExperts[layer][:0], topkIDs[lastBase:lastBase+topK]...)
								st.lastExpertsMu.Unlock()
							}
							ownedCount := uint64(endLayer - startLayer)
							if ownedCount == 0 {
								ownedCount = 1
							}
							if layer == endLayer-1 && os.Getenv("TRANTOR_V41_OFFLOAD_TELEMETRY") == "1" {
								tel := ctrl.Telemetry()
								if (tel.LayersExecuted/ownedCount)%16 == 0 {
									fmt.Fprintf(os.Stderr, "trantor serve: v41 offload telemetry: stage_layers=[%d,%d) layers=%d l1_hits=%d l2_gpu=%d l2_cpu=%d l3_nvme=%d nvme_mib=%.1f engram_hits=%d engram_nvme=%d prefetch=%d\n",
										startLayer, endLayer, tel.LayersExecuted, tel.L1Hits, tel.L2GPUHits, tel.L2CPUHits, tel.L3NVMeReads,
										float64(tel.NVMeBytes)/(1<<20), tel.EngramHits, tel.EngramNVMeReads, tel.PrefetchEnqueued)
								}
							}
							return hasGPU.Load(), hasCPU.Load(), nil
						}); err != nil {
							cleanup()
							return plan, false, err
						}
						plan.ResidentMoELayers = 0
						for l := range plan.ResidentLayers {
							plan.ResidentLayers[l] = false
						}
						fmt.Fprintf(os.Stderr, "trantor serve: v41 3-tier offload active: l1_arena=%.2fGiB (%d slots x %.2fMiB) l2_cap=%.2fGiB engram_lru=256MiB direct_io=%v shards=%d\n",
							float64(l1ArenaBytes)/(1<<30), l1Slots, float64(slotBytes)/(1<<20),
							float64(l2Budget)/(1<<30), ctrl.Telemetry().DirectIOActive, len(cat.ShardPaths))
					}
				}
			}
		}
	}

	if !useTieredOffload {
		if err := eng.AllocateRouted(); err != nil {
			cleanup()
			return plan, false, err
		}
		if stats, serr := eng.Stats(); serr == nil {
			plan.ResidentMoELayers = stats.ResidentMoELayers
			for l := 0; l < len(plan.ResidentLayers); l++ {
				plan.ResidentLayers[l] = l >= startLayer && l < startLayer+stats.ResidentMoELayers && l < endLayer
			}
		}
	}

	if !useTieredOffload && m.Cfg.NumExperts > 0 && (m.expertCheckpoint != nil || len(m.kqw) > 0) {
		matsFn := m.v41HybridExpertMats()
		E := m.Cfg.NumExperts
		hasHostLayer := false
		type routedSlabJob struct {
			layer       int
			slab        []byte
			expertDtype int
			err         error
		}
		slabCh := make(chan routedSlabJob, 2)
		go func() {
			defer close(slabCh)
			for l := startLayer; l < endLayer; l++ {
				if !(l < len(plan.ResidentLayers) && plan.ResidentLayers[l]) {
					continue
				}
				w1List := make([][]byte, E)
				w3List := make([][]byte, E)
				w2List := make([][]byte, E)
				w1Off := make([]int, E)
				w3Off := make([]int, E)
				w2Off := make([]int, E)
				var slabBytes int
				var expertDtype int
				var err error
				for e := 0; e < E; e++ {
					w1, w3, w2, merr := matsFn(l, e)
					if merr != nil {
						err = merr
						break
					}
					if e == 0 {
						dt1, ok1 := v41EngineHostDtype(w1.Format)
						dt3, ok3 := v41EngineHostDtype(w3.Format)
						dt2, ok2 := v41EngineHostDtype(w2.Format)
						if !ok1 || !ok3 || !ok2 {
							err = fmt.Errorf("cuda v41 engine: unsupported resident expert formats %v/%v/%v", w1.Format, w3.Format, w2.Format)
							break
						}
						expertDtype = packV41ExpertDtypes(dt1, dt3, dt2)
					}
					w1List[e] = w1.Raw
					w3List[e] = w3.Raw
					w2List[e] = w2.Raw
					slabBytes += len(w1.Raw) + len(w3.Raw) + len(w2.Raw)
				}
				if err != nil {
					slabCh <- routedSlabJob{layer: l, err: err}
					return
				}
				off := 0
				for e := 0; e < E; e++ {
					w1Off[e] = off
					off += len(w1List[e])
				}
				for e := 0; e < E; e++ {
					w3Off[e] = off
					off += len(w3List[e])
				}
				for e := 0; e < E; e++ {
					w2Off[e] = off
					off += len(w2List[e])
				}
				slab := make([]byte, slabBytes)
				v41ParallelRows(E, func(lo, hi int) {
					for e := lo; e < hi; e++ {
						copy(slab[w1Off[e]:], w1List[e])
						copy(slab[w3Off[e]:], w3List[e])
						copy(slab[w2Off[e]:], w2List[e])
					}
				})
				slabCh <- routedSlabJob{layer: l, slab: slab, expertDtype: expertDtype}
			}
		}()
		for job := range slabCh {
			if job.err != nil {
				cleanup()
				return plan, false, job.err
			}
			if err := eng.UploadRoutedLayer(job.layer, job.slab, job.expertDtype); err != nil {
				cleanup()
				return plan, false, fmt.Errorf("%w (slabBytes=%d, planned=%d)", err, len(job.slab), ecfg.LayerRoutedBytes[job.layer])
			}
		}
		for l := startLayer; l < endLayer; l++ {
			if !(l < len(plan.ResidentLayers) && plan.ResidentLayers[l]) {
				hasHostLayer = true
				for e := 0; e < E; e++ {
					w1, w3, w2, err := matsFn(l, e)
					if err != nil {
						cleanup()
						return plan, false, err
					}
					f1, ok1 := v41EngineHostFormat(w1.Format)
					f3, ok3 := v41EngineHostFormat(w3.Format)
					f2, ok2 := v41EngineHostFormat(w2.Format)
					if !ok1 || !ok3 || !ok2 {
						cleanup()
						return plan, false, fmt.Errorf("cuda v41 engine: unsupported host expert format")
					}
					st.pinner.Pin(&w1.Raw[0])
					st.pinner.Pin(&w3.Raw[0])
					st.pinner.Pin(&w2.Raw[0])
					if err := eng.RegisterHostExpert(l, e, w1.Raw, w3.Raw, w2.Raw, f1, f3, f2, int64(w1.RowBytes()), int64(w3.RowBytes()), int64(w2.RowBytes())); err != nil {
						cleanup()
						return plan, false, err
					}
				}
			}
		}
		if hasHostLayer {
			if err := eng.EnableHostIQ(runtime.GOMAXPROCS(0), float32(m.Cfg.SwigluLimit)); err != nil {
				cleanup()
				return plan, false, err
			}
		}
	}

	if m.v41EngramStageFor() != nil && m.Cfg.DeepSeekV41 != nil && len(m.Cfg.DeepSeekV41.EngramLayerIDs) > 0 {
		H := m.Cfg.HiddenSize
		hc := ecfg.HCMult
		if hc <= 0 {
			hc = 4
		}
		eps := float32(m.Cfg.RMSNormEps)
		projectors := make(map[int]v41EngramProjectionFunc, len(m.Cfg.DeepSeekV41.EngramLayerIDs))
		for _, layer := range m.Cfg.DeepSeekV41.EngramLayerIDs {
			if layer < startLayer || layer >= endLayer {
				continue
			}
			geom, err := m.v41EngramInjectionGeometry(layer, 1)
			if err != nil {
				cleanup()
				return plan, false, err
			}
			inDim := geom.cols * geom.dim
			outDim := (hc + 1) * H
			kvName := layerName(layer, "engram_kv.weight")
			var kvW []float32
			if m.has(kvName) {
				kvW = m.tensor(kvName)
			} else {
				kvW, err = m.v41ProjF32Into(layer, "engram_kv.weight", nil)
				if err != nil {
					cleanup()
					return plan, false, err
				}
			}
			if len(kvW) == outDim*inDim {
				if compactNVFP4 && inDim%16 == 0 {
					packed, scales, ts := compute.QuantizeNVFP4Rows(kvW, outDim, inDim)
					scaleBuf := make([]byte, len(scales)+4)
					copy(scaleBuf, scales)
					binary.LittleEndian.PutUint32(scaleBuf[len(scales):], math.Float32bits(ts))
					if err := eng.UploadNamedTensor(layer, "engram_proj", packed, scaleBuf, compute.CUDAV41DtypeMXFP4, outDim, inDim); err != nil {
						cleanup()
						return plan, false, err
					}
				} else {
					if err := eng.UploadNamedTensor(layer, "engram_proj", v41Float32sToBF16Bytes(kvW), nil, compute.CUDAV41DtypeBF16, outDim, inDim); err != nil {
						cleanup()
						return plan, false, err
					}
				}
			}
			coef := geom.coef
			if coef == nil {
				coef = make([]float32, hc*H)
				for s := 0; s < hc; s++ {
					for i := 0; i < H; i++ {
						coef[s*H+i] = geom.qNorm[s*H+i] * geom.kNorm[s*H+i]
					}
				}
			}
			if err := eng.UploadNamedTensor(layer, "engram_norm", v41Float32sToBytes(coef), nil, compute.CUDAV41DtypeF32, hc, H); err != nil {
				cleanup()
				return plan, false, err
			}
			proj := m.v41EngramProjector(layer, outDim, inDim, geom.project)
			if _, err := proj(make([]float32, inDim)); err != nil {
				cleanup()
				return plan, false, err
			}
			projectors[layer] = func(l int, row []float32, out, in int) ([]float32, v41DenseProjectionOutcome, error) {
				y, err := proj(row)
				if err != nil {
					return nil, v41ProjectionError, err
				}
				return y, v41ProjectionHandled, nil
			}
		}
		fetchEngramViaOffload := func(layer, numTokens int, tailRows []uint32, geometry v41EngramGeometry, dst []float32) (bool, error) {
			if st.offloadCtrl == nil {
				return false, nil
			}
			tbl, ok := st.offloadCtrl.Catalog().EngramTable(int32(layer))
			if !ok {
				return false, nil
			}
			rowIdx64 := make([]int64, len(tailRows))
			for i, r := range tailRows {
				rowIdx64[i] = int64(r)
			}
			rowBytes := int(tbl.EncodedRowBytes)
			rawBuf := make([]byte, len(tailRows)*rowBytes)
			if _, _, err := st.offloadCtrl.FetchEngramRows(context.Background(), int32(layer), rowIdx64, rawBuf); err != nil {
				return true, err
			}
			inDim := geometry.cols * geometry.dim
			for t := 0; t < numTokens; t++ {
				for c := 0; c < geometry.cols; c++ {
					off := (t*geometry.cols + c) * rowBytes
					if err := decodeV41EngramRowInto(dst[t*inDim:(t+1)*inDim], c*geometry.dim, rawBuf[off:off+rowBytes], geometry.dim, rowBytes); err != nil {
						return true, err
					}
				}
			}
			return true, nil
		}
		if err := eng.RegisterEngramGather(func(layer, numTokens int, rowVecOut []float32) error {
			seq := st.activeTokens
			if len(seq) < numTokens {
				return fmt.Errorf("cuda v41 engine engram: active tokens %d < numTokens %d", len(seq), numTokens)
			}
			geometry, layerRows, err := m.v41EngramLayerRows(layer, seq)
			if err != nil {
				return err
			}
			tailRows := layerRows[(len(seq)-numTokens)*geometry.cols:]
			if handled, oerr := fetchEngramViaOffload(layer, numTokens, tailRows, geometry, rowVecOut); handled {
				return oerr
			}
			gathered, err := m.v41EngramGatherRows(layer, numTokens, tailRows, eps, geometry)
			if err != nil {
				return err
			}
			inDim := geometry.cols * geometry.dim
			for t := 0; t < numTokens; t++ {
				if err := v41EngramDecodePosition(layer, geometry.stage, geometry.cacheIdx, gathered.rows, t, geometry.cols, geometry.dim, rowVecOut[t*inDim:(t+1)*inDim]); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			cleanup()
			return plan, false, err
		}
		if err := eng.RegisterEngramGatherBatch(func(layer int, slots []int, rowVecOut []float32) error {
			var inDim int
			for b, slot := range slots {
				st.slotMu.RLock()
				seq := st.slotTokens[slot]
				if len(seq) == 0 {
					st.slotMu.RUnlock()
					return fmt.Errorf("cuda v41 engine engram batch: empty slot %d", slot)
				}
				geometry, layerRows, err := m.v41EngramLayerRows(layer, seq)
				st.slotMu.RUnlock()
				if err != nil {
					return err
				}
				tailRows := layerRows[(len(seq)-1)*geometry.cols:]
				inDim = geometry.cols * geometry.dim
				if handled, oerr := fetchEngramViaOffload(layer, 1, tailRows, geometry, rowVecOut[b*inDim:(b+1)*inDim]); handled {
					if oerr != nil {
						return oerr
					}
					continue
				}
				gathered, err := m.v41EngramGatherRows(layer, 1, tailRows, eps, geometry)
				if err != nil {
					return err
				}
				if err := v41EngramDecodePosition(layer, geometry.stage, geometry.cacheIdx, gathered.rows, 0, geometry.cols, geometry.dim, rowVecOut[b*inDim:(b+1)*inDim]); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			cleanup()
			return plan, false, err
		}
		if err := eng.RegisterEngram(func(layer, numTokens int, s0, s1, s2, s3 []float32) error {
			seq := st.activeTokens
			if len(seq) < numTokens {
				return fmt.Errorf("cuda v41 engine engram: active tokens %d < numTokens %d", len(seq), numTokens)
			}
			geometry, layerRows, err := m.v41EngramLayerRows(layer, seq)
			if err != nil {
				return err
			}
			if cached := projectors[layer]; cached != nil {
				geometry.project = cached
			}
			tailRows := layerRows[(len(seq)-numTokens)*geometry.cols:]
			x := make([][]float32, numTokens)
			streams := make([][][]float32, numTokens)
			src := [4][]float32{s0, s1, s2, s3}
			for t := 0; t < numTokens; t++ {
				x[t] = make([]float32, H)
				copy(x[t], s0[t*H:(t+1)*H])
				streams[t] = make([][]float32, hc)
				for s := 0; s < hc && s < 4; s++ {
					streams[t][s] = src[s][t*H : (t+1)*H]
				}
			}
			_, err = m.v41EngramInjectPrepared(layer, x, streams, true, numTokens, tailRows, eps, geometry)
			return err
		}); err != nil {
			cleanup()
			return plan, false, err
		}
	}

	if err := m.CloseV41CUDAEngine(); err != nil {
		cleanup()
		return plan, false, err
	}
	st.batchCh = make(chan v41DecodeReq, 64)
	st.stopCh = make(chan struct{})
	go st.runDecodeBatcher()
	m.v41CUDAEngine = st
	if stats, serr := eng.Stats(); serr == nil {
		fmt.Fprintf(os.Stderr, "trantor serve: v41 cuda engine installed: layers=[%d,%d) resident_moe_layers=%d/%d dense_compact_nvfp4=%v vram_used=%.2fGiB vram_free=%.2fGiB routed=%.2fGiB kv=%.2fGiB\n",
			startLayer, endLayer, stats.ResidentMoELayers, stats.NumLayers, compactNVFP4,
			float64(stats.VRAMUsedBytes)/(1<<30), float64(stats.VRAMFreeBytes)/(1<<30),
			float64(stats.RoutedResidentBytes)/(1<<30), float64(stats.KVCacheBytes)/(1<<30))
	}
	return plan, true, nil
}

func (m *Model) CloseV41CUDAEngine() error {
	if m == nil || m.v41CUDAEngine == nil {
		return nil
	}
	if m.v41CUDAEngine.stopCh != nil {
		close(m.v41CUDAEngine.stopCh)
	}
	var err error
	if m.v41CUDAEngine.offloadCtrl != nil {
		v41offload.UnregisterActiveController(m.v41CUDAEngine.offloadCtrl)
		if cerr := m.v41CUDAEngine.offloadCtrl.Close(); cerr != nil && err == nil {
			err = cerr
		}
	}
	if m.v41CUDAEngine.eng != nil {
		if eerr := m.v41CUDAEngine.eng.Close(); eerr != nil && err == nil {
			err = eerr
		}
	}
	m.v41CUDAEngine.pinner.Unpin()
	m.v41CUDAEngine = nil
	return err
}

func (s *Session) releaseV41CUDAEngineSlot() {
	if s == nil || !s.hasV41CUDAEngineSlot || s.M == nil || s.M.v41CUDAEngine == nil || s.M.v41CUDAEngine.eng == nil {
		return
	}
	st := s.M.v41CUDAEngine
	_ = st.eng.FreeSlot(s.v41CUDAEngineSlot)
	st.slotMu.Lock()
	st.slotTokens[s.v41CUDAEngineSlot] = nil
	st.slotMu.Unlock()
	st.activeSlots.Add(-1)
	if s.v41CUDAEngineDecoding {
		st.decodingSlots.Add(-1)
		s.v41CUDAEngineDecoding = false
	}
	s.v41Spec = nil
	s.hasV41CUDAEngineSlot = false
}

func (s *Session) prefillV41CUDAEngine(ids []int, wantLogits bool) ([]float32, bool, error) {
	if s == nil || s.M == nil || !V41CUDAEngineEnabled() {
		return nil, false, nil
	}
	st := s.M.v41CUDAEngine
	if st == nil || st.eng == nil {
		return nil, true, fmt.Errorf("model: %s=1 but CUDA V4.1 engine is not installed", V41CUDAEngineEnvVar)
	}
	if len(ids) == 0 {
		return nil, true, nil
	}
	if !s.hasV41CUDAEngineSlot {
		slot, err := st.eng.AllocSlot()
		if err != nil {
			return nil, true, err
		}
		s.v41CUDAEngineSlot = slot
		s.hasV41CUDAEngineSlot = true
		st.activeSlots.Add(1)
	}
	tok32 := make([]int32, len(ids))
	for i, id := range ids {
		tok32[i] = int32(id)
	}
	maxChunk := st.eng.MaxPrefillTokens()
	if maxChunk <= 0 {
		maxChunk = 2048
	}
	if s.v41Spec != nil {
		if err := s.v41Spec.resetAndRewind(st.eng, s.v41CUDAEngineSlot, s.v41CUDAEnginePos); err != nil {
			return nil, true, err
		}
		s.v41Spec = nil
	}
	if s.v41CUDAEnginePos == 0 {
		s.v41CUDAEngineTokens = s.v41CUDAEngineTokens[:0]
	}
	var logits []float32
	for off := 0; off < len(tok32); off += maxChunk {
		end := off + maxChunk
		if end > len(tok32) {
			end = len(tok32)
		}
		s.v41CUDAEngineTokens = append(s.v41CUDAEngineTokens, ids[off:end]...)
		st.slotMu.Lock()
		st.activeTokens = s.v41CUDAEngineTokens
		st.slotTokens[s.v41CUDAEngineSlot] = append(st.slotTokens[s.v41CUDAEngineSlot][:0], s.v41CUDAEngineTokens...)
		st.slotMu.Unlock()
		isLast := end == len(tok32)
		chunkLogits, err := st.eng.PrefillSlot(s.v41CUDAEngineSlot, tok32[off:end], s.v41CUDAEnginePos, wantLogits && isLast)
		if err != nil {
			return nil, true, err
		}
		s.v41CUDAEnginePos += end - off
		if isLast {
			logits = chunkLogits
		}
	}
	return logits, true, nil
}

func (s *Session) stepV41CUDAEngine(id int) ([]float32, bool, error) {
	if s == nil || s.M == nil || !V41CUDAEngineEnabled() {
		return nil, false, nil
	}
	st := s.M.v41CUDAEngine
	if st == nil || st.eng == nil {
		return nil, true, fmt.Errorf("model: %s=1 but CUDA V4.1 engine is not installed", V41CUDAEngineEnvVar)
	}
	if !s.hasV41CUDAEngineSlot {
		slot, err := st.eng.AllocSlot()
		if err != nil {
			return nil, true, err
		}
		s.v41CUDAEngineSlot = slot
		s.hasV41CUDAEngineSlot = true
		st.activeSlots.Add(1)
	}
	if s.v41CUDAEnginePos == 0 {
		s.v41CUDAEngineTokens = s.v41CUDAEngineTokens[:0]
	}
	syncTokens := func(toks []int) {
		st.slotMu.Lock()
		st.activeTokens = toks
		st.slotTokens[s.v41CUDAEngineSlot] = append(st.slotTokens[s.v41CUDAEngineSlot][:0], toks...)
		st.slotMu.Unlock()
	}
	if V41SpecEnabled() && st.activeSlots.Load() <= 1 {
		if s.v41Spec == nil {
			s.v41Spec = newV41SessionSpecState(s.v41CUDAEngineTokens, V41SpecDepth())
		}
		logits, usedSpec, err := s.v41Spec.step(id, st.eng, s.v41CUDAEngineSlot, s.v41CUDAEnginePos, s.v41CUDAEngineTokens, syncTokens)
		if err != nil {
			return nil, true, err
		}
		if usedSpec {
			s.v41CUDAEngineTokens = append(s.v41CUDAEngineTokens, id)
			s.v41CUDAEnginePos++
			return logits, true, nil
		}
	} else if s.v41Spec != nil {
		if err := s.v41Spec.resetAndRewind(st.eng, s.v41CUDAEngineSlot, s.v41CUDAEnginePos); err != nil {
			return nil, true, err
		}
		s.v41Spec = nil
	}
	s.v41CUDAEngineTokens = append(s.v41CUDAEngineTokens, id)
	syncTokens(s.v41CUDAEngineTokens)
	t0 := time.Now()
	if st.batchCh != nil {
		if !s.v41CUDAEngineDecoding {
			s.v41CUDAEngineDecoding = true
			st.decodingSlots.Add(1)
		}
		ch := make(chan v41DecodeResp, 1)
		st.batchCh <- v41DecodeReq{
			slot: s.v41CUDAEngineSlot,
			id:   int32(id),
			pos:  s.v41CUDAEnginePos,
			ch:   ch,
		}
		resp := <-ch
		if resp.err != nil {
			return nil, true, resp.err
		}
		if s.v41Spec != nil {
			s.v41Spec.observePlainStep(time.Since(t0))
		}
		s.v41CUDAEnginePos++
		return resp.logits, true, nil
	}
	logits, err := st.eng.PrefillSlot(s.v41CUDAEngineSlot, []int32{int32(id)}, s.v41CUDAEnginePos, true)
	if err != nil {
		return nil, true, err
	}
	if s.v41Spec != nil {
		s.v41Spec.observePlainStep(time.Since(t0))
	}
	s.v41CUDAEnginePos++
	return logits, true, nil
}

func packV41ExpertDtypes(dt1, dt3, dt2 int) int {
	return 0x1000000 | (dt1 & 0xff) | ((dt3 & 0xff) << 8) | ((dt2 & 0xff) << 16)
}
