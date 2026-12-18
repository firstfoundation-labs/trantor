package model

import (
	"fmt"
	"sort"
	"strings"

	"firstfoundation.si/trantor/internal/compute"
)

func isQwen4RoutedExpertTensorName(name string) bool {
	if isRoutedExpertTensor(name) {
		return true
	}
	return strings.Contains(name, ".ffn_gate_exps.") ||
		strings.Contains(name, ".ffn_up_exps.") ||
		strings.Contains(name, ".ffn_down_exps.") ||
		strings.Contains(name, ".ffn_gate_up_exps.")
}

func (m *Model) qwen4SplitWeightBytes() (replicated, expert int64) {
	replicated, expert, ok := m.MoEResidentWeightBytes()
	if ok && expert > 0 {
		return replicated, expert
	}
	replicated, expert = 0, 0
	add := func(name string, bytes int64) {
		if bytes <= 0 {
			return
		}
		if isQwen4RoutedExpertTensorName(name) {
			expert += bytes
		} else {
			replicated += bytes
		}
	}
	for name, qt := range m.q4kw {
		add(name, int64(len(qt.raw)))
	}
	for name, qt := range m.q2w {
		add(name, int64(len(qt.raw))+int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RLock()
	for name, qt := range m.q8w {
		add(name, int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RUnlock()
	tiedQ6K := m.tiedQ6KHead()
	for name, qt := range m.kqw {
		if qt == tiedQ6K {
			continue
		}
		add(name, int64(len(qt.residentRawSnapshot())))
	}
	if m.Q2KEmbedding != nil {
		add("model.embed_tokens.weight", int64(m.Q2KEmbedding.Bytes()))
	}
	for name, meta := range m.manifest {
		add(name, int64(meta.Nbytes))
	}
	return replicated, expert
}

func (m *Model) Qwen4DeviceWeightPlanBytes(be compute.Backend) (int64, bool) {
	if m == nil || be == nil || !m.Cfg.IsQwen4Family() {
		return 0, false
	}
	report := m.ResidentReport()
	if report == nil || report.TotalResidentBytes <= 0 {
		return 0, false
	}
	total, _, known := compute.DeviceMemoryInfo(be)
	if (m.qwen4HybridMoE != nil && m.qwen4HybridMoE.isAllVRAM()) || (known && total >= qwen4AllVRAMThresholdBytes) {
		return report.TotalResidentBytes, true
	}
	replicated, expert := m.qwen4SplitWeightBytes()
	if expert <= 0 {
		return report.TotalResidentBytes, true
	}
	var pinnedBytes int64
	if m.qwen4HybridMoE != nil {
		h := m.qwen4HybridMoE
		for l := 0; l < len(h.vramLayers); l++ {
			sl := &h.vramLayers[l]
			if !sl.isMapped && sl.gatePtr != nil {
				pinnedBytes += int64(h.numExperts) * int64(sl.gateStride+sl.upStride+sl.downStride)
			}
		}
	} else if m.Cfg.NumLayers > 0 && m.Cfg.NumExperts > 0 {
		layerExpertBytes := expert / int64(m.Cfg.NumLayers)
		tripleBytes := layerExpertBytes / int64(m.Cfg.NumExperts)
		if tripleBytes > 0 {
			pinned := resolveQwen4HybridPinnedLayers(be, m.Cfg.NumLayers, m.Cfg.NumExperts, tripleBytes, replicated)
			pinnedBytes = int64(pinned) * layerExpertBytes
		}
	}
	planBytes := replicated + pinnedBytes
	if planBytes <= 0 {
		return report.TotalResidentBytes, true
	}
	return planBytes, true
}

func NewTestQwen4MoEModelWithManifest(cfg Config, denseBytes, expertBytes int64) *Model {
	manifest := make(map[string]tensorMeta, 2)
	if denseBytes > 0 {
		manifest["model.embed_tokens.weight"] = tensorMeta{Nbytes: int(denseBytes)}
	}
	if expertBytes > 0 {
		manifest["model.layers.0.mlp.experts.0.gate_proj.weight"] = tensorMeta{Nbytes: int(expertBytes)}
	}
	return &Model{Cfg: cfg, manifest: manifest}
}

func (g *qwen4MoeGPUSession) estimatePrefixSnapshotBytes(prefixLen int) int64 {
	if g == nil || g.params == nil || prefixLen <= 0 {
		return 0
	}
	var total int64
	if g.hasPLE && g.pleRingCap > 0 {
		total += int64(g.pleRingCap*g.hcDim) * 4
	}
	if g.hcDim > 0 {
		total += int64(g.hcDim) * 4
	}
	var st *qwen4FastPrefillState
	if v, ok := qwen4FastPrefillMap.Load(g); ok {
		st = v.(*qwen4FastPrefillState)
	}
	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if gl.kind == "linear_attention" {
			if gl.gdnConv.Buf() != nil && len(gl.gdnConv.Shape) > 0 {
				total += int64(gl.gdnConv.Shape[0]) * 4
			}
			if gl.gdnRec.Buf() != nil && len(gl.gdnRec.Shape) > 0 {
				total += int64(gl.gdnRec.Shape[0]) * 4
			}
			continue
		}
		if lp.QSA != nil {
			kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
			total += int64(prefixLen*kvDim) * 8
		}
		if st != nil && l < len(st.indexers) && st.indexers[l].enabled {
			idx := &st.indexers[l]
			total += int64(prefixLen*idx.idxHDim) * 4
			if idx.ratio > 0 {
				total += int64((prefixLen/idx.ratio)*idx.idxHDim) * 4
			}
		}
	}
	if g.params.VocabSize > 0 {
		total += int64(g.params.VocabSize) * 4
	}
	return total
}

type qwen4GPUSpecDevLayer struct {
	gdnConv    compute.Tensor
	gdnRec     compute.Tensor
	gdnRingLen int
	qsaCurPos  int
}

type qwen4GPUSpecDevSnap struct {
	be         compute.Backend
	cursor     MRoPECursor
	layers     []qwen4GPUSpecDevLayer
	pleRing    compute.Tensor
	pleRingLen int
	pleState   *Qwen4MoePLEState
}

func (g *qwen4MoeGPUSession) allocSpecDevSnap() *qwen4GPUSpecDevSnap {
	if g == nil || g.be == nil {
		return nil
	}
	snap := &qwen4GPUSpecDevSnap{
		be:     g.be,
		layers: make([]qwen4GPUSpecDevLayer, len(g.layers)),
	}
	for l := range g.layers {
		gl := &g.layers[l]
		if gl.kind == "linear_attention" {
			if gl.gdnConv.Buf() != nil && len(gl.gdnConv.Shape) > 0 {
				snap.layers[l].gdnConv = g.allocSnapF32(gl.gdnConv.Shape[0], "qwen4-spec-gdn-conv")
			}
			if gl.gdnRec.Buf() != nil && len(gl.gdnRec.Shape) > 0 {
				snap.layers[l].gdnRec = g.allocSnapF32(gl.gdnRec.Shape[0], "qwen4-spec-gdn-rec")
			}
		}
	}
	if g.hasPLE && g.dPLERing.Buf() != nil && g.pleRingCap > 0 {
		snap.pleRing = g.allocSnapF32(g.pleRingCap*g.hcDim, "qwen4-spec-ple-ring")
	}
	return snap
}

func (s *qwen4GPUSpecDevSnap) free() {
	if s == nil || s.be == nil {
		return
	}
	if s.pleRing.Buf() != nil {
		s.be.Free(s.pleRing)
		s.pleRing = compute.Tensor{}
	}
	for l := range s.layers {
		if s.layers[l].gdnConv.Buf() != nil {
			s.be.Free(s.layers[l].gdnConv)
			s.layers[l].gdnConv = compute.Tensor{}
		}
		if s.layers[l].gdnRec.Buf() != nil {
			s.be.Free(s.layers[l].gdnRec)
			s.layers[l].gdnRec = compute.Tensor{}
		}
	}
}

func (g *qwen4MoeGPUSession) captureSpecDevSnap(dst *qwen4GPUSpecDevSnap) error {
	if g == nil || dst == nil || len(dst.layers) != len(g.layers) {
		return fmt.Errorf("qwen4moe spec: invalid device snapshot")
	}
	if g.cursor != nil {
		dst.cursor = *g.cursor
	}
	for l := range g.layers {
		gl := &g.layers[l]
		dl := &dst.layers[l]
		if gl.kind == "linear_attention" {
			dl.gdnRingLen = gl.gdnRingLen
			if gl.gdnConv.Buf() != nil && dl.gdnConv.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(gl.gdnConv, 0, dl.gdnConv, 0, gl.gdnConv.Shape[0]); err != nil {
					return err
				}
			}
			if gl.gdnRec.Buf() != nil && dl.gdnRec.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(gl.gdnRec, 0, dl.gdnRec, 0, gl.gdnRec.Shape[0]); err != nil {
					return err
				}
			}
		} else {
			dl.qsaCurPos = gl.qsaCurPos
		}
	}
	if g.hasPLE {
		dst.pleRingLen = g.pleRingLen
		dst.pleState = cloneQwen4MoePLEState(g.pleState)
		if g.dPLERing.Buf() != nil && dst.pleRing.Buf() != nil && g.pleRingCap > 0 {
			if err := g.ops.Qwen4MoeCopySlice(g.dPLERing, 0, dst.pleRing, 0, g.pleRingCap*g.hcDim); err != nil {
				return err
			}
		}
	}
	return nil
}

func (g *qwen4MoeGPUSession) restoreSpecDevSnap(src *qwen4GPUSpecDevSnap) error {
	if g == nil || src == nil || len(src.layers) != len(g.layers) {
		return fmt.Errorf("qwen4moe spec: invalid device snapshot")
	}
	if g.cursor != nil {
		*g.cursor = src.cursor
	}
	for l := range g.layers {
		gl := &g.layers[l]
		dl := &src.layers[l]
		if gl.kind == "linear_attention" {
			gl.gdnRingLen = dl.gdnRingLen
			if gl.gdnConv.Buf() != nil && dl.gdnConv.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(dl.gdnConv, 0, gl.gdnConv, 0, gl.gdnConv.Shape[0]); err != nil {
					return err
				}
			}
			if gl.gdnRec.Buf() != nil && dl.gdnRec.Buf() != nil {
				if err := g.ops.Qwen4MoeCopySlice(dl.gdnRec, 0, gl.gdnRec, 0, gl.gdnRec.Shape[0]); err != nil {
					return err
				}
			}
		} else {
			gl.qsaCurPos = dl.qsaCurPos
		}
	}
	if g.hasPLE {
		g.pleRingLen = src.pleRingLen
		g.pleState = cloneQwen4MoePLEState(src.pleState)
		if g.dPLERing.Buf() != nil && src.pleRing.Buf() != nil && g.pleRingCap > 0 {
			if err := g.ops.Qwen4MoeCopySlice(src.pleRing, 0, g.dPLERing, 0, g.pleRingCap*g.hcDim); err != nil {
				return err
			}
		}
	}
	g.greedyRetained = false
	return nil
}

func (g *qwen4MoeGPUSession) projectLMHeadArgmax(hidden []float32) (int, bool) {
	if g == nil || g.params == nil || len(hidden) < g.hidden || g.lmHeadW.Buf() == nil {
		return 0, false
	}
	compute.UploadConstantParam(g.dCollapsed, hidden[:g.hidden], 0, nil)
	if err := g.decodeMatMul(g.lmHeadW, g.dCollapsed, g.dLogits, false); err != nil {
		return 0, false
	}
	if g.dArgmaxIdx.Buf() != nil {
		if idx, err := g.ops.Qwen4MoeArgmaxF32(g.dLogits, g.dArgmaxIdx, g.params.VocabSize); err == nil {
			return idx, true
		}
	}
	raw := g.be.Read(g.dLogits)
	if len(raw) < g.params.VocabSize {
		return 0, false
	}
	return Qwen4MoeGreedyArgmax(raw[:g.params.VocabSize]), true
}

func (g *qwen4MoeGPUSession) verifyBatchGreedy(ids []int) ([]int, *qwen4GPUPrefillBufs, error) {
	P := len(ids)
	if P == 0 {
		return nil, nil, fmt.Errorf("qwen4moe spec: empty batch")
	}
	if P == 1 {
		tok, err := g.stepTokenGreedy(ids[0])
		if err != nil {
			return nil, nil, err
		}
		return []int{tok}, nil, nil
	}
	g.greedyRetained = false
	for _, id := range ids {
		if id < 0 || id >= g.params.VocabSize {
			return nil, nil, fmt.Errorf("qwen4moe spec: token %d out of vocab [0,%d)", id, g.params.VocabSize)
		}
	}
	positions, err := g.cursor.AdvanceText(P)
	if err != nil {
		return nil, nil, err
	}
	pos0 := positions[0].Temporal

	pb := g.ensurePrefillBufs(P)
	vocab := g.params.VocabSize
	if pb.pBatchLogCap < P {
		pb.pBatchLogits = g.allocArenaZero(g.prefillArena, []int{P * vocab}, "qwen4-spec-batch-logits")
		pb.pBatchLogCap = P
	}

	hostStreams := make([]float32, P*g.hcDim)
	for t, id := range ids {
		var emb []float32
		if g.params.EmbedLookup != nil {
			emb = g.params.EmbedLookup(id)
		} else {
			emb = g.params.Embed[id*g.hidden : (id+1)*g.hidden]
		}
		base := t * g.hcDim
		for c := 0; c < g.hcCount; c++ {
			copy(hostStreams[base+c*g.hidden:base+(c+1)*g.hidden], emb)
		}
	}
	compute.UploadConstantParam(pb.pStreams, hostStreams, 0, nil)

	invHC := float32(1.0 / float64(g.hcCount))
	diStride := g.hcRank + g.hcCount
	var noQ8 compute.Tensor
	livePolicy := LiveQwen4Policy()
	pfOps, hasPF := g.be.(compute.Qwen4MoePrefillFastOps)
	lruBatchOps, hasLRUBatch := g.be.(compute.Qwen4MoeMappedLRUBatchOps)
	useBatchGPULRU := resolveQwen4BatchGPULRU(hasLRUBatch && lruBatchOps != nil, livePolicy)

	for l := range g.layers {
		gl := &g.layers[l]
		lp := &g.params.Layers[l]
		if g.hasPLE && g.pleLayerIdx == l {
			if err := g.prefillPLEBatch(ids, pb); err != nil {
				return nil, nil, err
			}
		}

		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcAttnNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcAttnDownInj, pb.pNormed, pb.pDownInj, noQ8, P, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcAttnUp, pb.pDown, pb.pUp, noQ8, P, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}

		if gl.kind == "linear_attention" {
			if err := g.ops.Qwen4MoeMatMulInto(gl.gdnQKVGate, pb.pCollapsed, pb.pGDNQKVZ, noQ8, P, false); err != nil {
				return nil, nil, err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.gdnBA, pb.pCollapsed, pb.pGDNBA, noQ8, P, false); err != nil {
				return nil, nil, err
			}
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if err := g.ops.Qwen4MoeGDNPrefill(pb.pGDNQKVZ, pb.pGDNBA, gl.gdnConvW, gl.gdnALog, gl.gdnDtBias, gl.gdnNormW,
				gl.gdnConv, g.dGDNConv, gl.gdnRec, pb.pGDNCore,
				P, lp.GDN.NumKHeads, lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim, convK, gl.gdnRingLen, g.eps, lp.GDN.TiledVHeads); err != nil {
				return nil, nil, err
			}
			if convK > 1 {
				gl.gdnRingLen += P
				if gl.gdnRingLen > convK-1 {
					gl.gdnRingLen = convK - 1
				}
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.gdnOutProj, pb.pGDNCore, pb.pAttnOut, noQ8, P, false); err != nil {
				return nil, nil, err
			}
		} else {
			if gl.qsaCurPos+P > g.maxPos {
				if err := g.ensureQSACapacity(gl.qsaCurPos + P); err != nil {
					return nil, nil, err
				}
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaQ, pb.pCollapsed, pb.pQRaw, noQ8, P, false); err != nil {
				return nil, nil, err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaK, pb.pCollapsed, pb.pKIn, noQ8, P, false); err != nil {
				return nil, nil, err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaV, pb.pCollapsed, pb.pVIn, noQ8, P, false); err != nil {
				return nil, nil, err
			}
			ropeCfg := lp.QSA.MRoPE
			if ropeCfg.HeadDim <= 0 {
				ropeCfg = DefaultQwen4MoeMRoPEConfig()
				ropeCfg.HeadDim = lp.QSA.HeadDim
			}
			if err := g.ops.Qwen4MoeQSAPrefill(pb.pQRaw, pb.pKIn, pb.pVIn, gl.qsaQNorm, gl.qsaKNorm,
				g.dQBuf, g.dGateBuf, gl.qsaKCache, gl.qsaVCache, pb.pQSACore,
				P, lp.QSA.NumHeads, lp.QSA.NumKVHeads, lp.QSA.HeadDim, ropeCfg.RotaryDim(), ropeCfg.RopeTheta,
				pos0, ropeCfg.MRoPESection[1], ropeCfg.MRoPESection[2],
				gl.qsaCurPos, g.maxPos, g.eps, g.gain1p, lp.QSA.OutputGateSigmoid); err != nil {
				return nil, nil, err
			}
			gl.qsaCurPos += P
			if err := g.ops.Qwen4MoeMatMulInto(gl.qsaO, pb.pQSACore, pb.pAttnOut, noQ8, P, false); err != nil {
				return nil, nil, err
			}
		}
		if err := g.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, P, diStride, g.hcRank, pb.pAttnOut, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}

		if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, gl.hcFFNNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcFFNDownInj, pb.pNormed, pb.pDownInj, noQ8, P, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, diStride, g.hcRank, invHC); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMatMulInto(gl.hcFFNUp, pb.pDown, pb.pUp, noQ8, P, false); err != nil {
			return nil, nil, err
		}
		if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}

		if err := g.ops.Qwen4MoeMatMulInto(gl.moeGate, pb.pCollapsed, pb.pGateLogits, noQ8, P, false); err != nil {
			return nil, nil, err
		}
		nExp := lp.MoE.NumExperts
		topKRoute := lp.MoE.TopK

		runSharedBatch := func() error {
			if !gl.hasShared {
				return nil
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.shGate, pb.pCollapsed, pb.pShGate, noQ8, P, false); err != nil {
				return err
			}
			if err := g.ops.Qwen4MoeMatMulInto(gl.shUp, pb.pCollapsed, pb.pShUp, noQ8, P, false); err != nil {
				return err
			}
			if err := g.ops.Qwen4MoeSwiGLUInto(pb.pShGate, pb.pShUp, pb.pShMid, P*lp.MoE.SharedInter); err != nil {
				return err
			}
			return g.ops.Qwen4MoeMatMulInto(gl.shDown, pb.pShMid, pb.pShDown, noQ8, P, false)
		}

		if g.hybrid != nil && g.hybrid.isVRAMLayer(l) {
			sl := &g.hybrid.vramLayers[l]
			if hasPF && pfOps != nil && !sl.isMapped && sl.gatePtr != nil {
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				if err := pfOps.Qwen4MoeMoEQ4KSlabPrefillGrouped(
					sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					pb.pGateLogits, pb.pCollapsed, pb.pMoEOut,
					P, nExp, topKRoute, lp.MoE.NormTopKProb, lp.MoE.MoEInter, g.hidden); err != nil {
					return nil, nil, err
				}
			} else if useBatchGPULRU && sl.isMapped && sl.gatePtr != nil {
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				if err := lruBatchOps.Qwen4MoeMoEQ4KMappedLRUBatch(
					l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					pb.pGateLogits, pb.pCollapsed, pb.pMoEOut,
					P, nExp, topKRoute, lp.MoE.NormTopKProb, lp.MoE.MoEInter, g.hidden); err != nil {
					return nil, nil, err
				}
			} else {
				sc := &pb.moeScratch
				sc.ensure(P, nExp, topKRoute)
				if nExp <= 256 {
					if err := g.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, sc.rtIDs, sc.rtW, P, nExp, topKRoute, lp.MoE.NormTopKProb); err != nil {
						return nil, nil, err
					}
				} else {
					allLogits := g.be.Read(pb.pGateLogits)
					for t := 0; t < P; t++ {
						route := qwen4RouteFromLogits(allLogits[t*nExp:(t+1)*nExp], nExp, topKRoute, lp.MoE.NormTopKProb)
						for i, eid := range route.ExpertIDs {
							sc.rtIDs[t*topKRoute+i] = int32(eid)
							sc.rtW[t*topKRoute+i] = route.Weights[i]
						}
					}
				}
				sc.packFromRoute(P, nExp, topKRoute)
				staged := false
				if sl.isMapped {
					staged = g.ops.Qwen4MoePrefillStageBegin(l, sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride, sc.hEIDs)
				}
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				if staged {
					if err := g.ops.Qwen4MoePrefillStageWait(); err != nil {
						return nil, nil, err
					}
				}
				if err := g.ops.Qwen4MoeMoEQ4KPrefillLayer(
					sl.gatePtr, sl.upPtr, sl.downPtr, sl.gateStride, sl.upStride, sl.downStride,
					sc.hEIDs, sc.hOffsets, sc.hRowIDs, sc.hTokM, sc.hTokW,
					pb.pCollapsed, pb.pMoEOut, P, topKRoute, lp.MoE.MoEInter, g.hidden); err != nil {
					return nil, nil, err
				}
			}
		} else {
			byExpert := make(map[int][]qwen4ExpertAssign, nExp)
			if nExp <= 256 {
				rtIDs := make([]int32, P*topKRoute)
				rtW := make([]float32, P*topKRoute)
				if err := g.ops.Qwen4MoeRouteTopKBatch(pb.pGateLogits, rtIDs, rtW, P, nExp, topKRoute, lp.MoE.NormTopKProb); err != nil {
					return nil, nil, err
				}
				for t := 0; t < P; t++ {
					base := t * topKRoute
					for i := 0; i < topKRoute; i++ {
						eid := int(rtIDs[base+i])
						byExpert[eid] = append(byExpert[eid], qwen4ExpertAssign{tok: t, w: rtW[base+i]})
					}
				}
			} else {
				allLogits := g.be.Read(pb.pGateLogits)
				for t := 0; t < P; t++ {
					route := qwen4RouteFromLogits(allLogits[t*nExp:(t+1)*nExp], nExp, topKRoute, lp.MoE.NormTopKProb)
					for i, eid := range route.ExpertIDs {
						byExpert[eid] = append(byExpert[eid], qwen4ExpertAssign{tok: t, w: route.Weights[i]})
					}
				}
			}
			eids := make([]int, 0, len(byExpert))
			for eid := range byExpert {
				eids = append(eids, eid)
			}
			sort.Ints(eids)
			if g.hybrid != nil {
				xHost := g.be.Read(pb.pCollapsed)[:P*g.hidden]
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
				cpuOut := g.hybrid.runOffloadedPrefillCPU(l, eids, byExpert, xHost, P)
				compute.UploadConstantParam(pb.pMoEOut, cpuOut, 0, nil)
			} else {
				if !g.pool.runLayerPrefillExpertsGPU(g.s.M, g.ops, l, eids, byExpert,
					pb.pCollapsed, pb.pMoEOut, pb.pGatherX, pb.pExpG, pb.pExpU, pb.pExpMid, pb.pExpDown, pb.pDevRowIDs, pb.pDevWeights,
					P, lp.MoE.MoEInter, g.hidden) {
					return nil, nil, fmt.Errorf("qwen4moe spec: layer %d batched verify expert dispatch failed", l)
				}
				if err := runSharedBatch(); err != nil {
					return nil, nil, err
				}
			}
		}
		if gl.hasShared {
			var shGateInp, shX compute.Tensor
			if gl.hasShGateInp {
				shGateInp = gl.shGateInp
				shX = pb.pCollapsed
			}
			if err := g.ops.Qwen4MoeSharedGateAddBatch(pb.pMoEOut, pb.pShDown, shGateInp, shX, P, g.hidden); err != nil {
				return nil, nil, err
			}
		}
		if err := g.ops.Qwen4MoeMHCInjectOffsetBatch(pb.pStreams, pb.pDownInj, P, diStride, g.hcRank, pb.pMoEOut, g.hcCount, g.hidden); err != nil {
			return nil, nil, err
		}
	}

	if err := g.ops.Qwen4MoeGroupedRMSNormBatch(pb.pStreams, g.outHCNorm, pb.pNormed, P, g.hcCount, g.hidden, g.eps, g.gain1p); err != nil {
		return nil, nil, err
	}
	if err := g.ops.Qwen4MoeMatMulInto(g.outHCDown, pb.pNormed, pb.pDownInj, noQ8, P, false); err != nil {
		return nil, nil, err
	}
	if err := g.ops.Qwen4MoeSiLUScaleSliceBatch(pb.pDownInj, pb.pDown, P, g.hcRank, g.hcRank, invHC); err != nil {
		return nil, nil, err
	}
	if err := g.ops.Qwen4MoeMatMulInto(g.outHCUp, pb.pDown, pb.pUp, noQ8, P, false); err != nil {
		return nil, nil, err
	}
	if err := g.ops.Qwen4MoeMHCCollapseBatch(pb.pNormed, pb.pUp, pb.pCollapsed, P, g.hcCount, g.hidden); err != nil {
		return nil, nil, err
	}
	if err := g.ops.Qwen4MoeMatMulInto(g.lmHeadW, pb.pCollapsed, pb.pBatchLogits, noQ8, P, false); err != nil {
		return nil, nil, err
	}

	argmaxIDs := make([]int, P)
	gpuArgmaxOK := g.dArgmaxIdx.Buf() != nil
	if gpuArgmaxOK {
		for t := 0; t < P; t++ {
			idx, aerr := g.ops.Qwen4MoeArgmaxAt(pb.pBatchLogits, t*vocab, g.dArgmaxIdx, vocab)
			if aerr != nil {
				gpuArgmaxOK = false
				break
			}
			argmaxIDs[t] = idx
		}
	}
	if !gpuArgmaxOK {
		all := g.be.Read(pb.pBatchLogits)
		for t := 0; t < P; t++ {
			argmaxIDs[t] = Qwen4MoeGreedyArgmax(all[t*vocab : (t+1)*vocab])
		}
	}
	if g.hybrid == nil || !g.hybrid.isAllVRAM() {
		g.ops.Qwen4MoeLRUPromotePending(64)
	}
	return argmaxIDs, pb, nil
}
