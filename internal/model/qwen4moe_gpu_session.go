package model

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

const qwen4GPUPrefillPanelCap = 512

var (
	qwen4GraphMu    sync.Mutex
	qwen4GraphOwner *qwen4MoeGPUSession
)

type qwen4GPULayer struct {
	kind          string
	hcAttnNorm    compute.Tensor
	hcAttnDownInj compute.Tensor
	hcAttnUp      compute.Tensor
	hcFFNNorm     compute.Tensor
	hcFFNDownInj  compute.Tensor
	hcFFNUp       compute.Tensor

	gdnQKVGate compute.Tensor
	gdnBA      compute.Tensor
	gdnConvW   compute.Tensor
	gdnALog    compute.Tensor
	gdnDtBias  compute.Tensor
	gdnNormW   compute.Tensor
	gdnOutProj compute.Tensor
	gdnConv    compute.Tensor
	gdnRec     compute.Tensor
	gdnRingLen int

	qsaQ      compute.Tensor
	qsaK      compute.Tensor
	qsaV      compute.Tensor
	qsaO      compute.Tensor
	qsaQNorm  compute.Tensor
	qsaKNorm  compute.Tensor
	qsaKCache compute.Tensor
	qsaVCache compute.Tensor
	qsaCurPos int

	moeGate      compute.Tensor
	shGate       compute.Tensor
	shUp         compute.Tensor
	shDown       compute.Tensor
	shGateInp    compute.Tensor
	hasShared    bool
	hasShGateInp bool
}

type qwen4GPUPrefillBufs struct {
	capP         int
	pStreams     compute.Tensor
	pNormed      compute.Tensor
	pDownInj     compute.Tensor
	pDown        compute.Tensor
	pUp          compute.Tensor
	pCollapsed   compute.Tensor
	pAttnOut     compute.Tensor
	pGDNQKVZ     compute.Tensor
	pGDNBA       compute.Tensor
	pGDNCore     compute.Tensor
	pQRaw        compute.Tensor
	pKIn         compute.Tensor
	pVIn         compute.Tensor
	pQSACore     compute.Tensor
	pGateLogits  compute.Tensor
	pMoEOut      compute.Tensor
	pShGate      compute.Tensor
	pShUp        compute.Tensor
	pShMid       compute.Tensor
	pShDown      compute.Tensor
	pGatherX     compute.Tensor
	pExpG        compute.Tensor
	pExpU        compute.Tensor
	pExpMid      compute.Tensor
	pExpDown     compute.Tensor
	pDevRowIDs   compute.Tensor
	pDevWeights  compute.Tensor
	pPLEGathered compute.Tensor
	pPLEKey      compute.Tensor
	pPLEVal      compute.Tensor
	pPLEKeyNorm  compute.Tensor
	pPLEQNorm    compute.Tensor
	pPLEGV       compute.Tensor
	pPLEConvIn   compute.Tensor
	pleHostBuf   []float32
	pBatchLogits compute.Tensor
	pBatchLogCap int
}

type qwen4MoeGPUSession struct {
	s           *Session
	be          compute.Backend
	ops         compute.Qwen4MoeKernelOps
	fastOps     compute.Qwen4MoeDecodeFastOps
	hybrid      *qwen4HybridMoE
	pool        *qwen4ExpertVRAMLRU
	params      *Qwen4MoeForwardParams
	cursor      *MRoPECursor
	maxPos      int
	maxPosLimit int
	hcCount     int
	hcRank      int
	hidden      int
	hcDim       int
	eps         float32
	gain1p      bool

	maxConvDim    int
	maxVDim       int
	maxNVHeads    int
	maxQProj      int
	maxQDim       int
	maxKVDim      int
	maxNumExperts int
	maxTopK       int
	maxMoEInter   int
	maxShInter    int

	dStreams       compute.Tensor
	dNormed        compute.Tensor
	dDownInj       compute.Tensor
	dDown          compute.Tensor
	dUp            compute.Tensor
	dCollapsed     compute.Tensor
	dAttnOut       compute.Tensor
	dGDNQKVZ       compute.Tensor
	dGDNBA         compute.Tensor
	dGDNConv       compute.Tensor
	dGDNCore       compute.Tensor
	dQRaw          compute.Tensor
	dKIn           compute.Tensor
	dVIn           compute.Tensor
	dQBuf          compute.Tensor
	dGateBuf       compute.Tensor
	dQSACore       compute.Tensor
	dGateLogits    compute.Tensor
	dMoEOut        compute.Tensor
	dShGate        compute.Tensor
	dShUp          compute.Tensor
	dShMid         compute.Tensor
	dShDown        compute.Tensor
	dExpG          compute.Tensor
	dExpU          compute.Tensor
	dExpMid        compute.Tensor
	dExpDown       compute.Tensor
	dTopIDs        compute.Tensor
	dExpW          compute.Tensor
	dLogits        compute.Tensor
	dArgmaxIdx     compute.Tensor
	greedyRetained bool
	graphReady     bool
	graphEagerWarm bool
	graphDisabled  bool
	graphStart     int
	graphEnd       int
	graphHasHead   bool
	dQ8Scratch     compute.Tensor

	hasPLE       bool
	pleLayerIdx  int
	pleState     *Qwen4MoePLEState
	devPLE       *qwen4DevicePLE
	pleRingLen   int
	pleRingCap   int
	dPLEGathered compute.Tensor
	dPLEKey      compute.Tensor
	dPLEVal      compute.Tensor
	dPLEKeyNorm  compute.Tensor
	dPLEQNorm    compute.Tensor
	dPLEGV       compute.Tensor
	dPLEConvIn   compute.Tensor
	dPLERing     compute.Tensor
	pleKeyW      compute.Tensor
	pleValW      compute.Tensor
	pleNormKeyW  compute.Tensor
	pleNormQryW  compute.Tensor
	pleNormConvW compute.Tensor
	pleConvW     compute.Tensor

	outHCNorm compute.Tensor
	outHCDown compute.Tensor
	outHCUp   compute.Tensor
	lmHeadW   compute.Tensor

	prefillBufs  *qwen4GPUPrefillBufs
	prefillArena *qwen4PrefillArena

	layers   []qwen4GPULayer
	owned    []compute.Tensor
	embedBuf []float32
	pleBuf   []float32
	gatePtrs []unsafe.Pointer
	upPtrs   []unsafe.Pointer
	downPtrs []unsafe.Pointer
}

type qwen4SmallWeightKey struct {
	m   *Model
	be  compute.Backend
	key string
}

var qwen4SmallWeightCache sync.Map

func qwen4DecodeFastEnabled() bool {
	return os.Getenv("TRANTOR_QWEN4_DECODE_FAST") != "0"
}

func qwen4InitialAllocMaxPos(resolvedInitial int, be compute.Backend) int {
	if resolvedInitial <= 0 {
		return 1
	}
	if os.Getenv("TRANTOR_QWEN4_MAX_POS") != "" {
		return resolvedInitial
	}
	capInit := 1024
	if total, _, ok := compute.DeviceMemoryInfo(be); ok && total >= qwen4AllVRAMThresholdBytes {
		capInit = 2048
	}
	if resolvedInitial < capInit {
		return resolvedInitial
	}
	return capInit
}

func (g *qwen4MoeGPUSession) allocZeroDetached(shape []int, label string) (compute.Tensor, error) {
	if zOps, ok := g.be.(compute.Qwen4MoeZeroAllocOps); ok && zOps != nil {
		t, err := zOps.Qwen4MoeAllocZeroF32(shape, compute.MemoryActivation, label)
		if err != nil {
			return compute.Tensor{}, err
		}
		if t.Buf() == nil {
			return compute.Tensor{}, fmt.Errorf("qwen4moe gpu: zero alloc %s returned nil buffer", label)
		}
		return t, nil
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	t := uploadHostF32Class(g.be, shape, make([]float32, n), compute.MemoryActivation, label)
	if t.Buf() == nil {
		return compute.Tensor{}, fmt.Errorf("qwen4moe gpu: upload zero %s returned nil buffer", label)
	}
	return t, nil
}

func (g *qwen4MoeGPUSession) allocZero(shape []int, label string) compute.Tensor {
	t, err := g.allocZeroDetached(shape, label)
	if err != nil {
		panic(err)
	}
	g.owned = append(g.owned, t)
	return t
}

func (g *qwen4MoeGPUSession) uploadSmallF32(data []float32, shape []int, label string) compute.Tensor {
	if len(data) == 0 {
		return compute.Tensor{}
	}
	t := uploadHostF32Class(g.be, shape, data, compute.MemoryWeights, label)
	g.owned = append(g.owned, t)
	return t
}

func (g *qwen4MoeGPUSession) uploadSmallWeightCached(cacheKey string, data []float32, shape []int, label string) compute.Tensor {
	if len(data) == 0 {
		return compute.Tensor{}
	}
	if g.s == nil || g.s.M == nil {
		return g.uploadSmallF32(data, shape, label)
	}
	k := qwen4SmallWeightKey{m: g.s.M, be: g.be, key: cacheKey}
	if v, ok := qwen4SmallWeightCache.Load(k); ok {
		return v.(compute.Tensor)
	}
	t := uploadHostF32Class(g.be, shape, data, compute.MemoryWeights, label)
	if actual, loaded := qwen4SmallWeightCache.LoadOrStore(k, t); loaded {
		g.be.Free(t)
		return actual.(compute.Tensor)
	}
	return t
}

func (s *Session) tryInitQwen4MoeGPUSession() *qwen4MoeGPUSession {
	if s == nil || s.M == nil || s.Backend == nil {
		return nil
	}
	if s.qwen4GPU != nil {
		return s.qwen4GPU
	}
	ops, ok := s.Backend.(compute.Qwen4MoeKernelOps)
	if !ok || ops == nil {
		return nil
	}
	hybrid := s.M.ensureQwen4HybridMoE(s.Backend)
	var pool *qwen4ExpertVRAMLRU
	if hybrid == nil {
		pool = s.M.ensureQwen4ExpertPool(s.Backend)
		if pool == nil {
			return nil
		}
	}
	params, err := s.M.buildQwen4MoeForwardParams()
	if err != nil {
		return nil
	}
	for _, lp := range params.Layers {
		if lp.HCAttn.DownInjectName == "" || lp.HCFFN.DownInjectName == "" {
			return nil
		}
		if lp.Kind == "linear_attention" {
			if lp.GDN == nil || lp.GDN.InProjQKVGateName == "" || lp.GDN.InProjBAName == "" || lp.GDN.OutProjName == "" {
				return nil
			}
			if lp.GDN.KHeadDim > 256 || lp.GDN.VHeadDim > 256 {
				return nil
			}
		} else if lp.Kind == "full_attention" {
			if lp.QSA == nil || lp.QSA.QProjName == "" || lp.QSA.KProjName == "" || lp.QSA.VProjName == "" || lp.QSA.OProjName == "" {
				return nil
			}
			if lp.QSA.HeadDim > 256 {
				return nil
			}
		} else {
			return nil
		}
		if lp.MoE == nil || lp.MoE.GateName == "" {
			return nil
		}
	}
	if params.LMHeadName == "" || params.OutputHC.DownName == "" || params.OutputHC.UpName == "" {
		return nil
	}

	maxPos, maxPosLimit := resolveQwen4GPUMaxPos(s.M.Cfg, s.Backend, s.ContextTokens)
	maxPos = qwen4InitialAllocMaxPos(maxPos, s.Backend)
	hc := params.HCCount
	if hc <= 0 {
		hc = 4
	}
	hcRank := params.HCLowRank
	if hcRank <= 0 {
		hcRank = 256
	}
	h := params.HiddenSize
	hcDim := hc * h

	var fastOps compute.Qwen4MoeDecodeFastOps
	if qwen4DecodeFastEnabled() {
		fastOps, _ = s.Backend.(compute.Qwen4MoeDecodeFastOps)
	}
	g := &qwen4MoeGPUSession{
		s:           s,
		be:          s.Backend,
		ops:         ops,
		fastOps:     fastOps,
		hybrid:      hybrid,
		pool:        pool,
		params:      params,
		cursor:      NewMRoPECursor(true),
		maxPos:      maxPos,
		maxPosLimit: maxPosLimit,
		hcCount:     hc,
		hcRank:      hcRank,
		hidden:      h,
		hcDim:       hcDim,
		eps:         params.Eps,
		gain1p:      params.NormGain1p,
		layers:      make([]qwen4GPULayer, len(params.Layers)),
		embedBuf:    make([]float32, hcDim),
		pleBuf:      make([]float32, h),
	}

	g.dStreams = g.allocZero([]int{hcDim}, "qwen4-gpu-streams")
	g.dNormed = g.allocZero([]int{hcDim}, "qwen4-gpu-normed")
	g.dDownInj = g.allocZero([]int{hcRank + hc}, "qwen4-gpu-downinj")
	g.dDown = g.allocZero([]int{hcRank}, "qwen4-gpu-down")
	g.dUp = g.allocZero([]int{hcDim}, "qwen4-gpu-up")
	g.dCollapsed = g.allocZero([]int{h}, "qwen4-gpu-collapsed")
	g.dAttnOut = g.allocZero([]int{h}, "qwen4-gpu-attnout")
	g.dMoEOut = g.allocZero([]int{h}, "qwen4-gpu-moe-out")
	g.dLogits = g.allocZero([]int{params.VocabSize}, "qwen4-gpu-logits")
	g.dArgmaxIdx = g.allocZero([]int{1}, "qwen4-gpu-argmax-idx")

	for l, lp := range params.Layers {
		gl := &g.layers[l]
		gl.kind = lp.Kind
		gl.hcAttnNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:hc-attn-norm", l), lp.HCAttn.Norm, []int{hcDim}, "qwen4-hc-attn-norm")
		gl.hcAttnDownInj = s.glmDsaWeightHAL(lp.HCAttn.DownInjectName, hcRank+hc, hcDim)
		gl.hcAttnUp = s.glmDsaWeightHAL(lp.HCAttn.UpName, hcDim, hcRank)
		gl.hcFFNNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:hc-ffn-norm", l), lp.HCFFN.Norm, []int{hcDim}, "qwen4-hc-ffn-norm")
		gl.hcFFNDownInj = s.glmDsaWeightHAL(lp.HCFFN.DownInjectName, hcRank+hc, hcDim)
		gl.hcFFNUp = s.glmDsaWeightHAL(lp.HCFFN.UpName, hcDim, hcRank)

		if lp.Kind == "linear_attention" {
			kDim := lp.GDN.NumKHeads * lp.GDN.KHeadDim
			vDim := lp.GDN.NumVHeads * lp.GDN.VHeadDim
			convDim := 2*kDim + vDim
			convK := lp.GDN.ConvKernel
			if convK <= 0 {
				convK = 4
			}
			if convDim > g.maxConvDim {
				g.maxConvDim = convDim
			}
			if vDim > g.maxVDim {
				g.maxVDim = vDim
			}
			if lp.GDN.NumVHeads > g.maxNVHeads {
				g.maxNVHeads = lp.GDN.NumVHeads
			}
			gl.gdnQKVGate = s.glmDsaWeightHAL(lp.GDN.InProjQKVGateName, convDim+vDim, h)
			gl.gdnBA = s.glmDsaWeightHAL(lp.GDN.InProjBAName, 2*lp.GDN.NumVHeads, h)
			gl.gdnConvW = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-convw", l), lp.GDN.Conv1d, []int{convDim * convK}, "qwen4-gdn-convw")
			gl.gdnALog = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-alog", l), lp.GDN.ALog, []int{lp.GDN.NumVHeads}, "qwen4-gdn-alog")
			gl.gdnDtBias = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-dtbias", l), lp.GDN.DtBias, []int{lp.GDN.NumVHeads}, "qwen4-gdn-dtbias")
			gl.gdnNormW = g.uploadSmallWeightCached(fmt.Sprintf("L%d:gdn-normw", l), lp.GDN.Norm, []int{lp.GDN.VHeadDim}, "qwen4-gdn-normw")
			gl.gdnOutProj = s.glmDsaWeightHAL(lp.GDN.OutProjName, h, vDim)
			if convK > 1 {
				gl.gdnConv = g.allocZero([]int{(convK - 1) * convDim}, "qwen4-gdn-conv-ring")
			}
			gl.gdnRec = g.allocZero([]int{lp.GDN.NumVHeads * lp.GDN.KHeadDim * lp.GDN.VHeadDim}, "qwen4-gdn-rec")
		} else {
			qFull := lp.QSA.NumHeads * lp.QSA.HeadDim
			qProj := qFull
			if lp.QSA.OutputGateSigmoid {
				qProj = 2 * qFull
			}
			kvDim := lp.QSA.NumKVHeads * lp.QSA.HeadDim
			if qProj > g.maxQProj {
				g.maxQProj = qProj
			}
			if qFull > g.maxQDim {
				g.maxQDim = qFull
			}
			if kvDim > g.maxKVDim {
				g.maxKVDim = kvDim
			}
			gl.qsaQ = s.glmDsaWeightHAL(lp.QSA.QProjName, qProj, h)
			gl.qsaK = s.glmDsaWeightHAL(lp.QSA.KProjName, kvDim, h)
			gl.qsaV = s.glmDsaWeightHAL(lp.QSA.VProjName, kvDim, h)
			gl.qsaO = s.glmDsaWeightHAL(lp.QSA.OProjName, h, qFull)
			gl.qsaQNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:qsa-qnorm", l), lp.QSA.QNorm, []int{lp.QSA.HeadDim}, "qwen4-qsa-qnorm")
			gl.qsaKNorm = g.uploadSmallWeightCached(fmt.Sprintf("L%d:qsa-knorm", l), lp.QSA.KNorm, []int{lp.QSA.HeadDim}, "qwen4-qsa-knorm")
			gl.qsaKCache = g.allocZero([]int{maxPos * kvDim}, "qwen4-qsa-kcache")
			gl.qsaVCache = g.allocZero([]int{maxPos * kvDim}, "qwen4-qsa-vcache")
		}

		if lp.MoE.NumExperts > g.maxNumExperts {
			g.maxNumExperts = lp.MoE.NumExperts
		}
		if lp.MoE.TopK > g.maxTopK {
			g.maxTopK = lp.MoE.TopK
		}
		if lp.MoE.MoEInter > g.maxMoEInter {
			g.maxMoEInter = lp.MoE.MoEInter
		}
		gl.moeGate = s.glmDsaWeightHAL(lp.MoE.GateName, lp.MoE.NumExperts, h)
		if lp.MoE.SharedInter > 0 && lp.MoE.SharedGateName != "" && lp.MoE.SharedUpName != "" && lp.MoE.SharedDownName != "" {
			gl.hasShared = true
			if lp.MoE.SharedInter > g.maxShInter {
				g.maxShInter = lp.MoE.SharedInter
			}
			gl.shGate = s.glmDsaWeightHAL(lp.MoE.SharedGateName, lp.MoE.SharedInter, h)
			gl.shUp = s.glmDsaWeightHAL(lp.MoE.SharedUpName, lp.MoE.SharedInter, h)
			gl.shDown = s.glmDsaWeightHAL(lp.MoE.SharedDownName, h, lp.MoE.SharedInter)
			if len(lp.MoE.SharedGateInp) >= h {
				gl.hasShGateInp = true
				gl.shGateInp = g.uploadSmallWeightCached(fmt.Sprintf("L%d:sh-gate-inp", l), lp.MoE.SharedGateInp[:h], []int{h}, "qwen4-sh-gate-inp")
			}
		}
	}

	if g.maxConvDim > 0 {
		g.dGDNQKVZ = g.allocZero([]int{g.maxConvDim + g.maxVDim}, "qwen4-gpu-gdn-qkvz")
		g.dGDNBA = g.allocZero([]int{2 * g.maxNVHeads}, "qwen4-gpu-gdn-ba")
		g.dGDNConv = g.allocZero([]int{g.maxConvDim}, "qwen4-gpu-gdn-convout")
		g.dGDNCore = g.allocZero([]int{g.maxVDim}, "qwen4-gpu-gdn-core")
	}
	if g.maxQDim > 0 {
		g.dQRaw = g.allocZero([]int{g.maxQProj}, "qwen4-gpu-qraw")
		g.dKIn = g.allocZero([]int{g.maxKVDim}, "qwen4-gpu-kin")
		g.dVIn = g.allocZero([]int{g.maxKVDim}, "qwen4-gpu-vin")
		g.dQBuf = g.allocZero([]int{g.maxQDim}, "qwen4-gpu-qbuf")
		g.dGateBuf = g.allocZero([]int{g.maxQDim}, "qwen4-gpu-gatebuf")
		g.dQSACore = g.allocZero([]int{g.maxQDim}, "qwen4-gpu-qsacore")
	}
	if g.maxNumExperts > 0 {
		g.dGateLogits = g.allocZero([]int{g.maxNumExperts}, "qwen4-gpu-gatelogits")
	}
	if g.maxShInter > 0 {
		g.dShGate = g.allocZero([]int{g.maxShInter}, "qwen4-gpu-shgate")
		g.dShUp = g.allocZero([]int{g.maxShInter}, "qwen4-gpu-shup")
		g.dShMid = g.allocZero([]int{g.maxShInter}, "qwen4-gpu-shmid")
		g.dShDown = g.allocZero([]int{h}, "qwen4-gpu-shdown")
	}
	if g.maxTopK > 0 && g.maxMoEInter > 0 {
		g.dExpG = g.allocZero([]int{g.maxTopK * g.maxMoEInter}, "qwen4-gpu-expg")
		g.dExpU = g.allocZero([]int{g.maxTopK * g.maxMoEInter}, "qwen4-gpu-expu")
		g.dExpMid = g.allocZero([]int{g.maxTopK * g.maxMoEInter}, "qwen4-gpu-expmid")
		g.dExpDown = g.allocZero([]int{g.maxTopK * h}, "qwen4-gpu-expdown")
		g.dTopIDs = g.allocZero([]int{g.maxTopK}, "qwen4-gpu-topids")
		g.dExpW = g.allocZero([]int{g.maxTopK}, "qwen4-gpu-expw")
		g.gatePtrs = make([]unsafe.Pointer, g.maxTopK)
		g.upPtrs = make([]unsafe.Pointer, g.maxTopK)
		g.downPtrs = make([]unsafe.Pointer, g.maxTopK)
	}
	q8MaxIn := hcDim
	if g.maxVDim > q8MaxIn {
		q8MaxIn = g.maxVDim
	}
	if g.maxQDim > q8MaxIn {
		q8MaxIn = g.maxQDim
	}
	if g.maxShInter > q8MaxIn {
		q8MaxIn = g.maxShInter
	}
	if h > q8MaxIn {
		q8MaxIn = h
	}
	g.dQ8Scratch = g.allocZero([]int{q8MaxIn * 2}, "qwen4-gpu-q8scratch")
	if g.fastOps != nil {
		_ = g.fastOps.Qwen4MoeEnsureDecodeScratchFast(q8MaxIn, g.maxMoEInter, g.maxTopK)
	}

	if params.PLE != nil && params.PLE.LookupRow != nil && params.PLE.KeyProjName != "" && params.PLE.ValueProjName != "" {
		ple := params.PLE
		g.hasPLE = true
		g.pleLayerIdx = ple.LayerIdx
		g.pleState = NewQwen4MoePLEState(ple)
		convK := ple.ConvKernel
		if convK <= 0 {
			convK = 4
		}
		dil := ple.ConvDilation
		if dil <= 0 {
			dil = 3
		}
		g.pleRingCap = (convK - 1) * dil
		g.dPLEGathered = g.allocZero([]int{h}, "qwen4-ple-gathered")
		g.dPLEKey = g.allocZero([]int{hcDim}, "qwen4-ple-key")
		g.dPLEVal = g.allocZero([]int{h}, "qwen4-ple-val")
		g.dPLEKeyNorm = g.allocZero([]int{hcDim}, "qwen4-ple-knorm")
		g.dPLEQNorm = g.allocZero([]int{hcDim}, "qwen4-ple-qnorm")
		g.dPLEGV = g.allocZero([]int{hcDim}, "qwen4-ple-gv")
		g.dPLEConvIn = g.allocZero([]int{hcDim}, "qwen4-ple-convin")
		if g.pleRingCap > 0 {
			g.dPLERing = g.allocZero([]int{g.pleRingCap * hcDim}, "qwen4-ple-ring")
		}
		g.pleKeyW = s.glmDsaWeightHAL(ple.KeyProjName, hcDim, h)
		g.pleValW = s.glmDsaWeightHAL(ple.ValueProjName, h, h)
		g.pleNormKeyW = g.uploadSmallWeightCached("ple:nkw", ple.NormKey, []int{hcDim}, "qwen4-ple-nkw")
		g.pleNormQryW = g.uploadSmallWeightCached("ple:nqw", ple.NormQuery, []int{hcDim}, "qwen4-ple-nqw")
		g.pleNormConvW = g.uploadSmallWeightCached("ple:ncw", ple.NormConv, []int{hcDim}, "qwen4-ple-ncw")
		g.pleConvW = g.uploadSmallWeightCached("ple:cw", ple.Conv1d, []int{hcDim * convK}, "qwen4-ple-cw")
	}

	g.outHCNorm = g.uploadSmallWeightCached("out:hc-norm", params.OutputHC.Norm, []int{hcDim}, "qwen4-out-hc-norm")
	g.outHCDown = s.glmDsaWeightHAL(params.OutputHC.DownName, hcRank, hcDim)
	g.outHCUp = s.glmDsaWeightHAL(params.OutputHC.UpName, hcDim, hcRank)
	g.lmHeadW = s.glmDsaWeightHAL(params.LMHeadName, params.VocabSize, h)

	if g.hasPLE {
		g.devPLE = tryInitQwen4DevicePLE(s.M, s.Backend, params.PLE, g.pleState)
	}
	if hybrid != nil && hybrid.isAllVRAM() {
		if pool := qwen4GetPrefillPool(s.M, s.Backend); pool != nil {
			pool.mu.Lock()
			needWarm := !pool.warmed
			pool.warmed = true
			pool.mu.Unlock()
			if needWarm {
				g.warmPrefillArena()
			}
		} else {
			g.warmPrefillArena()
		}
	}
	if hybrid != nil && !hybrid.isAllVRAM() {
		gStride, uStride, dStride := 0, 0, 0
		for l := range hybrid.vramLayers {
			if hybrid.vramLayers[l].isMapped {
				gStride = hybrid.vramLayers[l].gateStride
				uStride = hybrid.vramLayers[l].upStride
				dStride = hybrid.vramLayers[l].downStride
				break
			}
		}
		if gStride > 0 {
			reserveMB := 2048
			if os.Getenv("TRANTOR_QWEN4_PREFILL_FAST") != "0" {
				reserveMB = 3584
			}
			if v := os.Getenv("TRANTOR_QWEN4_LRU_RESERVE_MB"); v != "" {
				if n, err := strconv.Atoi(v); err == nil && n >= 256 {
					reserveMB = n
				}
			}
			slots := ops.Qwen4MoeLRUInit(hybrid.numLayers, hybrid.numExperts, gStride, uStride, dStride, reserveMB)
			if slots > 0 {
				for l := range hybrid.vramLayers {
					if hybrid.vramLayers[l].isMapped {
						ops.Qwen4MoeLRURegisterLayer(l, hybrid.vramLayers[l].gatePtr, hybrid.vramLayers[l].upPtr, hybrid.vramLayers[l].downPtr)
					}
				}
			}
		}
	}
	g.graphStart = 0
	if g.hybrid != nil {
		g.graphEnd = g.graphStart
		for g.graphEnd < len(g.layers) && g.hybrid.isVRAMLayer(g.graphEnd) {
			g.graphEnd++
		}
	}
	g.graphHasHead = g.graphEnd == len(g.layers)
	if g.hybrid == nil || g.graphEnd <= g.graphStart || os.Getenv("TRANTOR_QWEN4_NO_GRAPH") == "1" {
		g.graphDisabled = true
	}
	s.qwen4GPU = g
	return g
}

func resolveQwen4GPUMaxPos(cfg Config, be compute.Backend, sessionContextTokens int) (int, int) {
	limit := cfg.MaxPositionEmbeddings
	if limit <= 0 {
		limit = 32768
	}
	if sessionContextTokens > 0 {
		limit = sessionContextTokens
		if cfg.MaxPositionEmbeddings > 0 && limit > cfg.MaxPositionEmbeddings {
			limit = cfg.MaxPositionEmbeddings
		}
	}
	if v := os.Getenv("TRANTOR_QWEN4_MAX_POS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			limit = n
			if cfg.MaxPositionEmbeddings > 0 && limit > cfg.MaxPositionEmbeddings {
				limit = cfg.MaxPositionEmbeddings
			}
		}
	}
	initial := 4096
	if total, _, ok := compute.DeviceMemoryInfo(be); ok && total >= qwen4AllVRAMThresholdBytes {
		initial = 32768
	}
	if initial > limit {
		initial = limit
	}
	if initial < 1 {
		initial = 1
	}
	return initial, limit
}

func (g *qwen4MoeGPUSession) ensurePrefillBufs(capP int) *qwen4GPUPrefillBufs {
	if capP > qwen4GPUPrefillPanelCap {
		capP = qwen4GPUPrefillPanelCap
	}
	a := g.acquirePrefillArena()
	if a.bufs != nil && a.bufs.capP >= capP {
		g.prefillBufs = a.bufs
		return a.bufs
	}
	a.freeAll(g.be)
	b := &qwen4GPUPrefillBufs{
		capP:        capP,
		pStreams:    g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-streams"),
		pNormed:     g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-normed"),
		pDownInj:    g.allocArenaZero(a, []int{capP * (g.hcRank + g.hcCount)}, "qwen4-p-downinj"),
		pDown:       g.allocArenaZero(a, []int{capP * g.hcRank}, "qwen4-p-down"),
		pUp:         g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-up"),
		pCollapsed:  g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-collapsed"),
		pAttnOut:    g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-attnout"),
		pGateLogits: g.allocArenaZero(a, []int{capP * g.maxNumExperts}, "qwen4-p-gatelogits"),
		pMoEOut:     g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-moeout"),
		pGatherX:    g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-gatherx"),
		pExpG:       g.allocArenaZero(a, []int{capP * g.maxMoEInter}, "qwen4-p-expg"),
		pExpU:       g.allocArenaZero(a, []int{capP * g.maxMoEInter}, "qwen4-p-expu"),
		pExpMid:     g.allocArenaZero(a, []int{capP * g.maxMoEInter}, "qwen4-p-expmid"),
		pExpDown:    g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-expdown"),
		pDevRowIDs:  g.allocArenaZero(a, []int{capP}, "qwen4-p-rowids"),
		pDevWeights: g.allocArenaZero(a, []int{capP}, "qwen4-p-weights"),
	}
	if g.maxConvDim > 0 {
		b.pGDNQKVZ = g.allocArenaZero(a, []int{capP * (g.maxConvDim + g.maxVDim)}, "qwen4-p-qkvz")
		b.pGDNBA = g.allocArenaZero(a, []int{capP * 2 * g.maxNVHeads}, "qwen4-p-ba")
		b.pGDNCore = g.allocArenaZero(a, []int{capP * g.maxVDim}, "qwen4-p-gdncore")
	}
	if g.maxQDim > 0 {
		b.pQRaw = g.allocArenaZero(a, []int{capP * g.maxQProj}, "qwen4-p-qraw")
		b.pKIn = g.allocArenaZero(a, []int{capP * g.maxKVDim}, "qwen4-p-kin")
		b.pVIn = g.allocArenaZero(a, []int{capP * g.maxKVDim}, "qwen4-p-vin")
		b.pQSACore = g.allocArenaZero(a, []int{capP * g.maxQDim}, "qwen4-p-qsacore")
	}
	if g.maxShInter > 0 {
		b.pShGate = g.allocArenaZero(a, []int{capP * g.maxShInter}, "qwen4-p-shgate")
		b.pShUp = g.allocArenaZero(a, []int{capP * g.maxShInter}, "qwen4-p-shup")
		b.pShMid = g.allocArenaZero(a, []int{capP * g.maxShInter}, "qwen4-p-shmid")
		b.pShDown = g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-shdown")
	}
	if g.hasPLE {
		b.pPLEGathered = g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-ple-gathered")
		b.pPLEKey = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-key")
		b.pPLEVal = g.allocArenaZero(a, []int{capP * g.hidden}, "qwen4-p-ple-val")
		b.pPLEKeyNorm = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-knorm")
		b.pPLEQNorm = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-qnorm")
		b.pPLEGV = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-gv")
		b.pPLEConvIn = g.allocArenaZero(a, []int{capP * g.hcDim}, "qwen4-p-ple-convin")
		b.pleHostBuf = make([]float32, capP*g.hidden)
	}
	a.bufs = b
	g.prefillBufs = b
	return b
}

func (g *qwen4MoeGPUSession) Close() {
	if g == nil {
		return
	}
	qwen4GraphMu.Lock()
	if g.ops != nil && qwen4GraphOwner == g {
		g.ops.Qwen4MoeGraphReset()
		qwen4GraphOwner = nil
	}
	g.graphReady = false
	qwen4GraphMu.Unlock()
	if g.devPLE != nil {
		g.devPLE.Close()
		g.devPLE = nil
	}
	qwen4ReleaseFastPrefillState(g)
	g.releasePrefillArena()
	for _, t := range g.owned {
		g.be.Free(t)
	}
	g.owned = nil
	g.prefillBufs = nil
}

func (s *Session) closeQwen4MoeGPU() {
	if s != nil && s.qwen4GPU != nil {
		s.qwen4GPU.Close()
		s.qwen4GPU = nil
	}
}
