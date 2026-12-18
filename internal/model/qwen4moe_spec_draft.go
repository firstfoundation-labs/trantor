package model

import (
	"fmt"

	"firstfoundation.si/trantor/internal/qwen4exp"
)

type Qwen4MoeMTPHead struct {
	Params          *Qwen4MoeMTPParams
	HiddenSize      int
	HCCount         int
	VocabSize       int
	Eps             float32
	NormGain1p      bool
	SingleStream    bool
	PreFCNormEmbed  []float32
	PreFCNormHidden []float32
	FusedFC         []float32
	FusedFCName     string
	FCEmbed         []float32
	FCEmbedName     string
	FCHidden        []float32
	FCHiddenName    string
	InputNorm       []float32
	PostAttnNorm    []float32
	FinalNorm       []float32
	DenseInter      int
	DenseGate       []float32
	DenseUp         []float32
	DenseDown       []float32
	DenseGateName   string
	DenseUpName     string
	DenseDownName   string
	Linear          Qwen4LinearFunc
	EmbedLookup     func(tokenID int) []float32
	LMHead          func(hidden []float32) []float32
	LMHeadArgmax    func(hidden []float32) (int, bool)
	MTPQSA          *Qwen4MoeQSALayerState
	ModelRevision   string
	ForwardPath     string
	SidecarPath     string
}

func HasQwen4MoeMTPLayer0(m *Model) bool {
	if m == nil {
		return false
	}
	return qwen4exp.MTPLayer0Present(func(suffix string) bool {
		if m.manifest != nil && qwen4MoeHasTensor(m.manifest, suffix) {
			return true
		}
		return qwen4MoeResolveName(m, suffix) != ""
	})
}

func qwen4MoeResolveAny(m *Model, suffixes ...string) (string, []float32) {
	for _, s := range suffixes {
		if t := qwen4MoeTensor(m, s); t != nil {
			return qwen4MoeResolveName(m, s), t
		}
		if name := qwen4MoeResolveName(m, s); name != "" {
			return name, nil
		}
	}
	return "", nil
}

func LoadQwen4MoeMTPParams(m *Model, lin Qwen4LinearFunc) (*Qwen4MoeMTPHead, bool) {
	if m == nil || !HasQwen4MoeMTPLayer0(m) {
		return nil, false
	}
	cfg := m.Cfg
	hcCount := 4
	hcLowRank := 256
	idxHeads := 4
	idxDim := 128
	idxTopK := 2048
	ropeSec := [3]int{11, 11, 10}
	if cfg.Qwen4Exp != nil {
		if cfg.Qwen4Exp.HCCount > 0 {
			hcCount = cfg.Qwen4Exp.HCCount
		}
		if cfg.Qwen4Exp.HCLowRank > 0 {
			hcLowRank = cfg.Qwen4Exp.HCLowRank
		}
		if cfg.Qwen4Exp.IndexNHeads > 0 {
			idxHeads = cfg.Qwen4Exp.IndexNHeads
		}
		if cfg.Qwen4Exp.IndexHeadDim > 0 {
			idxDim = cfg.Qwen4Exp.IndexHeadDim
		}
		if cfg.Qwen4Exp.IndexTopK > 0 {
			idxTopK = cfg.Qwen4Exp.IndexTopK
		}
		if len(cfg.Qwen4Exp.RopeSections) >= 3 {
			ropeSec = [3]int{cfg.Qwen4Exp.RopeSections[0], cfg.Qwen4Exp.RopeSections[1], cfg.Qwen4Exp.RopeSections[2]}
		}
	}
	eps := float32(cfg.RMSNormEps)
	if eps <= 0 {
		eps = 1e-6
	}
	ropeTheta := cfg.RopeTheta
	if ropeTheta <= 0 {
		ropeTheta = 10000000
	}
	prf := cfg.PartialRotaryFactor
	if prf <= 0 {
		prf = 0.25
	}
	mrope := Qwen4MoeMRoPEConfig{
		HeadDim:             cfg.HeadDim,
		PartialRotaryFactor: prf,
		RopeTheta:           ropeTheta,
		MRoPESection:        ropeSec,
		Interleaved:         true,
	}

	_, preNormEmb := qwen4MoeResolveAny(m, "mtp.pre_fc_norm_embedding.weight", "mtp.enorm.weight")
	_, preNormHid := qwen4MoeResolveAny(m, "mtp.pre_fc_norm_hidden.weight", "mtp.hnorm.weight")
	fusedFCName, fusedFC := qwen4MoeResolveAny(m, "mtp.fc.weight", "mtp.eh_proj.weight")
	fcEmbName, fcEmb := qwen4MoeResolveAny(m, "mtp.fc_embed.weight")
	fcHidName, fcHid := qwen4MoeResolveAny(m, "mtp.fc_hidden.weight")

	lp := "mtp.layers.0."
	hasHC := qwen4MoeResolveName(m, lp+"hc_attn.norm.weight") != "" || qwen4MoeTensor(m, lp+"hc_attn.norm.weight") != nil
	singleStream := !hasHC
	effHC := hcCount
	if singleStream {
		effHC = 1
	}

	buildMHC := func(sub string) Qwen4MoeMHCParams {
		return Qwen4MoeMHCParams{
			HCCount:        effHC,
			HCLowRank:      hcLowRank,
			HiddenSize:     cfg.HiddenSize,
			Eps:            eps,
			NormGain1p:     cfg.NormGain1p,
			Norm:           qwen4MoeTensor(m, lp+sub+".norm.weight"),
			Down:           qwen4MoeTensor(m, lp+sub+".down.weight"),
			Up:             qwen4MoeTensor(m, lp+sub+".up.weight"),
			Inject:         qwen4MoeTensor(m, lp+sub+".inject.weight"),
			DownInject:     qwen4MoeTensor(m, lp+sub+".down_inject.weight"),
			DownName:       qwen4MoeResolveName(m, lp+sub+".down.weight"),
			UpName:         qwen4MoeResolveName(m, lp+sub+".up.weight"),
			InjectName:     qwen4MoeResolveName(m, lp+sub+".inject.weight"),
			DownInjectName: qwen4MoeResolveName(m, lp+sub+".down_inject.weight"),
			Linear:         lin,
		}
	}

	idxRope := mrope
	idxRope.HeadDim = idxDim
	qProjName, qProj := qwen4MoeResolveAny(m, lp+"self_attn.q_proj.weight", "blk.0.attn_q.weight")
	kProjName, kProj := qwen4MoeResolveAny(m, lp+"self_attn.k_proj.weight", "blk.0.attn_k.weight")
	vProjName, vProj := qwen4MoeResolveAny(m, lp+"self_attn.v_proj.weight", "blk.0.attn_v.weight")
	oProjName, oProj := qwen4MoeResolveAny(m, lp+"self_attn.o_proj.weight", "blk.0.attn_output.weight")
	qkvName, qkvProj := qwen4MoeResolveAny(m, lp+"self_attn.qkv_proj.weight")
	_, qNorm := qwen4MoeResolveAny(m, lp+"self_attn.q_norm.weight", "blk.0.attn_q_norm.weight")
	_, kNorm := qwen4MoeResolveAny(m, lp+"self_attn.k_norm.weight", "blk.0.attn_k_norm.weight")
	qFullDim := cfg.NumHeads * cfg.HeadDim
	outputGate := false
	if qFullDim > 0 && cfg.HiddenSize > 0 {
		if len(qProj) == 2*qFullDim*cfg.HiddenSize {
			outputGate = true
		} else if qProjName != "" {
			if meta, ok := m.manifest[qProjName]; ok && len(meta.Shape) >= 1 && meta.Shape[0] == 2*qFullDim {
				outputGate = true
			}
		}
	}
	qsa := &Qwen4MoeQSALayerParams{
		HiddenSize:        cfg.HiddenSize,
		NumHeads:          cfg.NumHeads,
		NumKVHeads:        cfg.NumKVHeads,
		HeadDim:           cfg.HeadDim,
		Eps:               eps,
		NormGain1p:        cfg.NormGain1p,
		OutputGateSigmoid: outputGate,
		MRoPE:             mrope,
		QKVProj:           qkvProj,
		QKVProjName:       qkvName,
		QProj:             qProj,
		KProj:             kProj,
		VProj:             vProj,
		OProj:             oProj,
		QProjName:         qProjName,
		KProjName:         kProjName,
		VProjName:         vProjName,
		OProjName:         oProjName,
		QNorm:             qNorm,
		KNorm:             kNorm,
		Indexer: Qwen4MoeQSAIndexerParams{
			HiddenSize:    cfg.HiddenSize,
			IndexNHeads:   idxHeads,
			IndexKVHeads:  1,
			IndexHeadDim:  idxDim,
			CompressRatio: 4,
			Budget:        idxTopK,
			Eps:           eps,
			NormGain1p:    cfg.NormGain1p,
			MRoPE:         idxRope,
			Linear:        lin,
		},
		Linear: lin,
	}

	_, inputNorm := qwen4MoeResolveAny(m, lp+"input_layernorm.weight", "blk.0.attn_norm.weight")
	_, postAttnNorm := qwen4MoeResolveAny(m, lp+"post_attention_layernorm.weight", "blk.0.post_attention_norm.weight")
	_, finalNorm := qwen4MoeResolveAny(m, "mtp.norm.weight", "output_norm.weight")
	denseGateName, denseGate := qwen4MoeResolveAny(m, lp+"mlp.gate_proj.weight", "blk.0.ffn_gate.weight")
	denseUpName, denseUp := qwen4MoeResolveAny(m, lp+"mlp.up_proj.weight", "blk.0.ffn_up.weight")
	denseDownName, denseDown := qwen4MoeResolveAny(m, lp+"mlp.down_proj.weight", "blk.0.ffn_down.weight")
	denseInter := cfg.IntermediateSize
	if denseInter <= 0 && len(denseGate) > 0 && cfg.HiddenSize > 0 {
		denseInter = len(denseGate) / cfg.HiddenSize
	}

	var moe *Qwen4MoeMoELayerParams
	if qwen4MoeResolveName(m, lp+"mlp.gate.weight") != "" || qwen4MoeTensor(m, lp+"mlp.gate.weight") != nil {
		numExp := cfg.NumExperts
		if numExp <= 0 {
			numExp = 256
		}
		topK := cfg.NumExpertsPerTok
		if topK <= 0 {
			topK = 8
		}
		moeInter := cfg.MoEIntermediateSize
		if moeInter <= 0 {
			moeInter = 512
		}
		moe = &Qwen4MoeMoELayerParams{
			HiddenSize:   cfg.HiddenSize,
			MoEInter:     moeInter,
			NumExperts:   numExp,
			TopK:         topK,
			NormTopKProb: cfg.NormTopKProb,
			Gate:         qwen4MoeTensor(m, lp+"mlp.gate.weight"),
			GateName:     qwen4MoeResolveName(m, lp+"mlp.gate.weight"),
			Linear:       lin,
			LookupExpertSplit: func(e int) (gate, up, down []float32) {
				ep := fmt.Sprintf("%smlp.experts.%d.", lp, e)
				return qwen4MoeTensor(m, ep+"gate_proj.weight"),
					qwen4MoeTensor(m, ep+"up_proj.weight"),
					qwen4MoeTensor(m, ep+"down_proj.weight")
			},
		}
	}

	mtpParams := &Qwen4MoeMTPParams{
		HiddenSize:      cfg.HiddenSize,
		HCCount:         effHC,
		Eps:             eps,
		NormGain1p:      cfg.NormGain1p,
		PreFCNormEmbed:  preNormEmb,
		PreFCNormHidden: preNormHid,
		FCEmbed:         fcEmb,
		FCHidden:        fcHid,
		Layer: Qwen4MoeLayerParams{
			Kind:   "full_attention",
			HCAttn: buildMHC("hc_attn"),
			QSA:    qsa,
			HCFFN:  buildMHC("hc_ffn"),
			MoE:    moe,
		},
	}

	head := &Qwen4MoeMTPHead{
		Params:          mtpParams,
		HiddenSize:      cfg.HiddenSize,
		HCCount:         effHC,
		VocabSize:       cfg.VocabSize,
		Eps:             eps,
		NormGain1p:      cfg.NormGain1p,
		SingleStream:    singleStream,
		PreFCNormEmbed:  preNormEmb,
		PreFCNormHidden: preNormHid,
		FusedFC:         fusedFC,
		FusedFCName:     fusedFCName,
		FCEmbed:         fcEmb,
		FCEmbedName:     fcEmbName,
		FCHidden:        fcHid,
		FCHiddenName:    fcHidName,
		InputNorm:       inputNorm,
		PostAttnNorm:    postAttnNorm,
		FinalNorm:       finalNorm,
		DenseInter:      denseInter,
		DenseGate:       denseGate,
		DenseUp:         denseUp,
		DenseDown:       denseDown,
		DenseGateName:   denseGateName,
		DenseUpName:     denseUpName,
		DenseDownName:   denseDownName,
		Linear:          lin,
		MTPQSA:          NewQwen4MoeQSALayerState(),
		ForwardPath:     "qwen4moe/mtp-layer0",
	}
	return head, true
}

func (h *Qwen4MoeMTPHead) PreLayerFuse(prior, embed []float32) ([]float32, error) {
	if h == nil {
		return nil, fmt.Errorf("qwen4moe mtp: nil head")
	}
	if len(prior) < h.HiddenSize || len(embed) < h.HiddenSize {
		return nil, fmt.Errorf("qwen4moe mtp: short input prior=%d embed=%d hidden=%d", len(prior), len(embed), h.HiddenSize)
	}
	eNorm := qwen4RMSNormVec(embed[:h.HiddenSize], h.PreFCNormEmbed, h.Eps, h.NormGain1p)
	hNorm := qwen4RMSNormVec(prior[:h.HiddenSize], h.PreFCNormHidden, h.Eps, h.NormGain1p)
	if len(h.FusedFC) >= h.HiddenSize*2*h.HiddenSize || (h.Linear != nil && h.FusedFCName != "") {
		cat := make([]float32, 2*h.HiddenSize)
		copy(cat[:h.HiddenSize], eNorm)
		copy(cat[h.HiddenSize:], hNorm)
		return qwen4Proj(h.Linear, h.FusedFCName, h.FusedFC, cat, h.HiddenSize, 2*h.HiddenSize), nil
	}
	pE := qwen4Proj(h.Linear, h.FCEmbedName, h.FCEmbed, eNorm, h.HiddenSize, h.HiddenSize)
	pH := qwen4Proj(h.Linear, h.FCHiddenName, h.FCHidden, hNorm, h.HiddenSize, h.HiddenSize)
	out := make([]float32, h.HiddenSize)
	for i := range out {
		out[i] = pE[i] + pH[i]
	}
	return out, nil
}

func (h *Qwen4MoeMTPHead) runMLP(x []float32) []float32 {
	if h.Params != nil && h.Params.Layer.MoE != nil {
		out, _ := Qwen4MoeMoEStep(h.Params.Layer.MoE, x)
		return out
	}
	if h.DenseInter <= 0 {
		return make([]float32, h.HiddenSize)
	}
	g := qwen4Proj(h.Linear, h.DenseGateName, h.DenseGate, x, h.DenseInter, h.HiddenSize)
	u := qwen4Proj(h.Linear, h.DenseUpName, h.DenseUp, x, h.DenseInter, h.HiddenSize)
	mid := make([]float32, h.DenseInter)
	for i := range mid {
		mid[i] = silu(g[i]) * u[i]
	}
	return qwen4Proj(h.Linear, h.DenseDownName, h.DenseDown, mid, h.HiddenSize, h.DenseInter)
}

func (h *Qwen4MoeMTPHead) stepMTPHidden(prevState []float32, tokenID int, pos MRoPEAxisPosition) ([]float32, []float32, error) {
	if h == nil || h.Params == nil || h.Params.Layer.QSA == nil {
		return nil, nil, fmt.Errorf("qwen4moe mtp: head not configured")
	}
	if h.EmbedLookup == nil || (h.LMHead == nil && h.LMHeadArgmax == nil) {
		return nil, nil, fmt.Errorf("qwen4moe mtp: embed or lm_head missing")
	}
	if h.MTPQSA == nil {
		h.MTPQSA = NewQwen4MoeQSALayerState()
	}
	prior := qwen4CollapseMeanStreams(prevState, h.HiddenSize)
	if len(prior) < h.HiddenSize {
		return nil, nil, fmt.Errorf("qwen4moe mtp: invalid prior hidden state len %d", len(prevState))
	}
	emb := h.EmbedLookup(tokenID)
	fused, err := h.PreLayerFuse(prior, emb)
	if err != nil {
		return nil, nil, err
	}
	x := fused
	if h.SingleStream {
		attnIn := qwen4RMSNormVec(x, h.InputNorm, h.Eps, h.NormGain1p)
		attnOut := Qwen4MoeQSAStep(h.MTPQSA, h.Params.Layer.QSA, attnIn, pos)
		for i := range x {
			x[i] += attnOut[i]
		}
		mlpIn := qwen4RMSNormVec(x, h.PostAttnNorm, h.Eps, h.NormGain1p)
		mlpOut := h.runMLP(mlpIn)
		for i := range x {
			x[i] += mlpOut[i]
		}
		finalH := x
		if len(h.FinalNorm) > 0 {
			finalH = qwen4RMSNormVec(x, h.FinalNorm, h.Eps, h.NormGain1p)
		}
		return finalH, x, nil
	}
	streams := Qwen4MoeInitStreams(fused, h.HCCount)
	streams = Qwen4MoeMHCApplySublayer(streams, h.Params.Layer.HCAttn, func(in []float32) []float32 {
		return Qwen4MoeQSAStep(h.MTPQSA, h.Params.Layer.QSA, in, pos)
	})
	if h.Params.Layer.MoE != nil {
		streams = Qwen4MoeMHCApplySublayer(streams, h.Params.Layer.HCFFN, func(in []float32) []float32 {
			out, _ := Qwen4MoeMoEStep(h.Params.Layer.MoE, in)
			return out
		})
	}
	collapsed := qwen4CollapseMeanStreams(streams, h.HiddenSize)
	return collapsed, streams, nil
}

func (h *Qwen4MoeMTPHead) StepMTP(prevState []float32, tokenID int, pos MRoPEAxisPosition) ([]float32, []float32, error) {
	if h == nil || h.LMHead == nil {
		return nil, nil, fmt.Errorf("qwen4moe mtp: embed or lm_head missing")
	}
	finalH, nextState, err := h.stepMTPHidden(prevState, tokenID, pos)
	if err != nil {
		return nil, nil, err
	}
	return h.LMHead(finalH), nextState, nil
}

func (h *Qwen4MoeMTPHead) DraftTokens(prevState []float32, seedToken int, startPos MRoPEAxisPosition, maxK int, stopSet map[int]struct{}) ([]int, error) {
	if h == nil || maxK <= 0 {
		return nil, nil
	}
	snap := snapshotQSALayerState(h.MTPQSA)
	defer rollbackQSALayerState(h.MTPQSA, snap)
	curState := prevState
	curTok := seedToken
	pos := startPos
	draft := make([]int, 0, maxK)
	for i := 0; i < maxK; i++ {
		finalH, nextState, err := h.stepMTPHidden(curState, curTok, pos)
		if err != nil {
			return draft, err
		}
		var nextTok int
		if h.LMHeadArgmax != nil {
			if tok, ok := h.LMHeadArgmax(finalH); ok {
				nextTok = tok
			} else if h.LMHead != nil {
				nextTok = Qwen4MoeGreedyArgmax(h.LMHead(finalH))
			} else {
				return draft, fmt.Errorf("qwen4moe mtp: lm_head argmax failed")
			}
		} else {
			nextTok = Qwen4MoeGreedyArgmax(h.LMHead(finalH))
		}
		draft = append(draft, nextTok)
		if _, stop := stopSet[nextTok]; stop {
			break
		}
		curTok = nextTok
		curState = nextState
		pos.Temporal++
		pos.Height++
		pos.Width++
	}
	return draft, nil
}

func (h *Qwen4MoeMTPHead) NewGateProposer(modelRev string, cfg qwen4exp.MTPConfig, stateFn func() ([]float32, MRoPEAxisPosition)) (qwen4exp.MTPProposer, error) {
	if h == nil || stateFn == nil {
		return nil, fmt.Errorf("qwen4moe mtp: nil head or state provider")
	}
	fwdPath := h.ForwardPath
	if fwdPath == "" {
		fwdPath = "qwen4moe/mtp-layer0"
	}
	binding := qwen4exp.ProposerBinding{
		Execution: qwen4exp.ExecutionIdentity{
			Engine:        qwen4exp.NativeEngine,
			ForwardPath:   fwdPath,
			FallbackCount: 0,
		},
		ModelRevision: modelRev,
		Config:        cfg,
	}
	return qwen4exp.NewHybridMTPProposer(binding, func(history []int) (qwen4exp.Ngram3Proposal, error) {
		if len(history) == 0 {
			return qwen4exp.Ngram3Proposal{}, fmt.Errorf("qwen4moe mtp: empty history")
		}
		prevState, startPos := stateFn()
		toks, err := h.DraftTokens(prevState, history[len(history)-1], startPos, qwen4exp.MTPNgramSize, nil)
		if err != nil {
			return qwen4exp.Ngram3Proposal{}, err
		}
		var prop qwen4exp.Ngram3Proposal
		for i := 0; i < qwen4exp.MTPNgramSize && i < len(toks); i++ {
			prop.Tokens[i] = toks[i]
		}
		return prop, nil
	})
}

func qwen4CollapseMeanStreams(streams []float32, hidden int) []float32 {
	if hidden <= 0 || len(streams) < hidden {
		return nil
	}
	hc := len(streams) / hidden
	if hc <= 1 {
		return streams[:hidden]
	}
	out := make([]float32, hidden)
	inv := float32(1.0 / float64(hc))
	for c := 0; c < hc; c++ {
		base := c * hidden
		for d := 0; d < hidden; d++ {
			out[d] += streams[base+d] * inv
		}
	}
	return out
}

type qwen4NgramEntry struct {
	nextToken int
	count     int
	lastPos   int
}

const (
	qwen4SamMaxTokensDefault = 65536
	qwen4SamMaxQueryWindow   = 32
	qwen4Ngram4RingBuckets   = 4096
	qwen4Ngram4RingMask      = qwen4Ngram4RingBuckets - 1
	qwen4Ngram4RingSlots     = 4
)

type qwen4SamEdge struct {
	tok  int
	next int
}

type qwen4SamState struct {
	length   int
	link     int
	lastPos  int
	prevPos  int
	nInline  int
	inline   [4]qwen4SamEdge
	overflow map[int]int
}

func (st *qwen4SamState) getEdge(tok int) (int, bool) {
	for i := 0; i < st.nInline; i++ {
		if st.inline[i].tok == tok {
			return st.inline[i].next, true
		}
	}
	if st.overflow != nil {
		nxt, ok := st.overflow[tok]
		return nxt, ok
	}
	return 0, false
}

func (st *qwen4SamState) setEdge(tok, next int) {
	for i := 0; i < st.nInline; i++ {
		if st.inline[i].tok == tok {
			st.inline[i].next = next
			return
		}
	}
	if st.nInline < len(st.inline) {
		st.inline[st.nInline] = qwen4SamEdge{tok: tok, next: next}
		st.nInline++
		return
	}
	if st.overflow == nil {
		st.overflow = make(map[int]int, 8)
	}
	st.overflow[tok] = next
}

func (st *qwen4SamState) cloneEdgesFrom(src *qwen4SamState) {
	st.nInline = src.nInline
	st.inline = src.inline
	if len(src.overflow) > 0 {
		st.overflow = make(map[int]int, len(src.overflow))
		for k, v := range src.overflow {
			st.overflow[k] = v
		}
	} else {
		st.overflow = nil
	}
}

type Qwen4SamLookup struct {
	maxTokens int
	tokens    []int
	states    []qwen4SamState
	last      int
}

func NewQwen4SamLookup(maxTokens int) *Qwen4SamLookup {
	if maxTokens <= 0 {
		maxTokens = qwen4SamMaxTokensDefault
	}
	s := &Qwen4SamLookup{
		maxTokens: maxTokens,
		tokens:    make([]int, 0, 256),
		states:    make([]qwen4SamState, 1, 512),
	}
	s.states[0] = qwen4SamState{link: -1, lastPos: -1, prevPos: -1}
	return s
}

func (s *Qwen4SamLookup) Reset() {
	if s == nil {
		return
	}
	s.tokens = s.tokens[:0]
	s.states = s.states[:1]
	s.states[0] = qwen4SamState{link: -1, lastPos: -1, prevPos: -1}
	s.last = 0
}

func (s *Qwen4SamLookup) Observe(tokens []int) {
	if s == nil || len(tokens) == 0 {
		return
	}
	for _, tok := range tokens {
		s.ObserveOne(tok)
	}
}

func (s *Qwen4SamLookup) ObserveOne(tok int) {
	if s == nil || len(s.tokens) >= s.maxTokens {
		return
	}
	pos := len(s.tokens)
	s.tokens = append(s.tokens, tok)

	cur := len(s.states)
	s.states = append(s.states, qwen4SamState{
		length:  s.states[s.last].length + 1,
		link:    0,
		lastPos: pos,
		prevPos: -1,
	})
	p := s.last
	for p != -1 {
		if _, exists := s.states[p].getEdge(tok); exists {
			break
		}
		s.states[p].setEdge(tok, cur)
		p = s.states[p].link
	}
	if p == -1 {
		s.states[cur].link = 0
	} else {
		q, _ := s.states[p].getEdge(tok)
		if s.states[p].length+1 == s.states[q].length {
			s.states[cur].link = q
			s.states[q].prevPos = s.states[q].lastPos
			s.states[q].lastPos = pos
		} else {
			clone := len(s.states)
			s.states = append(s.states, qwen4SamState{
				length:  s.states[p].length + 1,
				link:    s.states[q].link,
				lastPos: pos,
				prevPos: s.states[q].lastPos,
			})
			s.states[clone].cloneEdgesFrom(&s.states[q])
			for p != -1 {
				if nxt, ok := s.states[p].getEdge(tok); ok && nxt == q {
					s.states[p].setEdge(tok, clone)
					p = s.states[p].link
				} else {
					break
				}
			}
			s.states[q].link = clone
			s.states[cur].link = clone
		}
	}
	s.last = cur
}

func (s *Qwen4SamLookup) Lookup(history []int, maxK, minMatch int, stopSet map[int]struct{}) ([]int, int) {
	if s == nil || maxK <= 0 || len(history) == 0 || len(s.tokens) < 2 {
		return nil, 0
	}
	if minMatch <= 0 {
		minMatch = 2
	}
	start := 0
	if len(history) > qwen4SamMaxQueryWindow {
		start = len(history) - qwen4SamMaxQueryWindow
	}
	st := 0
	matchLen := 0
	for i := start; i < len(history); i++ {
		tok := history[i]
		for st != 0 {
			if _, ok := s.states[st].getEdge(tok); ok {
				break
			}
			st = s.states[st].link
			matchLen = s.states[st].length
		}
		if nxt, ok := s.states[st].getEdge(tok); ok {
			st = nxt
			matchLen++
		}
	}
	tokLen := len(s.tokens)
	for cur := st; cur > 0; cur = s.states[cur].link {
		effLen := matchLen
		if s.states[cur].length < effLen {
			effLen = s.states[cur].length
		}
		if effLen < minMatch {
			break
		}
		candPos := s.states[cur].lastPos
		if candPos < 0 || candPos+1 >= tokLen {
			candPos = s.states[cur].prevPos
		}
		if candPos < 0 || candPos+1 >= tokLen {
			continue
		}
		contPos := candPos + 1
		if contPos < effLen {
			continue
		}
		hBase := len(history) - effLen
		tBase := contPos - effLen
		verified := true
		for j := 0; j < effLen; j++ {
			if s.tokens[tBase+j] != history[hBase+j] {
				verified = false
				break
			}
		}
		if !verified {
			continue
		}
		draft := make([]int, 0, maxK)
		for k := 0; k < maxK && contPos+k < tokLen; k++ {
			tok := s.tokens[contPos+k]
			draft = append(draft, tok)
			if _, stop := stopSet[tok]; stop {
				break
			}
		}
		if len(draft) > 0 {
			return draft, effLen
		}
	}
	return nil, 0
}

type qwen4Ngram4Slot struct {
	hash uint64
	pos  int
}

type qwen4Ngram4Bucket struct {
	slots [qwen4Ngram4RingSlots]qwen4Ngram4Slot
	head  uint8
	count uint8
}

type Qwen4MoeNGramIndex struct {
	minN    int
	maxN    int
	tokens  []int
	sam     *Qwen4SamLookup
	ring4   []qwen4Ngram4Bucket
	latest  map[uint64]int
	nextMap map[uint64][]qwen4NgramEntry
}

func NewQwen4MoeNGramIndex(minN, maxN int) *Qwen4MoeNGramIndex {
	if minN <= 0 {
		minN = 2
	}
	if maxN < minN {
		maxN = minN
	}
	if maxN > 8 {
		maxN = 8
	}
	return &Qwen4MoeNGramIndex{
		minN:    minN,
		maxN:    maxN,
		sam:     NewQwen4SamLookup(qwen4SamMaxTokensDefault),
		ring4:   make([]qwen4Ngram4Bucket, qwen4Ngram4RingBuckets),
		latest:  make(map[uint64]int, 512),
		nextMap: make(map[uint64][]qwen4NgramEntry, 512),
	}
}

func qwen4HashNgram(toks []int) uint64 {
	var h uint64 = 14695981039346656037
	h ^= uint64(len(toks))
	h *= 1099511628211
	for _, t := range toks {
		h ^= uint64(int64(t)) + 0x9e3779b97f4a7c15
		h *= 1099511628211
	}
	return h
}

func (idx *Qwen4MoeNGramIndex) Reset() {
	if idx == nil {
		return
	}
	idx.tokens = idx.tokens[:0]
	if idx.sam != nil {
		idx.sam.Reset()
	}
	clear(idx.ring4)
	clear(idx.latest)
	clear(idx.nextMap)
}

func (idx *Qwen4MoeNGramIndex) Observe(tokens []int) {
	if idx == nil || len(tokens) == 0 {
		return
	}
	for _, tok := range tokens {
		idx.ObserveOne(tok)
	}
}

func (idx *Qwen4MoeNGramIndex) ObserveOne(tok int) {
	if idx == nil {
		return
	}
	pos := len(idx.tokens)
	idx.tokens = append(idx.tokens, tok)
	if idx.sam != nil {
		idx.sam.ObserveOne(tok)
	}
	if pos >= 4 && len(idx.ring4) == qwen4Ngram4RingBuckets {
		key4 := qwen4HashNgram(idx.tokens[pos-4 : pos])
		b := &idx.ring4[key4&qwen4Ngram4RingMask]
		b.slots[b.head] = qwen4Ngram4Slot{hash: key4, pos: pos}
		b.head = (b.head + 1) % qwen4Ngram4RingSlots
		if b.count < qwen4Ngram4RingSlots {
			b.count++
		}
	}
	for n := idx.minN; n <= idx.maxN; n++ {
		if pos >= n {
			start := pos - n
			key := qwen4HashNgram(idx.tokens[start:pos])
			idx.latest[key] = pos
			idx.recordTransition(key, tok, pos)
		}
	}
}

func (idx *Qwen4MoeNGramIndex) draftFrom4GramRing(history []int, maxK int, stopSet map[int]struct{}) ([]int, int) {
	if idx == nil || len(history) < 4 || len(idx.ring4) != qwen4Ngram4RingBuckets || len(idx.tokens) < 5 {
		return nil, 0
	}
	suffix := history[len(history)-4:]
	key4 := qwen4HashNgram(suffix)
	b := &idx.ring4[key4&qwen4Ngram4RingMask]
	for step := 0; step < int(b.count); step++ {
		slotIdx := (int(b.head) - 1 - step + qwen4Ngram4RingSlots*2) % qwen4Ngram4RingSlots
		sl := b.slots[slotIdx]
		if sl.hash != key4 || sl.pos < 4 || sl.pos >= len(idx.tokens) {
			continue
		}
		if idx.tokens[sl.pos-4] != suffix[0] ||
			idx.tokens[sl.pos-3] != suffix[1] ||
			idx.tokens[sl.pos-2] != suffix[2] ||
			idx.tokens[sl.pos-1] != suffix[3] {
			continue
		}
		draft := make([]int, 0, maxK)
		for k := 0; k < maxK && sl.pos+k < len(idx.tokens); k++ {
			tok := idx.tokens[sl.pos+k]
			draft = append(draft, tok)
			if _, stop := stopSet[tok]; stop {
				break
			}
		}
		if len(draft) > 0 {
			return draft, 4
		}
	}
	return nil, 0
}

func (idx *Qwen4MoeNGramIndex) recordTransition(key uint64, nextTok, pos int) {
	entries := idx.nextMap[key]
	for i := range entries {
		if entries[i].nextToken == nextTok {
			entries[i].count++
			entries[i].lastPos = pos
			return
		}
	}
	if len(entries) < 4 {
		idx.nextMap[key] = append(entries, qwen4NgramEntry{nextToken: nextTok, count: 1, lastPos: pos})
		return
	}
	evict := 0
	for i := 1; i < len(entries); i++ {
		if entries[i].count < entries[evict].count ||
			(entries[i].count == entries[evict].count && entries[i].lastPos < entries[evict].lastPos) {
			evict = i
		}
	}
	entries[evict] = qwen4NgramEntry{nextToken: nextTok, count: 1, lastPos: pos}
}

func (idx *Qwen4MoeNGramIndex) bestTransition(suffix []int) (int, bool) {
	key := qwen4HashNgram(suffix)
	entries := idx.nextMap[key]
	if len(entries) == 0 {
		return 0, false
	}
	best := entries[0]
	for i := 1; i < len(entries); i++ {
		if entries[i].count > best.count ||
			(entries[i].count == best.count && entries[i].lastPos > best.lastPos) {
			best = entries[i]
		}
	}
	return best.nextToken, true
}

func (idx *Qwen4MoeNGramIndex) DraftPromptLookup(history []int, maxK int, stopSet map[int]struct{}) ([]int, int) {
	if maxK <= 0 || len(history) == 0 {
		return nil, 0
	}
	if idx != nil && len(idx.tokens) > 0 {
		if idx.sam != nil {
			if draft, matchN := idx.sam.Lookup(history, maxK, idx.minN, stopSet); len(draft) > 0 {
				return draft, matchN
			}
		}
		if idx.minN <= 4 && idx.maxN >= 4 {
			if draft, matchN := idx.draftFrom4GramRing(history, maxK, stopSet); len(draft) > 0 {
				return draft, matchN
			}
		}
		for n := idx.maxN; n >= idx.minN; n-- {
			if len(history) < n {
				continue
			}
			suffix := history[len(history)-n:]
			key := qwen4HashNgram(suffix)
			contPos, ok := idx.latest[key]
			if !ok || contPos < n || contPos >= len(idx.tokens) {
				continue
			}
			match := true
			for j := 0; j < n; j++ {
				if idx.tokens[contPos-n+j] != suffix[j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			draft := make([]int, 0, maxK)
			for k := 0; k < maxK && contPos+k < len(idx.tokens); k++ {
				tok := idx.tokens[contPos+k]
				draft = append(draft, tok)
				if _, stop := stopSet[tok]; stop {
					break
				}
			}
			if len(draft) > 0 {
				return draft, n
			}
		}
	}
	minN := 2
	maxN := 4
	if idx != nil {
		minN = idx.minN
		maxN = idx.maxN
	}
	draft, matchN := Qwen4MoePromptLookupDraft(history, maxK, minN, maxN)
	if len(stopSet) > 0 && len(draft) > 0 {
		for i, tok := range draft {
			if _, stop := stopSet[tok]; stop {
				return draft[:i+1], matchN
			}
		}
	}
	return draft, matchN
}

func (idx *Qwen4MoeNGramIndex) DraftNGramContinuation(history []int, maxK int, stopSet map[int]struct{}) ([]int, int) {
	if idx == nil || maxK <= 0 || len(history) < idx.minN {
		return nil, 0
	}
	work := append([]int(nil), history...)
	draft := make([]int, 0, maxK)
	bestN := 0
	for step := 0; step < maxK; step++ {
		found := false
		for n := idx.maxN; n >= idx.minN; n-- {
			if len(work) < n {
				continue
			}
			tok, ok := idx.bestTransition(work[len(work)-n:])
			if ok {
				if n > bestN {
					bestN = n
				}
				draft = append(draft, tok)
				work = append(work, tok)
				found = true
				if _, stop := stopSet[tok]; stop {
					return draft, bestN
				}
				break
			}
		}
		if !found {
			break
		}
	}
	return draft, bestN
}

func Qwen4MoePromptLookupDraft(history []int, maxK, minN, maxN int) ([]int, int) {
	if maxK <= 0 || len(history) < 2 {
		return nil, 0
	}
	if minN <= 0 {
		minN = 2
	}
	if maxN < minN {
		maxN = minN
	}
	if maxN >= len(history) {
		maxN = len(history) - 1
	}
	for n := maxN; n >= minN; n-- {
		suffix := history[len(history)-n:]
		for pos := len(history) - n - 1; pos >= 0; pos-- {
			match := true
			for j := 0; j < n; j++ {
				if history[pos+j] != suffix[j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			start := pos + n
			end := start + maxK
			if end > len(history) {
				end = len(history)
			}
			if end > start {
				return append([]int(nil), history[start:end]...), n
			}
		}
	}
	return nil, 0
}
