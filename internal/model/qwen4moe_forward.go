package model

import (
	"fmt"
	"io"
	"math"
	"sort"
	"sync"

	"firstfoundation.si/trantor/internal/qwen4exp"
)

func (m *Model) SetQwen4PLELookup(fn func(int64) ([]float32, error), closer io.Closer) {
	if m == nil {
		return
	}
	m.qwen4PLELookup = fn
	m.qwen4PLECloser = closer
}

type Qwen4MoeGDNLayerParams struct {
	HiddenSize        int
	NumKHeads         int
	NumVHeads         int
	KHeadDim          int
	VHeadDim          int
	ConvKernel        int
	Eps               float32
	TiledVHeads       bool
	cpuRows           bool
	InProjQKV         []float32
	InProjZ           []float32
	InProjQKVGate     []float32
	InProjB           []float32
	InProjA           []float32
	InProjBA          []float32
	InProjQKVName     string
	InProjZName       string
	InProjQKVGateName string
	InProjBName       string
	InProjAName       string
	InProjBAName      string
	Conv1d            []float32
	ALog              []float32
	DtBias            []float32
	Norm              []float32
	OutProj           []float32
	OutProjName       string
	Linear            Qwen4LinearFunc
}

type Qwen4MoeGDNLayerState struct {
	Recurrent [][]float32
	Conv      [][]float32
}

func NewQwen4MoeGDNLayerState(numVHeads, kHeadDim, vHeadDim int) *Qwen4MoeGDNLayerState {
	rec := make([][]float32, numVHeads)
	for h := 0; h < numVHeads; h++ {
		rec[h] = make([]float32, kHeadDim*vHeadDim)
	}
	return &Qwen4MoeGDNLayerState{Recurrent: rec}
}

func Qwen4MoeGDNStep(st *Qwen4MoeGDNLayerState, p *Qwen4MoeGDNLayerParams, x []float32) []float32 {
	kDim := p.NumKHeads * p.KHeadDim
	vDim := p.NumVHeads * p.VHeadDim
	convDim := 2*kDim + vDim
	convK := p.ConvKernel
	if convK <= 0 {
		convK = 4
	}
	eps := p.Eps
	if eps <= 0 {
		eps = 1e-6
	}
	var mixed, z []float32
	if len(p.InProjQKVGate) >= (convDim+vDim)*p.HiddenSize || (p.Linear != nil && p.InProjQKVGateName != "") {
		fused := qwen4Proj(p.Linear, p.InProjQKVGateName, p.InProjQKVGate, x, convDim+vDim, p.HiddenSize)
		mixed = append([]float32(nil), fused[:convDim]...)
		z = append([]float32(nil), fused[convDim:convDim+vDim]...)
	} else {
		mixed = qwen4Proj(p.Linear, p.InProjQKVName, p.InProjQKV, x, convDim, p.HiddenSize)
		z = qwen4Proj(p.Linear, p.InProjZName, p.InProjZ, x, vDim, p.HiddenSize)
	}
	var b, a []float32
	if len(p.InProjBA) >= 2*p.NumVHeads*p.HiddenSize || (p.Linear != nil && p.InProjBAName != "") {
		fused := qwen4Proj(p.Linear, p.InProjBAName, p.InProjBA, x, 2*p.NumVHeads, p.HiddenSize)
		b = append([]float32(nil), fused[:p.NumVHeads]...)
		a = append([]float32(nil), fused[p.NumVHeads:2*p.NumVHeads]...)
	} else {
		b = qwen4Proj(p.Linear, p.InProjBName, p.InProjB, x, p.NumVHeads, p.HiddenSize)
		a = qwen4Proj(p.Linear, p.InProjAName, p.InProjA, x, p.NumVHeads, p.HiddenSize)
	}

	convOut := make([]float32, convDim)
	for c := 0; c < convDim; c++ {
		var acc float64
		wOff := c * convK
		histNeeded := convK - 1
		for j := 0; j < histNeeded; j++ {
			histPos := len(st.Conv) - histNeeded + j
			if histPos >= 0 && histPos < len(st.Conv) {
				acc += float64(p.Conv1d[wOff+j]) * float64(st.Conv[histPos][c])
			}
		}
		acc += float64(p.Conv1d[wOff+convK-1]) * float64(mixed[c])
		convOut[c] = silu(float32(acc))
	}
	if convK > 1 {
		if len(st.Conv) < convK-1 {
			st.Conv = append(st.Conv, mixed)
		} else {
			copy(st.Conv, st.Conv[1:])
			st.Conv[convK-2] = mixed
		}
	}

	qNorm := make([]float32, kDim)
	kNorm := make([]float32, kDim)
	qScale := float32(1.0 / math.Sqrt(float64(p.KHeadDim)))
	for h := 0; h < p.NumKHeads; h++ {
		qSl := convOut[h*p.KHeadDim : (h+1)*p.KHeadDim]
		kSl := convOut[kDim+h*p.KHeadDim : kDim+(h+1)*p.KHeadDim]
		l2normInto(qNorm[h*p.KHeadDim:(h+1)*p.KHeadDim], qSl, eps)
		l2normInto(kNorm[h*p.KHeadDim:(h+1)*p.KHeadDim], kSl, eps)
		for d := 0; d < p.KHeadDim; d++ {
			qNorm[h*p.KHeadDim+d] *= qScale
		}
	}

	repeat := p.NumVHeads / p.NumKHeads
	if repeat < 1 {
		repeat = 1
	}
	core := make([]float32, vDim)
	if p.cpuRows {
		qwen4CPURecurrent(st, p, qNorm, kNorm, convOut[2*kDim:], z, b, a, core, repeat, eps)
		return qwen4Proj(p.Linear, p.OutProjName, p.OutProj, core, p.HiddenSize, vDim)
	}
	for h := 0; h < p.NumVHeads; h++ {
		kh := h / repeat
		if p.TiledVHeads && p.NumKHeads > 0 {
			kh = h % p.NumKHeads
		}
		qRow := qNorm[kh*p.KHeadDim : (kh+1)*p.KHeadDim]
		kRow := kNorm[kh*p.KHeadDim : (kh+1)*p.KHeadDim]
		vRow := convOut[2*kDim+h*p.VHeadDim : 2*kDim+(h+1)*p.VHeadDim]
		beta := sigmoidf(b[h])
		aa := float32(math.Exp(float64(p.ALog[h])))
		dt := softplus(a[h] + p.DtBias[h])
		decay := float32(math.Exp(float64(-aa * dt)))
		S := st.Recurrent[h]
		headOut := core[h*p.VHeadDim : (h+1)*p.VHeadDim]
		for d := 0; d < p.VHeadDim; d++ {
			var kvmem float64
			for i := 0; i < p.KHeadDim; i++ {
				idx := i*p.VHeadDim + d
				sd := S[idx] * decay
				S[idx] = sd
				kvmem += float64(sd) * float64(kRow[i])
			}
			delta := float32((float64(vRow[d]) - kvmem) * float64(beta))
			var readout float64
			for i := 0; i < p.KHeadDim; i++ {
				idx := i*p.VHeadDim + d
				sd := S[idx] + kRow[i]*delta
				S[idx] = sd
				readout += float64(sd) * float64(qRow[i])
			}
			headOut[d] = float32(readout)
		}
		qwen4RMSNormSigmoidGatedInPlace(headOut, p.Norm, z[h*p.VHeadDim:(h+1)*p.VHeadDim], eps)
	}
	return qwen4Proj(p.Linear, p.OutProjName, p.OutProj, core, p.HiddenSize, vDim)
}

func qwen4RMSNormSigmoidGatedInPlace(x, w, gate []float32, eps float32) {
	n := len(x)
	if n == 0 {
		return
	}
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(n)+float64(eps)))
	for i := 0; i < n; i++ {
		gv := float32(1.0)
		if i < len(w) {
			gv = w[i]
		}
		x[i] = x[i] * inv * gv * sigmoidf(gate[i])
	}
}

type Qwen4MoeMoELayerParams struct {
	HiddenSize           int
	NumExperts           int
	TopK                 int
	MoEInter             int
	SharedInter          int
	NormTopKProb         bool
	Gate                 []float32
	GateName             string
	GateUpExps           []float32
	GateExps             []float32
	UpExps               []float32
	DownExps             []float32
	SharedGateInp        []float32
	SharedGate           []float32
	SharedUp             []float32
	SharedDown           []float32
	SharedGateName       string
	SharedUpName         string
	SharedDownName       string
	Linear               Qwen4LinearFunc
	LookupExpert         func(expertID int) (gateUp, down []float32)
	LookupExpertSplit    func(expertID int) (gate, up, down []float32)
	RunExpert            func(expertID int, x []float32) []float32
	RunExpertBatch       func(expertID int, x []float32, rows int) []float32
	RunLayerExperts      func(route Qwen4MoeRouteDecision, x []float32) ([]float32, bool)
	RunLayerExpertsBatch func(eids []int, byExpert map[int][]qwen4ExpertAssign, x []float32, rows int) ([]float32, bool)
	RunSharedExpert      func(x []float32, rows int) []float32
}

type Qwen4MoeRouteDecision struct {
	ExpertIDs []int
	Weights   []float32
}

func Qwen4MoeRouteTopK(x []float32, gate []float32, numExperts, topK, hidden int, normTopK bool) Qwen4MoeRouteDecision {
	return qwen4MoeRouteTopKWithLinear(nil, "", x, gate, numExperts, topK, hidden, normTopK)
}

func qwen4MoeRouteTopKWithLinear(lin Qwen4LinearFunc, gateName string, x, gate []float32, numExperts, topK, hidden int, normTopK bool) Qwen4MoeRouteDecision {
	logits := qwen4Proj(lin, gateName, gate, x, numExperts, hidden)
	if len(logits) == 0 || topK <= 0 {
		return Qwen4MoeRouteDecision{}
	}
	maxL := logits[0]
	for _, v := range logits[1:] {
		if v > maxL {
			maxL = v
		}
	}
	probs := make([]float64, numExperts)
	var sum float64
	for i, v := range logits {
		e := math.Exp(float64(v - maxL))
		probs[i] = e
		sum += e
	}
	for i := range probs {
		probs[i] /= sum
	}
	type pair struct {
		id int
		p  float64
	}
	ranked := make([]pair, numExperts)
	for i, pr := range probs {
		ranked[i] = pair{id: i, p: pr}
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].p == ranked[j].p {
			return ranked[i].id < ranked[j].id
		}
		return ranked[i].p > ranked[j].p
	})
	if topK > len(ranked) {
		topK = len(ranked)
	}
	ids := make([]int, topK)
	wts := make([]float32, topK)
	var topSum float64
	for i := 0; i < topK; i++ {
		ids[i] = ranked[i].id
		topSum += ranked[i].p
	}
	for i := 0; i < topK; i++ {
		w := ranked[i].p
		if normTopK && topSum > 0 {
			w /= topSum
		}
		wts[i] = float32(w)
	}
	return Qwen4MoeRouteDecision{ExpertIDs: ids, Weights: wts}
}

func qwen4SwiGLUFused(x, gateUp, down []float32, inter, hidden int) []float32 {
	gu := qwen4MatVec(gateUp, x, 2*inter, hidden)
	mid := make([]float32, inter)
	for i := 0; i < inter; i++ {
		mid[i] = silu(gu[i]) * gu[inter+i]
	}
	return qwen4MatVec(down, mid, hidden, inter)
}

func qwen4SwiGLUSplit(x, gateW, upW, downW []float32, inter, hidden int) []float32 {
	g := qwen4MatVec(gateW, x, inter, hidden)
	u := qwen4MatVec(upW, x, inter, hidden)
	mid := make([]float32, inter)
	for i := 0; i < inter; i++ {
		mid[i] = silu(g[i]) * u[i]
	}
	return qwen4MatVec(downW, mid, hidden, inter)
}

func Qwen4MoeMoEStep(p *Qwen4MoeMoELayerParams, x []float32) ([]float32, Qwen4MoeRouteDecision) {
	route := qwen4MoeRouteTopKWithLinear(p.Linear, p.GateName, x, p.Gate, p.NumExperts, p.TopK, p.HiddenSize, p.NormTopKProb)
	var out []float32
	if p.RunLayerExperts != nil {
		if routedOut, ok := p.RunLayerExperts(route, x); ok {
			out = routedOut
		}
	}
	if out == nil {
		out = make([]float32, p.HiddenSize)
		guStride := 2 * p.MoEInter * p.HiddenSize
		splitStride := p.MoEInter * p.HiddenSize
		downStride := p.HiddenSize * p.MoEInter
		for i, eid := range route.ExpertIDs {
			w := route.Weights[i]
			var eo []float32
			if p.RunExpert != nil {
				eo = p.RunExpert(eid, x)
			} else if p.LookupExpert != nil {
				gu, dn := p.LookupExpert(eid)
				eo = qwen4SwiGLUFused(x, gu, dn, p.MoEInter, p.HiddenSize)
			} else if p.LookupExpertSplit != nil {
				gw, uw, dn := p.LookupExpertSplit(eid)
				eo = qwen4SwiGLUSplit(x, gw, uw, dn, p.MoEInter, p.HiddenSize)
			} else if len(p.GateUpExps) >= (eid+1)*guStride && len(p.DownExps) >= (eid+1)*downStride {
				gu := p.GateUpExps[eid*guStride : (eid+1)*guStride]
				dn := p.DownExps[eid*downStride : (eid+1)*downStride]
				eo = qwen4SwiGLUFused(x, gu, dn, p.MoEInter, p.HiddenSize)
			} else if len(p.GateExps) >= (eid+1)*splitStride && len(p.UpExps) >= (eid+1)*splitStride && len(p.DownExps) >= (eid+1)*downStride {
				gw := p.GateExps[eid*splitStride : (eid+1)*splitStride]
				uw := p.UpExps[eid*splitStride : (eid+1)*splitStride]
				dn := p.DownExps[eid*downStride : (eid+1)*downStride]
				eo = qwen4SwiGLUSplit(x, gw, uw, dn, p.MoEInter, p.HiddenSize)
			}
			for d := range out {
				if d < len(eo) {
					out[d] += w * eo[d]
				}
			}
		}
	}
	hasSharedF32 := p.SharedInter > 0 && len(p.SharedGate) >= p.SharedInter*p.HiddenSize &&
		len(p.SharedUp) >= p.SharedInter*p.HiddenSize && len(p.SharedDown) >= p.HiddenSize*p.SharedInter
	hasSharedLin := p.SharedInter > 0 && p.Linear != nil && p.SharedGateName != "" && p.SharedUpName != "" && p.SharedDownName != ""
	if hasSharedF32 || hasSharedLin {
		var shOut []float32
		if hasSharedF32 {
			shOut = qwen4SwiGLUSplit(x, p.SharedGate, p.SharedUp, p.SharedDown, p.SharedInter, p.HiddenSize)
		} else if p.RunSharedExpert != nil {
			shOut = p.RunSharedExpert(x, 1)
		} else {
			g := p.Linear(p.SharedGateName, x, p.SharedInter, p.HiddenSize)
			u := p.Linear(p.SharedUpName, x, p.SharedInter, p.HiddenSize)
			mid := make([]float32, p.SharedInter)
			for i := 0; i < p.SharedInter; i++ {
				mid[i] = silu(g[i]) * u[i]
			}
			shOut = p.Linear(p.SharedDownName, mid, p.HiddenSize, p.SharedInter)
		}
		shScale := float32(1.0)
		if len(p.SharedGateInp) >= p.HiddenSize {
			var dot float64
			for d := 0; d < p.HiddenSize; d++ {
				dot += float64(p.SharedGateInp[d]) * float64(x[d])
			}
			shScale = sigmoidf(float32(dot))
		}
		for d := range out {
			out[d] += shScale * shOut[d]
		}
	}
	return out, route
}

type Qwen4MoeLayerParams struct {
	Kind   string
	HCAttn Qwen4MoeMHCParams
	HCFFN  Qwen4MoeMHCParams
	GDN    *Qwen4MoeGDNLayerParams
	QSA    *Qwen4MoeQSALayerParams
	MoE    *Qwen4MoeMoELayerParams
}

type Qwen4MoeMTPParams struct {
	HiddenSize      int
	HCCount         int
	Eps             float32
	NormGain1p      bool
	PreFCNormEmbed  []float32
	PreFCNormHidden []float32
	FCEmbed         []float32
	FCHidden        []float32
	Layer           Qwen4MoeLayerParams
	OutputHC        Qwen4MoeMHCParams
}

type Qwen4MoeForwardParams struct {
	HiddenSize  int
	VocabSize   int
	HCCount     int
	HCLowRank   int
	Eps         float32
	NormGain1p  bool
	Embed       []float32
	EmbedLookup func(tokenID int) []float32
	LMHead      []float32
	LMHeadName  string
	Linear      Qwen4LinearFunc
	BatchLinear Qwen4BatchLinearFunc
	OutputHC    Qwen4MoeMHCParams
	Layers      []Qwen4MoeLayerParams
	PLE         *Qwen4MoePLEParams
	MTP         *Qwen4MoeMTPParams
	Prefetch    func(tokenID int64) error
	ConsumePLE  func() ([]float32, error)
}

type Qwen4MoeSession struct {
	Params     *Qwen4MoeForwardParams
	GDN        map[int]*Qwen4MoeGDNLayerState
	QSA        map[int]*Qwen4MoeQSALayerState
	PLE        *Qwen4MoePLEState
	MTPQSA     *Qwen4MoeQSALayerState
	Cursor     *MRoPECursor
	LastH      []float32
	LastRoutes map[int]Qwen4MoeRouteDecision
}

func NewQwen4MoeSession(p *Qwen4MoeForwardParams) (*Qwen4MoeSession, error) {
	if p == nil || p.HiddenSize <= 0 || p.HCCount <= 1 || len(p.Layers) == 0 {
		return nil, fmt.Errorf("qwen4moe: invalid forward params")
	}
	s := &Qwen4MoeSession{
		Params:     p,
		GDN:        make(map[int]*Qwen4MoeGDNLayerState),
		QSA:        make(map[int]*Qwen4MoeQSALayerState),
		Cursor:     NewMRoPECursor(true),
		LastRoutes: make(map[int]Qwen4MoeRouteDecision),
	}
	for l, lp := range p.Layers {
		switch lp.Kind {
		case "linear_attention":
			if lp.GDN == nil {
				return nil, fmt.Errorf("qwen4moe: layer %d linear_attention missing GDN params", l)
			}
			s.GDN[l] = NewQwen4MoeGDNLayerState(lp.GDN.NumVHeads, lp.GDN.KHeadDim, lp.GDN.VHeadDim)
		case "full_attention":
			if lp.QSA == nil {
				return nil, fmt.Errorf("qwen4moe: layer %d full_attention missing QSA params", l)
			}
			s.QSA[l] = NewQwen4MoeQSALayerState()
		default:
			return nil, fmt.Errorf("qwen4moe: layer %d unknown kind %q", l, lp.Kind)
		}
	}
	if p.PLE != nil {
		s.PLE = NewQwen4MoePLEState(p.PLE)
	}
	if p.MTP != nil {
		s.MTPQSA = NewQwen4MoeQSALayerState()
	}
	return s, nil
}

func (s *Qwen4MoeSession) lookupEmbed(tokenID int) []float32 {
	p := s.Params
	if p.EmbedLookup != nil {
		return p.EmbedLookup(tokenID)
	}
	return p.Embed[tokenID*p.HiddenSize : (tokenID+1)*p.HiddenSize]
}

func (s *Qwen4MoeSession) projectLMHead(finalHidden []float32) []float32 {
	p := s.Params
	if len(p.LMHead) >= p.VocabSize*p.HiddenSize {
		return qwen4MatVec(p.LMHead, finalHidden, p.VocabSize, p.HiddenSize)
	}
	if p.Linear != nil && p.LMHeadName != "" {
		return p.Linear(p.LMHeadName, finalHidden, p.VocabSize, p.HiddenSize)
	}
	if len(p.Embed) >= p.VocabSize*p.HiddenSize {
		return qwen4MatVec(p.Embed, finalHidden, p.VocabSize, p.HiddenSize)
	}
	return make([]float32, p.VocabSize)
}

func (s *Qwen4MoeSession) StepToken(tokenID int, pos MRoPEAxisPosition) ([]float32, error) {
	p := s.Params
	if tokenID < 0 || tokenID >= p.VocabSize {
		return nil, fmt.Errorf("qwen4moe: token %d out of vocab [0,%d)", tokenID, p.VocabSize)
	}
	if p.Prefetch != nil {
		if err := p.Prefetch(int64(tokenID)); err != nil {
			return nil, err
		}
	}
	embed := s.lookupEmbed(tokenID)
	streams := Qwen4MoeInitStreams(embed, p.HCCount)

	for l, lp := range p.Layers {
		if p.PLE != nil && p.PLE.LayerIdx == l && (p.ConsumePLE != nil || p.PLE.LookupRow != nil) {
			var err error
			if p.ConsumePLE != nil {
				gathered, gerr := p.ConsumePLE()
				if gerr != nil {
					return nil, gerr
				}
				streams, err = Qwen4MoePLEStepWithRows(streams, gathered, s.PLE, p.PLE)
			} else {
				streams, err = Qwen4MoePLEStep(streams, int64(tokenID), s.PLE, p.PLE)
			}
			if err != nil {
				return nil, err
			}
		}
		streams = Qwen4MoeMHCApplySublayer(streams, lp.HCAttn, func(in []float32) []float32 {
			if lp.Kind == "full_attention" {
				return Qwen4MoeQSAStep(s.QSA[l], lp.QSA, in, pos)
			}
			return Qwen4MoeGDNStep(s.GDN[l], lp.GDN, in)
		})
		if lp.MoE != nil {
			streams = Qwen4MoeMHCApplySublayer(streams, lp.HCFFN, func(in []float32) []float32 {
				out, route := Qwen4MoeMoEStep(lp.MoE, in)
				s.LastRoutes[l] = route
				return out
			})
		}
	}
	s.LastH = append([]float32(nil), streams...)
	finalHidden, _ := Qwen4MoeMHCCollapse(streams, p.OutputHC)
	return s.projectLMHead(finalHidden), nil
}

func (s *Qwen4MoeSession) StepNextTextToken(tokenID int) ([]float32, error) {
	pos, err := s.Cursor.DecodeStep()
	if err != nil {
		return nil, err
	}
	return s.StepToken(tokenID, pos)
}

func (s *Qwen4MoeSession) StepMTP(prevStreams []float32, tokenID int, pos MRoPEAxisPosition) ([]float32, error) {
	p := s.Params
	if p.MTP == nil {
		return nil, fmt.Errorf("qwen4moe mtp: MTP params not configured")
	}
	if tokenID < 0 || tokenID >= p.VocabSize {
		return nil, fmt.Errorf("qwen4moe mtp: token %d out of vocab [0,%d)", tokenID, p.VocabSize)
	}
	mtp := p.MTP
	hc := mtp.HCCount
	if hc <= 0 {
		hc = p.HCCount
	}
	h := mtp.HiddenSize
	if h <= 0 {
		h = p.HiddenSize
	}
	hcDim := hc * h
	if len(prevStreams) < hcDim {
		return nil, fmt.Errorf("qwen4moe mtp: prevStreams len %d < %d", len(prevStreams), hcDim)
	}
	embed := s.lookupEmbed(tokenID)
	normEmb := qwen4RMSNormVec(embed, mtp.PreFCNormEmbed, mtp.Eps, mtp.NormGain1p)
	normHid := Qwen4MoeGroupedRMSNorm(prevStreams, mtp.PreFCNormHidden, hc, h, mtp.Eps, mtp.NormGain1p)
	eProj := qwen4MatVec(mtp.FCEmbed, normEmb, hcDim, h)
	hProj := qwen4MatVec(mtp.FCHidden, normHid, hcDim, hcDim)
	streams := make([]float32, hcDim)
	for i := 0; i < hcDim; i++ {
		streams[i] = eProj[i] + hProj[i]
	}
	streams = Qwen4MoeMHCApplySublayer(streams, mtp.Layer.HCAttn, func(in []float32) []float32 {
		return Qwen4MoeQSAStep(s.MTPQSA, mtp.Layer.QSA, in, pos)
	})
	if mtp.Layer.MoE != nil {
		streams = Qwen4MoeMHCApplySublayer(streams, mtp.Layer.HCFFN, func(in []float32) []float32 {
			out, _ := Qwen4MoeMoEStep(mtp.Layer.MoE, in)
			return out
		})
	}
	finalHidden, _ := Qwen4MoeMHCCollapse(streams, mtp.OutputHC)
	return s.projectLMHead(finalHidden), nil
}

func (s *Qwen4MoeSession) ProposeHybridNgram3Tokens(prevStreams []float32, seedToken int, startPos MRoPEAxisPosition) ([qwen4exp.MTPNgramSize]int, error) {
	var out [qwen4exp.MTPNgramSize]int
	curTok := seedToken
	pos := startPos
	for i := 0; i < qwen4exp.MTPNgramSize; i++ {
		logits, err := s.StepMTP(prevStreams, curTok, pos)
		if err != nil {
			return out, err
		}
		best := 0
		for j := 1; j < len(logits); j++ {
			if logits[j] > logits[best] {
				best = j
			}
		}
		out[i] = best
		curTok = best
		pos.Temporal++
		pos.Height++
		pos.Width++
	}
	return out, nil
}

func qwen4MoeHasTensor(man map[string]tensorMeta, suffix string) bool {
	if _, ok := man["model.language_model."+suffix]; ok {
		return true
	}
	if _, ok := man["model."+suffix]; ok {
		return true
	}
	_, ok := man[suffix]
	return ok
}

func qwen4MoeTensor(m *Model, suffix string) []float32 {
	if m.has("model.language_model." + suffix) {
		return m.tensor("model.language_model." + suffix)
	}
	if m.has("model." + suffix) {
		return m.tensor("model." + suffix)
	}
	if m.has(suffix) {
		return m.tensor(suffix)
	}
	return nil
}

func qwen4MoeResolveName(m *Model, suffix string) string {
	for _, cand := range []string{"model.language_model." + suffix, "model." + suffix, suffix} {
		if m.has(cand) || (m.q8w != nil && m.q8w[cand] != nil) || (m.q4kw != nil && m.q4kw[cand] != nil) || (m.kqw != nil && m.kqw[cand] != nil) {
			return cand
		}
	}
	return ""
}

func validateQwen4MoeEngineManifest(cfg Config, man map[string]tensorMeta) error {
	if !cfg.IsQwen4Family() {
		return nil
	}
	if man == nil {
		return refuseQwen4ExpNative(cfg)
	}
	req := func(suffix string) error {
		if !qwen4MoeHasTensor(man, suffix) {
			return fmt.Errorf("model: qwen4moe native forward missing tensor %s", suffix)
		}
		return nil
	}
	if err := req("embed_tokens.weight"); err != nil {
		if !qwen4MoeHasTensor(man, "token_embd.weight") {
			return err
		}
	}
	for _, s := range []string{"output_hc.norm.weight", "output_hc.down.weight", "output_hc.up.weight"} {
		if err := req(s); err != nil {
			return err
		}
	}
	for l := 0; l < cfg.NumLayers; l++ {
		lp := fmt.Sprintf("layers.%d.", l)
		for _, m := range []string{"hc_attn", "hc_ffn"} {
			if err := req(lp + m + ".norm.weight"); err != nil {
				return err
			}
			if err := req(lp + m + ".up.weight"); err != nil {
				return err
			}
			if !qwen4MoeHasTensor(man, lp+m+".down_inject.weight") {
				if err := req(lp + m + ".down.weight"); err != nil {
					return err
				}
				if err := req(lp + m + ".inject.weight"); err != nil {
					return err
				}
			}
		}
		if l < len(cfg.LayerTypes) && cfg.LayerTypes[l] == "full_attention" {
			hasFused := qwen4MoeHasTensor(man, lp+"self_attn.qkv_proj.weight")
			if !hasFused {
				for _, s := range []string{"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"} {
					if err := req(lp + s); err != nil {
						return err
					}
				}
			}
			for _, s := range []string{"self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"} {
				if err := req(lp + s); err != nil {
					return err
				}
			}
		} else {
			for _, s := range []string{
				"linear_attn.conv1d.weight", "linear_attn.dt_bias", "linear_attn.A_log",
				"linear_attn.norm.weight", "linear_attn.out_proj.weight",
			} {
				if err := req(lp + s); err != nil {
					return err
				}
			}
			if !qwen4MoeHasTensor(man, lp+"linear_attn.in_proj_ba.weight") {
				if err := req(lp + "linear_attn.in_proj_b.weight"); err != nil {
					return err
				}
				if err := req(lp + "linear_attn.in_proj_a.weight"); err != nil {
					return err
				}
			}
		}
		if err := req(lp + "mlp.gate.weight"); err != nil {
			return err
		}
	}
	return nil
}

var qwen4ForwardParamsCache sync.Map

func InvalidateQwen4MoeForwardParamsCache(m *Model) {
	if m != nil {
		qwen4ForwardParamsCache.Delete(m)
	}
}

func (m *Model) buildQwen4MoeForwardParams() (*Qwen4MoeForwardParams, error) {
	if m != nil {
		if v, ok := qwen4ForwardParamsCache.Load(m); ok {
			return v.(*Qwen4MoeForwardParams), nil
		}
	}
	p, err := m.buildQwen4MoeForwardParamsWithRuntime(func(name string, x []float32, outDim, inDim int) []float32 {
		return m.residentMatRows(name, x, outDim, inDim)
	}, nil, nil, nil, false)
	if err == nil && m != nil && p != nil {
		qwen4ForwardParamsCache.Store(m, p)
	}
	return p, err
}

func (m *Model) buildQwen4MoeForwardParamsWithLinear(lin Qwen4LinearFunc) (*Qwen4MoeForwardParams, error) {
	return m.buildQwen4MoeForwardParamsWithRuntime(lin, nil, nil, nil, false)
}

func (m *Model) buildQwen4MoeForwardParamsWithRuntime(lin Qwen4LinearFunc, blin Qwen4BatchLinearFunc, sharedFFN func(gName, uName, dName string, x []float32, rows, inter, hidden int) []float32, pool *qwen4ExpertVRAMLRU, cpuOffloadExperts bool) (*Qwen4MoeForwardParams, error) {
	cfg := m.Cfg
	hcCount := 4
	hcLowRank := 256
	idxHeads := 4
	idxDim := 128
	idxTopK := 2048
	compressRatio := 4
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
	embed := qwen4MoeTensor(m, "embed_tokens.weight")
	if embed == nil {
		embed = qwen4MoeTensor(m, "token_embd.weight")
	}
	var embedLookup func(int) []float32
	if embed == nil {
		embedLookup = func(tokenID int) []float32 {
			row := make([]float32, cfg.HiddenSize)
			m.embedRowsInto(row, []int{tokenID}, cfg.HiddenSize, cfg)
			return row
		}
	}
	head := qwen4MoeTensor(m, "lm_head.weight")
	if head == nil {
		head = qwen4MoeTensor(m, "output.weight")
	}
	headName := qwen4MoeResolveName(m, "lm_head.weight")
	if headName == "" {
		headName = qwen4MoeResolveName(m, "output.weight")
	}
	if headName == "" {
		headName = qwen4MoeResolveName(m, "embed_tokens.weight")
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
	layers := make([]Qwen4MoeLayerParams, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		lp := fmt.Sprintf("layers.%d.", l)
		kind := "linear_attention"
		if l < len(cfg.LayerTypes) && cfg.LayerTypes[l] != "" {
			kind = cfg.LayerTypes[l]
		} else if (l+1)%4 == 0 {
			kind = "full_attention"
		}
		buildMHC := func(sub string) Qwen4MoeMHCParams {
			return Qwen4MoeMHCParams{
				HCCount:        hcCount,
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
		layerP := Qwen4MoeLayerParams{
			Kind:   kind,
			HCAttn: buildMHC("hc_attn"),
			HCFFN:  buildMHC("hc_ffn"),
			MoE: &Qwen4MoeMoELayerParams{
				HiddenSize:     cfg.HiddenSize,
				NumExperts:     cfg.NumExperts,
				TopK:           cfg.NumExpertsPerTok,
				MoEInter:       cfg.MoEIntermediateSize,
				SharedInter:    cfg.SharedIntermediateSize,
				NormTopKProb:   true,
				Gate:           qwen4MoeTensor(m, lp+"mlp.gate.weight"),
				GateName:       qwen4MoeResolveName(m, lp+"mlp.gate.weight"),
				GateUpExps:     qwen4MoeTensor(m, lp+"mlp.experts.gate_up_proj"),
				GateExps:       qwen4MoeTensor(m, lp+"mlp.experts.gate_proj"),
				UpExps:         qwen4MoeTensor(m, lp+"mlp.experts.up_proj"),
				DownExps:       qwen4MoeTensor(m, lp+"mlp.experts.down_proj"),
				SharedGateInp:  qwen4MoeTensor(m, lp+"mlp.shared_expert_gate.weight"),
				SharedGate:     qwen4MoeTensor(m, lp+"mlp.shared_expert.gate_proj.weight"),
				SharedUp:       qwen4MoeTensor(m, lp+"mlp.shared_expert.up_proj.weight"),
				SharedDown:     qwen4MoeTensor(m, lp+"mlp.shared_expert.down_proj.weight"),
				SharedGateName: qwen4MoeResolveName(m, lp+"mlp.shared_expert.gate_proj.weight"),
				SharedUpName:   qwen4MoeResolveName(m, lp+"mlp.shared_expert.up_proj.weight"),
				SharedDownName: qwen4MoeResolveName(m, lp+"mlp.shared_expert.down_proj.weight"),
				Linear:         lin,
			},
		}
		if layerP.MoE.GateUpExps == nil && layerP.MoE.GateExps == nil {
			layerIdx := l
			layerPrefixStr := lp
			inter := cfg.MoEIntermediateSize
			hid := cfg.HiddenSize
			runExp := func(eid int, x []float32, rows int) []float32 {
				ep := fmt.Sprintf("%smlp.experts.%d.", layerPrefixStr, eid)
				gName := qwen4MoeResolveName(m, ep+"gate_proj.weight")
				uName := qwen4MoeResolveName(m, ep+"up_proj.weight")
				dName := qwen4MoeResolveName(m, ep+"down_proj.weight")
				if pool != nil {
					if out, ok := pool.runExpertBatch(m, layerIdx, eid, gName, uName, dName, x, rows, inter, hid); ok {
						return out
					}
				}
				if cpuOffloadExperts {
					out := make([]float32, rows*hid)
					mid := make([]float32, inter)
					for r := 0; r < rows; r++ {
						xr := x[r*hid : (r+1)*hid]
						g := m.residentMatRows(gName, xr, inter, hid)
						u := m.residentMatRows(uName, xr, inter, hid)
						for i := 0; i < inter; i++ {
							mid[i] = silu(g[i]) * u[i]
						}
						copy(out[r*hid:(r+1)*hid], m.residentMatRows(dName, mid, hid, inter))
					}
					return out
				}
				g := qwen4ProjBatch(blin, lin, gName, qwen4MoeTensor(m, ep+"gate_proj.weight"), x, rows, inter, hid)
				u := qwen4ProjBatch(blin, lin, uName, qwen4MoeTensor(m, ep+"up_proj.weight"), x, rows, inter, hid)
				mid := make([]float32, rows*inter)
				for i := range mid {
					mid[i] = silu(g[i]) * u[i]
				}
				return qwen4ProjBatch(blin, lin, dName, qwen4MoeTensor(m, ep+"down_proj.weight"), mid, rows, hid, inter)
			}
			layerP.MoE.RunExpert = func(eid int, x []float32) []float32 {
				return runExp(eid, x, 1)
			}
			layerP.MoE.RunExpertBatch = runExp
			if pool != nil {
				layerP.MoE.RunLayerExperts = func(route Qwen4MoeRouteDecision, x []float32) ([]float32, bool) {
					return pool.runLayerDecodeExperts(m, layerIdx, route, x, hid)
				}
				layerP.MoE.RunLayerExpertsBatch = func(eids []int, byExpert map[int][]qwen4ExpertAssign, x []float32, rows int) ([]float32, bool) {
					return pool.runLayerPrefillExperts(m, layerIdx, eids, byExpert, x, rows, hid)
				}
			}
		}
		if sharedFFN != nil && layerP.MoE.SharedGateName != "" && layerP.MoE.SharedUpName != "" && layerP.MoE.SharedDownName != "" {
			sg, su, sd := layerP.MoE.SharedGateName, layerP.MoE.SharedUpName, layerP.MoE.SharedDownName
			shInter, hid := cfg.SharedIntermediateSize, cfg.HiddenSize
			layerP.MoE.RunSharedExpert = func(x []float32, rows int) []float32 {
				return sharedFFN(sg, su, sd, x, rows, shInter, hid)
			}
		}
		if kind == "full_attention" {
			cr := compressRatio
			if cfg.Qwen4Exp != nil && l < len(cfg.Qwen4Exp.CompressRatios) && cfg.Qwen4Exp.CompressRatios[l] > 0 {
				cr = cfg.Qwen4Exp.CompressRatios[l]
			}
			idxRope := mrope
			idxRope.HeadDim = idxDim
			layerP.QSA = &Qwen4MoeQSALayerParams{
				HiddenSize:        cfg.HiddenSize,
				NumHeads:          cfg.NumHeads,
				NumKVHeads:        cfg.NumKVHeads,
				HeadDim:           cfg.HeadDim,
				Eps:               eps,
				NormGain1p:        cfg.NormGain1p,
				OutputGateSigmoid: true,
				MRoPE:             mrope,
				QKVProj:           qwen4MoeTensor(m, lp+"self_attn.qkv_proj.weight"),
				QProj:             qwen4MoeTensor(m, lp+"self_attn.q_proj.weight"),
				KProj:             qwen4MoeTensor(m, lp+"self_attn.k_proj.weight"),
				VProj:             qwen4MoeTensor(m, lp+"self_attn.v_proj.weight"),
				OProj:             qwen4MoeTensor(m, lp+"self_attn.o_proj.weight"),
				QKVProjName:       qwen4MoeResolveName(m, lp+"self_attn.qkv_proj.weight"),
				QProjName:         qwen4MoeResolveName(m, lp+"self_attn.q_proj.weight"),
				KProjName:         qwen4MoeResolveName(m, lp+"self_attn.k_proj.weight"),
				VProjName:         qwen4MoeResolveName(m, lp+"self_attn.v_proj.weight"),
				OProjName:         qwen4MoeResolveName(m, lp+"self_attn.o_proj.weight"),
				QNorm:             qwen4MoeTensor(m, lp+"self_attn.q_norm.weight"),
				KNorm:             qwen4MoeTensor(m, lp+"self_attn.k_norm.weight"),
				Linear:            lin,
				Indexer: Qwen4MoeQSAIndexerParams{
					HiddenSize:    cfg.HiddenSize,
					IndexNHeads:   idxHeads,
					IndexKVHeads:  1,
					IndexHeadDim:  idxDim,
					CompressRatio: cr,
					Budget:        idxTopK,
					Eps:           eps,
					NormGain1p:    cfg.NormGain1p,
					MRoPE:         idxRope,
					QKProj:        qwen4MoeTensor(m, lp+"self_attn.indexer.index_qk_proj.weight"),
					QProj:         qwen4MoeTensor(m, lp+"self_attn.indexer.q_proj.weight"),
					KProj:         qwen4MoeTensor(m, lp+"self_attn.indexer.k_proj.weight"),
					QKProjName:    qwen4MoeResolveName(m, lp+"self_attn.indexer.index_qk_proj.weight"),
					QProjName:     qwen4MoeResolveName(m, lp+"self_attn.indexer.q_proj.weight"),
					KProjName:     qwen4MoeResolveName(m, lp+"self_attn.indexer.k_proj.weight"),
					QNorm:         qwen4MoeTensor(m, lp+"self_attn.indexer.q_layernorm.weight"),
					KNorm:         qwen4MoeTensor(m, lp+"self_attn.indexer.k_layernorm.weight"),
					Linear:        lin,
				},
			}
		} else {
			inQKV := qwen4MoeTensor(m, lp+"linear_attn.in_proj_qkv.weight")
			inQKVName := qwen4MoeResolveName(m, lp+"linear_attn.in_proj_qkv.weight")
			if inQKV == nil && inQKVName == "" {
				inQKV = qwen4MoeTensor(m, lp+"self_attn.qkv_proj.weight")
				inQKVName = qwen4MoeResolveName(m, lp+"self_attn.qkv_proj.weight")
			}
			inZ := qwen4MoeTensor(m, lp+"linear_attn.in_proj_z.weight")
			inZName := qwen4MoeResolveName(m, lp+"linear_attn.in_proj_z.weight")
			if inZ == nil && inZName == "" {
				inZ = qwen4MoeTensor(m, lp+"self_attn.q_gate_proj.weight")
				inZName = qwen4MoeResolveName(m, lp+"self_attn.q_gate_proj.weight")
			}
			tiledV := cfg.Qwen4Exp != nil && cfg.Qwen4Exp.TiledVHeads
			layerP.GDN = &Qwen4MoeGDNLayerParams{
				HiddenSize:        cfg.HiddenSize,
				NumKHeads:         cfg.LinearNumKeyHeads,
				NumVHeads:         cfg.LinearNumValueHeads,
				KHeadDim:          cfg.LinearKeyHeadDim,
				VHeadDim:          cfg.LinearValueHeadDim,
				ConvKernel:        cfg.LinearConvKernelDim,
				Eps:               eps,
				TiledVHeads:       tiledV,
				InProjQKV:         inQKV,
				InProjZ:           inZ,
				InProjQKVGate:     qwen4MoeTensor(m, lp+"linear_attn.in_proj_qkv_gate.weight"),
				InProjB:           qwen4MoeTensor(m, lp+"linear_attn.in_proj_b.weight"),
				InProjA:           qwen4MoeTensor(m, lp+"linear_attn.in_proj_a.weight"),
				InProjBA:          qwen4MoeTensor(m, lp+"linear_attn.in_proj_ba.weight"),
				InProjQKVName:     inQKVName,
				InProjZName:       inZName,
				InProjQKVGateName: qwen4MoeResolveName(m, lp+"linear_attn.in_proj_qkv_gate.weight"),
				InProjBName:       qwen4MoeResolveName(m, lp+"linear_attn.in_proj_b.weight"),
				InProjAName:       qwen4MoeResolveName(m, lp+"linear_attn.in_proj_a.weight"),
				InProjBAName:      qwen4MoeResolveName(m, lp+"linear_attn.in_proj_ba.weight"),
				Conv1d:            qwen4MoeTensor(m, lp+"linear_attn.conv1d.weight"),
				ALog:              qwen4MoeTensor(m, lp+"linear_attn.A_log"),
				DtBias:            qwen4MoeTensor(m, lp+"linear_attn.dt_bias"),
				Norm:              qwen4MoeTensor(m, lp+"linear_attn.norm.weight"),
				OutProj:           qwen4MoeTensor(m, lp+"linear_attn.out_proj.weight"),
				OutProjName:       qwen4MoeResolveName(m, lp+"linear_attn.out_proj.weight"),
				Linear:            lin,
			}
		}
		layers[l] = layerP
	}

	params := &Qwen4MoeForwardParams{
		HiddenSize:  cfg.HiddenSize,
		VocabSize:   cfg.VocabSize,
		HCCount:     hcCount,
		HCLowRank:   hcLowRank,
		Eps:         eps,
		NormGain1p:  cfg.NormGain1p,
		Embed:       embed,
		EmbedLookup: embedLookup,
		LMHead:      head,
		LMHeadName:  headName,
		Linear:      lin,
		BatchLinear: blin,
		OutputHC: Qwen4MoeMHCParams{
			HCCount:    hcCount,
			HCLowRank:  hcLowRank,
			HiddenSize: cfg.HiddenSize,
			Eps:        eps,
			NormGain1p: cfg.NormGain1p,
			Norm:       qwen4MoeTensor(m, "output_hc.norm.weight"),
			Down:       qwen4MoeTensor(m, "output_hc.down.weight"),
			Up:         qwen4MoeTensor(m, "output_hc.up.weight"),
			DownName:   qwen4MoeResolveName(m, "output_hc.down.weight"),
			UpName:     qwen4MoeResolveName(m, "output_hc.up.weight"),
			Linear:     lin,
		},
		Layers: layers,
	}

	if cfg.Qwen4Exp != nil && cfg.Qwen4Exp.PLE != nil && len(cfg.Qwen4Exp.PLE.Layers) > 0 {
		pleCfg := cfg.Qwen4Exp.PLE
		layerIdx := pleCfg.Layers[0]
		lp := fmt.Sprintf("layers.%d.ple.", layerIdx)
		pleTable := qwen4MoeTensor(m, "ple_embedding.weight")
		if pleTable == nil {
			pleTable = qwen4MoeTensor(m, "per_layer_token_embd.weight")
		}
		mult := make([]int64, len(pleCfg.LayerMultipliers))
		for i, v := range pleCfg.LayerMultipliers {
			mult[i] = int64(v)
		}
		offs := make([]int64, len(pleCfg.HeadOffsets))
		for i, v := range pleCfg.HeadOffsets {
			offs[i] = int64(v)
		}
		vocabs := make([]int64, len(pleCfg.HeadVocabSizes))
		for i, v := range pleCfg.HeadVocabSizes {
			vocabs[i] = int64(v)
		}
		rowDim := pleCfg.EmbedPerLayer
		lookup := m.qwen4PLELookup
		if lookup == nil && pleTable != nil && rowDim > 0 {
			lookup = func(rowIdx int64) ([]float32, error) {
				start := int(rowIdx) * rowDim
				end := start + rowDim
				if start < 0 || end > len(pleTable) {
					return nil, fmt.Errorf("qwen4moe ple: row %d out of table bounds", rowIdx)
				}
				return pleTable[start:end], nil
			}
		}
		pleDil := pleCfg.NgramSize
		if pleDil <= 0 {
			pleDil = 3
		}
		params.PLE = &Qwen4MoePLEParams{
			LayerIdx:       layerIdx,
			HiddenSize:     cfg.HiddenSize,
			HCCount:        hcCount,
			NgramSize:      pleCfg.NgramSize,
			HeadsPerNgram:  pleCfg.HeadsPerNgram,
			HeadDim:        rowDim,
			ConvKernel:     pleCfg.ConvKernel,
			ConvDilation:   pleDil,
			EOSTokenID:     int64(pleCfg.EOSTokenID),
			Eps:            eps,
			NormGain1p:     cfg.NormGain1p,
			Multipliers:    mult,
			HeadOffsets:    offs,
			HeadVocabSizes: vocabs,
			KeyProj:        qwen4MoeTensor(m, lp+"key.weight"),
			ValueProj:      qwen4MoeTensor(m, lp+"value.weight"),
			KeyProjName:    qwen4MoeResolveName(m, lp+"key.weight"),
			ValueProjName:  qwen4MoeResolveName(m, lp+"value.weight"),
			NormKey:        qwen4MoeTensor(m, lp+"norm_key.weight"),
			NormQuery:      qwen4MoeTensor(m, lp+"norm_query.weight"),
			NormConv:       qwen4MoeTensor(m, lp+"norm_conv.weight"),
			Conv1d:         qwen4MoeTensor(m, lp+"conv1d.weight"),
			Linear:         lin,
			LookupRow:      lookup,
		}
	}
	return params, nil
}

func (m *Model) forwardQwen4Moe(ids []int) *Activations {
	params, err := m.buildQwen4MoeForwardParams()
	if err != nil {
		panic(err)
	}
	sess, err := NewQwen4MoeSession(params)
	if err != nil {
		panic(err)
	}
	act := &Activations{Seq: len(ids), Logits: make([][]float32, len(ids))}
	for t, id := range ids {
		logits, err := sess.StepNextTextToken(id)
		if err != nil {
			panic(err)
		}
		act.Logits[t] = logits
	}
	return act
}

func (s *Session) ensureQwen4MoeSession() *Qwen4MoeSession {
	if s.qwen4Moe != nil {
		return s.qwen4Moe
	}
	var lin Qwen4LinearFunc
	var blin Qwen4BatchLinearFunc
	var sharedFFN func(gName, uName, dName string, x []float32, rows, inter, hidden int) []float32
	var pool *qwen4ExpertVRAMLRU
	if s.Backend != nil {
		actPool := s.M.ensureQwen4ActPool(s.Backend)
		lin = qwen4BackendSingleLinear(s, actPool)
		blin = qwen4BackendBatchLinear(s, actPool)
		sharedFFN = qwen4BackendSharedFFN(s, actPool)
		pool = s.M.ensureQwen4ExpertPool(s.Backend)
	} else {
		lin = s.M.residentMatRows
		blin = s.M.qwen4CPUBatchLinear()
		if blin != nil {
			lin = s.M.qwen4CPUSingle
		}
	}
	params, err := s.M.buildQwen4MoeForwardParamsWithRuntime(lin, blin, sharedFFN, pool, s.CPUOffloadExperts)
	if err != nil {
		panic(err)
	}
	if s.Backend == nil && blin != nil {
		for i := range params.Layers {
			if gdn := params.Layers[i].GDN; gdn != nil {
				gdn.cpuRows = true
			}
		}
		if !s.CPUOffloadExperts {
			s.M.bindQwen4CPUExperts(params)
		}
	}
	sess, err := NewQwen4MoeSession(params)
	if err != nil {
		panic(err)
	}
	s.qwen4Moe = sess
	return sess
}

func (s *Session) prefillQwen4MoeNoLogits(ids []int) {
	if g := s.tryInitQwen4MoeGPUSession(); g != nil {
		if err := g.prefillNoLogits(ids); err != nil {
			panic(err)
		}
		s.observeQ4KPrefillGEMM("qwen4_cuda_gpu_resident")
		return
	}
	s.prefillQwen4Moe(ids)
}

func (s *Session) prefillQwen4Moe(ids []int) []float32 {
	s.qwen4WarmReceipt = nil
	if g := s.tryInitQwen4MoeGPUSession(); g != nil {
		if Qwen4PrefixCacheEnabled() {
			cache := s.M.EnsureQwen4PrefixCache(s.Backend)
			logits, rec, err := g.PrefillWarm(ids, cache)
			if err != nil {
				panic(err)
			}
			cp := rec
			s.qwen4WarmReceipt = &cp
			if rec.WarmHit {
				s.observeQ4KPrefillGEMM("qwen4_cuda_warm_prefix")
			} else {
				s.observeQ4KPrefillGEMM("qwen4_cuda_gpu_resident")
			}
			s.lastLogits = logits
			return logits
		}
		logits, err := g.prefill(ids)
		if err != nil {
			panic(err)
		}
		s.observeQ4KPrefillGEMM("qwen4_cuda_gpu_resident")
		s.lastLogits = logits
		return logits
	}
	sess := s.ensureQwen4MoeSession()
	logits, err := sess.PrefillTokens(ids)
	if err != nil {
		panic(err)
	}
	if s.Backend != nil {
		s.observeQ4KPrefillGEMM("qwen4_cuda_batched_lru")
	} else {
		s.observeQ4KPrefillGEMM("qwen4_cpu_batched")
	}
	s.lastLogits = logits
	return logits
}

func (s *Session) stepQwen4MoeGreedy(id int) (int, []float32) {
	if g := s.tryInitQwen4MoeGPUSession(); g != nil {
		next, err := g.stepTokenGreedy(id)
		if err != nil {
			panic(err)
		}
		s.lastLogits = nil
		return next, nil
	}
	return 0, s.stepQwen4Moe(id)
}

func (s *Session) stepQwen4Moe(id int) []float32 {
	if g := s.tryInitQwen4MoeGPUSession(); g != nil {
		logits, err := g.stepToken(id, true)
		if err != nil {
			panic(err)
		}
		s.lastLogits = logits
		return logits
	}
	sess := s.ensureQwen4MoeSession()
	logits, err := sess.StepNextTextToken(id)
	if err != nil {
		panic(err)
	}
	s.lastLogits = logits
	return logits
}
