package model

import (
	"math"
	"sort"
)

type Qwen4MoeQSAIndexerParams struct {
	HiddenSize    int
	IndexNHeads   int
	IndexKVHeads  int
	IndexHeadDim  int
	CompressRatio int
	Budget        int
	Eps           float32
	NormGain1p    bool
	MRoPE         Qwen4MoeMRoPEConfig
	QKProj        []float32
	QProj         []float32
	KProj         []float32
	QKProjName    string
	QProjName     string
	KProjName     string
	QNorm         []float32
	KNorm         []float32
	Linear        Qwen4LinearFunc
}

type Qwen4MoeQSALayerParams struct {
	HiddenSize        int
	NumHeads          int
	NumKVHeads        int
	HeadDim           int
	Eps               float32
	NormGain1p        bool
	OutputGateSigmoid bool
	MRoPE             Qwen4MoeMRoPEConfig
	QKVProj           []float32
	QProj             []float32
	KProj             []float32
	VProj             []float32
	OProj             []float32
	QKVProjName       string
	QProjName         string
	KProjName         string
	VProjName         string
	OProjName         string
	QNorm             []float32
	KNorm             []float32
	Indexer           Qwen4MoeQSAIndexerParams
	Linear            Qwen4LinearFunc
}

type Qwen4MoeQSALayerState struct {
	K         [][]float32
	V         [][]float32
	Positions []MRoPEAxisPosition
	RawIdxK   [][]float32
	PoolK     [][]float32
	PoolStart []int
	PoolEnd   []int
	LastSel   []int
}

func NewQwen4MoeQSALayerState() *Qwen4MoeQSALayerState {
	return &Qwen4MoeQSALayerState{}
}

func qwen4RMSNormVec(x, w []float32, eps float32, gain1p bool) []float32 {
	n := len(x)
	out := make([]float32, n)
	if n == 0 {
		return out
	}
	if eps <= 0 {
		eps = 1e-6
	}
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := 1.0 / math.Sqrt(ss/float64(n)+float64(eps))
	for i, v := range x {
		g := 1.0
		if i < len(w) {
			if gain1p {
				g = 1.0 + float64(w[i])
			} else {
				g = float64(w[i])
			}
		}
		out[i] = float32(float64(v) * inv * g)
	}
	return out
}

func qwen4RMSNormPerHeadInPlace(x, w []float32, nHeads, headDim int, eps float32, gain1p bool) {
	for h := 0; h < nHeads; h++ {
		sl := x[h*headDim : (h+1)*headDim]
		copy(sl, qwen4RMSNormVec(sl, w, eps, gain1p))
	}
}

func (st *Qwen4MoeQSALayerState) projectIndexer(p Qwen4MoeQSAIndexerParams, x []float32) ([]float32, []float32) {
	qDim := p.IndexNHeads * p.IndexHeadDim
	kDim := p.IndexHeadDim
	if len(p.QKProj) >= (qDim+kDim)*p.HiddenSize || (p.Linear != nil && p.QKProjName != "") {
		qk := qwen4Proj(p.Linear, p.QKProjName, p.QKProj, x, qDim+kDim, p.HiddenSize)
		return qk[:qDim], qk[qDim : qDim+kDim]
	}
	q := qwen4Proj(p.Linear, p.QProjName, p.QProj, x, qDim, p.HiddenSize)
	k := qwen4Proj(p.Linear, p.KProjName, p.KProj, x, kDim, p.HiddenSize)
	return q, k
}

func (st *Qwen4MoeQSALayerState) selectPositions(p Qwen4MoeQSAIndexerParams, qIdx []float32, pos MRoPEAxisPosition, curPos int) []int {
	total := len(st.K)
	if total == 0 {
		return nil
	}
	budget := p.Budget
	if budget <= 0 || total <= budget {
		all := make([]int, total)
		for i := 0; i < total; i++ {
			all[i] = i
		}
		return all
	}
	ratio := p.CompressRatio
	if ratio <= 0 {
		ratio = 4
	}
	nPools := len(st.PoolK)
	if nPools == 0 {
		all := make([]int, total)
		for i := 0; i < total; i++ {
			all[i] = i
		}
		return all
	}
	idxRope := p.MRoPE
	if idxRope.HeadDim <= 0 {
		idxRope = DefaultQwen4MoeMRoPEConfig()
		idxRope.HeadDim = p.IndexHeadDim
	}
	qCos, qSin := Qwen4MoeMRoPEFreqs(idxRope, pos)
	qRot := append([]float32(nil), qIdx...)
	qwen4RMSNormPerHeadInPlace(qRot, p.QNorm, p.IndexNHeads, p.IndexHeadDim, p.Eps, p.NormGain1p)
	ApplyQwen4MoeMRoPEInPlace(qRot, p.IndexHeadDim, qCos, qSin)

	indexQ := [][][]float64{make([][]float64, p.IndexNHeads)}
	for h := 0; h < p.IndexNHeads; h++ {
		indexQ[0][h] = make([]float64, p.IndexHeadDim)
		for d := 0; d < p.IndexHeadDim; d++ {
			indexQ[0][h][d] = float64(qRot[h*p.IndexHeadDim+d])
		}
	}
	indexK := make([][]float64, nPools)
	keyPositions := make([]int, nPools)
	for g := 0; g < nPools; g++ {
		indexK[g] = make([]float64, p.IndexHeadDim)
		for d := 0; d < p.IndexHeadDim; d++ {
			indexK[g][d] = float64(st.PoolK[g][d])
		}
		keyPositions[g] = st.PoolStart[g]
	}
	indexWeights := [][]float64{make([]float64, p.IndexNHeads)}
	for h := 0; h < p.IndexNHeads; h++ {
		indexWeights[0][h] = 1.0
	}
	scale := 1.0 / math.Sqrt(float64(p.IndexHeadDim))
	scores, ok := dsaIndexScores(indexQ, indexK, indexWeights, scale)
	if !ok {
		all := make([]int, total)
		for i := 0; i < total; i++ {
			all[i] = i
		}
		return all
	}
	tailStart := nPools * ratio
	tailCount := total - tailStart
	if tailCount < 0 {
		tailCount = 0
	}
	remBudget := budget - tailCount
	if remBudget < ratio {
		remBudget = ratio
	}
	topGroups := remBudget / ratio
	if topGroups < 1 {
		topGroups = 1
	}
	topKGroups, ok := dsaTopKIndices(scores, []int{curPos}, keyPositions, topGroups)
	if !ok {
		all := make([]int, total)
		for i := 0; i < total; i++ {
			all[i] = i
		}
		return all
	}
	selectedSet := make(map[int]struct{}, budget)
	for _, groupStart := range topKGroups[0] {
		g := groupStart / ratio
		if g >= 0 && g < nPools {
			for tok := st.PoolStart[g]; tok < st.PoolEnd[g] && tok <= curPos; tok++ {
				selectedSet[tok] = struct{}{}
			}
		}
	}
	for tok := tailStart; tok < total && tok <= curPos; tok++ {
		selectedSet[tok] = struct{}{}
	}
	selected := make([]int, 0, len(selectedSet))
	for tok := range selectedSet {
		selected = append(selected, tok)
	}
	sort.Ints(selected)
	return selected
}

func Qwen4MoeQSAStep(st *Qwen4MoeQSALayerState, p *Qwen4MoeQSALayerParams, x []float32, pos MRoPEAxisPosition) []float32 {
	qFullDim := p.NumHeads * p.HeadDim
	kvDim := p.NumKVHeads * p.HeadDim
	var qRaw, kRaw, vRaw []float32
	if len(p.QKVProj) >= (2*qFullDim+2*kvDim)*p.HiddenSize || (p.Linear != nil && p.QKVProjName != "") {
		qkv := qwen4Proj(p.Linear, p.QKVProjName, p.QKVProj, x, 2*qFullDim+2*kvDim, p.HiddenSize)
		qRaw = qkv[:2*qFullDim]
		kRaw = qkv[2*qFullDim : 2*qFullDim+kvDim]
		vRaw = qkv[2*qFullDim+kvDim : 2*qFullDim+2*kvDim]
	} else {
		qOut := qFullDim
		if p.OutputGateSigmoid {
			qOut = 2 * qFullDim
		}
		qRaw = qwen4Proj(p.Linear, p.QProjName, p.QProj, x, qOut, p.HiddenSize)
		kRaw = qwen4Proj(p.Linear, p.KProjName, p.KProj, x, kvDim, p.HiddenSize)
		vRaw = qwen4Proj(p.Linear, p.VProjName, p.VProj, x, kvDim, p.HiddenSize)
	}

	q := make([]float32, qFullDim)
	var gate []float32
	if p.OutputGateSigmoid && len(qRaw) >= 2*qFullDim {
		gate = make([]float32, qFullDim)
		for h := 0; h < p.NumHeads; h++ {
			src := h * 2 * p.HeadDim
			dst := h * p.HeadDim
			copy(q[dst:dst+p.HeadDim], qRaw[src:src+p.HeadDim])
			copy(gate[dst:dst+p.HeadDim], qRaw[src+p.HeadDim:src+2*p.HeadDim])
		}
	} else {
		copy(q, qRaw)
	}

	qwen4RMSNormPerHeadInPlace(q, p.QNorm, p.NumHeads, p.HeadDim, p.Eps, p.NormGain1p)
	qwen4RMSNormPerHeadInPlace(kRaw, p.KNorm, p.NumKVHeads, p.HeadDim, p.Eps, p.NormGain1p)

	ropeCfg := p.MRoPE
	if ropeCfg.HeadDim <= 0 {
		ropeCfg = DefaultQwen4MoeMRoPEConfig()
		ropeCfg.HeadDim = p.HeadDim
	}
	cos, sin := Qwen4MoeMRoPEFreqs(ropeCfg, pos)
	ApplyQwen4MoeMRoPEInPlace(q, p.HeadDim, cos, sin)
	ApplyQwen4MoeMRoPEInPlace(kRaw, p.HeadDim, cos, sin)

	curPos := len(st.K)
	st.K = append(st.K, kRaw)
	st.V = append(st.V, vRaw)
	st.Positions = append(st.Positions, pos)

	var selected []int
	if p.Indexer.IndexNHeads > 0 && p.Indexer.IndexHeadDim > 0 {
		idxQ, idxK := st.projectIndexer(p.Indexer, x)
		st.RawIdxK = append(st.RawIdxK, idxK)
		ratio := p.Indexer.CompressRatio
		if ratio <= 0 {
			ratio = 4
		}
		if len(st.RawIdxK)%ratio == 0 {
			g := len(st.RawIdxK)/ratio - 1
			start := g * ratio
			end := start + ratio
			pooled := make([]float32, p.Indexer.IndexHeadDim)
			invRatio := float32(1.0 / float64(ratio))
			for t := start; t < end; t++ {
				for d := 0; d < p.Indexer.IndexHeadDim; d++ {
					pooled[d] += st.RawIdxK[t][d] * invRatio
				}
			}
			pooled = qwen4RMSNormVec(pooled, p.Indexer.KNorm, p.Indexer.Eps, p.Indexer.NormGain1p)
			idxRope := p.Indexer.MRoPE
			if idxRope.HeadDim <= 0 {
				idxRope = DefaultQwen4MoeMRoPEConfig()
				idxRope.HeadDim = p.Indexer.IndexHeadDim
			}
			gPos := Qwen4MoeGroupStartPos(st.Positions, g, ratio)
			kCos, kSin := Qwen4MoeMRoPEFreqs(idxRope, gPos)
			ApplyQwen4MoeMRoPEInPlace(pooled, p.Indexer.IndexHeadDim, kCos, kSin)
			st.PoolK = append(st.PoolK, pooled)
			st.PoolStart = append(st.PoolStart, start)
			st.PoolEnd = append(st.PoolEnd, end)
		}
		selected = st.selectPositions(p.Indexer, idxQ, pos, curPos)
	} else {
		selected = make([]int, len(st.K))
		for i := range selected {
			selected[i] = i
		}
	}
	st.LastSel = selected

	attnOut := make([]float32, qFullDim)
	scale := 1.0 / math.Sqrt(float64(p.HeadDim))
	groupSize := p.NumHeads / p.NumKVHeads
	if groupSize < 1 {
		groupSize = 1
	}
	scores := make([]float64, len(selected))
	for h := 0; h < p.NumHeads; h++ {
		kvh := h / groupSize
		qHead := q[h*p.HeadDim : (h+1)*p.HeadDim]
		maxScore := math.Inf(-1)
		for i, tok := range selected {
			kHead := st.K[tok][kvh*p.HeadDim : (kvh+1)*p.HeadDim]
			var dot float64
			for d := 0; d < p.HeadDim; d++ {
				dot += float64(qHead[d]) * float64(kHead[d])
			}
			s := dot * scale
			scores[i] = s
			if s > maxScore {
				maxScore = s
			}
		}
		var denom float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - maxScore)
			denom += scores[i]
		}
		outHead := attnOut[h*p.HeadDim : (h+1)*p.HeadDim]
		for i, tok := range selected {
			w := scores[i] / denom
			vHead := st.V[tok][kvh*p.HeadDim : (kvh+1)*p.HeadDim]
			for d := 0; d < p.HeadDim; d++ {
				outHead[d] += float32(w * float64(vHead[d]))
			}
		}
		if len(gate) == qFullDim {
			gHead := gate[h*p.HeadDim : (h+1)*p.HeadDim]
			for d := 0; d < p.HeadDim; d++ {
				outHead[d] *= sigmoidf(gHead[d])
			}
		}
	}
	return qwen4Proj(p.Linear, p.OProjName, p.OProj, attnOut, p.HiddenSize, qFullDim)
}

func qwen4QSAFlashAttendF32Ref(
	q, kCache, vCache, gate []float32,
	P, nHeads, nKVHeads, headDim, curPos0 int, outputGate bool,
) []float32 {
	qFullDim := nHeads * headDim
	kvDim := nKVHeads * headDim
	groupSize := nHeads / nKVHeads
	if groupSize < 1 {
		groupSize = 1
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	out := make([]float32, P*qFullDim)
	const tileK = 32
	scores := make([]float32, tileK)
	acc := make([]float32, headDim)
	for t := 0; t < P; t++ {
		maxK := curPos0 + t + 1
		for h := 0; h < nHeads; h++ {
			kvh := h / groupSize
			qHead := q[t*qFullDim+h*headDim : t*qFullDim+(h+1)*headDim]
			m := float32(math.Inf(-1))
			l := float32(0)
			clear(acc)
			for ks := 0; ks < maxK; ks += tileK {
				ke := ks + tileK
				if ke > maxK {
					ke = maxK
				}
				tileM := float32(math.Inf(-1))
				for idx, kp := 0, ks; kp < ke; idx, kp = idx+1, kp+1 {
					kHead := kCache[kp*kvDim+kvh*headDim : kp*kvDim+(kvh+1)*headDim]
					var dot float32
					for d := 0; d < headDim; d++ {
						dot += qHead[d] * kHead[d]
					}
					sc := dot * scale
					scores[idx] = sc
					if sc > tileM {
						tileM = sc
					}
				}
				newM := m
				if tileM > newM {
					newM = tileM
				}
				alpha := float32(0)
				if !math.IsInf(float64(m), -1) {
					alpha = float32(math.Exp(float64(m - newM)))
				}
				for d := 0; d < headDim; d++ {
					acc[d] *= alpha
				}
				l *= alpha
				for idx, kp := 0, ks; kp < ke; idx, kp = idx+1, kp+1 {
					p := float32(math.Exp(float64(scores[idx] - newM)))
					l += p
					vHead := vCache[kp*kvDim+kvh*headDim : kp*kvDim+(kvh+1)*headDim]
					for d := 0; d < headDim; d++ {
						acc[d] += p * vHead[d]
					}
				}
				m = newM
			}
			invL := float32(0)
			if l > 0 {
				invL = 1.0 / l
			}
			dst := out[t*qFullDim+h*headDim : t*qFullDim+(h+1)*headDim]
			if outputGate && len(gate) >= P*qFullDim {
				gHead := gate[t*qFullDim+h*headDim : t*qFullDim+(h+1)*headDim]
				for d := 0; d < headDim; d++ {
					dst[d] = acc[d] * invL * sigmoidf(gHead[d])
				}
			} else {
				for d := 0; d < headDim; d++ {
					dst[d] = acc[d] * invL
				}
			}
		}
	}
	return out
}

func qwen4QSASelectTopKGroupsThreshold(scores []float32, curPos, ratio, budget int) []int {
	total := curPos + 1
	if total <= 0 {
		return nil
	}
	if ratio <= 0 {
		ratio = 4
	}
	if budget <= 0 || total <= budget {
		all := make([]int, total)
		for i := range all {
			all[i] = i
		}
		return all
	}
	nPools := total / ratio
	if nPools > len(scores) {
		nPools = len(scores)
	}
	tailStart := nPools * ratio
	tailCount := total - tailStart
	if tailCount < 0 {
		tailCount = 0
	}
	remBudget := budget - tailCount
	if remBudget < ratio {
		remBudget = ratio
	}
	topGroups := remBudget / ratio
	if topGroups < 1 {
		topGroups = 1
	}
	if topGroups > nPools {
		topGroups = nPools
	}
	type gPair struct {
		g int
		s float32
	}
	cands := make([]gPair, nPools)
	for g := 0; g < nPools; g++ {
		cands[g] = gPair{g: g, s: scores[g]}
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].s == cands[j].s {
			return cands[i].g < cands[j].g
		}
		return cands[i].s > cands[j].s
	})
	chosen := make([]int, topGroups)
	for i := 0; i < topGroups; i++ {
		chosen[i] = cands[i].g
	}
	sort.Ints(chosen)
	selected := make([]int, 0, topGroups*ratio+tailCount)
	for _, g := range chosen {
		for tok := g * ratio; tok < (g+1)*ratio && tok <= curPos; tok++ {
			selected = append(selected, tok)
		}
	}
	for tok := tailStart; tok <= curPos; tok++ {
		selected = append(selected, tok)
	}
	return selected
}
