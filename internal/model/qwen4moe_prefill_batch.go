package model

import (
	"fmt"
	"math"
	"sort"
	"sync"

	"firstfoundation.si/trantor/internal/compute"
)

type Qwen4BatchLinearFunc func(name string, x []float32, rows, outDim, inDim int) []float32

func qwen4ProjBatch(blin Qwen4BatchLinearFunc, lin Qwen4LinearFunc, name string, w, x []float32, rows, outDim, inDim int) []float32 {
	if rows <= 0 || outDim <= 0 || inDim <= 0 {
		return nil
	}
	if len(w) < outDim*inDim && blin != nil && name != "" {
		return blin(name, x, rows, outDim, inDim)
	}
	out := make([]float32, rows*outDim)
	for r := 0; r < rows; r++ {
		y := qwen4Proj(lin, name, w, x[r*inDim:(r+1)*inDim], outDim, inDim)
		copy(out[r*outDim:(r+1)*outDim], y)
	}
	return out
}

func (m *Model) ensureQwen4ActPool(be compute.Backend) *qwen4ActBufPool {
	if m == nil || be == nil {
		return nil
	}
	mu := m.qwen4ExpertLock()
	mu.Lock()
	defer mu.Unlock()
	if m.qwen4ActPool != nil && m.qwen4ActPool.be == be {
		return m.qwen4ActPool
	}
	if m.qwen4ActPool != nil {
		m.qwen4ActPool.Close()
	}
	m.qwen4ActPool = newQwen4ActBufPool(be)
	return m.qwen4ActPool
}

func qwen4BackendSingleLinear(s *Session, actPool *qwen4ActBufPool) Qwen4LinearFunc {
	be := s.Backend
	return func(name string, x []float32, outDim, inDim int) []float32 {
		if s.CPUOffloadExperts && isRoutedExpertWeight(name) {
			return s.M.residentMatRows(name, x, outDim, inDim)
		}
		if qt := s.M.kqw[name]; qt != nil {
			requireResidentShape("resident k-quant", name, qt.out, qt.in, outDim, inDim)
			if !s.supportsRoutedExpertKQuant() || !SupportsHALKQuant(qt.kind) {
				s.admitHostStage(HostStageHostMatmul)
				return kQuantMatRows(qt, x)
			}
		}
		wt := s.glmDsaWeightHAL(name, outDim, inDim)
		xt := actPool.upload(1, inDim, x)
		yt := be.MatMul(wt, xt)
		y := be.Read(yt)
		be.Free(yt)
		return y
	}
}

func qwen4BackendBatchLinear(s *Session, actPool *qwen4ActBufPool) Qwen4BatchLinearFunc {
	be := s.Backend
	single := qwen4BackendSingleLinear(s, actPool)
	return func(name string, x []float32, rows, outDim, inDim int) []float32 {
		if rows <= 1 {
			return single(name, x, outDim, inDim)
		}
		if s.CPUOffloadExperts && isRoutedExpertWeight(name) {
			out := make([]float32, rows*outDim)
			for r := 0; r < rows; r++ {
				copy(out[r*outDim:(r+1)*outDim], s.M.residentMatRows(name, x[r*inDim:(r+1)*inDim], outDim, inDim))
			}
			return out
		}
		if qt := s.M.kqw[name]; qt != nil {
			requireResidentShape("resident k-quant", name, qt.out, qt.in, outDim, inDim)
			if !s.supportsRoutedExpertKQuant() || !SupportsHALKQuant(qt.kind) {
				s.admitHostStage(HostStageHostMatmul)
				out := make([]float32, rows*outDim)
				for r := 0; r < rows; r++ {
					copy(out[r*outDim:(r+1)*outDim], kQuantMatRows(qt, x[r*inDim:(r+1)*inDim]))
				}
				return out
			}
		}
		wt := s.glmDsaWeightHAL(name, outDim, inDim)
		xt := actPool.upload(rows, inDim, x)
		yt := be.BatchedMatMul(wt, xt, rows)
		y := be.Read(yt)
		be.Free(yt)
		return y
	}
}

func qwen4BackendSharedFFN(s *Session, actPool *qwen4ActBufPool) func(gName, uName, dName string, x []float32, rows, inter, hidden int) []float32 {
	be := s.Backend
	return func(gName, uName, dName string, x []float32, rows, inter, hidden int) []float32 {
		gw := s.glmDsaWeightHAL(gName, inter, hidden)
		uw := s.glmDsaWeightHAL(uName, inter, hidden)
		dw := s.glmDsaWeightHAL(dName, hidden, inter)
		xt := actPool.upload(rows, hidden, x)
		var gt, ut compute.Tensor
		if rows == 1 {
			gt = be.MatMul(gw, xt)
			ut = be.MatMul(uw, xt)
		} else {
			gt = be.BatchedMatMul(gw, xt, rows)
			ut = be.BatchedMatMul(uw, xt, rows)
		}
		mt := be.SwiGLU(gt, ut)
		be.Free(gt)
		be.Free(ut)
		var dt compute.Tensor
		if rows == 1 {
			dt = be.MatMul(dw, mt)
		} else {
			dt = be.BatchedMatMul(dw, mt, rows)
		}
		be.Free(mt)
		out := be.Read(dt)
		be.Free(dt)
		return out
	}
}

func qwen4RouteFromLogits(logits []float32, numExperts, topK int, normTopK bool) Qwen4MoeRouteDecision {
	if len(logits) == 0 || topK <= 0 {
		return Qwen4MoeRouteDecision{}
	}
	maxL := logits[0]
	for _, v := range logits[1:] {
		if v > maxL {
			maxL = v
		}
	}
	probs := make([]float64, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp(float64(v - maxL))
		probs[i] = e
		sum += e
	}
	inv := 1.0 / sum
	type pair struct {
		id int
		p  float64
	}
	cands := make([]pair, len(probs))
	for i, p := range probs {
		cands[i] = pair{id: i, p: p * inv}
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].p == cands[j].p {
			return cands[i].id < cands[j].id
		}
		return cands[i].p > cands[j].p
	})
	if topK > len(cands) {
		topK = len(cands)
	}
	ids := make([]int, topK)
	ws := make([]float32, topK)
	var wsum float64
	for i := 0; i < topK; i++ {
		ids[i] = cands[i].id
		wsum += cands[i].p
	}
	for i := 0; i < topK; i++ {
		if normTopK && wsum > 0 {
			ws[i] = float32(cands[i].p / wsum)
		} else {
			ws[i] = float32(cands[i].p)
		}
	}
	return Qwen4MoeRouteDecision{ExpertIDs: ids, Weights: ws}
}

func qwen4MoeMHCCollapseBatch(streams []float32, rows int, p Qwen4MoeMHCParams, blin Qwen4BatchLinearFunc) (collapsed, normed, injectRaw []float32) {
	hc := p.HCCount
	if hc <= 0 {
		hc = 4
	}
	h := p.HiddenSize
	hcDim := hc * h
	normed = make([]float32, rows*hcDim)
	for r := 0; r < rows; r++ {
		copy(normed[r*hcDim:(r+1)*hcDim], Qwen4MoeGroupedRMSNorm(streams[r*hcDim:(r+1)*hcDim], p.Norm, hc, h, p.Eps, p.NormGain1p))
	}
	var down []float32
	if len(p.DownInject) >= (p.HCLowRank+hc)*hcDim || (p.Linear != nil && p.DownInjectName != "") {
		stride := p.HCLowRank + hc
		fused := qwen4ProjBatch(blin, p.Linear, p.DownInjectName, p.DownInject, normed, rows, stride, hcDim)
		down = make([]float32, rows*p.HCLowRank)
		injectRaw = make([]float32, rows*hc)
		for r := 0; r < rows; r++ {
			copy(down[r*p.HCLowRank:(r+1)*p.HCLowRank], fused[r*stride:r*stride+p.HCLowRank])
			copy(injectRaw[r*hc:(r+1)*hc], fused[r*stride+p.HCLowRank:(r+1)*stride])
		}
	} else {
		down = qwen4ProjBatch(blin, p.Linear, p.DownName, p.Down, normed, rows, p.HCLowRank, hcDim)
		injectRaw = qwen4ProjBatch(blin, p.Linear, p.InjectName, p.Inject, normed, rows, hc, hcDim)
	}
	invHC := float32(1.0 / float64(hc))
	for i := range down {
		down[i] = silu(down[i] * invHC)
	}
	up := qwen4ProjBatch(blin, p.Linear, p.UpName, p.Up, down, rows, hcDim, p.HCLowRank)
	collapsed = make([]float32, rows*h)
	for r := 0; r < rows; r++ {
		uRow := up[r*hcDim : (r+1)*hcDim]
		nRow := normed[r*hcDim : (r+1)*hcDim]
		cRow := collapsed[r*h : (r+1)*h]
		for c := 0; c < hc; c++ {
			base := c * h
			for d := 0; d < h; d++ {
				cRow[d] += sigmoidf(uRow[base+d]) * nRow[base+d]
			}
		}
		for d := 0; d < h; d++ {
			cRow[d] *= invHC
		}
	}
	return collapsed, normed, injectRaw
}

func qwen4MoeMHCInjectBatch(streams, blockOut, injectRaw []float32, rows int, p Qwen4MoeMHCParams) {
	hc := p.HCCount
	if hc <= 0 {
		hc = 4
	}
	h := p.HiddenSize
	hcDim := hc * h
	invHC := float32(1.0 / float64(hc))
	for r := 0; r < rows; r++ {
		stRow := streams[r*hcDim : (r+1)*hcDim]
		bRow := blockOut[r*h : (r+1)*h]
		injRow := injectRaw[r*hc : (r+1)*hc]
		for c := 0; c < hc; c++ {
			g := float32(2.0) * sigmoidf(injRow[c]*invHC)
			base := c * h
			for d := 0; d < h; d++ {
				stRow[base+d] += g * bRow[d]
			}
		}
	}
}

func qwen4MoePLEBatch(streams []float32, tokenIDs []int, st *Qwen4MoePLEState, p *Qwen4MoePLEParams, blin Qwen4BatchLinearFunc) error {
	rows := len(tokenIDs)
	hc := p.HCCount
	if hc <= 0 {
		hc = 4
	}
	h := p.HiddenSize
	hcDim := hc * h
	headDim := p.HeadDim
	if headDim <= 0 {
		headDim = 128
	}
	gathered := make([]float32, rows*h)
	allRowIDs := make([][]int64, rows)
	for r, tid := range tokenIDs {
		rowIDs, err := Qwen4MoePLEComputeRowIDs(int64(tid), st, p)
		if err != nil {
			return err
		}
		allRowIDs[r] = rowIDs
	}
	if rows >= 4 {
		workers := 8
		if rows < workers {
			workers = rows
		}
		var wg sync.WaitGroup
		var firstErr error
		var errOnce sync.Once
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			wid := w
			go func() {
				defer wg.Done()
				for r := wid; r < rows; r += workers {
					dst := gathered[r*h : (r+1)*h]
					for i, rid := range allRowIDs[r] {
						row, err := p.LookupRow(rid)
						if err != nil {
							errOnce.Do(func() { firstErr = err })
							return
						}
						off := i * headDim
						if off+headDim <= h {
							copy(dst[off:off+headDim], row[:headDim])
						}
					}
				}
			}()
		}
		wg.Wait()
		if firstErr != nil {
			return firstErr
		}
	} else {
		for r := 0; r < rows; r++ {
			dst := gathered[r*h : (r+1)*h]
			for i, rid := range allRowIDs[r] {
				row, err := p.LookupRow(rid)
				if err != nil {
					return err
				}
				off := i * headDim
				if off+headDim <= h {
					copy(dst[off:off+headDim], row[:headDim])
				}
			}
		}
	}
	kProjAll := qwen4ProjBatch(blin, p.Linear, p.KeyProjName, p.KeyProj, gathered, rows, hcDim, h)
	vProjAll := qwen4ProjBatch(blin, p.Linear, p.ValueProjName, p.ValueProj, gathered, rows, h, h)
	invSqrtH := 1.0 / math.Sqrt(float64(h))
	convK := p.ConvKernel
	if convK <= 0 {
		convK = 4
	}
	dil := p.ConvDilation
	if dil <= 0 {
		dil = 3
	}
	ringLen := (convK - 1) * dil
	for r := 0; r < rows; r++ {
		stRow := streams[r*hcDim : (r+1)*hcDim]
		kNorm := Qwen4MoeGroupedRMSNorm(kProjAll[r*hcDim:(r+1)*hcDim], p.NormKey, hc, h, p.Eps, p.NormGain1p)
		qNorm := Qwen4MoeGroupedRMSNorm(stRow, p.NormQuery, hc, h, p.Eps, p.NormGain1p)
		vProj := vProjAll[r*h : (r+1)*h]
		gv := make([]float32, hcDim)
		for c := 0; c < hc; c++ {
			base := c * h
			var dot float64
			for d := 0; d < h; d++ {
				dot += float64(kNorm[base+d]) * float64(qNorm[base+d])
			}
			g := dot * invSqrtH
			var sign float64
			if g > 0 {
				sign = 1.0
			} else if g < 0 {
				sign = -1.0
			}
			absG := math.Abs(g)
			if absG < 1e-6 {
				absG = 1e-6
			}
			gate := sigmoidf(float32(sign * math.Sqrt(absG)))
			for d := 0; d < h; d++ {
				gv[base+d] = gate * vProj[d]
			}
		}
		convIn := Qwen4MoeGroupedRMSNorm(gv, p.NormConv, hc, h, p.Eps, p.NormGain1p)
		for ch := 0; ch < hcDim; ch++ {
			var acc float64
			wOff := ch * convK
			for j := 0; j < convK-1; j++ {
				lag := (convK - 1 - j) * dil
				ringPos := len(st.ConvRing) - lag
				if ringPos >= 0 && ringPos < len(st.ConvRing) {
					acc += float64(p.Conv1d[wOff+j]) * float64(st.ConvRing[ringPos][ch])
				}
			}
			acc += float64(p.Conv1d[wOff+convK-1]) * float64(convIn[ch])
			stRow[ch] += gv[ch] + silu(float32(acc))
		}
		if ringLen > 0 {
			if len(st.ConvRing) < ringLen {
				st.ConvRing = append(st.ConvRing, convIn)
			} else {
				copy(st.ConvRing, st.ConvRing[1:])
				st.ConvRing[ringLen-1] = convIn
			}
		}
	}
	return nil
}

func qwen4MoeGDNBatch(st *Qwen4MoeGDNLayerState, p *Qwen4MoeGDNLayerParams, x []float32, rows int, blin Qwen4BatchLinearFunc) []float32 {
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
	var mixedAll, zAll []float32
	if len(p.InProjQKVGate) >= (convDim+vDim)*p.HiddenSize || (p.Linear != nil && p.InProjQKVGateName != "") {
		stride := convDim + vDim
		fused := qwen4ProjBatch(blin, p.Linear, p.InProjQKVGateName, p.InProjQKVGate, x, rows, stride, p.HiddenSize)
		mixedAll = make([]float32, rows*convDim)
		zAll = make([]float32, rows*vDim)
		for r := 0; r < rows; r++ {
			copy(mixedAll[r*convDim:(r+1)*convDim], fused[r*stride:r*stride+convDim])
			copy(zAll[r*vDim:(r+1)*vDim], fused[r*stride+convDim:(r+1)*stride])
		}
	} else {
		mixedAll = qwen4ProjBatch(blin, p.Linear, p.InProjQKVName, p.InProjQKV, x, rows, convDim, p.HiddenSize)
		zAll = qwen4ProjBatch(blin, p.Linear, p.InProjZName, p.InProjZ, x, rows, vDim, p.HiddenSize)
	}
	var bAll, aAll []float32
	if len(p.InProjBA) >= 2*p.NumVHeads*p.HiddenSize || (p.Linear != nil && p.InProjBAName != "") {
		stride := 2 * p.NumVHeads
		fused := qwen4ProjBatch(blin, p.Linear, p.InProjBAName, p.InProjBA, x, rows, stride, p.HiddenSize)
		bAll = make([]float32, rows*p.NumVHeads)
		aAll = make([]float32, rows*p.NumVHeads)
		for r := 0; r < rows; r++ {
			copy(bAll[r*p.NumVHeads:(r+1)*p.NumVHeads], fused[r*stride:r*stride+p.NumVHeads])
			copy(aAll[r*p.NumVHeads:(r+1)*p.NumVHeads], fused[r*stride+p.NumVHeads:(r+1)*stride])
		}
	} else {
		bAll = qwen4ProjBatch(blin, p.Linear, p.InProjBName, p.InProjB, x, rows, p.NumVHeads, p.HiddenSize)
		aAll = qwen4ProjBatch(blin, p.Linear, p.InProjAName, p.InProjA, x, rows, p.NumVHeads, p.HiddenSize)
	}
	repeat := p.NumVHeads / p.NumKHeads
	if repeat < 1 {
		repeat = 1
	}
	qScale := float32(1.0 / math.Sqrt(float64(p.KHeadDim)))
	coreAll := make([]float32, rows*vDim)
	convOut := make([]float32, convDim)
	qNorm := make([]float32, kDim)
	kNorm := make([]float32, kDim)
	for r := 0; r < rows; r++ {
		mixed := append([]float32(nil), mixedAll[r*convDim:(r+1)*convDim]...)
		z := zAll[r*vDim : (r+1)*vDim]
		b := bAll[r*p.NumVHeads : (r+1)*p.NumVHeads]
		a := aAll[r*p.NumVHeads : (r+1)*p.NumVHeads]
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
		for h := 0; h < p.NumKHeads; h++ {
			qSl := convOut[h*p.KHeadDim : (h+1)*p.KHeadDim]
			kSl := convOut[kDim+h*p.KHeadDim : kDim+(h+1)*p.KHeadDim]
			l2normInto(qNorm[h*p.KHeadDim:(h+1)*p.KHeadDim], qSl, eps)
			l2normInto(kNorm[h*p.KHeadDim:(h+1)*p.KHeadDim], kSl, eps)
			for d := 0; d < p.KHeadDim; d++ {
				qNorm[h*p.KHeadDim+d] *= qScale
			}
		}
		core := coreAll[r*vDim : (r+1)*vDim]
		if p.cpuRows {
			qwen4CPURecurrent(st, p, qNorm, kNorm, convOut[2*kDim:], z, b, a, core, repeat, eps)
			continue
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
	}
	return qwen4ProjBatch(blin, p.Linear, p.OutProjName, p.OutProj, coreAll, rows, p.HiddenSize, vDim)
}

func qwen4MoeQSABatch(st *Qwen4MoeQSALayerState, p *Qwen4MoeQSALayerParams, x []float32, positions []MRoPEAxisPosition, blin Qwen4BatchLinearFunc) []float32 {
	rows := len(positions)
	qFullDim := p.NumHeads * p.HeadDim
	qProjDim := qFullDim
	if p.OutputGateSigmoid {
		qProjDim = 2 * qFullDim
	}
	kvDim := p.NumKVHeads * p.HeadDim
	var qRawAll, kRawAll, vRawAll []float32
	if len(p.QKVProj) >= (qProjDim+2*kvDim)*p.HiddenSize || (p.Linear != nil && p.QKVProjName != "") {
		stride := qProjDim + 2*kvDim
		qkv := qwen4ProjBatch(blin, p.Linear, p.QKVProjName, p.QKVProj, x, rows, stride, p.HiddenSize)
		qRawAll = make([]float32, rows*qProjDim)
		kRawAll = make([]float32, rows*kvDim)
		vRawAll = make([]float32, rows*kvDim)
		for r := 0; r < rows; r++ {
			copy(qRawAll[r*qProjDim:(r+1)*qProjDim], qkv[r*stride:r*stride+qProjDim])
			copy(kRawAll[r*kvDim:(r+1)*kvDim], qkv[r*stride+qProjDim:r*stride+qProjDim+kvDim])
			copy(vRawAll[r*kvDim:(r+1)*kvDim], qkv[r*stride+qProjDim+kvDim:(r+1)*stride])
		}
	} else {
		qRawAll = qwen4ProjBatch(blin, p.Linear, p.QProjName, p.QProj, x, rows, qProjDim, p.HiddenSize)
		kRawAll = qwen4ProjBatch(blin, p.Linear, p.KProjName, p.KProj, x, rows, kvDim, p.HiddenSize)
		vRawAll = qwen4ProjBatch(blin, p.Linear, p.VProjName, p.VProj, x, rows, kvDim, p.HiddenSize)
	}
	var idxQAll, idxKAll []float32
	hasIdx := p.Indexer.IndexNHeads > 0 && p.Indexer.IndexHeadDim > 0
	idxQDim := p.Indexer.IndexNHeads * p.Indexer.IndexHeadDim
	idxKDim := p.Indexer.IndexHeadDim
	if hasIdx {
		if len(p.Indexer.QKProj) >= (idxQDim+idxKDim)*p.Indexer.HiddenSize || (p.Indexer.Linear != nil && p.Indexer.QKProjName != "") {
			stride := idxQDim + idxKDim
			qk := qwen4ProjBatch(blin, p.Indexer.Linear, p.Indexer.QKProjName, p.Indexer.QKProj, x, rows, stride, p.Indexer.HiddenSize)
			idxQAll = make([]float32, rows*idxQDim)
			idxKAll = make([]float32, rows*idxKDim)
			for r := 0; r < rows; r++ {
				copy(idxQAll[r*idxQDim:(r+1)*idxQDim], qk[r*stride:r*stride+idxQDim])
				copy(idxKAll[r*idxKDim:(r+1)*idxKDim], qk[r*stride+idxQDim:(r+1)*stride])
			}
		} else {
			idxQAll = qwen4ProjBatch(blin, p.Indexer.Linear, p.Indexer.QProjName, p.Indexer.QProj, x, rows, idxQDim, p.Indexer.HiddenSize)
			idxKAll = qwen4ProjBatch(blin, p.Indexer.Linear, p.Indexer.KProjName, p.Indexer.KProj, x, rows, idxKDim, p.Indexer.HiddenSize)
		}
	}
	ropeCfg := p.MRoPE
	if ropeCfg.HeadDim <= 0 {
		ropeCfg = DefaultQwen4MoeMRoPEConfig()
		ropeCfg.HeadDim = p.HeadDim
	}
	scale := 1.0 / math.Sqrt(float64(p.HeadDim))
	groupSize := p.NumHeads / p.NumKVHeads
	if groupSize < 1 {
		groupSize = 1
	}
	attnOutAll := make([]float32, rows*qFullDim)
	q := make([]float32, qFullDim)
	var gate []float32
	if p.OutputGateSigmoid {
		gate = make([]float32, qFullDim)
	}
	var scores []float64
	for r := 0; r < rows; r++ {
		qRaw := qRawAll[r*qProjDim : (r+1)*qProjDim]
		kRaw := append([]float32(nil), kRawAll[r*kvDim:(r+1)*kvDim]...)
		vRaw := append([]float32(nil), vRawAll[r*kvDim:(r+1)*kvDim]...)
		if p.OutputGateSigmoid {
			for h := 0; h < p.NumHeads; h++ {
				srcOff := h * 2 * p.HeadDim
				dstOff := h * p.HeadDim
				copy(q[dstOff:dstOff+p.HeadDim], qRaw[srcOff:srcOff+p.HeadDim])
				copy(gate[dstOff:dstOff+p.HeadDim], qRaw[srcOff+p.HeadDim:srcOff+2*p.HeadDim])
			}
		} else {
			copy(q, qRaw)
		}
		qwen4RMSNormPerHeadInPlace(q, p.QNorm, p.NumHeads, p.HeadDim, p.Eps, p.NormGain1p)
		qwen4RMSNormPerHeadInPlace(kRaw, p.KNorm, p.NumKVHeads, p.HeadDim, p.Eps, p.NormGain1p)
		pos := positions[r]
		cos, sin := Qwen4MoeMRoPEFreqs(ropeCfg, pos)
		ApplyQwen4MoeMRoPEInPlace(q, p.HeadDim, cos, sin)
		ApplyQwen4MoeMRoPEInPlace(kRaw, p.HeadDim, cos, sin)

		curPos := len(st.K)
		st.K = append(st.K, kRaw)
		st.V = append(st.V, vRaw)
		st.Positions = append(st.Positions, pos)

		var selected []int
		if hasIdx {
			idxQ := idxQAll[r*idxQDim : (r+1)*idxQDim]
			idxK := append([]float32(nil), idxKAll[r*idxKDim:(r+1)*idxKDim]...)
			st.RawIdxK = append(st.RawIdxK, idxK)
			ratio := p.Indexer.CompressRatio
			if ratio <= 0 {
				ratio = 4
			}
			if len(st.RawIdxK)%ratio == 0 {
				g := len(st.RawIdxK)/ratio - 1
				start := g * ratio
				end := start + ratio
				pooled := make([]float32, idxKDim)
				invRatio := float32(1.0 / float64(ratio))
				for t := start; t < end; t++ {
					for d := 0; d < idxKDim; d++ {
						pooled[d] += st.RawIdxK[t][d] * invRatio
					}
				}
				pooled = qwen4RMSNormVec(pooled, p.Indexer.KNorm, p.Indexer.Eps, p.Indexer.NormGain1p)
				idxRope := p.Indexer.MRoPE
				if idxRope.HeadDim <= 0 {
					idxRope = DefaultQwen4MoeMRoPEConfig()
					idxRope.HeadDim = idxKDim
				}
				gPos := Qwen4MoeGroupStartPos(st.Positions, g, ratio)
				kCos, kSin := Qwen4MoeMRoPEFreqs(idxRope, gPos)
				ApplyQwen4MoeMRoPEInPlace(pooled, idxKDim, kCos, kSin)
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

		attnOut := attnOutAll[r*qFullDim : (r+1)*qFullDim]
		if cap(scores) < len(selected) {
			scores = make([]float64, len(selected))
		} else {
			scores = scores[:len(selected)]
		}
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
				sc := dot * scale
				scores[i] = sc
				if sc > maxScore {
					maxScore = sc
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
	}
	return qwen4ProjBatch(blin, p.Linear, p.OProjName, p.OProj, attnOutAll, rows, p.HiddenSize, qFullDim)
}

func qwen4MoeMoEBatch(p *Qwen4MoeMoELayerParams, x []float32, rows int, blin Qwen4BatchLinearFunc) ([]float32, Qwen4MoeRouteDecision) {
	gateLogits := qwen4ProjBatch(blin, p.Linear, p.GateName, p.Gate, x, rows, p.NumExperts, p.HiddenSize)
	byExpert := make(map[int][]qwen4ExpertAssign, p.TopK*rows)
	var lastRoute Qwen4MoeRouteDecision
	for r := 0; r < rows; r++ {
		rd := qwen4RouteFromLogits(gateLogits[r*p.NumExperts:(r+1)*p.NumExperts], p.NumExperts, p.TopK, p.NormTopKProb)
		lastRoute = rd
		for i, eid := range rd.ExpertIDs {
			byExpert[eid] = append(byExpert[eid], qwen4ExpertAssign{tok: r, w: rd.Weights[i]})
		}
	}
	eids := make([]int, 0, len(byExpert))
	for eid := range byExpert {
		eids = append(eids, eid)
	}
	sort.Ints(eids)
	var out []float32
	if p.RunLayerExpertsBatch != nil {
		if routedOut, ok := p.RunLayerExpertsBatch(eids, byExpert, x, rows); ok {
			out = routedOut
		}
	}
	if out == nil {
		out = make([]float32, rows*p.HiddenSize)
		guStride := 2 * p.MoEInter * p.HiddenSize
		splitStride := p.MoEInter * p.HiddenSize
		downStride := p.HiddenSize * p.MoEInter
		for _, eid := range eids {
			list := byExpert[eid]
			k := len(list)
			if p.RunExpertBatch != nil {
				xBatch := make([]float32, k*p.HiddenSize)
				for i, a := range list {
					copy(xBatch[i*p.HiddenSize:(i+1)*p.HiddenSize], x[a.tok*p.HiddenSize:(a.tok+1)*p.HiddenSize])
				}
				yBatch := p.RunExpertBatch(eid, xBatch, k)
				for i, a := range list {
					dst := out[a.tok*p.HiddenSize : (a.tok+1)*p.HiddenSize]
					src := yBatch[i*p.HiddenSize : (i+1)*p.HiddenSize]
					for d := 0; d < p.HiddenSize; d++ {
						dst[d] += a.w * src[d]
					}
				}
				continue
			}
			for _, a := range list {
				xr := x[a.tok*p.HiddenSize : (a.tok+1)*p.HiddenSize]
				var eo []float32
				if p.RunExpert != nil {
					eo = p.RunExpert(eid, xr)
				} else if p.LookupExpert != nil {
					gu, dn := p.LookupExpert(eid)
					eo = qwen4SwiGLUFused(xr, gu, dn, p.MoEInter, p.HiddenSize)
				} else if p.LookupExpertSplit != nil {
					gw, uw, dn := p.LookupExpertSplit(eid)
					eo = qwen4SwiGLUSplit(xr, gw, uw, dn, p.MoEInter, p.HiddenSize)
				} else if len(p.GateUpExps) >= (eid+1)*guStride && len(p.DownExps) >= (eid+1)*downStride {
					gu := p.GateUpExps[eid*guStride : (eid+1)*guStride]
					dn := p.DownExps[eid*downStride : (eid+1)*downStride]
					eo = qwen4SwiGLUFused(xr, gu, dn, p.MoEInter, p.HiddenSize)
				} else if len(p.GateExps) >= (eid+1)*splitStride && len(p.UpExps) >= (eid+1)*splitStride && len(p.DownExps) >= (eid+1)*downStride {
					gw := p.GateExps[eid*splitStride : (eid+1)*splitStride]
					uw := p.UpExps[eid*splitStride : (eid+1)*splitStride]
					dn := p.DownExps[eid*downStride : (eid+1)*downStride]
					eo = qwen4SwiGLUSplit(xr, gw, uw, dn, p.MoEInter, p.HiddenSize)
				}
				dst := out[a.tok*p.HiddenSize : (a.tok+1)*p.HiddenSize]
				for d := 0; d < p.HiddenSize && d < len(eo); d++ {
					dst[d] += a.w * eo[d]
				}
			}
		}
	}
	hasSharedF32 := p.SharedInter > 0 && len(p.SharedGate) >= p.SharedInter*p.HiddenSize &&
		len(p.SharedUp) >= p.SharedInter*p.HiddenSize && len(p.SharedDown) >= p.HiddenSize*p.SharedInter
	hasSharedLin := p.SharedInter > 0 && p.Linear != nil && p.SharedGateName != "" && p.SharedUpName != "" && p.SharedDownName != ""
	if hasSharedF32 || hasSharedLin {
		var shAll []float32
		if !hasSharedF32 && p.RunSharedExpert != nil {
			shAll = p.RunSharedExpert(x, rows)
		} else {
			gAll := qwen4ProjBatch(blin, p.Linear, p.SharedGateName, p.SharedGate, x, rows, p.SharedInter, p.HiddenSize)
			uAll := qwen4ProjBatch(blin, p.Linear, p.SharedUpName, p.SharedUp, x, rows, p.SharedInter, p.HiddenSize)
			mid := make([]float32, rows*p.SharedInter)
			for i := range mid {
				mid[i] = silu(gAll[i]) * uAll[i]
			}
			shAll = qwen4ProjBatch(blin, p.Linear, p.SharedDownName, p.SharedDown, mid, rows, p.HiddenSize, p.SharedInter)
		}
		for r := 0; r < rows; r++ {
			shScale := float32(1.0)
			if len(p.SharedGateInp) >= p.HiddenSize {
				var dot float64
				xr := x[r*p.HiddenSize : (r+1)*p.HiddenSize]
				for d := 0; d < p.HiddenSize; d++ {
					dot += float64(p.SharedGateInp[d]) * float64(xr[d])
				}
				shScale = sigmoidf(float32(dot))
			}
			dst := out[r*p.HiddenSize : (r+1)*p.HiddenSize]
			shOut := shAll[r*p.HiddenSize : (r+1)*p.HiddenSize]
			for d := 0; d < p.HiddenSize; d++ {
				dst[d] += shScale * shOut[d]
			}
		}
	}
	return out, lastRoute
}

const qwen4PrefillChunkSize = 256

func (s *Qwen4MoeSession) PrefillTokens(ids []int) ([]float32, error) {
	if len(ids) == 0 {
		return nil, fmt.Errorf("qwen4moe: empty prefill")
	}
	if len(ids) == 1 {
		return s.StepNextTextToken(ids[0])
	}
	p := s.Params
	hc := p.HCCount
	if hc <= 0 {
		hc = 4
	}
	h := p.HiddenSize
	hcDim := hc * h
	var lastStream []float32
	for start := 0; start < len(ids); start += qwen4PrefillChunkSize {
		end := start + qwen4PrefillChunkSize
		if end > len(ids) {
			end = len(ids)
		}
		chunk := ids[start:end]
		rows := len(chunk)
		positions := make([]MRoPEAxisPosition, rows)
		streams := make([]float32, rows*hcDim)
		for r, tid := range chunk {
			if tid < 0 || tid >= p.VocabSize {
				return nil, fmt.Errorf("qwen4moe: token %d out of vocab [0,%d)", tid, p.VocabSize)
			}
			pos, err := s.Cursor.DecodeStep()
			if err != nil {
				return nil, err
			}
			positions[r] = pos
			embed := s.lookupEmbed(tid)
			copy(streams[r*hcDim:(r+1)*hcDim], Qwen4MoeInitStreams(embed, hc))
		}
		for l, lp := range p.Layers {
			if p.PLE != nil && p.PLE.LayerIdx == l && p.PLE.LookupRow != nil {
				if err := qwen4MoePLEBatch(streams, chunk, s.PLE, p.PLE, p.BatchLinear); err != nil {
					return nil, err
				}
			}
			attnIn, _, attnInj := qwen4MoeMHCCollapseBatch(streams, rows, lp.HCAttn, p.BatchLinear)
			var attnOut []float32
			if lp.Kind == "full_attention" {
				attnOut = qwen4MoeQSABatch(s.QSA[l], lp.QSA, attnIn, positions, p.BatchLinear)
			} else {
				attnOut = qwen4MoeGDNBatch(s.GDN[l], lp.GDN, attnIn, rows, p.BatchLinear)
			}
			qwen4MoeMHCInjectBatch(streams, attnOut, attnInj, rows, lp.HCAttn)
			if lp.MoE != nil {
				ffnIn, _, ffnInj := qwen4MoeMHCCollapseBatch(streams, rows, lp.HCFFN, p.BatchLinear)
				ffnOut, route := qwen4MoeMoEBatch(lp.MoE, ffnIn, rows, p.BatchLinear)
				s.LastRoutes[l] = route
				qwen4MoeMHCInjectBatch(streams, ffnOut, ffnInj, rows, lp.HCFFN)
			}
		}
		lastStream = streams[(rows-1)*hcDim : rows*hcDim]
	}
	s.LastH = append([]float32(nil), lastStream...)
	finalHidden, _ := Qwen4MoeMHCCollapse(lastStream, p.OutputHC)
	return s.projectLMHead(finalHidden), nil
}
