package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// TRANTOR_QWEN4_CPU_BATCH=0 replays per-token projections. Set 1 to opt in on other CPU configurations.
func (m *Model) qwen4CPUBatchLinear() Qwen4BatchLinearFunc {
	switch os.Getenv("TRANTOR_QWEN4_CPU_BATCH") {
	case "1":
		return m.qwen4CPUProject
	case "":
		if m.qwen4CPUMappedDefault() {
			return m.qwen4CPUProject
		}
	}
	return nil
}

func (m *Model) qwen4CPUMappedDefault() bool {
	c := m.Cfg
	if !c.IsQwen4Family() || c.NumLayers != 40 || c.HiddenSize != 2048 ||
		c.NumExperts != 256 || c.NumExpertsPerTok != 8 || c.VocabSize != 248320 ||
		m.lora != nil || m.prism != nil || len(m.q4kw) == 0 ||
		m.expertCheckpoint != nil || m.denseResidentBoundBytes > 0 {
		return false
	}
	owner := m.ensureWeightCloser()
	owner.mu.Lock()
	defer owner.mu.Unlock()
	if _, ok := owner.c.(*mappedResidentWeightCloser); !ok || owner.closed || owner.closing {
		return false
	}
	for name, q := range m.q4kw {
		if q != nil && q.lazy != nil && len(q.raw) > 0 && isRoutedExpertWeight(name) {
			return true
		}
	}
	return false
}

func (m *Model) qwen4CPUProject(name string, x []float32, rows, out, in int) []float32 {
	if rows == 1 {
		return m.qwen4CPUSingle(name, x[:in], out, in)
	}
	if qt := m.q8w[name]; qt != nil && m.lora == nil && m.prism == nil && !m.has(name) {
		requireResidentShape("resident Q8", name, qt.out, qt.in, out, in)
		return qwen4Q8Panel(qt, x, rows)
	}
	if m.lora == nil && m.prism == nil && !m.has(name) && m.q8w[name] == nil && m.q4w[name] == nil {
		if qt := m.q4kw[name]; qt != nil {
			if qt.numaPool == nil && !q4kSDOTEnabled() {
				requireResidentShape("resident Q4_K", name, qt.out, qt.in, out, in)
				return q4kGemm(qt, x, rows)
			}
		} else if qt := m.kqw[name]; qt != nil && qt.numaPool == nil && !qt.w3MLP &&
			qt.kind.blockWeights() == qkK && !kQuantSDOTEnabled(qt.kind) {
			requireResidentShape("resident k-quant", name, qt.out, qt.in, out, in)
			y := make([]float32, rows*out)
			kQuantMatRowsIntoBatch(qt, x, rows, y)
			return y
		}
	}
	return qwen4ProjBatch(nil, m.qwen4CPUSingle, name, nil, x, rows, out, in)
}

func qwen4Q8Panel(qt *q8Tensor, x []float32, rows int) []float32 {
	out, in := qt.out, qt.in
	y := make([]float32, rows*out)
	vec := make([]q8Vec, rows)
	for r := range vec {
		vec[r] = quantizeVecQ8(x[r*in:][:in])
	}
	strip := max(1, 64*1024/in)
	body := func(lo, hi int) {
		for first := lo; first < hi; first += strip {
			last := min(first+strip, hi)
			for r, qv := range vec {
				qMatRowsRange(qt, qv, y[r*out:][:out], first, last)
			}
		}
	}
	if workers := q8DecodeWorkers(); workers > 1 && out*in*rows >= parThreshold {
		parFor(out, workers, body)
	} else {
		body(0, out)
	}
	return y
}

func (m *Model) qwen4CPUSingle(name string, x []float32, out, in int) []float32 {
	q := m.kqw[name]
	if q == nil || q.kind != kindQ8_0 || q.numaPool != nil || q.w3MLP || kQuantSDOTEnabled(q.kind) ||
		m.lora != nil || m.prism != nil || m.q8w[name] != nil || m.q4w[name] != nil || m.q4kw[name] != nil || m.has(name) {
		return m.residentMatRows(name, x, out, in)
	}
	requireResidentShape("resident k-quant", name, q.out, q.in, out, in)
	q.ensureRawCPU("GEMV")
	y := make([]float32, out)
	parForRange(out, out*in, func(lo, hi int) {
		qwen4Q8Rows(q.raw, x, y, q.nblk, lo, hi)
	})
	return y
}

func qwen4Q8Rows(raw []byte, x, y []float32, blocks, lo, hi int) {
	for row := lo; row < hi; row++ {
		weights := raw[row*blocks*q8_0BlockBytes:]
		var acc float32
		for b := 0; b < blocks; b++ {
			blk := weights[b*q8_0BlockBytes:][:q8_0BlockBytes]
			d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk)))
			q := blk[2:]
			z := x[b*q8_0BlockWeights:][:q8_0BlockWeights]
			var a0, a1, a2, a3 float32
			for i := 0; i < q8_0BlockWeights; i += 4 {
				a0 += (float32(int8(q[i])) * d) * z[i]
				a1 += (float32(int8(q[i+1])) * d) * z[i+1]
				a2 += (float32(int8(q[i+2])) * d) * z[i+2]
				a3 += (float32(int8(q[i+3])) * d) * z[i+3]
			}
			acc += (a0 + a1) + (a2 + a3)
		}
		y[row] = acc
	}
}

func qwen4CPURecurrent(st *Qwen4MoeGDNLayerState, p *Qwen4MoeGDNLayerParams, qNorm, kNorm, v, z, b, a, core []float32, repeat int, eps float32) {
	kd, vd := p.KHeadDim, p.VHeadDim
	parForRange(p.NumVHeads, p.NumVHeads*kd*vd, func(lo, hi int) {
		acc := make([]float64, vd)
		for h := lo; h < hi; h++ {
			kh := h / repeat
			if p.TiledVHeads && p.NumKHeads > 0 {
				kh = h % p.NumKHeads
			}
			qRow, kRow := qNorm[kh*kd:][:kd], kNorm[kh*kd:][:kd]
			vRow, dst := v[h*vd:][:vd], core[h*vd:][:vd]
			beta := sigmoidf(b[h])
			aa := float32(math.Exp(float64(p.ALog[h])))
			dt := softplus(a[h] + p.DtBias[h])
			decay := float32(math.Exp(float64(-aa * dt)))
			state := st.Recurrent[h]
			clear(acc)
			for i, k := range kRow {
				row := state[i*vd:][:vd]
				for d, old := range row {
					sd := old * decay
					row[d] = sd
					acc[d] += float64(sd) * float64(k)
				}
			}
			for d, mem := range acc {
				dst[d] = float32((float64(vRow[d]) - mem) * float64(beta))
			}
			clear(acc)
			for i, k := range kRow {
				row, q := state[i*vd:][:vd], qRow[i]
				for d, delta := range dst {
					sd := row[d] + k*delta
					row[d] = sd
					acc[d] += float64(sd) * float64(q)
				}
			}
			for d, readout := range acc {
				dst[d] = float32(readout)
			}
			qwen4RMSNormSigmoidGatedInPlace(dst, p.Norm, z[h*vd:][:vd], eps)
		}
	})
}

func (m *Model) bindQwen4CPUExperts(p *Qwen4MoeForwardParams) {
	if m.lora != nil || m.prism != nil || len(m.q4kw) == 0 || q4kSDOTEnabled() {
		return
	}
	for l := range p.Layers {
		moe := p.Layers[l].MoE
		if moe == nil || moe.RunExpertBatch == nil || moe.RunLayerExpertsBatch != nil {
			continue
		}
		moe.RunLayerExpertsBatch = func(eids []int, byExpert map[int][]qwen4ExpertAssign, x []float32, rows int) ([]float32, bool) {
			return m.qwen4CPUExperts(l, moe.HiddenSize, moe.MoEInter, eids, byExpert, x, rows)
		}
	}
}

func (m *Model) qwen4CPUExperts(layer, hidden, inter int, eids []int, byExpert map[int][]qwen4ExpertAssign, x []float32, rows int) ([]float32, bool) {
	if rows < 2 || len(eids) < currentWorkerCount() || m.lora != nil || m.prism != nil {
		return nil, false
	}
	type job struct {
		gate, up, down *q4kTensor
		list           []qwen4ExpertAssign
		y              []float32
	}
	get := func(suffix string, out, in int) *q4kTensor {
		name := qwen4MoeResolveName(m, suffix)
		q := m.q4kw[name]
		if q == nil || q.in != in || q.out != out || len(q.raw) == 0 || q.numaPool != nil ||
			m.q8w[name] != nil || m.q4w[name] != nil || m.has(name) {
			return nil
		}
		return q
	}
	jobs := make([]job, len(eids))
	for i, eid := range eids {
		ep := fmt.Sprintf("layers.%d.mlp.experts.%d.", layer, eid)
		j := &jobs[i]
		j.gate = get(ep+"gate_proj.weight", inter, hidden)
		j.up = get(ep+"up_proj.weight", inter, hidden)
		j.down = get(ep+"down_proj.weight", hidden, inter)
		j.list = byExpert[eid]
		if j.gate == nil || j.up == nil || j.down == nil || len(j.list) == 0 {
			return nil, false
		}
	}
	parForRange(len(jobs), len(jobs)*inter*hidden, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			j := &jobs[i]
			n := len(j.list)
			batch := x[j.list[0].tok*hidden:][:hidden]
			if n > 1 {
				batch = make([]float32, n*hidden)
				for r, a := range j.list {
					copy(batch[r*hidden:], x[a.tok*hidden:][:hidden])
				}
			}
			g, u := make([]float32, n*inter), make([]float32, n*inter)
			qwen4ExpertProduct(j.gate, batch, n, g)
			qwen4ExpertProduct(j.up, batch, n, u)
			for k := range g {
				g[k] = silu(g[k]) * u[k]
			}
			j.y = make([]float32, n*hidden)
			qwen4ExpertProduct(j.down, g, n, j.y)
		}
	})
	out := make([]float32, rows*hidden)
	for _, j := range jobs {
		for r, a := range j.list {
			dst, src := out[a.tok*hidden:][:hidden], j.y[r*hidden:][:hidden]
			for k, v := range src {
				dst[k] += a.w * v
			}
		}
	}
	return out, true
}

func qwen4ExpertProduct(q *q4kTensor, x []float32, rows int, y []float32) {
	if rows > 1 {
		q4kGemmRange(q, x, rows, y, 0, q.out)
	} else if !q4kMatRowsRangeArch(q, x, y, 0, q.out) {
		q4kMatRowsRange(q, x, y, 0, q.out)
	}
}
