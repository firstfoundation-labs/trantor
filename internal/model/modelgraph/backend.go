package modelgraph

import (
	"math"
	"strings"
)

type OpBackend interface {
	RMSNorm(dst, x, weight []float32, eps float64, unitOffset bool)
	LayerNorm(dst, x, weight, bias []float32, eps float64)
	MatVec(dst, x, weight []float32, outDim, inDim int)
	AddBias(dst, bias []float32)
	ApplyRoPE(vec []float32, numHeads, headDim, pos int, theta, partialFactor float64, interleaved bool)
	AttentionStep(out, q []float32, kCache, vCache [][]float32, numHeads, numKVHeads, headDim int, scale, logitCap float64)
	GDNStep(out, q, k, v, gate, beta, decay, state []float32, numKHeads, numVHeads, kHeadDim, vHeadDim int)
	ActivationMul(dst, gate, up []float32, activation string)
	ResidualAdd(dst, anchor []float32, scale float64)
}

type ScalarF32Backend struct{}

var _ OpBackend = ScalarF32Backend{}

func (ScalarF32Backend) RMSNorm(dst, x, weight []float32, eps float64, unitOffset bool) {
	if len(x) == 0 {
		return
	}
	var sumSq float64
	for _, v := range x {
		fv := float64(v)
		sumSq += fv * fv
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	for i, v := range x {
		scale := float64(weight[i])
		if unitOffset {
			scale += 1.0
		}
		dst[i] = float32(float64(v) * invRMS * scale)
	}
}

func (ScalarF32Backend) LayerNorm(dst, x, weight, bias []float32, eps float64) {
	if len(x) == 0 {
		return
	}
	var sum float64
	for _, v := range x {
		sum += float64(v)
	}
	mean := sum / float64(len(x))
	var varSum float64
	for _, v := range x {
		d := float64(v) - mean
		varSum += d * d
	}
	invStd := 1.0 / math.Sqrt(varSum/float64(len(x))+eps)
	for i, v := range x {
		val := (float64(v) - mean) * invStd * float64(weight[i])
		if i < len(bias) {
			val += float64(bias[i])
		}
		dst[i] = float32(val)
	}
}

func (ScalarF32Backend) MatVec(dst, x, weight []float32, outDim, inDim int) {
	for r := 0; r < outDim; r++ {
		dst[r] = float32(dotF64(weight[r*inDim:(r+1)*inDim], x[:inDim]))
	}
}

func (ScalarF32Backend) AddBias(dst, bias []float32) {
	for i := range dst {
		if i < len(bias) {
			dst[i] += bias[i]
		}
	}
}

func (ScalarF32Backend) ApplyRoPE(vec []float32, numHeads, headDim, pos int, theta, partialFactor float64, interleaved bool) {
	if partialFactor <= 0 || partialFactor > 1.0 {
		partialFactor = 1.0
	}
	rotDim := int(float64(headDim) * partialFactor)
	rotDim &^= 1
	if rotDim <= 0 {
		return
	}
	half := rotDim / 2
	for h := 0; h < numHeads; h++ {
		head := vec[h*headDim : (h+1)*headDim]
		for i := 0; i < half; i++ {
			freq := 1.0 / math.Pow(theta, float64(2*i)/float64(rotDim))
			angle := float64(pos) * freq
			cosA := math.Cos(angle)
			sinA := math.Sin(angle)
			var idx0, idx1 int
			if interleaved {
				idx0 = 2 * i
				idx1 = 2*i + 1
			} else {
				idx0 = i
				idx1 = i + half
			}
			x0 := float64(head[idx0])
			x1 := float64(head[idx1])
			head[idx0] = float32(x0*cosA - x1*sinA)
			head[idx1] = float32(x0*sinA + x1*cosA)
		}
	}
}

func (ScalarF32Backend) AttentionStep(out, q []float32, kCache, vCache [][]float32, numHeads, numKVHeads, headDim int, scale, logitCap float64) {
	seqLen := len(kCache)
	if seqLen == 0 || numHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return
	}
	clear(out[:numHeads*headDim])
	groupSize := numHeads / numKVHeads
	scores := make([]float32, seqLen)
	for h := 0; h < numHeads; h++ {
		kvHead := h / groupSize
		qHead := q[h*headDim : (h+1)*headDim]
		for t := 0; t < seqLen; t++ {
			kHead := kCache[t][kvHead*headDim : (kvHead+1)*headDim]
			dot := dotF64(qHead, kHead) * scale
			if logitCap > 0 {
				dot = logitCap * math.Tanh(dot/logitCap)
			}
			scores[t] = float32(dot)
		}
		probs := softmax(scores)
		outHead := out[h*headDim : (h+1)*headDim]
		for t := 0; t < seqLen; t++ {
			p := probs[t]
			vHead := vCache[t][kvHead*headDim : (kvHead+1)*headDim]
			for d := 0; d < headDim; d++ {
				outHead[d] += p * vHead[d]
			}
		}
	}
}

func (ScalarF32Backend) GDNStep(out, q, k, v, gate, beta, decay, state []float32, numKHeads, numVHeads, kHeadDim, vHeadDim int) {
	for kh := 0; kh < numKHeads; kh++ {
		l2NormalizeInPlace(q[kh*kHeadDim:(kh+1)*kHeadDim], 1e-6)
		l2NormalizeInPlace(k[kh*kHeadDim:(kh+1)*kHeadDim], 1e-6)
	}

	sk := make([]float32, vHeadDim)
	for vh := 0; vh < numVHeads; vh++ {
		kh := vh * numKHeads / numVHeads
		qHead := q[kh*kHeadDim : (kh+1)*kHeadDim]
		kHead := k[kh*kHeadDim : (kh+1)*kHeadDim]
		vHead := v[vh*vHeadDim : (vh+1)*vHeadDim]

		d := float32(math.Exp(-softplus(float64(decay[vh]))))
		b := float32(sigmoid(float64(beta[vh])))

		stateOff := vh * vHeadDim * kHeadDim
		S := state[stateOff : stateOff+vHeadDim*kHeadDim]

		for r := 0; r < vHeadDim; r++ {
			sk[r] = float32(dotF64(S[r*kHeadDim:(r+1)*kHeadDim], kHead))
		}
		for r := 0; r < vHeadDim; r++ {
			errVal := b * (vHead[r] - sk[r])
			row := S[r*kHeadDim : (r+1)*kHeadDim]
			for c := 0; c < kHeadDim; c++ {
				row[c] = d*row[c] + errVal*kHead[c]
			}
		}
		outHead := out[vh*vHeadDim : (vh+1)*vHeadDim]
		for r := 0; r < vHeadDim; r++ {
			outHead[r] = float32(dotF64(S[r*kHeadDim:(r+1)*kHeadDim], qHead))
		}
	}

	if len(gate) > 0 {
		total := numVHeads * vHeadDim
		for i := 0; i < total; i++ {
			out[i] *= silu(gate[i])
		}
	}
}

func (ScalarF32Backend) ActivationMul(dst, gate, up []float32, activation string) {
	switch strings.ToLower(strings.TrimSpace(activation)) {
	case "swiglu":
		for i := range up {
			dst[i] = silu(gate[i]) * up[i]
		}
	case "geglu":
		for i := range up {
			dst[i] = gelu(gate[i]) * up[i]
		}
	case "gelu":
		for i := range up {
			dst[i] = gelu(up[i])
		}
	case "silu":
		for i := range up {
			dst[i] = silu(up[i])
		}
	}
}

func (ScalarF32Backend) ResidualAdd(dst, anchor []float32, scale float64) {
	sf := float32(scale)
	for i := range dst {
		dst[i] += sf * anchor[i]
	}
}
