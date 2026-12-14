package model

import "math"

type Qwen4LinearFunc func(name string, x []float32, outDim, inDim int) []float32

type Qwen4MoeMHCParams struct {
	HCCount        int
	HCLowRank      int
	HiddenSize     int
	Eps            float32
	NormGain1p     bool
	Norm           []float32
	Down           []float32
	Up             []float32
	Inject         []float32
	DownInject     []float32
	DownName       string
	UpName         string
	InjectName     string
	DownInjectName string
	Linear         Qwen4LinearFunc
}

func Qwen4MoeInitStreams(embed []float32, hcCount int) []float32 {
	if hcCount <= 0 {
		hcCount = 1
	}
	h := len(embed)
	out := make([]float32, hcCount*h)
	for c := 0; c < hcCount; c++ {
		copy(out[c*h:(c+1)*h], embed)
	}
	return out
}

func Qwen4MoeGroupedRMSNorm(streams, weight []float32, hcCount, hidden int, eps float32, gain1p bool) []float32 {
	hcDim := hcCount * hidden
	out := make([]float32, hcDim)
	if hcCount <= 0 || hidden <= 0 || len(streams) < hcDim {
		return out
	}
	if eps <= 0 {
		eps = 1e-6
	}
	for c := 0; c < hcCount; c++ {
		base := c * hidden
		var ss float64
		for i := 0; i < hidden; i++ {
			v := float64(streams[base+i])
			ss += v * v
		}
		inv := 1.0 / math.Sqrt(ss/float64(hidden)+float64(eps))
		for i := 0; i < hidden; i++ {
			w := 1.0
			if base+i < len(weight) {
				if gain1p {
					w = 1.0 + float64(weight[base+i])
				} else {
					w = float64(weight[base+i])
				}
			}
			out[base+i] = float32(float64(streams[base+i]) * inv * w)
		}
	}
	return out
}

func qwen4MatVec(w, x []float32, outDim, inDim int) []float32 {
	out := make([]float32, outDim)
	if outDim <= 0 || inDim <= 0 || len(w) < outDim*inDim || len(x) < inDim {
		return out
	}
	for i := 0; i < outDim; i++ {
		row := w[i*inDim : (i+1)*inDim]
		var sum float64
		for j := 0; j < inDim; j++ {
			sum += float64(row[j]) * float64(x[j])
		}
		out[i] = float32(sum)
	}
	return out
}

func qwen4Proj(lin Qwen4LinearFunc, name string, w, x []float32, outDim, inDim int) []float32 {
	if len(w) >= outDim*inDim {
		return qwen4MatVec(w, x, outDim, inDim)
	}
	if lin != nil && name != "" {
		return lin(name, x, outDim, inDim)
	}
	return make([]float32, outDim)
}

func Qwen4MoeMHCCollapse(streams []float32, p Qwen4MoeMHCParams) ([]float32, []float32) {
	collapsed, normed, _ := qwen4MoeMHCCollapseWithInject(streams, p)
	return collapsed, normed
}

func qwen4MoeMHCCollapseWithInject(streams []float32, p Qwen4MoeMHCParams) ([]float32, []float32, []float32) {
	hc := p.HCCount
	if hc <= 0 {
		hc = 4
	}
	h := p.HiddenSize
	hcDim := hc * h
	normed := Qwen4MoeGroupedRMSNorm(streams, p.Norm, hc, h, p.Eps, p.NormGain1p)
	var down, injectRaw []float32
	if len(p.DownInject) >= (p.HCLowRank+hc)*hcDim || (p.Linear != nil && p.DownInjectName != "") {
		fused := qwen4Proj(p.Linear, p.DownInjectName, p.DownInject, normed, p.HCLowRank+hc, hcDim)
		down = append([]float32(nil), fused[:p.HCLowRank]...)
		injectRaw = append([]float32(nil), fused[p.HCLowRank:p.HCLowRank+hc]...)
	} else {
		down = qwen4Proj(p.Linear, p.DownName, p.Down, normed, p.HCLowRank, hcDim)
	}
	invHC := float32(1.0 / float64(hc))
	for i := range down {
		down[i] = silu(down[i] * invHC)
	}
	up := qwen4Proj(p.Linear, p.UpName, p.Up, down, hcDim, p.HCLowRank)
	collapsed := make([]float32, h)
	for c := 0; c < hc; c++ {
		base := c * h
		for d := 0; d < h; d++ {
			g := sigmoidf(up[base+d])
			collapsed[d] += g * normed[base+d]
		}
	}
	for d := 0; d < h; d++ {
		collapsed[d] *= invHC
	}
	return collapsed, normed, injectRaw
}

func Qwen4MoeMHCInject(streams, normed, blockOut []float32, p Qwen4MoeMHCParams) []float32 {
	hc := p.HCCount
	if hc <= 0 {
		hc = 4
	}
	h := p.HiddenSize
	hcDim := hc * h
	var injectRaw []float32
	if len(p.DownInject) >= (p.HCLowRank+hc)*hcDim || (p.Linear != nil && p.DownInjectName != "") {
		fused := qwen4Proj(p.Linear, p.DownInjectName, p.DownInject, normed, p.HCLowRank+hc, hcDim)
		injectRaw = fused[p.HCLowRank : p.HCLowRank+hc]
	} else {
		injectRaw = qwen4Proj(p.Linear, p.InjectName, p.Inject, normed, hc, hcDim)
	}
	return qwen4MoeMHCInjectRaw(streams, injectRaw, blockOut, hc, h)
}

func qwen4MoeMHCInjectRaw(streams, injectRaw, blockOut []float32, hc, h int) []float32 {
	hcDim := hc * h
	out := make([]float32, hcDim)
	copy(out, streams)
	if len(blockOut) < h || len(injectRaw) < hc {
		return out
	}
	invHC := float32(1.0 / float64(hc))
	for c := 0; c < hc; c++ {
		beta := 2.0 * sigmoidf(injectRaw[c]*invHC)
		base := c * h
		for d := 0; d < h; d++ {
			out[base+d] += beta * blockOut[d]
		}
	}
	return out
}

func Qwen4MoeMHCApplySublayer(streams []float32, p Qwen4MoeMHCParams, fn func([]float32) []float32) []float32 {
	collapsed, normed, injectRaw := qwen4MoeMHCCollapseWithInject(streams, p)
	y := fn(collapsed)
	if len(injectRaw) > 0 {
		hc := p.HCCount
		if hc <= 0 {
			hc = 4
		}
		return qwen4MoeMHCInjectRaw(streams, injectRaw, y, hc, p.HiddenSize)
	}
	return Qwen4MoeMHCInject(streams, normed, y, p)
}
