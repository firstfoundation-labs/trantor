package model

import "math"

type Qwen4MoeMRoPEConfig struct {
	HeadDim             int
	PartialRotaryFactor float64
	RopeTheta           float64
	MRoPESection        [3]int
	Interleaved         bool
}

func DefaultQwen4MoeMRoPEConfig() Qwen4MoeMRoPEConfig {
	return Qwen4MoeMRoPEConfig{
		HeadDim:             256,
		PartialRotaryFactor: 0.25,
		RopeTheta:           10000000,
		MRoPESection:        [3]int{11, 11, 10},
		Interleaved:         true,
	}
}

func (c Qwen4MoeMRoPEConfig) RotaryDim() int {
	hd := c.HeadDim
	if hd <= 0 {
		return 0
	}
	f := c.PartialRotaryFactor
	if f <= 0 || f >= 1 {
		return hd
	}
	dim := int(float64(hd) * f)
	if dim < 2 {
		dim = 2
	}
	if dim > hd {
		dim = hd
	}
	if dim%2 != 0 {
		dim--
	}
	return dim
}

func Qwen4MoeMRoPEInvFreq(c Qwen4MoeMRoPEConfig) []float64 {
	rotaryDim := c.RotaryDim()
	half := rotaryDim / 2
	if half <= 0 {
		return nil
	}
	theta := c.RopeTheta
	if theta <= 0 {
		theta = 10000000
	}
	inv := make([]float64, half)
	for j := 0; j < half; j++ {
		inv[j] = 1.0 / math.Pow(theta, float64(2*j)/float64(rotaryDim))
	}
	return inv
}

func Qwen4MoeMRoPEFreqs(c Qwen4MoeMRoPEConfig, pos MRoPEAxisPosition) ([]float64, []float64) {
	inv := Qwen4MoeMRoPEInvFreq(c)
	half := len(inv)
	if half == 0 {
		return nil, nil
	}
	angles := make([]float64, half)
	for j := 0; j < half; j++ {
		angles[j] = float64(pos.Temporal) * inv[j]
	}
	if c.Interleaved {
		for i := 0; i < c.MRoPESection[1]; i++ {
			idx := 1 + 3*i
			if idx >= half {
				break
			}
			angles[idx] = float64(pos.Height) * inv[idx]
		}
		for i := 0; i < c.MRoPESection[2]; i++ {
			idx := 2 + 3*i
			if idx >= half {
				break
			}
			angles[idx] = float64(pos.Width) * inv[idx]
		}
	} else {
		s0 := c.MRoPESection[0]
		s1 := s0 + c.MRoPESection[1]
		for j := s0; j < s1 && j < half; j++ {
			angles[j] = float64(pos.Height) * inv[j]
		}
		for j := s1; j < s1+c.MRoPESection[2] && j < half; j++ {
			angles[j] = float64(pos.Width) * inv[j]
		}
	}
	cos := make([]float64, half)
	sin := make([]float64, half)
	for j := 0; j < half; j++ {
		cos[j] = math.Cos(angles[j])
		sin[j] = math.Sin(angles[j])
	}
	return cos, sin
}

func ApplyQwen4MoeMRoPEInPlace(heads []float32, headDim int, cos, sin []float64) {
	half := len(cos)
	rotaryDim := half * 2
	if half == 0 || headDim < rotaryDim || len(sin) < half {
		return
	}
	nHeads := len(heads) / headDim
	for h := 0; h < nHeads; h++ {
		base := h * headDim
		for j := 0; j < half; j++ {
			x0 := float64(heads[base+j])
			x1 := float64(heads[base+j+half])
			c := cos[j]
			s := sin[j]
			heads[base+j] = float32(x0*c - x1*s)
			heads[base+j+half] = float32(x1*c + x0*s)
		}
	}
}

func Qwen4MoeGroupStartPos(positions []MRoPEAxisPosition, groupIdx, compressRatio int) MRoPEAxisPosition {
	if compressRatio <= 0 {
		compressRatio = 1
	}
	idx := groupIdx * compressRatio
	if idx < 0 || idx >= len(positions) {
		return MRoPEAxisPosition{}
	}
	return positions[idx]
}
