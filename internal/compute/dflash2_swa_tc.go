package compute

import (
	"fmt"
	"math"
)

type Inkling2DFlashSWATCDevice interface {
	Ink2DFAttendSWATC(q, kb, vb, kc, vc, out, posDev Ink2Ref, rows, heads, kvHeads, dim, window, cap int) error
}

func validateDFlash2SWATCGeometry(rows, heads, kvHeads, dim, window, cap int) error {
	if rows < 1 || rows > 8 || heads < 1 || kvHeads < 1 || heads%kvHeads != 0 {
		return fmt.Errorf("compute: dflash2 swa tc invalid shape rows=%d heads=%d kvHeads=%d", rows, heads, kvHeads)
	}
	if dim < 4 || dim > 128 || dim%4 != 0 || window < 0 || cap < 1 {
		return fmt.Errorf("compute: dflash2 swa tc invalid dim=%d window=%d cap=%d", dim, window, cap)
	}
	return nil
}

func dflash2AttendContextLo(pos, row, window, cap int) int {
	ringLo := 0
	if pos > cap {
		ringLo = pos - cap
	}
	if window == 0 {
		return ringLo
	}
	preceding := 0
	if window-1 > row {
		preceding = window - 1 - row
	}
	windowLo := pos - preceding
	if windowLo > ringLo {
		return windowLo
	}
	return ringLo
}

func DFlash2SWASplitMergeHost(q, kb, vb, kc, vc []float32, rows, heads, kvHeads, dim, pos, window, cap int) ([]float32, error) {
	if err := validateDFlash2SWATCGeometry(rows, heads, kvHeads, dim, window, cap); err != nil {
		return nil, err
	}
	if pos < 0 {
		return nil, fmt.Errorf("compute: dflash2 swa tc negative position %d", pos)
	}
	kvDim := kvHeads * dim
	if len(q) < rows*heads*dim || len(kb) < rows*kvDim || len(vb) < rows*kvDim || len(kc) < cap*kvDim || len(vc) < cap*kvDim {
		return nil, fmt.Errorf("compute: dflash2 swa tc buffer too short")
	}

	out := make([]float32, rows*heads*dim)
	grp := heads / kvHeads
	scale := 1.0 / math.Sqrt(float64(dim))

	for kvh := 0; kvh < kvHeads; kvh++ {
		for row := 0; row < rows; row++ {
			lo := dflash2AttendContextLo(pos, row, window, cap)
			nCtx := pos - lo
			nKeys := nCtx + rows
			for lh := 0; lh < grp; lh++ {
				h := kvh*grp + lh
				qOff := (row*heads + h) * dim
				kBase := kvh * dim

				var warpMax [4]float64
				var warpSum [4]float64
				var warpOut [4][]float64
				for w := 0; w < 4; w++ {
					warpMax[w] = math.Inf(-1)
					warpOut[w] = make([]float64, dim)
				}

				for keyBase := 0; keyBase < nKeys; keyBase += 16 {
					w := (keyBase / 16) % 4
					tileEnd := min(nKeys, keyBase+16)
					tileScores := make([]float64, tileEnd-keyBase)
					tMax := math.Inf(-1)
					for k := keyBase; k < tileEnd; k++ {
						var kSlice []float32
						if k < nCtx {
							slot := ((lo + k) % cap) * kvDim
							kSlice = kc[slot+kBase : slot+kBase+dim]
						} else {
							bOff := (k - nCtx) * kvDim
							kSlice = kb[bOff+kBase : bOff+kBase+dim]
						}
						var dot float64
						for d := 0; d < dim; d++ {
							dot += float64(q[qOff+d]) * float64(kSlice[d])
						}
						sc := dot * scale
						tileScores[k-keyBase] = sc
						if sc > tMax {
							tMax = sc
						}
					}

					newMax := math.Max(warpMax[w], tMax)
					alpha := 0.0
					if !math.IsInf(warpMax[w], -1) && !math.IsInf(newMax, -1) {
						alpha = math.Exp(warpMax[w] - newMax)
					}
					if alpha != 1.0 {
						for d := 0; d < dim; d++ {
							warpOut[w][d] *= alpha
						}
					}
					var lTile float64
					for idx, k := range makeRange(keyBase, tileEnd) {
						e := math.Exp(tileScores[idx] - newMax)
						lTile += e
						var vSlice []float32
						if k < nCtx {
							slot := ((lo + k) % cap) * kvDim
							vSlice = vc[slot+kBase : slot+kBase+dim]
						} else {
							bOff := (k - nCtx) * kvDim
							vSlice = vb[bOff+kBase : bOff+kBase+dim]
						}
						for d := 0; d < dim; d++ {
							warpOut[w][d] += e * float64(vSlice[d])
						}
					}
					warpSum[w] = warpSum[w]*alpha + lTile
					warpMax[w] = newMax
				}

				gMax := warpMax[0]
				for w := 1; w < 4; w++ {
					if warpMax[w] > gMax {
						gMax = warpMax[w]
					}
				}
				var gSum float64
				var alphaW [4]float64
				for w := 0; w < 4; w++ {
					if !math.IsInf(warpMax[w], -1) && !math.IsInf(gMax, -1) {
						alphaW[w] = math.Exp(warpMax[w] - gMax)
					}
					gSum += warpSum[w] * alphaW[w]
				}
				invSum := 0.0
				if gSum > 0 {
					invSum = 1.0 / gSum
				}
				outOff := (row*heads + h) * dim
				for d := 0; d < dim; d++ {
					var acc float64
					for w := 0; w < 4; w++ {
						acc += alphaW[w] * warpOut[w][d]
					}
					out[outOff+d] = float32(acc * invSum)
				}
			}
		}
	}
	return out, nil
}

func makeRange(start, end int) []int {
	s := make([]int, end-start)
	for i := range s {
		s[i] = start + i
	}
	return s
}
