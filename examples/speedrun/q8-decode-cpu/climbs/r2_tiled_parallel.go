//go:build ignore

package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"runtime"
	"sync"
)

const blockSize = 32

type q8Mat struct {
	rows, cols, bpr int
	scales          []float32
	data            []int8
}
type layer struct {
	norm1, norm2    []float32
	wq, wk, wv, wo  q8Mat
	wgate, wup, wdn q8Mat
}
type model struct {
	dim, hDim, vDim, nLayers, blk int
	layers                        []layer
	normFinal                     []float32
	wlm                           q8Mat
}
type evalReq struct {
	Seed         uint64 `json:"seed"`
	StartToken   int    `json:"start_token"`
	Steps        int    `json:"steps"`
	ProbeIndices []int  `json:"probe_indices"`
}
type evalResp struct {
	TokenIDs    []int     `json:"token_ids"`
	ProbeLogits []float32 `json:"probe_logits"`
}
type workerPool struct {
	n    int
	jobs []chan func()
	wg   sync.WaitGroup
}

func newPool(n int) *workerPool {
	n = max(2, min(n, 8))
	p := &workerPool{n: n, jobs: make([]chan func(), n)}
	for i := 0; i < n; i++ {
		ch := make(chan func(), 1)
		p.jobs[i] = ch
		go func(c chan func()) {
			for fn := range c {
				fn()
				p.wg.Done()
			}
		}(ch)
	}
	return p
}

func (p *workerPool) parallelRows(rows int, fn func(rStart, rEnd int)) {
	if rows < 256 || p.n <= 1 {
		fn(0, rows)
		return
	}
	chunk := (rows + p.n - 1) / p.n
	p.wg.Add(p.n - 1)
	for i := 1; i < p.n; i++ {
		rs, re := i*chunk, min((i+1)*chunk, rows)
		if rs >= rows {
			p.wg.Done()
			continue
		}
		p.jobs[i] <- func() { fn(rs, re) }
	}
	fn(0, min(chunk, rows))
	p.wg.Wait()
}

func mustF32(r io.Reader, n int) []float32 {
	out := make([]float32, n)
	if err := binary.Read(r, binary.LittleEndian, out); err != nil {
		os.Exit(2)
	}
	return out
}

func mustMat(r io.Reader, rows, cols, blk int) q8Mat {
	bpr := cols / blk
	sc := mustF32(r, rows*bpr)
	raw := make([]byte, rows*cols)
	if _, err := io.ReadFull(r, raw); err != nil {
		os.Exit(2)
	}
	d := make([]int8, len(raw))
	for i, b := range raw {
		d[i] = int8(b)
	}
	return q8Mat{rows: rows, cols: cols, bpr: bpr, scales: sc, data: d}
}

func loadModel(path string) (*model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<20)
	var hdr [64]byte
	if _, err := io.ReadFull(br, hdr[:]); err != nil {
		return nil, err
	}
	u32 := func(off int) int { return int(binary.LittleEndian.Uint32(hdr[off : off+4])) }
	m := &model{dim: u32(12), hDim: u32(16), vDim: u32(20), nLayers: u32(24), blk: u32(28)}
	m.layers = make([]layer, m.nLayers)
	for l := 0; l < m.nLayers; l++ {
		m.layers[l] = layer{
			norm1: mustF32(br, m.dim),
			wq:    mustMat(br, m.dim, m.dim, m.blk), wk: mustMat(br, m.dim, m.dim, m.blk),
			wv: mustMat(br, m.dim, m.dim, m.blk), wo: mustMat(br, m.dim, m.dim, m.blk),
			norm2: mustF32(br, m.dim),
			wgate: mustMat(br, m.hDim, m.dim, m.blk), wup: mustMat(br, m.hDim, m.dim, m.blk),
			wdn: mustMat(br, m.dim, m.hDim, m.blk),
		}
	}
	m.normFinal, m.wlm = mustF32(br, m.dim), mustMat(br, m.vDim, m.dim, m.blk)
	return m, nil
}

func tokenEmbed(dst []float32, tok int, seed uint64, step int) {
	state := seed ^ (uint64(tok) * 0x9e3779b97f4a7c15) ^ (uint64(step+1) * 0xbf58476d1ce4e5b9)
	for i := range dst {
		state += 0x9e3779b97f4a7c15
		z := (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		h := z ^ (z >> 31)
		dst[i] = float32(int32(h>>40)-int32(1<<23)) / float32(1<<24)
	}
}

func rmsNorm(dst, x, w []float32) {
	var ss float32
	for i := range x {
		ss += x[i] * x[i]
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x)))+1e-5))
	for i := range x {
		dst[i] = x[i] * inv * w[i]
	}
}

func gemvTiledRange(dst []float32, mat q8Mat, x []float32, rStart, rEnd int) {
	cols, bpr, data, scales := mat.cols, mat.bpr, mat.data, mat.scales
	r := rStart
	for ; r+3 < rEnd; r += 4 {
		var rs0, rs1, rs2, rs3 float32
		o0, o1, o2, o3 := r*cols, (r+1)*cols, (r+2)*cols, (r+3)*cols
		s0, s1, s2, s3 := r*bpr, (r+1)*bpr, (r+2)*bpr, (r+3)*bpr
		for b := 0; b < bpr; b++ {
			xb := b * blockSize
			xs := x[xb : xb+blockSize]
			d0, d1 := data[o0+xb:o0+xb+blockSize], data[o1+xb:o1+xb+blockSize]
			d2, d3 := data[o2+xb:o2+xb+blockSize], data[o3+xb:o3+xb+blockSize]
			var a0, a1, a2, a3 float32
			for k := 0; k < blockSize; k += 4 {
				x0, x1, x2, x3 := xs[k], xs[k+1], xs[k+2], xs[k+3]
				a0 += float32(d0[k])*x0 + float32(d0[k+1])*x1 + float32(d0[k+2])*x2 + float32(d0[k+3])*x3
				a1 += float32(d1[k])*x0 + float32(d1[k+1])*x1 + float32(d1[k+2])*x2 + float32(d1[k+3])*x3
				a2 += float32(d2[k])*x0 + float32(d2[k+1])*x1 + float32(d2[k+2])*x2 + float32(d2[k+3])*x3
				a3 += float32(d3[k])*x0 + float32(d3[k+1])*x1 + float32(d3[k+2])*x2 + float32(d3[k+3])*x3
			}
			rs0, rs1 = rs0+scales[s0+b]*a0, rs1+scales[s1+b]*a1
			rs2, rs3 = rs2+scales[s2+b]*a2, rs3+scales[s3+b]*a3
		}
		dst[r], dst[r+1], dst[r+2], dst[r+3] = rs0, rs1, rs2, rs3
	}
	for ; r < rEnd; r++ {
		var rs float32
		ro, so := r*cols, r*bpr
		for b := 0; b < bpr; b++ {
			xb := b * blockSize
			xs, ds := x[xb:xb+blockSize], data[ro+xb:ro+xb+blockSize]
			var a float32
			for k := 0; k < blockSize; k += 4 {
				a += float32(ds[k])*xs[k] + float32(ds[k+1])*xs[k+1] + float32(ds[k+2])*xs[k+2] + float32(ds[k+3])*xs[k+3]
			}
			rs += scales[so+b] * a
		}
		dst[r] = rs
	}
}

func fusedSwiGLURange(dst []float32, wgMat, wuMat q8Mat, x []float32, rStart, rEnd int) {
	cols, bpr, gd, gs, ud, us := wgMat.cols, wgMat.bpr, wgMat.data, wgMat.scales, wuMat.data, wuMat.scales
	for r := rStart; r < rEnd; r++ {
		var gSum, uSum float32
		ro, so := r*cols, r*bpr
		for b := 0; b < bpr; b++ {
			xb := b * blockSize
			xs := x[xb : xb+blockSize]
			gds, uds := gd[ro+xb:ro+xb+blockSize], ud[ro+xb:ro+xb+blockSize]
			var ga, ua float32
			for k := 0; k < blockSize; k += 4 {
				x0, x1, x2, x3 := xs[k], xs[k+1], xs[k+2], xs[k+3]
				ga += float32(gds[k])*x0 + float32(gds[k+1])*x1 + float32(gds[k+2])*x2 + float32(gds[k+3])*x3
				ua += float32(uds[k])*x0 + float32(uds[k+1])*x1 + float32(uds[k+2])*x2 + float32(uds[k+3])*x3
			}
			gSum, uSum = gSum+gs[so+b]*ga, uSum+us[so+b]*ua
		}
		dst[r] = (gSum * float32(1.0/(1.0+math.Exp(float64(-gSum))))) * uSum
	}
}

func main() {
	m, err := loadModel(os.Getenv("SPEEDRUN_WEIGHTS_PATH"))
	if err != nil {
		os.Exit(2)
	}
	pool := newPool(runtime.GOMAXPROCS(0))
	dim, hDim := m.dim, m.hDim
	x, xn, q, k, v := make([]float32, dim), make([]float32, dim), make([]float32, dim), make([]float32, dim), make([]float32, dim)
	sv, ao, fo, h, logits := make([]float32, dim), make([]float32, dim), make([]float32, dim), make([]float32, hDim), make([]float32, m.vDim)
	invSqrt := float32(1.0 / math.Sqrt(float64(dim)))
	var tokens []int
	var probes []float32
	sc, bw := bufio.NewScanner(os.Stdin), bufio.NewWriter(os.Stdout)
	sc.Buffer(make([]byte, 64<<10), 4<<20)
	for sc.Scan() {
		var req evalReq
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			os.Exit(3)
		}
		tokens, probes = tokens[:0], probes[:0]
		tok := req.StartToken
		for step := 0; step < req.Steps; step++ {
			tokenEmbed(x, tok, req.Seed, step)
			for l := 0; l < m.nLayers; l++ {
				ly := m.layers[l]
				rmsNorm(xn, x, ly.norm1)
				pool.parallelRows(dim, func(rs, re int) { gemvTiledRange(q, ly.wq, xn, rs, re) })
				pool.parallelRows(dim, func(rs, re int) { gemvTiledRange(k, ly.wk, xn, rs, re) })
				pool.parallelRows(dim, func(rs, re int) { gemvTiledRange(v, ly.wv, xn, rs, re) })
				var dot float32
				for i := 0; i < dim; i++ {
					dot += q[i] * k[i]
				}
				sig := float32(1.0 / (1.0 + math.Exp(float64(-dot*invSqrt))))
				for i := 0; i < dim; i++ {
					sv[i] = sig * v[i]
				}
				pool.parallelRows(dim, func(rs, re int) { gemvTiledRange(ao, ly.wo, sv, rs, re) })
				for i := 0; i < dim; i++ {
					x[i] += ao[i]
				}
				rmsNorm(xn, x, ly.norm2)
				pool.parallelRows(hDim, func(rs, re int) { fusedSwiGLURange(h, ly.wgate, ly.wup, xn, rs, re) })
				pool.parallelRows(dim, func(rs, re int) { gemvTiledRange(fo, ly.wdn, h, rs, re) })
				for i := 0; i < dim; i++ {
					x[i] += fo[i]
				}
			}
			rmsNorm(xn, x, m.normFinal)
			pool.parallelRows(m.vDim, func(rs, re int) { gemvTiledRange(logits, m.wlm, xn, rs, re) })
			best, bestVal := 0, logits[0]
			for i := 1; i < len(logits); i++ {
				if logits[i] > bestVal {
					bestVal, best = logits[i], i
				}
			}
			tok = best
			tokens = append(tokens, tok)
		}
		for _, idx := range req.ProbeIndices {
			probes = append(probes, logits[idx])
		}
		b, _ := json.Marshal(evalResp{TokenIDs: tokens, ProbeLogits: probes})
		bw.Write(b)
		bw.WriteByte('\n')
		bw.Flush()
	}
}
