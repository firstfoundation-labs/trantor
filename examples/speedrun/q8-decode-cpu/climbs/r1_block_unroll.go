//go:build ignore

package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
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

type workspace struct {
	x, xn, q, k, v, sv, ao, fo []float32
	gate, up                   []float32
	logits                     []float32
	tokens                     []int
	probes                     []float32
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

func readF32(r io.Reader, n int) ([]float32, error) {
	out := make([]float32, n)
	return out, binary.Read(r, binary.LittleEndian, out)
}

func readMat(r io.Reader, rows, cols, blk int) (q8Mat, error) {
	bpr := cols / blk
	sc, err := readF32(r, rows*bpr)
	if err != nil {
		return q8Mat{}, err
	}
	raw := make([]byte, rows*cols)
	if _, err := io.ReadFull(r, raw); err != nil {
		return q8Mat{}, err
	}
	d := make([]int8, len(raw))
	for i, b := range raw {
		d[i] = int8(b)
	}
	return q8Mat{rows: rows, cols: cols, bpr: bpr, scales: sc, data: d}, nil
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
	m := &model{
		dim:     int(binary.LittleEndian.Uint32(hdr[12:16])),
		hDim:    int(binary.LittleEndian.Uint32(hdr[16:20])),
		vDim:    int(binary.LittleEndian.Uint32(hdr[20:24])),
		nLayers: int(binary.LittleEndian.Uint32(hdr[24:28])),
		blk:     int(binary.LittleEndian.Uint32(hdr[28:32])),
	}
	m.layers = make([]layer, m.nLayers)
	for l := 0; l < m.nLayers; l++ {
		var ly layer
		if ly.norm1, err = readF32(br, m.dim); err != nil {
			return nil, err
		}
		if ly.wq, err = readMat(br, m.dim, m.dim, m.blk); err != nil {
			return nil, err
		}
		if ly.wk, err = readMat(br, m.dim, m.dim, m.blk); err != nil {
			return nil, err
		}
		if ly.wv, err = readMat(br, m.dim, m.dim, m.blk); err != nil {
			return nil, err
		}
		if ly.wo, err = readMat(br, m.dim, m.dim, m.blk); err != nil {
			return nil, err
		}
		if ly.norm2, err = readF32(br, m.dim); err != nil {
			return nil, err
		}
		if ly.wgate, err = readMat(br, m.hDim, m.dim, m.blk); err != nil {
			return nil, err
		}
		if ly.wup, err = readMat(br, m.hDim, m.dim, m.blk); err != nil {
			return nil, err
		}
		if ly.wdn, err = readMat(br, m.dim, m.hDim, m.blk); err != nil {
			return nil, err
		}
		m.layers[l] = ly
	}
	if m.normFinal, err = readF32(br, m.dim); err != nil {
		return nil, err
	}
	if m.wlm, err = readMat(br, m.vDim, m.dim, m.blk); err != nil {
		return nil, err
	}
	return m, nil
}

func newWorkspace(m *model) *workspace {
	return &workspace{
		x:      make([]float32, m.dim),
		xn:     make([]float32, m.dim),
		q:      make([]float32, m.dim),
		k:      make([]float32, m.dim),
		v:      make([]float32, m.dim),
		sv:     make([]float32, m.dim),
		ao:     make([]float32, m.dim),
		fo:     make([]float32, m.dim),
		gate:   make([]float32, m.hDim),
		up:     make([]float32, m.hDim),
		logits: make([]float32, m.vDim),
		tokens: make([]int, 0, 32),
		probes: make([]float32, 0, 32),
	}
}

func tokenEmbed(dst []float32, tok int, seed uint64, step int) {
	state := seed ^ (uint64(tok) * 0x9e3779b97f4a7c15) ^ (uint64(step+1) * 0xbf58476d1ce4e5b9)
	for i := range dst {
		z := state + 0x9e3779b97f4a7c15
		state = z
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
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

func gemvBlockUnroll(dst []float32, mat q8Mat, x []float32) {
	cols := mat.cols
	bpr := mat.bpr
	data := mat.data
	scales := mat.scales
	for r := 0; r < mat.rows; r++ {
		var rowSum float32
		rOff := r * cols
		sOff := r * bpr
		for b := 0; b < bpr; b++ {
			base := rOff + b*blockSize
			xb := b * blockSize
			ds := data[base : base+blockSize]
			xs := x[xb : xb+blockSize]
			var s0, s1, s2, s3 float32
			for k := 0; k < blockSize; k += 4 {
				s0 += float32(ds[k]) * xs[k]
				s1 += float32(ds[k+1]) * xs[k+1]
				s2 += float32(ds[k+2]) * xs[k+2]
				s3 += float32(ds[k+3]) * xs[k+3]
			}
			rowSum += scales[sOff+b] * ((s0 + s1) + (s2 + s3))
		}
		dst[r] = rowSum
	}
}

func forward(m *model, ws *workspace, req evalReq) evalResp {
	if cap(ws.tokens) < req.Steps {
		ws.tokens = make([]int, req.Steps)
	} else {
		ws.tokens = ws.tokens[:req.Steps]
	}
	if cap(ws.probes) < len(req.ProbeIndices) {
		ws.probes = make([]float32, len(req.ProbeIndices))
	} else {
		ws.probes = ws.probes[:len(req.ProbeIndices)]
	}
	dim := m.dim
	hDim := m.hDim
	invSqrt := float32(1.0 / math.Sqrt(float64(dim)))
	tok := req.StartToken
	for step := 0; step < req.Steps; step++ {
		tokenEmbed(ws.x, tok, req.Seed, step)
		for l := 0; l < m.nLayers; l++ {
			ly := m.layers[l]
			rmsNorm(ws.xn, ws.x, ly.norm1)
			gemvBlockUnroll(ws.q, ly.wq, ws.xn)
			gemvBlockUnroll(ws.k, ly.wk, ws.xn)
			gemvBlockUnroll(ws.v, ly.wv, ws.xn)
			var dot float32
			for i := 0; i < dim; i++ {
				dot += ws.q[i] * ws.k[i]
			}
			sig := float32(1.0 / (1.0 + math.Exp(float64(-dot*invSqrt))))
			for i := 0; i < dim; i++ {
				ws.sv[i] = sig * ws.v[i]
			}
			gemvBlockUnroll(ws.ao, ly.wo, ws.sv)
			for i := 0; i < dim; i++ {
				ws.x[i] += ws.ao[i]
			}
			rmsNorm(ws.xn, ws.x, ly.norm2)
			gemvBlockUnroll(ws.gate, ly.wgate, ws.xn)
			gemvBlockUnroll(ws.up, ly.wup, ws.xn)
			for i := 0; i < hDim; i++ {
				g := ws.gate[i]
				ws.gate[i] = (g * float32(1.0/(1.0+math.Exp(float64(-g))))) * ws.up[i]
			}
			gemvBlockUnroll(ws.fo, ly.wdn, ws.gate)
			for i := 0; i < dim; i++ {
				ws.x[i] += ws.fo[i]
			}
		}
		rmsNorm(ws.xn, ws.x, m.normFinal)
		gemvBlockUnroll(ws.logits, m.wlm, ws.xn)
		best := 0
		bestVal := ws.logits[0]
		for i := 1; i < len(ws.logits); i++ {
			if ws.logits[i] > bestVal {
				bestVal = ws.logits[i]
				best = i
			}
		}
		tok = best
		ws.tokens[step] = tok
	}
	for i, idx := range req.ProbeIndices {
		ws.probes[i] = ws.logits[idx]
	}
	return evalResp{TokenIDs: ws.tokens, ProbeLogits: ws.probes}
}

func main() {
	m, err := loadModel(os.Getenv("SPEEDRUN_WEIGHTS_PATH"))
	if err != nil {
		os.Exit(2)
	}
	ws := newWorkspace(m)
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 64<<10), 4<<20)
	bw := bufio.NewWriter(os.Stdout)
	for sc.Scan() {
		var req evalReq
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			os.Exit(3)
		}
		b, _ := json.Marshal(forward(m, ws, req))
		bw.Write(b)
		bw.WriteByte('\n')
		bw.Flush()
	}
}
