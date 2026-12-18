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
	rows   int
	cols   int
	scales []float32
	data   []int8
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

func readF32(r io.Reader, n int) ([]float32, error) {
	out := make([]float32, n)
	return out, binary.Read(r, binary.LittleEndian, out)
}

func readMat(r io.Reader, rows, cols, blk int) (q8Mat, error) {
	sc, err := readF32(r, rows*(cols/blk))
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
	return q8Mat{rows: rows, cols: cols, scales: sc, data: d}, nil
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

func gemvNaive(dst []float32, mat q8Mat, x []float32) {
	bpr := mat.cols / blockSize
	for r := 0; r < mat.rows; r++ {
		var sum float32
		for j := 0; j < mat.cols; j++ {
			blk := j / blockSize
			sc := mat.scales[r*bpr+blk]
			sum += sc * float32(mat.data[r*mat.cols+j]) * x[j]
		}
		dst[r] = sum
	}
}

func forward(m *model, req evalReq) evalResp {
	tok := req.StartToken
	tokens := make([]int, req.Steps)
	var logits []float32
	invSqrt := float32(1.0 / math.Sqrt(float64(m.dim)))
	for step := 0; step < req.Steps; step++ {
		x := make([]float32, m.dim)
		tokenEmbed(x, tok, req.Seed, step)
		for l := 0; l < m.nLayers; l++ {
			ly := m.layers[l]
			xn := make([]float32, m.dim)
			q := make([]float32, m.dim)
			k := make([]float32, m.dim)
			v := make([]float32, m.dim)
			sv := make([]float32, m.dim)
			ao := make([]float32, m.dim)
			rmsNorm(xn, x, ly.norm1)
			gemvNaive(q, ly.wq, xn)
			gemvNaive(k, ly.wk, xn)
			gemvNaive(v, ly.wv, xn)
			var dot float32
			for i := 0; i < m.dim; i++ {
				dot += q[i] * k[i]
			}
			sig := float32(1.0 / (1.0 + math.Exp(float64(-dot*invSqrt))))
			for i := 0; i < m.dim; i++ {
				sv[i] = sig * v[i]
			}
			gemvNaive(ao, ly.wo, sv)
			for i := 0; i < m.dim; i++ {
				x[i] += ao[i]
			}
			rmsNorm(xn, x, ly.norm2)
			gate := make([]float32, m.hDim)
			up := make([]float32, m.hDim)
			fo := make([]float32, m.dim)
			gemvNaive(gate, ly.wgate, xn)
			gemvNaive(up, ly.wup, xn)
			for i := 0; i < m.hDim; i++ {
				g := gate[i]
				gate[i] = (g * float32(1.0/(1.0+math.Exp(float64(-g))))) * up[i]
			}
			gemvNaive(fo, ly.wdn, gate)
			for i := 0; i < m.dim; i++ {
				x[i] += fo[i]
			}
		}
		xn := make([]float32, m.dim)
		logits = make([]float32, m.vDim)
		rmsNorm(xn, x, m.normFinal)
		gemvNaive(logits, m.wlm, xn)
		best := 0
		for i := 1; i < len(logits); i++ {
			if logits[i] > logits[best] {
				best = i
			}
		}
		tok = best
		tokens[step] = tok
	}
	probes := make([]float32, len(req.ProbeIndices))
	for i, idx := range req.ProbeIndices {
		probes[i] = logits[idx]
	}
	return evalResp{TokenIDs: tokens, ProbeLogits: probes}
}

func main() {
	m, err := loadModel(os.Getenv("SPEEDRUN_WEIGHTS_PATH"))
	if err != nil {
		os.Exit(2)
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 64<<10), 4<<20)
	bw := bufio.NewWriter(os.Stdout)
	for sc.Scan() {
		var req evalReq
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			os.Exit(3)
		}
		b, _ := json.Marshal(forward(m, req))
		bw.Write(b)
		bw.WriteByte('\n')
		bw.Flush()
	}
}
