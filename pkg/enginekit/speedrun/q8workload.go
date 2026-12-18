package speedrun

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"go/parser"
	"go/token"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type Q8Matrix struct {
	Rows   int
	Cols   int
	Scales []float32
	Data   []int8
}

type Q8Layer struct {
	Norm1 []float32
	Wq    Q8Matrix
	Wk    Q8Matrix
	Wv    Q8Matrix
	Wo    Q8Matrix
	Norm2 []float32
	Wgate Q8Matrix
	Wup   Q8Matrix
	Wdown Q8Matrix
}

type Q8Model struct {
	Seed       uint64
	Dim        int
	HiddenDim  int
	VocabDim   int
	Layers     int
	BlockSize  int
	LayersData []Q8Layer
	NormFinal  []float32
	Wlm        Q8Matrix
}

type splitMix64 struct {
	state uint64
}

func (s *splitMix64) next() uint64 {
	s.state += 0x9e3779b97f4a7c15
	z := s.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func makeQ8Matrix(rng *splitMix64, rows, cols, blockSize int) Q8Matrix {
	blocksPerRow := cols / blockSize
	scales := make([]float32, rows*blocksPerRow)
	data := make([]int8, rows*cols)
	invSqrtCols := float32(1.0 / math.Sqrt(float64(cols)))
	for r := 0; r < rows; r++ {
		for b := 0; b < blocksPerRow; b++ {
			h := rng.next()
			mag := 0.6 + float32(h&0xff)/255.0*0.8
			scales[r*blocksPerRow+b] = (mag * invSqrtCols) / 64.0
		}
	}
	for i := range data {
		h := rng.next()
		v := int(h%127) - 63
		data[i] = int8(v)
	}
	return Q8Matrix{
		Rows:   rows,
		Cols:   cols,
		Scales: scales,
		Data:   data,
	}
}

func makeNormVector(rng *splitMix64, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		h := rng.next()
		out[i] = 0.85 + float32(h&0xff)/255.0*0.30
	}
	return out
}

func GenerateDeterministicModel(seed uint64) *Q8Model {
	if seed == 0 {
		seed = Q8WeightSeed
	}
	rng := &splitMix64{state: seed}
	layers := make([]Q8Layer, Q8Layers)
	for l := 0; l < Q8Layers; l++ {
		layers[l] = Q8Layer{
			Norm1: makeNormVector(rng, Q8Dim),
			Wq:    makeQ8Matrix(rng, Q8Dim, Q8Dim, Q8BlockSize),
			Wk:    makeQ8Matrix(rng, Q8Dim, Q8Dim, Q8BlockSize),
			Wv:    makeQ8Matrix(rng, Q8Dim, Q8Dim, Q8BlockSize),
			Wo:    makeQ8Matrix(rng, Q8Dim, Q8Dim, Q8BlockSize),
			Norm2: makeNormVector(rng, Q8Dim),
			Wgate: makeQ8Matrix(rng, Q8HiddenDim, Q8Dim, Q8BlockSize),
			Wup:   makeQ8Matrix(rng, Q8HiddenDim, Q8Dim, Q8BlockSize),
			Wdown: makeQ8Matrix(rng, Q8Dim, Q8HiddenDim, Q8BlockSize),
		}
	}
	return &Q8Model{
		Seed:       seed,
		Dim:        Q8Dim,
		HiddenDim:  Q8HiddenDim,
		VocabDim:   Q8VocabDim,
		Layers:     Q8Layers,
		BlockSize:  Q8BlockSize,
		LayersData: layers,
		NormFinal:  makeNormVector(rng, Q8Dim),
		Wlm:        makeQ8Matrix(rng, Q8VocabDim, Q8Dim, Q8BlockSize),
	}
}

func writeFloat32Slice(w io.Writer, vals []float32) error {
	return binary.Write(w, binary.LittleEndian, vals)
}

func writeQ8Matrix(w io.Writer, m Q8Matrix) error {
	if err := writeFloat32Slice(w, m.Scales); err != nil {
		return err
	}
	buf := make([]byte, len(m.Data))
	for i, v := range m.Data {
		buf[i] = byte(v)
	}
	_, err := w.Write(buf)
	return err
}

func WriteWeightsFile(path string, m *Q8Model) (string, int64, error) {
	if m == nil {
		return "", 0, errors.New("speedrun: nil model")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", 0, err
	}
	f, err := os.Create(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()

	h := sha256.New()
	bw := bufio.NewWriterSize(io.MultiWriter(f, h), 1<<20)

	var hdr [Q8HeaderBytes]byte
	copy(hdr[0:8], Q8Magic)
	binary.LittleEndian.PutUint32(hdr[8:12], Q8FormatVersion)
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(m.Dim))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(m.HiddenDim))
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(m.VocabDim))
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(m.Layers))
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(m.BlockSize))
	binary.LittleEndian.PutUint64(hdr[32:40], m.Seed)
	if _, err := bw.Write(hdr[:]); err != nil {
		return "", 0, err
	}

	for l := 0; l < m.Layers; l++ {
		ly := m.LayersData[l]
		if err := writeFloat32Slice(bw, ly.Norm1); err != nil {
			return "", 0, err
		}
		for _, mat := range []Q8Matrix{ly.Wq, ly.Wk, ly.Wv, ly.Wo} {
			if err := writeQ8Matrix(bw, mat); err != nil {
				return "", 0, err
			}
		}
		if err := writeFloat32Slice(bw, ly.Norm2); err != nil {
			return "", 0, err
		}
		for _, mat := range []Q8Matrix{ly.Wgate, ly.Wup, ly.Wdown} {
			if err := writeQ8Matrix(bw, mat); err != nil {
				return "", 0, err
			}
		}
	}
	if err := writeFloat32Slice(bw, m.NormFinal); err != nil {
		return "", 0, err
	}
	if err := writeQ8Matrix(bw, m.Wlm); err != nil {
		return "", 0, err
	}
	if err := bw.Flush(); err != nil {
		return "", 0, err
	}
	info, err := f.Stat()
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), info.Size(), nil
}

func readFloat32Slice(r io.Reader, n int) ([]float32, error) {
	out := make([]float32, n)
	if err := binary.Read(r, binary.LittleEndian, out); err != nil {
		return nil, err
	}
	return out, nil
}

func readQ8Matrix(r io.Reader, rows, cols, blockSize int) (Q8Matrix, error) {
	if cols%blockSize != 0 {
		return Q8Matrix{}, fmt.Errorf("speedrun: cols %d not divisible by blockSize %d", cols, blockSize)
	}
	scales, err := readFloat32Slice(r, rows*(cols/blockSize))
	if err != nil {
		return Q8Matrix{}, err
	}
	raw := make([]byte, rows*cols)
	if _, err := io.ReadFull(r, raw); err != nil {
		return Q8Matrix{}, err
	}
	data := make([]int8, len(raw))
	for i, b := range raw {
		data[i] = int8(b)
	}
	return Q8Matrix{
		Rows:   rows,
		Cols:   cols,
		Scales: scales,
		Data:   data,
	}, nil
}

func ReadWeightsFile(path string) (*Q8Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<20)

	var hdr [Q8HeaderBytes]byte
	if _, err := io.ReadFull(br, hdr[:]); err != nil {
		return nil, err
	}
	if string(hdr[0:8]) != Q8Magic {
		return nil, fmt.Errorf("speedrun: bad magic %q", string(hdr[0:8]))
	}
	ver := binary.LittleEndian.Uint32(hdr[8:12])
	if ver != Q8FormatVersion {
		return nil, fmt.Errorf("speedrun: unsupported format version %d", ver)
	}
	m := &Q8Model{
		Dim:       int(binary.LittleEndian.Uint32(hdr[12:16])),
		HiddenDim: int(binary.LittleEndian.Uint32(hdr[16:20])),
		VocabDim:  int(binary.LittleEndian.Uint32(hdr[20:24])),
		Layers:    int(binary.LittleEndian.Uint32(hdr[24:28])),
		BlockSize: int(binary.LittleEndian.Uint32(hdr[28:32])),
		Seed:      binary.LittleEndian.Uint64(hdr[32:40]),
	}
	m.LayersData = make([]Q8Layer, m.Layers)
	for l := 0; l < m.Layers; l++ {
		var ly Q8Layer
		if ly.Norm1, err = readFloat32Slice(br, m.Dim); err != nil {
			return nil, err
		}
		if ly.Wq, err = readQ8Matrix(br, m.Dim, m.Dim, m.BlockSize); err != nil {
			return nil, err
		}
		if ly.Wk, err = readQ8Matrix(br, m.Dim, m.Dim, m.BlockSize); err != nil {
			return nil, err
		}
		if ly.Wv, err = readQ8Matrix(br, m.Dim, m.Dim, m.BlockSize); err != nil {
			return nil, err
		}
		if ly.Wo, err = readQ8Matrix(br, m.Dim, m.Dim, m.BlockSize); err != nil {
			return nil, err
		}
		if ly.Norm2, err = readFloat32Slice(br, m.Dim); err != nil {
			return nil, err
		}
		if ly.Wgate, err = readQ8Matrix(br, m.HiddenDim, m.Dim, m.BlockSize); err != nil {
			return nil, err
		}
		if ly.Wup, err = readQ8Matrix(br, m.HiddenDim, m.Dim, m.BlockSize); err != nil {
			return nil, err
		}
		if ly.Wdown, err = readQ8Matrix(br, m.Dim, m.HiddenDim, m.BlockSize); err != nil {
			return nil, err
		}
		m.LayersData[l] = ly
	}
	if m.NormFinal, err = readFloat32Slice(br, m.Dim); err != nil {
		return nil, err
	}
	if m.Wlm, err = readQ8Matrix(br, m.VocabDim, m.Dim, m.BlockSize); err != nil {
		return nil, err
	}
	return m, nil
}

func TokenEmbed(dst []float32, tok int, seed uint64, step int) {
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

func refRMSNorm(dst, x, w []float32) {
	var ss float32
	for i := range x {
		ss += x[i] * x[i]
	}
	ss /= float32(len(x))
	inv := float32(1.0 / math.Sqrt(float64(ss)+1e-5))
	for i := range x {
		dst[i] = x[i] * inv * w[i]
	}
}

func refQ8GEMV(dst []float32, mat Q8Matrix, x []float32, blockSize int) {
	blocksPerRow := mat.Cols / blockSize
	for r := 0; r < mat.Rows; r++ {
		var rowSum float32
		rowOff := r * mat.Cols
		scaleOff := r * blocksPerRow
		for b := 0; b < blocksPerRow; b++ {
			var blockSum float32
			base := rowOff + b*blockSize
			xBase := b * blockSize
			for k := 0; k < blockSize; k++ {
				blockSum += float32(mat.Data[base+k]) * x[xBase+k]
			}
			rowSum += mat.Scales[scaleOff+b] * blockSum
		}
		dst[r] = rowSum
	}
}

func refArgmax(logits []float32) int {
	bestIdx := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestIdx = i
		}
	}
	return bestIdx
}

func ReferenceForward(m *Q8Model, req EvalRequest) EvalResponse {
	steps := req.Steps
	if steps <= 0 {
		steps = Q8DecodeSteps
	}
	dim := m.Dim
	hDim := m.HiddenDim
	x := make([]float32, dim)
	xn := make([]float32, dim)
	q := make([]float32, dim)
	k := make([]float32, dim)
	v := make([]float32, dim)
	scaledV := make([]float32, dim)
	attnOut := make([]float32, dim)
	gate := make([]float32, hDim)
	up := make([]float32, hDim)
	ffnOut := make([]float32, dim)
	logits := make([]float32, m.VocabDim)
	invSqrtDim := float32(1.0 / math.Sqrt(float64(dim)))

	tok := req.StartToken
	tokens := make([]int, steps)
	for step := 0; step < steps; step++ {
		TokenEmbed(x, tok, req.Seed, step)
		for l := 0; l < m.Layers; l++ {
			ly := m.LayersData[l]
			refRMSNorm(xn, x, ly.Norm1)
			refQ8GEMV(q, ly.Wq, xn, m.BlockSize)
			refQ8GEMV(k, ly.Wk, xn, m.BlockSize)
			refQ8GEMV(v, ly.Wv, xn, m.BlockSize)
			var dot float32
			for i := 0; i < dim; i++ {
				dot += q[i] * k[i]
			}
			score := dot * invSqrtDim
			sig := float32(1.0 / (1.0 + math.Exp(float64(-score))))
			for i := 0; i < dim; i++ {
				scaledV[i] = sig * v[i]
			}
			refQ8GEMV(attnOut, ly.Wo, scaledV, m.BlockSize)
			for i := 0; i < dim; i++ {
				x[i] += attnOut[i]
			}

			refRMSNorm(xn, x, ly.Norm2)
			refQ8GEMV(gate, ly.Wgate, xn, m.BlockSize)
			refQ8GEMV(up, ly.Wup, xn, m.BlockSize)
			for i := 0; i < hDim; i++ {
				g := gate[i]
				s := float32(1.0 / (1.0 + math.Exp(float64(-g))))
				gate[i] = (g * s) * up[i]
			}
			refQ8GEMV(ffnOut, ly.Wdown, gate, m.BlockSize)
			for i := 0; i < dim; i++ {
				x[i] += ffnOut[i]
			}
		}
		refRMSNorm(xn, x, m.NormFinal)
		refQ8GEMV(logits, m.Wlm, xn, m.BlockSize)
		tok = refArgmax(logits)
		tokens[step] = tok
	}

	probes := make([]float32, len(req.ProbeIndices))
	for i, idx := range req.ProbeIndices {
		if idx >= 0 && idx < len(logits) {
			probes[i] = logits[idx]
		}
	}
	return EvalResponse{
		TokenIDs:    tokens,
		ProbeLogits: probes,
	}
}

func JudgeDigest(weightsSHA string) string {
	raw := fmt.Sprintf("%s|dim=%d|hid=%d|voc=%d|layers=%d|blk=%d|steps=%d|w=%s",
		TrackCPUQ8Decode, Q8Dim, Q8HiddenDim, Q8VocabDim, Q8Layers, Q8BlockSize, Q8DecodeSteps, weightsSHA)
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])
}

var forbiddenImports = map[string]bool{
	"net":      true,
	"net/http": true,
	"os/exec":  true,
	"plugin":   true,
	"syscall":  true,
	"unsafe":   true,
}

func PrepareBuildableSource(src []byte) []byte {
	lines := strings.Split(string(src), "\n")
	out := make([]string, 0, len(lines))
	header := true
	for _, ln := range lines {
		trim := strings.TrimSpace(ln)
		if header && (strings.HasPrefix(trim, "//go:build ignore") || strings.HasPrefix(trim, "// +build ignore")) {
			continue
		}
		if header && trim != "" {
			header = false
		}
		out = append(out, ln)
	}
	return []byte(strings.Join(out, "\n"))
}

func CountSourceLines(src []byte) int {
	if len(src) == 0 {
		return 0
	}
	n := bytes.Count(src, []byte{'\n'})
	if src[len(src)-1] != '\n' {
		n++
	}
	return n
}

func ValidateCandidateSource(src []byte) (int, error) {
	if len(src) > MaxSourceBytes {
		return CountSourceLines(src), fmt.Errorf("source size %d bytes exceeds limit %d", len(src), MaxSourceBytes)
	}
	lineCount := CountSourceLines(src)
	if lineCount > MaxSourceLines {
		return lineCount, fmt.Errorf("source has %d lines, exceeds limit %d", lineCount, MaxSourceLines)
	}
	buildable := PrepareBuildableSource(src)
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "candidate.go", buildable, parser.ImportsOnly)
	if err != nil {
		return lineCount, fmt.Errorf("parse candidate source: %w", err)
	}
	if f.Name == nil || f.Name.Name != "main" {
		return lineCount, fmt.Errorf("candidate package must be main, got %q", f.Name.Name)
	}
	for _, imp := range f.Imports {
		pkg, err := strconv.Unquote(imp.Path.Value)
		if err != nil {
			return lineCount, fmt.Errorf("invalid import path %s", imp.Path.Value)
		}
		if strings.Contains(pkg, ".") {
			return lineCount, fmt.Errorf("external import %q forbidden (stdlib only)", pkg)
		}
		if forbiddenImports[pkg] || strings.HasPrefix(pkg, "net/") || strings.HasPrefix(pkg, "os/exec") {
			return lineCount, fmt.Errorf("forbidden import %q", pkg)
		}
	}
	return lineCount, nil
}
