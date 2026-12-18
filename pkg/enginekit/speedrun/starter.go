package speedrun

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const starterCandidateGo = `//go:build ignore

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
	norm1, norm2     []float32
	wq, wk, wv, wo   q8Mat
	wgate, wup, wdn  q8Mat
}

type model struct {
	dim, hDim, vDim, nLayers, blk int
	layers                        []layer
	normFinal                     []float32
	wlm                           q8Mat
}

type evalReq struct {
	Seed         uint64 ` + "`json:\"seed\"`" + `
	StartToken   int    ` + "`json:\"start_token\"`" + `
	Steps        int    ` + "`json:\"steps\"`" + `
	ProbeIndices []int  ` + "`json:\"probe_indices\"`" + `
}

type evalResp struct {
	TokenIDs    []int     ` + "`json:\"token_ids\"`" + `
	ProbeLogits []float32 ` + "`json:\"probe_logits\"`" + `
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
`

const starterBadParityGo = `//go:build ignore

package main

import (
	"bufio"
	"encoding/json"
	"os"
)

type evalReq struct {
	Seed         uint64 ` + "`json:\"seed\"`" + `
	StartToken   int    ` + "`json:\"start_token\"`" + `
	Steps        int    ` + "`json:\"steps\"`" + `
	ProbeIndices []int  ` + "`json:\"probe_indices\"`" + `
}

type evalResp struct {
	TokenIDs    []int     ` + "`json:\"token_ids\"`" + `
	ProbeLogits []float32 ` + "`json:\"probe_logits\"`" + `
}

func main() {
	sc := bufio.NewScanner(os.Stdin)
	bw := bufio.NewWriter(os.Stdout)
	for sc.Scan() {
		var req evalReq
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			os.Exit(3)
		}
		resp := evalResp{
			TokenIDs:    make([]int, req.Steps),
			ProbeLogits: make([]float32, len(req.ProbeIndices)),
		}
		b, _ := json.Marshal(resp)
		bw.Write(b)
		bw.WriteByte('\n')
		bw.Flush()
	}
}
`

const starterCandidateCU = `extern "C" __global__ void k_q8_0_gemv(
    const signed char *W, const float *Wscale,
    const signed char *qX, const float *xScale,
    float *Y, int out, int in, int P, int block) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int warps = blockDim.x >> 5;
  int row = blockIdx.x * warps + warp;
  int p = blockIdx.y;
  if (row >= out || p >= P) return;
  int nblk = in / block;
  const signed char *w_row = W + (size_t)row * in;
  const float *ws_row = Wscale + (size_t)row * nblk;
  const signed char *x_row = qX + (size_t)p * in;
  const float *xs_row = xScale + (size_t)p * nblk;
  float acc = 0.0f;
  for (int b = 0; b < nblk; ++b) {
    float s = ws_row[b] * xs_row[b];
    int sum = 0;
    for (int k = lane; k < block; k += 32) {
      sum += (int)w_row[b * block + k] * (int)x_row[b * block + k];
    }
    for (int off = 16; off > 0; off >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) acc += s * (float)sum;
  }
  if (lane == 0) Y[(size_t)p * out + row] = acc;
}
`

const starterBadParityCU = `extern "C" __global__ void k_q8_0_gemv(
    const signed char *W, const float *Wscale,
    const signed char *qX, const float *xScale,
    float *Y, int out, int in, int P, int block) {
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int p = blockIdx.y;
  if (row >= out || p >= P || (threadIdx.x & 31) != 0) return;
  Y[(size_t)p * out + row] = 42.0f;
}
`

func InitStarter(dir, track string) ([]string, error) {
	if track == "" {
		track = TrackCPUQ8Decode
	}
	if track != TrackCPUQ8Decode && track != TrackCUDAPTX {
		return nil, fmt.Errorf("speedrun: unknown track %q (use %s or %s)", track, TrackCPUQ8Decode, TrackCUDAPTX)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	cfg := map[string]any{
		"schema":           "trantor.speedrun.starter/v1",
		"track":            track,
		"target_x":         DefaultTargetX,
		"budget_s":         int(DefaultBudget.Seconds()),
		"max_source_lines": MaxSourceLines,
		"max_source_bytes": MaxSourceBytes,
	}
	cfgBytes, _ := json.MarshalIndent(cfg, "", "  ")

	var files map[string][]byte
	if track == TrackCPUQ8Decode {
		files = map[string][]byte{
			"speedrun.json": append(cfgBytes, '\n'),
			"candidate.go":  []byte(starterCandidateGo),
			"bad_parity.go": []byte(starterBadParityGo),
			"README.md":     []byte("# Trantor Speedrun Starter (q8-decode-cpu)\n\nGo from 1.00x baseline to >= 2.00x in < 60s via live hot-reload with 0 B weight re-upload and 0 dropped requests.\n\n1. Edit `candidate.go` (<= 300 lines, stdlib-only).\n2. Run `trantor-engine speedrun watch --dir . --file candidate.go`.\n"),
			"program.md":    []byte("# Agent Program\n\nBeat the current record in `RECORDS.md` without modifying the judge. Keep `candidate.go` <= 300 lines, stdlib-only, and pass 3 fresh-nonce parity checks.\n"),
		}
	} else {
		files = map[string][]byte{
			"speedrun.json": append(cfgBytes, '\n'),
			"candidate.cu":  []byte(starterCandidateCU),
			"bad_parity.cu": []byte(starterBadParityCU),
			"README.md":     []byte("# Trantor Speedrun Starter (cuda-ptx)\n\nSwap `k_q8_0_gemv` live via NVRTC with 0 B weight re-upload.\n\nRun: `trantor-engine speedrun run --track cuda-ptx --url http://127.0.0.1:8080 --op q8_0_gemv --candidates candidate.cu`\n"),
			"program.md":    []byte("# Agent Program (CUDA PTX)\n\nOptimize `k_q8_0_gemv` matching the exact ABI in `internal/compute/cuda/hotreload_ptx.cuh`. Use `int4` `__ldg` loads and inline PTX `dp4a.s32.s32`.\n"),
		}
	}

	var created []string
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, files[name], 0o644); err != nil {
			return created, err
		}
		created = append(created, p)
	}
	return created, nil
}

func VerifyReceiptFile(receiptPath, candidatePath string, rerun bool) (VerifyReport, error) {
	rep := VerifyReport{ReceiptPath: receiptPath}
	raw, err := os.ReadFile(receiptPath)
	if err != nil {
		rep.Errors = append(rep.Errors, err.Error())
		return rep, err
	}
	var r SpeedrunReceipt
	if err := json.Unmarshal(raw, &r); err != nil {
		rep.Errors = append(rep.Errors, err.Error())
		return rep, err
	}
	rep.Schema = r.Schema
	rep.Track = r.Track
	if r.Schema != ReceiptSchema {
		rep.Errors = append(rep.Errors, fmt.Sprintf("unexpected schema %q", r.Schema))
	}
	rep.SignatureValid = VerifyReceiptSignature(r)
	if !rep.SignatureValid {
		rep.Errors = append(rep.Errors, "receipt_sha256 signature mismatch")
	}
	rep.ZeroReupload = r.WeightReuploadBytes == 0
	if !rep.ZeroReupload {
		rep.Errors = append(rep.Errors, fmt.Sprintf("weight_reupload_bytes=%d != 0", r.WeightReuploadBytes))
	}
	rep.ZeroDrops = r.DroppedRequests == 0
	if !rep.ZeroDrops {
		rep.Errors = append(rep.Errors, fmt.Sprintf("dropped_requests=%d != 0", r.DroppedRequests))
	}
	for _, att := range r.Attempts {
		if att.Status == "applied" && att.Parity.Checked && att.Parity.Passed {
			rep.ParityPassed = true
		}
	}
	if r.AppliedReloads == 0 || !rep.ParityPassed {
		rep.Errors = append(rep.Errors, "no parity-passing applied attempt found")
	}

	rep.CandidateMatched = true
	if candidatePath != "" {
		b, err := os.ReadFile(candidatePath)
		if err != nil {
			rep.CandidateMatched = false
			rep.Errors = append(rep.Errors, fmt.Sprintf("read candidate: %v", err))
		} else {
			sum := sha256.Sum256(b)
			gotSHA := hex.EncodeToString(sum[:])
			if r.WinnerSourceSHA256 != "" && gotSHA != r.WinnerSourceSHA256 {
				rep.CandidateMatched = false
				rep.Errors = append(rep.Errors, fmt.Sprintf("candidate sha256 %s != winner %s", gotSHA[:12], r.WinnerSourceSHA256[:12]))
			}
		}
	}

	if rerun && r.Track == TrackCPUQ8Decode && candidatePath != "" {
		rep.RerunChecked = true
		td, err := os.MkdirTemp("", "trantor-speedrun-verify-*")
		if err != nil {
			rep.Errors = append(rep.Errors, err.Error())
		} else {
			defer os.RemoveAll(td)
			arena, aerr := NewArena(context.Background(), ArenaConfig{
				WorkDir:            td,
				BaselineSourceCode: starterCandidateGo,
				TargetX:            r.TargetX,
				Budget:             DefaultBudget,
			})
			if aerr != nil {
				rep.Errors = append(rep.Errors, fmt.Sprintf("rerun arena init: %v", aerr))
			} else {
				defer arena.Close()
				att, serr := arena.SubmitReload(context.Background(), filepath.Base(candidatePath), candidatePath, "")
				if serr != nil {
					rep.Errors = append(rep.Errors, fmt.Sprintf("rerun reload: %v", serr))
				} else if !att.Parity.Passed {
					rep.Errors = append(rep.Errors, fmt.Sprintf("rerun parity failed: %s", att.Parity.Reason))
				} else {
					rep.RerunPassed = true
					rep.RerunSpeedupX = att.SpeedupX
					rep.RerunTokS = att.CandidateTokS
				}
			}
		}
	}

	rep.OK = len(rep.Errors) == 0
	return rep, nil
}

func LoadRecords(dir string) ([]LeaderboardRecord, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var out []LeaderboardRecord
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		p := filepath.Join(dir, e.Name())
		b, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		var r SpeedrunReceipt
		if err := json.Unmarshal(b, &r); err != nil || r.Schema != ReceiptSchema {
			continue
		}
		out = append(out, LeaderboardRecord{
			Schema:         RecordSchema,
			ID:             strings.TrimSuffix(e.Name(), ".json"),
			Track:          r.Track,
			Label:          r.Label,
			Technique:      r.Technique,
			HardwareLabel:  r.HardwareLabel,
			BaselineTokS:   r.BaselineTokS,
			BestTokS:       r.BestTokS,
			PeakSpeedupX:   r.PeakSpeedupX,
			TimeToTargetMs: r.TimeToTargetMs,
			TargetX:        r.TargetX,
			TargetCrossed:  r.TargetCrossed,
			TotalReloads:   r.TotalReloads,
			Dropped:        r.DroppedRequests,
			WeightReupload: r.WeightReuploadBytes,
			Medals:         r.Medals,
			ReceiptFile:    filepath.ToSlash(filepath.Join("records", e.Name())),
			ReceiptSHA256:  r.ReceiptSHA256,
			EvidenceClass:  r.Anchors.EvidenceClass,
			RecordedAt:     r.CompletedAt,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Track != out[j].Track {
			return out[i].Track < out[j].Track
		}
		if out[i].TargetCrossed != out[j].TargetCrossed {
			return out[i].TargetCrossed
		}
		if out[i].TimeToTargetMs != out[j].TimeToTargetMs {
			return out[i].TimeToTargetMs < out[j].TimeToTargetMs
		}
		return out[i].PeakSpeedupX > out[j].PeakSpeedupX
	})
	return out, nil
}

func RenderRecordsMarkdown(records []LeaderboardRecord) string {
	var b strings.Builder
	b.WriteString("# Trantor Speedrun Records\n\n")
	b.WriteString("Verified, signed receipts from real hot-reload runs (`0 B` weight re-upload, `0` dropped requests, fresh-nonce parity verified).\n\n")
	b.WriteString("## Track 1: `q8-decode-cpu` (Universal Zero-GPU, Target: `>= 2.00x` in `< 60s`)\n\n")
	b.WriteString("| Record | Time to 2.0x | Peak Speedup | Baseline -> Best | Reloads | Drops / Re-upload | Medals | Technique | Receipt |\n")
	b.WriteString("| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |\n")
	cpuCount := 0
	for _, rec := range records {
		if rec.Track != TrackCPUQ8Decode {
			continue
		}
		cpuCount++
		t2x := "unmet"
		if rec.TargetCrossed && rec.TimeToTargetMs > 0 {
			t2x = fmt.Sprintf("**%.2fs**", rec.TimeToTargetMs/1000.0)
		}
		medals := strings.Join(rec.Medals, ", ")
		if medals == "" {
			medals = "-"
		}
		lbl := rec.Label
		if lbl == "" {
			lbl = rec.ID
		}
		tech := rec.Technique
		if tech == "" {
			tech = "-"
		}
		fmt.Fprintf(&b, "| %s | %s | **%.2fx** | %.1f -> %.1f tok/s | %d | %d / %d B | %s | %s | [`%s`](%s) |\n",
			lbl, t2x, rec.PeakSpeedupX, rec.BaselineTokS, rec.BestTokS, rec.TotalReloads, rec.Dropped, rec.WeightReupload, medals, tech, rec.ID, rec.ReceiptFile)
	}
	if cpuCount == 0 {
		b.WriteString("| _(no records yet)_ | - | - | - | - | - | - | - | - |\n")
	}

	b.WriteString("\n## Track 2: `cuda-ptx` (Live GPU NVRTC Hot-Reload)\n\n")
	b.WriteString("Published hardware anchor (`[HW-WITNESSED]`, RTX 5080 `sm_120`, `docs/benchmarks/published/rtx5080-enginekit-live-cuda-climb-20261206/RESULTS.md`):\n")
	b.WriteString("- Cold NVRTC `sm_120` compile: **5.522 ms** · Tournament rate: **59.82 cand/s** · Weight re-upload: **0 B** · Parity-gated auto-rollback verified.\n\n")
	b.WriteString("### Open Bounty\n")
	b.WriteString("- **Challenge:** Beat **Record #2** on `q8-decode-cpu` (lower `T2X` and/or higher `PeakX` in `<= 300` lines, stdlib-only Go) and submit a PR with your verified receipt from `trantor-engine speedrun verify-record --rerun`.\n")
	b.WriteString("- **GPU Bounty:** Hit `>= 2.00x` over paired `llama.cpp` HTTP decode on `cuda-ptx` in `< 60s` using `trantor-engine speedrun run --track cuda-ptx --url <serve> --llama-url <llama> --op q8_0_gemv`.\n")
	return b.String()
}
