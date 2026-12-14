package model

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"sync"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/qwen4exp"
)

type Qwen4MoePLEParams struct {
	LayerIdx       int
	HiddenSize     int
	HCCount        int
	NgramSize      int
	HeadsPerNgram  int
	HeadDim        int
	ConvKernel     int
	ConvDilation   int
	EOSTokenID     int64
	Eps            float32
	NormGain1p     bool
	Multipliers    []int64
	HeadOffsets    []int64
	HeadVocabSizes []int64
	KeyProj        []float32
	ValueProj      []float32
	KeyProjName    string
	ValueProjName  string
	NormKey        []float32
	NormQuery      []float32
	NormConv       []float32
	Conv1d         []float32
	Linear         Qwen4LinearFunc
	LookupRow      func(rowIdx int64) ([]float32, error)
}

type Qwen4MoePLEState struct {
	ConvRing [][]float32
	Context  []int64
}

func Qwen4MoePLELayerIdx(pleLayerIDs []int) int {
	if len(pleLayerIDs) == 0 || pleLayerIDs[0] <= 0 {
		return -1
	}
	return pleLayerIDs[0] - 1
}

func NewQwen4MoePLEState(p *Qwen4MoePLEParams) *Qwen4MoePLEState {
	ngram := 3
	convK := 4
	dil := 3
	eos := int64(248044)
	if p != nil {
		if p.NgramSize >= 2 {
			ngram = p.NgramSize
		}
		if p.ConvKernel > 0 {
			convK = p.ConvKernel
		}
		if p.ConvDilation > 0 {
			dil = p.ConvDilation
		}
		if p.EOSTokenID >= 0 {
			eos = p.EOSTokenID
		}
	}
	ctx := make([]int64, ngram-1)
	for i := range ctx {
		ctx[i] = eos
	}
	ringLen := (convK - 1) * dil
	return &Qwen4MoePLEState{
		ConvRing: make([][]float32, 0, ringLen),
		Context:  ctx,
	}
}

func Qwen4MoePLEHashSpec(p *Qwen4MoePLEParams) compute.Qwen4ExpPLEHashSpec {
	return compute.Qwen4ExpPLEHashSpec{
		NGramSize:      p.NgramSize,
		HeadsPerNGram:  p.HeadsPerNgram,
		BoundaryToken:  p.EOSTokenID,
		Multipliers:    p.Multipliers,
		HeadVocabSizes: p.HeadVocabSizes,
		HeadOffsets:    p.HeadOffsets,
	}
}

func Qwen4MoePLEComputeRowIDs(tokenID int64, st *Qwen4MoePLEState, p *Qwen4MoePLEParams) ([]int64, error) {
	if p == nil || st == nil {
		return nil, fmt.Errorf("qwen4moe ple: nil params or state")
	}
	batch := compute.Qwen4ExpPLEHashBatch{
		InputIDs:        []int64{tokenID},
		SequenceLengths: []int{1},
		NGramContext:    append([]int64(nil), st.Context...),
	}
	rows, err := compute.Qwen4ExpPLERowIDsReference(batch, Qwen4MoePLEHashSpec(p))
	if err != nil {
		return nil, err
	}
	if len(st.Context) > 0 {
		if tokenID == p.EOSTokenID {
			for i := range st.Context {
				st.Context[i] = p.EOSTokenID
			}
		} else {
			copy(st.Context, st.Context[1:])
			st.Context[len(st.Context)-1] = tokenID
		}
	}
	return rows, nil
}

func Qwen4MoePLEStepWithRows(streams []float32, gathered []float32, st *Qwen4MoePLEState, p *Qwen4MoePLEParams) ([]float32, error) {
	hc := p.HCCount
	if hc <= 0 {
		hc = 4
	}
	h := p.HiddenSize
	hcDim := hc * h
	if len(streams) < hcDim {
		return nil, fmt.Errorf("qwen4moe ple: streams len %d < %d", len(streams), hcDim)
	}
	kProj := qwen4Proj(p.Linear, p.KeyProjName, p.KeyProj, gathered, hcDim, h)
	kNorm := Qwen4MoeGroupedRMSNorm(kProj, p.NormKey, hc, h, p.Eps, p.NormGain1p)
	qNorm := Qwen4MoeGroupedRMSNorm(streams, p.NormQuery, hc, h, p.Eps, p.NormGain1p)
	vProj := qwen4Proj(p.Linear, p.ValueProjName, p.ValueProj, gathered, h, h)

	invSqrtH := 1.0 / math.Sqrt(float64(h))
	gv := make([]float32, hcDim)
	for c := 0; c < hc; c++ {
		base := c * h
		var dot float64
		for d := 0; d < h; d++ {
			dot += float64(kNorm[base+d]) * float64(qNorm[base+d])
		}
		g := dot * invSqrtH
		var sign float64
		if g > 0 {
			sign = 1.0
		} else if g < 0 {
			sign = -1.0
		}
		absG := math.Abs(g)
		if absG < 1e-6 {
			absG = 1e-6
		}
		signedSqrt := sign * math.Sqrt(absG)
		gate := sigmoidf(float32(signedSqrt))
		for d := 0; d < h; d++ {
			gv[base+d] = gate * vProj[d]
		}
	}

	convIn := Qwen4MoeGroupedRMSNorm(gv, p.NormConv, hc, h, p.Eps, p.NormGain1p)
	convK := p.ConvKernel
	if convK <= 0 {
		convK = 4
	}
	dil := p.ConvDilation
	if dil <= 0 {
		dil = 3
	}
	ringCap := (convK - 1) * dil
	convOut := make([]float32, hcDim)
	for ch := 0; ch < hcDim; ch++ {
		var acc float64
		wOff := ch * convK
		for k := 0; k < convK-1; k++ {
			lag := (convK - 1 - k) * dil
			histIdx := len(st.ConvRing) - lag
			if histIdx >= 0 && histIdx < len(st.ConvRing) {
				acc += float64(p.Conv1d[wOff+k]) * float64(st.ConvRing[histIdx][ch])
			}
		}
		acc += float64(p.Conv1d[wOff+convK-1]) * float64(convIn[ch])
		convOut[ch] = silu(float32(acc))
	}
	if ringCap > 0 {
		if len(st.ConvRing) < ringCap {
			st.ConvRing = append(st.ConvRing, convIn)
		} else {
			copy(st.ConvRing, st.ConvRing[1:])
			st.ConvRing[ringCap-1] = convIn
		}
	}

	out := make([]float32, hcDim)
	for i := 0; i < hcDim; i++ {
		out[i] = streams[i] + gv[i] + convOut[i]
	}
	return out, nil
}

func Qwen4MoePLEStep(streams []float32, tokenID int64, st *Qwen4MoePLEState, p *Qwen4MoePLEParams) ([]float32, error) {
	if p == nil || p.LookupRow == nil {
		return nil, fmt.Errorf("qwen4moe ple: missing row lookup")
	}
	rowIDs, err := Qwen4MoePLEComputeRowIDs(tokenID, st, p)
	if err != nil {
		return nil, err
	}
	gathered := make([]float32, 0, len(rowIDs)*p.HeadDim)
	for _, r := range rowIDs {
		vec, err := p.LookupRow(r)
		if err != nil {
			return nil, fmt.Errorf("qwen4moe ple: lookup row %d: %w", r, err)
		}
		if len(vec) != p.HeadDim {
			return nil, fmt.Errorf("qwen4moe ple: row %d len %d != %d", r, len(vec), p.HeadDim)
		}
		gathered = append(gathered, vec...)
	}
	return Qwen4MoePLEStepWithRows(streams, gathered, st, p)
}

type qwen4PLEDeviceSource struct {
	numRows    int64
	rowDim     int
	rowBytes   int
	format     int
	totalBytes int64
	streamFn   func(chunkBytes int, dst func(offset int64, chunk []byte) error) error
}

type qwen4SharedPLETable struct {
	mu         sync.Mutex
	be         compute.Backend
	fastOps    compute.Qwen4MoeDecodeFastOps
	dPLETable  unsafe.Pointer
	numRows    int64
	rowDim     int
	rowBytes   int
	format     int
	totalBytes int64
	freePlans  []compute.Qwen4ExpPLEHashPlan
	planCtxLen int
}

func (t *qwen4SharedPLETable) Close() {
	if t == nil {
		return
	}
	t.mu.Lock()
	plans := t.freePlans
	t.freePlans = nil
	t.mu.Unlock()
	for _, p := range plans {
		if p != nil {
			_ = p.Close()
		}
	}
	if t.dPLETable != nil && t.fastOps != nil {
		t.fastOps.Qwen4MoePLETableFree(t.dPLETable)
		t.dPLETable = nil
	}
}

func (t *qwen4SharedPLETable) borrowHashPlan(ctxLen int) compute.Qwen4ExpPLEHashPlan {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.planCtxLen != ctxLen || len(t.freePlans) == 0 {
		return nil
	}
	n := len(t.freePlans) - 1
	p := t.freePlans[n]
	t.freePlans = t.freePlans[:n]
	return p
}

func (t *qwen4SharedPLETable) returnHashPlan(p compute.Qwen4ExpPLEHashPlan, ctxLen int) bool {
	if t == nil || p == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.dPLETable == nil || len(t.freePlans) >= 64 {
		return false
	}
	if len(t.freePlans) == 0 {
		t.planCtxLen = ctxLen
	} else if t.planCtxLen != ctxLen {
		return false
	}
	t.freePlans = append(t.freePlans, p)
	return true
}

type qwen4DevicePLE struct {
	shared        *qwen4SharedPLETable
	fastOps       compute.Qwen4MoeDecodeFastOps
	batchOps      compute.Qwen4MoePLEBatchDeviceOps
	dPLETable     unsafe.Pointer
	numRows       int64
	rowDim        int
	rowBytes      int
	format        int
	totalBytes    int64
	hashPlan      compute.Qwen4ExpPLEHashPlan
	hashCtxLen    int
	spec          compute.Qwen4ExpPLEHashSpec
	eosToken      int64
	borrowedTable bool
}

func (d *qwen4DevicePLE) Close() {
	if d == nil {
		return
	}
	if d.hashPlan != nil {
		if d.shared == nil || !d.shared.returnHashPlan(d.hashPlan, d.hashCtxLen) {
			_ = d.hashPlan.Close()
		}
		d.hashPlan = nil
	}
	if !d.borrowedTable && d.dPLETable != nil && d.fastOps != nil {
		d.fastOps.Qwen4MoePLETableFree(d.dPLETable)
		d.dPLETable = nil
	}
}

func (d *qwen4DevicePLE) canBatchDevice() bool {
	return d != nil && d.dPLETable != nil && d.batchOps != nil
}

func (d *qwen4DevicePLE) gatherBatchDevice(ids []int, st *Qwen4MoePLEState, ple *Qwen4MoePLEParams, dOut compute.Tensor) (bool, error) {
	if !d.canBatchDevice() || st == nil || ple == nil || len(ids) == 0 {
		return false, nil
	}
	P := len(ids)
	numHeads := len(ple.HeadOffsets)
	if numHeads <= 0 {
		return false, nil
	}
	hostRows := make([]int64, 0, P*numHeads)
	for _, tid := range ids {
		rids, err := Qwen4MoePLEComputeRowIDs(int64(tid), st, ple)
		if err != nil {
			return true, err
		}
		hostRows = append(hostRows, rids...)
	}
	if err := d.batchOps.Qwen4MoePLEDeviceGatherBatch(
		d.dPLETable, d.numRows, d.rowDim, d.rowBytes, d.format,
		hostRows, P, numHeads, dOut); err != nil {
		return true, err
	}
	return true, nil
}

func (d *qwen4DevicePLE) gatherBatchStatesDevice(ids []int, states []*Qwen4MoePLEState, ple *Qwen4MoePLEParams, dOut compute.Tensor) (bool, error) {
	if !d.canBatchDevice() || ple == nil || len(ids) == 0 || len(states) < len(ids) {
		return false, nil
	}
	B := len(ids)
	numHeads := len(ple.HeadOffsets)
	if numHeads <= 0 {
		return false, nil
	}
	hostRows := make([]int64, 0, B*numHeads)
	for b, tid := range ids {
		rids, err := Qwen4MoePLEComputeRowIDs(int64(tid), states[b], ple)
		if err != nil {
			return true, err
		}
		hostRows = append(hostRows, rids...)
	}
	if err := d.batchOps.Qwen4MoePLEDeviceGatherBatch(
		d.dPLETable, d.numRows, d.rowDim, d.rowBytes, d.format,
		hostRows, B, numHeads, dOut); err != nil {
		return true, err
	}
	return true, nil
}

func (d *qwen4DevicePLE) gatherTokenDevice(tokenID int64, st *Qwen4MoePLEState, dOut compute.Tensor) error {
	if d == nil || d.dPLETable == nil || d.hashPlan == nil || d.fastOps == nil || st == nil {
		return fmt.Errorf("qwen4moe ple: device PLE table not initialized")
	}
	if err := d.fastOps.Qwen4MoePLEDeviceGatherFromPlan(
		d.dPLETable, d.numRows, d.rowDim, d.rowBytes, d.format,
		d.hashPlan, tokenID, st.Context, dOut); err != nil {
		return err
	}
	if len(st.Context) > 0 {
		if tokenID == d.eosToken {
			for i := range st.Context {
				st.Context[i] = d.eosToken
			}
		} else {
			copy(st.Context, st.Context[1:])
			st.Context[len(st.Context)-1] = tokenID
		}
	}
	return nil
}

func tryInitQwen4DevicePLE(m *Model, be compute.Backend, ple *Qwen4MoePLEParams, st *Qwen4MoePLEState) *qwen4DevicePLE {
	if m == nil || be == nil || ple == nil || st == nil {
		return nil
	}
	fastOps, ok := be.(compute.Qwen4MoeDecodeFastOps)
	if !ok || fastOps == nil {
		return nil
	}
	hashPrep, ok := be.(compute.Qwen4ExpPLEHashPreparer)
	if !ok || hashPrep == nil {
		return nil
	}

	qwen4Mu := m.qwen4ExpertLock()
	qwen4Mu.Lock()
	shared := m.qwen4SharedPLE
	if shared == nil || shared.be != be || shared.dPLETable == nil {
		src := resolveQwen4PLEDeviceSource(m, ple)
		if src == nil || src.totalBytes <= 0 {
			qwen4Mu.Unlock()
			return nil
		}
		_, freeVRAM, memOK := compute.DeviceMemoryInfo(be)
		if !memOK {
			freeVRAM = 0
		}
		if !qwen4exp.ShouldPinPLETableInVRAM(freeVRAM, src.totalBytes) {
			qwen4Mu.Unlock()
			return nil
		}
		dTable, err := fastOps.Qwen4MoePLETableAlloc(src.totalBytes)
		if err != nil || dTable == nil {
			qwen4Mu.Unlock()
			return nil
		}
		const uploadChunkBytes = 64 << 20
		if err := src.streamFn(uploadChunkBytes, func(offset int64, chunk []byte) error {
			return fastOps.Qwen4MoePLETableCopyChunk(dTable, offset, chunk)
		}); err != nil {
			fastOps.Qwen4MoePLETableFree(dTable)
			qwen4Mu.Unlock()
			return nil
		}
		if m.qwen4SharedPLE != nil {
			m.qwen4SharedPLE.Close()
		}
		shared = &qwen4SharedPLETable{
			be:         be,
			fastOps:    fastOps,
			dPLETable:  dTable,
			numRows:    src.numRows,
			rowDim:     src.rowDim,
			rowBytes:   src.rowBytes,
			format:     src.format,
			totalBytes: src.totalBytes,
		}
		m.qwen4SharedPLE = shared
	}
	qwen4Mu.Unlock()

	spec := Qwen4MoePLEHashSpec(ple)
	ctxLen := len(st.Context)
	plan := shared.borrowHashPlan(ctxLen)
	if plan == nil {
		initCtx := make([]int64, ctxLen)
		copy(initCtx, st.Context)
		var err error
		plan, err = hashPrep.PrepareQwen4ExpPLEHash(compute.Qwen4ExpPLEHashBatch{
			InputIDs:        []int64{ple.EOSTokenID},
			SequenceLengths: []int{1},
			NGramContext:    initCtx,
		}, spec)
		if err != nil || plan == nil {
			return nil
		}
	}
	batchOps, _ := be.(compute.Qwen4MoePLEBatchDeviceOps)

	return &qwen4DevicePLE{
		shared:        shared,
		fastOps:       fastOps,
		batchOps:      batchOps,
		dPLETable:     shared.dPLETable,
		numRows:       shared.numRows,
		rowDim:        shared.rowDim,
		rowBytes:      shared.rowBytes,
		format:        shared.format,
		totalBytes:    shared.totalBytes,
		hashPlan:      plan,
		hashCtxLen:    ctxLen,
		spec:          spec,
		eosToken:      ple.EOSTokenID,
		borrowedTable: true,
	}
}

func resolveQwen4PLEDeviceSource(m *Model, ple *Qwen4MoePLEParams) *qwen4PLEDeviceSource {
	if m == nil || ple == nil {
		return nil
	}
	rowDim := ple.HeadDim
	if rowDim <= 0 {
		rowDim = 128
	}
	if f, ok := m.qwen4PLECloser.(*os.File); ok && f != nil {
		if ext, err := scanGGUFTensorExtent(f, "per_layer_token_embd.weight"); err == nil && ext.totalBytes > 0 {
			return &qwen4PLEDeviceSource{
				numRows:    ext.numRows,
				rowDim:     ext.rowDim,
				rowBytes:   ext.rowBytes,
				format:     ext.format,
				totalBytes: ext.totalBytes,
				streamFn: func(chunkBytes int, dst func(offset int64, chunk []byte) error) error {
					if chunkBytes <= 0 {
						chunkBytes = 64 << 20
					}
					buf := make([]byte, chunkBytes)
					var off int64
					for off < ext.totalBytes {
						n := int64(len(buf))
						if rem := ext.totalBytes - off; rem < n {
							n = rem
						}
						if _, err := f.ReadAt(buf[:n], ext.fileOffset+off); err != nil {
							return err
						}
						if err := dst(off, buf[:n]); err != nil {
							return err
						}
						off += n
					}
					return nil
				},
			}
		}
	}
	table := qwen4MoeTensor(m, "ple_embedding.weight")
	if table == nil {
		table = qwen4MoeTensor(m, "per_layer_token_embd.weight")
	}
	if len(table) > 0 && rowDim > 0 && len(table)%rowDim == 0 {
		numRows := int64(len(table) / rowDim)
		rowBytes := rowDim * 4
		totalBytes := numRows * int64(rowBytes)
		return &qwen4PLEDeviceSource{
			numRows:    numRows,
			rowDim:     rowDim,
			rowBytes:   rowBytes,
			format:     compute.Qwen4PLEFormatF32,
			totalBytes: totalBytes,
			streamFn: func(chunkBytes int, dst func(offset int64, chunk []byte) error) error {
				raw := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(table))), len(table)*4)
				if chunkBytes <= 0 {
					chunkBytes = 64 << 20
				}
				for off := int64(0); off < totalBytes; off += int64(chunkBytes) {
					end := off + int64(chunkBytes)
					if end > totalBytes {
						end = totalBytes
					}
					if err := dst(off, raw[off:end]); err != nil {
						return err
					}
				}
				return nil
			},
		}
	}
	return nil
}

type ggufPLEExtent struct {
	fileOffset int64
	rowDim     int
	numRows    int64
	rowBytes   int
	format     int
	totalBytes int64
}

func scanGGUFTensorExtent(f *os.File, targetName string) (ggufPLEExtent, error) {
	if f == nil {
		return ggufPLEExtent{}, fmt.Errorf("qwen4moe ple: nil gguf file")
	}
	sr := io.NewSectionReader(f, 0, 1<<60)
	var magic [4]byte
	if _, err := io.ReadFull(sr, magic[:]); err != nil {
		return ggufPLEExtent{}, err
	}
	if string(magic[:]) != "GGUF" {
		return ggufPLEExtent{}, fmt.Errorf("qwen4moe ple: not a GGUF file")
	}
	var version uint32
	var tensorCount, kvCount uint64
	if err := binary.Read(sr, binary.LittleEndian, &version); err != nil {
		return ggufPLEExtent{}, err
	}
	if version < 2 || version > 3 {
		return ggufPLEExtent{}, fmt.Errorf("qwen4moe ple: unsupported GGUF version %d", version)
	}
	if err := binary.Read(sr, binary.LittleEndian, &tensorCount); err != nil {
		return ggufPLEExtent{}, err
	}
	if err := binary.Read(sr, binary.LittleEndian, &kvCount); err != nil {
		return ggufPLEExtent{}, err
	}
	alignment := int64(32)
	for i := uint64(0); i < kvCount; i++ {
		key, err := qwen4ReadGGUFString(sr)
		if err != nil {
			return ggufPLEExtent{}, err
		}
		var vtype uint32
		if err := binary.Read(sr, binary.LittleEndian, &vtype); err != nil {
			return ggufPLEExtent{}, err
		}
		if key == "general.alignment" && vtype == 4 {
			var a uint32
			if err := binary.Read(sr, binary.LittleEndian, &a); err != nil {
				return ggufPLEExtent{}, err
			}
			if a > 0 {
				alignment = int64(a)
			}
			continue
		}
		if err := qwen4SkipGGUFValue(sr, vtype); err != nil {
			return ggufPLEExtent{}, err
		}
	}
	var found bool
	var dims []uint64
	var ttype uint32
	var relOffset uint64
	for i := uint64(0); i < tensorCount; i++ {
		name, err := qwen4ReadGGUFString(sr)
		if err != nil {
			return ggufPLEExtent{}, err
		}
		var nDims uint32
		if err := binary.Read(sr, binary.LittleEndian, &nDims); err != nil {
			return ggufPLEExtent{}, err
		}
		tdims := make([]uint64, nDims)
		for d := uint32(0); d < nDims; d++ {
			if err := binary.Read(sr, binary.LittleEndian, &tdims[d]); err != nil {
				return ggufPLEExtent{}, err
			}
		}
		var tt uint32
		var off uint64
		if err := binary.Read(sr, binary.LittleEndian, &tt); err != nil {
			return ggufPLEExtent{}, err
		}
		if err := binary.Read(sr, binary.LittleEndian, &off); err != nil {
			return ggufPLEExtent{}, err
		}
		if name == targetName {
			found = true
			dims = tdims
			ttype = tt
			relOffset = off
		}
	}
	if !found || len(dims) != 2 || dims[0] == 0 || dims[1] == 0 {
		return ggufPLEExtent{}, fmt.Errorf("qwen4moe ple: tensor %q not found", targetName)
	}
	headerEnd, err := sr.Seek(0, io.SeekCurrent)
	if err != nil {
		return ggufPLEExtent{}, err
	}
	dataStart := ((headerEnd + alignment - 1) / alignment) * alignment
	rowDim := int(dims[0])
	numRows := int64(dims[1])
	var format, rowBytes int
	switch ttype {
	case 0:
		format = compute.Qwen4PLEFormatF32
		rowBytes = rowDim * 4
	case 1:
		format = compute.Qwen4PLEFormatF16
		rowBytes = rowDim * 2
	case 30:
		format = compute.Qwen4PLEFormatBF16
		rowBytes = rowDim * 2
	case 20:
		if rowDim%32 != 0 {
			return ggufPLEExtent{}, fmt.Errorf("qwen4moe ple: IQ4_NL rowDim %d not multiple of 32", rowDim)
		}
		format = compute.Qwen4PLEFormatIQ4NL
		rowBytes = (rowDim / 32) * 18
	default:
		return ggufPLEExtent{}, fmt.Errorf("qwen4moe ple: unsupported GGUF tensor type %d", ttype)
	}
	return ggufPLEExtent{
		fileOffset: dataStart + int64(relOffset),
		rowDim:     rowDim,
		numRows:    numRows,
		rowBytes:   rowBytes,
		format:     format,
		totalBytes: numRows * int64(rowBytes),
	}, nil
}

func qwen4ReadGGUFString(r io.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<20 {
		return "", fmt.Errorf("qwen4moe ple: GGUF string len %d too large", n)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r, b); err != nil {
		return "", err
	}
	return string(b), nil
}

func qwen4SkipGGUFValue(r io.Reader, vtype uint32) error {
	switch vtype {
	case 0, 1, 7:
		var b [1]byte
		_, err := io.ReadFull(r, b[:])
		return err
	case 2, 3:
		var b [2]byte
		_, err := io.ReadFull(r, b[:])
		return err
	case 4, 5, 6:
		var b [4]byte
		_, err := io.ReadFull(r, b[:])
		return err
	case 10, 11, 12:
		var b [8]byte
		_, err := io.ReadFull(r, b[:])
		return err
	case 8:
		_, err := qwen4ReadGGUFString(r)
		return err
	case 9:
		var elemType uint32
		var count uint64
		if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
			return err
		}
		if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
			return err
		}
		for i := uint64(0); i < count; i++ {
			if err := qwen4SkipGGUFValue(r, elemType); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("qwen4moe ple: unsupported GGUF value type %d", vtype)
	}
}

var qwen4PLEKValuesIQ4NL = [16]float32{
	-127, -104, -83, -65, -49, -35, -22, -10,
	1, 13, 25, 38, 53, 69, 89, 113,
}

func qwen4Float16BitsToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x03ff
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

func dequantQwen4PLERow(dst []float32, raw []byte, format int) error {
	switch format {
	case compute.Qwen4PLEFormatF32:
		if len(raw) < len(dst)*4 {
			return fmt.Errorf("qwen4moe ple: f32 row short %d < %d", len(raw), len(dst)*4)
		}
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
		}
		return nil
	case compute.Qwen4PLEFormatBF16:
		if len(raw) < len(dst)*2 {
			return fmt.Errorf("qwen4moe ple: bf16 row short %d < %d", len(raw), len(dst)*2)
		}
		for i := range dst {
			u := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			dst[i] = math.Float32frombits(uint32(u) << 16)
		}
		return nil
	case compute.Qwen4PLEFormatF16:
		if len(raw) < len(dst)*2 {
			return fmt.Errorf("qwen4moe ple: f16 row short %d < %d", len(raw), len(dst)*2)
		}
		for i := range dst {
			u := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			dst[i] = qwen4Float16BitsToF32(u)
		}
		return nil
	case compute.Qwen4PLEFormatIQ4NL:
		if len(dst)%32 != 0 || len(raw) < (len(dst)/32)*18 {
			return fmt.Errorf("qwen4moe ple: iq4_nl row invalid dim=%d bytes=%d", len(dst), len(raw))
		}
		for blk := 0; blk < len(dst)/32; blk++ {
			base := blk * 18
			d := qwen4Float16BitsToF32(binary.LittleEndian.Uint16(raw[base : base+2]))
			yi := blk * 32
			for j := 0; j < 16; j++ {
				q := raw[base+2+j]
				dst[yi+j] = d * qwen4PLEKValuesIQ4NL[q&0x0f]
				dst[yi+16+j] = d * qwen4PLEKValuesIQ4NL[q>>4]
			}
		}
		return nil
	default:
		return fmt.Errorf("qwen4moe ple: unsupported format %d", format)
	}
}
