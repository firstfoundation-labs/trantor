package model

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

type ggufSidecarTensor struct {
	name      string
	dims      []uint64
	ttype     uint32
	relOffset uint64
}

func readGGUFSidecarKV(r io.Reader, vtype uint32) (any, error) {
	switch vtype {
	case 0:
		var v uint8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 1:
		var v int8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 2:
		var v uint16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 3:
		var v int16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 4:
		var v uint32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 5:
		var v int32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 6:
		var v float32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 7:
		var v uint8
		return v != 0, binary.Read(r, binary.LittleEndian, &v)
	case 8:
		return qwen4ReadGGUFString(r)
	case 9:
		var elemType uint32
		var count uint64
		if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
			return nil, err
		}
		out := make([]any, 0, count)
		for i := uint64(0); i < count; i++ {
			v, err := readGGUFSidecarKV(r, elemType)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	case 10:
		var v uint64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 11:
		var v int64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 12:
		var v float64
		return v, binary.Read(r, binary.LittleEndian, &v)
	default:
		return nil, fmt.Errorf("qwen4moe mtp gguf: unsupported kv type %d", vtype)
	}
}

func ggufKVInt(meta map[string]any, keys ...string) int {
	for _, k := range keys {
		raw, ok := meta[k]
		if !ok {
			continue
		}
		switch v := raw.(type) {
		case uint32:
			return int(v)
		case int32:
			return int(v)
		case uint64:
			return int(v)
		case int64:
			return int(v)
		case uint16:
			return int(v)
		case int16:
			return int(v)
		}
	}
	return 0
}

func ggufKVFloat(meta map[string]any, keys ...string) float64 {
	for _, k := range keys {
		raw, ok := meta[k]
		if !ok {
			continue
		}
		switch v := raw.(type) {
		case float32:
			return float64(v)
		case float64:
			return v
		}
	}
	return 0
}

func dequantSidecarTensorF32(f *os.File, dataStart int64, info ggufSidecarTensor) ([]float32, error) {
	nelems := int64(1)
	for _, d := range info.dims {
		nelems *= int64(d)
	}
	if nelems <= 0 {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: empty tensor %s", info.name)
	}
	off := dataStart + int64(info.relOffset)
	switch info.ttype {
	case 0:
		raw := make([]byte, nelems*4)
		if _, err := f.ReadAt(raw, off); err != nil {
			return nil, err
		}
		out := make([]float32, nelems)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
		}
		return out, nil
	case 1:
		raw := make([]byte, nelems*2)
		if _, err := f.ReadAt(raw, off); err != nil {
			return nil, err
		}
		out := make([]float32, nelems)
		for i := range out {
			out[i] = qwen4Float16BitsToF32(binary.LittleEndian.Uint16(raw[i*2 : i*2+2]))
		}
		return out, nil
	case 30:
		raw := make([]byte, nelems*2)
		if _, err := f.ReadAt(raw, off); err != nil {
			return nil, err
		}
		out := make([]float32, nelems)
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[i*2:i*2+2])) << 16)
		}
		return out, nil
	case 8:
		if nelems%32 != 0 {
			return nil, fmt.Errorf("qwen4moe mtp sidecar: q8_0 tensor %s nelems %d not multiple of 32", info.name, nelems)
		}
		nblk := nelems / 32
		raw := make([]byte, nblk*34)
		if _, err := f.ReadAt(raw, off); err != nil {
			return nil, err
		}
		out := make([]float32, nelems)
		for b := int64(0); b < nblk; b++ {
			base := b * 34
			d := qwen4Float16BitsToF32(binary.LittleEndian.Uint16(raw[base : base+2]))
			dst := out[b*32 : (b+1)*32]
			for j := 0; j < 32; j++ {
				dst[j] = d * float32(int8(raw[base+2+int64(j)]))
			}
		}
		return out, nil
	case 12:
		if nelems%qkK != 0 {
			return nil, fmt.Errorf("qwen4moe mtp sidecar: q4_k tensor %s nelems %d not multiple of 256", info.name, nelems)
		}
		nblk := nelems / qkK
		raw := make([]byte, nblk*q4kBlockBytes)
		if _, err := f.ReadAt(raw, off); err != nil {
			return nil, err
		}
		out := make([]float32, nelems)
		for b := int64(0); b < nblk; b++ {
			q4kDequantSuperBlock(out[b*qkK:(b+1)*qkK], raw[b*q4kBlockBytes:(b+1)*q4kBlockBytes])
		}
		return out, nil
	case 13:
		if nelems%qkK != 0 {
			return nil, fmt.Errorf("qwen4moe mtp sidecar: q5_k tensor %s nelems %d not multiple of 256", info.name, nelems)
		}
		nblk := nelems / qkK
		raw := make([]byte, nblk*176)
		if _, err := f.ReadAt(raw, off); err != nil {
			return nil, err
		}
		out := make([]float32, nelems)
		for b := int64(0); b < nblk; b++ {
			q5kDequantSuperBlock(out[b*qkK:(b+1)*qkK], raw[b*176:(b+1)*176])
		}
		return out, nil
	case 14:
		if nelems%qkK != 0 {
			return nil, fmt.Errorf("qwen4moe mtp sidecar: q6_k tensor %s nelems %d not multiple of 256", info.name, nelems)
		}
		nblk := nelems / qkK
		raw := make([]byte, nblk*210)
		if _, err := f.ReadAt(raw, off); err != nil {
			return nil, err
		}
		out := make([]float32, nelems)
		for b := int64(0); b < nblk; b++ {
			q6kDequantSuperBlock(out[b*qkK:(b+1)*qkK], raw[b*210:(b+1)*210])
		}
		return out, nil
	default:
		return nil, fmt.Errorf("qwen4moe mtp sidecar: unsupported tensor %s type %d", info.name, info.ttype)
	}
}

type qwen4SidecarQuantMat struct {
	ttype     uint32
	raw       []byte
	rows      int
	cols      int
	rowBytes  int
	expStride int
	numExps   int
}

func sidecarRowBytes(ttype uint32, cols int) (int, error) {
	switch ttype {
	case 0:
		return cols * 4, nil
	case 1, 30:
		return cols * 2, nil
	case 8:
		if cols%32 != 0 {
			return 0, fmt.Errorf("qwen4moe mtp sidecar: q8_0 cols %d not multiple of 32", cols)
		}
		return (cols / 32) * 34, nil
	case 12:
		if cols%qkK != 0 {
			return 0, fmt.Errorf("qwen4moe mtp sidecar: q4_k cols %d not multiple of 256", cols)
		}
		return (cols / qkK) * q4kBlockBytes, nil
	case 13:
		if cols%qkK != 0 {
			return 0, fmt.Errorf("qwen4moe mtp sidecar: q5_k cols %d not multiple of 256", cols)
		}
		return (cols / qkK) * 176, nil
	case 14:
		if cols%qkK != 0 {
			return 0, fmt.Errorf("qwen4moe mtp sidecar: q6_k cols %d not multiple of 256", cols)
		}
		return (cols / qkK) * 210, nil
	default:
		return 0, fmt.Errorf("qwen4moe mtp sidecar: unsupported quant matrix type %d", ttype)
	}
}

func loadSidecarQuantMat(f *os.File, dataStart int64, info ggufSidecarTensor, cols, rows, numExps int) (*qwen4SidecarQuantMat, error) {
	rb, err := sidecarRowBytes(info.ttype, cols)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", info.name, err)
	}
	if numExps <= 0 {
		numExps = 1
	}
	expStride := rows * rb
	totalBytes := int64(expStride) * int64(numExps)
	raw := make([]byte, totalBytes)
	if _, err := f.ReadAt(raw, dataStart+int64(info.relOffset)); err != nil {
		return nil, err
	}
	return &qwen4SidecarQuantMat{
		ttype:     info.ttype,
		raw:       raw,
		rows:      rows,
		cols:      cols,
		rowBytes:  rb,
		expStride: expStride,
		numExps:   numExps,
	}, nil
}

func (m *qwen4SidecarQuantMat) matVec(eid int, x []float32) []float32 {
	out := make([]float32, m.rows)
	if eid < 0 || eid >= m.numExps || len(x) < m.cols {
		return out
	}
	base := eid * m.expStride
	switch m.ttype {
	case 8:
		nblk := m.cols / 32
		for r := 0; r < m.rows; r++ {
			rowOff := base + r*m.rowBytes
			var sum float32
			for b := 0; b < nblk; b++ {
				bo := rowOff + b*34
				d := qwen4Float16BitsToF32(binary.LittleEndian.Uint16(m.raw[bo : bo+2]))
				xb := x[b*32 : (b+1)*32]
				var bsum float32
				for j := 0; j < 32; j++ {
					bsum += float32(int8(m.raw[bo+2+j])) * xb[j]
				}
				sum += d * bsum
			}
			out[r] = sum
		}
	case 0:
		for r := 0; r < m.rows; r++ {
			rowOff := base + r*m.rowBytes
			var sum float32
			for c := 0; c < m.cols; c++ {
				w := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[rowOff+c*4 : rowOff+c*4+4]))
				sum += w * x[c]
			}
			out[r] = sum
		}
	case 1:
		for r := 0; r < m.rows; r++ {
			rowOff := base + r*m.rowBytes
			var sum float32
			for c := 0; c < m.cols; c++ {
				w := qwen4Float16BitsToF32(binary.LittleEndian.Uint16(m.raw[rowOff+c*2 : rowOff+c*2+2]))
				sum += w * x[c]
			}
			out[r] = sum
		}
	case 30:
		for r := 0; r < m.rows; r++ {
			rowOff := base + r*m.rowBytes
			var sum float32
			for c := 0; c < m.cols; c++ {
				w := math.Float32frombits(uint32(binary.LittleEndian.Uint16(m.raw[rowOff+c*2:rowOff+c*2+2])) << 16)
				sum += w * x[c]
			}
			out[r] = sum
		}
	case 12, 13, 14:
		var blkBytes int
		if m.ttype == 12 {
			blkBytes = q4kBlockBytes
		} else if m.ttype == 13 {
			blkBytes = 176
		} else {
			blkBytes = 210
		}
		nblk := m.cols / qkK
		var scratch [qkK]float32
		for r := 0; r < m.rows; r++ {
			rowOff := base + r*m.rowBytes
			var sum float32
			for b := 0; b < nblk; b++ {
				bo := rowOff + b*blkBytes
				switch m.ttype {
				case 12:
					q4kDequantSuperBlock(scratch[:], m.raw[bo:bo+blkBytes])
				case 13:
					q5kDequantSuperBlock(scratch[:], m.raw[bo:bo+blkBytes])
				case 14:
					q6kDequantSuperBlock(scratch[:], m.raw[bo:bo+blkBytes])
				}
				xb := x[b*qkK : (b+1)*qkK]
				for j := 0; j < qkK; j++ {
					sum += scratch[j] * xb[j]
				}
			}
			out[r] = sum
		}
	}
	return out
}

func LoadQwen4MoeMTPSidecarGGUF(path string, baseCfg Config, embedLookup func(int) []float32, lmHead func([]float32) []float32) (*Qwen4MoeMTPHead, error) {
	if strings.TrimSpace(path) == "" {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: empty path")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: open %s: %w", path, err)
	}
	defer f.Close()

	sr := io.NewSectionReader(f, 0, 1<<60)
	var magic [4]byte
	if _, err := io.ReadFull(sr, magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "GGUF" {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: %s is not a GGUF file", path)
	}
	var version uint32
	var tensorCount, kvCount uint64
	if err := binary.Read(sr, binary.LittleEndian, &version); err != nil {
		return nil, err
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: unsupported GGUF version %d", version)
	}
	if err := binary.Read(sr, binary.LittleEndian, &tensorCount); err != nil {
		return nil, err
	}
	if err := binary.Read(sr, binary.LittleEndian, &kvCount); err != nil {
		return nil, err
	}
	meta := make(map[string]any, kvCount)
	alignment := int64(32)
	for i := uint64(0); i < kvCount; i++ {
		key, err := qwen4ReadGGUFString(sr)
		if err != nil {
			return nil, err
		}
		var vtype uint32
		if err := binary.Read(sr, binary.LittleEndian, &vtype); err != nil {
			return nil, err
		}
		val, err := readGGUFSidecarKV(sr, vtype)
		if err != nil {
			return nil, err
		}
		meta[key] = val
		if key == "general.alignment" {
			if a, ok := val.(uint32); ok && a > 0 {
				alignment = int64(a)
			}
		}
	}

	arch, _ := meta["general.architecture"].(string)
	archLower := strings.ToLower(strings.TrimSpace(arch))
	if archLower != "" && archLower != "qwen4exp" && archLower != "qwen4" && archLower != "qwen4moe" && archLower != "qwen4_moe" && archLower != "qwen4_moe_text" && archLower != "qwen4_mtp" && archLower != "qwen4exp_mtp" {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: incompatible architecture %q", arch)
	}
	prefix := archLower
	if prefix == "" {
		prefix = "qwen4moe"
	}
	blockCount := ggufKVInt(meta, prefix+".block_count", "qwen4moe.block_count", "qwen4_moe.block_count", "qwen4exp.block_count", "qwen4.block_count")
	if blockCount > 0 && blockCount != 1 {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: layer count %d != 1", blockCount)
	}
	hidden := ggufKVInt(meta, prefix+".embedding_length", "qwen4moe.embedding_length", "qwen4_moe.embedding_length", "qwen4exp.embedding_length", "qwen4.embedding_length")
	if hidden <= 0 {
		hidden = baseCfg.HiddenSize
	}
	if baseCfg.HiddenSize > 0 && hidden != baseCfg.HiddenSize {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: hidden_size %d != base %d", hidden, baseCfg.HiddenSize)
	}
	nHeads := ggufKVInt(meta, prefix+".attention.head_count", "qwen4moe.attention.head_count", "qwen4_moe.attention.head_count", "qwen4exp.attention.head_count", "qwen4.attention.head_count")
	if nHeads <= 0 {
		nHeads = baseCfg.NumHeads
	}
	if baseCfg.NumHeads > 0 && nHeads != baseCfg.NumHeads {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: head_count %d != base %d", nHeads, baseCfg.NumHeads)
	}
	nKVHeads := ggufKVInt(meta, prefix+".attention.head_count_kv", "qwen4moe.attention.head_count_kv", "qwen4_moe.attention.head_count_kv", "qwen4exp.attention.head_count_kv", "qwen4.attention.head_count_kv")
	if nKVHeads <= 0 {
		nKVHeads = baseCfg.NumKVHeads
	}
	if baseCfg.NumKVHeads > 0 && nKVHeads != baseCfg.NumKVHeads {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: head_count_kv %d != base %d", nKVHeads, baseCfg.NumKVHeads)
	}
	headDim := ggufKVInt(meta, prefix+".attention.key_length", "qwen4moe.attention.key_length", "qwen4_moe.attention.key_length", "qwen4exp.attention.key_length", "qwen4.attention.key_length")
	if headDim <= 0 {
		headDim = baseCfg.HeadDim
	}
	if headDim <= 0 && nHeads > 0 {
		headDim = hidden / nHeads
	}

	tensors := make(map[string]ggufSidecarTensor, tensorCount)
	for i := uint64(0); i < tensorCount; i++ {
		name, err := qwen4ReadGGUFString(sr)
		if err != nil {
			return nil, err
		}
		var nDims uint32
		if err := binary.Read(sr, binary.LittleEndian, &nDims); err != nil {
			return nil, err
		}
		dims := make([]uint64, nDims)
		for d := uint32(0); d < nDims; d++ {
			if err := binary.Read(sr, binary.LittleEndian, &dims[d]); err != nil {
				return nil, err
			}
		}
		var ttype uint32
		var relOff uint64
		if err := binary.Read(sr, binary.LittleEndian, &ttype); err != nil {
			return nil, err
		}
		if err := binary.Read(sr, binary.LittleEndian, &relOff); err != nil {
			return nil, err
		}
		tensors[name] = ggufSidecarTensor{name: name, dims: dims, ttype: ttype, relOffset: relOff}
	}
	headerEnd, err := sr.Seek(0, io.SeekCurrent)
	if err != nil {
		return nil, err
	}
	dataStart := ((headerEnd + alignment - 1) / alignment) * alignment

	loadAny := func(names ...string) ([]float32, ggufSidecarTensor, bool, error) {
		for _, n := range names {
			if info, ok := tensors[n]; ok {
				vals, derr := dequantSidecarTensorF32(f, dataStart, info)
				if derr != nil {
					return nil, ggufSidecarTensor{}, false, derr
				}
				return vals, info, true, nil
			}
		}
		return nil, ggufSidecarTensor{}, false, nil
	}

	preEmb, _, okEmb, err := loadAny("mtp.pre_fc_norm_embedding.weight", "mtp.enorm.weight", "blk.0.nextn.enorm.weight", "nextn.enorm.weight")
	if err != nil {
		return nil, err
	}
	preHid, _, okHid, err := loadAny("mtp.pre_fc_norm_hidden.weight", "mtp.hnorm.weight", "blk.0.nextn.hnorm.weight", "nextn.hnorm.weight")
	if err != nil {
		return nil, err
	}
	fusedFC, _, okFC, err := loadAny("mtp.fc.weight", "mtp.eh_proj.weight", "blk.0.nextn.eh_proj.weight", "nextn.eh_proj.weight")
	if err != nil {
		return nil, err
	}
	if !okEmb || !okHid || !okFC {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: missing required pre-FC tensors in %s", path)
	}
	inNorm, _, _, err := loadAny("mtp.layers.0.input_layernorm.weight", "blk.0.attn_norm.weight", "blk.0.hc_attn_norm.weight")
	if err != nil {
		return nil, err
	}
	if len(inNorm) > hidden && hidden > 0 {
		inNorm = inNorm[:hidden]
	}
	postNorm, _, _, err := loadAny("mtp.layers.0.post_attention_layernorm.weight", "blk.0.post_attention_norm.weight", "blk.0.ffn_norm.weight", "blk.0.hc_ffn_norm.weight")
	if err != nil {
		return nil, err
	}
	if len(postNorm) > hidden && hidden > 0 {
		postNorm = postNorm[:hidden]
	}
	finalNorm, _, _, err := loadAny("mtp.norm.weight", "blk.0.nextn.shared_head_norm.weight", "nextn.shared_head_norm.weight", "output_norm.weight")
	if err != nil {
		return nil, err
	}
	qFullDim := nHeads * headDim
	kvDim := nKVHeads * headDim
	var qProj, kProj, vProj []float32
	var qInfo ggufSidecarTensor
	var okQ, okK, okV bool
	outputGate := false
	qkvProj, qkvInfo, okQKV, err := loadAny("blk.0.attn_qkv.weight", "mtp.layers.0.self_attn.qkv_proj.weight")
	if err != nil {
		return nil, err
	}
	if okQKV {
		qOut := qFullDim
		if (len(qkvInfo.dims) == 2 && int(qkvInfo.dims[1]) == 2*qFullDim+2*kvDim) || len(qkvProj) == (2*qFullDim+2*kvDim)*hidden {
			outputGate = true
			qOut = 2 * qFullDim
		}
		if len(qkvProj) < (qOut+2*kvDim)*hidden {
			return nil, fmt.Errorf("qwen4moe mtp sidecar: fused attn_qkv len %d < %d in %s", len(qkvProj), (qOut+2*kvDim)*hidden, path)
		}
		qProj = qkvProj[:qOut*hidden]
		kProj = qkvProj[qOut*hidden : (qOut+kvDim)*hidden]
		vProj = qkvProj[(qOut+kvDim)*hidden : (qOut+2*kvDim)*hidden]
		okQ, okK, okV = true, true, true
	} else {
		qProj, qInfo, okQ, err = loadAny("mtp.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight")
		if err != nil {
			return nil, err
		}
		kProj, _, okK, err = loadAny("mtp.layers.0.self_attn.k_proj.weight", "blk.0.attn_k.weight")
		if err != nil {
			return nil, err
		}
		vProj, _, okV, err = loadAny("mtp.layers.0.self_attn.v_proj.weight", "blk.0.attn_v.weight")
		if err != nil {
			return nil, err
		}
		if (len(qInfo.dims) == 2 && int(qInfo.dims[1]) == 2*qFullDim) || len(qProj) == 2*qFullDim*hidden {
			outputGate = true
		}
	}
	oProj, _, okO, err := loadAny("mtp.layers.0.self_attn.o_proj.weight", "blk.0.attn_output.weight")
	if err != nil {
		return nil, err
	}
	if !okQ || !okK || !okV || !okO {
		return nil, fmt.Errorf("qwen4moe mtp sidecar: missing Q/K/V/O attention tensors in %s", path)
	}
	qNorm, _, _, err := loadAny("mtp.layers.0.self_attn.q_norm.weight", "blk.0.attn_q_norm.weight")
	if err != nil {
		return nil, err
	}
	kNorm, _, _, err := loadAny("mtp.layers.0.self_attn.k_norm.weight", "blk.0.attn_k_norm.weight")
	if err != nil {
		return nil, err
	}
	denseGate, _, _, err := loadAny("mtp.layers.0.mlp.gate_proj.weight", "blk.0.ffn_gate.weight")
	if err != nil {
		return nil, err
	}
	denseUp, _, _, err := loadAny("mtp.layers.0.mlp.up_proj.weight", "blk.0.ffn_up.weight")
	if err != nil {
		return nil, err
	}
	denseDown, _, _, err := loadAny("mtp.layers.0.mlp.down_proj.weight", "blk.0.ffn_down.weight")
	if err != nil {
		return nil, err
	}

	var moe *Qwen4MoeMoELayerParams
	moeGate, moeGateInfo, okMoEGate, err := loadAny("blk.0.ffn_gate_inp.weight", "mtp.layers.0.mlp.gate.weight")
	if err != nil {
		return nil, err
	}
	if okMoEGate {
		nExp := ggufKVInt(meta, prefix+".expert_count", "qwen4moe.expert_count", "qwen4_moe.expert_count", "qwen4exp.expert_count", "qwen4.expert_count")
		if nExp <= 0 && len(moeGateInfo.dims) == 2 {
			nExp = int(moeGateInfo.dims[1])
		}
		if nExp <= 0 {
			nExp = baseCfg.NumExperts
		}
		topK := ggufKVInt(meta, prefix+".expert_used_count", "qwen4moe.expert_used_count", "qwen4_moe.expert_used_count", "qwen4exp.expert_used_count", "qwen4.expert_used_count")
		if topK <= 0 {
			topK = baseCfg.NumExpertsPerTok
		}
		if topK <= 0 {
			topK = 8
		}
		downInfo, hasDown := tensors["blk.0.ffn_down_exps.weight"]
		if !hasDown || len(downInfo.dims) != 3 {
			return nil, fmt.Errorf("qwen4moe mtp sidecar: missing blk.0.ffn_down_exps.weight in %s", path)
		}
		moeInter := int(downInfo.dims[0])
		if nExp <= 0 {
			nExp = int(downInfo.dims[2])
		}
		downMat, err := loadSidecarQuantMat(f, dataStart, downInfo, moeInter, hidden, nExp)
		if err != nil {
			return nil, err
		}
		var gateUpMat, gateMat, upMat *qwen4SidecarQuantMat
		if guInfo, ok := tensors["blk.0.ffn_gate_up_exps.weight"]; ok && len(guInfo.dims) == 3 {
			gateUpMat, err = loadSidecarQuantMat(f, dataStart, guInfo, hidden, 2*moeInter, nExp)
			if err != nil {
				return nil, err
			}
		} else {
			gInfo, okG := tensors["blk.0.ffn_gate_exps.weight"]
			uInfo, okU := tensors["blk.0.ffn_up_exps.weight"]
			if !okG || !okU {
				return nil, fmt.Errorf("qwen4moe mtp sidecar: missing MoE gate/up expert tensors in %s", path)
			}
			gateMat, err = loadSidecarQuantMat(f, dataStart, gInfo, hidden, moeInter, nExp)
			if err != nil {
				return nil, err
			}
			upMat, err = loadSidecarQuantMat(f, dataStart, uInfo, hidden, moeInter, nExp)
			if err != nil {
				return nil, err
			}
		}
		shGate, _, _, err := loadAny("blk.0.ffn_gate_shexp.weight")
		if err != nil {
			return nil, err
		}
		shUp, _, _, err := loadAny("blk.0.ffn_up_shexp.weight")
		if err != nil {
			return nil, err
		}
		shDown, _, _, err := loadAny("blk.0.ffn_down_shexp.weight")
		if err != nil {
			return nil, err
		}
		shGateInp, _, _, err := loadAny("blk.0.ffn_gate_inp_shexp.weight")
		if err != nil {
			return nil, err
		}
		shInter := 0
		if len(shGate) > 0 && hidden > 0 {
			shInter = len(shGate) / hidden
		}
		runOneExpert := func(eid int, x []float32) []float32 {
			mid := make([]float32, moeInter)
			if gateUpMat != nil {
				gu := gateUpMat.matVec(eid, x)
				for i := 0; i < moeInter; i++ {
					mid[i] = silu(gu[i]) * gu[moeInter+i]
				}
			} else {
				g := gateMat.matVec(eid, x)
				u := upMat.matVec(eid, x)
				for i := 0; i < moeInter; i++ {
					mid[i] = silu(g[i]) * u[i]
				}
			}
			return downMat.matVec(eid, mid)
		}
		normTopK := true
		if baseCfg.NumExperts > 0 {
			normTopK = baseCfg.NormTopKProb || baseCfg.IsQwen4Family()
		}
		moe = &Qwen4MoeMoELayerParams{
			HiddenSize:    hidden,
			NumExperts:    nExp,
			TopK:          topK,
			MoEInter:      moeInter,
			SharedInter:   shInter,
			NormTopKProb:  normTopK,
			Gate:          moeGate,
			SharedGate:    shGate,
			SharedUp:      shUp,
			SharedDown:    shDown,
			SharedGateInp: shGateInp,
			RunExpert:     runOneExpert,
			RunLayerExperts: func(route Qwen4MoeRouteDecision, x []float32) ([]float32, bool) {
				k := len(route.ExpertIDs)
				if k == 0 {
					return make([]float32, hidden), true
				}
				partials := make([][]float32, k)
				if k > 1 {
					var wg sync.WaitGroup
					wg.Add(k)
					for idx := 0; idx < k; idx++ {
						i := idx
						go func() {
							defer wg.Done()
							partials[i] = runOneExpert(route.ExpertIDs[i], x)
						}()
					}
					wg.Wait()
				} else {
					partials[0] = runOneExpert(route.ExpertIDs[0], x)
				}
				acc := make([]float32, hidden)
				for i, eo := range partials {
					w := route.Weights[i]
					for d := range acc {
						if d < len(eo) {
							acc[d] += w * eo[d]
						}
					}
				}
				return acc, true
			},
		}
	}

	if lmHead == nil {
		for _, shName := range []string{"blk.0.nextn.shared_head.weight", "nextn.shared_head.weight", "output.weight"} {
			if shInfo, ok := tensors[shName]; ok && len(shInfo.dims) == 2 && int(shInfo.dims[0]) == hidden {
				shMat, serr := loadSidecarQuantMat(f, dataStart, shInfo, hidden, int(shInfo.dims[1]), 1)
				if serr != nil {
					return nil, serr
				}
				lmHead = func(h []float32) []float32 {
					return shMat.matVec(0, h)
				}
				break
			}
		}
	}

	eps := float32(ggufKVFloat(meta, prefix+".attention.layer_norm_rms_epsilon", "qwen4moe.attention.layer_norm_rms_epsilon", "qwen4_moe.attention.layer_norm_rms_epsilon", "qwen4exp.attention.layer_norm_rms_epsilon"))
	if eps <= 0 {
		eps = float32(baseCfg.RMSNormEps)
	}
	if eps <= 0 {
		eps = 1e-6
	}
	ropeTheta := ggufKVFloat(meta, prefix+".rope.freq_base", "qwen4moe.rope.freq_base", "qwen4_moe.rope.freq_base", "qwen4exp.rope.freq_base")
	if ropeTheta <= 0 {
		ropeTheta = baseCfg.RopeTheta
	}
	if ropeTheta <= 0 {
		ropeTheta = 10000000
	}
	prf := baseCfg.PartialRotaryFactor
	if prf <= 0 {
		prf = 0.25
	}
	ropeSec := [3]int{11, 11, 10}
	if baseCfg.Qwen4Exp != nil && len(baseCfg.Qwen4Exp.RopeSections) >= 3 {
		ropeSec = [3]int{baseCfg.Qwen4Exp.RopeSections[0], baseCfg.Qwen4Exp.RopeSections[1], baseCfg.Qwen4Exp.RopeSections[2]}
	}
	denseInter := 0
	if len(denseGate) > 0 && hidden > 0 {
		denseInter = len(denseGate) / hidden
	}
	qsa := &Qwen4MoeQSALayerParams{
		HiddenSize:        hidden,
		NumHeads:          nHeads,
		NumKVHeads:        nKVHeads,
		HeadDim:           headDim,
		Eps:               eps,
		NormGain1p:        baseCfg.NormGain1p,
		OutputGateSigmoid: outputGate,
		MRoPE: Qwen4MoeMRoPEConfig{
			HeadDim:             headDim,
			PartialRotaryFactor: prf,
			RopeTheta:           ropeTheta,
			MRoPESection:        ropeSec,
			Interleaved:         true,
		},
		QProj: qProj,
		KProj: kProj,
		VProj: vProj,
		OProj: oProj,
		QNorm: qNorm,
		KNorm: kNorm,
	}

	return &Qwen4MoeMTPHead{
		Params: &Qwen4MoeMTPParams{
			HiddenSize:      hidden,
			HCCount:         1,
			Eps:             eps,
			NormGain1p:      baseCfg.NormGain1p,
			PreFCNormEmbed:  preEmb,
			PreFCNormHidden: preHid,
			Layer: Qwen4MoeLayerParams{
				Kind: "full_attention",
				QSA:  qsa,
				MoE:  moe,
			},
		},
		HiddenSize:      hidden,
		HCCount:         1,
		VocabSize:       baseCfg.VocabSize,
		Eps:             eps,
		NormGain1p:      baseCfg.NormGain1p,
		SingleStream:    true,
		PreFCNormEmbed:  preEmb,
		PreFCNormHidden: preHid,
		FusedFC:         fusedFC,
		InputNorm:       inNorm,
		PostAttnNorm:    postNorm,
		FinalNorm:       finalNorm,
		DenseInter:      denseInter,
		DenseGate:       denseGate,
		DenseUp:         denseUp,
		DenseDown:       denseDown,
		EmbedLookup:     embedLookup,
		LMHead:          lmHead,
		MTPQSA:          NewQwen4MoeQSALayerState(),
		ForwardPath:     "qwen4moe/mtp-sidecar-gguf",
		SidecarPath:     filepath.Clean(path),
	}, nil
}
