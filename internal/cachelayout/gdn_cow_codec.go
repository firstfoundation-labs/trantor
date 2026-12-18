package cachelayout

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
)

const (
	GDNCodecVersion         uint32 = 1
	GDNCodecHeaderSize             = 16
	gdnCodecLayerHeaderSize        = 12
)

var (
	gdnCodecMagic      = [4]byte{'G', 'D', 'N', '1'}
	ErrGDNCodecCorrupt = errors.New("cachelayout: GDN state disk codec payload corrupt")
)

func EncodedGDNStateSize(layers []GDNLayerView) int {
	size := GDNCodecHeaderSize
	for _, l := range layers {
		size += gdnCodecLayerHeaderSize + (len(l.Conv)+len(l.Recurrent))*4
	}
	return size
}

func EncodeGDNState(layers []GDNLayerView) ([]byte, error) {
	return EncodeGDNStateTo(nil, layers)
}

func EncodeGDNStateTo(dst []byte, layers []GDNLayerView) ([]byte, error) {
	totalSize := EncodedGDNStateSize(layers)
	if cap(dst) < totalSize {
		dst = make([]byte, totalSize)
	} else {
		dst = dst[:totalSize]
	}

	copy(dst[0:4], gdnCodecMagic[:])
	binary.LittleEndian.PutUint32(dst[4:8], GDNCodecVersion)
	binary.LittleEndian.PutUint32(dst[8:12], uint32(len(layers)))

	off := GDNCodecHeaderSize
	for _, l := range layers {
		binary.LittleEndian.PutUint32(dst[off:off+4], uint32(int32(l.Layer)))
		binary.LittleEndian.PutUint32(dst[off+4:off+8], uint32(len(l.Conv)))
		binary.LittleEndian.PutUint32(dst[off+8:off+12], uint32(len(l.Recurrent)))
		off += gdnCodecLayerHeaderSize

		for _, v := range l.Conv {
			binary.LittleEndian.PutUint32(dst[off:off+4], math.Float32bits(v))
			off += 4
		}
		for _, v := range l.Recurrent {
			binary.LittleEndian.PutUint32(dst[off:off+4], math.Float32bits(v))
			off += 4
		}
	}

	checksum := crc32.ChecksumIEEE(dst[GDNCodecHeaderSize:])
	binary.LittleEndian.PutUint32(dst[12:16], checksum)
	return dst, nil
}

func DecodeGDNState(data []byte) ([]GDNLayerView, error) {
	if len(data) < GDNCodecHeaderSize {
		return nil, fmt.Errorf("%w: truncated header (%d bytes)", ErrGDNCodecCorrupt, len(data))
	}
	if data[0] != gdnCodecMagic[0] || data[1] != gdnCodecMagic[1] || data[2] != gdnCodecMagic[2] || data[3] != gdnCodecMagic[3] {
		return nil, fmt.Errorf("%w: invalid magic", ErrGDNCodecCorrupt)
	}
	version := binary.LittleEndian.Uint32(data[4:8])
	if version != GDNCodecVersion {
		return nil, fmt.Errorf("%w: unsupported version %d", ErrGDNCodecCorrupt, version)
	}
	layerCount := int(binary.LittleEndian.Uint32(data[8:12]))
	wantCRC := binary.LittleEndian.Uint32(data[12:16])
	gotCRC := crc32.ChecksumIEEE(data[GDNCodecHeaderSize:])
	if gotCRC != wantCRC {
		return nil, fmt.Errorf("%w: crc32 mismatch (want 0x%08x, got 0x%08x)", ErrGDNCodecCorrupt, wantCRC, gotCRC)
	}

	off := GDNCodecHeaderSize
	totalFloats := 0
	for i := 0; i < layerCount; i++ {
		if off+gdnCodecLayerHeaderSize > len(data) {
			return nil, fmt.Errorf("%w: truncated layer %d header", ErrGDNCodecCorrupt, i)
		}
		cLen := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		rLen := int(binary.LittleEndian.Uint32(data[off+8 : off+12]))
		off += gdnCodecLayerHeaderSize
		payloadBytes := (cLen + rLen) * 4
		if payloadBytes < 0 || off+payloadBytes > len(data) {
			return nil, fmt.Errorf("%w: truncated layer %d payload", ErrGDNCodecCorrupt, i)
		}
		totalFloats += cLen + rLen
		off += payloadBytes
	}
	if off != len(data) {
		return nil, fmt.Errorf("%w: trailing bytes (%d unread)", ErrGDNCodecCorrupt, len(data)-off)
	}

	if layerCount == 0 {
		return nil, nil
	}

	backing := make([]float32, totalFloats)
	out := make([]GDNLayerView, layerCount)
	off = GDNCodecHeaderSize
	fOff := 0
	for i := 0; i < layerCount; i++ {
		layerID := int(int32(binary.LittleEndian.Uint32(data[off : off+4])))
		cLen := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		rLen := int(binary.LittleEndian.Uint32(data[off+8 : off+12]))
		off += gdnCodecLayerHeaderSize

		var conv, rec []float32
		if cLen > 0 {
			conv = backing[fOff : fOff+cLen : fOff+cLen]
			for j := 0; j < cLen; j++ {
				conv[j] = math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
				off += 4
			}
			fOff += cLen
		}
		if rLen > 0 {
			rec = backing[fOff : fOff+rLen : fOff+rLen]
			for j := 0; j < rLen; j++ {
				rec[j] = math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
				off += 4
			}
			fOff += rLen
		}
		out[i] = GDNLayerView{
			Layer:     layerID,
			Conv:      conv,
			Recurrent: rec,
		}
	}
	return out, nil
}

func (p *GDNStatePool) EncodeHandle(h GDNStateHandle) ([]byte, error) {
	return p.EncodeHandleTo(nil, h)
}

func (p *GDNStatePool) EncodeHandleTo(dst []byte, h GDNStateHandle) ([]byte, error) {
	p.mu.RLock()
	slot, _, err := p.resolveLocked(h)
	if err != nil {
		p.mu.RUnlock()
		return nil, err
	}
	out, encErr := EncodeGDNStateTo(dst, slot.readViews)
	p.mu.RUnlock()
	return out, encErr
}

func (p *GDNStatePool) DecodeToHandle(data []byte) (GDNStateHandle, error) {
	if len(data) < GDNCodecHeaderSize {
		return InvalidGDNStateHandle, fmt.Errorf("%w: truncated header (%d bytes)", ErrGDNCodecCorrupt, len(data))
	}
	if data[0] != gdnCodecMagic[0] || data[1] != gdnCodecMagic[1] || data[2] != gdnCodecMagic[2] || data[3] != gdnCodecMagic[3] {
		return InvalidGDNStateHandle, fmt.Errorf("%w: invalid magic", ErrGDNCodecCorrupt)
	}
	version := binary.LittleEndian.Uint32(data[4:8])
	if version != GDNCodecVersion {
		return InvalidGDNStateHandle, fmt.Errorf("%w: unsupported version %d", ErrGDNCodecCorrupt, version)
	}
	layerCount := int(binary.LittleEndian.Uint32(data[8:12]))
	wantCRC := binary.LittleEndian.Uint32(data[12:16])
	gotCRC := crc32.ChecksumIEEE(data[GDNCodecHeaderSize:])
	if gotCRC != wantCRC {
		return InvalidGDNStateHandle, fmt.Errorf("%w: crc32 mismatch (want 0x%08x, got 0x%08x)", ErrGDNCodecCorrupt, wantCRC, gotCRC)
	}

	off := GDNCodecHeaderSize
	totalFloats := 0
	for i := 0; i < layerCount; i++ {
		if off+gdnCodecLayerHeaderSize > len(data) {
			return InvalidGDNStateHandle, fmt.Errorf("%w: truncated layer %d header", ErrGDNCodecCorrupt, i)
		}
		cLen := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		rLen := int(binary.LittleEndian.Uint32(data[off+8 : off+12]))
		off += gdnCodecLayerHeaderSize
		payloadBytes := (cLen + rLen) * 4
		if payloadBytes < 0 || off+payloadBytes > len(data) {
			return InvalidGDNStateHandle, fmt.Errorf("%w: truncated layer %d payload", ErrGDNCodecCorrupt, i)
		}
		totalFloats += cLen + rLen
		off += payloadBytes
	}
	if off != len(data) {
		return InvalidGDNStateHandle, fmt.Errorf("%w: trailing bytes (%d unread)", ErrGDNCodecCorrupt, len(data)-off)
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	slot, idx := p.allocSlotLocked()
	if cap(slot.data) < totalFloats {
		slot.data = make([]float32, totalFloats)
	} else {
		slot.data = slot.data[:totalFloats]
	}
	if cap(slot.spans) < layerCount {
		slot.spans = make([]gdnLayerSpan, layerCount)
	} else {
		slot.spans = slot.spans[:layerCount]
	}
	if cap(slot.readViews) < layerCount {
		slot.readViews = make([]GDNLayerView, layerCount)
	} else {
		slot.readViews = slot.readViews[:layerCount]
	}
	if layerCount > 8 {
		if slot.layerMap == nil {
			slot.layerMap = make(map[int]int, layerCount)
		} else {
			clear(slot.layerMap)
		}
	} else if slot.layerMap != nil {
		clear(slot.layerMap)
	}

	off = GDNCodecHeaderSize
	fOff := 0
	for i := 0; i < layerCount; i++ {
		layerID := int(int32(binary.LittleEndian.Uint32(data[off : off+4])))
		cLen := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		rLen := int(binary.LittleEndian.Uint32(data[off+8 : off+12]))
		off += gdnCodecLayerHeaderSize

		cOff := fOff
		var conv, rec []float32
		if cLen > 0 {
			conv = slot.data[cOff : cOff+cLen : cOff+cLen]
			for j := 0; j < cLen; j++ {
				conv[j] = math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
				off += 4
			}
			fOff += cLen
		}
		rOff := fOff
		if rLen > 0 {
			rec = slot.data[rOff : rOff+rLen : rOff+rLen]
			for j := 0; j < rLen; j++ {
				rec[j] = math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
				off += 4
			}
			fOff += rLen
		}
		slot.spans[i] = gdnLayerSpan{
			layer:   layerID,
			convOff: cOff,
			convLen: cLen,
			recOff:  rOff,
			recLen:  rLen,
		}
		slot.readViews[i] = GDNLayerView{
			Layer:     layerID,
			Conv:      conv,
			Recurrent: rec,
		}
		if slot.layerMap != nil && layerCount > 8 {
			slot.layerMap[layerID] = i
		}
	}

	slot.byteSize = int64(totalFloats * 4)
	p.totalPhysicalBytes += slot.byteSize
	p.totalLogicalBytes.Add(slot.byteSize)
	return makeGDNStateHandle(idx, slot.gen), nil
}
