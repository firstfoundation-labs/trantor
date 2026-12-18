package kvmmu

import (
	"errors"
	"sync"
	"sync/atomic"
)

var (
	ErrNilRecurrentHandle = errors.New("kvmmu: nil or released RecurrentCOWHandle")
	ErrTilePayloadSize    = errors.New("kvmmu: recurrent tile payload size does not match layout")
)

type recurrentCOWBuffer struct {
	refs atomic.Int64
	data []byte
}

type RecurrentCOWHandle struct {
	mu   sync.Mutex
	tile RecurrentStateTile
	buf  *recurrentCOWBuffer
}

func NewRecurrentCOWHandle(tile RecurrentStateTile, initial []byte) (*RecurrentCOWHandle, error) {
	if tile.Layout.Bytes <= 0 {
		return nil, ErrNonPositiveGeometry
	}
	if len(initial) > 0 && int64(len(initial)) != tile.Layout.Bytes {
		return nil, ErrTilePayloadSize
	}
	buf := make([]byte, tile.Layout.Bytes)
	if len(initial) > 0 {
		copy(buf, initial)
	}
	b := &recurrentCOWBuffer{data: buf}
	b.refs.Store(1)
	return &RecurrentCOWHandle{tile: tile, buf: b}, nil
}

func (h *RecurrentCOWHandle) Tile() RecurrentStateTile {
	if h == nil {
		return RecurrentStateTile{}
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.tile
}

func (h *RecurrentCOWHandle) RefCount() int64 {
	if h == nil {
		return 0
	}
	h.mu.Lock()
	b := h.buf
	h.mu.Unlock()
	if b == nil {
		return 0
	}
	return b.refs.Load()
}

func (h *RecurrentCOWHandle) Fork() (*RecurrentCOWHandle, error) {
	if h == nil {
		return nil, ErrNilRecurrentHandle
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.buf == nil {
		return nil, ErrNilRecurrentHandle
	}
	h.buf.refs.Add(1)
	return &RecurrentCOWHandle{
		tile: h.tile,
		buf:  h.buf,
	}, nil
}

func (h *RecurrentCOWHandle) ReadBytes() ([]byte, error) {
	if h == nil {
		return nil, ErrNilRecurrentHandle
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.buf == nil {
		return nil, ErrNilRecurrentHandle
	}
	out := make([]byte, len(h.buf.data))
	copy(out, h.buf.data)
	return out, nil
}

func (h *RecurrentCOWHandle) SharesBuffer(other *RecurrentCOWHandle) bool {
	if h == nil || other == nil {
		return false
	}
	if h == other {
		h.mu.Lock()
		ok := h.buf != nil
		h.mu.Unlock()
		return ok
	}
	h.mu.Lock()
	b1 := h.buf
	h.mu.Unlock()
	other.mu.Lock()
	b2 := other.buf
	other.mu.Unlock()
	return b1 != nil && b1 == b2
}

func (h *RecurrentCOWHandle) Mutate(fn func(buf []byte) error) error {
	if h == nil {
		return ErrNilRecurrentHandle
	}
	if fn == nil {
		return nil
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.buf == nil {
		return ErrNilRecurrentHandle
	}
	staging := make([]byte, len(h.buf.data))
	copy(staging, h.buf.data)
	if err := fn(staging); err != nil {
		return err
	}
	if h.buf.refs.Load() == 1 {
		copy(h.buf.data, staging)
		return nil
	}
	old := h.buf
	next := &recurrentCOWBuffer{data: staging}
	next.refs.Store(1)
	h.buf = next
	old.refs.Add(-1)
	return nil
}

func (h *RecurrentCOWHandle) Release() {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.buf == nil {
		return
	}
	h.buf.refs.Add(-1)
	h.buf = nil
}
