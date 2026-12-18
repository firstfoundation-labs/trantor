// MIT-compatible adaptation of HostMemoryLink batch primitives from
// MiniMax-AI/MFlashKV@839b4521682330b5d88a4cdbbef593831fce250f
// (include/mflashkv/batch.hpp:15-40, src/cuda/batch_kernels.cu:30-158, src/cuda/local.cuh:32-40).
package compute

import (
	"errors"
	"fmt"
	"sync/atomic"
)

const IoLinkPageBytes = 4096

type IoLinkCode uint32

const (
	IoCodeSuccess        IoLinkCode = 0
	IoCodeNotCompleted   IoLinkCode = 1
	IoCodeTransportError IoLinkCode = 2
)

type IoLinkStatus struct {
	Code IoLinkCode
	_    [60]byte
}

type IoLinkRequest struct {
	BlockID uint64
	Address []byte
	LKey    uint32
	Flags   uint32
}

type IoLinkRequestView struct {
	Items    []IoLinkRequest
	Count    uint32
	Capacity uint32
}

type IoLinkBatch struct {
	View         IoLinkRequestView
	Statuses     []IoLinkStatus
	IsWrite      bool
	Submitted    bool
	Finished     bool
	FenceApplied bool
}

func NewIoLinkBatch(capacity int, isWrite bool) *IoLinkBatch {
	if capacity < 0 {
		capacity = 0
	}
	return &IoLinkBatch{
		View: IoLinkRequestView{
			Items:    make([]IoLinkRequest, 0, capacity),
			Capacity: uint32(capacity),
		},
		Statuses: make([]IoLinkStatus, capacity),
		IsWrite:  isWrite,
	}
}

func (b *IoLinkBatch) Add(req IoLinkRequest) error {
	if b == nil {
		return errors.New("cuda iolink: nil batch")
	}
	if b.View.Count >= b.View.Capacity {
		return fmt.Errorf("cuda iolink: batch capacity %d exceeded", b.View.Capacity)
	}
	b.View.Items = append(b.View.Items, req)
	b.View.Count++
	return nil
}

func (b *IoLinkBatch) markAllNotCompleted() {
	for i := range b.Statuses {
		b.Statuses[i].Code = IoCodeNotCompleted
	}
}

func PreHopperFenceRequired(sm int) bool {
	return sm < 90
}

type HostMemoryIoLink struct {
	Blocks     [][]byte
	BlockCount uint64
	SM         int
}

func NewHostMemoryIoLink(blocks [][]byte, sm int) *HostMemoryIoLink {
	return &HostMemoryIoLink{
		Blocks:     blocks,
		BlockCount: uint64(len(blocks)),
		SM:         sm,
	}
}

func (l *HostMemoryIoLink) SubmitBatch(batch *IoLinkBatch) error {
	if l == nil || batch == nil {
		return errors.New("cuda iolink: nil link or batch")
	}
	batch.Submitted = false
	batch.Finished = false
	batch.FenceApplied = false

	n := batch.View.Count
	if n > batch.View.Capacity || int(n) > len(batch.View.Items) || int(n) > len(batch.Statuses) {
		batch.markAllNotCompleted()
		return fmt.Errorf("cuda iolink: batch count %d exceeds capacity %d", n, batch.View.Capacity)
	}
	for i := uint32(0); i < n; i++ {
		req := batch.View.Items[i]
		if req.BlockID >= l.BlockCount {
			batch.markAllNotCompleted()
			return fmt.Errorf("cuda iolink: block_id %d out of range [0, %d)", req.BlockID, l.BlockCount)
		}
		if len(req.Address) < IoLinkPageBytes || len(l.Blocks[req.BlockID]) < IoLinkPageBytes {
			batch.markAllNotCompleted()
			return fmt.Errorf("cuda iolink: request %d buffer smaller than %d bytes", i, IoLinkPageBytes)
		}
	}

	batch.Submitted = true
	return nil
}

func (l *HostMemoryIoLink) FinishBatch(batch *IoLinkBatch) error {
	if l == nil || batch == nil {
		return errors.New("cuda iolink: nil link or batch")
	}
	if !batch.Submitted {
		batch.markAllNotCompleted()
		return errors.New("cuda iolink: FinishBatch called before SubmitBatch")
	}

	n := batch.View.Count
	for i := uint32(0); i < n; i++ {
		req := batch.View.Items[i]
		blk := l.Blocks[req.BlockID][:IoLinkPageBytes]
		hostBuf := req.Address[:IoLinkPageBytes]
		if batch.IsWrite {
			copy(hostBuf, blk)
		} else {
			copy(blk, hostBuf)
		}
	}

	if batch.IsWrite || PreHopperFenceRequired(l.SM) {
		atomic.AddUint64(&iolinkFenceSeq, 1)
		batch.FenceApplied = true
	}

	for i := uint32(0); i < n; i++ {
		batch.Statuses[i].Code = IoCodeSuccess
	}
	batch.Finished = true
	return nil
}

var iolinkFenceSeq uint64
