package compute

import (
	"fmt"
	"unsafe"
)

type metalCloneSource struct {
	ptr   unsafe.Pointer
	bytes int
	class MemoryClass
	isQ2  bool
}

type metalCloneOps struct {
	alloc   func(bytes int, class MemoryClass, site string) (unsafe.Pointer, error)
	copyD2D func(dst, src unsafe.Pointer, bytes int) error
	free    func(ptr unsafe.Pointer)
}

func cloneMetalTensorCore(
	be Backend,
	t Tensor,
	src metalCloneSource,
	live bool,
	ops metalCloneOps,
	wrap func(ptr unsafe.Pointer, bytes int, class MemoryClass) Buffer,
) (Tensor, error) {
	if !live {
		return Tensor{}, fmt.Errorf("metal: CloneTensor requires a live metal tensor")
	}
	if src.isQ2 {
		return Tensor{}, fmt.Errorf("metal: CloneTensor does not support resident Q2_0 weights")
	}
	if src.ptr == nil {
		return Tensor{}, fmt.Errorf("metal: CloneTensor requires a live metal tensor")
	}
	if src.bytes <= 0 {
		return Tensor{}, fmt.Errorf("metal: CloneTensor invalid allocation size %d", src.bytes)
	}
	class := src.class
	if class == "" {
		class = MemoryUnknown
	}
	site := "metal-tensor-clone " + shapeText(t.Shape)
	dstPtr, err := ops.alloc(src.bytes, class, site)
	if err != nil {
		return Tensor{}, err
	}
	if dstPtr == nil {
		return Tensor{}, &DeviceAllocError{Bytes: src.bytes, Site: site, Class: class}
	}
	committed := false
	defer func() {
		if !committed && dstPtr != nil && ops.free != nil {
			ops.free(dstPtr)
		}
	}()
	if err := ops.copyD2D(dstPtr, src.ptr, src.bytes); err != nil {
		return Tensor{}, err
	}
	committed = true
	out := t
	out.be = be
	out.Shape = append([]int(nil), t.Shape...)
	out.Quant = cloneQuantSpec(t.Quant)
	out.buf = wrap(dstPtr, src.bytes, class)
	return out, nil
}
