//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
int fcuda_vmm_transient_available(void);
int fcuda_vmm_slab_create_transient(size_t bytes, void **base_ptr, int *export_fd, void **upload_out);
int fcuda_vmm_transient_h2d_copy(void *upload_handle, void *dst_device, const void *src_host, size_t bytes);
int fcuda_vmm_slab_detach_transient(void *upload_handle, void *base_ptr, size_t bytes);
*/
import "C"
import (
	"fmt"
	"sync"
	"unsafe"
)

func init() {
	transientCUDAVMMBackendFactory = newTransientCUDAVMMBackend
}

func (c *cudaBackend) VMMAvailable() bool {
	return C.fcuda_vmm_available() != 0
}

func (c *cudaBackend) VMMGranularity() int64 {
	return int64(C.fcuda_vmm_granularity())
}

func (c *cudaBackend) CreateVMMSlab(bytes int64) (unsafe.Pointer, int64, int, error) {
	if bytes <= 0 {
		return nil, 0, -1, fmt.Errorf("vmm slab: invalid size %d", bytes)
	}
	gran := int64(C.fcuda_vmm_granularity())
	if gran <= 0 {
		return nil, 0, -1, fmt.Errorf("vmm slab: unavailable on this CUDA driver/platform")
	}
	aligned := ((bytes + gran - 1) / gran) * gran
	var base unsafe.Pointer
	var fd C.int
	if rc := int(C.fcuda_vmm_slab_create(C.size_t(aligned), &base, &fd)); rc != 0 {
		return nil, 0, -1, fmt.Errorf("vmm slab create (%d bytes): error %d", aligned, rc)
	}
	return base, aligned, int(fd), nil
}

func (c *cudaBackend) ImportVMMSlab(exportFD int, alignedBytes int64) (unsafe.Pointer, error) {
	if exportFD < 0 || alignedBytes <= 0 {
		return nil, fmt.Errorf("vmm slab import: invalid fd=%d bytes=%d", exportFD, alignedBytes)
	}
	var base unsafe.Pointer
	if rc := int(C.fcuda_vmm_slab_import(C.int(exportFD), C.size_t(alignedBytes), &base)); rc != 0 {
		return nil, fmt.Errorf("vmm slab import (fd=%d, %d bytes): error %d", exportFD, alignedBytes, rc)
	}
	return base, nil
}

func (c *cudaBackend) ReleaseVMMSlab(base unsafe.Pointer, alignedBytes int64) error {
	if base == nil || alignedBytes <= 0 {
		return nil
	}
	if rc := int(C.fcuda_vmm_slab_release(base, C.size_t(alignedBytes))); rc != 0 {
		return fmt.Errorf("vmm slab release (%d bytes): error %d", alignedBytes, rc)
	}
	return nil
}

func (c *cudaBackend) SetVMMSlabReadOnly(base unsafe.Pointer, alignedBytes int64) error {
	if base == nil || alignedBytes <= 0 {
		return fmt.Errorf("vmm slab set-readonly: invalid ptr/size (%d)", alignedBytes)
	}
	if rc := int(C.fcuda_vmm_slab_set_readonly(base, C.size_t(alignedBytes))); rc != 0 {
		return fmt.Errorf("vmm slab set-readonly (%d bytes): error %d", alignedBytes, rc)
	}
	return nil
}

func (c *cudaBackend) ReserveVMMGuardHole(bytes int64) (unsafe.Pointer, int64, error) {
	gran := EffectiveVMMGranularity(int64(C.fcuda_vmm_granularity()))
	aligned := alignUpVMM(bytes, gran)
	var base unsafe.Pointer
	if rc := int(C.fcuda_vmm_reserve_va(C.size_t(aligned), C.size_t(gran), &base)); rc != 0 {
		return nil, 0, fmt.Errorf("vmm guard hole reserve (%d bytes): error %d", aligned, rc)
	}
	return base, aligned, nil
}

func (c *cudaBackend) CopyToVMMSlab(dst unsafe.Pointer, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	if rc := int(C.fcuda_vmm_h2d_copy(dst, unsafe.Pointer(&src[0]), C.size_t(len(src)))); rc != 0 {
		return fmt.Errorf("vmm slab h2d copy (%d bytes): cuda error %d", len(src), rc)
	}
	return nil
}

func (c *cudaBackend) NewSlabTensor(ptr unsafe.Pointer, n int, scales unsafe.Pointer, scalesN int, shape []int, dt Dtype, lo Layout, q *QuantSpec) Tensor {
	buf := &cudaBuf{
		ptr:     ptr,
		n:       n,
		scales:  scales,
		scalesN: scalesN,
		class:   MemoryWeights,
		view:    true,
	}
	return makeTensor(c, dt, lo, shape, q, buf)
}

func (c *cudaBackend) AllocPinnedSlab(bytes int64) (unsafe.Pointer, error) {
	var ptr unsafe.Pointer
	if rc := int(C.fcuda_slab_pinned_alloc(C.size_t(bytes), &ptr)); rc != 0 {
		return nil, fmt.Errorf("pinned slab alloc (%d bytes): cuda error %d", bytes, rc)
	}
	return ptr, nil
}

func (c *cudaBackend) FreePinnedSlab(ptr unsafe.Pointer) {
	C.fcuda_slab_pinned_free(ptr)
}

func (c *cudaBackend) H2DSlabMultiStream(dstSlab, pinnedHostSlab unsafe.Pointer, bytes int64, streams int) error {
	if rc := int(C.fcuda_slab_h2d_multistream(dstSlab, pinnedHostSlab, C.size_t(bytes), C.int(streams))); rc != 0 {
		return fmt.Errorf("multistream slab h2d (%d bytes): error %d", bytes, rc)
	}
	return nil
}

type cudaTransientVMMSlabUpload struct {
	mu           sync.Mutex
	handle       unsafe.Pointer
	base         unsafe.Pointer
	alignedBytes int64
	exportFD     int
	detached     bool
}

func (s *cudaTransientVMMSlabUpload) Base() unsafe.Pointer {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.base
}

func (s *cudaTransientVMMSlabUpload) AlignedBytes() int64 {
	return s.alignedBytes
}

func (s *cudaTransientVMMSlabUpload) ExportFD() int {
	return s.exportFD
}

func (s *cudaTransientVMMSlabUpload) CopyToSlab(offset int64, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.detached || s.handle == nil || s.base == nil {
		return fmt.Errorf("vmm transient slab: upload already detached")
	}
	if offset < 0 || offset+int64(len(src)) > s.alignedBytes {
		return fmt.Errorf("vmm transient slab: copy [%d..%d) out of bounds [0..%d)", offset, offset+int64(len(src)), s.alignedBytes)
	}
	dst := unsafe.Add(s.base, offset)
	if rc := int(C.fcuda_vmm_transient_h2d_copy(s.handle, dst, unsafe.Pointer(&src[0]), C.size_t(len(src)))); rc != 0 {
		return fmt.Errorf("vmm transient slab h2d copy (%d bytes at +%d): driver error %d", len(src), offset, rc)
	}
	return nil
}

func (s *cudaTransientVMMSlabUpload) Detach() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.detached {
		return nil
	}
	s.detached = true
	handle, base, aligned := s.handle, s.base, s.alignedBytes
	s.handle = nil
	s.base = nil
	if rc := int(C.fcuda_vmm_slab_detach_transient(handle, base, C.size_t(aligned))); rc != 0 {
		return fmt.Errorf("vmm transient slab detach (%d bytes): error %d", aligned, rc)
	}
	return nil
}

type transientCUDAVMMBackend struct {
	Backend
}

func newTransientCUDAVMMBackend() Backend {
	if C.fcuda_vmm_transient_available() == 0 {
		return nil
	}
	return &transientCUDAVMMBackend{}
}

func (b *transientCUDAVMMBackend) Name() string            { return "cuda" }
func (b *transientCUDAVMMBackend) Tier() string            { return "cuda-vmm-transient" }
func (b *transientCUDAVMMBackend) Class() CorrectnessClass { return Approx }
func (b *transientCUDAVMMBackend) Caps() Caps              { return Caps{} }

func (b *transientCUDAVMMBackend) VMMAvailable() bool {
	return C.fcuda_vmm_available() != 0
}

func (b *transientCUDAVMMBackend) VMMGranularity() int64 {
	return int64(C.fcuda_vmm_granularity())
}

func (b *transientCUDAVMMBackend) TransientVMMAvailable() bool {
	return C.fcuda_vmm_transient_available() != 0
}

func (b *transientCUDAVMMBackend) CreateTransientVMMSlab(bytes int64) (TransientVMMSlabUpload, error) {
	if bytes <= 0 {
		return nil, fmt.Errorf("vmm transient slab: invalid size %d", bytes)
	}
	gran := int64(C.fcuda_vmm_granularity())
	if gran <= 0 {
		return nil, fmt.Errorf("vmm transient slab: unavailable on this CUDA driver/platform")
	}
	aligned := ((bytes + gran - 1) / gran) * gran
	var base unsafe.Pointer
	var fd C.int
	var handle unsafe.Pointer
	if rc := int(C.fcuda_vmm_slab_create_transient(C.size_t(aligned), &base, &fd, &handle)); rc != 0 {
		return nil, fmt.Errorf("vmm transient slab create (%d bytes): error %d", aligned, rc)
	}
	return &cudaTransientVMMSlabUpload{
		handle:       handle,
		base:         base,
		alignedBytes: aligned,
		exportFD:     int(fd),
	}, nil
}

func (b *transientCUDAVMMBackend) CreateVMMSlab(bytes int64) (unsafe.Pointer, int64, int, error) {
	return nil, 0, -1, fmt.Errorf("vmm transient backend: use CreateTransientVMMSlab")
}

func (b *transientCUDAVMMBackend) ImportVMMSlab(exportFD int, alignedBytes int64) (unsafe.Pointer, error) {
	return nil, fmt.Errorf("vmm transient backend: import not supported")
}

func (b *transientCUDAVMMBackend) ReleaseVMMSlab(base unsafe.Pointer, alignedBytes int64) error {
	return nil
}

func (b *transientCUDAVMMBackend) CopyToVMMSlab(dst unsafe.Pointer, src []byte) error {
	return fmt.Errorf("vmm transient backend: use TransientVMMSlabUpload.CopyToSlab")
}

func (b *transientCUDAVMMBackend) NewSlabTensor(ptr unsafe.Pointer, n int, scales unsafe.Pointer, scalesN int, shape []int, dt Dtype, lo Layout, q *QuantSpec) Tensor {
	return Tensor{}
}
