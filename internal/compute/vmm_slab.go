package compute

import (
	"fmt"
	"net"
	"runtime"
	"unsafe"
)

type VMMSlabProtectionBackend interface {
	SetVMMSlabReadOnly(base unsafe.Pointer, alignedBytes int64) error
	ReserveVMMGuardHole(bytes int64) (base unsafe.Pointer, alignedBytes int64, err error)
}

type VMMSlabSealReceipt struct {
	WeightBase        unsafe.Pointer
	WeightAlignedSize int64
	LeadHoleBase      unsafe.Pointer
	LeadHoleBytes     int64
	TrailHoleBase     unsafe.Pointer
	TrailHoleBytes    int64
	ReadOnlySealed    bool
}

func SealWeightSlabReadOnlyWithHoles(be VMMSlabProtectionBackend, weightBase unsafe.Pointer, weightBytes int64) (VMMSlabSealReceipt, error) {
	if be == nil {
		return VMMSlabSealReceipt{}, fmt.Errorf("vmm seal: nil backend")
	}
	if weightBase == nil || weightBytes <= 0 {
		return VMMSlabSealReceipt{}, fmt.Errorf("vmm seal: invalid weight slab ptr/size (%d)", weightBytes)
	}
	alignedWeight := alignUpVMM(weightBytes, VMMMinMacroSlabGranularity)
	if err := be.SetVMMSlabReadOnly(weightBase, alignedWeight); err != nil {
		return VMMSlabSealReceipt{}, fmt.Errorf("vmm seal: PROT_READ failed: %w", err)
	}
	leadBase, leadBytes, err := be.ReserveVMMGuardHole(VMMMinMacroSlabGranularity)
	if err != nil {
		return VMMSlabSealReceipt{}, fmt.Errorf("vmm seal: reserve lead 2 MiB hole failed: %w", err)
	}
	trailBase, trailBytes, err := be.ReserveVMMGuardHole(VMMMinMacroSlabGranularity)
	if err != nil {
		return VMMSlabSealReceipt{}, fmt.Errorf("vmm seal: reserve trail 2 MiB hole failed: %w", err)
	}
	if leadBytes < VMMMinMacroSlabGranularity || trailBytes < VMMMinMacroSlabGranularity {
		return VMMSlabSealReceipt{}, fmt.Errorf("%w: hole bytes (%d, %d) < %d", ErrVMMInvalidGranularity, leadBytes, trailBytes, VMMMinMacroSlabGranularity)
	}
	return VMMSlabSealReceipt{
		WeightBase:        weightBase,
		WeightAlignedSize: alignedWeight,
		LeadHoleBase:      leadBase,
		LeadHoleBytes:     leadBytes,
		TrailHoleBase:     trailBase,
		TrailHoleBytes:    trailBytes,
		ReadOnlySealed:    true,
	}, nil
}

type VMMSlabBackend interface {
	VMMAvailable() bool
	VMMGranularity() int64
	CreateVMMSlab(bytes int64) (base unsafe.Pointer, alignedBytes int64, exportFD int, err error)
	ImportVMMSlab(exportFD int, alignedBytes int64) (base unsafe.Pointer, err error)
	ReleaseVMMSlab(base unsafe.Pointer, alignedBytes int64) error
	CopyToVMMSlab(dst unsafe.Pointer, src []byte) error
	NewSlabTensor(ptr unsafe.Pointer, n int, scales unsafe.Pointer, scalesN int, shape []int, dt Dtype, lo Layout, q *QuantSpec) Tensor
}

type TransientVMMSlabUpload interface {
	Base() unsafe.Pointer
	AlignedBytes() int64
	ExportFD() int
	CopyToSlab(offset int64, src []byte) error
	Detach() error
}

type TransientVMMSlabBackend interface {
	VMMSlabBackend
	TransientVMMAvailable() bool
	CreateTransientVMMSlab(bytes int64) (TransientVMMSlabUpload, error)
}

var transientCUDAVMMBackendFactory func() Backend

func NewTransientCUDAVMMBackend() (Backend, bool) {
	if transientCUDAVMMBackendFactory == nil {
		return nil, false
	}
	be := transientCUDAVMMBackendFactory()
	if be == nil {
		return nil, false
	}
	return be, true
}

type SlabDMABackend interface {
	AllocPinnedSlab(bytes int64) (unsafe.Pointer, error)
	FreePinnedSlab(ptr unsafe.Pointer)
	H2DSlabMultiStream(dstSlab, pinnedHostSlab unsafe.Pointer, bytes int64, streams int) error
}

func validateVMMSlabFDPlatform() error {
	return ValidateVMMSlabEnvelope(VMMSlabEnvelope{
		OS:               runtime.GOOS,
		HandleType:       VMMHandleTypePOSIXFD,
		DeviceID:         0,
		TotalVRAMMiB:     VMMDefaultAlignmentMiB + VMMDefaultThreeProcessOverheadMiB,
		RequestedSlabMiB: VMMDefaultAlignmentMiB,
		ProcessCount:     1,
	})
}

func SendVMMSlabFD(conn *net.UnixConn, fd int, meta []byte) error {
	if err := validateVMMSlabFDPlatform(); err != nil {
		return err
	}
	return sendVMMSlabFD(conn, fd, meta)
}

func RecvVMMSlabFD(conn *net.UnixConn) (fd int, meta []byte, err error) {
	if err := validateVMMSlabFDPlatform(); err != nil {
		return -1, nil, err
	}
	return recvVMMSlabFD(conn)
}
