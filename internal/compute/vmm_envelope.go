package compute

import (
	"errors"
	"fmt"
	"strings"
)

const (
	VMMHandleTypePOSIXFD   = "POSIX_FD"
	VMMDefaultAlignmentMiB = 2
	VMMDefaultProcessCount = 3
	// VMMDefaultThreeProcessOverheadMiB is the [HW-WITNESSED] 3-process CUDA context VRAM tax
	// across concurrent keeper + active + standby processes: 260 MiB/process x 3 = 780 MiB per-PID
	// (796 MiB global FB delta on Blackwell RTX 5080, CUDA 13.5, driver 620.73.04; aegis2 & aegis3).
	VMMDefaultThreeProcessOverheadMiB = 780
	VMMDefaultPerProcessOverheadMiB   = 260
	VMMDefaultGlobalPerProcessMiB     = 265
	VMMThreeProcessGlobalOverheadMiB  = 796
	VMMZeroStackPerProcessOverheadMiB = 134
	VMMZeroStackGlobalPerProcessMiB   = 139
	VMMThreadStackDefaultSavingsMiB   = 126
	VMMCuBLASLazyOverheadMiB          = 66
	VMMCuBLASLtLazyOverheadMiB        = 2
)

type VMMTopologyKind string

const (
	VMMTopologyThreeProcess          VMMTopologyKind = "legacy-3proc"
	VMMTopologyZeroKeeperWarmStandby VMMTopologyKind = "zero-keeper-warm-standby"
	VMMTopologyZeroKeeperLazyStandby VMMTopologyKind = "zero-keeper-lazy-standby"
)

func (t VMMTopologyKind) Valid() bool {
	switch t {
	case "", VMMTopologyThreeProcess, VMMTopologyZeroKeeperWarmStandby, VMMTopologyZeroKeeperLazyStandby:
		return true
	default:
		return false
	}
}

var (
	ErrVMMPlatformDisallowed   = errors.New("vmm envelope: POSIX_FD handle requires linux")
	ErrVMMHandleTypeDisallowed = errors.New("vmm envelope: disallowed handle type")
	ErrVMMInvalidDeviceID      = errors.New("vmm envelope: invalid device id")
	ErrVMMP2PRequired          = errors.New("vmm envelope: p2p required but device is not p2p capable")
	ErrVMMInvalidSize          = errors.New("vmm envelope: invalid slab, alignment, or vram size")
	ErrVMMInvalidProcessBudget = errors.New("vmm envelope: invalid process count or overhead")
	ErrVMMInvalidTopology      = errors.New("vmm envelope: unknown topology")
	ErrVMMVRAMExceeded         = errors.New("vmm envelope: total required footprint exceeds total vram")
)

type VMMSlabEnvelope struct {
	OS                      string
	HandleType              string
	DeviceID                int
	P2PRequired             bool
	P2PCapable              bool
	TotalVRAMMiB            int64
	RequestedSlabMiB        int64
	AlignmentMiB            int64
	ProcessCount            int
	PerProcessOverheadMiB   int64
	Topology                VMMTopologyKind
	ZeroThreadStack         bool
	UseGlobalFrameBufferTax bool
}

type VMMFootprintEstimate struct {
	RequestedSlabMiB          int64
	AlignedSlabMiB            int64
	AlignmentMiB              int64
	ProcessCount              int
	SteadyProcessCount        int
	SwapPeakProcessCount      int
	ProcessOverheadMiB        int64
	GlobalProcessOverheadMiB  int64
	TotalRequiredMiB          int64
	GlobalTotalRequiredMiB    int64
	SwapPeakRequiredMiB       int64
	SwapPeakGlobalRequiredMiB int64
	TotalVRAMMiB              int64
	HeadroomMiB               int64
	GlobalHeadroomMiB         int64
	FitsVRAM                  bool
	FitsGlobalVRAM            bool
	FitsSwapPeakGlobalVRAM    bool
}

func alignUpMiB(sizeMiB, alignmentMiB int64) int64 {
	if sizeMiB <= 0 {
		return 0
	}
	if alignmentMiB <= 0 {
		alignmentMiB = VMMDefaultAlignmentMiB
	}
	return ((sizeMiB + alignmentMiB - 1) / alignmentMiB) * alignmentMiB
}

func resolveVMMProcessCounts(env VMMSlabEnvelope) (steady int, peak int) {
	switch env.Topology {
	case VMMTopologyThreeProcess:
		return 3, 3
	case VMMTopologyZeroKeeperWarmStandby:
		return 2, 2
	case VMMTopologyZeroKeeperLazyStandby:
		if env.ProcessCount == 1 {
			return 1, 1
		}
		return 1, 2
	default:
		n := env.ProcessCount
		if n <= 0 {
			n = 1
		}
		return n, n
	}
}

func vmmPerPIDOverheadForProcs(n int, customPerProc int64, zeroStack bool) int64 {
	if n <= 0 {
		return 0
	}
	if customPerProc > 0 {
		return int64(n) * customPerProc
	}
	if zeroStack {
		return int64(n) * VMMZeroStackPerProcessOverheadMiB
	}
	return (int64(n)*VMMDefaultThreeProcessOverheadMiB + VMMDefaultProcessCount - 1) / VMMDefaultProcessCount
}

func vmmGlobalOverheadForProcs(n int, customPerProc int64, zeroStack bool) int64 {
	if n <= 0 {
		return 0
	}
	hiddenDelta := (int64(n) * (VMMThreeProcessGlobalOverheadMiB - VMMDefaultThreeProcessOverheadMiB)) / VMMDefaultProcessCount
	if customPerProc > 0 {
		return int64(n)*customPerProc + hiddenDelta
	}
	baseGlobal := (int64(n) * VMMThreeProcessGlobalOverheadMiB) / VMMDefaultProcessCount
	if zeroStack {
		return baseGlobal - int64(n)*VMMThreadStackDefaultSavingsMiB
	}
	return baseGlobal
}

func EstimateVMMFootprint(env VMMSlabEnvelope) VMMFootprintEstimate {
	alignment := env.AlignmentMiB
	if alignment <= 0 {
		alignment = VMMDefaultAlignmentMiB
	}
	alignedSlab := alignUpMiB(env.RequestedSlabMiB, alignment)

	steadyProcs, peakProcs := resolveVMMProcessCounts(env)
	steadyPIDOverhead := vmmPerPIDOverheadForProcs(steadyProcs, env.PerProcessOverheadMiB, env.ZeroThreadStack)
	steadyGlobalOverhead := vmmGlobalOverheadForProcs(steadyProcs, env.PerProcessOverheadMiB, env.ZeroThreadStack)
	peakPIDOverhead := vmmPerPIDOverheadForProcs(peakProcs, env.PerProcessOverheadMiB, env.ZeroThreadStack)
	peakGlobalOverhead := vmmGlobalOverheadForProcs(peakProcs, env.PerProcessOverheadMiB, env.ZeroThreadStack)

	overhead := steadyPIDOverhead
	peakReq := alignedSlab + peakPIDOverhead
	if env.UseGlobalFrameBufferTax {
		overhead = steadyGlobalOverhead
		peakReq = alignedSlab + peakGlobalOverhead
	}

	totalRequired := alignedSlab + overhead
	globalTotal := alignedSlab + steadyGlobalOverhead
	peakGlobalTotal := alignedSlab + peakGlobalOverhead
	headroom := env.TotalVRAMMiB - totalRequired
	globalHeadroom := env.TotalVRAMMiB - globalTotal

	return VMMFootprintEstimate{
		RequestedSlabMiB:          env.RequestedSlabMiB,
		AlignedSlabMiB:            alignedSlab,
		AlignmentMiB:              alignment,
		ProcessCount:              steadyProcs,
		SteadyProcessCount:        steadyProcs,
		SwapPeakProcessCount:      peakProcs,
		ProcessOverheadMiB:        overhead,
		GlobalProcessOverheadMiB:  steadyGlobalOverhead,
		TotalRequiredMiB:          totalRequired,
		GlobalTotalRequiredMiB:    globalTotal,
		SwapPeakRequiredMiB:       peakReq,
		SwapPeakGlobalRequiredMiB: peakGlobalTotal,
		TotalVRAMMiB:              env.TotalVRAMMiB,
		HeadroomMiB:               headroom,
		GlobalHeadroomMiB:         globalHeadroom,
		FitsVRAM:                  env.TotalVRAMMiB > 0 && totalRequired <= env.TotalVRAMMiB,
		FitsGlobalVRAM:            env.TotalVRAMMiB > 0 && globalTotal <= env.TotalVRAMMiB,
		FitsSwapPeakGlobalVRAM:    env.TotalVRAMMiB > 0 && peakGlobalTotal <= env.TotalVRAMMiB,
	}
}

func ValidateVMMSlabEnvelope(env VMMSlabEnvelope) error {
	osName := strings.ToLower(strings.TrimSpace(env.OS))
	handleType := strings.ToUpper(strings.TrimSpace(env.HandleType))

	if handleType == "" {
		return fmt.Errorf("%w: empty handle type", ErrVMMHandleTypeDisallowed)
	}
	if handleType != VMMHandleTypePOSIXFD {
		return fmt.Errorf("%w: %q", ErrVMMHandleTypeDisallowed, env.HandleType)
	}
	if osName != "linux" {
		return fmt.Errorf("%w: got os=%q", ErrVMMPlatformDisallowed, env.OS)
	}
	if env.DeviceID < 0 {
		return fmt.Errorf("%w: %d", ErrVMMInvalidDeviceID, env.DeviceID)
	}
	if env.P2PRequired && !env.P2PCapable {
		return fmt.Errorf("%w: device=%d", ErrVMMP2PRequired, env.DeviceID)
	}
	if env.RequestedSlabMiB <= 0 || env.TotalVRAMMiB <= 0 {
		return fmt.Errorf("%w: requested=%d total_vram=%d", ErrVMMInvalidSize, env.RequestedSlabMiB, env.TotalVRAMMiB)
	}
	if env.AlignmentMiB < 0 || (env.AlignmentMiB > 0 && env.AlignmentMiB%VMMDefaultAlignmentMiB != 0) {
		return fmt.Errorf("%w: alignment=%d", ErrVMMInvalidSize, env.AlignmentMiB)
	}
	if env.ProcessCount < 0 || env.PerProcessOverheadMiB < 0 {
		return fmt.Errorf("%w: processes=%d per_process_overhead=%d", ErrVMMInvalidProcessBudget, env.ProcessCount, env.PerProcessOverheadMiB)
	}
	if !env.Topology.Valid() {
		return fmt.Errorf("%w: %q", ErrVMMInvalidTopology, env.Topology)
	}

	est := EstimateVMMFootprint(env)
	if est.TotalRequiredMiB > env.TotalVRAMMiB {
		return fmt.Errorf("%w: required=%dMiB total=%dMiB (aligned_slab=%dMiB overhead=%dMiB)",
			ErrVMMVRAMExceeded, est.TotalRequiredMiB, env.TotalVRAMMiB, est.AlignedSlabMiB, est.ProcessOverheadMiB)
	}
	if env.UseGlobalFrameBufferTax && est.SwapPeakGlobalRequiredMiB > env.TotalVRAMMiB {
		return fmt.Errorf("%w: swap_peak_global=%dMiB total=%dMiB (aligned_slab=%dMiB steady_overhead=%dMiB)",
			ErrVMMVRAMExceeded, est.SwapPeakGlobalRequiredMiB, env.TotalVRAMMiB, est.AlignedSlabMiB, est.GlobalProcessOverheadMiB)
	}
	return nil
}
