package cubinelf

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
)

type ABIProfile string

const (
	ABIProfileAny                         ABIProfile = ""
	ABIProfileSlot8                       ABIProfile = "trantor_slot_8arg"
	ABIProfileRow3Ptr                     ABIProfile = "tir_row_3ptr"
	ABIProfileRow4Ptr                     ABIProfile = "tir_row_4ptr"
	ABIProfileRuntimeRMSNorm              ABIProfile = "tir_runtime_rmsnorm"
	ABIProfileRuntimeAdd                  ABIProfile = "tir_runtime_add"
	ABIProfileRuntimeAdd3                 ABIProfile = "tir_runtime_add3"
	ABIProfileRuntimeFusedResidualRMSNorm ABIProfile = "tir_runtime_fused_residual_rmsnorm"
	ABIProfileRuntimeQ8_0GEMV             ABIProfile = "tir_runtime_q8_0_gemv"
	ABIProfileRuntimeQ4KGEMV              ABIProfile = "tir_runtime_q4k_gemv"

	TIRRow3PtrArgCount = 3
	TIRRow3PtrArgBytes = 24
	TIRRow4PtrArgCount = 4
	TIRRow4PtrArgBytes = 32

	localSectionPrefix        = ".nv.local"
	sharedSectionPrefix       = ".nv.shared"
	reservedSmemSectionPrefix = ".nv.reservedSmem"
	callgraphSectionName      = ".nv.callgraph"

	minPositiveWorkTextBytes = 16

	sassOpcodeTrapLow64  uint64 = 0x0000000000007952
	sassOpcodeBptLow64   uint64 = 0x0000000000000952
	sassOpcodeTrapSM120  uint64 = 0x000000000000795c
	sassOpcodeBptSM120   uint64 = 0x000000000000095c
	sassOpcodeExitMasked uint64 = 0x000000000000094d
	sassOpcodeNopMasked  uint64 = 0x0000000000000918
	sassOpcodeMaskLow12  uint64 = 0x0000000000000fff
	sassOpcodeMaskLow16  uint64 = 0x000000000000ffff
	sassTrapOpcodeMasked uint64 = 0x0000000000000952
	sassTrapSM120Masked  uint64 = 0x000000000000095c
)

var (
	ErrAuditLocalMemForbidden  = errors.New("cubinelf: local/spill memory is forbidden")
	ErrAuditSharedMemExceeded  = errors.New("cubinelf: shared memory exceeds budget")
	ErrAuditCallgraphForbidden = errors.New("cubinelf: forbidden callgraph or external device call")
	ErrAuditRegCountExceeded   = errors.New("cubinelf: register count exceeds budget")
	ErrAuditTrapStubForbidden  = errors.New("cubinelf: trap/brkpt stub is forbidden")
	ErrAuditInsufficientWork   = errors.New("cubinelf: .text section fails positive-work size floor")
	ErrAuditABICrossBind       = errors.New("cubinelf: ABI profile mismatch (3-ptr/4-ptr RowContract vs 8-arg FakSlotArgPack)")
	ErrAuditForbiddenSection   = errors.New("cubinelf: forbidden mutable .bss/.data/global section")
)

type CubinAuditSpec struct {
	Entry          string
	ExpectedSM     uint32
	ABI            ABIProfile
	MaxRegs        uint32
	MaxSharedBytes uint64
	MinTextBytes   uint64
	PTXSource      []byte
}

type Cubin7VectorReport struct {
	Entry              string          `json:"entry"`
	SMArch             uint32          `json:"sm_arch"`
	ABI                ABIProfile      `json:"abi"`
	LocalBytes         uint64          `json:"local_bytes"`
	FrameSize          uint64          `json:"frame_size,omitempty"`
	MinStack           uint64          `json:"min_stack,omitempty"`
	MaxStack           uint64          `json:"max_stack,omitempty"`
	CRSStack           uint64          `json:"crs_stack,omitempty"`
	SharedBytes        uint64          `json:"shared_bytes"`
	ReservedSmem       uint64          `json:"reserved_smem"`
	ReservedSmemUsed   bool            `json:"reserved_smem_used,omitempty"`
	RegCount           uint32          `json:"reg_count"`
	TextBytes          uint64          `json:"text_bytes"`
	PositiveWorkProven bool            `json:"positive_work_proven"`
	Params             []SlotParamSpec `json:"params,omitempty"`
	HasTrapStub        bool            `json:"has_trap_stub"`
	HasExternCalls     bool            `json:"has_extern_calls"`
	HasCDP             bool            `json:"has_cdp"`
	HasForbiddenData   bool            `json:"has_forbidden_data,omitempty"`
	ForbiddenSymbols   []string        `json:"forbidden_symbols,omitempty"`
	Passed             bool            `json:"passed"`
	Violations         []string        `json:"violations,omitempty"`
}

func TIRRow3PtrLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "gamma"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "x"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "y"},
	}
}

func TIRRow4PtrLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "gamma"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "residual"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "x"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "y"},
	}
}

func TIRRuntimeRMSNormLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "x"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "w"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "y"},
		{Ordinal: 3, Offset: 24, Size: 4, Name: "rows"},
		{Ordinal: 4, Offset: 28, Size: 4, Name: "n"},
		{Ordinal: 5, Offset: 32, Size: 4, Name: "eps"},
	}
}

func TIRRuntimeAddLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "dst"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "src"},
		{Ordinal: 2, Offset: 16, Size: 4, Name: "n"},
	}
}

func TIRRuntimeAdd3Layout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "a"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "b"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "out"},
		{Ordinal: 3, Offset: 24, Size: 4, Name: "n"},
	}
}

func TIRRuntimeFusedResidualRMSNormLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "x"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "residual"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "w"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "out"},
		{Ordinal: 4, Offset: 32, Size: 8, Name: "residual_out"},
		{Ordinal: 5, Offset: 40, Size: 4, Name: "rows"},
		{Ordinal: 6, Offset: 44, Size: 4, Name: "n"},
		{Ordinal: 7, Offset: 48, Size: 4, Name: "eps"},
	}
}

func TIRRuntimeQ8_0GEMVLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "W"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "Wscale"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "qX"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "xScale"},
		{Ordinal: 4, Offset: 32, Size: 8, Name: "Y"},
		{Ordinal: 5, Offset: 40, Size: 4, Name: "out"},
		{Ordinal: 6, Offset: 44, Size: 4, Name: "in"},
		{Ordinal: 7, Offset: 48, Size: 4, Name: "P"},
		{Ordinal: 8, Offset: 52, Size: 4, Name: "block"},
	}
}

func TIRRuntimeQ4KGEMVLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "Q4K"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "coeff"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "X"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "Y"},
		{Ordinal: 4, Offset: 32, Size: 4, Name: "out"},
		{Ordinal: 5, Offset: 36, Size: 4, Name: "in"},
		{Ordinal: 6, Offset: 40, Size: 4, Name: "P"},
	}
}

func RuntimeSlotABIProfile(slot string) (ABIProfile, bool) {
	switch strings.ToLower(strings.TrimSpace(slot)) {
	case "rmsnorm":
		return ABIProfileRuntimeRMSNorm, true
	case "add":
		return ABIProfileRuntimeAdd, true
	case "add3":
		return ABIProfileRuntimeAdd3, true
	case "fused_residual_rmsnorm":
		return ABIProfileRuntimeFusedResidualRMSNorm, true
	case "q8_0_gemv":
		return ABIProfileRuntimeQ8_0GEMV, true
	case "q4k_gemv":
		return ABIProfileRuntimeQ4KGEMV, true
	default:
		return ABIProfileAny, false
	}
}

func ABIProfileLayout(profile ABIProfile) ([]SlotParamSpec, bool) {
	switch profile {
	case ABIProfileSlot8:
		return FakSlotArgPackLayout(), true
	case ABIProfileRow3Ptr:
		return TIRRow3PtrLayout(), true
	case ABIProfileRow4Ptr:
		return TIRRow4PtrLayout(), true
	case ABIProfileRuntimeRMSNorm:
		return TIRRuntimeRMSNormLayout(), true
	case ABIProfileRuntimeAdd:
		return TIRRuntimeAddLayout(), true
	case ABIProfileRuntimeAdd3:
		return TIRRuntimeAdd3Layout(), true
	case ABIProfileRuntimeFusedResidualRMSNorm:
		return TIRRuntimeFusedResidualRMSNormLayout(), true
	case ABIProfileRuntimeQ8_0GEMV:
		return TIRRuntimeQ8_0GEMVLayout(), true
	case ABIProfileRuntimeQ4KGEMV:
		return TIRRuntimeQ4KGEMVLayout(), true
	default:
		return nil, false
	}
}

func AuditCubin7Vector(raw []byte, spec CubinAuditSpec) (Cubin7VectorReport, error) {
	c, err := OpenCubin(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		return Cubin7VectorReport{
			Entry:      strings.TrimSpace(spec.Entry),
			ABI:        spec.ABI,
			Violations: []string{err.Error()},
		}, err
	}
	defer c.Close()

	report := Cubin7VectorReport{
		Entry:  strings.TrimSpace(spec.Entry),
		SMArch: c.SMArch,
		ABI:    spec.ABI,
	}

	var errs []error
	addViolation := func(sentinel error, msg string) {
		report.Violations = append(report.Violations, msg)
		if sentinel != nil {
			errs = append(errs, fmt.Errorf("%w: %s", sentinel, msg))
		} else {
			errs = append(errs, errors.New(msg))
		}
	}

	if spec.ExpectedSM != 0 && c.SMArch != spec.ExpectedSM {
		addViolation(ErrCubinWrongSM, fmt.Sprintf("got sm_%d want sm_%d", c.SMArch, spec.ExpectedSM))
	}

	resolvedEntry, err := findCubinTextKernel(c, report.Entry)
	if err != nil {
		addViolation(err, err.Error())
		return report, errors.Join(errs...)
	}
	report.Entry = resolvedEntry

	minText := spec.MinTextBytes
	if minText == 0 {
		minText = minPositiveWorkTextBytes
	}
	textSec := findSectionByName(c, textSectionPrefix+resolvedEntry)
	if textSec == nil || textSec.Size < minText {
		sz := uint64(0)
		if textSec != nil {
			sz = textSec.Size
		}
		report.TextBytes = sz
		addViolation(ErrAuditInsufficientWork, fmt.Sprintf("section %s%s size %d < min %d", textSectionPrefix, resolvedEntry, sz, minText))
	} else {
		report.TextBytes = textSec.Size
	}
	if textSec != nil {
		if headerRegs := (textSec.Info >> 24) & 0xff; headerRegs > report.RegCount {
			report.RegCount = headerRegs
		}
		rawText, textErr := c.SectionBytes(textSec)
		if textErr != nil {
			addViolation(textErr, fmt.Sprintf("read %s: %v", textSec.Name, textErr))
		} else {
			if trapOff, trapOp, found := scanTextSASSTrap(rawText); found {
				report.HasTrapStub = true
				addViolation(ErrAuditTrapStubForbidden, fmt.Sprintf("section %s contains SASS TRAP/BPT opcode 0x%04x at offset %d", textSec.Name, trapOp, trapOff))
			}
			if textSec.Size >= minText {
				if hasPositiveWorkSASS(rawText) {
					report.PositiveWorkProven = true
				} else {
					report.PositiveWorkProven = false
					addViolation(ErrAuditInsufficientWork, fmt.Sprintf("section %s contains only zero/NOP/EXIT instructions", textSec.Name))
				}
			}
		}
	}

	for _, s := range c.File.Sections {
		if s.Type == elf.SHT_NULL {
			continue
		}
		if (s.Type == SHT_CUDA_LOCAL || strings.HasPrefix(s.Name, localSectionPrefix)) && sectionForEntry(s.Name, localSectionPrefix, resolvedEntry) {
			if s.Size > 0 {
				if s.Size > report.LocalBytes {
					report.LocalBytes = s.Size
				}
				addViolation(ErrAuditLocalMemForbidden, fmt.Sprintf("section %s has %d bytes", s.Name, s.Size))
			}
		}
		if (s.Type == SHT_CUDA_SHARED || strings.HasPrefix(s.Name, sharedSectionPrefix)) && sectionForEntry(s.Name, sharedSectionPrefix, resolvedEntry) {
			report.SharedBytes += s.Size
		}
		if strings.HasPrefix(s.Name, reservedSmemSectionPrefix) && sectionForEntry(s.Name, reservedSmemSectionPrefix, resolvedEntry) {
			report.ReservedSmem += s.Size
		}
		if s.Type == SHT_CUDA_CALLGRAPH || s.Name == callgraphSectionName {
			if cgErr := auditCallgraphSection(c, s); cgErr != nil {
				report.HasExternCalls = true
				addViolation(ErrAuditCallgraphForbidden, cgErr.Error())
			}
		}
		if isForbiddenMutableSection(s) {
			report.HasForbiddenData = true
			addViolation(ErrAuditForbiddenSection, fmt.Sprintf("forbidden section %s (type=0x%x size=%d)", s.Name, uint32(s.Type), s.Size))
		}
	}

	kernelNVInfo := findCubinNVInfoSection(c, nvInfoSectionPrefix+resolvedEntry)
	if kernelNVInfo == nil {
		addViolation(ErrSlotABIMissingNVInfo, fmt.Sprintf("missing %s%s", nvInfoSectionPrefix, resolvedEntry))
	} else {
		rawParams, infoFindings, scanErr := scanCubinNVInfo7Vector(c, kernelNVInfo, true)
		if scanErr != nil {
			addViolation(scanErr, scanErr.Error())
		} else {
			applyNVInfoFindings(&report, infoFindings, spec, addViolation)
			validateAuditABI(&report, rawParams, spec.ABI, addViolation)
		}
	}

	if globalNVInfo := findCubinNVInfoSection(c, nvInfoGlobalSection); globalNVInfo != nil && globalNVInfo != kernelNVInfo {
		_, infoFindings, scanErr := scanCubinNVInfo7Vector(c, globalNVInfo, false)
		if scanErr != nil {
			addViolation(scanErr, scanErr.Error())
		} else {
			applyNVInfoFindings(&report, infoFindings, spec, addViolation)
		}
	}

	if spec.MaxRegs > 0 && report.RegCount > spec.MaxRegs {
		addViolation(ErrAuditRegCountExceeded, fmt.Sprintf("reg_count=%d > max_regs=%d", report.RegCount, spec.MaxRegs))
	}

	if spec.MaxSharedBytes > 0 && report.SharedBytes+report.ReservedSmem > spec.MaxSharedBytes {
		addViolation(ErrAuditSharedMemExceeded, fmt.Sprintf("shared(%d)+reserved(%d) > max(%d)", report.SharedBytes, report.ReservedSmem, spec.MaxSharedBytes))
	}

	if symCDP, symErr := scanCubinSymbolTables(c); symErr != nil {
		addViolation(symErr, symErr.Error())
	} else if len(symCDP) > 0 {
		report.HasCDP = true
		addViolation(ErrSlotABICDPForbidden, strings.Join(symCDP, ", "))
	}

	if symForbid, symErr := scanCubinForbiddenDeviceSymbols(c); symErr != nil {
		addViolation(symErr, symErr.Error())
	} else if len(symForbid) > 0 {
		report.HasExternCalls = true
		report.ForbiddenSymbols = append(report.ForbiddenSymbols, symForbid...)
		addViolation(ErrAuditCallgraphForbidden, fmt.Sprintf("forbidden device symbols: %s", strings.Join(symForbid, ", ")))
	}

	if len(spec.PTXSource) > 0 {
		if stub := DetectPTXTrapStub(spec.PTXSource); stub != "" {
			report.HasTrapStub = true
			addViolation(ErrAuditTrapStubForbidden, fmt.Sprintf("PTX contains forbidden %q", stub))
		}
	}

	if len(errs) == 0 {
		report.Passed = true
		return report, nil
	}
	return report, errors.Join(errs...)
}

type nvInfo7Findings struct {
	frameSize        uint64
	minStack         uint64
	maxStack         uint64
	crsStack         uint64
	regCount         uint32
	reservedSmem     uint64
	reservedSmemUsed bool
	sharedScratch    uint64
	hasExterns       bool
	cdpAttrs         []string
}

func scanCubinNVInfo7Vector(c *Cubin, sec *elf.Section, collectParams bool) ([]SlotParamSpec, nvInfo7Findings, error) {
	raw, err := c.SectionBytes(sec)
	if err != nil {
		return nil, nvInfo7Findings{}, fmt.Errorf("%s: %w", sec.Name, err)
	}
	var params []SlotParamSpec
	var f nvInfo7Findings
	for entry, iterErr := range IterNVInfo(raw) {
		if iterErr != nil {
			return nil, f, fmt.Errorf("%s: %w", sec.Name, iterErr)
		}
		switch entry.Attr {
		case EIATTR_KPARAM_INFO:
			if !collectParams {
				continue
			}
			kp, decErr := DecodeKParamInfo(entry)
			if decErr != nil {
				return nil, f, fmt.Errorf("%s: %w", sec.Name, decErr)
			}
			params = append(params, SlotParamSpec{
				Ordinal: kp.Ordinal,
				Offset:  kp.Offset,
				Size:    kp.Size,
			})
		case EIATTR_FRAME_SIZE:
			f.frameSize += decodeNVInfoUint(entry, true)
		case EIATTR_MIN_STACK_SIZE:
			f.minStack += decodeNVInfoUint(entry, true)
		case EIATTR_MAX_STACK_SIZE:
			f.maxStack += decodeNVInfoUint(entry, true)
		case EIATTR_CRS_STACK_SIZE:
			f.crsStack += decodeNVInfoUint(entry, true)
		case EIATTR_REGCOUNT:
			if rc, decErr := DecodeRegCount(entry); decErr == nil && rc.RegCount > f.regCount {
				f.regCount = rc.RegCount
			} else if v := uint32(decodeNVInfoUint(entry, true)); v > f.regCount {
				f.regCount = v
			}
		case EIATTR_MAXREG_COUNT:
			_ = entry
		case EIATTR_RESERVED_SMEM_USED:
			f.reservedSmemUsed = true
		case EIATTR_RESERVED_SMEM_0_SIZE:
			if v := decodeNVInfoUint(entry, false); v > f.reservedSmem {
				f.reservedSmem = v
			}
		case EIATTR_SHARED_SCRATCH:
			f.sharedScratch += decodeNVInfoUint(entry, false)
		case EIATTR_EXTERNS:
			if entry.Format != EIFMT_SVAL || len(entry.Value) > 0 {
				f.hasExterns = true
			}
		case EIATTR_NEED_CNP_WRAPPER, EIATTR_NEED_CNP_PATCH:
			f.cdpAttrs = append(f.cdpAttrs, entry.Attr.String())
		}
	}
	return params, f, nil
}

func decodeNVInfoUint(e NVInfoEntry, symValuePair bool) uint64 {
	switch e.Format {
	case EIFMT_BVAL:
		return uint64(e.Byte)
	case EIFMT_HVAL:
		return uint64(e.Half)
	case EIFMT_SVAL:
		if symValuePair && len(e.Value) >= 8 {
			return uint64(binary.LittleEndian.Uint32(e.Value[4:8]))
		}
		if len(e.Value) >= 4 {
			return uint64(binary.LittleEndian.Uint32(e.Value[0:4]))
		}
		if len(e.Value) >= 2 {
			return uint64(binary.LittleEndian.Uint16(e.Value[0:2]))
		}
		if len(e.Value) == 1 {
			return uint64(e.Value[0])
		}
	}
	return 0
}

func applyNVInfoFindings(
	report *Cubin7VectorReport,
	f nvInfo7Findings,
	_ CubinAuditSpec,
	addViolation func(error, string),
) {
	if f.frameSize > 0 {
		if f.frameSize > report.FrameSize {
			report.FrameSize = f.frameSize
		}
		addViolation(ErrAuditLocalMemForbidden, fmt.Sprintf("EIATTR_FRAME_SIZE=%d", f.frameSize))
	}
	if f.minStack > 0 {
		if f.minStack > report.MinStack {
			report.MinStack = f.minStack
		}
		addViolation(ErrAuditLocalMemForbidden, fmt.Sprintf("EIATTR_MIN_STACK_SIZE=%d", f.minStack))
	}
	if f.maxStack > 0 {
		if f.maxStack > report.MaxStack {
			report.MaxStack = f.maxStack
		}
		addViolation(ErrAuditLocalMemForbidden, fmt.Sprintf("EIATTR_MAX_STACK_SIZE=%d", f.maxStack))
	}
	if f.crsStack > 0 {
		if f.crsStack > report.CRSStack {
			report.CRSStack = f.crsStack
		}
		addViolation(ErrAuditLocalMemForbidden, fmt.Sprintf("EIATTR_CRS_STACK_SIZE=%d", f.crsStack))
	}
	report.LocalBytes = max(report.LocalBytes, report.FrameSize, report.MinStack, report.MaxStack, report.CRSStack)
	if f.regCount > report.RegCount {
		report.RegCount = f.regCount
	}
	if f.reservedSmemUsed {
		report.ReservedSmemUsed = true
	}
	if f.reservedSmem > report.ReservedSmem {
		report.ReservedSmem = f.reservedSmem
	}
	if f.sharedScratch > 0 {
		report.SharedBytes += f.sharedScratch
	}
	if f.hasExterns {
		report.HasExternCalls = true
		addViolation(ErrAuditCallgraphForbidden, "EIATTR_EXTERNS present")
	}
	if len(f.cdpAttrs) > 0 {
		report.HasCDP = true
		addViolation(ErrSlotABICDPForbidden, strings.Join(f.cdpAttrs, ", "))
	}
}

func scanTextSASSTrap(raw []byte) (int, uint64, bool) {
	if len(raw) < 16 || len(raw)%16 != 0 {
		return 0, 0, false
	}
	for off := 0; off+16 <= len(raw); off += 16 {
		lo := binary.LittleEndian.Uint64(raw[off : off+8])
		hi := binary.LittleEndian.Uint64(raw[off+8 : off+16])
		if lo == 0 && hi == 0 {
			continue
		}
		op16 := lo & sassOpcodeMaskLow16
		op12 := lo & sassOpcodeMaskLow12
		if op16 == sassOpcodeTrapLow64 || op16 == sassOpcodeBptLow64 || op12 == sassTrapOpcodeMasked ||
			op16 == sassOpcodeTrapSM120 || op16 == sassOpcodeBptSM120 || op12 == sassTrapSM120Masked {
			return off, op16, true
		}
	}
	return 0, 0, false
}

func hasPositiveWorkSASS(raw []byte) bool {
	if len(raw) < minPositiveWorkTextBytes || len(raw)%16 != 0 {
		return false
	}
	for off := 0; off+16 <= len(raw); off += 16 {
		lo := binary.LittleEndian.Uint64(raw[off : off+8])
		hi := binary.LittleEndian.Uint64(raw[off+8 : off+16])
		if lo == 0 && hi == 0 {
			continue
		}
		op12 := lo & sassOpcodeMaskLow12
		if op12 == sassOpcodeExitMasked || op12 == sassOpcodeNopMasked {
			continue
		}
		return true
	}
	return false
}

func sectionForEntry(secName, prefix, entry string) bool {
	if entry == "" {
		return true
	}
	if strings.HasPrefix(secName, prefix+".") {
		return secName == prefix+"."+entry
	}
	return true
}

func auditCallgraphSection(c *Cubin, sec *elf.Section) error {
	raw, err := c.SectionBytes(sec)
	if err != nil {
		return err
	}
	if len(raw) == 0 {
		return nil
	}
	if len(raw)%8 != 0 {
		return fmt.Errorf("malformed %s length %d", sec.Name, len(raw))
	}
	var syms []elf.Symbol
	var symsLoaded bool
	for i := 0; i < len(raw); i += 8 {
		x := int32(binary.LittleEndian.Uint32(raw[i : i+4]))
		y := int32(binary.LittleEndian.Uint32(raw[i+4 : i+8]))
		if x == 0 && (y == 0 || (y <= -1 && y >= -4)) {
			continue
		}
		if x > 0 && y > 0 {
			if !symsLoaded {
				syms, _ = c.File.Symbols()
				symsLoaded = true
			}
			idx := int(y) - 1
			if idx >= 0 && idx < len(syms) {
				sym := syms[idx]
				if elf.ST_BIND(sym.Info) == elf.STB_LOCAL && strings.HasPrefix(sym.Name, "__cuda_sm") {
					continue
				}
			}
		}
		return fmt.Errorf("non-leaf callgraph entry (%d, %d) in %s", x, y, sec.Name)
	}
	return nil
}

func validateAuditABI(report *Cubin7VectorReport, rawParams []SlotParamSpec, profile ABIProfile, addViolation func(error, string)) {
	want, ok := ABIProfileLayout(profile)
	if !ok {
		report.Params = rawParams
		return
	}
	sorted, violations := validateParamLayout(rawParams, want)
	report.Params = sorted
	if len(violations) > 0 {
		sentinel := ErrSlotABIParamMismatch
		if isKnownABICrossBind(profile, sorted) {
			sentinel = ErrAuditABICrossBind
		}
		addViolation(sentinel, fmt.Sprintf("profile %s: %s", profile, strings.Join(violations, "; ")))
	}
}

var allKnownABIProfiles = []ABIProfile{
	ABIProfileSlot8,
	ABIProfileRow3Ptr,
	ABIProfileRow4Ptr,
	ABIProfileRuntimeRMSNorm,
	ABIProfileRuntimeAdd,
	ABIProfileRuntimeAdd3,
	ABIProfileRuntimeFusedResidualRMSNorm,
	ABIProfileRuntimeQ8_0GEMV,
	ABIProfileRuntimeQ4KGEMV,
}

func isKnownABICrossBind(profile ABIProfile, sortedParams []SlotParamSpec) bool {
	gotParamCount := len(sortedParams)
	switch profile {
	case ABIProfileSlot8:
		if gotParamCount == TIRRow3PtrArgCount || gotParamCount == TIRRow4PtrArgCount {
			return true
		}
	case ABIProfileRow3Ptr:
		if gotParamCount == FakSlotArgPackCount || gotParamCount == TIRRow4PtrArgCount {
			return true
		}
	case ABIProfileRow4Ptr:
		if gotParamCount == FakSlotArgPackCount || gotParamCount == TIRRow3PtrArgCount {
			return true
		}
	}
	for _, other := range allKnownABIProfiles {
		if other == profile {
			continue
		}
		layout, ok := ABIProfileLayout(other)
		if !ok {
			continue
		}
		if _, violations := validateParamLayout(sortedParams, layout); len(violations) == 0 {
			return true
		}
	}
	return false
}

func validateParamLayout(params []SlotParamSpec, want []SlotParamSpec) ([]SlotParamSpec, []string) {
	sorted := append([]SlotParamSpec(nil), params...)
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && sorted[j].Ordinal < sorted[j-1].Ordinal; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	var violations []string
	if len(sorted) != len(want) {
		violations = append(violations, fmt.Sprintf("param count %d, want %d", len(sorted), len(want)))
	}
	byOrd := make(map[uint16]SlotParamSpec, len(sorted))
	for _, p := range sorted {
		if _, dup := byOrd[p.Ordinal]; dup {
			violations = append(violations, fmt.Sprintf("duplicate ordinal %d", p.Ordinal))
			continue
		}
		byOrd[p.Ordinal] = p
	}
	for _, exp := range want {
		got, ok := byOrd[exp.Ordinal]
		if !ok {
			violations = append(violations, fmt.Sprintf("missing ordinal %d", exp.Ordinal))
			continue
		}
		if got.Offset != exp.Offset {
			violations = append(violations, fmt.Sprintf("param %d offset %d, want %d", exp.Ordinal, got.Offset, exp.Offset))
		}
		if got.Size != exp.Size {
			violations = append(violations, fmt.Sprintf("param %d size %d, want %d", exp.Ordinal, got.Size, exp.Size))
		}
	}
	return sorted, violations
}

func findSectionByName(c *Cubin, name string) *elf.Section {
	for _, s := range c.File.Sections {
		if s.Type != elf.SHT_NULL && s.Name == name {
			return s
		}
	}
	return nil
}

func DetectPTXTrapStub(ptx []byte) string {
	clean, err := stripPTXComments(string(ptx))
	if err != nil {
		clean = string(ptx)
	}
	for _, line := range strings.Split(clean, "\n") {
		parts := strings.Split(line, ";")
		if len(parts) < 2 {
			continue
		}
		for _, part := range parts[:len(parts)-1] {
			stmt := strings.TrimSpace(part)
			if brace := strings.LastIndexByte(stmt, '{'); brace >= 0 {
				stmt = strings.TrimSpace(stmt[brace+1:])
			}
			if stmt == "" {
				continue
			}
			if stmt == "trap" || strings.HasSuffix(stmt, " trap") || strings.HasSuffix(stmt, "\ttrap") {
				return "trap;"
			}
			if stmt == "brkpt" || strings.HasSuffix(stmt, " brkpt") || strings.HasSuffix(stmt, "\tbrkpt") {
				return "brkpt;"
			}
		}
	}
	return ""
}

func isForbiddenMutableSection(s *elf.Section) bool {
	if s == nil || s.Type == elf.SHT_NULL || s.Size == 0 {
		return false
	}
	if s.Name == ".bss" || strings.HasPrefix(s.Name, ".bss.") ||
		s.Name == ".data" || strings.HasPrefix(s.Name, ".data.") {
		return true
	}
	if s.Type == SHT_CUDA_GLOBAL || s.Type == SHT_CUDA_GLOBAL_INIT {
		return true
	}
	if s.Type == elf.SHT_NOBITS &&
		!strings.HasPrefix(s.Name, localSectionPrefix) &&
		!strings.HasPrefix(s.Name, sharedSectionPrefix) &&
		!strings.HasPrefix(s.Name, reservedSmemSectionPrefix) {
		return true
	}
	return false
}

var forbiddenDeviceRuntimeSymbols = map[string]struct{}{
	"malloc":        {},
	"free":          {},
	"vprintf":       {},
	"printf":        {},
	"__assertfail":  {},
	"__assert_fail": {},
	"assertfail":    {},
}

func scanCubinForbiddenDeviceSymbols(c *Cubin) ([]string, error) {
	var found []string
	loaders := []func() ([]elf.Symbol, error){
		c.File.Symbols,
		c.File.DynamicSymbols,
	}
	for _, load := range loaders {
		syms, err := load()
		if err != nil {
			if errors.Is(err, elf.ErrNoSymbols) {
				continue
			}
			return nil, err
		}
		for _, sym := range syms {
			if _, bad := forbiddenDeviceRuntimeSymbols[sym.Name]; bad {
				found = append(found, sym.Name)
			}
		}
	}
	return found, nil
}
