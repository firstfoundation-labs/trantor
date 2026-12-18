package enginekit

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

type DriverImplementation string

const (
	DriverImplNVIDIAProprietary DriverImplementation = "nvidia_proprietary"
	DriverImplNVIDIAOpen        DriverImplementation = "nvidia_open"
	DriverImplNVDriver          DriverImplementation = "nvdriver"
	DriverImplAMDGPU            DriverImplementation = "amdgpu"
	DriverImplI915              DriverImplementation = "i915"
	DriverImplXE                DriverImplementation = "xe"
	DriverImplAppleAGX          DriverImplementation = "apple_agx"
	DriverImplUnknown           DriverImplementation = "unknown"
)

func SupportedDriverImplementations() []DriverImplementation {
	return []DriverImplementation{
		DriverImplNVIDIAProprietary,
		DriverImplNVIDIAOpen,
		DriverImplNVDriver,
		DriverImplAMDGPU,
		DriverImplI915,
		DriverImplXE,
		DriverImplAppleAGX,
		DriverImplUnknown,
	}
}

func (d DriverImplementation) Valid() bool {
	return slices.Contains(SupportedDriverImplementations(), d)
}

type DriverProvenance struct {
	Implementation DriverImplementation `json:"implementation"`
	ModuleName     string               `json:"module_name,omitempty"`
	DriverVersion  string               `json:"driver_version,omitempty"`
	KernelRelease  string               `json:"kernel_release,omitempty"`
	ModuleSHA256   string               `json:"module_sha256,omitempty"`
	GSPMode        string               `json:"gsp_mode,omitempty"`
	GSPFirmwareVer string               `json:"gsp_firmware_ver,omitempty"`
	UVMBridgeABI   string               `json:"uvm_bridge_abi,omitempty"`
	KernelTainted  bool                 `json:"kernel_tainted"`
	StockClocks    bool                 `json:"stock_clocks"`
	Flags          map[string]string    `json:"flags,omitempty"`
}

type DriverCapabilities struct {
	MinCUDAABI        string   `json:"min_cuda_abi,omitempty"`
	MinPTXISA         string   `json:"min_ptx_isa,omitempty"`
	VMMExportPOSIXFD  bool     `json:"vmm_export_posix_fd,omitempty"`
	VMMGranularityMiB int      `json:"vmm_granularity_mib,omitempty"`
	PeerToPeer        bool     `json:"peer_to_peer,omitempty"`
	CUDAGraphs        bool     `json:"cuda_graphs,omitempty"`
	EBPFStructOps     bool     `json:"ebpf_struct_ops,omitempty"`
	Features          []string `json:"features,omitempty"`
}

type DriverErrorToken string

const (
	TokenDriverProvenanceUntrusted     DriverErrorToken = "DRIVER_PROVENANCE_UNTRUSTED"
	TokenDriverCapabilityMismatch      DriverErrorToken = "DRIVER_CAPABILITY_MISMATCH"
	TokenKernelModuleForbiddenInBundle DriverErrorToken = "KERNEL_MODULE_FORBIDDEN_IN_BUNDLE"
	TokenEnvelopeMismatch              DriverErrorToken = "ENVELOPE_MISMATCH"
)

type DriverError struct {
	Token  DriverErrorToken
	Code   Code
	Op     string
	Reason string
}

var (
	ErrDriverProvenanceUntrusted     = &DriverError{Token: TokenDriverProvenanceUntrusted, Code: CodePolicyViolation}
	ErrDriverCapabilityMismatch      = &DriverError{Token: TokenDriverCapabilityMismatch, Code: CodeUnsupported}
	ErrKernelModuleForbiddenInBundle = &DriverError{Token: TokenKernelModuleForbiddenInBundle, Code: CodePolicyViolation}
	ErrEnvelopeMismatch              = &DriverError{Token: TokenEnvelopeMismatch, Code: CodeConflict}
)

func (e *DriverError) Error() string {
	if e == nil {
		return "<nil>"
	}
	if e.Op != "" {
		return fmt.Sprintf("enginekit %s: %s: %s: %s", e.Code, e.Op, e.Token, e.Reason)
	}
	return fmt.Sprintf("enginekit %s: %s: %s", e.Code, e.Token, e.Reason)
}

func (e *DriverError) Is(target error) bool {
	t, ok := target.(*DriverError)
	if !ok || e == nil || t == nil {
		return false
	}
	return e.Token == t.Token
}

func (e *DriverError) Unwrap() error {
	if e == nil {
		return nil
	}
	return &Error{
		Code: e.Code,
		Op:   e.Op,
		Err:  errors.New(string(e.Token) + ": " + e.Reason),
	}
}

func newDriverError(token DriverErrorToken, code Code, op, reason string) error {
	return &DriverError{
		Token:  token,
		Code:   code,
		Op:     op,
		Reason: reason,
	}
}

func ValidateDriverProvenance(p DriverProvenance) error {
	if !p.Implementation.Valid() {
		return newDriverError(
			TokenDriverProvenanceUntrusted,
			CodePolicyViolation,
			"driver.provenance",
			fmt.Sprintf("invalid driver implementation %q", p.Implementation),
		)
	}
	if p.Implementation == DriverImplUnknown {
		return newDriverError(
			TokenDriverProvenanceUntrusted,
			CodePolicyViolation,
			"driver.provenance",
			"unknown driver implementation is untrusted",
		)
	}
	if strings.TrimSpace(p.ModuleName) == "" {
		return newDriverError(
			TokenDriverProvenanceUntrusted,
			CodePolicyViolation,
			"driver.provenance",
			"module_name is required",
		)
	}
	if strings.TrimSpace(p.DriverVersion) == "" {
		return newDriverError(
			TokenDriverProvenanceUntrusted,
			CodePolicyViolation,
			"driver.provenance",
			"driver_version is required",
		)
	}
	if strings.TrimSpace(p.KernelRelease) == "" {
		return newDriverError(
			TokenDriverProvenanceUntrusted,
			CodePolicyViolation,
			"driver.provenance",
			"kernel_release is required",
		)
	}
	if !isValidSHA256Digest(p.ModuleSHA256) {
		return newDriverError(
			TokenDriverProvenanceUntrusted,
			CodePolicyViolation,
			"driver.provenance",
			fmt.Sprintf("invalid module_sha256 %q", p.ModuleSHA256),
		)
	}
	if p.KernelTainted {
		return newDriverError(
			TokenDriverProvenanceUntrusted,
			CodePolicyViolation,
			"driver.provenance",
			"kernel is tainted",
		)
	}
	return nil
}

func ValidateDriverCapabilities(c DriverCapabilities) error {
	if c.VMMGranularityMiB < 0 {
		return newDriverError(
			TokenDriverCapabilityMismatch,
			CodeUnsupported,
			"driver.capabilities",
			fmt.Sprintf("negative vmm_granularity_mib %d", c.VMMGranularityMiB),
		)
	}
	if strings.TrimSpace(c.MinCUDAABI) != "" {
		if _, err := parseDottedVersion(c.MinCUDAABI); err != nil {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("invalid min_cuda_abi %q: %v", c.MinCUDAABI, err),
			)
		}
	}
	if strings.TrimSpace(c.MinPTXISA) != "" {
		if _, err := parseDottedVersion(c.MinPTXISA); err != nil {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("invalid min_ptx_isa %q: %v", c.MinPTXISA, err),
			)
		}
	}
	for i, feat := range c.Features {
		if strings.TrimSpace(feat) == "" {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("features[%d] is empty", i),
			)
		}
	}
	return nil
}

func CheckDriverCapabilities(provided, required DriverCapabilities) error {
	if err := ValidateDriverCapabilities(provided); err != nil {
		return err
	}
	if err := ValidateDriverCapabilities(required); err != nil {
		return err
	}
	if req := strings.TrimSpace(required.MinCUDAABI); req != "" {
		prov := strings.TrimSpace(provided.MinCUDAABI)
		if prov == "" {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("missing provided min_cuda_abi for required %s", req),
			)
		}
		cmp, err := compareDottedVersion(prov, req)
		if err != nil || cmp < 0 {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("cuda_abi %s < required %s", prov, req),
			)
		}
	}
	if req := strings.TrimSpace(required.MinPTXISA); req != "" {
		prov := strings.TrimSpace(provided.MinPTXISA)
		if prov == "" {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("missing provided min_ptx_isa for required %s", req),
			)
		}
		cmp, err := compareDottedVersion(prov, req)
		if err != nil || cmp < 0 {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("ptx_isa %s < required %s", prov, req),
			)
		}
	}
	if required.VMMExportPOSIXFD && !provided.VMMExportPOSIXFD {
		return newDriverError(
			TokenDriverCapabilityMismatch,
			CodeUnsupported,
			"driver.capabilities",
			"vmm_export_posix_fd required but not provided",
		)
	}
	if required.VMMGranularityMiB > 0 {
		if provided.VMMGranularityMiB <= 0 || provided.VMMGranularityMiB > required.VMMGranularityMiB {
			return newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"driver.capabilities",
				fmt.Sprintf("vmm_granularity_mib %d does not satisfy required <= %d", provided.VMMGranularityMiB, required.VMMGranularityMiB),
			)
		}
	}
	if required.PeerToPeer && !provided.PeerToPeer {
		return newDriverError(
			TokenDriverCapabilityMismatch,
			CodeUnsupported,
			"driver.capabilities",
			"peer_to_peer required but not provided",
		)
	}
	if required.CUDAGraphs && !provided.CUDAGraphs {
		return newDriverError(
			TokenDriverCapabilityMismatch,
			CodeUnsupported,
			"driver.capabilities",
			"cuda_graphs required but not provided",
		)
	}
	if required.EBPFStructOps && !provided.EBPFStructOps {
		return newDriverError(
			TokenDriverCapabilityMismatch,
			CodeUnsupported,
			"driver.capabilities",
			"ebpf_struct_ops required but not provided",
		)
	}
	if len(required.Features) > 0 {
		avail := make(map[string]bool, len(provided.Features))
		for _, f := range provided.Features {
			avail[strings.TrimSpace(f)] = true
		}
		for _, reqFeat := range required.Features {
			f := strings.TrimSpace(reqFeat)
			if !avail[f] {
				return newDriverError(
					TokenDriverCapabilityMismatch,
					CodeUnsupported,
					"driver.capabilities",
					fmt.Sprintf("missing required driver feature %q", f),
				)
			}
		}
	}
	return nil
}

func CheckEnvelopeCompatibility(a, b DriverProvenance) error {
	if !a.Implementation.Valid() || !b.Implementation.Valid() {
		return newDriverError(
			TokenEnvelopeMismatch,
			CodeConflict,
			"driver.envelope",
			fmt.Sprintf("invalid implementation in envelope comparison (%q vs %q)", a.Implementation, b.Implementation),
		)
	}
	if a.Implementation != b.Implementation {
		return newDriverError(
			TokenEnvelopeMismatch,
			CodeConflict,
			"driver.envelope",
			fmt.Sprintf("implementation mismatch: %q vs %q", a.Implementation, b.Implementation),
		)
	}
	if a.StockClocks != b.StockClocks {
		return newDriverError(
			TokenEnvelopeMismatch,
			CodeConflict,
			"driver.envelope",
			fmt.Sprintf("stock_clocks mismatch: %t vs %t", a.StockClocks, b.StockClocks),
		)
	}
	if a.KernelTainted != b.KernelTainted {
		return newDriverError(
			TokenEnvelopeMismatch,
			CodeConflict,
			"driver.envelope",
			fmt.Sprintf("kernel_tainted mismatch: %t vs %t", a.KernelTainted, b.KernelTainted),
		)
	}
	return nil
}

func RejectKernelModuleInBundle(bundle KernelBundle) error {
	for _, op := range bundle.Ops {
		if err := CheckKernelBundleOpNoKernelModule(op, nil); err != nil {
			return err
		}
	}
	return nil
}

func CheckKernelBundleOpNoKernelModule(op KernelBundleOp, resolvedPayload []byte) error {
	if isKernelModulePath(op.SourcePath) {
		return newDriverError(
			TokenKernelModuleForbiddenInBundle,
			CodePolicyViolation,
			"bundle.stage",
			fmt.Sprintf("op %q source_path %q references a kernel module", op.Slot, op.SourcePath),
		)
	}
	if isKernelModulePath(op.PTXPath) {
		return newDriverError(
			TokenKernelModuleForbiddenInBundle,
			CodePolicyViolation,
			"bundle.stage",
			fmt.Sprintf("op %q ptx_path %q references a kernel module", op.Slot, op.PTXPath),
		)
	}
	if isKernelModuleBytes(op.PTX) {
		return newDriverError(
			TokenKernelModuleForbiddenInBundle,
			CodePolicyViolation,
			"bundle.stage",
			fmt.Sprintf("op %q ptx contains a kernel module ELF payload", op.Slot),
		)
	}
	if isKernelModuleBytes([]byte(op.PTXText)) {
		return newDriverError(
			TokenKernelModuleForbiddenInBundle,
			CodePolicyViolation,
			"bundle.stage",
			fmt.Sprintf("op %q ptx_text contains a kernel module ELF payload", op.Slot),
		)
	}
	if len(resolvedPayload) > 0 && isKernelModuleBytes(resolvedPayload) {
		return newDriverError(
			TokenKernelModuleForbiddenInBundle,
			CodePolicyViolation,
			"bundle.stage",
			fmt.Sprintf("op %q resolved payload contains a kernel module ELF payload", op.Slot),
		)
	}
	return nil
}

func isKernelModulePath(p string) bool {
	trimmed := strings.ToLower(strings.TrimSpace(p))
	if trimmed == "" {
		return false
	}
	base := filepath.Base(trimmed)
	return strings.HasSuffix(base, ".ko") ||
		strings.HasSuffix(base, ".ko.xz") ||
		strings.HasSuffix(base, ".ko.zst") ||
		strings.HasSuffix(base, ".ko.gz")
}

func isKernelModuleBytes(b []byte) bool {
	if len(b) < 18 {
		return false
	}
	if b[0] != 0x7f || b[1] != 'E' || b[2] != 'L' || b[3] != 'F' {
		return false
	}
	var eType uint16
	switch b[5] {
	case 1:
		eType = binary.LittleEndian.Uint16(b[16:18])
	case 2:
		eType = binary.BigEndian.Uint16(b[16:18])
	default:
		return true
	}
	if eType == 1 {
		return true
	}
	return bytes.Contains(b, []byte(".modinfo")) ||
		bytes.Contains(b, []byte("__this_module")) ||
		bytes.Contains(b, []byte("vermagic="))
}

func isValidSHA256Digest(raw string) bool {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(s, "sha256:")
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func parseDottedVersion(raw string) ([]int, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil, errors.New("empty version")
	}
	parts := strings.Split(s, ".")
	out := make([]int, len(parts))
	for i, part := range parts {
		if part == "" {
			return nil, fmt.Errorf("empty version component in %q", raw)
		}
		v, err := strconv.Atoi(part)
		if err != nil || v < 0 {
			return nil, fmt.Errorf("invalid version component %q", part)
		}
		out[i] = v
	}
	return out, nil
}

func compareDottedVersion(a, b string) (int, error) {
	va, err := parseDottedVersion(a)
	if err != nil {
		return 0, err
	}
	vb, err := parseDottedVersion(b)
	if err != nil {
		return 0, err
	}
	n := len(va)
	if len(vb) > n {
		n = len(vb)
	}
	for i := 0; i < n; i++ {
		var ai, bi int
		if i < len(va) {
			ai = va[i]
		}
		if i < len(vb) {
			bi = vb[i]
		}
		if ai < bi {
			return -1, nil
		}
		if ai > bi {
			return 1, nil
		}
	}
	return 0, nil
}

func cloneDriverProvenance(p *DriverProvenance) *DriverProvenance {
	if p == nil {
		return nil
	}
	c := *p
	c.Flags = maps.Clone(p.Flags)
	return &c
}

func cloneDriverCapabilities(c *DriverCapabilities) *DriverCapabilities {
	if c == nil {
		return nil
	}
	out := *c
	out.Features = slices.Clone(c.Features)
	return &out
}
