package cubinelf

import (
	"bytes"
	"debug/elf"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

const (
	FakSlotArgPackCount = 8
	FakSlotArgPackBytes = 60

	nvInfoSectionPrefix = ".nv.info."
	nvInfoGlobalSection = ".nv.info"
)

var (
	ErrSlotABIMissingKernel    = errors.New("cubinelf: target kernel not found")
	ErrSlotABIMissingNVInfo    = errors.New("cubinelf: target .nv.info section not found")
	ErrSlotABIParamMismatch    = errors.New("cubinelf: kernel parameter layout does not match FakSlotArgPack")
	ErrSlotABICDPForbidden     = errors.New("cubinelf: CUDA dynamic parallelism is forbidden in slot kernels")
	ErrSlotABIPTXInvalid       = errors.New("cubinelf: invalid PTX kernel image")
	ErrSlotABISpillForbidden   = errors.New("cubinelf: local stack frame / register spill is forbidden in slot kernels")
	ErrSlotABIRegCountExceeded = errors.New("cubinelf: register count exceeds slot cap")
	ErrSlotABISMArchMismatch   = errors.New("cubinelf: target SM architecture mismatch")
)

type SlotABIPolicy struct {
	RequireZeroSpill bool
	MaxRegCount      uint32
	ExpectedSMArch   uint32
}

type SlotParamSpec struct {
	Ordinal uint16 `json:"ordinal"`
	Offset  uint16 `json:"offset"`
	Size    uint16 `json:"size"`
	Name    string `json:"name,omitempty"`
}

type SlotABIReport struct {
	Format      string          `json:"format"`
	Entry       string          `json:"entry"`
	SMArch      uint32          `json:"sm_arch,omitempty"`
	FrameSize   uint32          `json:"frame_size"`
	HasFrame    bool            `json:"has_frame,omitempty"`
	RegCount    uint32          `json:"reg_count,omitempty"`
	HasRegCount bool            `json:"has_reg_count,omitempty"`
	HasLocalMem bool            `json:"has_local_mem,omitempty"`
	Params      []SlotParamSpec `json:"params,omitempty"`
	HasCDP      bool            `json:"has_cdp"`
	CDPSymbols  []string        `json:"cdp_symbols,omitempty"`
	Passed      bool            `json:"passed"`
	Violations  []string        `json:"violations,omitempty"`
}

func FakSlotArgPackLayout() []SlotParamSpec {
	return []SlotParamSpec{
		{Ordinal: 0, Offset: 0, Size: 8, Name: "u64"},
		{Ordinal: 1, Offset: 8, Size: 8, Name: "u64"},
		{Ordinal: 2, Offset: 16, Size: 8, Name: "u64"},
		{Ordinal: 3, Offset: 24, Size: 8, Name: "u64"},
		{Ordinal: 4, Offset: 32, Size: 8, Name: "u64"},
		{Ordinal: 5, Offset: 40, Size: 8, Name: "u64"},
		{Ordinal: 6, Offset: 48, Size: 8, Name: "u64"},
		{Ordinal: 7, Offset: 56, Size: 4, Name: "u32"},
	}
}

var forbiddenCDPSymbols = map[string]struct{}{
	"cudaLaunchDevice":          {},
	"cudaLaunchDeviceV2":        {},
	"cudaGetParameterBuffer":    {},
	"cudaGetParameterBufferV2":  {},
	"cudaDeviceSynchronize":     {},
	"cudaStreamCreateWithFlags": {},
}

func isForbiddenCDPSymbol(name string) bool {
	if name == "" {
		return false
	}
	if _, ok := forbiddenCDPSymbols[name]; ok {
		return true
	}
	return strings.HasPrefix(name, "cudaLaunchDevice") || strings.HasPrefix(name, "cudaGetParameterBuffer")
}

func VerifyImageSlotABI(image []byte, entry string) (SlotABIReport, error) {
	return VerifyImageSlotABIWithPolicy(image, entry, SlotABIPolicy{})
}

func VerifyImageSlotABIWithPolicy(image []byte, entry string, policy SlotABIPolicy) (SlotABIReport, error) {
	if len(image) >= 4 && image[0] == 0x7f && image[1] == 'E' && image[2] == 'L' && image[3] == 'F' {
		return VerifyCubinSlotABIWithPolicy(image, entry, policy)
	}
	return VerifyPTXSlotABIWithPolicy(image, entry, policy)
}

func VerifyCubinSlotABI(raw []byte, entry string) (SlotABIReport, error) {
	return VerifyCubinSlotABIWithPolicy(raw, entry, SlotABIPolicy{})
}

func VerifyCubinSlotABIWithPolicy(raw []byte, entry string, policy SlotABIPolicy) (SlotABIReport, error) {
	c, err := OpenCubin(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		return SlotABIReport{
			Format:     "cubin",
			Entry:      strings.TrimSpace(entry),
			Violations: []string{err.Error()},
		}, err
	}
	defer c.Close()
	return VerifyOpenedCubinSlotABIWithPolicy(c, entry, policy)
}

func VerifyOpenedCubinSlotABI(c *Cubin, entry string) (SlotABIReport, error) {
	return VerifyOpenedCubinSlotABIWithPolicy(c, entry, SlotABIPolicy{})
}

func VerifyOpenedCubinSlotABIWithPolicy(c *Cubin, entry string, policy SlotABIPolicy) (SlotABIReport, error) {
	entry = strings.TrimSpace(entry)
	if c == nil || c.File == nil {
		return SlotABIReport{
			Format:     "cubin",
			Entry:      entry,
			Violations: []string{ErrCubinNilReader.Error()},
		}, ErrCubinNilReader
	}

	report := SlotABIReport{
		Format: "cubin",
		Entry:  entry,
		SMArch: c.SMArch,
	}

	resolvedEntry, err := findCubinTextKernel(c, entry)
	if err != nil {
		report.Violations = append(report.Violations, err.Error())
		return report, err
	}
	report.Entry = resolvedEntry

	kernelNVInfo := findCubinNVInfoSection(c, nvInfoSectionPrefix+resolvedEntry)
	if kernelNVInfo == nil {
		err := fmt.Errorf("%w: missing %s%s", ErrSlotABIMissingNVInfo, nvInfoSectionPrefix, resolvedEntry)
		report.Violations = append(report.Violations, err.Error())
		return report, err
	}

	kernelSymIdx := findCubinKernelSymbolIndex(c, resolvedEntry)

	cdpSeen := make(map[string]struct{})
	kernelMeta, err := scanCubinNVInfoSection(c, kernelNVInfo, true, kernelSymIdx)
	if err != nil {
		report.Violations = append(report.Violations, err.Error())
		return report, err
	}
	recordCDPFinding(&report, cdpSeen, kernelMeta.cdpAttrs, kernelNVInfo.Name)
	mergeCubinNVInfoMeta(&report, kernelMeta)

	if globalNVInfo := findCubinNVInfoSection(c, nvInfoGlobalSection); globalNVInfo != nil && globalNVInfo != kernelNVInfo {
		globalMeta, err := scanCubinNVInfoSection(c, globalNVInfo, false, kernelSymIdx)
		if err != nil {
			report.Violations = append(report.Violations, err.Error())
			return report, err
		}
		recordCDPFinding(&report, cdpSeen, globalMeta.cdpAttrs, globalNVInfo.Name)
		mergeCubinNVInfoMeta(&report, globalMeta)
	}

	symCDP, err := scanCubinSymbolTables(c)
	if err != nil {
		report.Violations = append(report.Violations, err.Error())
		return report, err
	}
	recordCDPFinding(&report, cdpSeen, symCDP, "symtab")

	sortedParams, paramViolations := validateSlotParamSpecs(kernelMeta.params)
	report.Params = sortedParams
	report.Violations = append(report.Violations, paramViolations...)

	policyErrs := evaluateSlotABIPolicy(&report, policy, true)

	finalErr := finalizeSlotABIError(report.HasCDP, report.CDPSymbols, paramViolations, policyErrs)
	report.Passed = finalErr == nil
	return report, finalErr
}

func findCubinTextKernel(c *Cubin, entry string) (string, error) {
	if entry != "" {
		wantName := textSectionPrefix + entry
		for _, s := range c.File.Sections {
			if s.Type != elf.SHT_NULL && s.Name == wantName {
				return entry, nil
			}
		}
		return "", fmt.Errorf("%w: missing %s", ErrSlotABIMissingKernel, wantName)
	}

	var resolved string
	for _, s := range c.File.Sections {
		if s.Type != elf.SHT_NULL && strings.HasPrefix(s.Name, textSectionPrefix) && len(s.Name) > len(textSectionPrefix) {
			if resolved != "" {
				return "", fmt.Errorf("%w: multiple .text.* kernels require explicit entry", ErrSlotABIMissingKernel)
			}
			resolved = strings.TrimPrefix(s.Name, textSectionPrefix)
		}
	}
	if resolved == "" {
		return "", fmt.Errorf("%w: no .text.<kernel> section found", ErrSlotABIMissingKernel)
	}
	return resolved, nil
}

func findCubinNVInfoSection(c *Cubin, name string) *elf.Section {
	var fallback *elf.Section
	for _, s := range c.File.Sections {
		if s.Type == elf.SHT_NULL || s.Name != name {
			continue
		}
		if s.Type == SHT_CUDA_INFO {
			return s
		}
		if fallback == nil {
			fallback = s
		}
	}
	return fallback
}

type cubinNVInfoScan struct {
	params      []SlotParamSpec
	cdpAttrs    []string
	frameSize   uint32
	hasFrame    bool
	regCount    uint32
	hasRegCount bool
}

func findCubinKernelSymbolIndex(c *Cubin, entry string) uint32 {
	syms, err := c.File.Symbols()
	if err != nil {
		return 0
	}
	for i, sym := range syms {
		if sym.Name == entry {
			return uint32(i + 1)
		}
	}
	return 0
}

func mergeCubinNVInfoMeta(report *SlotABIReport, meta cubinNVInfoScan) {
	if meta.hasFrame {
		if !report.HasFrame || meta.frameSize > report.FrameSize {
			report.FrameSize = meta.frameSize
		}
		report.HasFrame = true
	}
	if meta.hasRegCount {
		if !report.HasRegCount || meta.regCount > report.RegCount {
			report.RegCount = meta.regCount
		}
		report.HasRegCount = true
	}
}

func scanCubinNVInfoSection(c *Cubin, sec *elf.Section, isKernelSection bool, kernelSymIdx uint32) (cubinNVInfoScan, error) {
	raw, err := c.SectionBytes(sec)
	if err != nil {
		return cubinNVInfoScan{}, fmt.Errorf("%s: %w", sec.Name, err)
	}
	var out cubinNVInfoScan
	for entry, iterErr := range IterNVInfo(raw) {
		if iterErr != nil {
			return cubinNVInfoScan{}, fmt.Errorf("%s: %w", sec.Name, iterErr)
		}
		switch entry.Attr {
		case EIATTR_KPARAM_INFO:
			if !isKernelSection {
				continue
			}
			kp, decErr := DecodeKParamInfo(entry)
			if decErr != nil {
				return cubinNVInfoScan{}, fmt.Errorf("%s: %w", sec.Name, decErr)
			}
			out.params = append(out.params, SlotParamSpec{
				Ordinal: kp.Ordinal,
				Offset:  kp.Offset,
				Size:    kp.Size,
			})
		case EIATTR_FRAME_SIZE:
			fs, decErr := DecodeFrameSize(entry)
			if decErr != nil {
				return cubinNVInfoScan{}, fmt.Errorf("%s: %w", sec.Name, decErr)
			}
			if isKernelSection || kernelSymIdx == 0 || fs.SymbolIndex == 0 || fs.SymbolIndex == kernelSymIdx {
				if !out.hasFrame || fs.FrameSize > out.frameSize {
					out.frameSize = fs.FrameSize
				}
				out.hasFrame = true
			}
		case EIATTR_REGCOUNT:
			rc, decErr := DecodeRegCount(entry)
			if decErr != nil {
				return cubinNVInfoScan{}, fmt.Errorf("%s: %w", sec.Name, decErr)
			}
			if isKernelSection || kernelSymIdx == 0 || rc.SymbolIndex == 0 || rc.SymbolIndex == kernelSymIdx {
				if !out.hasRegCount || rc.RegCount > out.regCount {
					out.regCount = rc.RegCount
				}
				out.hasRegCount = true
			}
		case EIATTR_NEED_CNP_WRAPPER, EIATTR_NEED_CNP_PATCH:
			out.cdpAttrs = append(out.cdpAttrs, entry.Attr.String())
		}
	}
	return out, nil
}

func scanCubinSymbolTables(c *Cubin) ([]string, error) {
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
			if isForbiddenCDPSymbol(sym.Name) {
				found = append(found, sym.Name)
			}
		}
	}
	return found, nil
}

func recordCDPFinding(report *SlotABIReport, seen map[string]struct{}, items []string, source string) {
	for _, item := range items {
		report.HasCDP = true
		if _, ok := seen[item]; !ok {
			seen[item] = struct{}{}
			report.CDPSymbols = append(report.CDPSymbols, item)
		}
		report.Violations = append(report.Violations, fmt.Sprintf("forbidden CDP reference %s (%s)", item, source))
	}
}

func validateSlotParamSpecs(params []SlotParamSpec) ([]SlotParamSpec, []string) {
	sorted := slices.Clone(params)
	slices.SortFunc(sorted, func(a, b SlotParamSpec) int {
		if a.Ordinal != b.Ordinal {
			return int(a.Ordinal) - int(b.Ordinal)
		}
		if a.Offset != b.Offset {
			return int(a.Offset) - int(b.Offset)
		}
		return int(a.Size) - int(b.Size)
	})

	want := FakSlotArgPackLayout()
	var violations []string
	if len(sorted) != len(want) {
		violations = append(violations, fmt.Sprintf("param count %d, want %d", len(sorted), len(want)))
	}

	byOrdinal := make(map[uint16]SlotParamSpec, len(sorted))
	for _, p := range sorted {
		if _, dup := byOrdinal[p.Ordinal]; dup {
			violations = append(violations, fmt.Sprintf("duplicate param ordinal %d", p.Ordinal))
			continue
		}
		byOrdinal[p.Ordinal] = p
		if int(p.Ordinal) >= len(want) {
			violations = append(violations, fmt.Sprintf("unexpected param ordinal %d", p.Ordinal))
		}
	}

	for _, exp := range want {
		got, ok := byOrdinal[exp.Ordinal]
		if !ok {
			violations = append(violations, fmt.Sprintf("missing param ordinal %d", exp.Ordinal))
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

func evaluateSlotABIPolicy(report *SlotABIReport, policy SlotABIPolicy, isCubin bool) []error {
	var errs []error
	if policy.RequireZeroSpill {
		if isCubin && report.FrameSize > 0 {
			msg := fmt.Sprintf("EIATTR_FRAME_SIZE=%d > 0", report.FrameSize)
			report.Violations = append(report.Violations, msg)
			errs = append(errs, fmt.Errorf("%w: %s", ErrSlotABISpillForbidden, msg))
		}
		if !isCubin && report.HasLocalMem {
			msg := "PTX uses .local / local memory spill"
			report.Violations = append(report.Violations, msg)
			errs = append(errs, fmt.Errorf("%w: %s", ErrSlotABISpillForbidden, msg))
		}
	}
	if policy.MaxRegCount > 0 && report.HasRegCount && report.RegCount > policy.MaxRegCount {
		msg := fmt.Sprintf("EIATTR_REGCOUNT=%d exceeds cap %d", report.RegCount, policy.MaxRegCount)
		report.Violations = append(report.Violations, msg)
		errs = append(errs, fmt.Errorf("%w: %s", ErrSlotABIRegCountExceeded, msg))
	}
	if policy.ExpectedSMArch > 0 {
		if isCubin {
			if report.SMArch != policy.ExpectedSMArch {
				msg := fmt.Sprintf("cubin sm_%d != required sm_%d", report.SMArch, policy.ExpectedSMArch)
				report.Violations = append(report.Violations, msg)
				errs = append(errs, fmt.Errorf("%w: %s", ErrSlotABISMArchMismatch, msg))
			}
		} else {
			if report.SMArch == 0 || report.SMArch > policy.ExpectedSMArch {
				msg := fmt.Sprintf("PTX target sm_%d incompatible with device sm_%d", report.SMArch, policy.ExpectedSMArch)
				report.Violations = append(report.Violations, msg)
				errs = append(errs, fmt.Errorf("%w: %s", ErrSlotABISMArchMismatch, msg))
			}
		}
	}
	return errs
}

func finalizeSlotABIError(hasCDP bool, cdpSymbols []string, paramViolations []string, extraErrs []error) error {
	var errs []error
	if hasCDP {
		errs = append(errs, fmt.Errorf("%w: %s", ErrSlotABICDPForbidden, strings.Join(cdpSymbols, ", ")))
	}
	if len(paramViolations) > 0 {
		errs = append(errs, fmt.Errorf("%w: %s", ErrSlotABIParamMismatch, strings.Join(paramViolations, "; ")))
	}
	errs = append(errs, extraErrs...)
	switch len(errs) {
	case 0:
		return nil
	case 1:
		return errs[0]
	default:
		return errors.Join(errs...)
	}
}

func VerifyPTXSlotABI(ptx []byte, entry string) (SlotABIReport, error) {
	return VerifyPTXSlotABIWithPolicy(ptx, entry, SlotABIPolicy{})
}

func VerifyPTXSlotABIWithPolicy(ptx []byte, entry string, policy SlotABIPolicy) (SlotABIReport, error) {
	entry = strings.TrimSpace(entry)
	report := SlotABIReport{
		Format: "ptx",
		Entry:  entry,
	}

	if len(bytes.TrimSpace(ptx)) == 0 {
		err := fmt.Errorf("%w: empty PTX payload", ErrSlotABIPTXInvalid)
		report.Violations = append(report.Violations, err.Error())
		return report, err
	}

	cleanPTX, err := stripPTXComments(string(ptx))
	if err != nil {
		report.Violations = append(report.Violations, err.Error())
		return report, err
	}
	if strings.TrimSpace(cleanPTX) == "" {
		err := fmt.Errorf("%w: PTX payload contains only comments", ErrSlotABIPTXInvalid)
		report.Violations = append(report.Violations, err.Error())
		return report, err
	}

	report.SMArch = parsePTXSMArch(cleanPTX)
	report.HasLocalMem = scanPTXLocalSpill(cleanPTX)

	cdpSeen := make(map[string]struct{})
	recordCDPFinding(&report, cdpSeen, scanPTXCDPSymbols(cleanPTX), "ptx")

	entries, err := findPTXEntries(cleanPTX)
	if err != nil {
		report.Violations = append(report.Violations, err.Error())
		return report, joinWithCDPError(report.HasCDP, report.CDPSymbols, err)
	}

	matched, err := selectPTXEntry(cleanPTX, entries, entry)
	if err != nil {
		report.Violations = append(report.Violations, err.Error())
		return report, joinWithCDPError(report.HasCDP, report.CDPSymbols, err)
	}
	report.Entry = matched.name

	rawParams, typeViolations, err := parsePTXParamList(matched.paramList)
	if err != nil {
		report.Violations = append(report.Violations, err.Error())
		return report, joinWithCDPError(report.HasCDP, report.CDPSymbols, err)
	}

	sortedParams, layoutViolations := validateSlotParamSpecs(rawParams)
	allParamViolations := append(layoutViolations, typeViolations...)
	report.Params = sortedParams
	report.Violations = append(report.Violations, allParamViolations...)

	policyErrs := evaluateSlotABIPolicy(&report, policy, false)

	finalErr := finalizeSlotABIError(report.HasCDP, report.CDPSymbols, allParamViolations, policyErrs)
	report.Passed = finalErr == nil
	return report, finalErr
}

func scanPTXLocalSpill(cleanPTX string) bool {
	for i := 0; i < len(cleanPTX); {
		if cleanPTX[i] == '"' {
			i = skipPTXString(cleanPTX, i)
			continue
		}
		if cleanPTX[i] == '.' && (i == 0 || !isPTXIdentOrDotByte(cleanPTX[i-1])) {
			if strings.HasPrefix(cleanPTX[i:], ".local") &&
				(i+len(".local") == len(cleanPTX) || !isPTXIdentByte(cleanPTX[i+len(".local")])) {
				return true
			}
		}
		if (cleanPTX[i] == 'l' || cleanPTX[i] == 's') && (i == 0 || !isPTXIdentOrDotByte(cleanPTX[i-1])) {
			if strings.HasPrefix(cleanPTX[i:], "ld.local") || strings.HasPrefix(cleanPTX[i:], "st.local") {
				end := i + len("ld.local")
				if end == len(cleanPTX) || !isPTXIdentByte(cleanPTX[end]) {
					return true
				}
			}
		}
		i++
	}
	return false
}

func joinWithCDPError(hasCDP bool, cdpSymbols []string, err error) error {
	if !hasCDP {
		return err
	}
	return errors.Join(fmt.Errorf("%w: %s", ErrSlotABICDPForbidden, strings.Join(cdpSymbols, ", ")), err)
}

func stripPTXComments(src string) (string, error) {
	var out strings.Builder
	out.Grow(len(src))
	inString := false
	for i := 0; i < len(src); {
		ch := src[i]
		if inString {
			out.WriteByte(ch)
			if ch == '\\' && i+1 < len(src) {
				i++
				out.WriteByte(src[i])
			} else if ch == '"' {
				inString = false
			}
			i++
			continue
		}
		if ch == '"' {
			inString = true
			out.WriteByte(ch)
			i++
			continue
		}
		if ch == '/' && i+1 < len(src) {
			if src[i+1] == '/' {
				i += 2
				for i < len(src) && src[i] != '\n' {
					i++
				}
				continue
			}
			if src[i+1] == '*' {
				end := strings.Index(src[i+2:], "*/")
				if end < 0 {
					return "", fmt.Errorf("%w: unterminated block comment", ErrSlotABIPTXInvalid)
				}
				out.WriteByte(' ')
				i += 2 + end + 2
				continue
			}
		}
		out.WriteByte(ch)
		i++
	}
	if inString {
		return "", fmt.Errorf("%w: unterminated string literal", ErrSlotABIPTXInvalid)
	}
	return out.String(), nil
}

func isASCIIWhitespace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f'
}

func isPTXIdentByte(b byte) bool {
	return (b >= 'a' && b <= 'z') ||
		(b >= 'A' && b <= 'Z') ||
		(b >= '0' && b <= '9') ||
		b == '_' || b == '$'
}

func isPTXIdentOrDotByte(b byte) bool {
	return isPTXIdentByte(b) || b == '.'
}

func skipPTXString(s string, i int) int {
	i++
	for i < len(s) {
		if s[i] == '\\' && i+1 < len(s) {
			i += 2
			continue
		}
		if s[i] == '"' {
			return i + 1
		}
		i++
	}
	return len(s)
}

func skipASCIIWhitespace(s string, i int) int {
	for i < len(s) && isASCIIWhitespace(s[i]) {
		i++
	}
	return i
}

func scanPTXCDPSymbols(cleanPTX string) []string {
	var found []string
	for i := 0; i < len(cleanPTX); {
		if cleanPTX[i] == '"' {
			i = skipPTXString(cleanPTX, i)
			continue
		}
		if !isPTXIdentByte(cleanPTX[i]) {
			i++
			continue
		}
		start := i
		for i < len(cleanPTX) && isPTXIdentByte(cleanPTX[i]) {
			i++
		}
		tok := cleanPTX[start:i]
		if isForbiddenCDPSymbol(tok) {
			found = append(found, tok)
		}
	}
	return found
}

func parsePTXSMArch(cleanPTX string) uint32 {
	const directive = ".target"
	for i := 0; i < len(cleanPTX); {
		if cleanPTX[i] == '"' {
			i = skipPTXString(cleanPTX, i)
			continue
		}
		if strings.HasPrefix(cleanPTX[i:], directive) &&
			(i == 0 || !isPTXIdentOrDotByte(cleanPTX[i-1])) &&
			i+len(directive) < len(cleanPTX) && isASCIIWhitespace(cleanPTX[i+len(directive)]) {
			pos := skipASCIIWhitespace(cleanPTX, i+len(directive))
			start := pos
			for pos < len(cleanPTX) && isPTXIdentByte(cleanPTX[pos]) {
				pos++
			}
			tok := cleanPTX[start:pos]
			if strings.HasPrefix(tok, "sm_") {
				digits := strings.TrimPrefix(tok, "sm_")
				end := 0
				for end < len(digits) && digits[end] >= '0' && digits[end] <= '9' {
					end++
				}
				if end > 0 {
					v, err := strconv.ParseUint(digits[:end], 10, 32)
					if err == nil {
						return uint32(v)
					}
				}
			}
			i = pos
			continue
		}
		i++
	}
	return 0
}

func hasPTXDirective(cleanPTX string, directive string) bool {
	for i := 0; i < len(cleanPTX); {
		if cleanPTX[i] == '"' {
			i = skipPTXString(cleanPTX, i)
			continue
		}
		if strings.HasPrefix(cleanPTX[i:], directive) &&
			(i == 0 || !isPTXIdentOrDotByte(cleanPTX[i-1])) &&
			(i+len(directive) == len(cleanPTX) || isASCIIWhitespace(cleanPTX[i+len(directive)])) {
			return true
		}
		i++
	}
	return false
}

type ptxEntryDecl struct {
	name      string
	paramList string
}

func findPTXEntries(cleanPTX string) ([]ptxEntryDecl, error) {
	const directive = ".entry"
	var entries []ptxEntryDecl
	for i := 0; i < len(cleanPTX); {
		if cleanPTX[i] == '"' {
			i = skipPTXString(cleanPTX, i)
			continue
		}
		if !strings.HasPrefix(cleanPTX[i:], directive) ||
			(i > 0 && isPTXIdentOrDotByte(cleanPTX[i-1])) ||
			i+len(directive) >= len(cleanPTX) || !isASCIIWhitespace(cleanPTX[i+len(directive)]) {
			i++
			continue
		}

		pos := skipASCIIWhitespace(cleanPTX, i+len(directive))
		nameStart := pos
		for pos < len(cleanPTX) && isPTXIdentByte(cleanPTX[pos]) {
			pos++
		}
		name := cleanPTX[nameStart:pos]
		if name == "" {
			return nil, fmt.Errorf("%w: missing kernel name after .entry", ErrSlotABIPTXInvalid)
		}

		pos = skipASCIIWhitespace(cleanPTX, pos)
		if pos >= len(cleanPTX) {
			return nil, fmt.Errorf("%w: unexpected end after .entry %s", ErrSlotABIPTXInvalid, name)
		}

		switch cleanPTX[pos] {
		case '(':
			closeIdx, err := findMatchingParen(cleanPTX, pos)
			if err != nil {
				return nil, fmt.Errorf("%w: .entry %s: %v", ErrSlotABIPTXInvalid, name, err)
			}
			entries = append(entries, ptxEntryDecl{
				name:      name,
				paramList: cleanPTX[pos+1 : closeIdx],
			})
			i = closeIdx + 1
		case '{', ';', '.':
			entries = append(entries, ptxEntryDecl{name: name})
			i = pos + 1
		default:
			return nil, fmt.Errorf("%w: unexpected token after .entry %s", ErrSlotABIPTXInvalid, name)
		}
	}
	return entries, nil
}

func findMatchingParen(s string, openIdx int) (int, error) {
	depth := 0
	for i := openIdx; i < len(s); {
		if s[i] == '"' {
			i = skipPTXString(s, i)
			continue
		}
		switch s[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return i, nil
			}
		}
		i++
	}
	return -1, errors.New("unclosed parameter list")
}

func selectPTXEntry(cleanPTX string, entries []ptxEntryDecl, entry string) (ptxEntryDecl, error) {
	if len(entries) == 0 {
		if hasPTXDirective(cleanPTX, ".version") || hasPTXDirective(cleanPTX, ".target") {
			return ptxEntryDecl{}, fmt.Errorf("%w: no .entry kernel found in PTX", ErrSlotABIMissingKernel)
		}
		return ptxEntryDecl{}, fmt.Errorf("%w: no .entry kernel declaration found", ErrSlotABIPTXInvalid)
	}
	if entry == "" {
		if len(entries) > 1 {
			return ptxEntryDecl{}, fmt.Errorf("%w: multiple .entry kernels require explicit entry", ErrSlotABIMissingKernel)
		}
		return entries[0], nil
	}
	for _, e := range entries {
		if e.name == entry {
			return e, nil
		}
	}
	return ptxEntryDecl{}, fmt.Errorf("%w: .entry %s not found in PTX", ErrSlotABIMissingKernel, entry)
}

type ptxTypeInfo struct {
	size    uint16
	align   uint16
	isInt64 bool
	isInt32 bool
}

var ptxBaseTypes = map[string]ptxTypeInfo{
	".u64":    {size: 8, align: 8, isInt64: true},
	".b64":    {size: 8, align: 8, isInt64: true},
	".s64":    {size: 8, align: 8, isInt64: true},
	".f64":    {size: 8, align: 8},
	".u32":    {size: 4, align: 4, isInt32: true},
	".b32":    {size: 4, align: 4, isInt32: true},
	".s32":    {size: 4, align: 4, isInt32: true},
	".f32":    {size: 4, align: 4},
	".f16x2":  {size: 4, align: 4},
	".bf16x2": {size: 4, align: 4},
	".u16":    {size: 2, align: 2},
	".b16":    {size: 2, align: 2},
	".s16":    {size: 2, align: 2},
	".f16":    {size: 2, align: 2},
	".bf16":   {size: 2, align: 2},
	".u8":     {size: 1, align: 1},
	".b8":     {size: 1, align: 1},
	".s8":     {size: 1, align: 1},
	".pred":   {size: 1, align: 1},
}

func isPTXStateSpace(tok string) bool {
	switch tok {
	case ".global", ".shared", ".local", ".const", ".generic":
		return true
	default:
		return false
	}
}

func parsePTXAlign(tok string) (uint16, error) {
	v, err := strconv.ParseUint(tok, 10, 16)
	if err != nil || v == 0 || (v&(v-1)) != 0 {
		return 0, fmt.Errorf("%w: invalid .align %q", ErrSlotABIPTXInvalid, tok)
	}
	return uint16(v), nil
}

func parsePTXArrayDim(bracket string) (uint16, error) {
	if !strings.HasPrefix(bracket, "[") || !strings.HasSuffix(bracket, "]") {
		return 0, fmt.Errorf("%w: invalid array suffix %q", ErrSlotABIPTXInvalid, bracket)
	}
	inner := strings.TrimSpace(bracket[1 : len(bracket)-1])
	v, err := strconv.ParseUint(inner, 10, 16)
	if err != nil || v == 0 {
		return 0, fmt.Errorf("%w: invalid array dimension %q", ErrSlotABIPTXInvalid, bracket)
	}
	return uint16(v), nil
}

func parsePTXParamList(paramList string) ([]SlotParamSpec, []string, error) {
	if strings.TrimSpace(paramList) == "" {
		return nil, nil, nil
	}

	parts := strings.Split(paramList, ",")
	params := make([]SlotParamSpec, 0, len(parts))
	var typeViolations []string
	var offset uint32

	for idx, rawPart := range parts {
		trimmed := strings.TrimSpace(rawPart)
		if trimmed == "" {
			return nil, nil, fmt.Errorf("%w: empty parameter at index %d", ErrSlotABIPTXInvalid, idx)
		}
		fields := strings.Fields(trimmed)
		if len(fields) < 3 || fields[0] != ".param" {
			return nil, nil, fmt.Errorf("%w: invalid parameter declaration %q", ErrSlotABIPTXInvalid, trimmed)
		}

		spec, baseType, isVec, isArr, err := parsePTXParamFields(idx, fields[1:])
		if err != nil {
			return nil, nil, err
		}

		align := uint32(spec.align)
		if align == 0 {
			align = 1
		}
		offset = (offset + align - 1) &^ (align - 1)
		if offset > 0xffff || uint32(spec.size) > 0xffff-offset {
			return nil, nil, fmt.Errorf("%w: parameter offset overflow at %d", ErrSlotABIPTXInvalid, idx)
		}

		params = append(params, SlotParamSpec{
			Ordinal: uint16(idx),
			Offset:  uint16(offset),
			Size:    spec.size,
			Name:    spec.name,
		})
		offset += uint32(spec.size)

		tinfo := ptxBaseTypes[baseType]
		if idx < FakSlotArgPackCount-1 {
			if isVec || isArr || !tinfo.isInt64 {
				typeViolations = append(typeViolations, fmt.Sprintf("param %d (%s) has type %s, want .u64/.b64/.s64", idx, spec.name, baseType))
			}
		} else if idx == FakSlotArgPackCount-1 {
			if isVec || isArr || !tinfo.isInt32 {
				typeViolations = append(typeViolations, fmt.Sprintf("param %d (%s) has type %s, want .u32/.b32/.s32", idx, spec.name, baseType))
			}
		}
	}

	return params, typeViolations, nil
}

type parsedPTXParam struct {
	name  string
	size  uint16
	align uint16
}

func parsePTXParamFields(idx int, toks []string) (parsedPTXParam, string, bool, bool, error) {
	pos := 0
	var explicitAlign uint16
	if pos < len(toks) && toks[pos] == ".align" {
		if pos+1 >= len(toks) {
			return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d missing .align value", ErrSlotABIPTXInvalid, idx)
		}
		a, err := parsePTXAlign(toks[pos+1])
		if err != nil {
			return parsedPTXParam{}, "", false, false, err
		}
		explicitAlign = a
		pos += 2
	}

	vecCount := uint16(1)
	isVector := false
	if pos < len(toks) && (toks[pos] == ".v2" || toks[pos] == ".v4") {
		isVector = true
		if toks[pos] == ".v2" {
			vecCount = 2
		} else {
			vecCount = 4
		}
		pos++
	}

	if pos >= len(toks) {
		return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d missing type", ErrSlotABIPTXInvalid, idx)
	}
	baseType := toks[pos]
	tinfo, ok := ptxBaseTypes[baseType]
	if !ok {
		return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d unsupported type %q", ErrSlotABIPTXInvalid, idx, baseType)
	}
	pos++

	if pos < len(toks) && toks[pos] == ".ptr" {
		pos++
		if pos < len(toks) && isPTXStateSpace(toks[pos]) {
			pos++
		}
		if pos < len(toks) && toks[pos] == ".align" {
			if pos+1 >= len(toks) {
				return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d missing .ptr .align value", ErrSlotABIPTXInvalid, idx)
			}
			if _, err := parsePTXAlign(toks[pos+1]); err != nil {
				return parsedPTXParam{}, "", false, false, err
			}
			pos += 2
		}
	}

	if pos >= len(toks) {
		return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d missing parameter name", ErrSlotABIPTXInvalid, idx)
	}

	nameTok := toks[pos]
	pos++

	arrayLen := uint16(1)
	isArray := false
	if brIdx := strings.IndexByte(nameTok, '['); brIdx >= 0 {
		n, err := parsePTXArrayDim(nameTok[brIdx:])
		if err != nil {
			return parsedPTXParam{}, "", false, false, err
		}
		nameTok = nameTok[:brIdx]
		arrayLen = n
		isArray = true
	} else if pos < len(toks) && strings.HasPrefix(toks[pos], "[") {
		n, err := parsePTXArrayDim(toks[pos])
		if err != nil {
			return parsedPTXParam{}, "", false, false, err
		}
		arrayLen = n
		isArray = true
		pos++
	}

	if pos != len(toks) || nameTok == "" || strings.HasPrefix(nameTok, ".") {
		return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d malformed name/modifiers", ErrSlotABIPTXInvalid, idx)
	}
	for i := 0; i < len(nameTok); i++ {
		if !isPTXIdentByte(nameTok[i]) {
			return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d invalid name %q", ErrSlotABIPTXInvalid, idx, nameTok)
		}
	}

	elemSize := uint32(tinfo.size) * uint32(vecCount)
	totalSize := elemSize * uint32(arrayLen)
	if totalSize > 0xffff {
		return parsedPTXParam{}, "", false, false, fmt.Errorf("%w: param %d size overflow", ErrSlotABIPTXInvalid, idx)
	}
	align := tinfo.align * vecCount
	if explicitAlign > align {
		align = explicitAlign
	}

	return parsedPTXParam{
		name:  nameTok,
		size:  uint16(totalSize),
		align: align,
	}, baseType, isVector, isArray, nil
}
