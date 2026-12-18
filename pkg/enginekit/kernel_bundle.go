package enginekit

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	KernelBundleSchema                = "trantor.engine.kernel_bundle/v1alpha1"
	BundleReceiptSchema               = "trantor.engine.bundle_receipt/v1alpha1"
	KVEpochSchemaV3                   = "kv-epoch/v3"
	KVEpochStateContractSchemaV1      = "state-contract/v1"
	StudyLayerPlanSchemaV1            = "trantor.tir/study-layerplan/v1"
	defaultBundleMaxLogitKL           = 1e-3
	defaultBundleMaxProbeLatencyRatio = 1.02
	defaultBundleWarmPoolSize         = 8
	maxBundleReceiptHistory           = 4096
	maxSlotAdapterWarmGenerations     = 128
)

var forbiddenPTXCDPSymbols = []string{
	"cudaLaunchDevice",
	"cudaLaunchDeviceV2",
	"cudaGetParameterBuffer",
	"cudaGetParameterBufferV2",
	"cudaDeviceSynchronize",
	"cudaStreamCreateWithFlags",
}

// CompilerProvenance records compiler-agnostic build identity for a kernel artifact or bundle.
type CompilerProvenance struct {
	Compiler       string   `json:"compiler"`
	Version        string   `json:"version,omitempty"`
	TargetArch     string   `json:"target_arch,omitempty"`
	ArtifactFormat string   `json:"artifact_format,omitempty"`
	Flags          []string `json:"flags,omitempty"`
	FlagsDigest    string   `json:"flags_digest,omitempty"`
	SourceDigest   string   `json:"source_digest,omitempty"`
	CacheHit       bool     `json:"cache_hit,omitempty"`
}

func (c *CompilerProvenance) UnmarshalJSON(data []byte) error {
	type compilerAlias struct {
		Compiler       string   `json:"compiler"`
		Toolchain      string   `json:"toolchain"`
		Version        string   `json:"version,omitempty"`
		TargetArch     string   `json:"target_arch,omitempty"`
		TargetISA      string   `json:"target_isa,omitempty"`
		ArtifactFormat string   `json:"artifact_format,omitempty"`
		IRFormat       string   `json:"ir_format,omitempty"`
		Flags          []string `json:"flags,omitempty"`
		FlagsDigest    string   `json:"flags_digest,omitempty"`
		SourceDigest   string   `json:"source_digest,omitempty"`
		CacheHit       bool     `json:"cache_hit,omitempty"`
	}
	var aux compilerAlias
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	c.Compiler = aux.Compiler
	if strings.TrimSpace(c.Compiler) == "" {
		c.Compiler = aux.Toolchain
	}
	c.Version = aux.Version
	c.TargetArch = aux.TargetArch
	if strings.TrimSpace(c.TargetArch) == "" {
		c.TargetArch = aux.TargetISA
	}
	c.ArtifactFormat = aux.ArtifactFormat
	if strings.TrimSpace(c.ArtifactFormat) == "" {
		c.ArtifactFormat = aux.IRFormat
	}
	c.Flags = aux.Flags
	c.FlagsDigest = aux.FlagsDigest
	c.SourceDigest = aux.SourceDigest
	c.CacheHit = aux.CacheHit
	return nil
}

func ComputeEffectiveConfigDigest(driver *DriverProvenance, compiler *CompilerProvenance) string {
	if driver == nil && compiler == nil {
		return ""
	}
	type canonicalCompiler struct {
		Compiler       string `json:"compiler,omitempty"`
		Version        string `json:"version,omitempty"`
		TargetArch     string `json:"target_arch,omitempty"`
		ArtifactFormat string `json:"artifact_format,omitempty"`
		FlagsDigest    string `json:"flags_digest,omitempty"`
		SourceDigest   string `json:"source_digest,omitempty"`
	}
	type canonicalDriver struct {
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
	type canonicalEnvelope struct {
		Driver   *canonicalDriver   `json:"driver,omitempty"`
		Compiler *canonicalCompiler `json:"compiler,omitempty"`
	}
	var env canonicalEnvelope
	if driver != nil {
		d := canonicalDriver{
			Implementation: driver.Implementation,
			ModuleName:     strings.TrimSpace(driver.ModuleName),
			DriverVersion:  strings.TrimSpace(driver.DriverVersion),
			KernelRelease:  strings.TrimSpace(driver.KernelRelease),
			ModuleSHA256:   strings.TrimSpace(driver.ModuleSHA256),
			GSPMode:        strings.TrimSpace(driver.GSPMode),
			GSPFirmwareVer: strings.TrimSpace(driver.GSPFirmwareVer),
			UVMBridgeABI:   strings.TrimSpace(driver.UVMBridgeABI),
			KernelTainted:  driver.KernelTainted,
			StockClocks:    driver.StockClocks,
			Flags:          maps.Clone(driver.Flags),
		}
		env.Driver = &d
	}
	if compiler != nil {
		flagsDigest := strings.TrimSpace(compiler.FlagsDigest)
		if flagsDigest == "" && len(compiler.Flags) > 0 {
			flagsDigest = compiler.ComputeFlagsDigest()
		}
		c := canonicalCompiler{
			Compiler:       strings.TrimSpace(compiler.Compiler),
			Version:        strings.TrimSpace(compiler.Version),
			TargetArch:     strings.TrimSpace(compiler.TargetArch),
			ArtifactFormat: strings.TrimSpace(compiler.ArtifactFormat),
			FlagsDigest:    flagsDigest,
			SourceDigest:   strings.TrimSpace(compiler.SourceDigest),
		}
		env.Compiler = &c
	}
	raw, err := json.Marshal(env)
	if err != nil {
		return ""
	}
	if canon, cErr := CanonicalizeJSON(raw); cErr == nil {
		raw = canon
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// ComputeFlagsDigest returns the canonical sha256 digest of the compiler flags.
func (c CompilerProvenance) ComputeFlagsDigest() string {
	if len(c.Flags) == 0 {
		return ""
	}
	h := sha256.New()
	for _, f := range c.Flags {
		h.Write([]byte(f))
		h.Write([]byte{0})
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

// ValidateCompilerProvenance validates a non-nil CompilerProvenance declaration.
func ValidateCompilerProvenance(cp CompilerProvenance) error {
	if strings.TrimSpace(cp.Compiler) == "" {
		return &Error{Code: CodeInvalid, Op: "bundle.compiler_provenance", Err: errors.New("compiler name is required")}
	}
	return nil
}

func cloneCompilerProvenance(cp *CompilerProvenance) *CompilerProvenance {
	if cp == nil {
		return nil
	}
	out := *cp
	out.Flags = slices.Clone(cp.Flags)
	return &out
}

func effectiveBundleCompiler(bundle KernelBundle) *CompilerProvenance {
	if bundle.Compiler != nil {
		cp := cloneCompilerProvenance(bundle.Compiler)
		if cp.FlagsDigest == "" && len(cp.Flags) > 0 {
			cp.FlagsDigest = cp.ComputeFlagsDigest()
		}
		return cp
	}
	for _, op := range bundle.Ops {
		if op.Compiler != nil {
			cp := cloneCompilerProvenance(op.Compiler)
			if cp.FlagsDigest == "" && len(cp.Flags) > 0 {
				cp.FlagsDigest = cp.ComputeFlagsDigest()
			}
			return cp
		}
	}
	return nil
}

// KVEpochStateContract mirrors trantor-tir StateContractBinding over JSON/struct seams.
type KVEpochStateContract struct {
	ProducerID               string `json:"producer_id,omitempty"`
	RetentionBound           string `json:"retention_bound,omitempty"`
	RecoverabilityClass      string `json:"recoverability_class,omitempty"`
	PrefillDecodeStateDigest string `json:"prefill_decode_state_digest,omitempty"`
}

func (s KVEpochStateContract) IsZero() bool {
	return s.ProducerID == "" && s.RetentionBound == "" && s.RecoverabilityClass == "" && s.PrefillDecodeStateDigest == ""
}

// KVEpochKeyV3 is the 16-tuple length-prefixed cache/epoch identity key matching trantor-tir kv-epoch/v3.
type KVEpochKeyV3 struct {
	SchemaVersion           string               `json:"schema_version"`
	ModelSHA                string               `json:"model_sha"`
	WeightQuant             string               `json:"weight_quant"`
	KVLayoutSHA             string               `json:"kv_layout_sha"`
	PageBlockSize           int                  `json:"page_block_size"`
	TokSHA                  string               `json:"tok_sha"`
	RoPECfg                 string               `json:"rope_cfg"`
	AttnWindowCfg           string               `json:"attn_window_cfg"`
	GDNSnapshotStride       int                  `json:"gdn_snapshot_stride"`
	RecurrentStateLayoutSHA string               `json:"recurrent_state_layout_sha"`
	TIRSlotDigest           string               `json:"tir_slot_digest"`
	TenantID                string               `json:"tenant_id"`
	SWAInclusiveBound       bool                 `json:"swa_inclusive_bound"`
	QuantScalePolicy        string               `json:"quant_scale_policy"`
	AdapterDigest           string               `json:"adapter_digest"`
	PrefixPolicy            string               `json:"prefix_policy"`
	StateContract           KVEpochStateContract `json:"state_contract,omitzero"`
}

func (k KVEpochKeyV3) CanonicalSHA256() string {
	schema := k.SchemaVersion
	if schema == "" {
		schema = KVEpochSchemaV3
	}
	fields := [16]string{
		schema,
		k.ModelSHA,
		k.WeightQuant,
		k.KVLayoutSHA,
		strconv.Itoa(k.PageBlockSize),
		k.TokSHA,
		k.RoPECfg,
		k.AttnWindowCfg,
		strconv.Itoa(k.GDNSnapshotStride),
		k.RecurrentStateLayoutSHA,
		k.TIRSlotDigest,
		k.TenantID,
		strconv.FormatBool(k.SWAInclusiveBound),
		k.QuantScalePolicy,
		k.AdapterDigest,
		k.PrefixPolicy,
	}
	h := sha256.New()
	var lenBuf [4]byte
	for _, f := range fields {
		binary.BigEndian.PutUint32(lenBuf[:], uint32(len(f)))
		h.Write(lenBuf[:])
		h.Write([]byte(f))
	}
	if !k.StateContract.IsZero() {
		ext := [5]string{
			KVEpochStateContractSchemaV1,
			k.StateContract.ProducerID,
			k.StateContract.RetentionBound,
			k.StateContract.RecoverabilityClass,
			k.StateContract.PrefillDecodeStateDigest,
		}
		for _, f := range ext {
			binary.BigEndian.PutUint32(lenBuf[:], uint32(len(f)))
			h.Write(lenBuf[:])
			h.Write([]byte(f))
		}
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

// KernelBundleOp describes one fused or single-slot kernel entry inside a bundle.
type KernelBundleOp struct {
	Slot         string              `json:"slot"`
	Replaces     []string            `json:"replaces,omitempty"`
	LayerMask    *int32              `json:"layer_mask,omitempty"`
	Entry        string              `json:"entry,omitempty"`
	SourcePath   string              `json:"source_path,omitempty"`
	PTXPath      string              `json:"ptx_path,omitempty"`
	PTX          []byte              `json:"ptx,omitempty"`
	PTXText      string              `json:"ptx_text,omitempty"`
	Params       map[string]string   `json:"params,omitempty"`
	ExpectedArgs int                 `json:"expected_args,omitempty"`
	Compiler     *CompilerProvenance `json:"compiler,omitempty"`
}

// EffectiveLayerMask returns -1 (all decoder layers) when LayerMask is unset, or the targeted layer index.
func (op KernelBundleOp) EffectiveLayerMask() int32 {
	if op.LayerMask == nil {
		return -1
	}
	return *op.LayerMask
}

// KernelBundle declares an atomic multi-op kernel replacement with verification gates.
type KernelBundle struct {
	Schema               string              `json:"schema"`
	ID                   string              `json:"id"`
	Version              string              `json:"version,omitempty"`
	Description          string              `json:"description,omitempty"`
	ReceiptReferrer      string              `json:"receipt_referrer,omitempty"`
	KVEpochDigest        string              `json:"kv_epoch_digest,omitempty"`
	KVEpochKey           *KVEpochKeyV3       `json:"kv_epoch_key,omitempty"`
	Ops                  []KernelBundleOp    `json:"ops"`
	MaxLogitKL           float64             `json:"max_logit_kl,omitempty"`
	MaxAbsDiff           float64             `json:"max_abs_diff,omitempty"`
	MaxProbeLatencyRatio float64             `json:"max_probe_latency_ratio,omitempty"`
	VerifyPTXABI         bool                `json:"verify_ptx_abi,omitempty"`
	SkipImageSlotABI     bool                `json:"skip_image_slot_abi,omitempty"`
	Canary               CanaryConfig        `json:"canary,omitempty"`
	Cyber                *CyberPolicy        `json:"cyber,omitempty"`
	RequiredDriverCaps   *DriverCapabilities `json:"required_driver_caps,omitempty"`
	Compiler             *CompilerProvenance `json:"compiler,omitempty"`
	DryRun               bool                `json:"dry_run,omitempty"`
}

// EffectiveKVEpochDigest returns the canonical KVEpochKeyV3 sha256 digest if present, else KVEpochDigest.
func (b KernelBundle) EffectiveKVEpochDigest() string {
	if b.KVEpochKey != nil {
		return b.KVEpochKey.CanonicalSHA256()
	}
	return strings.TrimSpace(b.KVEpochDigest)
}

// ShouldVerifyImageSlotABI reports whether ABI verification is enforced for bundle staging.
func (b KernelBundle) ShouldVerifyImageSlotABI() bool {
	return b.VerifyPTXABI || !b.SkipImageSlotABI
}

// StagedBundle represents a staged multi-op bundle awaiting parity gate check and activation.
type StagedBundle interface {
	Parity() KernelSlotParity
	ProbeMetrics() EvalMetrics
	Digest() string
	Activate() (uint64, error)
	Rollback() error
	Discard() error
}

// KernelBundleStager stages, measures, and restores kernel bundles across generations.
type KernelBundleStager interface {
	StageBundle(ctx context.Context, bundle KernelBundle) (StagedBundle, error)
	BaselineMetrics(ctx context.Context) (EvalMetrics, error)
	RestoreGeneration(ctx context.Context, generation uint64) error
}

// BundleReceipt is a tamper-evident, hash-chained record of a bundle reload or rollback.
type BundleReceipt struct {
	Schema                string              `json:"schema"`
	Seq                   uint64              `json:"seq"`
	PrevReceiptHash       string              `json:"prev_receipt_hash,omitempty"`
	ReceiptHash           string              `json:"receipt_hash"`
	BundleID              string              `json:"bundle_id,omitempty"`
	Status                HotReloadStatus     `json:"status"`
	PreviousGeneration    uint64              `json:"previous_generation"`
	Generation            uint64              `json:"generation"`
	ArtifactDigest        string              `json:"artifact_digest,omitempty"`
	ReplacedSlots         []string            `json:"replaced_slots,omitempty"`
	Parity                ParityReport        `json:"parity"`
	Baseline              EvalMetrics         `json:"baseline"`
	Candidate             EvalMetrics         `json:"candidate"`
	Delta                 MetricDelta         `json:"delta"`
	Canary                *CanaryStatus       `json:"canary,omitempty"`
	Driver                *DriverProvenance   `json:"driver,omitempty"`
	Compiler              *CompilerProvenance `json:"compiler,omitempty"`
	EffectiveConfigDigest string              `json:"effective_config_digest,omitempty"`
	AutoRolledBack        bool                `json:"auto_rolled_back,omitempty"`
	RollbackLatencyUs     float64             `json:"rollback_latency_us,omitempty"`
	Reason                string              `json:"reason,omitempty"`
	Timestamp             string              `json:"timestamp"`
}

// BundleRunnerStatus summarizes active bundle generation, warm pool depth, and canary state.
type BundleRunnerStatus struct {
	ActiveGeneration uint64       `json:"active_generation"`
	ActiveBundleID   string       `json:"active_bundle_id,omitempty"`
	ActiveDigest     string       `json:"active_digest,omitempty"`
	ActiveSlots      []string     `json:"active_slots,omitempty"`
	WarmPoolDepth    int          `json:"warm_pool_depth"`
	WarmPoolCapacity int          `json:"warm_pool_capacity"`
	WarmGenerations  []uint64     `json:"warm_generations,omitempty"`
	Canary           CanaryStatus `json:"canary"`
	HistoryLen       int          `json:"history_len"`
	LastReceiptHash  string       `json:"last_receipt_hash,omitempty"`
}

// LoadKernelBundleFile reads and parses a KernelBundle JSON manifest from disk.
func LoadKernelBundleFile(path string) (KernelBundle, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return KernelBundle{}, &Error{Code: CodeInvalid, Op: "bundle.load", Err: err}
	}
	bundle, err := ParseKernelBundle(raw)
	if err != nil {
		return KernelBundle{}, err
	}
	baseDir := filepath.Dir(path)
	for i := range bundle.Ops {
		p := strings.TrimSpace(bundle.Ops[i].PTXPath)
		if p != "" && !filepath.IsAbs(p) {
			joined := filepath.Join(baseDir, p)
			if _, statErr := os.Stat(joined); statErr == nil {
				bundle.Ops[i].PTXPath = joined
			}
		}
	}
	return bundle, nil
}

// ParseKernelBundle decodes and validates a JSON-encoded KernelBundle.
func ParseKernelBundle(data []byte) (KernelBundle, error) {
	if len(strings.TrimSpace(string(data))) == 0 {
		return KernelBundle{}, &Error{Code: CodeInvalid, Op: "bundle.parse", Err: errors.New("empty kernel bundle payload")}
	}
	var bundle KernelBundle
	if err := json.Unmarshal(data, &bundle); err != nil {
		return KernelBundle{}, &Error{Code: CodeInvalid, Op: "bundle.parse", Err: err}
	}
	if strings.TrimSpace(bundle.Schema) == "" {
		bundle.Schema = KernelBundleSchema
	}
	if err := validateKernelBundle(bundle); err != nil {
		return KernelBundle{}, err
	}
	return bundle, nil
}

func validateKernelBundle(bundle KernelBundle) error {
	if bundle.Schema != "" && bundle.Schema != KernelBundleSchema {
		return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: fmt.Errorf("unsupported bundle schema %q", bundle.Schema)}
	}
	if strings.TrimSpace(bundle.ID) == "" {
		return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: errors.New("bundle id is required")}
	}
	if strings.TrimSpace(bundle.ReceiptReferrer) == "" || !isCanonicalSHA256(bundle.ReceiptReferrer) {
		return &Error{Code: CodePolicyViolation, Op: "bundle.validate", Err: fmt.Errorf("RECEIPT_REQUIRED: bundle %q receipt_referrer must be a non-empty canonical sha256", bundle.ID)}
	}
	if len(bundle.Ops) == 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: errors.New("bundle must contain at least one op")}
	}
	if strings.TrimSpace(bundle.KVEpochDigest) != "" && !isCanonicalSHA256(bundle.KVEpochDigest) {
		return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: fmt.Errorf("kv_epoch_digest must be a canonical sha256")}
	}
	if bundle.KVEpochKey != nil && strings.TrimSpace(bundle.KVEpochDigest) != "" {
		want := bundle.KVEpochKey.CanonicalSHA256()
		if strings.TrimSpace(bundle.KVEpochDigest) != want {
			return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: fmt.Errorf("kv_epoch_digest %q does not match kv_epoch_key canonical digest %q", bundle.KVEpochDigest, want)}
		}
	}
	type slotLayerKey struct {
		slot      string
		layerMask int32
	}
	seenSlots := make(map[slotLayerKey]bool, len(bundle.Ops))
	for i, op := range bundle.Ops {
		slot := strings.TrimSpace(op.Slot)
		if slot == "" {
			return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: fmt.Errorf("ops[%d].slot is required", i)}
		}
		if op.LayerMask != nil && *op.LayerMask < -1 {
			return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: fmt.Errorf("ops[%d].layer_mask must be >= -1", i)}
		}
		key := slotLayerKey{slot: slot, layerMask: op.EffectiveLayerMask()}
		if seenSlots[key] {
			return &Error{Code: CodeConflict, Op: "bundle.validate", Err: fmt.Errorf("duplicate slot %q (layer_mask=%d) in bundle", slot, key.layerMask)}
		}
		seenSlots[key] = true
		if op.ExpectedArgs < 0 {
			return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: fmt.Errorf("ops[%d].expected_args must be non-negative", i)}
		}
		if op.Compiler != nil {
			if err := ValidateCompilerProvenance(*op.Compiler); err != nil {
				return err
			}
		}
	}
	if bundle.Compiler != nil {
		if err := ValidateCompilerProvenance(*bundle.Compiler); err != nil {
			return err
		}
	}
	if reason, ok := validateFiniteRange("max_logit_kl", bundle.MaxLogitKL, 0, 0, false); !ok {
		return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: errors.New(reason)}
	}
	if reason, ok := validateFiniteRange("max_abs_diff", bundle.MaxAbsDiff, 0, 0, false); !ok {
		return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: errors.New(reason)}
	}
	if reason, ok := validateFiniteRange("max_probe_latency_ratio", bundle.MaxProbeLatencyRatio, 0, 0, false); !ok {
		return &Error{Code: CodeInvalid, Op: "bundle.validate", Err: errors.New(reason)}
	}
	if err := RejectKernelModuleInBundle(bundle); err != nil {
		return err
	}
	if bundle.RequiredDriverCaps != nil {
		if err := ValidateDriverCapabilities(*bundle.RequiredDriverCaps); err != nil {
			return err
		}
	}
	return validateCanaryConfig(bundle.Canary)
}

func resolveOpPTXBytes(op KernelBundleOp) ([]byte, error) {
	if len(op.PTX) > 0 {
		return op.PTX, nil
	}
	if strings.TrimSpace(op.PTXText) != "" {
		return []byte(op.PTXText), nil
	}
	if p := strings.TrimSpace(op.PTXPath); p != "" {
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, &Error{Code: CodeInvalid, Op: "bundle.ptx", Err: err}
		}
		return raw, nil
	}
	return nil, &Error{Code: CodeInvalid, Op: "bundle.ptx", Err: fmt.Errorf("op %q has no PTX payload or ptx_path", op.Slot)}
}

// VerifyImageSlotABI validates a compiler-agnostic kernel image (PTX or ELF CUBIN) at the slot ABI seam.
func VerifyImageSlotABI(image []byte, entry string, expectedArgs int) error {
	if len(image) == 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.image_abi", Err: errors.New("empty kernel image payload")}
	}
	if len(image) >= 4 && image[0] == 0x7f && image[1] == 'E' && image[2] == 'L' && image[3] == 'F' {
		if len(image) < 64 {
			return &Error{Code: CodeInvalid, Op: "bundle.image_abi", Err: errors.New("truncated ELF kernel image")}
		}
		if isKernelModuleBytes(image) {
			return newDriverError(
				TokenKernelModuleForbiddenInBundle,
				CodePolicyViolation,
				"bundle.image_abi",
				"relocatable ELF (.ko) object is forbidden in kernel bundle",
			)
		}
		return nil
	}
	return VerifyPTXSlotABI(image, entry, expectedArgs)
}

// VerifyPTXSlotABI validates PTX kernel entry parameters against FakSlotArgPack and rejects CDP symbols.
func VerifyPTXSlotABI(ptx []byte, entry string, expectedArgs int) error {
	if len(strings.TrimSpace(string(ptx))) == 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: errors.New("empty PTX payload")}
	}
	stripped, err := stripPTXComments(string(ptx))
	if err != nil {
		return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: err}
	}
	if sym := findForbiddenPTXCDPSymbol(stripped); sym != "" {
		return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("forbidden CDP symbol %q in PTX", sym)}
	}
	entries, err := parsePTXEntries(stripped)
	if err != nil {
		return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: err}
	}
	if len(entries) == 0 {
		return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: errors.New("no .entry kernel found in PTX")}
	}

	targetEntry := strings.TrimSpace(entry)
	var chosen *ptxEntryDecl
	if targetEntry == "" {
		if len(entries) != 1 {
			return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("ambiguous PTX with %d .entry kernels; entry name is required", len(entries))}
		}
		chosen = &entries[0]
	} else {
		for i := range entries {
			if entries[i].name == targetEntry {
				chosen = &entries[i]
				break
			}
		}
		if chosen == nil {
			return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("PTX .entry %q not found", targetEntry)}
		}
	}

	params, err := parsePTXParamTypes(chosen.paramsRaw)
	if err != nil {
		return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("entry %q: %w", chosen.name, err)}
	}

	if expectedArgs <= 0 || expectedArgs == 8 {
		if len(params) != 8 {
			return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("entry %q has %d params, want 8 for FakSlotArgPack ABI", chosen.name, len(params))}
		}
		for i := 0; i < 7; i++ {
			if !isPTX64BitScalarType(params[i].dataType) || params[i].isVector || params[i].isArray {
				return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("entry %q param[%d] type %q must be 64-bit scalar (.u64/.b64/.s64)", chosen.name, i, params[i].dataType)}
			}
		}
		if !isPTX32BitScalarType(params[7].dataType) || params[7].isVector || params[7].isArray {
			return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("entry %q param[7] type %q must be 32-bit scalar (.u32/.b32/.s32)", chosen.name, params[7].dataType)}
		}
		return nil
	}

	if len(params) != expectedArgs {
		return &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: fmt.Errorf("entry %q has %d params, want %d", chosen.name, len(params), expectedArgs)}
	}
	return nil
}

type ptxEntryDecl struct {
	name      string
	paramsRaw string
}

type ptxParamSpec struct {
	dataType string
	isVector bool
	isArray  bool
}

func stripPTXComments(src string) (string, error) {
	var out strings.Builder
	out.Grow(len(src))
	inString := false
	for i := 0; i < len(src); {
		if inString {
			ch := src[i]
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
		if src[i] == '"' {
			inString = true
			out.WriteByte(src[i])
			i++
			continue
		}
		if i+1 < len(src) && src[i] == '/' && src[i+1] == '/' {
			i += 2
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		}
		if i+1 < len(src) && src[i] == '/' && src[i+1] == '*' {
			end := strings.Index(src[i+2:], "*/")
			if end < 0 {
				return "", errors.New("unterminated block comment in PTX")
			}
			out.WriteByte(' ')
			i += 2 + end + 2
			continue
		}
		out.WriteByte(src[i])
		i++
	}
	if inString {
		return "", errors.New("unterminated string literal in PTX")
	}
	return out.String(), nil
}

func isPTXIdentStart(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_' || b == '$'
}

func isPTXIdentChar(b byte) bool {
	return isPTXIdentStart(b) || (b >= '0' && b <= '9')
}

func findForbiddenPTXCDPSymbol(stripped string) string {
	for i := 0; i < len(stripped); {
		if stripped[i] == '"' {
			i++
			for i < len(stripped) {
				if stripped[i] == '\\' && i+1 < len(stripped) {
					i += 2
					continue
				}
				if stripped[i] == '"' {
					i++
					break
				}
				i++
			}
			continue
		}
		if !isPTXIdentStart(stripped[i]) {
			i++
			continue
		}
		j := i + 1
		for j < len(stripped) && isPTXIdentChar(stripped[j]) {
			j++
		}
		tok := stripped[i:j]
		for _, bad := range forbiddenPTXCDPSymbols {
			if tok == bad {
				return tok
			}
		}
		if strings.HasPrefix(tok, "cudaLaunchDevice") || strings.HasPrefix(tok, "cudaGetParameterBuffer") {
			return tok
		}
		i = j
	}
	return ""
}

func parsePTXEntries(stripped string) ([]ptxEntryDecl, error) {
	var entries []ptxEntryDecl
	for i := 0; i < len(stripped); {
		if stripped[i] == '"' {
			i++
			for i < len(stripped) {
				if stripped[i] == '\\' && i+1 < len(stripped) {
					i += 2
					continue
				}
				if stripped[i] == '"' {
					i++
					break
				}
				i++
			}
			continue
		}
		if strings.HasPrefix(stripped[i:], ".entry") {
			prevOK := i == 0 || (!isPTXIdentChar(stripped[i-1]) && stripped[i-1] != '.')
			after := i + len(".entry")
			nextOK := after < len(stripped) && isPTXSpace(stripped[after])
			if prevOK && nextOK {
				pos := skipPTXSpace(stripped, after)
				nameStart := pos
				for pos < len(stripped) && isPTXIdentChar(stripped[pos]) {
					pos++
				}
				if pos == nameStart {
					return nil, errors.New("missing kernel name after .entry")
				}
				name := stripped[nameStart:pos]
				pos = skipPTXSpace(stripped, pos)
				if pos >= len(stripped) || stripped[pos] != '(' {
					return nil, fmt.Errorf("expected '(' after .entry %s", name)
				}
				paramStart := pos + 1
				depth := 1
				pos++
				for pos < len(stripped) && depth > 0 {
					switch stripped[pos] {
					case '(':
						depth++
					case ')':
						depth--
					}
					pos++
				}
				if depth != 0 {
					return nil, fmt.Errorf("unterminated parameter list for .entry %s", name)
				}
				entries = append(entries, ptxEntryDecl{
					name:      name,
					paramsRaw: stripped[paramStart : pos-1],
				})
				i = pos
				continue
			}
		}
		i++
	}
	return entries, nil
}

func isPTXSpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

func skipPTXSpace(s string, i int) int {
	for i < len(s) && isPTXSpace(s[i]) {
		i++
	}
	return i
}

func parsePTXParamTypes(raw string) ([]ptxParamSpec, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	parts := strings.Split(trimmed, ",")
	out := make([]ptxParamSpec, 0, len(parts))
	for i, part := range parts {
		fields := strings.Fields(strings.TrimSpace(part))
		if len(fields) == 0 {
			return nil, fmt.Errorf("empty parameter at index %d", i)
		}
		if fields[0] != ".param" {
			return nil, fmt.Errorf("parameter %d missing .param directive (%q)", i, part)
		}
		var dataType string
		var isVector bool
		skipNext := false
		nameIdx := -1
		for idx := 1; idx < len(fields); idx++ {
			f := fields[idx]
			if skipNext {
				skipNext = false
				continue
			}
			if f == ".align" {
				if idx+1 >= len(fields) {
					return nil, fmt.Errorf("parameter %d missing .align value (%q)", i, part)
				}
				skipNext = true
				continue
			}
			if strings.HasPrefix(f, ".") {
				switch f {
				case ".ptr", ".global", ".shared", ".const", ".local", ".generic":
					continue
				case ".v2", ".v4":
					isVector = true
					continue
				default:
					if dataType != "" {
						return nil, fmt.Errorf("parameter %d unexpected modifier %q (%q)", i, f, part)
					}
					dataType = f
				}
				continue
			}
			nameIdx = idx
			break
		}
		if dataType == "" {
			return nil, fmt.Errorf("parameter %d missing PTX data type (%q)", i, part)
		}
		if nameIdx < 0 {
			return nil, fmt.Errorf("parameter %d missing parameter name (%q)", i, part)
		}
		isArr := false
		for _, f := range fields[nameIdx:] {
			if strings.Contains(f, "[") {
				isArr = true
				break
			}
		}
		out = append(out, ptxParamSpec{dataType: dataType, isVector: isVector, isArray: isArr})
	}
	return out, nil
}

func isPTX64BitScalarType(t string) bool {
	return t == ".u64" || t == ".b64" || t == ".s64"
}

func isPTX32BitScalarType(t string) bool {
	return t == ".u32" || t == ".b32" || t == ".s32"
}

type slotAdapterHandle struct {
	slot   string
	stager KernelSlotStager
	kernel StagedKernel
}

type slotAdapterGeneration struct {
	generation uint64
	slots      map[string]slotAdapterHandle
}

type CandidateProber func(ctx context.Context, bundle KernelBundle, handles []StagedKernel) (EvalMetrics, error)

type StagedKernelProber interface {
	ProbeMetrics() EvalMetrics
}

// SlotBundleAdapter composes multiple KernelSlotStager slots into an atomic KernelBundleStager.
type SlotBundleAdapter struct {
	mu          sync.Mutex
	slots       map[string]KernelSlotStager
	baseline    EvalMetrics
	prober      CandidateProber
	currentGen  uint64
	nextGen     uint64
	activeSlots map[string]slotAdapterHandle
	generations map[uint64]slotAdapterGeneration
	genOrder    []uint64
}

// NewSlotBundleAdapter creates a KernelBundleStager backed by explicit slot stagers and global LookupKernelSlot.
func NewSlotBundleAdapter(slots map[string]KernelSlotStager, baseline EvalMetrics) *SlotBundleAdapter {
	return &SlotBundleAdapter{
		slots:       maps.Clone(slots),
		baseline:    baseline,
		currentGen:  1,
		nextGen:     1,
		activeSlots: make(map[string]slotAdapterHandle),
		generations: make(map[uint64]slotAdapterGeneration),
	}
}

func (a *SlotBundleAdapter) WithCandidateProber(prober CandidateProber) *SlotBundleAdapter {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.prober = prober
	return a
}

func (a *SlotBundleAdapter) lookupSlot(name string) (KernelSlotStager, bool) {
	if st, ok := a.slots[name]; ok && st != nil {
		return st, true
	}
	return LookupKernelSlot(name)
}

func (a *SlotBundleAdapter) BaselineMetrics(ctx context.Context) (EvalMetrics, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return EvalMetrics{}, err
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.baseline, nil
}

func (a *SlotBundleAdapter) StageBundle(ctx context.Context, bundle KernelBundle) (StagedBundle, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	if len(bundle.Ops) == 0 {
		return nil, &Error{Code: CodeInvalid, Op: "bundle.stage", Err: errors.New("bundle has no ops")}
	}
	if err := RejectKernelModuleInBundle(bundle); err != nil {
		return nil, err
	}

	stagedHandles := make([]slotAdapterHandle, 0, len(bundle.Ops))
	parities := make([]KernelSlotParity, 0, len(bundle.Ops))
	digestHasher := sha256.New()

	discardStaged := func() {
		for i := len(stagedHandles) - 1; i >= 0; i-- {
			_ = stagedHandles[i].kernel.Discard()
		}
	}

	for _, op := range bundle.Ops {
		st, ok := a.lookupSlot(op.Slot)
		if !ok {
			discardStaged()
			return nil, &Error{Code: CodeUnsupported, Op: "bundle.stage", Err: fmt.Errorf("kernel slot %q not registered", op.Slot)}
		}
		image, err := resolveOpPTXBytes(op)
		if err != nil {
			discardStaged()
			return nil, err
		}
		if err := CheckKernelBundleOpNoKernelModule(op, image); err != nil {
			discardStaged()
			return nil, err
		}
		entry := strings.TrimSpace(op.Entry)
		if entry == "" {
			entry = st.DefaultEntry()
		}
		if bundle.ShouldVerifyImageSlotABI() {
			if err := VerifyImageSlotABI(image, entry, op.ExpectedArgs); err != nil {
				discardStaged()
				return nil, err
			}
		}
		sk, err := st.StageKernel(ctx, image, entry)
		if err != nil {
			discardStaged()
			return nil, err
		}
		stagedHandles = append(stagedHandles, slotAdapterHandle{
			slot:   op.Slot,
			stager: st,
			kernel: sk,
		})
		parities = append(parities, sk.Parity())
		digestHasher.Write([]byte(op.Slot))
		digestHasher.Write([]byte{0})
		digestHasher.Write([]byte(entry))
		digestHasher.Write([]byte{0})
		if d := sk.Digest(); d != "" {
			digestHasher.Write([]byte(d))
		} else {
			imgSum := sha256.Sum256(image)
			digestHasher.Write(imgSum[:])
		}
		digestHasher.Write([]byte{0})
	}

	a.mu.Lock()
	prober := a.prober
	a.mu.Unlock()

	var candMetrics EvalMetrics
	if prober != nil {
		kernels := make([]StagedKernel, len(stagedHandles))
		for i, h := range stagedHandles {
			kernels[i] = h.kernel
		}
		var err error
		candMetrics, err = prober(ctx, bundle, kernels)
		if err != nil {
			discardStaged()
			return nil, err
		}
	} else {
		perHandle := make([]EvalMetrics, 0, len(stagedHandles))
		for _, h := range stagedHandles {
			p, ok := h.kernel.(StagedKernelProber)
			if !ok {
				discardStaged()
				return nil, &Error{
					Code: CodeInvalid,
					Op:   "bundle.stage",
					Err:  fmt.Errorf("candidate probe metrics unavailable for slot %q: configure WithCandidateProber or implement StagedKernelProber", h.slot),
				}
			}
			perHandle = append(perHandle, p.ProbeMetrics())
		}
		candMetrics = aggregateCandidateEvalMetrics(perHandle)
	}
	if candMetrics == (EvalMetrics{}) {
		discardStaged()
		return nil, &Error{Code: CodeInvalid, Op: "bundle.stage", Err: errors.New("candidate probe metrics are empty")}
	}

	return &slotStagedBundle{
		adapter: a,
		ops:     slices.Clone(bundle.Ops),
		handles: stagedHandles,
		parity:  aggregateKernelSlotParity(parities),
		metrics: candMetrics,
		digest:  "sha256:" + hex.EncodeToString(digestHasher.Sum(nil)),
	}, nil
}

func (a *SlotBundleAdapter) RestoreGeneration(ctx context.Context, generation uint64) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	if generation == 1 {
		for _, h := range a.activeSlots {
			if err := h.stager.Disarm(); err != nil {
				return err
			}
		}
		a.activeSlots = make(map[string]slotAdapterHandle)
		a.currentGen = 1
		return nil
	}

	snap, ok := a.generations[generation]
	if !ok {
		return &Error{Code: CodeInvalid, Op: "bundle.restore", Err: fmt.Errorf("warm generation %d not found", generation)}
	}
	for slot, cur := range a.activeSlots {
		if _, keep := snap.slots[slot]; !keep {
			if err := cur.stager.Disarm(); err != nil {
				return err
			}
		}
	}
	for _, target := range snap.slots {
		if _, err := target.kernel.Activate(); err != nil {
			return err
		}
	}
	a.activeSlots = maps.Clone(snap.slots)
	a.currentGen = generation
	return nil
}

func (a *SlotBundleAdapter) evictOldestGenerationLocked() {
	if len(a.genOrder) <= maxSlotAdapterWarmGenerations {
		return
	}
	evictGen := a.genOrder[0]
	a.genOrder = a.genOrder[1:]
	evicted, ok := a.generations[evictGen]
	if !ok {
		return
	}
	delete(a.generations, evictGen)

	retained := make(map[StagedKernel]bool)
	for _, h := range a.activeSlots {
		retained[h.kernel] = true
	}
	for _, g := range a.generations {
		for _, h := range g.slots {
			retained[h.kernel] = true
		}
	}
	for _, h := range evicted.slots {
		if !retained[h.kernel] {
			_ = h.kernel.Discard()
		}
	}
}

type slotStagedBundle struct {
	adapter   *SlotBundleAdapter
	ops       []KernelBundleOp
	handles   []slotAdapterHandle
	parity    KernelSlotParity
	metrics   EvalMetrics
	digest    string
	activated bool
	discarded bool
	gen       uint64
	prevGen   uint64
	prevSlots map[string]slotAdapterHandle
}

func (b *slotStagedBundle) Parity() KernelSlotParity  { return b.parity }
func (b *slotStagedBundle) ProbeMetrics() EvalMetrics { return b.metrics }
func (b *slotStagedBundle) Digest() string            { return b.digest }

func aggregateCandidateEvalMetrics(list []EvalMetrics) EvalMetrics {
	if len(list) == 0 {
		return EvalMetrics{}
	}
	out := list[0]
	for _, m := range list[1:] {
		out.LatencyMs = maxMetricFloat(out.LatencyMs, m.LatencyMs)
		out.TauMsPerTok = maxMetricFloat(out.TauMsPerTok, m.TauMsPerTok)
		out.TTFTMs = maxMetricFloat(out.TTFTMs, m.TTFTMs)
		out.KVPressure = maxMetricFloat(out.KVPressure, m.KVPressure)
		if math.IsNaN(out.TokensPerSec) || math.IsNaN(m.TokensPerSec) {
			out.TokensPerSec = math.NaN()
		} else if m.TokensPerSec < 0 || (m.TokensPerSec > 0 && (out.TokensPerSec == 0 || m.TokensPerSec < out.TokensPerSec)) {
			out.TokensPerSec = m.TokensPerSec
		}
		if m.Samples > 0 && (out.Samples == 0 || m.Samples < out.Samples) {
			out.Samples = m.Samples
		}
	}
	return out
}

func maxMetricFloat(a, b float64) float64 {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.NaN()
	}
	if a < 0 {
		return a
	}
	if b < 0 {
		return b
	}
	if b > a {
		return b
	}
	return a
}

func (b *slotStagedBundle) Activate() (uint64, error) {
	b.adapter.mu.Lock()
	defer b.adapter.mu.Unlock()

	if b.discarded || b.activated {
		return 0, &Error{Code: CodeConflict, Op: "bundle.activate", Err: errors.New("staged bundle already activated or discarded")}
	}

	prevSnapshot := maps.Clone(b.adapter.activeSlots)
	newActive := maps.Clone(b.adapter.activeSlots)
	if newActive == nil {
		newActive = make(map[string]slotAdapterHandle, len(b.handles))
	}

	for i, h := range b.handles {
		if _, err := h.kernel.Activate(); err != nil {
			for j := i - 1; j >= 0; j-- {
				prevH, hadPrev := prevSnapshot[b.handles[j].slot]
				if hadPrev && prevH.kernel != nil {
					_, _ = prevH.kernel.Activate()
				} else {
					_ = b.handles[j].stager.Disarm()
				}
			}
			for _, stagedH := range b.handles {
				_ = stagedH.kernel.Discard()
			}
			b.discarded = true
			return 0, err
		}
		newActive[h.slot] = h
	}

	for _, op := range b.ops {
		for _, rep := range op.Replaces {
			if rep == op.Slot {
				continue
			}
			if cur, exists := newActive[rep]; exists {
				_ = cur.stager.Disarm()
				delete(newActive, rep)
			}
		}
	}

	b.adapter.nextGen++
	gen := b.adapter.nextGen
	b.prevGen = b.adapter.currentGen
	b.prevSlots = prevSnapshot
	b.gen = gen
	b.activated = true

	b.adapter.currentGen = gen
	b.adapter.activeSlots = newActive
	b.adapter.generations[gen] = slotAdapterGeneration{
		generation: gen,
		slots:      maps.Clone(newActive),
	}
	b.adapter.genOrder = append(b.adapter.genOrder, gen)
	b.adapter.evictOldestGenerationLocked()
	return gen, nil
}

func (b *slotStagedBundle) Rollback() error {
	b.adapter.mu.Lock()
	defer b.adapter.mu.Unlock()
	if !b.activated {
		return &Error{Code: CodeConflict, Op: "bundle.rollback", Err: errors.New("bundle was not activated")}
	}
	for slot, cur := range b.adapter.activeSlots {
		if _, keep := b.prevSlots[slot]; !keep {
			if err := cur.stager.Disarm(); err != nil {
				return err
			}
		}
	}
	for _, prevH := range b.prevSlots {
		if _, err := prevH.kernel.Activate(); err != nil {
			return err
		}
	}
	b.adapter.activeSlots = maps.Clone(b.prevSlots)
	b.adapter.currentGen = b.prevGen
	return nil
}

func (b *slotStagedBundle) Discard() error {
	b.adapter.mu.Lock()
	defer b.adapter.mu.Unlock()
	if b.discarded || b.activated {
		return nil
	}
	b.discarded = true
	var firstErr error
	for _, h := range b.handles {
		if err := h.kernel.Discard(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func aggregateKernelSlotParity(list []KernelSlotParity) KernelSlotParity {
	if len(list) == 0 {
		return KernelSlotParity{}
	}
	agg := KernelSlotParity{Passed: true}
	var modes []string
	for _, p := range list {
		agg.Probes += p.Probes
		agg.Matched += p.Matched
		if !p.Passed {
			agg.Passed = false
		}
		if reason, ok := validateQuantitativeParity(p); !ok {
			agg.Passed = false
			agg.Mismatches = append(agg.Mismatches, reason)
		}
		agg.Mismatches = append(agg.Mismatches, p.Mismatches...)
		if m := strings.TrimSpace(p.Mode); m != "" && !slices.Contains(modes, m) {
			modes = append(modes, m)
		}
		agg.MaxAbsDiff = combineWorstMax(agg.MaxAbsDiff, p.MaxAbsDiff)
		if p.MaxLogitKL != nil {
			if agg.MaxLogitKL == nil {
				agg.MaxLogitKL = cloneFloatPtr(p.MaxLogitKL)
			} else {
				v := combineWorstMax(*agg.MaxLogitKL, *p.MaxLogitKL)
				agg.MaxLogitKL = &v
			}
		}
		if p.CosineMin != nil {
			if agg.CosineMin == nil {
				agg.CosineMin = cloneFloatPtr(p.CosineMin)
			} else {
				v := combineWorstMin(*agg.CosineMin, *p.CosineMin, -1, 1)
				agg.CosineMin = &v
			}
		}
		if p.TopKOverlap != nil {
			if agg.TopKOverlap == nil {
				agg.TopKOverlap = cloneFloatPtr(p.TopKOverlap)
			} else {
				v := combineWorstMin(*agg.TopKOverlap, *p.TopKOverlap, 0, 1)
				agg.TopKOverlap = &v
			}
		}
		if p.TopK > 0 && (agg.TopK == 0 || p.TopK < agg.TopK) {
			agg.TopK = p.TopK
		}
		if p.GreedyMatchRatio != nil {
			if agg.GreedyMatchRatio == nil {
				agg.GreedyMatchRatio = cloneFloatPtr(p.GreedyMatchRatio)
			} else {
				v := combineWorstMin(*agg.GreedyMatchRatio, *p.GreedyMatchRatio, 0, 1)
				agg.GreedyMatchRatio = &v
			}
		}
	}
	if len(modes) == 1 {
		agg.Mode = modes[0]
	} else if len(modes) > 1 {
		agg.Mode = strings.Join(modes, "+")
	}
	if reason, ok := validateQuantitativeParity(agg); !ok {
		agg.Passed = false
		if !slices.Contains(agg.Mismatches, reason) {
			agg.Mismatches = append(agg.Mismatches, reason)
		}
	}
	return agg
}

func isNonFiniteOrNeg(v float64) bool {
	return math.IsNaN(v) || math.IsInf(v, 0) || v < 0
}

func combineWorstMax(cur, next float64) float64 {
	if isNonFiniteOrNeg(cur) {
		return cur
	}
	if isNonFiniteOrNeg(next) {
		return next
	}
	if next > cur {
		return next
	}
	return cur
}

func combineWorstMin(cur, next, minBound, maxBound float64) float64 {
	if math.IsNaN(cur) || math.IsInf(cur, 0) || cur < minBound || cur > maxBound {
		return cur
	}
	if math.IsNaN(next) || math.IsInf(next, 0) || next < minBound || next > maxBound {
		return next
	}
	if next < cur {
		return next
	}
	return cur
}

func computeBundleReceiptHash(r BundleReceipt) (string, error) {
	r.ReceiptHash = ""
	if r.Compiler != nil {
		cp := cloneCompilerProvenance(r.Compiler)
		cp.CacheHit = false
		r.Compiler = cp
	}
	raw, err := json.Marshal(r)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// VerifyReceiptChain validates monotonic sequence numbers, prev-hash linkage, and SHA-256 hashes.
func VerifyReceiptChain(receipts []BundleReceipt) error {
	for i, r := range receipts {
		if r.Seq == 0 {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain", Err: fmt.Errorf("receipt[%d] has invalid seq 0", i)}
		}
		if i == 0 {
			if r.Seq == 1 && r.PrevReceiptHash != "" {
				return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain", Err: fmt.Errorf("genesis receipt[0] has non-empty prev_receipt_hash %q", r.PrevReceiptHash)}
			}
		} else {
			prev := receipts[i-1]
			if r.Seq != prev.Seq+1 {
				return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain", Err: fmt.Errorf("receipt[%d] seq %d != prev seq+1 (%d)", i, r.Seq, prev.Seq+1)}
			}
			if r.PrevReceiptHash != prev.ReceiptHash {
				return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain", Err: fmt.Errorf("receipt[%d] prev_receipt_hash %q != prev receipt_hash %q", i, r.PrevReceiptHash, prev.ReceiptHash)}
			}
		}
		if r.ReceiptHash == "" {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain", Err: fmt.Errorf("receipt[%d] missing receipt_hash", i)}
		}
		expected, err := computeBundleReceiptHash(r)
		if err != nil {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain", Err: fmt.Errorf("receipt[%d] canonical hash: %w", i, err)}
		}
		if r.ReceiptHash != expected {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain", Err: fmt.Errorf("receipt[%d] hash mismatch: got %s want %s", i, r.ReceiptHash, expected)}
		}
	}
	return nil
}

// BundleRunnerOption customizes a BundleRunner instance.
type BundleRunnerOption func(*BundleRunner)

// WithBundleReceiptSink attaches a ReceiptSink for bundle reload and rollback receipts.
func WithBundleReceiptSink(sink ReceiptSink) BundleRunnerOption {
	return func(br *BundleRunner) {
		br.sink = sink
	}
}

// WithBundleCyberPolicy configures locked cyber floors enforced against bundle cyber overrides.
func WithBundleCyberPolicy(policy CyberPolicy) BundleRunnerOption {
	return func(br *BundleRunner) {
		br.cyberPolicy = policy
		br.hasCyberPolicy = true
	}
}

// WithBundleWarmPoolSize sets the maximum number of prior generations retained for O(1) rollback.
func WithBundleWarmPoolSize(size int) BundleRunnerOption {
	return func(br *BundleRunner) {
		if size > 0 {
			br.warmPoolSize = size
		}
	}
}

// WithBundleCanaryDefaults sets fallback canary thresholds merged under bundle.Canary.
func WithBundleCanaryDefaults(cfg CanaryConfig) BundleRunnerOption {
	return func(br *BundleRunner) {
		br.canaryDefaults = cfg
	}
}

func WithBundleDriver(prov *DriverProvenance, caps *DriverCapabilities) BundleRunnerOption {
	return func(br *BundleRunner) {
		br.driverProvenance = cloneDriverProvenance(prov)
		br.driverCaps = cloneDriverCapabilities(caps)
	}
}

func WithBundleEffectiveConfigDigest(digest string) BundleRunnerOption {
	return func(br *BundleRunner) {
		br.effectiveConfigDigest = strings.TrimSpace(digest)
	}
}

type warmBundleGeneration struct {
	generation uint64
	stagerGen  uint64
	bundleID   string
	digest     string
	slots      []string
	compiler   *CompilerProvenance
}

// BundleRunner orchestrates atomic multi-op bundle hot-reloads, O(1) warm rollbacks, and live canary supervision.
type BundleRunner struct {
	stager         KernelBundleStager
	sink           ReceiptSink
	warmPoolSize   int
	canaryDefaults CanaryConfig
	watchdog       *CanaryWatchdog

	opMu sync.Mutex
	mu   sync.RWMutex

	cyberPolicy           CyberPolicy
	hasCyberPolicy        bool
	driverProvenance      *DriverProvenance
	driverCaps            *DriverCapabilities
	effectiveConfigDigest string
	activeGen             uint64
	activeStagerGen       uint64
	activeBundleID        string
	activeDigest          string
	activeSlots           []string
	activeCompiler        *CompilerProvenance
	warmStack             []warmBundleGeneration
	history               []BundleReceipt
	receiptSeq            uint64
	lastReceiptHash       string
}

// NewBundleRunner constructs a BundleRunner over stager starting at baseline generation 1.
func NewBundleRunner(stager KernelBundleStager, opts ...BundleRunnerOption) *BundleRunner {
	br := &BundleRunner{
		stager:          stager,
		warmPoolSize:    defaultBundleWarmPoolSize,
		activeGen:       1,
		activeStagerGen: 1,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(br)
		}
	}
	br.watchdog = NewCanaryWatchdog(br.canaryDefaults)
	return br
}

func (br *BundleRunner) setCyberPolicy(policy CyberPolicy) {
	if br == nil {
		return
	}
	br.mu.Lock()
	defer br.mu.Unlock()
	br.cyberPolicy = policy
	br.hasCyberPolicy = true
}

func (br *BundleRunner) setDriverDefaults(prov *DriverProvenance, caps *DriverCapabilities) {
	if br == nil {
		return
	}
	br.mu.Lock()
	defer br.mu.Unlock()
	if br.driverProvenance == nil && prov != nil {
		br.driverProvenance = cloneDriverProvenance(prov)
	}
	if br.driverCaps == nil && caps != nil {
		br.driverCaps = cloneDriverCapabilities(caps)
	}
}

// AttachBundleRunner binds br to r and wires r's LiveTurnObserver hook into br.ObserveLiveTurn.
func (r *Runner) AttachBundleRunner(br *BundleRunner) {
	if r == nil {
		return
	}
	if br == nil {
		r.setBundleRunner(nil, nil)
		return
	}
	spec := r.Engine().Spec()
	br.setCyberPolicy(spec.Cyber)
	br.setDriverDefaults(spec.Hardware.Driver, spec.Hardware.DriverCaps)
	r.setBundleRunner(br, br)
}

// BundleRunner returns the attached BundleRunner, if any.
func (r *Runner) BundleRunner() *BundleRunner {
	if r == nil {
		return nil
	}
	br, _ := r.getBundleRunner().(*BundleRunner)
	return br
}

// ActiveGeneration returns the currently serving bundle generation.
func (br *BundleRunner) ActiveGeneration() uint64 {
	if br == nil {
		return 0
	}
	br.mu.RLock()
	defer br.mu.RUnlock()
	return br.activeGen
}

// History returns a defensive copy of all hash-chained bundle receipts.
func (br *BundleRunner) History() []BundleReceipt {
	if br == nil {
		return nil
	}
	br.mu.RLock()
	defer br.mu.RUnlock()
	out := make([]BundleReceipt, len(br.history))
	for i, r := range br.history {
		out[i] = cloneBundleReceipt(r)
	}
	return out
}

// CanaryStatus returns the current live canary watchdog snapshot.
func (br *BundleRunner) CanaryStatus() CanaryStatus {
	if br == nil {
		return CanaryStatus{State: CanaryIdle}
	}
	return br.watchdog.Status()
}

// Status returns a consistent point-in-time snapshot of the BundleRunner.
func (br *BundleRunner) Status() BundleRunnerStatus {
	if br == nil {
		return BundleRunnerStatus{Canary: CanaryStatus{State: CanaryIdle}}
	}
	br.mu.RLock()
	gens := make([]uint64, len(br.warmStack))
	for i, w := range br.warmStack {
		gens[i] = w.generation
	}
	st := BundleRunnerStatus{
		ActiveGeneration: br.activeGen,
		ActiveBundleID:   br.activeBundleID,
		ActiveDigest:     br.activeDigest,
		ActiveSlots:      slices.Clone(br.activeSlots),
		WarmPoolDepth:    len(br.warmStack),
		WarmPoolCapacity: br.warmPoolSize,
		WarmGenerations:  gens,
		HistoryLen:       len(br.history),
		LastReceiptHash:  br.lastReceiptHash,
	}
	br.mu.RUnlock()
	st.Canary = br.watchdog.Status()
	return st
}

// HotReloadBundle verifies PTX ABI, cyber floors, parity/KL, and probe latency before atomic activation.
func (br *BundleRunner) HotReloadBundle(ctx context.Context, bundle KernelBundle) (BundleReceipt, error) {
	if br == nil {
		return BundleReceipt{}, &Error{Code: CodeInvalid, Op: "bundle.hotreload", Err: errors.New("nil bundle runner")}
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return BundleReceipt{}, err
	}

	br.opMu.Lock()
	defer br.opMu.Unlock()

	if br.stager == nil {
		return BundleReceipt{}, &Error{Code: CodeInvalid, Op: "bundle.hotreload", Err: errors.New("nil kernel bundle stager")}
	}

	br.mu.RLock()
	prevGen := br.activeGen
	prevStagerGen := br.activeStagerGen
	prevBundleID := br.activeBundleID
	prevDigest := br.activeDigest
	prevSlots := slices.Clone(br.activeSlots)
	prevCompiler := cloneCompilerProvenance(br.activeCompiler)
	baseCyber := br.cyberPolicy
	hasCyber := br.hasCyberPolicy
	driverProv := cloneDriverProvenance(br.driverProvenance)
	driverCaps := cloneDriverCapabilities(br.driverCaps)
	effectiveConfigDigest := br.effectiveConfigDigest
	br.mu.RUnlock()

	now := time.Now().UTC().Format(time.RFC3339Nano)
	replacedSlots := collectBundleReplacedSlots(bundle.Ops)
	bundleCompiler := effectiveBundleCompiler(bundle)
	if effectiveConfigDigest == "" {
		effectiveConfigDigest = ComputeEffectiveConfigDigest(driverProv, bundleCompiler)
	}
	receipt := BundleReceipt{
		Schema:                BundleReceiptSchema,
		BundleID:              bundle.ID,
		Status:                HotReloadRejected,
		PreviousGeneration:    prevGen,
		Generation:            prevGen,
		ReplacedSlots:         replacedSlots,
		Driver:                driverProv,
		Compiler:              bundleCompiler,
		EffectiveConfigDigest: effectiveConfigDigest,
		Timestamp:             now,
	}

	if err := validateKernelBundle(bundle); err != nil {
		receipt.Reason = err.Error()
		return receipt, err
	}
	if bundle.RequiredDriverCaps != nil {
		if driverCaps == nil {
			err := newDriverError(
				TokenDriverCapabilityMismatch,
				CodeUnsupported,
				"bundle.driver_caps",
				"bundle requires driver capabilities but runner has none declared",
			)
			receipt.Reason = err.Error()
			return receipt, err
		}
		if err := CheckDriverCapabilities(*driverCaps, *bundle.RequiredDriverCaps); err != nil {
			receipt.Reason = err.Error()
			return receipt, err
		}
	}
	if bundle.Cyber != nil {
		candCyber := *bundle.Cyber
		candCyber.LockedFloors = slices.Clone(bundle.Cyber.LockedFloors)
		if err := validateCyberPolicy(&candCyber); err != nil {
			receipt.Reason = err.Error()
			return receipt, err
		}
		if hasCyber {
			if err := enforceLockedCyberFloors(baseCyber, candCyber); err != nil {
				receipt.Reason = err.Error()
				return receipt, err
			}
		}
	}
	if bundle.ShouldVerifyImageSlotABI() {
		for _, op := range bundle.Ops {
			ptxBytes, err := resolveOpPTXBytes(op)
			if err != nil {
				receipt.Reason = err.Error()
				return receipt, &Error{Code: CodeInvalid, Op: "bundle.ptx_abi", Err: err}
			}
			if err := VerifyImageSlotABI(ptxBytes, op.Entry, op.ExpectedArgs); err != nil {
				receipt.Reason = err.Error()
				return receipt, err
			}
		}
	}

	baseline, err := br.stager.BaselineMetrics(ctx)
	if err != nil {
		receipt.Reason = fmt.Sprintf("baseline metrics: %v", err)
		return receipt, err
	}
	staged, err := br.stager.StageBundle(ctx, bundle)
	if err != nil {
		receipt.Reason = fmt.Sprintf("stage bundle: %v", err)
		return receipt, err
	}

	slotParity := staged.Parity()
	candMetrics := staged.ProbeMetrics()
	receipt.ArtifactDigest = staged.Digest()

	maxKL := bundle.MaxLogitKL
	if maxKL <= 0 {
		maxKL = defaultBundleMaxLogitKL
	}
	maxRatio := bundle.MaxProbeLatencyRatio
	if maxRatio <= 0 {
		maxRatio = defaultBundleMaxProbeLatencyRatio
	}

	parityReport, parityOK, parityReason := evaluateBundleParity(slotParity, maxKL, bundle.MaxAbsDiff)
	parityReport.CandidateDigest = receipt.ArtifactDigest
	latencyOK, latencyReason := evaluateBundleProbeLatency(baseline, candMetrics, maxRatio)

	delta := computeMetricDelta(baseline, candMetrics, (maxRatio-1.0)*100.0)
	receipt.Parity = sanitizeParityReportForJSON(parityReport)
	receipt.Baseline = sanitizeEvalMetricsForJSON(baseline)
	receipt.Candidate = sanitizeEvalMetricsForJSON(candMetrics)
	receipt.Delta = sanitizeMetricDeltaForJSON(delta)

	if !parityOK || !latencyOK {
		_ = staged.Discard()
		if !parityOK {
			receipt.Reason = parityReason
		} else {
			receipt.Reason = latencyReason
		}
		if !bundle.DryRun {
			receipt = br.appendReceiptLocked(receipt)
			br.recordToSink(ctx, receipt)
		}
		return receipt, nil
	}

	if bundle.DryRun {
		_ = staged.Discard()
		receipt.Status = HotReloadApplied
		receipt.Reason = "dry_run"
		return receipt, nil
	}

	actGen, err := staged.Activate()
	if err != nil {
		_ = staged.Discard()
		receipt.Reason = fmt.Sprintf("activate bundle: %v", err)
		return receipt, &Error{Code: CodeConflict, Op: "bundle.activate", Err: err}
	}

	newGen := actGen
	if newGen <= prevGen {
		newGen = prevGen + 1
	}

	baseLat := effectiveProbeLatency(baseline)
	mergedCanary := mergeCanaryConfig(br.canaryDefaults, bundle.Canary)
	normCanary := normalizeCanaryConfig(mergedCanary, baseLat)
	br.watchdog.Arm(newGen, bundle.ID, normCanary)
	canarySnap := br.watchdog.Status()

	br.mu.Lock()
	br.warmStack = append(br.warmStack, warmBundleGeneration{
		generation: prevGen,
		stagerGen:  prevStagerGen,
		bundleID:   prevBundleID,
		digest:     prevDigest,
		slots:      prevSlots,
		compiler:   prevCompiler,
	})
	if len(br.warmStack) > br.warmPoolSize {
		drop := len(br.warmStack) - br.warmPoolSize
		br.warmStack = slices.Clone(br.warmStack[drop:])
	}
	br.activeGen = newGen
	br.activeStagerGen = actGen
	br.activeBundleID = bundle.ID
	br.activeDigest = receipt.ArtifactDigest
	br.activeSlots = slices.Clone(replacedSlots)
	br.activeCompiler = cloneCompilerProvenance(bundleCompiler)
	receipt.Status = HotReloadApplied
	receipt.Generation = newGen
	receipt.Canary = &canarySnap
	receipt = br.appendReceiptLockedLocked(receipt)
	br.mu.Unlock()

	br.recordToSink(ctx, receipt)
	return receipt, nil
}

// RollbackInstant performs an O(1) warm rollback to targetGeneration (0 picks immediate previous).
func (br *BundleRunner) RollbackInstant(ctx context.Context, targetGeneration uint64, reason string) (BundleReceipt, error) {
	if br == nil {
		return BundleReceipt{}, &Error{Code: CodeInvalid, Op: "bundle.rollback", Err: errors.New("nil bundle runner")}
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return BundleReceipt{}, err
	}

	br.opMu.Lock()
	defer br.opMu.Unlock()
	return br.rollbackLocked(ctx, targetGeneration, reason, false, nil)
}

// ObserveLiveTurn feeds live turn telemetry into the canary watchdog and triggers automatic rollback on breach.
func (br *BundleRunner) ObserveLiveTurn(ctx context.Context, latencyMs float64, turnErr error) {
	if br == nil {
		return
	}
	status, triggered := br.watchdog.Observe(latencyMs, turnErr)
	if !triggered {
		return
	}
	br.opMu.Lock()
	defer br.opMu.Unlock()
	br.mu.RLock()
	activeGen := br.activeGen
	br.mu.RUnlock()
	if status.Generation != 0 && activeGen != status.Generation {
		return
	}
	rbCtx := context.Background()
	if ctx != nil {
		rbCtx = context.WithoutCancel(ctx)
	}
	_, _ = br.rollbackLocked(rbCtx, 0, status.TriggerReason, true, &status)
}

func (br *BundleRunner) rollbackLocked(ctx context.Context, targetGeneration uint64, reason string, auto bool, triggerSnap *CanaryStatus) (BundleReceipt, error) {
	if br.stager == nil {
		return BundleReceipt{}, &Error{Code: CodeInvalid, Op: "bundle.rollback", Err: errors.New("nil kernel bundle stager")}
	}

	br.mu.RLock()
	prevGen := br.activeGen
	prevBundleID := br.activeBundleID
	prevSlots := slices.Clone(br.activeSlots)
	stackLen := len(br.warmStack)
	if stackLen == 0 {
		br.mu.RUnlock()
		return BundleReceipt{}, &Error{Code: CodeConflict, Op: "bundle.rollback", Err: errors.New("no warm generation available for rollback")}
	}
	targetIdx := -1
	if targetGeneration == 0 {
		targetIdx = stackLen - 1
	} else {
		for i := stackLen - 1; i >= 0; i-- {
			if br.warmStack[i].generation == targetGeneration {
				targetIdx = i
				break
			}
		}
	}
	if targetIdx < 0 {
		br.mu.RUnlock()
		return BundleReceipt{}, &Error{Code: CodeInvalid, Op: "bundle.rollback", Err: fmt.Errorf("warm generation %d not found in rollback pool", targetGeneration)}
	}
	target := br.warmStack[targetIdx]
	br.mu.RUnlock()

	start := time.Now()
	if err := br.stager.RestoreGeneration(ctx, target.stagerGen); err != nil {
		return BundleReceipt{}, &Error{Code: CodeConflict, Op: "bundle.rollback", Err: err}
	}
	rollbackUs := elapsedMs(start) * 1000.0

	if !auto {
		br.watchdog.Disarm()
	}
	var canarySnap CanaryStatus
	if triggerSnap != nil {
		canarySnap = *triggerSnap
	} else {
		canarySnap = br.watchdog.Status()
	}

	rbBundleID := prevBundleID
	if rbBundleID == "" {
		rbBundleID = target.bundleID
	}
	if strings.TrimSpace(reason) == "" {
		reason = fmt.Sprintf("rolled back from generation %d to %d", prevGen, target.generation)
	}

	br.mu.Lock()
	br.warmStack = slices.Clone(br.warmStack[:targetIdx])
	br.activeGen = target.generation
	br.activeStagerGen = target.stagerGen
	br.activeBundleID = target.bundleID
	br.activeDigest = target.digest
	br.activeSlots = slices.Clone(target.slots)
	br.activeCompiler = cloneCompilerProvenance(target.compiler)
	rbEffectiveDigest := br.effectiveConfigDigest
	if rbEffectiveDigest == "" {
		rbEffectiveDigest = ComputeEffectiveConfigDigest(br.driverProvenance, target.compiler)
	}
	receipt := BundleReceipt{
		Schema:                BundleReceiptSchema,
		BundleID:              rbBundleID,
		Status:                HotReloadRolledBack,
		PreviousGeneration:    prevGen,
		Generation:            target.generation,
		ArtifactDigest:        target.digest,
		ReplacedSlots:         prevSlots,
		Canary:                &canarySnap,
		Driver:                cloneDriverProvenance(br.driverProvenance),
		Compiler:              cloneCompilerProvenance(target.compiler),
		EffectiveConfigDigest: rbEffectiveDigest,
		AutoRolledBack:        auto,
		RollbackLatencyUs:     rollbackUs,
		Reason:                reason,
		Timestamp:             time.Now().UTC().Format(time.RFC3339Nano),
	}
	receipt = br.appendReceiptLockedLocked(receipt)
	br.mu.Unlock()

	br.recordToSink(ctx, receipt)
	return receipt, nil
}

func (br *BundleRunner) appendReceiptLocked(r BundleReceipt) BundleReceipt {
	br.mu.Lock()
	defer br.mu.Unlock()
	return br.appendReceiptLockedLocked(r)
}

func (br *BundleRunner) appendReceiptLockedLocked(r BundleReceipt) BundleReceipt {
	br.receiptSeq++
	r.Seq = br.receiptSeq
	r.PrevReceiptHash = br.lastReceiptHash
	h, err := computeBundleReceiptHash(r)
	if err == nil {
		r.ReceiptHash = h
		br.lastReceiptHash = h
	}
	br.history = append(br.history, cloneBundleReceipt(r))
	if len(br.history) > maxBundleReceiptHistory {
		br.history = slices.Clone(br.history[len(br.history)-maxBundleReceiptHistory:])
	}
	return r
}

func (br *BundleRunner) recordToSink(ctx context.Context, r BundleReceipt) {
	if br.sink == nil {
		return
	}
	_ = br.sink.Record(ctx, cloneBundleReceipt(r))
}

func collectBundleReplacedSlots(ops []KernelBundleOp) []string {
	var out []string
	for _, op := range ops {
		for _, rep := range op.Replaces {
			if r := strings.TrimSpace(rep); r != "" && !slices.Contains(out, r) {
				out = append(out, r)
			}
		}
	}
	if len(out) == 0 {
		for _, op := range ops {
			if s := strings.TrimSpace(op.Slot); s != "" && !slices.Contains(out, s) {
				out = append(out, s)
			}
		}
	}
	return out
}

func evaluateBundleParity(p KernelSlotParity, maxKL, maxAbsDiff float64) (ParityReport, bool, string) {
	report := ParityReport{
		Checked:          true,
		Passed:           p.Passed,
		MaxDiff:          p.MaxAbsDiff,
		KLDivergenceNats: cloneFloatPtr(p.MaxLogitKL),
		CosineMin:        cloneFloatPtr(p.CosineMin),
		TopKOverlap:      cloneFloatPtr(p.TopKOverlap),
		TopK:             p.TopK,
		GreedyMatchRatio: cloneFloatPtr(p.GreedyMatchRatio),
		KernelProbes:     p.Probes,
		KernelMatched:    p.Matched,
	}

	var failReason string
	if reason, ok := validateQuantitativeParity(p); !ok {
		report.Passed = false
		failReason = "non-finite or invalid parity metric: " + reason
	}
	if failReason == "" && !p.Passed {
		failReason = fmt.Sprintf("kernel bundle parity %d/%d probes matched", p.Matched, p.Probes)
		if len(p.Mismatches) > 0 {
			failReason += ": " + p.Mismatches[0]
		}
	}
	if failReason == "" && p.MaxLogitKL != nil && *p.MaxLogitKL > maxKL {
		report.Passed = false
		failReason = fmt.Sprintf("logit KL %.2e > max %.2e", *p.MaxLogitKL, maxKL)
	}
	if failReason == "" && maxAbsDiff > 0 && p.MaxAbsDiff > maxAbsDiff {
		report.Passed = false
		failReason = fmt.Sprintf("max abs diff %.2e > max %.2e", p.MaxAbsDiff, maxAbsDiff)
	}
	if !report.Passed {
		report.Reason = failReason
		if report.MaxDiff == 0 {
			report.MaxDiff = 1.0
		}
	}
	report.PopulateAssessments()
	return report, report.Passed, failReason
}

func evaluateBundleProbeLatency(baseline, candidate EvalMetrics, maxRatio float64) (bool, string) {
	for _, pair := range []struct {
		name string
		val  float64
	}{
		{"baseline.latency_ms", baseline.LatencyMs},
		{"baseline.tau_ms_per_tok", baseline.TauMsPerTok},
		{"candidate.latency_ms", candidate.LatencyMs},
		{"candidate.tau_ms_per_tok", candidate.TauMsPerTok},
		{"candidate.ttft_ms", candidate.TTFTMs},
	} {
		if math.IsNaN(pair.val) || math.IsInf(pair.val, 0) || pair.val < 0 {
			return false, fmt.Sprintf("non-finite or negative probe metric %s (%v)", pair.name, pair.val)
		}
	}
	baseLat := effectiveProbeLatency(baseline)
	candLat := effectiveProbeLatency(candidate)
	if baseLat > 0 {
		if candLat <= 0 {
			return false, fmt.Sprintf("missing candidate probe latency (cand=%.3fms base=%.3fms)", candLat, baseLat)
		}
		ratio := candLat / baseLat
		if math.IsNaN(ratio) || math.IsInf(ratio, 0) || ratio > maxRatio {
			return false, fmt.Sprintf("probe latency ratio %.4f > max %.4f (cand=%.3fms base=%.3fms)", ratio, maxRatio, candLat, baseLat)
		}
	}
	return true, ""
}

func effectiveProbeLatency(m EvalMetrics) float64 {
	if math.IsNaN(m.LatencyMs) || math.IsInf(m.LatencyMs, 0) || m.LatencyMs < 0 {
		return m.LatencyMs
	}
	if math.IsNaN(m.TauMsPerTok) || math.IsInf(m.TauMsPerTok, 0) || m.TauMsPerTok < 0 {
		return m.TauMsPerTok
	}
	if m.LatencyMs > 0 {
		return m.LatencyMs
	}
	return m.TauMsPerTok
}

func sanitizeEvalMetricsForJSON(m EvalMetrics) EvalMetrics {
	m.TauMsPerTok = sanitizeFloatForJSON(m.TauMsPerTok)
	m.TTFTMs = sanitizeFloatForJSON(m.TTFTMs)
	m.TokensPerSec = sanitizeFloatForJSON(m.TokensPerSec)
	m.KVPressure = sanitizeFloatForJSON(m.KVPressure)
	m.LatencyMs = sanitizeFloatForJSON(m.LatencyMs)
	return m
}

func sanitizeMetricDeltaForJSON(d MetricDelta) MetricDelta {
	d.SpeedupX = sanitizeFloatForJSON(d.SpeedupX)
	d.TauDeltaPct = sanitizeFloatForJSON(d.TauDeltaPct)
	d.TTFTDeltaPct = sanitizeFloatForJSON(d.TTFTDeltaPct)
	return d
}

func cloneBundleReceipt(r BundleReceipt) BundleReceipt {
	out := r
	out.ReplacedSlots = slices.Clone(r.ReplacedSlots)
	out.Parity.KLDivergenceNats = cloneFloatPtr(r.Parity.KLDivergenceNats)
	out.Parity.TopKOverlap = cloneFloatPtr(r.Parity.TopKOverlap)
	out.Parity.GreedyMatchRatio = cloneFloatPtr(r.Parity.GreedyMatchRatio)
	out.Parity.CosineMin = cloneFloatPtr(r.Parity.CosineMin)
	out.Parity.Assessments = slices.Clone(r.Parity.Assessments)
	if r.Canary != nil {
		c := *r.Canary
		out.Canary = &c
	}
	out.Driver = cloneDriverProvenance(r.Driver)
	out.Compiler = cloneCompilerProvenance(r.Compiler)
	return out
}
