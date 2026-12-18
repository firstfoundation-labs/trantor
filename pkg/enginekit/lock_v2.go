package enginekit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
)

const (
	ReceiptReferrerSchemaV2    = "trantor.cartridge.receipt/v2"
	DefaultMaxCartridgeMeanKL  = 1e-4
	DefaultMaxCartridgeTokenKL = 1e-3
	MinCartridgeParitySeeds    = 2
)

type EffectContract struct {
	Reads             []string `json:"reads,omitempty"`
	Writes            []string `json:"writes,omitempty"`
	ZeroLocalSpill    bool     `json:"zero_local_spill"`
	NoSideEffects     bool     `json:"no_side_effects"`
	Deterministic     bool     `json:"deterministic"`
	NoDynamicParallel bool     `json:"no_dynamic_parallel"`
}

type SlotABIReport struct {
	Format             string `json:"format"`
	Entry              string `json:"entry"`
	SMArch             uint32 `json:"sm_arch"`
	ArgCount           int    `json:"arg_count"`
	LocalBytes         uint64 `json:"local_bytes"`
	RegCount           uint32 `json:"reg_count"`
	SharedBytes        uint64 `json:"shared_bytes"`
	HasCDP             bool   `json:"has_cdp"`
	HasTrapStub        bool   `json:"has_trap_stub"`
	HasExternCalls     bool   `json:"has_extern_calls"`
	PositiveWorkProven bool   `json:"positive_work_proven"`
	Passed             bool   `json:"passed"`
}

type SeedParitySample struct {
	Seed       uint64  `json:"seed"`
	Tokens     int     `json:"tokens"`
	MeanKL     float64 `json:"mean_kl"`
	MaxTokenKL float64 `json:"max_token_kl"`
	Passed     bool    `json:"passed"`
}

type TwoSeedParityProof struct {
	Samples    []SeedParitySample `json:"samples"`
	MaxMeanKL  float64            `json:"max_mean_kl,omitempty"`
	MaxTokenKL float64            `json:"max_token_kl,omitempty"`
}

type ReceiptReferrerPayload struct {
	Schema        string              `json:"schema"`
	ComponentID   string              `json:"component_id"`
	BundleDigest  string              `json:"bundle_digest"`
	IRDigest      string              `json:"ir_digest"`
	Effect        *EffectContract     `json:"effect_contract"`
	SlotABI       *SlotABIReport      `json:"slot_abi_report"`
	KVEpochKey    *KVEpochKeyV3       `json:"kv_epoch_key"`
	KVEpochDigest string              `json:"kv_epoch_digest,omitempty"`
	ParityProof   *TwoSeedParityProof `json:"parity_proof"`
}

type PackageTarget struct {
	OS           string `json:"os,omitempty"`
	Architecture string `json:"architecture,omitempty"`
	Accelerator  string `json:"accelerator,omitempty"`
	Runtime      string `json:"runtime,omitempty"`
}

type PackageTrustClass string

const (
	TrustData     PackageTrustClass = "data"
	TrustPTX      PackageTrustClass = "ptx"
	TrustCompiled PackageTrustClass = "trusted-compiled"
)

type PackageKind string

const (
	KindPreset         PackageKind = "preset"
	KindPolicyFloor    PackageKind = "policy-floor"
	KindProfile        PackageKind = "profile"
	KindCybernetics    PackageKind = "cybernetics"
	KindKernelBundle   PackageKind = "kernel-bundle"
	KindPlaneComponent PackageKind = "plane-component"
	KindDeployment     PackageKind = "deployment"
)

type ComponentChange struct {
	ID     string        `json:"id"`
	Before ComponentLock `json:"before"`
	After  ComponentLock `json:"after"`
}

type LockDiff struct {
	Added          []ComponentLock   `json:"added,omitempty"`
	Removed        []ComponentLock   `json:"removed,omitempty"`
	Changed        []ComponentChange `json:"changed,omitempty"`
	FloorChanged   bool              `json:"floor_changed,omitempty"`
	FloorWeakened  bool              `json:"floor_weakened,omitempty"`
	WeakenedFloors []string          `json:"weakened_floors,omitempty"`
	DigestChanged  bool              `json:"digest_changed,omitempty"`
}

func IsValidPackageKind(k PackageKind) bool {
	switch k {
	case KindPreset, KindPolicyFloor, KindProfile, KindCybernetics, KindKernelBundle, KindPlaneComponent, KindDeployment:
		return true
	default:
		return false
	}
}

func IsValidPackageTrustClass(t PackageTrustClass) bool {
	switch t {
	case TrustData, TrustPTX, TrustCompiled:
		return true
	default:
		return false
	}
}

func isCanonicalSHA256(s string) bool {
	if !strings.HasPrefix(s, "sha256:") || len(s) != len("sha256:")+64 {
		return false
	}
	for _, c := range s[len("sha256:"):] {
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

func hasV2ComponentFields(c ComponentLock) bool {
	return c.Source != "" || c.Digest != "" || c.Kind != "" || c.TrustClass != "" || c.ReceiptReferrer != "" || c.Target != nil || c.WitnessClass != ""
}

func ValidateComponentLock(c ComponentLock) error {
	if c.ID == "" {
		return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("component id is required")}
	}
	if !isSupportedPlane(c.Plane) {
		return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("component %q has unsupported plane %q", c.ID, c.Plane)}
	}
	if c.Kind != "" && !IsValidPackageKind(c.Kind) {
		return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("component %q has invalid kind %q", c.ID, c.Kind)}
	}
	if c.TrustClass != "" && !IsValidPackageTrustClass(c.TrustClass) {
		return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("component %q has invalid trust_class %q", c.ID, c.TrustClass)}
	}
	if strings.HasPrefix(c.Source, "oci://") {
		if !isCanonicalSHA256(c.Digest) {
			return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("DIGEST_REQUIRED: oci component %q requires canonical sha256 digest", c.ID)}
		}
	} else if c.Digest != "" && !isCanonicalSHA256(c.Digest) {
		return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("DIGEST_REQUIRED: component %q digest must be canonical sha256", c.ID)}
	}
	if c.Kind == KindKernelBundle {
		if !isCanonicalSHA256(c.ReceiptReferrer) {
			return &Error{Code: CodePolicyViolation, Op: "lock.validate", Err: fmt.Errorf("RECEIPT_REQUIRED: kernel-bundle %q requires canonical sha256 receipt_referrer digest", c.ID)}
		}
	} else if c.ReceiptReferrer != "" && !isCanonicalSHA256(c.ReceiptReferrer) {
		return &Error{Code: CodePolicyViolation, Op: "lock.validate", Err: fmt.Errorf("RECEIPT_REQUIRED: component %q receipt_referrer must be canonical sha256", c.ID)}
	}
	return nil
}

func (l Lockfile) ValidateLock() error {
	if l.Schema != LockSchema && l.Schema != LockSchemaV2 {
		return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("unsupported lock schema %q", l.Schema)}
	}
	seen := make(map[string]bool, len(l.Components))
	for _, c := range l.Components {
		if err := ValidateComponentLock(c); err != nil {
			return err
		}
		key := string(c.Plane) + ":" + c.ID
		if seen[key] {
			return &Error{Code: CodeConflict, Op: "lock.validate", Err: fmt.Errorf("duplicate component %q on plane %q", c.ID, c.Plane)}
		}
		seen[key] = true
	}
	return nil
}

func CheckFloorMonotonicity(prev, next []string) ([]string, error) {
	nextSet := make(map[string]bool, len(next))
	for _, f := range next {
		nextSet[f] = true
	}
	var dropped []string
	for _, f := range prev {
		if !nextSet[f] {
			dropped = append(dropped, f)
		}
	}
	sort.Strings(dropped)
	if len(dropped) > 0 {
		return dropped, &Error{
			Code: CodePolicyViolation,
			Op:   "lock.floor_monotonicity",
			Err:  fmt.Errorf("POLICY_FLOOR_WEAKENED: dropped locked floors %v", dropped),
		}
	}
	return nil, nil
}

func (l *Lockfile) UpsertComponent(c ComponentLock) error {
	if l == nil {
		return &Error{Code: CodeInvalid, Op: "lock.upsert", Err: fmt.Errorf("nil lockfile")}
	}
	if err := ValidateComponentLock(c); err != nil {
		return err
	}
	replaced := false
	for i := range l.Components {
		if l.Components[i].ID == c.ID {
			l.Components[i] = c
			replaced = true
			break
		}
	}
	if !replaced {
		l.Components = append(l.Components, c)
	}
	sort.Slice(l.Components, func(i, j int) bool {
		if l.Components[i].Plane != l.Components[j].Plane {
			return l.Components[i].Plane < l.Components[j].Plane
		}
		return l.Components[i].ID < l.Components[j].ID
	})
	if l.Schema == "" || (l.Schema == LockSchema && hasV2ComponentFields(c)) {
		l.Schema = LockSchemaV2
	}
	digest, err := l.ComputeDigest()
	if err != nil {
		return err
	}
	l.SpecDigest = digest
	return nil
}

func (l *Lockfile) RemoveComponent(id string) error {
	if l == nil {
		return &Error{Code: CodeInvalid, Op: "lock.remove", Err: fmt.Errorf("nil lockfile")}
	}
	idx := -1
	for i := range l.Components {
		if l.Components[i].ID == id {
			idx = i
			break
		}
	}
	if idx < 0 {
		return &Error{Code: CodeInvalid, Op: "lock.remove", Err: fmt.Errorf("component %q not found", id)}
	}
	l.Components = append(l.Components[:idx], l.Components[idx+1:]...)
	digest, err := l.ComputeDigest()
	if err != nil {
		return err
	}
	l.SpecDigest = digest
	return nil
}

func DiffLockfiles(oldLock, newLock Lockfile) LockDiff {
	oldByID := make(map[string]ComponentLock, len(oldLock.Components))
	for _, c := range oldLock.Components {
		oldByID[c.ID] = c
	}
	newByID := make(map[string]ComponentLock, len(newLock.Components))
	for _, c := range newLock.Components {
		newByID[c.ID] = c
	}

	diff := LockDiff{
		DigestChanged: oldLock.SpecDigest != newLock.SpecDigest,
		FloorChanged:  oldLock.FloorDigest != newLock.FloorDigest || !slices.Equal(sortedCopy(oldLock.LockedFloors), sortedCopy(newLock.LockedFloors)),
	}
	if dropped, err := CheckFloorMonotonicity(oldLock.LockedFloors, newLock.LockedFloors); err != nil {
		diff.FloorWeakened = true
		diff.WeakenedFloors = dropped
	}
	for id, nc := range newByID {
		oc, ok := oldByID[id]
		if !ok {
			diff.Added = append(diff.Added, nc)
			continue
		}
		if oc.Plane != nc.Plane || oc.Version != nc.Version || oc.ResolvedVersion != nc.ResolvedVersion ||
			oc.Digest != nc.Digest || oc.Source != nc.Source || oc.Kind != nc.Kind ||
			oc.TrustClass != nc.TrustClass || oc.ReceiptReferrer != nc.ReceiptReferrer || oc.PinMode != nc.PinMode {
			diff.Changed = append(diff.Changed, ComponentChange{ID: id, Before: oc, After: nc})
		}
	}
	for id, oc := range oldByID {
		if _, ok := newByID[id]; !ok {
			diff.Removed = append(diff.Removed, oc)
		}
	}
	sort.Slice(diff.Added, func(i, j int) bool { return diff.Added[i].ID < diff.Added[j].ID })
	sort.Slice(diff.Removed, func(i, j int) bool { return diff.Removed[i].ID < diff.Removed[j].ID })
	sort.Slice(diff.Changed, func(i, j int) bool { return diff.Changed[i].ID < diff.Changed[j].ID })
	return diff
}

func CheckKernelBundlePTXHygiene(b KernelBundle) error {
	for _, op := range b.Ops {
		if op.PTXText != "" {
			if err := checkForbiddenPTXSymbols(op.Slot, op.PTXText); err != nil {
				return err
			}
		}
		if len(op.PTX) > 0 {
			if err := checkForbiddenPTXSymbols(op.Slot, string(op.PTX)); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkForbiddenPTXSymbols(slot, ptx string) error {
	for _, sym := range forbiddenPTXCDPSymbols {
		if strings.Contains(ptx, sym) {
			return &Error{
				Code: CodePolicyViolation,
				Op:   "ptx.hygiene",
				Err:  fmt.Errorf("PTX_POLICY_VIOLATION: slot %q contains forbidden symbol %q", slot, sym),
			}
		}
	}
	return nil
}

func sortedCopy(in []string) []string {
	out := append([]string(nil), in...)
	sort.Strings(out)
	return out
}

func (p ReceiptReferrerPayload) CanonicalJSON() ([]byte, error) {
	return json.Marshal(p)
}

func (p ReceiptReferrerPayload) CanonicalSHA256() (string, error) {
	raw, err := p.CanonicalJSON()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

func ValidateEffectContract(ec *EffectContract) error {
	if ec == nil {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("EFFECT_CONTRACT_REQUIRED: missing effect_contract")}
	}
	if len(ec.Reads) == 0 && len(ec.Writes) == 0 {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("EFFECT_CONTRACT_INVALID: reads and writes cannot both be empty")}
	}
	if !ec.ZeroLocalSpill {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("EFFECT_CONTRACT_VIOLATION: zero_local_spill must be true")}
	}
	if !ec.NoSideEffects {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("EFFECT_CONTRACT_VIOLATION: no_side_effects must be true")}
	}
	if !ec.Deterministic {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("EFFECT_CONTRACT_VIOLATION: deterministic must be true")}
	}
	if !ec.NoDynamicParallel {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("EFFECT_CONTRACT_VIOLATION: no_dynamic_parallel must be true")}
	}
	return nil
}

func ValidateSlotABIReport(rep *SlotABIReport) error {
	if rep == nil {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_REQUIRED: missing slot_abi_report")}
	}
	if !rep.Passed {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_FAILED: slot_abi_report.passed must be true")}
	}
	if strings.TrimSpace(rep.Entry) == "" {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_INVALID: entry symbol is required")}
	}
	if rep.SMArch == 0 {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_INVALID: sm_arch must be > 0")}
	}
	if rep.ArgCount <= 0 {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_INVALID: arg_count must be > 0")}
	}
	if rep.LocalBytes != 0 {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_SPILL: local_bytes=%d must be 0", rep.LocalBytes)}
	}
	if rep.HasCDP {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_CDP_FORBIDDEN: dynamic parallelism is forbidden")}
	}
	if rep.HasTrapStub {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_TRAP_FORBIDDEN: trap/brkpt stub is forbidden")}
	}
	if rep.HasExternCalls {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_EXTERN_FORBIDDEN: external device calls are forbidden")}
	}
	if !rep.PositiveWorkProven {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("SLOT_ABI_NO_WORK: positive_work_proven must be true")}
	}
	return nil
}

func ValidateTwoSeedParityProof(proof *TwoSeedParityProof) error {
	if proof == nil {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_PROOF_REQUIRED: missing two-seed parity proof")}
	}
	maxMeanKL := DefaultMaxCartridgeMeanKL
	if proof.MaxMeanKL > 0 {
		if math.IsNaN(proof.MaxMeanKL) || math.IsInf(proof.MaxMeanKL, 0) || proof.MaxMeanKL > DefaultMaxCartridgeMeanKL {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_THRESHOLD_WEAKENED: max_mean_kl=%g exceeds floor %g", proof.MaxMeanKL, DefaultMaxCartridgeMeanKL)}
		}
		maxMeanKL = proof.MaxMeanKL
	}
	maxTokenKL := DefaultMaxCartridgeTokenKL
	if proof.MaxTokenKL > 0 {
		if math.IsNaN(proof.MaxTokenKL) || math.IsInf(proof.MaxTokenKL, 0) || proof.MaxTokenKL > DefaultMaxCartridgeTokenKL {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_THRESHOLD_WEAKENED: max_token_kl=%g exceeds floor %g", proof.MaxTokenKL, DefaultMaxCartridgeTokenKL)}
		}
		maxTokenKL = proof.MaxTokenKL
	}
	if len(proof.Samples) < MinCartridgeParitySeeds {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_SEEDS_INSUFFICIENT: got %d samples, require at least %d distinct seeds", len(proof.Samples), MinCartridgeParitySeeds)}
	}
	seenSeeds := make(map[uint64]struct{}, len(proof.Samples))
	for i, s := range proof.Samples {
		if _, dup := seenSeeds[s.Seed]; dup {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_SEED_DUPLICATE: duplicate seed %d", s.Seed)}
		}
		seenSeeds[s.Seed] = struct{}{}
		if !s.Passed {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_SAMPLE_FAILED: sample %d (seed=%d) marked failed", i, s.Seed)}
		}
		if s.Tokens <= 0 {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_SAMPLE_INVALID: sample %d (seed=%d) tokens=%d must be > 0", i, s.Seed, s.Tokens)}
		}
		if math.IsNaN(s.MeanKL) || math.IsInf(s.MeanKL, 0) || s.MeanKL < 0 || s.MeanKL > maxMeanKL {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_KL_EXCEEDED: sample %d (seed=%d) mean_kl=%g exceeds %g", i, s.Seed, s.MeanKL, maxMeanKL)}
		}
		if math.IsNaN(s.MaxTokenKL) || math.IsInf(s.MaxTokenKL, 0) || s.MaxTokenKL < 0 || s.MaxTokenKL > maxTokenKL {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("PARITY_TOKEN_KL_EXCEEDED: sample %d (seed=%d) max_token_kl=%g exceeds %g", i, s.Seed, s.MaxTokenKL, maxTokenKL)}
		}
	}
	return nil
}

func ValidateReceiptReferrerPayload(p ReceiptReferrerPayload) error {
	if p.Schema != ReceiptReferrerSchemaV2 {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_SCHEMA_INVALID: got %q, want %q", p.Schema, ReceiptReferrerSchemaV2)}
	}
	if strings.TrimSpace(p.ComponentID) == "" {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_COMPONENT_REQUIRED: component_id is required")}
	}
	if !isCanonicalSHA256(p.BundleDigest) {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_BUNDLE_DIGEST_INVALID: bundle_digest must be canonical sha256")}
	}
	if !isCanonicalSHA256(p.IRDigest) {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("IR_DIGEST_REQUIRED: ir_digest must be canonical sha256")}
	}
	if err := ValidateEffectContract(p.Effect); err != nil {
		return err
	}
	if err := ValidateSlotABIReport(p.SlotABI); err != nil {
		return err
	}
	if p.KVEpochKey == nil {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("KV_EPOCH_KEY_REQUIRED: kv_epoch_key is required")}
	}
	if strings.TrimSpace(p.KVEpochKey.ModelSHA) == "" || strings.TrimSpace(p.KVEpochKey.TIRSlotDigest) == "" {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("KV_EPOCH_KEY_INCOMPLETE: model_sha and tir_slot_digest are required")}
	}
	computedKV := p.KVEpochKey.CanonicalSHA256()
	if strings.TrimSpace(p.KVEpochDigest) != "" && p.KVEpochDigest != computedKV {
		return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("KV_EPOCH_DIGEST_MISMATCH: payload %q != computed %q", p.KVEpochDigest, computedKV)}
	}
	if err := ValidateTwoSeedParityProof(p.ParityProof); err != nil {
		return err
	}
	return nil
}

func VerifyComponentReceiptReferrer(c ComponentLock, rawPayload []byte) (*ReceiptReferrerPayload, error) {
	if err := ValidateComponentLock(c); err != nil {
		return nil, err
	}
	if c.ReceiptReferrer == "" {
		return nil, &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_REQUIRED: component %q has empty receipt_referrer", c.ID)}
	}
	if len(rawPayload) == 0 {
		return nil, &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_PAYLOAD_REQUIRED: empty referrer payload for component %q", c.ID)}
	}
	sum := sha256.Sum256(rawPayload)
	gotDigest := "sha256:" + hex.EncodeToString(sum[:])
	if gotDigest != c.ReceiptReferrer {
		return nil, &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_DIGEST_MISMATCH: payload sha256 %q != lock receipt_referrer %q", gotDigest, c.ReceiptReferrer)}
	}
	var payload ReceiptReferrerPayload
	if err := json.Unmarshal(rawPayload, &payload); err != nil {
		return nil, &Error{Code: CodeInvalid, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_PAYLOAD_CORRUPT: %w", err)}
	}
	if err := ValidateReceiptReferrerPayload(payload); err != nil {
		return nil, err
	}
	if payload.ComponentID != c.ID {
		return nil, &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_COMPONENT_MISMATCH: payload component_id %q != lock id %q", payload.ComponentID, c.ID)}
	}
	if c.Digest != "" && payload.BundleDigest != c.Digest {
		return nil, &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_BUNDLE_MISMATCH: payload bundle_digest %q != lock digest %q", payload.BundleDigest, c.Digest)}
	}
	return &payload, nil
}

func VerifyLockReceiptReferrers(l Lockfile, payloads map[string][]byte) error {
	if err := l.ValidateLock(); err != nil {
		return err
	}
	for _, c := range l.Components {
		if c.Kind != KindKernelBundle && c.ReceiptReferrer == "" {
			continue
		}
		raw, ok := payloads[c.ReceiptReferrer]
		if !ok {
			return &Error{Code: CodePolicyViolation, Op: "lock.verify_receipt", Err: fmt.Errorf("RECEIPT_PAYLOAD_MISSING: no referrer payload for component %q (%s)", c.ID, c.ReceiptReferrer)}
		}
		if _, err := VerifyComponentReceiptReferrer(c, raw); err != nil {
			return err
		}
	}
	return nil
}
