package enginekit

import (
	"fmt"
	"slices"
	"sort"
	"strings"
)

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
		if c.Kind == KindKernelBundle && !strings.HasPrefix(c.ReceiptReferrer, "sha256:") {
			return &Error{Code: CodePolicyViolation, Op: "lock.validate", Err: fmt.Errorf("RECEIPT_REQUIRED: kernel-bundle %q requires receipt_referrer digest", c.ID)}
		}
	} else if c.Digest != "" && !isCanonicalSHA256(c.Digest) {
		return &Error{Code: CodeInvalid, Op: "lock.validate", Err: fmt.Errorf("DIGEST_REQUIRED: component %q digest must be canonical sha256", c.ID)}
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
