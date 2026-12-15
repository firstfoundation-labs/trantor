package enginepkg

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"firstfoundation.si/trantor/internal/fakpack"
	"firstfoundation.si/trantor/internal/ociartifact"
	"firstfoundation.si/trantor/internal/stackresolve"
	"firstfoundation.si/trantor/pkg/enginekit"
)

type PublishOptions struct {
	Dir         string
	Name        string
	Version     string
	Kind        string
	Plane       string
	TrustClass  string
	Target      *enginekit.PackageTarget
	ReceiptPath string
	OutLayout   string
	SignKey     string
	Registry    string
	Repo        string
	Tag         string
}

type PublishResult struct {
	Name            string `json:"name"`
	Version         string `json:"version"`
	Kind            string `json:"kind"`
	ManifestDigest  string `json:"manifest_digest"`
	ReceiptReferrer string `json:"receipt_referrer,omitempty"`
	LayoutDir       string `json:"layout_dir,omitempty"`
	ReceiptDir      string `json:"receipt_dir,omitempty"`
	Signed          bool   `json:"signed,omitempty"`
}

type AddOptions struct {
	Dir             string
	Ref             string
	LayoutDir       string
	ReceiptLayout   string
	IndexPath       string
	Registry        string
	Repo            string
	VerifyKey       string
	AllowCompiled   bool
	CreateIfMissing bool
}

type AddResult struct {
	ID              string   `json:"id"`
	Plane           string   `json:"plane"`
	Digest          string   `json:"digest"`
	SpecDigest      string   `json:"spec_digest"`
	FloorDigest     string   `json:"floor_digest,omitempty"`
	LockedFloors    []string `json:"locked_floors,omitempty"`
	ReceiptReferrer string   `json:"receipt_referrer,omitempty"`
	WitnessClass    string   `json:"witness_class,omitempty"`
}

type InstallOptions struct {
	Dir            string
	BundlePath     string
	Registry       string
	FrozenLockfile bool
	Offline        bool
}

type InstallResult struct {
	Installed      int      `json:"installed"`
	Cached         int      `json:"cached"`
	Offline        bool     `json:"offline"`
	SpecDigest     string   `json:"spec_digest"`
	BundleVerified bool     `json:"bundle_verified,omitempty"`
	Digests        []string `json:"digests,omitempty"`
}

type VerifyOptions struct {
	Dir       string
	VerifyKey string
}

type VerifyResult struct {
	Valid      bool     `json:"valid"`
	Schema     string   `json:"schema"`
	SpecDigest string   `json:"spec_digest"`
	Checked    int      `json:"checked"`
	Errors     []string `json:"errors,omitempty"`
}

type BundleOptions struct {
	Dir     string
	OutPath string
}

func defaultCacheDir(dir string) string {
	return filepath.Join(dir, ".trantor", "cache", "oci")
}

func readLock(dir string) (enginekit.Lockfile, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "engine.lock.json"))
	if err != nil {
		return enginekit.Lockfile{}, err
	}
	var lock enginekit.Lockfile
	if err := json.Unmarshal(raw, &lock); err != nil {
		return enginekit.Lockfile{}, err
	}
	return lock, nil
}

func writeLock(dir string, lock enginekit.Lockfile) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(lock, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return os.WriteFile(filepath.Join(dir, "engine.lock.json"), raw, 0o644)
}

func cacheBlob(cacheDir, digest string, data []byte) error {
	hexDigest := strings.TrimPrefix(digest, "sha256:")
	dir := filepath.Join(cacheDir, "blobs", "sha256")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, hexDigest), data, 0o644)
}

func sha256Digest(b []byte) string {
	s := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(s[:])
}

func validateCyberFloorBytes(b []byte) (enginekit.CyberPolicy, error) {
	var policy enginekit.CyberPolicy
	if err := json.Unmarshal(b, &policy); err != nil {
		return policy, fmt.Errorf("parse policy floor: %w", err)
	}
	for _, f := range policy.LockedFloors {
		switch f {
		case "quarantine":
			if !policy.QuarantineEnabled {
				return policy, fmt.Errorf("POLICY_FLOOR_WEAKENED: quarantine locked but disabled")
			}
		case "zero_egress":
			if !policy.ZeroEgress {
				return policy, fmt.Errorf("POLICY_FLOOR_WEAKENED: zero_egress locked but disabled")
			}
		case "tenant_isolation":
			if !policy.TenantIsolation {
				return policy, fmt.Errorf("POLICY_FLOOR_WEAKENED: tenant_isolation locked but disabled")
			}
		case "signed_receipts":
			if !policy.SignedReceipts {
				return policy, fmt.Errorf("POLICY_FLOOR_WEAKENED: signed_receipts locked but disabled")
			}
		}
	}
	return policy, nil
}

func loadPayloadDir(dir string) (map[string][]byte, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	payloads := make(map[string][]byte)
	for _, ent := range entries {
		if ent.IsDir() || strings.HasPrefix(ent.Name(), ".") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, ent.Name()))
		if err != nil {
			return nil, err
		}
		payloads[ent.Name()] = b
	}
	if len(payloads) == 0 {
		return nil, errors.New("package directory contains no payload files")
	}
	return payloads, nil
}

func Publish(opts PublishOptions) (PublishResult, error) {
	if opts.Dir == "" || opts.Name == "" || opts.Version == "" || opts.Kind == "" {
		return PublishResult{}, errors.New("dir, name, version, and kind are required")
	}
	trust := opts.TrustClass
	if trust == "" {
		if opts.Kind == string(enginekit.KindKernelBundle) {
			trust = string(enginekit.TrustPTX)
		} else {
			trust = string(enginekit.TrustData)
		}
	}
	if opts.Kind == string(enginekit.KindKernelBundle) && opts.ReceiptPath == "" {
		return PublishResult{}, errors.New("RECEIPT_REQUIRED: kernel-bundle publish requires --receipt")
	}

	payloads, err := loadPayloadDir(opts.Dir)
	if err != nil {
		return PublishResult{}, err
	}
	if opts.Kind == string(enginekit.KindPolicyFloor) {
		for _, b := range payloads {
			if _, err := validateCyberFloorBytes(b); err != nil {
				return PublishResult{}, err
			}
		}
	}

	meta := ociartifact.EnginePackageMeta{
		Name:       opts.Name,
		Version:    opts.Version,
		Kind:       opts.Kind,
		Plane:      opts.Plane,
		TrustClass: trust,
	}
	if opts.Target != nil {
		meta.TargetOS = opts.Target.OS
		meta.TargetArch = opts.Target.Architecture
		meta.TargetAccelerator = opts.Target.Accelerator
		meta.TargetRuntime = opts.Target.Runtime
	}
	art, err := ociartifact.BuildEnginePackage(meta, payloads)
	if err != nil {
		return PublishResult{}, err
	}

	res := PublishResult{
		Name:           opts.Name,
		Version:        opts.Version,
		Kind:           opts.Kind,
		ManifestDigest: art.Manifest.Digest,
	}
	if opts.OutLayout != "" {
		if err := ociartifact.ExportLayout(opts.OutLayout, art); err != nil {
			return PublishResult{}, err
		}
		res.LayoutDir = opts.OutLayout
		if opts.SignKey != "" {
			if err := os.WriteFile(filepath.Join(opts.OutLayout, "manifest.json"), art.RawManifest, 0o644); err != nil {
				return PublishResult{}, err
			}
			if err := ociartifact.SignArtifact(opts.OutLayout, opts.SignKey); err != nil {
				return PublishResult{}, err
			}
			res.Signed = true
		}
	}

	var client ociartifact.Client
	if opts.Registry != "" && opts.Repo != "" {
		client = ociartifact.Client{Base: opts.Registry, Repository: opts.Repo}
		tag := opts.Tag
		if tag == "" {
			tag = opts.Version
		}
		if err := client.Push(tag, art); err != nil {
			return PublishResult{}, err
		}
	}

	if opts.ReceiptPath != "" {
		rawRec, err := os.ReadFile(opts.ReceiptPath)
		if err != nil {
			return PublishResult{}, err
		}
		var rec ociartifact.EngineReceipt
		if err := json.Unmarshal(rawRec, &rec); err != nil {
			return PublishResult{}, fmt.Errorf("parse receipt: %w", err)
		}
		if rec.Schema == "" {
			rec.Schema = ociartifact.EngineReceiptSchema
		}
		if rec.SubjectDigest == "" {
			rec.SubjectDigest = art.Manifest.Digest
		}
		if rec.PackageKind == "" {
			rec.PackageKind = opts.Kind
		}
		recArt, err := ociartifact.BuildEngineReceiptReferrer(art.Manifest, rec)
		if err != nil {
			return PublishResult{}, err
		}
		res.ReceiptReferrer = recArt.Manifest.Digest
		if opts.OutLayout != "" {
			recDir := opts.OutLayout + "-receipt"
			if err := ociartifact.ExportLayout(recDir, recArt); err != nil {
				return PublishResult{}, err
			}
			res.ReceiptDir = recDir
		}
		if opts.Registry != "" && opts.Repo != "" {
			if err := client.PushReferrer(recArt); err != nil {
				return PublishResult{}, err
			}
		}
	}
	return res, nil
}

func Add(opts AddOptions) (AddResult, error) {
	if opts.Dir == "" {
		return AddResult{}, errors.New("dir is required")
	}
	lock, err := readLock(opts.Dir)
	if err != nil {
		if os.IsNotExist(err) && opts.CreateIfMissing {
			lock = enginekit.Lockfile{
				Schema:          enginekit.LockSchemaV2,
				Generator:       "trantor-engine/v1",
				FAKModule:       "firstfoundation.si/trantor",
				FAKVersion:      "v0.1.5",
				ContractVersion: enginekit.ContractVersion,
				Ownership: map[string]string{
					"engine.lock.json": "generated",
				},
			}
		} else {
			return AddResult{}, err
		}
	}

	var art ociartifact.Artifact
	var source string
	var entry *IndexEntry
	if opts.LayoutDir != "" {
		if opts.VerifyKey != "" {
			if err := ociartifact.VerifyArtifact(opts.LayoutDir, opts.VerifyKey); err != nil {
				return AddResult{}, err
			}
		}
		art, _, err = ociartifact.ImportLayout(opts.LayoutDir)
		if err != nil {
			return AddResult{}, err
		}
		source = opts.Ref
		if source == "" {
			source = "oci://local/" + strings.TrimPrefix(art.Manifest.Digest, "sha256:")[:12]
		}
	} else if opts.Registry != "" && opts.Repo != "" && opts.Ref != "" {
		client := ociartifact.Client{Base: opts.Registry, Repository: opts.Repo}
		digestRef := opts.Ref
		if !strings.HasPrefix(digestRef, "sha256:") {
			desc, err := client.Resolve(opts.Ref)
			if err != nil {
				return AddResult{}, err
			}
			digestRef = desc.Digest
		}
		art, _, err = client.Pull(digestRef)
		if err != nil {
			return AddResult{}, err
		}
		source = "oci://" + strings.TrimRight(strings.TrimPrefix(strings.TrimPrefix(opts.Registry, "https://"), "http://"), "/") + "/" + strings.TrimLeft(opts.Repo, "/")
	} else if opts.Ref != "" {
		idx, err := LoadIndex(opts.IndexPath)
		if err != nil {
			return AddResult{}, err
		}
		found, ok := LookupEntry(idx, opts.Ref)
		if !ok {
			return AddResult{}, fmt.Errorf("package %q not found in index", opts.Ref)
		}
		entry = &found
		source = found.Source
		payload, _ := json.Marshal(found)
		art, err = ociartifact.BuildEnginePackage(ociartifact.EnginePackageMeta{
			Name:       found.Name,
			Version:    found.Version,
			Kind:       found.Kind,
			Plane:      found.Plane,
			TrustClass: found.TrustClass,
		}, map[string][]byte{found.ID + ".json": payload})
		if err != nil {
			return AddResult{}, err
		}
	} else {
		return AddResult{}, errors.New("ref, layout dir, or registry+repo+ref is required")
	}

	var cfg ociartifact.Config
	if err := json.Unmarshal(art.Blobs[art.Parsed.Config.Digest], &cfg); err != nil {
		return AddResult{}, err
	}
	kind := art.Parsed.Annotations["io.trantor.package.kind"]
	trust := art.Parsed.Annotations["io.trantor.package.trust_class"]
	planeStr := art.Parsed.Annotations["io.trantor.package.plane"]
	if planeStr == "" {
		planeStr = string(enginekit.PlaneSurface)
	}
	id := cfg.Name
	if idxSlash := strings.LastIndex(id, "/"); idxSlash >= 0 {
		id = id[idxSlash+1:]
	}
	if trust == string(enginekit.TrustCompiled) && !opts.AllowCompiled {
		return AddResult{}, fmt.Errorf("COMPILED_OPT_IN_REQUIRED: package %q requires --allow-compiled", id)
	}

	var receiptReferrer, witnessClass string
	if entry != nil {
		witnessClass = entry.WitnessClass
		receiptReferrer = entry.ReceiptReferrer
	}
	if kind == string(enginekit.KindKernelBundle) {
		var receipts []ociartifact.EngineReceipt
		if opts.ReceiptLayout != "" {
			rArt, _, err := ociartifact.ImportLayout(opts.ReceiptLayout)
			if err != nil {
				return AddResult{}, err
			}
			for _, l := range rArt.Parsed.Layers {
				if l.MediaType != ociartifact.EngineReceiptMediaType {
					continue
				}
				var rec ociartifact.EngineReceipt
				if err := json.Unmarshal(rArt.Blobs[l.Digest], &rec); err != nil {
					return AddResult{}, err
				}
				if rec.SubjectDigest != art.Manifest.Digest {
					return AddResult{}, fmt.Errorf("RECEIPT_REQUIRED: receipt subject_digest %s != package digest %s", rec.SubjectDigest, art.Manifest.Digest)
				}
				receipts = append(receipts, rec)
				receiptReferrer = rArt.Manifest.Digest
			}
		} else if opts.Registry != "" && opts.Repo != "" {
			client := ociartifact.Client{Base: opts.Registry, Repository: opts.Repo}
			recs, descs, err := ociartifact.VerifyEngineReceiptReferrers(client, art.Manifest.Digest)
			if err == nil && len(recs) > 0 {
				receipts = recs
				receiptReferrer = descs[0].Digest
			}
		}
		if len(receipts) == 0 {
			return AddResult{}, fmt.Errorf("RECEIPT_REQUIRED: kernel-bundle %q requires verified OCI receipt referrer", id)
		}
		witnessClass = receipts[0].WitnessClass
	}

	if err := checkStackConflicts(lock, id, planeStr, entry); err != nil {
		return AddResult{}, err
	}

	if kind == string(enginekit.KindPolicyFloor) {
		for _, layer := range art.Parsed.Layers {
			policy, err := validateCyberFloorBytes(art.Blobs[layer.Digest])
			if err != nil {
				return AddResult{}, err
			}
			if len(lock.LockedFloors) > 0 {
				if _, err := enginekit.CheckFloorMonotonicity(lock.LockedFloors, policy.LockedFloors); err != nil {
					return AddResult{}, err
				}
			}
			lock.LockedFloors = unionSorted(lock.LockedFloors, policy.LockedFloors)
			lock.FloorDigest = sha256Digest([]byte(strings.Join(lock.LockedFloors, ",")))
		}
	}

	cacheDir := defaultCacheDir(opts.Dir)
	for d, b := range art.Blobs {
		if err := cacheBlob(cacheDir, d, b); err != nil {
			return AddResult{}, err
		}
	}
	if err := cacheBlob(cacheDir, art.Manifest.Digest, art.RawManifest); err != nil {
		return AddResult{}, err
	}

	var target *enginekit.PackageTarget
	if entry != nil && entry.Target != nil {
		target = entry.Target
	} else if art.Parsed.Annotations["io.trantor.package.target.accelerator"] != "" || art.Parsed.Annotations["io.trantor.package.target.os"] != "" {
		target = &enginekit.PackageTarget{
			OS:           art.Parsed.Annotations["io.trantor.package.target.os"],
			Architecture: art.Parsed.Annotations["io.trantor.package.target.arch"],
			Accelerator:  art.Parsed.Annotations["io.trantor.package.target.accelerator"],
			Runtime:      art.Parsed.Annotations["io.trantor.package.target.runtime"],
		}
	}

	comp := enginekit.ComponentLock{
		ID:              id,
		Plane:           enginekit.EnginePlane(planeStr),
		Version:         cfg.Version,
		PinMode:         enginekit.PinSHA,
		Pin:             art.Manifest.Digest,
		ResolvedVersion: cfg.Version,
		Kind:            enginekit.PackageKind(kind),
		Source:          source,
		Digest:          art.Manifest.Digest,
		Target:          target,
		TrustClass:      enginekit.PackageTrustClass(trust),
		ReceiptReferrer: receiptReferrer,
		WitnessClass:    witnessClass,
	}
	if err := lock.UpsertComponent(comp); err != nil {
		return AddResult{}, err
	}
	if err := writeLock(opts.Dir, lock); err != nil {
		return AddResult{}, err
	}
	return AddResult{
		ID:              comp.ID,
		Plane:           string(comp.Plane),
		Digest:          comp.Digest,
		SpecDigest:      lock.SpecDigest,
		FloorDigest:     lock.FloorDigest,
		LockedFloors:    lock.LockedFloors,
		ReceiptReferrer: comp.ReceiptReferrer,
		WitnessClass:    comp.WitnessClass,
	}, nil
}

func checkStackConflicts(lock enginekit.Lockfile, newID, newPlane string, entry *IndexEntry) error {
	if entry == nil || (len(entry.Requires) == 0 && len(entry.Conflicts) == 0) {
		return nil
	}
	ev := stackresolve.Evidence{Authority: "enginepkg", Source: "index"}
	var comps []stackresolve.Component
	var roots []string
	for _, c := range lock.Components {
		comps = append(comps, stackresolve.Component{
			ID:       c.ID,
			Kind:     string(c.Kind),
			Version:  c.ResolvedVersion,
			Provides: []string{string(c.Plane)},
			Evidence: ev,
		})
		roots = append(roots, c.ID)
	}
	var rels []stackresolve.Relation
	for _, r := range entry.Requires {
		rels = append(rels, stackresolve.Relation{Kind: stackresolve.Requires, Target: r, Evidence: ev})
	}
	for _, cf := range entry.Conflicts {
		rels = append(rels, stackresolve.Relation{Kind: stackresolve.Conflicts, Target: cf, Evidence: ev})
	}
	comps = append(comps, stackresolve.Component{
		ID:        newID,
		Kind:      entry.Kind,
		Version:   entry.Version,
		Provides:  append([]string{newPlane}, entry.Provides...),
		Relations: rels,
		Evidence:  ev,
	})
	roots = append(roots, newID)
	rec, err := stackresolve.Resolve(context.Background(), "engine-pkg-add", roots, stackresolve.ManifestProvider{
		Manifest: stackresolve.Manifest{
			Schema:     stackresolve.ManifestSchema,
			Workload:   "engine-pkg-add",
			Roots:      roots,
			Components: comps,
		},
	})
	if err != nil {
		return err
	}
	if rec.Conflict != nil {
		return fmt.Errorf("STACK_CONFLICT: %s (%s)", rec.Conflict.Code, rec.Conflict.Wanted)
	}
	return nil
}

func Install(opts InstallOptions) (InstallResult, error) {
	if opts.Dir == "" {
		return InstallResult{}, errors.New("dir is required")
	}
	cacheDir := defaultCacheDir(opts.Dir)
	res := InstallResult{Offline: opts.Offline}
	if opts.BundlePath != "" {
		if _, err := fakpack.ExtractEngineBundle(opts.BundlePath, cacheDir); err != nil {
			return InstallResult{}, err
		}
		res.BundleVerified = true
	}
	lock, err := readLock(opts.Dir)
	if err != nil {
		return InstallResult{}, err
	}
	if err := lock.ValidateLock(); err != nil {
		return InstallResult{}, err
	}
	if opts.FrozenLockfile && lock.SpecDigest != "" {
		want, err := lock.ComputeDigest()
		if err != nil {
			return InstallResult{}, err
		}
		if lock.Preset == "" && lock.SpecDigest != want {
			return InstallResult{}, fmt.Errorf("FROZEN_LOCKFILE_DRIFT: spec_digest %s != computed %s", lock.SpecDigest, want)
		}
	}
	for _, c := range lock.Components {
		if !strings.HasPrefix(c.Source, "oci://") {
			continue
		}
		hexDigest := strings.TrimPrefix(c.Digest, "sha256:")
		blobPath := filepath.Join(cacheDir, "blobs", "sha256", hexDigest)
		if b, err := os.ReadFile(blobPath); err == nil {
			if sha256Digest(b) != c.Digest {
				return InstallResult{}, fmt.Errorf("DIGEST_MISMATCH: cached blob for %q corrupted", c.ID)
			}
			res.Cached++
			res.Installed++
			res.Digests = append(res.Digests, c.Digest)
			continue
		}
		if opts.Offline {
			return InstallResult{}, fmt.Errorf("AIRGAP_VIOLATION: missing cached blob for %q (%s) in offline mode", c.ID, c.Digest)
		}
		if opts.Registry == "" {
			return InstallResult{}, fmt.Errorf("missing cached blob for %q (%s) and no registry configured", c.ID, c.Digest)
		}
		repo := strings.TrimPrefix(c.Source, "oci://")
		if slash := strings.Index(repo, "/"); slash >= 0 {
			repo = repo[slash+1:]
		}
		client := ociartifact.Client{Base: opts.Registry, Repository: repo}
		art, _, err := client.Pull(c.Digest)
		if err != nil {
			return InstallResult{}, err
		}
		for d, b := range art.Blobs {
			if err := cacheBlob(cacheDir, d, b); err != nil {
				return InstallResult{}, err
			}
		}
		if err := cacheBlob(cacheDir, art.Manifest.Digest, art.RawManifest); err != nil {
			return InstallResult{}, err
		}
		res.Installed++
		res.Digests = append(res.Digests, c.Digest)
	}
	res.SpecDigest = lock.SpecDigest
	return res, nil
}

func Verify(opts VerifyOptions) (VerifyResult, error) {
	if opts.Dir == "" {
		return VerifyResult{}, errors.New("dir is required")
	}
	lock, err := readLock(opts.Dir)
	if err != nil {
		return VerifyResult{}, err
	}
	vr := VerifyResult{
		Valid:      true,
		Schema:     lock.Schema,
		SpecDigest: lock.SpecDigest,
	}
	if err := lock.ValidateLock(); err != nil {
		vr.Valid = false
		vr.Errors = append(vr.Errors, err.Error())
		return vr, err
	}
	cacheDir := defaultCacheDir(opts.Dir)
	for _, c := range lock.Components {
		if !strings.HasPrefix(c.Source, "oci://") {
			continue
		}
		vr.Checked++
		hexDigest := strings.TrimPrefix(c.Digest, "sha256:")
		blobPath := filepath.Join(cacheDir, "blobs", "sha256", hexDigest)
		b, err := os.ReadFile(blobPath)
		if err != nil {
			vr.Valid = false
			vr.Errors = append(vr.Errors, fmt.Sprintf("missing cached blob for %q (%s)", c.ID, c.Digest))
			continue
		}
		if sha256Digest(b) != c.Digest {
			vr.Valid = false
			vr.Errors = append(vr.Errors, fmt.Sprintf("digest mismatch for %q", c.ID))
		}
	}
	if !vr.Valid {
		return vr, errors.New(strings.Join(vr.Errors, "; "))
	}
	return vr, nil
}

func Diff(oldPath, newPath string) (enginekit.LockDiff, error) {
	oldRaw, err := os.ReadFile(oldPath)
	if err != nil {
		return enginekit.LockDiff{}, err
	}
	newRaw, err := os.ReadFile(newPath)
	if err != nil {
		return enginekit.LockDiff{}, err
	}
	var oldLock, newLock enginekit.Lockfile
	if err := json.Unmarshal(oldRaw, &oldLock); err != nil {
		return enginekit.LockDiff{}, err
	}
	if err := json.Unmarshal(newRaw, &newLock); err != nil {
		return enginekit.LockDiff{}, err
	}
	return enginekit.DiffLockfiles(oldLock, newLock), nil
}

func Bundle(opts BundleOptions) (*fakpack.EngineBundleResult, error) {
	if opts.Dir == "" || opts.OutPath == "" {
		return nil, errors.New("dir and out path are required")
	}
	return fakpack.CreateEngineBundle(fakpack.EngineBundleOptions{
		LockPath: filepath.Join(opts.Dir, "engine.lock.json"),
		CacheDir: defaultCacheDir(opts.Dir),
		OutPath:  opts.OutPath,
	})
}

func unionSorted(a, b []string) []string {
	m := make(map[string]bool, len(a)+len(b))
	for _, s := range a {
		m[s] = true
	}
	for _, s := range b {
		m[s] = true
	}
	out := make([]string, 0, len(m))
	for s := range m {
		out = append(out, s)
	}
	sort.Strings(out)
	return out
}
