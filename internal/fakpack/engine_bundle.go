package fakpack

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const MediaTypeEngineLockV2 = "application/vnd.trantor.engine.lock.v2+json"

type EngineBundleOptions struct {
	LockPath string
	CacheDir string
	OutPath  string
}

type EngineBundleResult struct {
	OutPath          string   `json:"out_path"`
	SpecDigest       string   `json:"spec_digest"`
	BundleDigest     string   `json:"bundle_digest"`
	Layers           int      `json:"layers"`
	ComponentDigests []string `json:"component_digests,omitempty"`
}

type EngineBundleVerifyResult struct {
	Valid          bool   `json:"valid"`
	Schema         string `json:"schema"`
	SpecDigest     string `json:"spec_digest"`
	LayersVerified int    `json:"layers_verified"`
	AirGapVerified bool   `json:"airgap_verified"`
}

func CreateEngineBundle(opts EngineBundleOptions) (*EngineBundleResult, error) {
	if opts.LockPath == "" || opts.OutPath == "" {
		return nil, wrapError(ErrBundleCorrupt, "lock_path and out_path are required", nil)
	}
	lockRaw, err := os.ReadFile(opts.LockPath)
	if err != nil {
		return nil, wrapError(ErrBundleCorrupt, "read engine.lock.json", err)
	}
	var lock enginekit.Lockfile
	if err := json.Unmarshal(lockRaw, &lock); err != nil {
		return nil, wrapError(ErrBundleCorrupt, "parse engine.lock.json", err)
	}
	if err := lock.ValidateLock(); err != nil {
		return nil, wrapError(ErrLockMismatch, "validate engine.lock.json", err)
	}
	for _, c := range lock.Components {
		if hasHTTP(c.Source) || hasHTTP(c.Override) || hasHTTP(c.Pin) {
			return nil, wrapError(ErrAirgapUnresolvedRemoteDependency, fmt.Sprintf("%s: component %q contains outbound HTTP URL", ErrAirgapViolation, c.ID), nil)
		}
	}

	files := map[string][]byte{
		"engine.lock.json": lockRaw,
	}
	lockDesc := Descriptor{
		MediaType: MediaTypeEngineLockV2,
		Digest:    Digest(lockRaw),
		Size:      int64(len(lockRaw)),
		Annotations: map[string]string{
			"org.opencontainers.image.title": "engine.lock.json",
		},
	}
	layers := []Descriptor{lockDesc}
	seenBlobs := map[string]bool{}
	var compDigests []string

	for _, c := range lock.Components {
		if !strings.HasPrefix(c.Source, "oci://") {
			continue
		}
		if opts.CacheDir == "" {
			return nil, wrapError(ErrAirgapViolation, fmt.Sprintf("missing cache_dir for oci component %q (%s)", c.ID, c.Digest), nil)
		}
		hexDigest := strings.TrimPrefix(c.Digest, "sha256:")
		blobPath := filepath.Join(opts.CacheDir, "blobs", "sha256", hexDigest)
		blobData, err := os.ReadFile(blobPath)
		if err != nil {
			return nil, wrapError(ErrAirgapViolation, fmt.Sprintf("missing cached blob for component %q (%s)", c.ID, c.Digest), err)
		}
		if Digest(blobData) != c.Digest {
			return nil, wrapError(ErrBundleDigestMismatch, fmt.Sprintf("cached blob digest mismatch for %q", c.ID), nil)
		}
		if !seenBlobs[c.Digest] {
			seenBlobs[c.Digest] = true
			rel := "blobs/sha256/" + hexDigest
			files[rel] = blobData
			layers = append(layers, Descriptor{
				MediaType: MediaTypeAssets,
				Digest:    c.Digest,
				Size:      int64(len(blobData)),
				Annotations: map[string]string{
					"org.opencontainers.image.title": rel,
				},
			})
			compDigests = append(compDigests, c.Digest)
		}
	}
	sort.Strings(compDigests)

	cfgBytes, err := json.Marshal(map[string]any{
		"schema":      lock.Schema,
		"spec_digest": lock.SpecDigest,
		"components":  compDigests,
	})
	if err != nil {
		return nil, wrapError(ErrBundleCorrupt, "marshal config.json", err)
	}
	files["config.json"] = cfgBytes
	manifest := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifest,
		ArtifactType:  ArtifactTypeBundle,
		Config: Descriptor{
			MediaType: MediaTypeConfig,
			Digest:    Digest(cfgBytes),
			Size:      int64(len(cfgBytes)),
		},
		Layers: layers,
	}
	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return nil, wrapError(ErrBundleCorrupt, "marshal manifest.json", err)
	}
	files["manifest.json"] = manifestBytes

	if err := writeArchive(opts.OutPath, files); err != nil {
		return nil, wrapError(ErrBundleCorrupt, "write engine bundle archive", err)
	}
	return &EngineBundleResult{
		OutPath:          opts.OutPath,
		SpecDigest:       lock.SpecDigest,
		BundleDigest:     Digest(manifestBytes),
		Layers:           len(layers),
		ComponentDigests: compDigests,
	}, nil
}

func VerifyEngineBundle(bundlePath, expectedSpecDigest string) (*EngineBundleVerifyResult, error) {
	files, err := readArchive(bundlePath)
	if err != nil {
		return nil, wrapError(ErrBundleCorrupt, "read engine bundle archive", err)
	}
	manifestRaw, ok := files["manifest.json"]
	if !ok {
		return nil, wrapError(ErrBundleCorrupt, "manifest.json missing from archive", nil)
	}
	var manifest Manifest
	if err := json.Unmarshal(manifestRaw, &manifest); err != nil {
		return nil, wrapError(ErrBundleCorrupt, "parse manifest.json", err)
	}
	cfgRaw, ok := files["config.json"]
	if !ok || Digest(cfgRaw) != manifest.Config.Digest {
		return nil, wrapError(ErrBundleDigestMismatch, "config.json missing or digest mismatch", nil)
	}
	lockRaw, ok := files["engine.lock.json"]
	if !ok {
		return nil, wrapError(ErrBundleCorrupt, "engine.lock.json missing from archive", nil)
	}
	var lock enginekit.Lockfile
	if err := json.Unmarshal(lockRaw, &lock); err != nil {
		return nil, wrapError(ErrBundleCorrupt, "parse engine.lock.json", err)
	}
	if err := lock.ValidateLock(); err != nil {
		return nil, wrapError(ErrLockMismatch, "validate engine.lock.json", err)
	}
	if expectedSpecDigest != "" && lock.SpecDigest != expectedSpecDigest {
		return nil, wrapError(ErrLockMismatch, fmt.Sprintf("spec_digest %s != expected %s", lock.SpecDigest, expectedSpecDigest), nil)
	}

	layerBlobs := map[string]bool{}
	for _, l := range manifest.Layers {
		title := l.Annotations["org.opencontainers.image.title"]
		b, exists := files[title]
		if !exists {
			return nil, wrapError(ErrBundleDigestMismatch, fmt.Sprintf("layer %q missing from archive", title), nil)
		}
		if Digest(b) != l.Digest {
			return nil, wrapError(ErrBundleDigestMismatch, fmt.Sprintf("layer %q digest mismatch", title), nil)
		}
		layerBlobs[l.Digest] = true
	}

	for _, c := range lock.Components {
		if hasHTTP(c.Source) || hasHTTP(c.Override) || hasHTTP(c.Pin) {
			return nil, wrapError(ErrAirgapUnresolvedRemoteDependency, fmt.Sprintf("component %q contains outbound HTTP URL", c.ID), nil)
		}
		if strings.HasPrefix(c.Source, "oci://") && !layerBlobs[c.Digest] {
			return nil, wrapError(ErrAirgapViolation, fmt.Sprintf("oci component %q digest %s missing from archive", c.ID, c.Digest), nil)
		}
	}

	return &EngineBundleVerifyResult{
		Valid:          true,
		Schema:         lock.Schema,
		SpecDigest:     lock.SpecDigest,
		LayersVerified: len(manifest.Layers),
		AirGapVerified: true,
	}, nil
}

func ExtractEngineBundle(bundlePath, destCacheDir string) (*EngineBundleVerifyResult, error) {
	vr, err := VerifyEngineBundle(bundlePath, "")
	if err != nil {
		return nil, err
	}
	files, err := readArchive(bundlePath)
	if err != nil {
		return nil, wrapError(ErrBundleCorrupt, "read engine bundle archive", err)
	}
	for rel, data := range files {
		if !strings.HasPrefix(rel, "blobs/sha256/") {
			continue
		}
		target := filepath.Join(destCacheDir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return nil, wrapError(ErrBundleCorrupt, "create blob cache dir", err)
		}
		if err := os.WriteFile(target, data, 0o644); err != nil {
			return nil, wrapError(ErrBundleCorrupt, "write cached blob", err)
		}
	}
	return vr, nil
}
