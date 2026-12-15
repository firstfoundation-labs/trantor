package ociartifact

import (
	"encoding/json"
	"fmt"
	"net/url"
	"sort"
	"strings"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const (
	EnginePackageArtifactType   = "application/vnd.trantor.engine.package.v1"
	EnginePresetMediaType       = "application/vnd.trantor.engine.preset.v1+json"
	EnginePolicyFloorMediaType  = "application/vnd.trantor.engine.policy-floor.v1+json"
	EngineProfileMediaType      = "application/vnd.trantor.engine.profile.v1+json"
	EngineCyberneticsMediaType  = "application/vnd.trantor.engine.cybernetics.v1+json"
	EngineKernelBundleMediaType = "application/vnd.trantor.engine.kernel-bundle.v1+json"
	EngineLockMediaType         = "application/vnd.trantor.engine.lock.v2+json"
	EngineReceiptArtifactType   = "application/vnd.trantor.engine.receipt.v1"
	EngineReceiptMediaType      = "application/vnd.trantor.engine.receipt.v1+json"
	EngineReceiptSchema         = "trantor.engine.receipt/v1"
)

type EnginePackageMeta struct {
	Name              string            `json:"name"`
	Version           string            `json:"version"`
	Kind              string            `json:"kind"`
	Plane             string            `json:"plane,omitempty"`
	TrustClass        string            `json:"trust_class"`
	TargetOS          string            `json:"target_os,omitempty"`
	TargetArch        string            `json:"target_arch,omitempty"`
	TargetAccelerator string            `json:"target_accelerator,omitempty"`
	TargetRuntime     string            `json:"target_runtime,omitempty"`
	Annotations       map[string]string `json:"annotations,omitempty"`
}

type EngineReceipt struct {
	Schema           string   `json:"schema"`
	SubjectDigest    string   `json:"subject_digest"`
	WitnessClass     string   `json:"witness_class"`
	PackageKind      string   `json:"package_kind,omitempty"`
	GPU              string   `json:"gpu,omitempty"`
	DriverVersion    string   `json:"driver_version,omitempty"`
	SMArch           string   `json:"sm_arch,omitempty"`
	MaxLogitKL       *float64 `json:"max_logit_kl,omitempty"`
	GreedyMatchRatio *float64 `json:"greedy_match_ratio,omitempty"`
	CosineMin        *float64 `json:"cosine_min,omitempty"`
	ThroughputDelta  string   `json:"throughput_delta,omitempty"`
	VerifyCommand    string   `json:"verify_command,omitempty"`
	Timestamp        string   `json:"timestamp,omitempty"`
}

func MediaTypeForEngineKind(kind string) (string, error) {
	switch kind {
	case string(enginekit.KindPreset):
		return EnginePresetMediaType, nil
	case string(enginekit.KindPolicyFloor):
		return EnginePolicyFloorMediaType, nil
	case string(enginekit.KindProfile):
		return EngineProfileMediaType, nil
	case string(enginekit.KindCybernetics):
		return EngineCyberneticsMediaType, nil
	case string(enginekit.KindKernelBundle):
		return EngineKernelBundleMediaType, nil
	case string(enginekit.KindPlaneComponent):
		return ConfigMediaType, nil
	case string(enginekit.KindDeployment):
		return EngineLockMediaType, nil
	default:
		return "", fail("UNSUPPORTED_MEDIA_TYPE", "engine-pkg", "kind", fmt.Sprintf("unsupported engine package kind %q", kind))
	}
}

func BuildEnginePackage(meta EnginePackageMeta, payloads map[string][]byte) (Artifact, error) {
	if meta.Name == "" || meta.Version == "" || meta.Kind == "" || meta.TrustClass == "" {
		return Artifact{}, fail("OBJECT_INVALID", "engine-pkg", "meta", "name, version, kind, and trust_class are required")
	}
	if !enginekit.IsValidPackageTrustClass(enginekit.PackageTrustClass(meta.TrustClass)) {
		return Artifact{}, fail("OBJECT_INVALID", "engine-pkg", "trust_class", fmt.Sprintf("invalid trust_class %q", meta.TrustClass))
	}
	mediaType, err := MediaTypeForEngineKind(meta.Kind)
	if err != nil {
		return Artifact{}, err
	}
	if len(payloads) == 0 {
		return Artifact{}, fail("LAYER_MISSING", "engine-pkg", "payloads", "at least one payload file is required")
	}

	paths := make([]string, 0, len(payloads))
	for p := range payloads {
		if !validPath(p) {
			return Artifact{}, fail("PATH_ESCAPE", "engine-pkg", p, "payload path must be safe and relative")
		}
		if meta.Kind == string(enginekit.KindKernelBundle) && strings.HasSuffix(p, ".json") {
			var kb enginekit.KernelBundle
			if err := json.Unmarshal(payloads[p], &kb); err == nil && len(kb.Ops) > 0 {
				if err := enginekit.CheckKernelBundlePTXHygiene(kb); err != nil {
					return Artifact{}, fail("PTX_POLICY_VIOLATION", "engine-pkg", p, err.Error())
				}
			}
		}
		paths = append(paths, p)
	}
	sort.Strings(paths)

	cfg := Config{
		Schema:  ProfileVersion,
		Name:    meta.Name,
		Version: meta.Version,
		Objects: make([]Object, 0, len(paths)),
	}
	blobs := make(map[string][]byte, len(paths)+1)
	layers := make([]Descriptor, 0, len(paths))
	for _, p := range paths {
		b := payloads[p]
		d := descriptor(mediaType, b)
		d.Annotations = map[string]string{annotationTitle: p, annotationKind: meta.Kind}
		cfg.Objects = append(cfg.Objects, Object{
			Name:      p,
			Kind:      meta.Kind,
			MediaType: mediaType,
			Digest:    d.Digest,
			Path:      p,
		})
		layers = append(layers, d)
		blobs[d.Digest] = append([]byte(nil), b...)
	}

	cb, err := canonical(cfg)
	if err != nil {
		return Artifact{}, err
	}
	cd := descriptor(ConfigMediaType, cb)
	blobs[cd.Digest] = cb

	ann := cloneMap(meta.Annotations)
	if ann == nil {
		ann = map[string]string{}
	}
	ann["io.trantor.package.kind"] = meta.Kind
	ann["io.trantor.package.trust_class"] = meta.TrustClass
	if meta.Plane != "" {
		ann["io.trantor.package.plane"] = meta.Plane
	}
	if meta.TargetOS != "" {
		ann["io.trantor.package.target.os"] = meta.TargetOS
	}
	if meta.TargetArch != "" {
		ann["io.trantor.package.target.arch"] = meta.TargetArch
	}
	if meta.TargetAccelerator != "" {
		ann["io.trantor.package.target.accelerator"] = meta.TargetAccelerator
	}
	if meta.TargetRuntime != "" {
		ann["io.trantor.package.target.runtime"] = meta.TargetRuntime
	}

	m := Manifest{
		SchemaVersion: 2,
		MediaType:     ManifestMediaType,
		ArtifactType:  EnginePackageArtifactType,
		Config:        cd,
		Layers:        layers,
		Annotations:   ann,
	}
	mb, err := canonical(m)
	if err != nil {
		return Artifact{}, err
	}
	md := descriptor(ManifestMediaType, mb)
	md.ArtifactType = EnginePackageArtifactType
	return Artifact{Manifest: md, RawManifest: mb, Parsed: m, Blobs: blobs}, nil
}

func BuildEngineReceiptReferrer(subject Descriptor, receipt EngineReceipt) (Artifact, error) {
	if err := validateDescriptor(subject, "receipt", "subject"); err != nil {
		return Artifact{}, err
	}
	if receipt.Schema != EngineReceiptSchema {
		return Artifact{}, fail("CONFIG_VERSION", "receipt", "schema", fmt.Sprintf("receipt schema must be %q", EngineReceiptSchema))
	}
	if receipt.SubjectDigest != subject.Digest {
		return Artifact{}, fail("DIGEST_MISMATCH", "receipt", "subject_digest", "receipt subject_digest does not match subject descriptor digest")
	}
	if receipt.WitnessClass != "HW-WITNESSED" && receipt.WitnessClass != "SW-VERIFIED" {
		return Artifact{}, fail("OBJECT_INVALID", "receipt", "witness_class", fmt.Sprintf("invalid witness_class %q", receipt.WitnessClass))
	}
	rb, err := canonical(receipt)
	if err != nil {
		return Artifact{}, err
	}
	rd := descriptor(EngineReceiptMediaType, rb)
	rd.Annotations = map[string]string{annotationTitle: "receipt.json", annotationKind: "engine-receipt"}

	cfg := Config{
		Schema:  ProfileVersion,
		Name:    "engine-receipt",
		Version: "1.0.0",
		Objects: []Object{{
			Name:      "receipt.json",
			Kind:      "engine-receipt",
			MediaType: EngineReceiptMediaType,
			Digest:    rd.Digest,
			Path:      "receipt.json",
		}},
	}
	cb, err := canonical(cfg)
	if err != nil {
		return Artifact{}, err
	}
	cd := descriptor(ConfigMediaType, cb)

	m := Manifest{
		SchemaVersion: 2,
		MediaType:     ManifestMediaType,
		ArtifactType:  EngineReceiptArtifactType,
		Config:        cd,
		Layers:        []Descriptor{rd},
		Subject:       &subject,
		Annotations: map[string]string{
			"io.trantor.receipt.witness_class": receipt.WitnessClass,
		},
	}
	mb, err := canonical(m)
	if err != nil {
		return Artifact{}, err
	}
	md := descriptor(ManifestMediaType, mb)
	md.ArtifactType = EngineReceiptArtifactType
	return Artifact{
		Manifest:    md,
		RawManifest: mb,
		Parsed:      m,
		Blobs: map[string][]byte{
			cd.Digest: cb,
			rd.Digest: rb,
		},
	}, nil
}

func (c Client) PushReferrer(a Artifact) error {
	if a.Parsed.Subject == nil {
		return fail("OBJECT_INVALID", "push-referrer", "subject", "referrer manifest requires a subject")
	}
	if _, _, e := Inspect(a.RawManifest, a.Blobs); e != nil {
		return e
	}
	for d, b := range a.Blobs {
		q := "/blobs/uploads/?digest=" + url.QueryEscape(d)
		_, _, s, e := c.do("POST", q, "application/octet-stream", b)
		if e != nil || s/100 != 2 {
			return fail("REGISTRY_ERROR", "push-referrer", d, fmt.Sprintf("status %d: %v", s, e))
		}
	}
	_, _, s, e := c.do("PUT", "/manifests/"+url.PathEscape(a.Manifest.Digest), ManifestMediaType, a.RawManifest)
	if e != nil || s/100 != 2 {
		return fail("REGISTRY_ERROR", "push-referrer", a.Manifest.Digest, fmt.Sprintf("status %d: %v", s, e))
	}
	return nil
}

func VerifyEngineReceiptReferrers(c Client, subjectDigest string) ([]EngineReceipt, []Descriptor, error) {
	refs, err := c.Referrers(subjectDigest)
	if err != nil {
		return nil, nil, err
	}
	var receipts []EngineReceipt
	var descs []Descriptor
	for _, d := range refs {
		if d.ArtifactType != "" && d.ArtifactType != EngineReceiptArtifactType {
			continue
		}
		art, _, err := c.Pull(d.Digest)
		if err != nil {
			return nil, nil, err
		}
		if art.Parsed.ArtifactType != EngineReceiptArtifactType {
			continue
		}
		if art.Parsed.Subject == nil || art.Parsed.Subject.Digest != subjectDigest {
			return nil, nil, fail("DIGEST_MISMATCH", "verify-receipt", d.Digest, "referrer subject digest mismatch")
		}
		for _, layer := range art.Parsed.Layers {
			if layer.MediaType != EngineReceiptMediaType {
				continue
			}
			var rec EngineReceipt
			if err := json.Unmarshal(art.Blobs[layer.Digest], &rec); err != nil {
				return nil, nil, fail("CONFIG_INVALID", "verify-receipt", layer.Digest, err.Error())
			}
			if rec.Schema != EngineReceiptSchema || rec.SubjectDigest != subjectDigest {
				return nil, nil, fail("DIGEST_MISMATCH", "verify-receipt", layer.Digest, "receipt payload does not match subject digest")
			}
			receipts = append(receipts, rec)
			descs = append(descs, art.Manifest)
		}
	}
	return receipts, descs, nil
}
