package wipreg

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"firstfoundation.si/trantor/pkg/fsatomic"
)

type BundleManifest struct {
	Schema     string    `json:"schema"`
	ExportedAt time.Time `json:"exported_at"`
	MachineID  string    `json:"machine_id,omitempty"`
	Records    []Record  `json:"records"`
}

func ExportBundle(store *Store, outPath string, filter QueryFilter) (BundleManifest, error) {
	recs, err := store.Query(filter)
	if err != nil {
		return BundleManifest{}, err
	}
	cleanRecs := make([]Record, len(recs))
	for i, r := range recs {
		clean := RedactRecord(r)
		clean.Normalize()
		cleanRecs[i] = clean
	}
	manifest := BundleManifest{
		Schema:     BundleManifestSchema,
		ExportedAt: time.Now().UTC(),
		MachineID:  DetectMachine().ID,
		Records:    cleanRecs,
	}
	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return BundleManifest{}, err
	}

	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)

	if err := writeTarBytes(tw, "manifest.json", manifestBytes); err != nil {
		return BundleManifest{}, err
	}

	seenBlobs := make(map[string]struct{})
	for _, r := range recs {
		for _, shaHex := range []string{r.Artifact.BundleSHA256, r.Artifact.PatchSHA256} {
			if shaHex == "" {
				continue
			}
			norm := strings.ToLower(shaHex)
			if _, ok := seenBlobs[norm]; ok {
				continue
			}
			seenBlobs[norm] = struct{}{}
			data, err := store.ReadBlob(norm)
			if err != nil {
				continue
			}
			if err := writeTarBytes(tw, "blobs/"+norm, data); err != nil {
				return BundleManifest{}, err
			}
		}
	}

	if err := tw.Close(); err != nil {
		return BundleManifest{}, err
	}
	if err := gz.Close(); err != nil {
		return BundleManifest{}, err
	}
	if err := fsatomic.WriteFileAtomic(outPath, buf.Bytes(), 0o600); err != nil {
		return BundleManifest{}, err
	}
	return manifest, nil
}

func writeTarBytes(tw *tar.Writer, name string, data []byte) error {
	hdr := &tar.Header{
		Name: name,
		Mode: 0o600,
		Size: int64(len(data)),
	}
	if err := tw.WriteHeader(hdr); err != nil {
		return err
	}
	_, err := tw.Write(data)
	return err
}

func ImportBundle(store *Store, inPath string) (BundleManifest, int, error) {
	f, err := os.Open(inPath)
	if err != nil {
		return BundleManifest{}, 0, err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return BundleManifest{}, 0, err
	}
	defer gz.Close()

	tr := tar.NewReader(gz)
	var manifest BundleManifest
	hasManifest := false

	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return BundleManifest{}, 0, err
		}
		if hdr.Typeflag != tar.TypeReg {
			continue
		}
		data, err := io.ReadAll(io.LimitReader(tr, MaxBlobBytes+1))
		if err != nil {
			return BundleManifest{}, 0, err
		}
		if len(data) > MaxBlobBytes {
			return BundleManifest{}, 0, fmt.Errorf("bundle entry %s exceeds MaxBlobBytes", hdr.Name)
		}
		cleanName := filepath.ToSlash(filepath.Clean(hdr.Name))
		switch {
		case cleanName == "manifest.json":
			if err := json.Unmarshal(data, &manifest); err != nil {
				return BundleManifest{}, 0, err
			}
			hasManifest = true
		case strings.HasPrefix(cleanName, "blobs/"):
			wantHex, err := validateSHA256Hex(strings.TrimPrefix(cleanName, "blobs/"))
			if err != nil {
				continue
			}
			sum := sha256.Sum256(data)
			if hex.EncodeToString(sum[:]) != wantHex {
				return BundleManifest{}, 0, fmt.Errorf("blob %s checksum mismatch", wantHex)
			}
			if _, err := store.PutBlob(data); err != nil {
				return BundleManifest{}, 0, err
			}
		}
	}

	if !hasManifest {
		return BundleManifest{}, 0, fmt.Errorf("bundle missing manifest.json")
	}

	upserted := 0
	for i, r := range manifest.Records {
		clean := RedactRecord(r)
		clean.Normalize()
		manifest.Records[i] = clean
		if _, changed, err := store.Upsert(clean); err == nil && changed {
			upserted++
		}
	}
	return manifest, upserted, nil
}

type SyncDirOpts struct {
	PushOnly  bool
	FetchOnly bool
}

func SyncDirectory(store *Store, dir string) (imported int, exported int, err error) {
	return SyncDirectoryWithOpts(store, dir, SyncDirOpts{})
}

func SyncDirectoryWithOpts(store *Store, dir string, opts SyncDirOpts) (imported int, exported int, err error) {
	if opts.PushOnly && opts.FetchOnly {
		return 0, 0, fmt.Errorf("push-only and fetch-only are mutually exclusive")
	}
	recDir := filepath.Join(dir, "records")
	blobDir := filepath.Join(dir, "blobs")
	if err := os.MkdirAll(recDir, 0o755); err != nil {
		return 0, 0, err
	}
	if err := os.MkdirAll(blobDir, 0o755); err != nil {
		return 0, 0, err
	}

	if !opts.PushOnly {
		if entries, err := os.ReadDir(recDir); err == nil {
			for _, e := range entries {
				if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
					continue
				}
				b, err := os.ReadFile(filepath.Join(recDir, e.Name()))
				if err != nil {
					continue
				}
				var r Record
				if err := json.Unmarshal(b, &r); err != nil || r.ID.Validate() != nil {
					continue
				}
				clean := RedactRecord(r)
				clean.Normalize()
				if _, changed, err := store.Upsert(clean); err == nil && changed {
					imported++
				}
			}
		}

		if entries, err := os.ReadDir(blobDir); err == nil {
			for _, e := range entries {
				if e.IsDir() {
					continue
				}
				wantHex, err := validateSHA256Hex(e.Name())
				if err != nil {
					continue
				}
				if _, err := store.GetBlobPath(wantHex); err == nil {
					continue
				}
				data, err := os.ReadFile(filepath.Join(blobDir, e.Name()))
				if err != nil {
					continue
				}
				sum := sha256.Sum256(data)
				if hex.EncodeToString(sum[:]) == wantHex {
					_, _ = store.PutBlob(data)
				}
			}
		}
	}

	if opts.FetchOnly {
		return imported, exported, nil
	}

	localRecs, err := store.Query(QueryFilter{IncludeTombstones: true})
	if err != nil {
		return imported, exported, err
	}
	for _, r := range localRecs {
		clean := RedactRecord(r)
		clean.Normalize()
		target := filepath.Join(recDir, clean.ID.Hex()+".json")
		var existing Record
		if b, err := os.ReadFile(target); err == nil {
			_ = json.Unmarshal(b, &existing)
		}
		merged, changed := MergeRecords(existing, clean)
		if changed || existing.ID == "" {
			data, err := json.MarshalIndent(merged, "", "  ")
			if err == nil && fsatomic.WriteFileAtomic(target, data, 0o600) == nil {
				exported++
			}
		}
		for _, shaHex := range []string{clean.Artifact.BundleSHA256, clean.Artifact.PatchSHA256} {
			if shaHex == "" {
				continue
			}
			norm, err := validateSHA256Hex(shaHex)
			if err != nil {
				continue
			}
			dst := filepath.Join(blobDir, norm)
			if _, err := os.Stat(dst); err == nil {
				continue
			}
			if data, err := store.ReadBlob(norm); err == nil {
				_ = fsatomic.WriteFileAtomic(dst, data, 0o600)
			}
		}
	}
	return imported, exported, nil
}
