package enginepkg

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/enginegallery"
	"firstfoundation.si/trantor/pkg/enginekit"
)

const IndexSchema = "trantor.engine.index/v1"

type IndexEntry struct {
	Name            string                         `json:"name"`
	ID              string                         `json:"id"`
	Kind            string                         `json:"kind"`
	Plane           string                         `json:"plane"`
	Version         string                         `json:"version"`
	Source          string                         `json:"source"`
	Digest          string                         `json:"digest,omitempty"`
	PayloadPath     string                         `json:"payload_path,omitempty"`
	PayloadDigest   string                         `json:"payload_digest,omitempty"`
	Target          *enginekit.PackageTarget       `json:"target,omitempty"`
	TrustClass      string                         `json:"trust_class"`
	WitnessClass    string                         `json:"witness_class"`
	ReceiptReferrer string                         `json:"receipt_referrer,omitempty"`
	Description     string                         `json:"description,omitempty"`
	Requires        []string                       `json:"requires,omitempty"`
	Provides        []string                       `json:"provides,omitempty"`
	Conflicts       []string                       `json:"conflicts,omitempty"`
	Commercial      *enginekit.ComponentCommercial `json:"commercial,omitempty"`
}

type Index struct {
	Schema    string       `json:"schema"`
	UpdatedAt string       `json:"updated_at,omitempty"`
	Entries   []IndexEntry `json:"entries"`
}

type SearchOptions struct {
	Query        string
	Plane        string
	Kind         string
	Target       string
	WitnessClass string
}

func BuiltinIndex() Index {
	builtins := enginegallery.Builtins()
	entries := make([]IndexEntry, 0, len(builtins))
	for _, p := range builtins {
		eng, err := p.BuildSpec("firstfoundation.si/trantor")
		plane := string(enginekit.PlaneSurface)
		digest := ""
		if err == nil {
			spec := eng.Spec()
			if len(spec.Components) > 0 {
				plane = string(spec.Components[0].Plane)
			}
			raw, _ := json.Marshal(spec)
			sum := sha256.Sum256(raw)
			digest = "sha256:" + hex.EncodeToString(sum[:])
		}
		entries = append(entries, IndexEntry{
			Name:         "@trantor/preset-" + p.ID,
			ID:           p.ID,
			Kind:         string(enginekit.KindPreset),
			Plane:        plane,
			Version:      "0.1.0",
			Source:       "oci://ghcr.io/firstfoundation-labs/trantor-pkgs/preset-" + p.ID,
			Digest:       digest,
			TrustClass:   string(enginekit.TrustData),
			WitnessClass: "SW-VERIFIED",
			Description:  p.For,
		})
	}
	return Index{
		Schema:  IndexSchema,
		Entries: entries,
	}
}

func LoadIndex(pathOrURL string) (Index, error) {
	if strings.TrimSpace(pathOrURL) == "" {
		return BuiltinIndex(), nil
	}
	var raw []byte
	var err error
	if strings.HasPrefix(pathOrURL, "http://") || strings.HasPrefix(pathOrURL, "https://") {
		client := &http.Client{Timeout: 15 * time.Second}
		resp, reqErr := client.Get(pathOrURL)
		if reqErr != nil {
			return Index{}, fmt.Errorf("fetch index %s: %w", pathOrURL, reqErr)
		}
		defer resp.Body.Close()
		if resp.StatusCode/100 != 2 {
			return Index{}, fmt.Errorf("fetch index %s: status %d", pathOrURL, resp.StatusCode)
		}
		raw, err = io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		if err != nil {
			return Index{}, fmt.Errorf("read index %s: %w", pathOrURL, err)
		}
	} else {
		raw, err = os.ReadFile(pathOrURL)
		if err != nil {
			return Index{}, fmt.Errorf("read index %s: %w", pathOrURL, err)
		}
	}
	var idx Index
	if err := json.Unmarshal(raw, &idx); err != nil {
		return Index{}, fmt.Errorf("parse index: %w", err)
	}
	if idx.Schema != IndexSchema {
		return Index{}, fmt.Errorf("unsupported index schema %q, want %q", idx.Schema, IndexSchema)
	}
	return idx, nil
}

func Search(idx Index, opts SearchOptions) []IndexEntry {
	q := strings.ToLower(strings.TrimSpace(opts.Query))
	plane := strings.ToLower(strings.TrimSpace(opts.Plane))
	kind := strings.ToLower(strings.TrimSpace(opts.Kind))
	target := strings.ToLower(strings.TrimSpace(opts.Target))
	witness := strings.ToUpper(strings.TrimSpace(opts.WitnessClass))

	var out []IndexEntry
	for _, e := range idx.Entries {
		if q != "" && !strings.Contains(strings.ToLower(e.Name+" "+e.ID+" "+e.Description), q) {
			continue
		}
		if plane != "" && strings.ToLower(e.Plane) != plane {
			continue
		}
		if kind != "" && strings.ToLower(e.Kind) != kind {
			continue
		}
		if witness != "" && strings.ToUpper(e.WitnessClass) != witness {
			continue
		}
		if target != "" {
			if e.Target == nil {
				continue
			}
			hay := strings.ToLower(e.Target.OS + "/" + e.Target.Architecture + " " + e.Target.Accelerator + " " + e.Target.Runtime)
			if !strings.Contains(hay, target) {
				continue
			}
		}
		out = append(out, e)
	}
	return out
}

func LookupEntry(idx Index, ref string) (IndexEntry, bool) {
	for _, e := range idx.Entries {
		if e.Name == ref || e.ID == ref || e.Source == ref {
			return e, true
		}
	}
	return IndexEntry{}, false
}
