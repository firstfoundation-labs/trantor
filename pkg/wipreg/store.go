package wipreg

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/pkg/fsatomic"
)

var hex64RE = regexp.MustCompile(`^[0-9a-f]{64}$`)

type Store struct {
	root string
	mu   sync.Mutex
}

type QueryFilter struct {
	RepoFingerprint   string
	RepoName          string
	MachineID         string
	HarnessKind       string
	State             string
	Liveness          string
	TicketRef         string
	IncludeTombstones bool
}

type GCStats struct {
	Records int `json:"records"`
	Claims  int `json:"claims"`
	Blobs   int `json:"blobs"`
	Total   int `json:"total"`
}

type OutboxItem struct {
	ID        string    `json:"id"`
	Target    string    `json:"target"`
	WIPID     WIPID     `json:"wip_id"`
	CreatedAt time.Time `json:"created_at"`
	Attempts  int       `json:"attempts,omitempty"`
	LastError string    `json:"last_error,omitempty"`
}

func DefaultStoreDir() (string, error) {
	if v := strings.TrimSpace(os.Getenv("TRANTOR_WIP_REGISTRY_DIR")); v != "" {
		return v, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".trantor", "wip-registry"), nil
}

func OpenStore(dir string) (*Store, error) {
	if dir == "" {
		var err error
		dir, err = DefaultStoreDir()
		if err != nil {
			return nil, err
		}
	}
	for _, sub := range []string{"records", "blobs", "claims", "outbox"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			return nil, err
		}
	}
	return &Store{root: dir}, nil
}

func (s *Store) Root() string {
	return s.root
}

func (s *Store) recordPath(id WIPID) (string, error) {
	if err := id.Validate(); err != nil {
		return "", err
	}
	return filepath.Join(s.root, "records", id.Hex()+".json"), nil
}

func (s *Store) claimPath(id WIPID) (string, error) {
	if err := id.Validate(); err != nil {
		return "", err
	}
	return filepath.Join(s.root, "claims", id.Hex()+".json"), nil
}

func (s *Store) Upsert(r Record) (Record, bool, error) {
	p, err := s.recordPath(r.ID)
	if err != nil {
		return Record{}, false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	var existing Record
	if b, err := os.ReadFile(p); err == nil {
		_ = json.Unmarshal(b, &existing)
	}
	merged, changed := MergeRecords(existing, r)
	if !changed && existing.ID != "" {
		return existing, false, nil
	}
	data, err := json.MarshalIndent(merged, "", "  ")
	if err != nil {
		return Record{}, false, err
	}
	if err := fsatomic.WriteFileAtomic(p, data, 0o600); err != nil {
		return Record{}, false, err
	}
	return merged, true, nil
}

func (s *Store) UpsertNext(rec Record) (Record, error) {
	p, err := s.recordPath(rec.ID)
	if err != nil {
		return Record{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	var existing Record
	hasExisting := false
	if b, err := os.ReadFile(p); err == nil {
		if json.Unmarshal(b, &existing) == nil && existing.ID != "" {
			hasExisting = true
		}
	}

	now := time.Now().UTC()
	if hasExisting {
		if rec.Rev <= existing.Rev {
			rec.Rev = existing.Rev + 1
		}
		if !existing.CreatedAt.IsZero() && (rec.CreatedAt.IsZero() || rec.CreatedAt.After(existing.CreatedAt)) {
			rec.CreatedAt = existing.CreatedAt
		}
		if rec.UpdatedAt.IsZero() {
			rec.UpdatedAt = now
		}
		if !existing.UpdatedAt.IsZero() && !rec.UpdatedAt.After(existing.UpdatedAt) {
			rec.UpdatedAt = existing.UpdatedAt.Add(time.Nanosecond)
			if now.After(rec.UpdatedAt) {
				rec.UpdatedAt = now
			}
		}
		preserveMetadata(&rec, existing)
	} else {
		if rec.Rev < 1 {
			rec.Rev = 1
		}
		if rec.CreatedAt.IsZero() {
			rec.CreatedAt = now
		}
		if rec.UpdatedAt.IsZero() {
			rec.UpdatedAt = now
		}
	}

	rec = RedactRecord(rec)
	rec.Normalize()
	merged, _ := MergeRecords(existing, rec)
	data, err := json.MarshalIndent(merged, "", "  ")
	if err != nil {
		return Record{}, err
	}
	if err := fsatomic.WriteFileAtomic(p, data, 0o600); err != nil {
		return Record{}, err
	}
	return merged, nil
}

func preserveMetadata(rec *Record, existing Record) {
	if rec.Understanding.Title == "" {
		rec.Understanding.Title = existing.Understanding.Title
	}
	if rec.Understanding.Objective == "" {
		rec.Understanding.Objective = existing.Understanding.Objective
	}
	if rec.Understanding.TicketRef == "" {
		rec.Understanding.TicketRef = existing.Understanding.TicketRef
	}
	if len(rec.Understanding.ClaimedPaths) == 0 && len(existing.Understanding.ClaimedPaths) > 0 {
		rec.Understanding.ClaimedPaths = append([]string(nil), existing.Understanding.ClaimedPaths...)
	}
	if rec.Understanding.Witness == "" {
		rec.Understanding.Witness = existing.Understanding.Witness
	}
	if rec.Understanding.Blocker == "" {
		rec.Understanding.Blocker = existing.Understanding.Blocker
	}
	if rec.Understanding.NextAction == "" {
		rec.Understanding.NextAction = existing.Understanding.NextAction
	}
	if rec.Understanding.ResumeBrief == "" {
		rec.Understanding.ResumeBrief = existing.Understanding.ResumeBrief
	}
	if rec.Harness.SwarmName == "" {
		rec.Harness.SwarmName = existing.Harness.SwarmName
	}
	if rec.Harness.SwarmRole == "" {
		rec.Harness.SwarmRole = existing.Harness.SwarmRole
	}
	if rec.Harness.ConversationURI == "" {
		rec.Harness.ConversationURI = existing.Harness.ConversationURI
	}
	if rec.Repo.WorkspaceGroup == "" {
		rec.Repo.WorkspaceGroup = existing.Repo.WorkspaceGroup
	}
}

func (s *Store) Get(id WIPID) (Record, error) {
	p, err := s.recordPath(id)
	if err != nil {
		return Record{}, err
	}
	b, err := os.ReadFile(p)
	if err != nil {
		if os.IsNotExist(err) {
			return Record{}, ErrNotFound
		}
		return Record{}, err
	}
	var r Record
	if err := json.Unmarshal(b, &r); err != nil {
		return Record{}, err
	}
	return r, nil
}

func (s *Store) GetByMachine(machineID string) ([]Record, error) {
	return s.Query(QueryFilter{MachineID: machineID, IncludeTombstones: true})
}

func (s *Store) Query(f QueryFilter) ([]Record, error) {
	dir := filepath.Join(s.root, "records")
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []Record
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		var r Record
		if err := json.Unmarshal(b, &r); err != nil {
			continue
		}
		if !f.IncludeTombstones && r.Tombstone {
			continue
		}
		if f.RepoFingerprint != "" && r.Repo.Fingerprint != f.RepoFingerprint {
			continue
		}
		if f.RepoName != "" && !strings.EqualFold(r.Repo.Name, f.RepoName) && !strings.EqualFold(r.Repo.Fingerprint, f.RepoName) {
			continue
		}
		if f.MachineID != "" && r.Machine.ID != f.MachineID {
			continue
		}
		if f.HarnessKind != "" && r.Harness.Kind != f.HarnessKind {
			continue
		}
		if f.State != "" && r.State != f.State {
			continue
		}
		if f.Liveness != "" && r.Liveness != f.Liveness {
			continue
		}
		if f.TicketRef != "" && r.Understanding.TicketRef != f.TicketRef {
			continue
		}
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].UpdatedAt.Equal(out[j].UpdatedAt) {
			return out[i].UpdatedAt.After(out[j].UpdatedAt)
		}
		return out[i].ID < out[j].ID
	})
	return out, nil
}

func validateSHA256Hex(s string) (string, error) {
	norm := strings.ToLower(strings.TrimSpace(s))
	if !hex64RE.MatchString(norm) {
		return "", fmt.Errorf("invalid sha256 hex %q", s)
	}
	return norm, nil
}

func (s *Store) PutBlob(data []byte) (string, error) {
	sum := sha256.Sum256(data)
	hexSum := hex.EncodeToString(sum[:])
	p := filepath.Join(s.root, "blobs", hexSum)
	if _, err := os.Stat(p); err == nil {
		return hexSum, nil
	}
	if err := fsatomic.WriteFileAtomic(p, data, 0o600); err != nil {
		return "", err
	}
	return hexSum, nil
}

func (s *Store) GetBlobPath(sha256Hex string) (string, error) {
	norm, err := validateSHA256Hex(sha256Hex)
	if err != nil {
		return "", err
	}
	p := filepath.Join(s.root, "blobs", norm)
	if _, err := os.Stat(p); err != nil {
		if os.IsNotExist(err) {
			return "", ErrNotFound
		}
		return "", err
	}
	return p, nil
}

func (s *Store) ReadBlob(sha256Hex string) ([]byte, error) {
	p, err := s.GetBlobPath(sha256Hex)
	if err != nil {
		return nil, err
	}
	return os.ReadFile(p)
}

func (s *Store) AcquireClaim(c HandoffClaim) error {
	p, err := s.claimPath(c.WIPID)
	if err != nil {
		return err
	}
	if c.Schema == "" {
		c.Schema = ClaimSchema
	}
	if c.ClaimedAt.IsZero() {
		c.ClaimedAt = time.Now().UTC()
	}
	data, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	for attempt := 0; attempt < 2; attempt++ {
		f, err := os.OpenFile(p, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			_, werr := f.Write(data)
			cerr := f.Close()
			if werr != nil {
				_ = os.Remove(p)
				return werr
			}
			return cerr
		}
		if !errors.Is(err, os.ErrExist) {
			return err
		}
		existing, rerr := s.GetClaim(c.WIPID)
		if rerr == nil && !existing.ExpiresAt.IsZero() && time.Now().UTC().After(existing.ExpiresAt) {
			_ = os.Remove(p)
			continue
		}
		return ErrAlreadyClaimed
	}
	return ErrAlreadyClaimed
}

func (s *Store) GetClaim(id WIPID) (HandoffClaim, error) {
	p, err := s.claimPath(id)
	if err != nil {
		return HandoffClaim{}, err
	}
	b, err := os.ReadFile(p)
	if err != nil {
		if os.IsNotExist(err) {
			return HandoffClaim{}, ErrNotFound
		}
		return HandoffClaim{}, err
	}
	var c HandoffClaim
	if err := json.Unmarshal(b, &c); err != nil {
		return HandoffClaim{}, err
	}
	return c, nil
}

func (s *Store) ReleaseClaim(id WIPID) error {
	p, err := s.claimPath(id)
	if err != nil {
		return err
	}
	err = os.Remove(p)
	if os.IsNotExist(err) {
		return nil
	}
	return err
}

func sanitizeOutboxID(id string) (string, error) {
	s := strings.TrimSpace(id)
	if s == "" || strings.ContainsAny(s, `/\..`) {
		return "", fmt.Errorf("invalid outbox id %q", id)
	}
	return s, nil
}

func (s *Store) EnqueueOutbox(item OutboxItem) error {
	if item.ID == "" {
		sum := sha256.Sum256([]byte(fmt.Sprintf("%s:%s:%d", item.Target, item.WIPID, time.Now().UnixNano())))
		item.ID = hex.EncodeToString(sum[:8])
	}
	cleanID, err := sanitizeOutboxID(item.ID)
	if err != nil {
		return err
	}
	if item.CreatedAt.IsZero() {
		item.CreatedAt = time.Now().UTC()
	}
	data, err := json.MarshalIndent(item, "", "  ")
	if err != nil {
		return err
	}
	return fsatomic.WriteFileAtomic(filepath.Join(s.root, "outbox", cleanID+".json"), data, 0o600)
}

func (s *Store) ListOutbox() ([]OutboxItem, error) {
	dir := filepath.Join(s.root, "outbox")
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []OutboxItem
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		var item OutboxItem
		if err := json.Unmarshal(b, &item); err != nil {
			continue
		}
		out = append(out, item)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt.Before(out[j].CreatedAt) })
	return out, nil
}

func (s *Store) ClearOutbox(id string) error {
	cleanID, err := sanitizeOutboxID(id)
	if err != nil {
		return err
	}
	err = os.Remove(filepath.Join(s.root, "outbox", cleanID+".json"))
	if os.IsNotExist(err) {
		return nil
	}
	return err
}

func (s *Store) GC(now time.Time, maxAge time.Duration) (int, error) {
	stats, err := s.GCWithOpts(now, maxAge, false)
	return stats.Total, err
}

func (s *Store) GCWithOpts(now time.Time, maxAge time.Duration, dryRun bool) (GCStats, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	var stats GCStats
	referencedBlobs := make(map[string]struct{})
	recDir := filepath.Join(s.root, "records")
	if entries, err := os.ReadDir(recDir); err == nil {
		for _, e := range entries {
			if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
				continue
			}
			p := filepath.Join(recDir, e.Name())
			b, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			var r Record
			if err := json.Unmarshal(b, &r); err != nil {
				continue
			}
			expired := (!r.ExpiresAt.IsZero() && now.After(r.ExpiresAt)) ||
				(maxAge > 0 && !r.UpdatedAt.IsZero() && now.Sub(r.UpdatedAt) > maxAge && (r.Tombstone || isInactiveRecord(r)))
			if expired {
				if dryRun || os.Remove(p) == nil {
					stats.Records++
					stats.Total++
				}
				continue
			}
			if r.Artifact.BundleSHA256 != "" {
				referencedBlobs[strings.ToLower(r.Artifact.BundleSHA256)] = struct{}{}
			}
			if r.Artifact.PatchSHA256 != "" {
				referencedBlobs[strings.ToLower(r.Artifact.PatchSHA256)] = struct{}{}
			}
		}
	}

	claimDir := filepath.Join(s.root, "claims")
	if entries, err := os.ReadDir(claimDir); err == nil {
		for _, e := range entries {
			if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
				continue
			}
			p := filepath.Join(claimDir, e.Name())
			b, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			var c HandoffClaim
			if err := json.Unmarshal(b, &c); err != nil {
				continue
			}
			if !c.ExpiresAt.IsZero() && now.After(c.ExpiresAt) {
				if dryRun || os.Remove(p) == nil {
					stats.Claims++
					stats.Total++
				}
			}
		}
	}

	blobDir := filepath.Join(s.root, "blobs")
	if entries, err := os.ReadDir(blobDir); err == nil {
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			if _, ok := referencedBlobs[strings.ToLower(e.Name())]; !ok {
				if info, err := e.Info(); err == nil && maxAge > 0 && now.Sub(info.ModTime()) > maxAge {
					if dryRun || os.Remove(filepath.Join(blobDir, e.Name())) == nil {
						stats.Blobs++
						stats.Total++
					}
				}
			}
		}
	}
	return stats, nil
}
