package wipreg

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"
)

const (
	RecordSchema         = "trantor.wip-record.v1"
	ClaimSchema          = "trantor.wip-claim.v1"
	SyncEnvelopeSchema   = "trantor.wip-sync.v1"
	SyncResponseSchema   = "trantor.wip-sync-response.v1"
	BundleManifestSchema = "trantor.wip-bundle.v1"

	GitRefNamespace       = "refs/trantor/wip-reg/v1/"
	GitRemoteRefNamespace = "refs/trantor/remote-wip-reg/"
)

const (
	StateActive       = "active"
	StateCheckpointed = "checkpointed"
	StateParked       = "parked"
	StateBlocked      = "blocked"
	StateReadyToLand  = "ready_to_land"
	StateHandedOff    = "handed_off"
	StateLanded       = "landed"
	StateQuarantined  = "quarantined"
	StateAbandoned    = "abandoned"
	StateUnknown      = "unknown"
)

const (
	LivenessLive    = "live"
	LivenessStale   = "stale"
	LivenessDead    = "dead"
	LivenessUnknown = "unknown"
)

type WIPID string

var wipIDPattern = regexp.MustCompile(`^wip:v1:[0-9a-f]{32}$`)

func NewWIPID() WIPID {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		sum := sha256.Sum256([]byte(time.Now().UTC().Format(time.RFC3339Nano)))
		copy(b[:], sum[:16])
	}
	return WIPID("wip:v1:" + hex.EncodeToString(b[:]))
}

func DeterministicWIPID(repoFP, machineID, harness, sessionID, worktreeKey string) WIPID {
	h := sha256.New()
	for _, part := range []string{repoFP, machineID, harness, sessionID, worktreeKey} {
		fmt.Fprintf(h, "%d:%s\x00", len(part), part)
	}
	sum := h.Sum(nil)
	return WIPID("wip:v1:" + hex.EncodeToString(sum[:16]))
}

func ParseWIPID(s string) (WIPID, error) {
	trimmed := strings.ToLower(strings.TrimSpace(s))
	id := WIPID(trimmed)
	if err := id.Validate(); err != nil {
		return "", err
	}
	return id, nil
}

func (id WIPID) Validate() error {
	if !wipIDPattern.MatchString(string(id)) {
		return fmt.Errorf("invalid wip id %q: want wip:v1:<32hex>", string(id))
	}
	return nil
}

func (id WIPID) String() string {
	return string(id)
}

func (id WIPID) Hex() string {
	if id.Validate() != nil {
		return ""
	}
	return strings.TrimPrefix(string(id), "wip:v1:")
}

type MachineIdentity struct {
	ID       string `json:"id"`
	Hostname string `json:"hostname,omitempty"`
	OS       string `json:"os,omitempty"`
	Arch     string `json:"arch,omitempty"`
	Label    string `json:"label,omitempty"`
}

type RepoIdentity struct {
	Fingerprint    string `json:"fingerprint"`
	RemoteURL      string `json:"remote_url,omitempty"`
	RootCommit     string `json:"root_commit,omitempty"`
	Name           string `json:"name,omitempty"`
	WorktreePath   string `json:"worktree_path,omitempty"`
	WorktreeKey    string `json:"worktree_key,omitempty"`
	Branch         string `json:"branch,omitempty"`
	WorkspaceGroup string `json:"workspace_group,omitempty"`
}

type HarnessIdentity struct {
	Kind             string            `json:"kind"`
	SessionID        string            `json:"session_id,omitempty"`
	ConversationURI  string            `json:"conversation_uri,omitempty"`
	SwarmName        string            `json:"swarm_name,omitempty"`
	SwarmRole        string            `json:"swarm_role,omitempty"`
	PID              int               `json:"pid,omitempty"`
	ProcessStartedAt time.Time         `json:"process_started_at,omitempty"`
	AdapterMeta      map[string]string `json:"adapter_meta,omitempty"`
}

type ObservedFiles struct {
	Modified  []string `json:"modified,omitempty"`
	Staged    []string `json:"staged,omitempty"`
	Untracked []string `json:"untracked,omitempty"`
	Deleted   []string `json:"deleted,omitempty"`
}

type DiffStats struct {
	Files           int      `json:"files"`
	AddedLines      int      `json:"added_lines"`
	DeletedLines    int      `json:"deleted_lines"`
	TouchedPackages []string `json:"touched_packages,omitempty"`
	Languages       []string `json:"languages,omitempty"`
}

type Understanding struct {
	Title               string        `json:"title,omitempty"`
	Objective           string        `json:"objective,omitempty"`
	TicketRef           string        `json:"ticket_ref,omitempty"`
	ClaimedPaths        []string      `json:"claimed_paths,omitempty"`
	Observed            ObservedFiles `json:"observed,omitempty"`
	OwnershipConfidence float64       `json:"ownership_confidence,omitempty"`
	DiffStats           DiffStats     `json:"diff_stats,omitempty"`
	BaseDriftCommits    int           `json:"base_drift_commits,omitempty"`
	RiskFlags           []string      `json:"risk_flags,omitempty"`
	Witness             string        `json:"witness,omitempty"`
	Blocker             string        `json:"blocker,omitempty"`
	NextAction          string        `json:"next_action,omitempty"`
	ResumeBrief         string        `json:"resume_brief,omitempty"`
}

type Artifact struct {
	BaseSHA       string `json:"base_sha,omitempty"`
	HeadSHA       string `json:"head_sha,omitempty"`
	CheckpointRef string `json:"checkpoint_ref,omitempty"`
	CheckpointOID string `json:"checkpoint_oid,omitempty"`
	BundleSHA256  string `json:"bundle_sha256,omitempty"`
	BundleBytes   int64  `json:"bundle_bytes,omitempty"`
	PatchSHA256   string `json:"patch_sha256,omitempty"`
	MetadataOnly  bool   `json:"metadata_only,omitempty"`
}

type ReplicaStatus struct {
	State     string    `json:"state"`
	UpdatedAt time.Time `json:"updated_at"`
	LastError string    `json:"last_error,omitempty"`
	RemoteRef string    `json:"remote_ref,omitempty"`
}

type Record struct {
	Schema           string                   `json:"schema"`
	ID               WIPID                    `json:"id"`
	Rev              int64                    `json:"rev"`
	CreatedAt        time.Time                `json:"created_at"`
	UpdatedAt        time.Time                `json:"updated_at"`
	ExpiresAt        time.Time                `json:"expires_at,omitempty"`
	Tombstone        bool                     `json:"tombstone,omitempty"`
	Machine          MachineIdentity          `json:"machine"`
	Repo             RepoIdentity             `json:"repo"`
	Harness          HarnessIdentity          `json:"harness"`
	State            string                   `json:"state"`
	LandingSubStatus string                   `json:"landing_sub_status,omitempty"`
	Liveness         string                   `json:"liveness"`
	Understanding    Understanding            `json:"understanding"`
	Artifact         Artifact                 `json:"artifact"`
	Replication      map[string]ReplicaStatus `json:"replication,omitempty"`
	RedactedPaths    []string                 `json:"redacted_paths,omitempty"`
	SourceSurface    string                   `json:"source_surface,omitempty"`
	ContentSHA256    string                   `json:"content_sha256,omitempty"`
}

type HandoffClaim struct {
	Schema           string    `json:"schema"`
	WIPID            WIPID     `json:"wip_id"`
	ClaimedByMachine string    `json:"claimed_by_machine"`
	ClaimedByHarness string    `json:"claimed_by_harness,omitempty"`
	ClaimedBySession string    `json:"claimed_by_session,omitempty"`
	ClaimedAt        time.Time `json:"claimed_at"`
	ExpiresAt        time.Time `json:"expires_at,omitempty"`
	Mode             string    `json:"mode,omitempty"`
	Notes            string    `json:"notes,omitempty"`
}

var (
	ErrNotFound       = errors.New("wipreg: record not found")
	ErrAlreadyClaimed = errors.New("wipreg: record already claimed")
)

func ComputeContentSHA256(r Record) string {
	r.ContentSHA256 = ""
	r.Replication = nil
	if r.Schema == "" {
		r.Schema = RecordSchema
	}
	b, err := json.Marshal(r)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func (r *Record) Normalize() {
	if r.Schema == "" {
		r.Schema = RecordSchema
	}
	if r.State == "" {
		r.State = StateUnknown
	}
	if r.Liveness == "" {
		r.Liveness = LivenessUnknown
	}
	r.ContentSHA256 = ComputeContentSHA256(*r)
}

func recordWins(a, b Record) bool {
	if a.Rev != b.Rev {
		return a.Rev > b.Rev
	}
	if !a.UpdatedAt.Equal(b.UpdatedAt) {
		return a.UpdatedAt.After(b.UpdatedAt)
	}
	return a.ContentSHA256 > b.ContentSHA256
}

func MergeRecords(existing, incoming Record) (Record, bool) {
	if existing.ID == "" {
		incoming.Normalize()
		return incoming, true
	}
	existing.Normalize()
	incoming.Normalize()

	winner := existing
	changed := false
	if recordWins(incoming, existing) {
		winner = incoming
		changed = true
	}

	mergedRep := make(map[string]ReplicaStatus, len(existing.Replication)+len(incoming.Replication))
	for k, v := range existing.Replication {
		mergedRep[k] = v
	}
	for k, v := range incoming.Replication {
		cur, ok := mergedRep[k]
		if !ok || v.UpdatedAt.After(cur.UpdatedAt) || (v.UpdatedAt.Equal(cur.UpdatedAt) && v != cur) {
			mergedRep[k] = v
			if cur != v || !ok {
				changed = true
			}
		}
	}
	if len(mergedRep) > 0 {
		winner.Replication = mergedRep
	}
	return winner, changed
}
