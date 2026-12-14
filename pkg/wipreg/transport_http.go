package wipreg

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const MaxBlobBytes = 16 << 20

type SyncEnvelope struct {
	Schema      string    `json:"schema"`
	FromMachine string    `json:"from_machine,omitempty"`
	SentAt      time.Time `json:"sent_at"`
	Records     []Record  `json:"records"`
}

type SyncResponse struct {
	Schema    string   `json:"schema"`
	MachineID string   `json:"machine_id,omitempty"`
	Records   []Record `json:"records"`
	Upserted  int      `json:"upserted"`
}

type PeerConfig struct {
	Name  string `json:"name,omitempty"`
	URL   string `json:"url"`
	Token string `json:"token,omitempty"`
}

func checkBearerAuth(r *http.Request, token string) bool {
	if token == "" {
		return true
	}
	auth := r.Header.Get("Authorization")
	const prefix = "Bearer "
	if !strings.HasPrefix(auth, prefix) {
		return false
	}
	got := strings.TrimPrefix(auth, prefix)
	return subtle.ConstantTimeCompare([]byte(got), []byte(token)) == 1
}

func NewHTTPTransportHandler(store *Store, bearerToken string) http.Handler {
	mux := http.NewServeMux()

	authWrap := func(next http.HandlerFunc) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if !checkBearerAuth(r, bearerToken) {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
			next(w, r)
		}
	}

	mux.HandleFunc("/v1/wip/registry/sync", authWrap(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var env SyncEnvelope
		if err := json.NewDecoder(io.LimitReader(r.Body, 8<<20)).Decode(&env); err != nil {
			http.Error(w, "invalid json", http.StatusBadRequest)
			return
		}
		upserted := 0
		for _, rec := range env.Records {
			clean := RedactRecord(rec)
			clean.Normalize()
			if _, changed, err := store.Upsert(clean); err == nil && changed {
				upserted++
			}
		}
		all, err := store.Query(QueryFilter{IncludeTombstones: true})
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		resp := SyncResponse{
			Schema:    SyncResponseSchema,
			MachineID: DetectMachine().ID,
			Records:   all,
			Upserted:  upserted,
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))

	mux.HandleFunc("/v1/wip/registry/records", authWrap(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		q := r.URL.Query()
		recs, err := store.Query(QueryFilter{
			RepoFingerprint:   q.Get("repo"),
			RepoName:          q.Get("repo_name"),
			MachineID:         q.Get("machine"),
			HarnessKind:       q.Get("harness"),
			State:             q.Get("state"),
			TicketRef:         q.Get("ticket"),
			IncludeTombstones: q.Get("tombstones") == "1",
		})
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(SyncResponse{
			Schema:    SyncResponseSchema,
			MachineID: DetectMachine().ID,
			Records:   recs,
		})
	}))

	mux.HandleFunc("/v1/wip/blob/", authWrap(func(w http.ResponseWriter, r *http.Request) {
		shaHex := strings.TrimPrefix(r.URL.Path, "/v1/wip/blob/")
		norm, err := validateSHA256Hex(shaHex)
		if err != nil {
			http.Error(w, "invalid sha256", http.StatusBadRequest)
			return
		}
		switch r.Method {
		case http.MethodPut:
			data, err := io.ReadAll(io.LimitReader(r.Body, MaxBlobBytes+1))
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			if len(data) > MaxBlobBytes {
				http.Error(w, "blob exceeds max size", http.StatusRequestEntityTooLarge)
				return
			}
			sum := sha256.Sum256(data)
			gotHex := hex.EncodeToString(sum[:])
			if gotHex != norm {
				http.Error(w, "sha256 mismatch", http.StatusConflict)
				return
			}
			if _, err := store.PutBlob(data); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			w.WriteHeader(http.StatusOK)
		case http.MethodGet:
			data, err := store.ReadBlob(norm)
			if err != nil {
				if errors.Is(err, ErrNotFound) {
					http.Error(w, "not found", http.StatusNotFound)
					return
				}
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write(data)
		default:
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		}
	}))

	return mux
}

type HTTPPeerClient struct {
	peer   PeerConfig
	client *http.Client
}

func NewHTTPPeerClient(peer PeerConfig, client *http.Client) *HTTPPeerClient {
	if client == nil {
		client = &http.Client{Timeout: 15 * time.Second}
	}
	peer.URL = strings.TrimRight(peer.URL, "/")
	return &HTTPPeerClient{peer: peer, client: client}
}

func (c *HTTPPeerClient) doReq(req *http.Request) (*http.Response, error) {
	if c.peer.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.peer.Token)
	}
	return c.client.Do(req)
}

func (c *HTTPPeerClient) Sync(ctx context.Context, fromMachine string, local []Record) (SyncResponse, error) {
	cleanLocal := make([]Record, len(local))
	for i, r := range local {
		clean := RedactRecord(r)
		clean.Normalize()
		cleanLocal[i] = clean
	}
	env := SyncEnvelope{
		Schema:      SyncEnvelopeSchema,
		FromMachine: fromMachine,
		SentAt:      time.Now().UTC(),
		Records:     cleanLocal,
	}
	body, err := json.Marshal(env)
	if err != nil {
		return SyncResponse{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.peer.URL+"/v1/wip/registry/sync", bytes.NewReader(body))
	if err != nil {
		return SyncResponse{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.doReq(req)
	if err != nil {
		return SyncResponse{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return SyncResponse{}, fmt.Errorf("peer sync http %d", resp.StatusCode)
	}
	var out SyncResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return SyncResponse{}, err
	}
	for i := range out.Records {
		clean := RedactRecord(out.Records[i])
		clean.Normalize()
		out.Records[i] = clean
	}
	return out, nil
}

func (c *HTTPPeerClient) ListRecords(ctx context.Context, f QueryFilter) ([]Record, error) {
	q := url.Values{}
	if f.RepoFingerprint != "" {
		q.Set("repo", f.RepoFingerprint)
	}
	if f.RepoName != "" {
		q.Set("repo_name", f.RepoName)
	}
	if f.MachineID != "" {
		q.Set("machine", f.MachineID)
	}
	if f.HarnessKind != "" {
		q.Set("harness", f.HarnessKind)
	}
	if f.State != "" {
		q.Set("state", f.State)
	}
	if f.TicketRef != "" {
		q.Set("ticket", f.TicketRef)
	}
	if f.IncludeTombstones {
		q.Set("tombstones", "1")
	}
	u := c.peer.URL + "/v1/wip/registry/records"
	if enc := q.Encode(); enc != "" {
		u += "?" + enc
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.doReq(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("peer list http %d", resp.StatusCode)
	}
	var out SyncResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	for i := range out.Records {
		clean := RedactRecord(out.Records[i])
		clean.Normalize()
		out.Records[i] = clean
	}
	return out.Records, nil
}

func (c *HTTPPeerClient) UploadBlob(ctx context.Context, sha256Hex string, data []byte) error {
	norm, err := validateSHA256Hex(sha256Hex)
	if err != nil {
		return err
	}
	if len(data) > MaxBlobBytes {
		return fmt.Errorf("blob size %d exceeds MaxBlobBytes (%d)", len(data), MaxBlobBytes)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, c.peer.URL+"/v1/wip/blob/"+norm, bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/octet-stream")
	resp, err := c.doReq(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		return fmt.Errorf("peer upload blob http %d", resp.StatusCode)
	}
	return nil
}

func (c *HTTPPeerClient) DownloadBlob(ctx context.Context, sha256Hex string) ([]byte, error) {
	norm, err := validateSHA256Hex(sha256Hex)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.peer.URL+"/v1/wip/blob/"+norm, nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.doReq(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return nil, ErrNotFound
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("peer download blob http %d", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, MaxBlobBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > MaxBlobBytes {
		return nil, fmt.Errorf("downloaded blob exceeds MaxBlobBytes")
	}
	sum := sha256.Sum256(data)
	if hex.EncodeToString(sum[:]) != norm {
		return nil, fmt.Errorf("downloaded blob sha256 mismatch")
	}
	return data, nil
}

func LoadPeers(homeDir string) ([]PeerConfig, error) {
	var peers []PeerConfig
	if homeDir == "" {
		if h, err := os.UserHomeDir(); err == nil {
			homeDir = h
		}
	}
	if homeDir != "" {
		p := filepath.Join(homeDir, ".trantor", "peers.json")
		if b, err := os.ReadFile(p); err == nil {
			trimmed := bytes.TrimSpace(b)
			if len(trimmed) > 0 {
				if trimmed[0] == '[' {
					if err := json.Unmarshal(trimmed, &peers); err != nil {
						return nil, err
					}
				} else {
					var wrapper struct {
						Peers []PeerConfig `json:"peers"`
					}
					if err := json.Unmarshal(trimmed, &wrapper); err != nil {
						return nil, err
					}
					peers = append(peers, wrapper.Peers...)
				}
			}
		}
	}

	if env := strings.TrimSpace(os.Getenv("TRANTOR_WIP_PEERS")); env != "" {
		if strings.HasPrefix(env, "[") {
			var extra []PeerConfig
			if err := json.Unmarshal([]byte(env), &extra); err != nil {
				return nil, err
			}
			peers = append(peers, extra...)
		} else {
			for _, item := range strings.Split(env, ",") {
				item = strings.TrimSpace(item)
				if item == "" {
					continue
				}
				if name, u, ok := strings.Cut(item, "="); ok && !strings.HasPrefix(item, "http") {
					peers = append(peers, PeerConfig{Name: strings.TrimSpace(name), URL: strings.TrimSpace(u)})
				} else {
					peers = append(peers, PeerConfig{URL: item})
				}
			}
		}
	}
	return peers, nil
}

func ResolvePeerToken(peerURL, explicitTokenEnv string) string {
	if envName := strings.TrimSpace(explicitTokenEnv); envName != "" {
		if v := strings.TrimSpace(os.Getenv(envName)); v != "" {
			return v
		}
	}
	wantURL := strings.TrimRight(strings.TrimSpace(peerURL), "/")
	if wantURL != "" {
		if peers, err := LoadPeers(""); err == nil {
			for _, p := range peers {
				if strings.TrimRight(strings.TrimSpace(p.URL), "/") == wantURL && strings.TrimSpace(p.Token) != "" {
					return strings.TrimSpace(p.Token)
				}
			}
		}
	}
	return strings.TrimSpace(os.Getenv("TRANTOR_COORDINATION_TOKEN"))
}
