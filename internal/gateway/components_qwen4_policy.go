package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/model"
)

type qwen4PolicyComponentReloader struct {
	mu           sync.Mutex
	reloads      int64
	rollbacks    int64
	lastStatus   string
	lastReloadAt string
	lastError    string
}

func NewQwen4PolicyComponentReloader() ComponentReloader {
	return &qwen4PolicyComponentReloader{}
}

func (r *qwen4PolicyComponentReloader) ID() string    { return "qwen4-policy" }
func (r *qwen4PolicyComponentReloader) Plane() string { return "control" }

func (r *qwen4PolicyComponentReloader) Status() ComponentReloadStatus {
	snap := model.LiveQwen4PolicySnapshot()
	lru := model.LiveQwen4ExpertLRUStats()
	r.mu.Lock()
	defer r.mu.Unlock()
	return ComponentReloadStatus{
		ComponentID:  r.ID(),
		Plane:        r.Plane(),
		Configured:   true,
		Generation:   snap.Generation,
		Reloads:      r.reloads,
		Rollbacks:    r.rollbacks,
		Source:       fmt.Sprintf("gen=%d,digest=%s,history=%d,expert_lru_hits=%d,expert_lru_misses=%d,expert_lru_hit_rate=%.4f,expert_lru_slots=%d,expert_lru_max_slots=%d,pinned_layers=%d,lru_reserve_mib=%d", snap.Generation, snap.Digest, snap.HistoryLen, lru.ExpertLRUHits, lru.ExpertLRUMisses, lru.ExpertLRUHitRate, lru.ExpertLRUSlots, lru.ExpertLRUMaxSlots, lru.PinnedLayers, lru.ReserveMiB),
		LastStatus:   r.lastStatus,
		LastReloadAt: r.lastReloadAt,
		LastError:    r.lastError,
	}
}

type qwen4PolicyReloadEnvelope struct {
	DryRun bool            `json:"dry_run"`
	Policy json.RawMessage `json:"policy"`
}

func (r *qwen4PolicyComponentReloader) Reload(_ context.Context, payload json.RawMessage) (ComponentReloadResult, error) {
	trimmed := bytes.TrimSpace(payload)
	if len(trimmed) == 0 {
		return ComponentReloadResult{}, errors.New("qwen4-policy reload payload is required")
	}

	var env qwen4PolicyReloadEnvelope
	if err := json.Unmarshal(trimmed, &env); err != nil {
		return ComponentReloadResult{}, fmt.Errorf("invalid qwen4-policy payload: %w", err)
	}

	pol := model.DefaultQwen4LivePolicy()
	policyRaw := bytes.TrimSpace(env.Policy)
	if len(policyRaw) > 0 && string(policyRaw) != "null" {
		if err := json.Unmarshal(policyRaw, &pol); err != nil {
			return ComponentReloadResult{}, fmt.Errorf("invalid qwen4-policy nested policy payload: %w", err)
		}
	} else {
		if err := json.Unmarshal(trimmed, &pol); err != nil {
			return ComponentReloadResult{}, fmt.Errorf("invalid qwen4-policy payload: %w", err)
		}
	}

	snap, err := model.ApplyQwen4LivePolicy(pol, env.DryRun)
	now := time.Now().UTC().Format(time.RFC3339)

	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastReloadAt = now
	if err != nil {
		r.lastStatus = "rejected"
		r.lastError = err.Error()
		return ComponentReloadResult{}, err
	}

	summaryBytes, _ := json.Marshal(snap)
	if env.DryRun {
		r.lastStatus = "dry_run"
		r.lastError = ""
		return ComponentReloadResult{
			ComponentID: r.ID(),
			Plane:       r.Plane(),
			Generation:  snap.Generation,
			Reloaded:    false,
			Source:      "qwen4-policy:dry_run",
			Summary:     string(summaryBytes),
			Digest:      snap.Digest,
		}, nil
	}

	r.reloads++
	r.lastStatus = "applied"
	r.lastError = ""
	return ComponentReloadResult{
		ComponentID: r.ID(),
		Plane:       r.Plane(),
		Generation:  snap.Generation,
		Reloaded:    true,
		Source:      "qwen4-policy",
		Summary:     string(summaryBytes),
		Digest:      snap.Digest,
	}, nil
}

func (r *qwen4PolicyComponentReloader) Rollback(_ context.Context, generation int) (ComponentReloadResult, error) {
	snap, err := model.RollbackQwen4LivePolicy(generation)
	now := time.Now().UTC().Format(time.RFC3339)

	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastReloadAt = now
	if err != nil {
		r.lastStatus = "rollback_failed"
		r.lastError = strings.TrimSpace(err.Error())
		return ComponentReloadResult{}, err
	}

	r.rollbacks++
	r.lastStatus = "rolled_back"
	r.lastError = ""
	summaryBytes, _ := json.Marshal(snap)
	return ComponentReloadResult{
		ComponentID: r.ID(),
		Plane:       r.Plane(),
		Generation:  snap.Generation,
		RolledBack:  true,
		Source:      "qwen4-policy",
		Summary:     string(summaryBytes),
		Digest:      snap.Digest,
	}, nil
}
