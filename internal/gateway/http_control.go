package gateway

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/control"
	"firstfoundation.si/trantor/internal/ctxmmu"
	"firstfoundation.si/trantor/internal/toolgrammar"
)

var serverControlManagers sync.Map // map[*Server]*control.Manager

// ControlManager returns the control plane manager for the server, initializing it on first use.
func (s *Server) ControlManager() *control.Manager {
	if s == nil {
		return nil
	}
	if v, ok := serverControlManagers.Load(s); ok {
		return v.(*control.Manager)
	}

	s.controlConfigMu.Lock()
	defer s.controlConfigMu.Unlock()

	if v, ok := serverControlManagers.Load(s); ok {
		return v.(*control.Manager)
	}

	cur := s.VersionedConfig()
	initCtrlCfg := control.DefaultConfig()
	initCtrlCfg.CompletionDeadlineMs = cur.Config.CompletionDeadlineMs
	initCtrlCfg.StreamProgressTimeoutMs = cur.Config.StreamProgressTimeoutMs
	initCtrlCfg.MaxWaitingSeqs = cur.Config.MaxWaitingSeqs
	initCtrlCfg.CompactHistoryBudget = cur.Config.CompactHistoryBudget
	initCtrlCfg.CompactAnchorHead = cur.Config.CompactAnchorHead
	if cur.Config.LogLevel != "" {
		initCtrlCfg.LogLevel = cur.Config.LogLevel
	}

	qfn := func() int {
		s.admissionMu.RLock()
		ctl := s.admissionCtl
		s.admissionMu.RUnlock()
		if ctl != nil {
			st := ctl.Stats()
			return st.Waiting + st.Running
		}
		return 0
	}

	mgr, err := control.NewManager(initCtrlCfg, control.DefaultWatchdogConfig(), qfn)
	if err != nil {
		return nil
	}
	mgr.SetWiredFields(control.DefaultWiredFields())
	mgr.SetStrictWiredMode(true)

	mgr.RegisterObserver(func(vc control.VersionedConfig) {
		s.versionedConfig.Store(&VersionedScalarConfig{
			Epoch: vc.Epoch,
			Config: ScalarConfig{
				CompletionDeadlineMs:    vc.Config.CompletionDeadlineMs,
				StreamProgressTimeoutMs: vc.Config.StreamProgressTimeoutMs,
				MaxWaitingSeqs:          vc.Config.MaxWaitingSeqs,
				MaxTotalTokens:          s.MaxTotalTokens(),
				CompactHistoryBudget:    vc.Config.CompactHistoryBudget,
				CompactAnchorHead:       vc.Config.CompactAnchorHead,
				LogLevel:                vc.Config.LogLevel,
			},
		})
		s.admissionMu.RLock()
		ctl := s.admissionCtl
		s.admissionMu.RUnlock()
		if ctl != nil {
			ctl.SetMaxWaiting(int(vc.Config.MaxWaitingSeqs))
		}
	})

	serverControlManagers.Store(s, mgr)
	return mgr
}

func (s *Server) handleControlConfig(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		vc := s.VersionedConfig()
		w.Header().Set("X-Trantor-Config-Epoch", strconv.FormatUint(vc.Epoch, 10))
		writeJSON(w, http.StatusOK, ControlConfigResponse{
			ConfigEpoch: vc.Epoch,
			Config:      vc.Config,
		})
	case http.MethodPatch:
		dec := json.NewDecoder(r.Body)
		var patch ScalarConfigPatch
		if err := dec.Decode(&patch); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
			return
		}
		updated, epoch, err := s.PatchScalarConfig(patch)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		w.Header().Set("X-Trantor-Config-Epoch", strconv.FormatUint(epoch, 10))
		w.Header().Set("X-Trantor-Witness", "verified-atomic-swap")
		writeJSON(w, http.StatusOK, ControlConfigResponse{
			Status:      "applied",
			ConfigEpoch: epoch,
			Config:      *updated,
		})
	default:
		writeErr(w, http.StatusMethodNotAllowed, "use GET or PATCH")
	}
}

// ControlApplyRequest carries a candidate configuration update for apply or dry-run evaluation.
type ControlApplyRequest struct {
	DryRun                         *bool    `json:"dry_run,omitempty"`
	CompletionDeadlineMs           *uint32  `json:"completion_deadline_ms,omitempty"`
	StreamProgressTimeoutMs        *uint32  `json:"stream_progress_timeout_ms,omitempty"`
	MaxWaitingSeqs                 *uint32  `json:"max_waiting_seqs,omitempty"`
	MaxTotalTokens                 *int     `json:"max_total_tokens,omitempty"`
	CompactHistoryBudget           *int     `json:"compact_history_budget,omitempty"`
	CompactAnchorHead              *int     `json:"compact_anchor_head,omitempty"`
	LogLevel                       *string  `json:"log_level,omitempty"`
	SpeculativeDraftDepth          *uint32  `json:"speculative_draft_depth,omitempty"`
	SpeculativeAcceptanceThreshold *float64 `json:"speculative_acceptance_threshold,omitempty"`

	MaxBatchTokens     *uint32 `json:"max_batch_tokens,omitempty"`
	MaxModelLen        *uint32 `json:"max_model_len,omitempty"`
	MaxNumSeqs         *uint32 `json:"max_num_seqs,omitempty"`
	PriorityStrategy   *string `json:"priority_strategy,omitempty"`
	PreemptionStrategy *string `json:"preemption_strategy,omitempty"`

	TargetKVBlocks            *uint32 `json:"target_kv_blocks,omitempty"`
	BlockSizeBytes            *uint32 `json:"block_size_bytes,omitempty"`
	MaxPreallocatedDraftLimit *uint32 `json:"max_preallocated_draft_slots,omitempty"`
	AvailableVRAMBytes        *uint64 `json:"available_vram_bytes,omitempty"`
	ModelWeightsBytes         *uint64 `json:"model_weights_bytes,omitempty"`
	ActivationHeadroomBytes   *uint64 `json:"activation_headroom_bytes,omitempty"`

	DeclaredLatencySLAMS *float64 `json:"declared_latency_sla_ms,omitempty"`
}

func (req ControlApplyRequest) toControlPatch() control.ConfigPatch {
	return control.ConfigPatch{
		CompletionDeadlineMs:           req.CompletionDeadlineMs,
		StreamProgressTimeoutMs:        req.StreamProgressTimeoutMs,
		MaxWaitingSeqs:                 req.MaxWaitingSeqs,
		CompactHistoryBudget:           req.CompactHistoryBudget,
		CompactAnchorHead:              req.CompactAnchorHead,
		LogLevel:                       req.LogLevel,
		SpeculativeDraftDepth:          req.SpeculativeDraftDepth,
		SpeculativeAcceptanceThreshold: req.SpeculativeAcceptanceThreshold,

		MaxBatchTokens:     req.MaxBatchTokens,
		MaxModelLen:        req.MaxModelLen,
		MaxNumSeqs:         req.MaxNumSeqs,
		PriorityStrategy:   req.PriorityStrategy,
		PreemptionStrategy: req.PreemptionStrategy,

		TargetKVBlocks:            req.TargetKVBlocks,
		BlockSizeBytes:            req.BlockSizeBytes,
		MaxPreallocatedDraftLimit: req.MaxPreallocatedDraftLimit,
		AvailableVRAMBytes:        req.AvailableVRAMBytes,
		ModelWeightsBytes:         req.ModelWeightsBytes,
		ActivationHeadroomBytes:   req.ActivationHeadroomBytes,

		DeclaredLatencySLAMS: req.DeclaredLatencySLAMS,
	}
}

func (s *Server) handleControlApply(w http.ResponseWriter, r *http.Request) {
	mgr := s.ControlManager()
	if mgr == nil {
		writeErr(w, http.StatusInternalServerError, "control manager not initialized")
		return
	}
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use POST")
		return
	}

	dryRunQuery := r.URL.Query().Get("dry_run")
	dryRun := dryRunQuery == "true" || dryRunQuery == "1"

	var req ControlApplyRequest
	if r.Body != nil {
		dec := json.NewDecoder(r.Body)
		if err := dec.Decode(&req); err != nil && err != io.EOF {
			writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
			return
		}
	}
	if req.DryRun != nil && *req.DryRun {
		dryRun = true
	}

	if req.MaxTotalTokens != nil {
		if *req.MaxTotalTokens < 0 {
			writeErr(w, http.StatusBadRequest, "max_total_tokens must be >= 0")
			return
		}
		if err := s.CheckMaxTotalTokens(*req.MaxTotalTokens); err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
	}

	res, err := mgr.Apply(req.toControlPatch(), dryRun)
	if err != nil {
		var unwiredErr *control.UnwiredFieldError
		if errors.As(err, &unwiredErr) {
			writeJSON(w, http.StatusUnprocessableEntity, map[string]any{
				"error":  unwiredErr.Error(),
				"token":  control.ErrUnwiredControlField,
				"fields": unwiredErr.Fields,
			})
			return
		}
		if ve, ok := err.(control.ValidationErrors); ok {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error":   "validation failed",
				"details": ve,
			})
			return
		}
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}

	if !dryRun && req.MaxTotalTokens != nil {
		s.SetMaxTotalTokens(*req.MaxTotalTokens)
		s.controlConfigMu.Lock()
		cur := s.VersionedConfig()
		cur.Config.MaxTotalTokens = *req.MaxTotalTokens
		if res.ConfigEpoch > cur.Epoch {
			cur.Epoch = res.ConfigEpoch
		}
		s.versionedConfig.Store(&cur)
		s.controlConfigMu.Unlock()
	}

	w.Header().Set("X-Trantor-Config-Epoch", strconv.FormatUint(res.ConfigEpoch, 10))
	if dryRun {
		w.Header().Set("X-Trantor-Witness", "verified-dry-run")
	} else {
		w.Header().Set("X-Trantor-Witness", "verified-atomic-swap")
	}
	writeJSON(w, http.StatusOK, res)
}

// handleControlEvents handles GET /v1/control/events and GET /v1/trantor/control/events.
func (s *Server) handleControlEvents(w http.ResponseWriter, r *http.Request) {
	mgr := s.ControlManager()
	if mgr == nil {
		writeErr(w, http.StatusInternalServerError, "control manager not initialized")
		return
	}
	if r.Method != http.MethodGet {
		writeErr(w, http.StatusMethodNotAllowed, "use GET")
		return
	}
	stream := mgr.EventStream()
	if stream == nil {
		writeJSON(w, http.StatusOK, map[string]any{"events": []control.AuditEvent{}})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"events": stream.Snapshot(),
	})
}

// handleControlTelemetry handles POST /v1/control/telemetry and POST /v1/trantor/control/telemetry.
func (s *Server) handleControlTelemetry(w http.ResponseWriter, r *http.Request) {
	mgr := s.ControlManager()
	if mgr == nil {
		writeErr(w, http.StatusInternalServerError, "control manager not initialized")
		return
	}
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use POST")
		return
	}
	var sample control.TelemetrySample
	if err := json.NewDecoder(r.Body).Decode(&sample); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	triggered, triggerName, detail := mgr.IngestTelemetry(sample)
	active := mgr.Active()
	w.Header().Set("X-Trantor-Config-Epoch", strconv.FormatUint(active.Epoch, 10))
	writeJSON(w, http.StatusOK, map[string]any{
		"triggered":    triggered,
		"trigger":      triggerName,
		"detail":       detail,
		"config_epoch": active.Epoch,
		"config":       active.Config,
	})
}

type ControlKeysetRequest struct {
	Action    string            `json:"action"`
	Key       string            `json:"key,omitempty"`
	OldKey    string            `json:"old_key,omitempty"`
	NewKey    string            `json:"new_key,omitempty"`
	Principal string            `json:"principal,omitempty"`
	Keys      map[string]string `json:"keys,omitempty"`
}

type ControlKeysetResponse struct {
	Status      string `json:"status,omitempty"`
	Action      string `json:"action,omitempty"`
	KeysetEpoch uint64 `json:"keyset_epoch"`
	KeyCount    int    `json:"key_count"`
	Revoked     bool   `json:"revoked,omitempty"`
	Removed     int    `json:"removed,omitempty"`
}

func (s *Server) handleControlKeyset(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		epoch := s.KeysetEpoch()
		w.Header().Set("X-Trantor-Keyset-Epoch", strconv.FormatUint(epoch, 10))
		writeJSON(w, http.StatusOK, ControlKeysetResponse{
			KeysetEpoch: epoch,
			KeyCount:    s.KeysetCount(),
		})
	case http.MethodPost, http.MethodPatch:
		var req ControlKeysetRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
			return
		}
		action := strings.ToLower(strings.TrimSpace(req.Action))
		var (
			epoch   uint64
			revoked bool
			removed int
			err     error
		)
		switch action {
		case "add":
			epoch, err = s.AddAPIKey(req.Key, req.Principal)
		case "rotate":
			epoch, err = s.RotateAPIKey(req.OldKey, req.NewKey, req.Principal)
		case "revoke":
			if strings.TrimSpace(req.Key) == "" {
				writeErr(w, http.StatusBadRequest, "key must be non-empty")
				return
			}
			revoked, epoch = s.RevokeAPIKey(req.Key)
		case "revoke_principal":
			if strings.TrimSpace(req.Principal) == "" {
				writeErr(w, http.StatusBadRequest, "principal must be non-empty")
				return
			}
			removed, epoch = s.RevokePrincipalKeys(req.Principal)
			revoked = removed > 0
		case "swap":
			epoch, err = s.SwapKeyset(req.Keys)
		default:
			writeErr(w, http.StatusBadRequest, "unsupported action: use add, rotate, revoke, revoke_principal, or swap")
			return
		}
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		w.Header().Set("X-Trantor-Keyset-Epoch", strconv.FormatUint(epoch, 10))
		w.Header().Set("X-Trantor-Witness", "verified-atomic-swap")
		writeJSON(w, http.StatusOK, ControlKeysetResponse{
			Status:      "applied",
			Action:      action,
			KeysetEpoch: epoch,
			KeyCount:    s.KeysetCount(),
			Revoked:     revoked,
			Removed:     removed,
		})
	default:
		writeErr(w, http.StatusMethodNotAllowed, "use GET, POST, or PATCH")
	}
}

func (s *Server) handleControlCapabilities(w http.ResponseWriter, r *http.Request) {
	mgr := s.ControlManager()
	if mgr == nil {
		writeErr(w, http.StatusInternalServerError, "control manager not initialized")
		return
	}
	if r.Method != http.MethodGet {
		writeErr(w, http.StatusMethodNotAllowed, "use GET")
		return
	}
	writeJSON(w, http.StatusOK, mgr.EffectiveCapabilities())
}

func (s *Server) GrammarRegistry() *toolgrammar.LiveRegistry {
	if s == nil {
		return nil
	}
	s.grammarRegistryOnce.Do(func() {
		if s.grammarRegistry == nil {
			s.grammarRegistry = toolgrammar.NewLiveRegistry()
		}
	})
	return s.grammarRegistry
}

type ControlGrammarStatus struct {
	Epoch     uint64              `json:"epoch"`
	Version   string              `json:"version,omitempty"`
	Dialect   toolgrammar.Dialect `json:"dialect,omitempty"`
	Digest    string              `json:"digest"`
	ToolCount int                 `json:"tool_count"`
	Tools     []string            `json:"tools"`
	HasLKG    bool                `json:"has_lkg"`
	Actor     string              `json:"actor,omitempty"`
	Reason    string              `json:"reason,omitempty"`
	AppliedAt time.Time           `json:"applied_at,omitempty"`
}

type ControlGrammarRollbackRequest struct {
	Actor  string `json:"actor,omitempty"`
	Reason string `json:"reason,omitempty"`
}

func (s *Server) handleControlGrammar(w http.ResponseWriter, r *http.Request) {
	reg := s.GrammarRegistry()
	if reg == nil {
		writeErr(w, http.StatusInternalServerError, "grammar registry not initialized")
		return
	}
	switch r.Method {
	case http.MethodGet:
		snap := reg.Active()
		tools := snap.Tools()
		if tools == nil {
			tools = []string{}
		}
		w.Header().Set("X-Trantor-Grammar-Epoch", strconv.FormatUint(snap.Epoch, 10))
		writeJSON(w, http.StatusOK, ControlGrammarStatus{
			Epoch:     snap.Epoch,
			Version:   snap.Version,
			Dialect:   snap.Dialect,
			Digest:    snap.Digest,
			ToolCount: snap.Len(),
			Tools:     tools,
			HasLKG:    reg.LKG() != nil,
			Actor:     snap.Actor,
			Reason:    snap.Reason,
			AppliedAt: snap.AppliedAt,
		})
	case http.MethodPost:
		var bundle toolgrammar.GrammarBundle
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody)).Decode(&bundle); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
			return
		}
		dryRunQuery := r.URL.Query().Get("dry_run")
		dryRun := dryRunQuery == "true" || dryRunQuery == "1"
		if dryRun {
			res, err := reg.DryRun(bundle)
			if err != nil {
				writeErr(w, http.StatusBadRequest, err.Error())
				return
			}
			w.Header().Set("X-Trantor-Grammar-Epoch", strconv.FormatUint(res.CurrentEpoch, 10))
			w.Header().Set("X-Trantor-Witness", "verified-dry-run")
			writeJSON(w, http.StatusOK, res)
			return
		}
		receipt, err := reg.Apply(bundle)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		w.Header().Set("X-Trantor-Grammar-Epoch", strconv.FormatUint(receipt.Epoch, 10))
		w.Header().Set("X-Trantor-Witness", "verified-atomic-swap")
		writeJSON(w, http.StatusOK, receipt)
	default:
		writeErr(w, http.StatusMethodNotAllowed, "use GET or POST")
	}
}

func (s *Server) handleControlGrammarRollback(w http.ResponseWriter, r *http.Request) {
	reg := s.GrammarRegistry()
	if reg == nil {
		writeErr(w, http.StatusInternalServerError, "grammar registry not initialized")
		return
	}
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use POST")
		return
	}
	var req ControlGrammarRollbackRequest
	if r.Body != nil {
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody)).Decode(&req); err != nil && err != io.EOF {
			writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
			return
		}
	}
	receipt, err := reg.Rollback(req.Actor, req.Reason)
	if err != nil {
		if errors.Is(err, toolgrammar.ErrNoLKG) {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("X-Trantor-Grammar-Epoch", strconv.FormatUint(receipt.Epoch, 10))
	w.Header().Set("X-Trantor-Witness", "verified-atomic-swap")
	writeJSON(w, http.StatusOK, receipt)
}

func (s *Server) SetCheckpointEpoch(epoch ctxmmu.CheckpointEpoch) {
	if s == nil {
		return
	}
	s.checkpointEpochMu.Lock()
	s.checkpointEpoch = epoch
	s.checkpointEpochMu.Unlock()
}

func (s *Server) CheckpointEpoch() ctxmmu.CheckpointEpoch {
	if s == nil {
		return ctxmmu.CheckpointEpoch{}
	}
	s.checkpointEpochMu.RLock()
	epoch := s.checkpointEpoch
	s.checkpointEpochMu.RUnlock()
	return epoch
}

type ControlCheckpointImportRequest struct {
	Checkpoint         json.RawMessage         `json:"checkpoint"`
	ExpectedEpoch      *ctxmmu.CheckpointEpoch `json:"expected_epoch,omitempty"`
	AllowTokenFallback bool                    `json:"allow_token_fallback,omitempty"`
}

type ControlCheckpointTokenFallback struct {
	Mode      ctxmmu.PortableRestoreMode `json:"mode"`
	SessionID string                     `json:"session_id"`
	TokenIDs  []int32                    `json:"token_ids"`
	Reason    string                     `json:"reason"`
}

func (s *Server) handleControlCheckpointExport(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use POST")
		return
	}
	var cp ctxmmu.PortableCheckpoint
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody)).Decode(&cp); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	raw, err := ctxmmu.ExportPortable(cp)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(raw)
}

func (s *Server) handleControlCheckpointImport(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use POST")
		return
	}
	var req ControlCheckpointImportRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody)).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	if len(req.Checkpoint) == 0 {
		writeErr(w, http.StatusBadRequest, "checkpoint payload is required")
		return
	}
	expected := s.CheckpointEpoch()
	if req.ExpectedEpoch != nil {
		expected = *req.ExpectedEpoch
	}
	now := time.Now().UTC()
	cp, err := ctxmmu.ImportPortable(req.Checkpoint, expected, now)
	if err != nil {
		var mismatch *ctxmmu.EpochMismatchError
		if errors.As(err, &mismatch) {
			resp := map[string]any{
				"error":      mismatch.Error(),
				"token":      "CHECKPOINT_EPOCH_MISMATCH",
				"mismatches": mismatch.Mismatches,
			}
			allowFallback := req.AllowTokenFallback ||
				r.URL.Query().Get("allow_token_fallback") == "true" ||
				r.URL.Query().Get("fallback") == "tokens"
			if allowFallback {
				fb, fbErr := ctxmmu.ImportPortableWithFallback(req.Checkpoint, expected, now)
				if fbErr == nil && fb != nil {
					resp["fallback"] = ControlCheckpointTokenFallback{
						Mode:      fb.Mode,
						SessionID: fb.SessionID,
						TokenIDs:  fb.TokenIDs,
						Reason:    fb.FallbackReason,
					}
				} else if fbErr != nil {
					resp["fallback_error"] = fbErr.Error()
				}
			}
			writeJSON(w, http.StatusConflict, resp)
			return
		}
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	mode := ctxmmu.PortableRestoreKV
	if len(cp.KVBytes) == 0 {
		mode = ctxmmu.PortableRestoreReprefill
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":     "imported",
		"mode":       mode,
		"checkpoint": cp,
	})
}
