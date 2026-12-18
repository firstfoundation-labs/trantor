package model

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	qwen4LivePolicyHistoryCap = 16

	qwen4PolicyLRUReserveMinMiB = 768
	qwen4PolicyLRUReserveMaxMiB = 8192
	qwen4PolicyDefaultReserveMB = 4608
	qwen4PolicyLRUPromoteMax    = 512
	qwen4PolicyPrefillCapMin    = 128
	qwen4PolicyPrefillCapMax    = qwen4GPUPrefillMaxPanelCap
	qwen4PolicySpecDraftKMax    = 16
	qwen4PolicyDefaultPromote   = 64
	qwen4PolicyDefaultMinAccept = 0.65
	qwen4PolicyDefaultMoEKernel = "auto"
)

type Qwen4LivePolicy struct {
	LRUReserveMiB           int     `json:"lru_reserve_mib"`
	LRUPromoteBudget        int     `json:"lru_promote_budget"`
	PrefillPanelCap         int     `json:"prefill_panel_cap"`
	PrefillLRUAware         *bool   `json:"prefill_lru_aware,omitempty"`
	BatchGPULRUMoE          *bool   `json:"batch_gpu_lru_moe,omitempty"`
	BatchMoEStagingOverlap  *bool   `json:"batch_moe_staging_overlap,omitempty"`
	PrefillArenaReclaimIdle *bool   `json:"prefill_arena_reclaim_idle,omitempty"`
	DecodeMoEKernel         string  `json:"decode_moe_kernel"`
	PrefixCacheEnabled      *bool   `json:"prefix_cache_enabled,omitempty"`
	SpecDecodeMode          string  `json:"spec_decode_mode"`
	SpecDraftK              int     `json:"spec_draft_k"`
	SpecMinAcceptRate       float64 `json:"spec_min_accept_rate"`
	QSAKVDtype              string  `json:"qsa_kv_dtype,omitempty"`
}

type Qwen4LivePolicySnapshot struct {
	Policy     Qwen4LivePolicy `json:"policy"`
	Generation int             `json:"generation"`
	Digest     string          `json:"digest"`
	AppliedAt  string          `json:"applied_at,omitempty"`
	DryRun     bool            `json:"dry_run,omitempty"`
	RolledBack bool            `json:"rolled_back,omitempty"`
	HistoryLen int             `json:"history_len"`
}

type qwen4LivePolicyHistoryEntry struct {
	generation int
	policy     Qwen4LivePolicy
	digest     string
	appliedAt  string
}

type qwen4LivePolicyStore struct {
	current    atomic.Pointer[Qwen4LivePolicy]
	policyGen  atomic.Uint64
	mu         sync.Mutex
	generation int
	digest     string
	appliedAt  string
	history    []qwen4LivePolicyHistoryEntry
}

var globalQwen4LivePolicy = newQwen4LivePolicyStore()

func newQwen4LivePolicyStore() *qwen4LivePolicyStore {
	s := &qwen4LivePolicyStore{}
	s.resetLocked()
	return s
}

func (s *qwen4LivePolicyStore) resetLocked() {
	def := DefaultQwen4LivePolicy()
	cloned := def.Clone()
	digest := computeQwen4LivePolicyDigest(cloned)
	s.current.Store(&cloned)
	s.generation = 0
	s.digest = digest
	s.appliedAt = ""
	s.history = []qwen4LivePolicyHistoryEntry{
		{
			generation: 0,
			policy:     cloned,
			digest:     digest,
		},
	}
}

func DefaultQwen4LivePolicy() Qwen4LivePolicy {
	batchGPULRU := true
	prefillLRU := true
	stagingOverlap := true
	return Qwen4LivePolicy{
		LRUReserveMiB:          0,
		LRUPromoteBudget:       qwen4PolicyDefaultPromote,
		PrefillPanelCap:        0,
		PrefillLRUAware:        &prefillLRU,
		BatchGPULRUMoE:         &batchGPULRU,
		BatchMoEStagingOverlap: &stagingOverlap,
		DecodeMoEKernel:        qwen4PolicyDefaultMoEKernel,
		SpecDecodeMode:         "",
		SpecDraftK:             0,
		SpecMinAcceptRate:      qwen4PolicyDefaultMinAccept,
	}
}

func cloneBoolPtr(p *bool) *bool {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func (p Qwen4LivePolicy) Clone() Qwen4LivePolicy {
	out := p
	out.PrefillLRUAware = cloneBoolPtr(p.PrefillLRUAware)
	out.BatchGPULRUMoE = cloneBoolPtr(p.BatchGPULRUMoE)
	out.BatchMoEStagingOverlap = cloneBoolPtr(p.BatchMoEStagingOverlap)
	out.PrefillArenaReclaimIdle = cloneBoolPtr(p.PrefillArenaReclaimIdle)
	out.PrefixCacheEnabled = cloneBoolPtr(p.PrefixCacheEnabled)
	return out
}

func (p Qwen4LivePolicy) NormalizeAndValidate() (Qwen4LivePolicy, error) {
	out := p.Clone()

	if out.LRUReserveMiB != 0 && (out.LRUReserveMiB < qwen4PolicyLRUReserveMinMiB || out.LRUReserveMiB > qwen4PolicyLRUReserveMaxMiB) {
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: lru_reserve_mib=%d out of bounds (0 or [%d, %d])", out.LRUReserveMiB, qwen4PolicyLRUReserveMinMiB, qwen4PolicyLRUReserveMaxMiB)
	}
	if out.LRUPromoteBudget < 0 || out.LRUPromoteBudget > qwen4PolicyLRUPromoteMax {
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: lru_promote_budget=%d out of bounds [0, %d]", out.LRUPromoteBudget, qwen4PolicyLRUPromoteMax)
	}
	if out.PrefillPanelCap != 0 && (out.PrefillPanelCap < qwen4PolicyPrefillCapMin || out.PrefillPanelCap > qwen4PolicyPrefillCapMax) {
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: prefill_panel_cap=%d out of bounds (0 or [%d, %d])", out.PrefillPanelCap, qwen4PolicyPrefillCapMin, qwen4PolicyPrefillCapMax)
	}

	out.DecodeMoEKernel = strings.ToLower(strings.TrimSpace(out.DecodeMoEKernel))
	if out.DecodeMoEKernel == "" {
		out.DecodeMoEKernel = qwen4PolicyDefaultMoEKernel
	}
	switch out.DecodeMoEKernel {
	case "auto", "128b", "scalar":
	default:
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: decode_moe_kernel=%q invalid (allowed: auto, 128b, scalar)", out.DecodeMoEKernel)
	}

	out.SpecDecodeMode = strings.ToLower(strings.TrimSpace(out.SpecDecodeMode))
	switch out.SpecDecodeMode {
	case "", "off", "lookup", "adaptive_lookup", "mtp", "hybrid":
	default:
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: spec_decode_mode=%q invalid (allowed: \"\", off, lookup, adaptive_lookup, mtp, hybrid)", out.SpecDecodeMode)
	}

	if out.SpecDraftK < 0 || out.SpecDraftK > qwen4PolicySpecDraftKMax {
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: spec_draft_k=%d out of bounds [0, %d]", out.SpecDraftK, qwen4PolicySpecDraftKMax)
	}

	if math.IsNaN(out.SpecMinAcceptRate) || math.IsInf(out.SpecMinAcceptRate, 0) || out.SpecMinAcceptRate < 0 || out.SpecMinAcceptRate > 1 {
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: spec_min_accept_rate=%v out of bounds [0, 1]", out.SpecMinAcceptRate)
	}

	out.QSAKVDtype = strings.ToLower(strings.TrimSpace(out.QSAKVDtype))
	switch out.QSAKVDtype {
	case "", "auto", "fp32", "fp16", "bf16":
	default:
		return Qwen4LivePolicy{}, fmt.Errorf("qwen4 live policy: qsa_kv_dtype=%q invalid (allowed: \"\", auto, fp32, fp16, bf16)", out.QSAKVDtype)
	}

	return out, nil
}

type Qwen4ExpertLRUStats struct {
	ExpertLRUHits     int64   `json:"expert_lru_hits"`
	ExpertLRUMisses   int64   `json:"expert_lru_misses"`
	ExpertLRUHitRate  float64 `json:"expert_lru_hit_rate"`
	ExpertLRUSlots    int     `json:"expert_lru_slots"`
	ExpertLRUMaxSlots int     `json:"expert_lru_max_slots"`
	PinnedLayers      int     `json:"pinned_layers"`
	MappedLayers      int     `json:"mapped_layers"`
	ReserveMiB        int     `json:"lru_reserve_mib"`
	Promotions        int64   `json:"expert_lru_promotions"`
}

type qwen4ExpertLRUTelemetry struct {
	slots        atomic.Int64
	maxSlots     atomic.Int64
	pinnedLayers atomic.Int64
	mappedLayers atomic.Int64
	reserveMiB   atomic.Int64
	hits         atomic.Int64
	misses       atomic.Int64
	promotions   atomic.Int64
}

var globalQwen4ExpertLRU qwen4ExpertLRUTelemetry

func recordQwen4ExpertLRUInit(slots, maxSlots, pinnedLayers, mappedLayers, reserveMiB int) {
	globalQwen4ExpertLRU.slots.Store(int64(slots))
	globalQwen4ExpertLRU.maxSlots.Store(int64(maxSlots))
	globalQwen4ExpertLRU.pinnedLayers.Store(int64(pinnedLayers))
	globalQwen4ExpertLRU.mappedLayers.Store(int64(mappedLayers))
	globalQwen4ExpertLRU.reserveMiB.Store(int64(reserveMiB))
}

func recordQwen4ExpertLRUStep(lookups, promoted int) {
	if promoted > 0 {
		globalQwen4ExpertLRU.promotions.Add(int64(promoted))
		globalQwen4ExpertLRU.misses.Add(int64(promoted))
	}
	if lookups > 0 {
		hits := lookups - promoted
		if hits < 0 {
			hits = 0
		}
		globalQwen4ExpertLRU.hits.Add(int64(hits))
	}
}

func ResetQwen4ExpertLRUStats() {
	globalQwen4ExpertLRU.slots.Store(0)
	globalQwen4ExpertLRU.maxSlots.Store(0)
	globalQwen4ExpertLRU.pinnedLayers.Store(0)
	globalQwen4ExpertLRU.mappedLayers.Store(0)
	globalQwen4ExpertLRU.reserveMiB.Store(0)
	globalQwen4ExpertLRU.hits.Store(0)
	globalQwen4ExpertLRU.misses.Store(0)
	globalQwen4ExpertLRU.promotions.Store(0)
}

func LiveQwen4ExpertLRUStats() Qwen4ExpertLRUStats {
	hits := globalQwen4ExpertLRU.hits.Load()
	misses := globalQwen4ExpertLRU.misses.Load()
	var hitRate float64
	if total := hits + misses; total > 0 {
		hitRate = float64(hits) / float64(total)
	}
	return Qwen4ExpertLRUStats{
		ExpertLRUHits:     hits,
		ExpertLRUMisses:   misses,
		ExpertLRUHitRate:  hitRate,
		ExpertLRUSlots:    int(globalQwen4ExpertLRU.slots.Load()),
		ExpertLRUMaxSlots: int(globalQwen4ExpertLRU.maxSlots.Load()),
		PinnedLayers:      int(globalQwen4ExpertLRU.pinnedLayers.Load()),
		MappedLayers:      int(globalQwen4ExpertLRU.mappedLayers.Load()),
		ReserveMiB:        int(globalQwen4ExpertLRU.reserveMiB.Load()),
		Promotions:        globalQwen4ExpertLRU.promotions.Load(),
	}
}

func resolveQwen4GPULRUReserveMiB(prefillFast bool, lp Qwen4LivePolicy) int {
	reserveMB := 2048
	if prefillFast {
		reserveMB = qwen4PolicyDefaultReserveMB
	}
	if v := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_LRU_RESERVE_MB")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 256 {
			reserveMB = n
		}
	}
	if lp.LRUReserveMiB >= 256 {
		reserveMB = lp.LRUReserveMiB
	}
	return reserveMB
}

func resolveQwen4BatchGPULRU(hasLRUBatch bool, lp Qwen4LivePolicy) bool {
	if !hasLRUBatch {
		return false
	}
	if lp.BatchGPULRUMoE != nil {
		return *lp.BatchGPULRUMoE
	}
	return true
}

func resolveQwen4QSAKVDtype(be compute.Backend, lp Qwen4LivePolicy) string {
	switch strings.ToLower(strings.TrimSpace(lp.QSAKVDtype)) {
	case "fp32", "fp16", "bf16":
		return strings.ToLower(strings.TrimSpace(lp.QSAKVDtype))
	}
	if env := strings.ToLower(strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_QSA_KV_DTYPE"))); env != "" && env != "auto" {
		switch env {
		case "fp32", "fp16", "bf16":
			return env
		}
	}
	if be != nil && strings.EqualFold(be.Name(), "cuda") {
		if total, _, ok := compute.DeviceMemoryInfo(be); ok && total > 0 && total < qwen4AllVRAMThresholdBytes {
			return "fp16"
		}
	}
	return "fp32"
}

func ResolveQwen4EffectiveKVPrecision(be compute.Backend) compute.KVPrecision {
	switch resolveQwen4QSAKVDtype(be, LiveQwen4Policy()) {
	case "fp16":
		return compute.KVPrecisionF16
	case "bf16":
		return compute.KVPrecisionBF16
	default:
		return compute.KVPrecisionF32
	}
}

func Qwen4EffectiveKVBytesPerToken(cfg Config, be compute.Backend) int64 {
	if !cfg.IsQwen4Family() || cfg.NumKVHeads <= 0 || cfg.HeadDim <= 0 {
		return 0
	}
	fullLayers := 0
	if cfg.IsQwen35Hybrid() {
		for l := 0; l < cfg.NumLayers; l++ {
			if !cfg.isLinearAttnLayer(l) {
				fullLayers++
			}
		}
	} else {
		fullLayers = cfg.NumLayers
	}
	if fullLayers <= 0 {
		return 0
	}
	elemBytes := int64(4)
	if prec := ResolveQwen4EffectiveKVPrecision(be); prec == compute.KVPrecisionF16 || prec == compute.KVPrecisionBF16 {
		elemBytes = 2
	}
	return int64(fullLayers) * 2 * int64(cfg.NumKVHeads) * int64(cfg.HeadDim) * elemBytes
}

func computeQwen4LivePolicyDigest(p Qwen4LivePolicy) string {
	b, _ := json.Marshal(p)
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func LiveQwen4Policy() Qwen4LivePolicy {
	if ptr := globalQwen4LivePolicy.current.Load(); ptr != nil {
		return *ptr
	}
	return DefaultQwen4LivePolicy()
}

func LiveQwen4PolicyGeneration() uint64 {
	return globalQwen4LivePolicy.policyGen.Load()
}

func LiveQwen4PolicySnapshot() Qwen4LivePolicySnapshot {
	s := globalQwen4LivePolicy
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := DefaultQwen4LivePolicy()
	if ptr := s.current.Load(); ptr != nil {
		cur = ptr.Clone()
	}
	return Qwen4LivePolicySnapshot{
		Policy:     cur,
		Generation: s.generation,
		Digest:     s.digest,
		AppliedAt:  s.appliedAt,
		HistoryLen: len(s.history),
	}
}

func ApplyQwen4LivePolicy(p Qwen4LivePolicy, dryRun bool) (Qwen4LivePolicySnapshot, error) {
	norm, err := p.NormalizeAndValidate()
	if err != nil {
		return Qwen4LivePolicySnapshot{}, err
	}
	digest := computeQwen4LivePolicyDigest(norm)

	s := globalQwen4LivePolicy
	s.mu.Lock()
	defer s.mu.Unlock()

	if dryRun {
		return Qwen4LivePolicySnapshot{
			Policy:     norm.Clone(),
			Generation: s.generation,
			Digest:     digest,
			DryRun:     true,
			HistoryLen: len(s.history),
		}, nil
	}

	now := time.Now().UTC().Format(time.RFC3339)
	nextGen := s.generation + 1
	published := norm.Clone()
	s.current.Store(&published)
	s.policyGen.Add(1)
	s.generation = nextGen
	s.digest = digest
	s.appliedAt = now
	s.appendHistoryLocked(qwen4LivePolicyHistoryEntry{
		generation: nextGen,
		policy:     published,
		digest:     digest,
		appliedAt:  now,
	})

	return Qwen4LivePolicySnapshot{
		Policy:     published.Clone(),
		Generation: nextGen,
		Digest:     digest,
		AppliedAt:  now,
		HistoryLen: len(s.history),
	}, nil
}

func RollbackQwen4LivePolicy(targetGen int) (Qwen4LivePolicySnapshot, error) {
	s := globalQwen4LivePolicy
	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.history) < 2 && targetGen <= 0 {
		return Qwen4LivePolicySnapshot{}, fmt.Errorf("qwen4 live policy: no previous generation available for rollback")
	}

	var (
		target qwen4LivePolicyHistoryEntry
		found  bool
	)
	if targetGen <= 0 {
		target = s.history[len(s.history)-2]
		found = true
	} else {
		for i := len(s.history) - 1; i >= 0; i-- {
			if s.history[i].generation == targetGen {
				target = s.history[i]
				found = true
				break
			}
		}
	}
	if !found {
		return Qwen4LivePolicySnapshot{}, fmt.Errorf("qwen4 live policy: generation %d not found in LKG history ring", targetGen)
	}

	now := time.Now().UTC().Format(time.RFC3339)
	nextGen := s.generation + 1
	published := target.policy.Clone()
	s.current.Store(&published)
	s.policyGen.Add(1)
	s.generation = nextGen
	s.digest = target.digest
	s.appliedAt = now
	s.appendHistoryLocked(qwen4LivePolicyHistoryEntry{
		generation: nextGen,
		policy:     published,
		digest:     target.digest,
		appliedAt:  now,
	})

	return Qwen4LivePolicySnapshot{
		Policy:     published.Clone(),
		Generation: nextGen,
		Digest:     target.digest,
		AppliedAt:  now,
		RolledBack: true,
		HistoryLen: len(s.history),
	}, nil
}

func ResetQwen4LivePolicy() {
	s := globalQwen4LivePolicy
	s.mu.Lock()
	defer s.mu.Unlock()
	s.resetLocked()
}

func (s *qwen4LivePolicyStore) appendHistoryLocked(entry qwen4LivePolicyHistoryEntry) {
	if len(s.history) >= qwen4LivePolicyHistoryCap {
		copy(s.history, s.history[len(s.history)-qwen4LivePolicyHistoryCap+1:])
		s.history = s.history[:qwen4LivePolicyHistoryCap-1]
	}
	s.history = append(s.history, entry)
}
