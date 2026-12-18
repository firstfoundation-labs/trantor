package ctxmmu

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

const (
	PortableCheckpointVersion = 1
)

var (
	ErrPortableVersionMismatch = errors.New("ctxmmu: portable checkpoint version mismatch")
	ErrPortableDigestMismatch  = errors.New("ctxmmu: portable checkpoint integrity digest mismatch")
	ErrPortableEpochMismatch   = errors.New("ctxmmu: portable checkpoint epoch mismatch")
	ErrPortableIncompleteEpoch = errors.New("ctxmmu: portable checkpoint epoch fields incomplete")
	ErrPortableNoTokens        = errors.New("ctxmmu: portable checkpoint has no tokens for re-prefill")
	ErrPortableInvalidExpiry   = errors.New("ctxmmu: portable checkpoint expires_at precedes created_at")
)

type RoPEConfig struct {
	BaseFrequency  float64  `json:"base_frequency"`
	ScalingType    string   `json:"scaling_type,omitempty"`
	ScalingFactor  float64  `json:"scaling_factor"`
	MaxPositionEmb int      `json:"max_position_emb,omitempty"`
	MRoPE3D        [3]int64 `json:"mrope_3d,omitempty"`
}

func (r RoPEConfig) Equal(other RoPEConfig) bool {
	return r.BaseFrequency == other.BaseFrequency &&
		r.ScalingType == other.ScalingType &&
		r.ScalingFactor == other.ScalingFactor &&
		r.MaxPositionEmb == other.MaxPositionEmb &&
		r.MRoPE3D == other.MRoPE3D
}

func (r RoPEConfig) String() string {
	return fmt.Sprintf("base=%g,type=%s,scale=%g,max_pos=%d,mrope=%v",
		r.BaseFrequency, r.ScalingType, r.ScalingFactor, r.MaxPositionEmb, r.MRoPE3D)
}

func (r RoPEConfig) Validate() error {
	if math.IsNaN(r.BaseFrequency) || math.IsInf(r.BaseFrequency, 0) || r.BaseFrequency <= 0 {
		return fmt.Errorf("%w: rope_cfg.base_frequency must be positive finite", ErrPortableIncompleteEpoch)
	}
	if math.IsNaN(r.ScalingFactor) || math.IsInf(r.ScalingFactor, 0) || r.ScalingFactor < 0 {
		return fmt.Errorf("%w: rope_cfg.scaling_factor must be non-negative finite", ErrPortableIncompleteEpoch)
	}
	return nil
}

type CheckpointEpoch struct {
	ModelSHA     string     `json:"model_sha"`
	QuantFormat  string     `json:"quant"`
	TokenizerSHA string     `json:"tokenizer_sha"`
	RoPEConfig   RoPEConfig `json:"rope_cfg"`
}

func (e CheckpointEpoch) ValidateComplete() error {
	if strings.TrimSpace(e.ModelSHA) == "" {
		return fmt.Errorf("%w: model_sha is required", ErrPortableIncompleteEpoch)
	}
	if strings.TrimSpace(e.QuantFormat) == "" {
		return fmt.Errorf("%w: quant is required", ErrPortableIncompleteEpoch)
	}
	if strings.TrimSpace(e.TokenizerSHA) == "" {
		return fmt.Errorf("%w: tokenizer_sha is required", ErrPortableIncompleteEpoch)
	}
	return e.RoPEConfig.Validate()
}

type EpochFieldMismatch struct {
	Field    string `json:"field"`
	Expected string `json:"expected"`
	Actual   string `json:"actual"`
}

type EpochMismatchError struct {
	Mismatches []EpochFieldMismatch
}

func (e *EpochMismatchError) Error() string {
	parts := make([]string, len(e.Mismatches))
	for i, m := range e.Mismatches {
		parts[i] = fmt.Sprintf("%s(expected=%q, got=%q)", m.Field, m.Expected, m.Actual)
	}
	return fmt.Sprintf("%s: %s", ErrPortableEpochMismatch, strings.Join(parts, ", "))
}

func (e *EpochMismatchError) Unwrap() error {
	return ErrPortableEpochMismatch
}

func (e *EpochMismatchError) HasField(field string) bool {
	for _, m := range e.Mismatches {
		if m.Field == field {
			return true
		}
	}
	return false
}

func ValidateCheckpointEpoch(expected, actual CheckpointEpoch) error {
	if err := expected.ValidateComplete(); err != nil {
		return err
	}
	if err := actual.ValidateComplete(); err != nil {
		return err
	}
	var mismatches []EpochFieldMismatch
	if expected.ModelSHA != actual.ModelSHA {
		mismatches = append(mismatches, EpochFieldMismatch{
			Field:    "model_sha",
			Expected: expected.ModelSHA,
			Actual:   actual.ModelSHA,
		})
	}
	if expected.QuantFormat != actual.QuantFormat {
		mismatches = append(mismatches, EpochFieldMismatch{
			Field:    "quant",
			Expected: expected.QuantFormat,
			Actual:   actual.QuantFormat,
		})
	}
	if expected.TokenizerSHA != actual.TokenizerSHA {
		mismatches = append(mismatches, EpochFieldMismatch{
			Field:    "tokenizer_sha",
			Expected: expected.TokenizerSHA,
			Actual:   actual.TokenizerSHA,
		})
	}
	if !expected.RoPEConfig.Equal(actual.RoPEConfig) {
		mismatches = append(mismatches, EpochFieldMismatch{
			Field:    "rope_cfg",
			Expected: expected.RoPEConfig.String(),
			Actual:   actual.RoPEConfig.String(),
		})
	}
	if len(mismatches) > 0 {
		return &EpochMismatchError{Mismatches: mismatches}
	}
	return nil
}

type DeltaNetStateSummary struct {
	NumLayers       int    `json:"num_layers"`
	ValueHeads      int    `json:"value_heads"`
	KeyHeadDim      int    `json:"key_head_dim"`
	ValueHeadDim    int    `json:"value_head_dim"`
	ConvKernelDim   int    `json:"conv_kernel_dim"`
	TotalStateBytes int64  `json:"total_state_bytes"`
	StateDigest     string `json:"state_digest,omitempty"`
}

type PortableCheckpoint struct {
	Version      int                   `json:"version"`
	ModelSHA     string                `json:"model_sha"`
	QuantFormat  string                `json:"quant"`
	TokenizerSHA string                `json:"tokenizer_sha"`
	RoPEConfig   RoPEConfig            `json:"rope_cfg"`
	SessionID    string                `json:"session_id"`
	TokenIDs     []int32               `json:"token_ids"`
	KVBytes      []byte                `json:"kv_bytes,omitempty"`
	DeltaNet     *DeltaNetStateSummary `json:"deltanet_summary,omitempty"`
	CreatedAt    time.Time             `json:"created_at"`
	ExpiresAt    time.Time             `json:"expires_at,omitempty"`
	DigestSHA256 string                `json:"digest_sha256"`
}

func (c *PortableCheckpoint) Epoch() CheckpointEpoch {
	return CheckpointEpoch{
		ModelSHA:     c.ModelSHA,
		QuantFormat:  c.QuantFormat,
		TokenizerSHA: c.TokenizerSHA,
		RoPEConfig:   c.RoPEConfig,
	}
}

func (c *PortableCheckpoint) IsExpired(now time.Time) bool {
	if c.ExpiresAt.IsZero() {
		return false
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	return !now.Before(c.ExpiresAt)
}

func normalizePortableCheckpoint(cp PortableCheckpoint) (PortableCheckpoint, error) {
	if cp.Version == 0 {
		cp.Version = PortableCheckpointVersion
	}
	if cp.Version != PortableCheckpointVersion {
		return PortableCheckpoint{}, fmt.Errorf("%w: %d", ErrPortableVersionMismatch, cp.Version)
	}
	if strings.TrimSpace(cp.SessionID) == "" {
		return PortableCheckpoint{}, ErrEmptySessionID
	}
	if err := cp.Epoch().ValidateComplete(); err != nil {
		return PortableCheckpoint{}, err
	}
	if cp.CreatedAt.IsZero() {
		cp.CreatedAt = time.Now().UTC()
	} else {
		cp.CreatedAt = cp.CreatedAt.UTC()
	}
	if !cp.ExpiresAt.IsZero() {
		cp.ExpiresAt = cp.ExpiresAt.UTC()
		if cp.ExpiresAt.Before(cp.CreatedAt) {
			return PortableCheckpoint{}, ErrPortableInvalidExpiry
		}
	}
	if len(cp.TokenIDs) > 0 {
		tokens := make([]int32, len(cp.TokenIDs))
		copy(tokens, cp.TokenIDs)
		cp.TokenIDs = tokens
	} else {
		cp.TokenIDs = nil
	}
	if len(cp.KVBytes) > 0 {
		kv := make([]byte, len(cp.KVBytes))
		copy(kv, cp.KVBytes)
		cp.KVBytes = kv
	} else {
		cp.KVBytes = nil
	}
	if cp.DeltaNet != nil {
		dn := *cp.DeltaNet
		cp.DeltaNet = &dn
	}
	cp.DigestSHA256 = ""
	return cp, nil
}

func computePortableDigest(cp PortableCheckpoint) (string, error) {
	cp.DigestSHA256 = ""
	if !cp.CreatedAt.IsZero() {
		cp.CreatedAt = cp.CreatedAt.UTC()
	}
	if !cp.ExpiresAt.IsZero() {
		cp.ExpiresAt = cp.ExpiresAt.UTC()
	}
	if len(cp.TokenIDs) == 0 {
		cp.TokenIDs = nil
	}
	if len(cp.KVBytes) == 0 {
		cp.KVBytes = nil
	}
	payload, err := json.Marshal(cp)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(payload)
	return hex.EncodeToString(sum[:]), nil
}

func ExportPortable(cp PortableCheckpoint) ([]byte, error) {
	norm, err := normalizePortableCheckpoint(cp)
	if err != nil {
		return nil, err
	}
	digest, err := computePortableDigest(norm)
	if err != nil {
		return nil, err
	}
	norm.DigestSHA256 = digest
	return json.Marshal(norm)
}

func ExportPortableFromDescriptor(desc *SessionDescriptor, epoch CheckpointEpoch, kvBytes []byte) ([]byte, error) {
	if desc == nil {
		return nil, ErrNilDescriptor
	}
	desc.mu.RLock()
	cp := PortableCheckpoint{
		Version:      PortableCheckpointVersion,
		ModelSHA:     epoch.ModelSHA,
		QuantFormat:  epoch.QuantFormat,
		TokenizerSHA: epoch.TokenizerSHA,
		RoPEConfig:   epoch.RoPEConfig,
		SessionID:    desc.SessionID,
		TokenIDs:     append([]int32(nil), desc.TokenSequence...),
		KVBytes:      kvBytes,
		CreatedAt:    desc.CreatedAt,
		ExpiresAt:    desc.ExpiresAt,
	}
	if desc.DeltaNetState.TotalStateBytes > 0 || desc.DeltaNetState.NumLayers > 0 {
		cp.DeltaNet = &DeltaNetStateSummary{
			NumLayers:       desc.DeltaNetState.NumLayers,
			ValueHeads:      desc.DeltaNetState.ValueHeads,
			KeyHeadDim:      desc.DeltaNetState.KeyHeadDim,
			ValueHeadDim:    desc.DeltaNetState.ValueHeadDim,
			ConvKernelDim:   desc.DeltaNetState.ConvKernelDim,
			TotalStateBytes: desc.DeltaNetState.TotalStateBytes,
		}
	}
	desc.mu.RUnlock()
	return ExportPortable(cp)
}

func decodeAndVerifyPortable(data []byte, now time.Time) (*PortableCheckpoint, error) {
	var cp PortableCheckpoint
	if err := json.Unmarshal(data, &cp); err != nil {
		return nil, fmt.Errorf("ctxmmu: decode portable checkpoint: %w", err)
	}
	if cp.Version != PortableCheckpointVersion {
		return nil, fmt.Errorf("%w: %d", ErrPortableVersionMismatch, cp.Version)
	}
	if strings.TrimSpace(cp.SessionID) == "" {
		return nil, ErrEmptySessionID
	}
	if cp.DigestSHA256 == "" {
		return nil, fmt.Errorf("%w: missing digest", ErrPortableDigestMismatch)
	}
	expectedDigest, err := computePortableDigest(cp)
	if err != nil {
		return nil, err
	}
	if subtle.ConstantTimeCompare([]byte(strings.ToLower(cp.DigestSHA256)), []byte(expectedDigest)) != 1 {
		return nil, ErrPortableDigestMismatch
	}
	if !cp.ExpiresAt.IsZero() && cp.ExpiresAt.Before(cp.CreatedAt) {
		return nil, ErrPortableInvalidExpiry
	}
	if cp.IsExpired(now) {
		return nil, ErrCheckpointExpired
	}
	if err := cp.Epoch().ValidateComplete(); err != nil {
		return nil, err
	}
	return &cp, nil
}

func ImportPortable(data []byte, expected CheckpointEpoch, now time.Time) (*PortableCheckpoint, error) {
	cp, err := decodeAndVerifyPortable(data, now)
	if err != nil {
		return nil, err
	}
	if err := ValidateCheckpointEpoch(expected, cp.Epoch()); err != nil {
		return nil, err
	}
	return cp, nil
}

type PortableRestoreMode string

const (
	PortableRestoreKV        PortableRestoreMode = "kv"
	PortableRestoreReprefill PortableRestoreMode = "reprefill"
)

type PortableRestoreResult struct {
	Mode           PortableRestoreMode
	SessionID      string
	TokenIDs       []int32
	Checkpoint     *PortableCheckpoint
	FallbackReason string
	EpochMismatch  *EpochMismatchError
}

func ImportPortableWithFallback(data []byte, expected CheckpointEpoch, now time.Time) (*PortableRestoreResult, error) {
	cp, err := decodeAndVerifyPortable(data, now)
	if err != nil {
		return nil, err
	}
	if err := expected.ValidateComplete(); err != nil {
		return nil, err
	}
	tokens := make([]int32, len(cp.TokenIDs))
	copy(tokens, cp.TokenIDs)

	epochErr := ValidateCheckpointEpoch(expected, cp.Epoch())
	if epochErr != nil {
		var mismatch *EpochMismatchError
		if errors.As(epochErr, &mismatch) {
			if mismatch.HasField("tokenizer_sha") {
				return nil, mismatch
			}
			if len(tokens) == 0 {
				return nil, ErrPortableNoTokens
			}
			return &PortableRestoreResult{
				Mode:           PortableRestoreReprefill,
				SessionID:      cp.SessionID,
				TokenIDs:       tokens,
				FallbackReason: "epoch_mismatch",
				EpochMismatch:  mismatch,
			}, nil
		}
		return nil, epochErr
	}

	if len(cp.KVBytes) == 0 {
		if len(tokens) == 0 {
			return nil, ErrPortableNoTokens
		}
		return &PortableRestoreResult{
			Mode:           PortableRestoreReprefill,
			SessionID:      cp.SessionID,
			TokenIDs:       tokens,
			FallbackReason: "kv_absent",
		}, nil
	}

	return &PortableRestoreResult{
		Mode:       PortableRestoreKV,
		SessionID:  cp.SessionID,
		TokenIDs:   tokens,
		Checkpoint: cp,
	}, nil
}
