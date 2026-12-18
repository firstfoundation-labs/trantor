package enginekit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// StateContractSchemaVersion is the canonical schema version for StateContract.
const StateContractSchemaVersion = "v1"

// StateKind classifies a persistent inference state bank without model-name dispatch.
type StateKind string

const (
	StateKindKVHistory          StateKind = "kv_history"
	StateKindSlidingWindowKV    StateKind = "sliding_window_kv"
	StateKindRecurrentCarry     StateKind = "recurrent_carry"
	StateKindSummaryAccumulator StateKind = "summary_accumulator"
	StateKindConvRing           StateKind = "conv_ring"
	StateKindRawProjection      StateKind = "raw_projection"
	StateKindBlockHistory       StateKind = "block_history"
)

// RetentionKind describes the history length retained by a state bank.
type RetentionKind string

const (
	RetentionNewestOnly RetentionKind = "newest_only"
	RetentionWindow     RetentionKind = "window"
	RetentionFullPrefix RetentionKind = "full_prefix"
	RetentionFixedCarry RetentionKind = "fixed_carry"
)

// RetentionBound specifies how much sequence history a state bank retains.
type RetentionBound struct {
	Kind       RetentionKind `json:"kind"`
	WindowSize int           `json:"window_size,omitempty"`
}

// Validate checks that the retention bound is well-formed.
func (r RetentionBound) Validate() error {
	if !isValidRetentionKind(r.Kind) {
		return &Error{Code: CodeInvalid, Op: "state_contract.retention", Err: fmt.Errorf("invalid retention kind %q", r.Kind)}
	}
	if r.Kind == RetentionWindow {
		if r.WindowSize <= 0 {
			return &Error{Code: CodeInvalid, Op: "state_contract.retention", Err: errors.New("window retention requires window_size > 0")}
		}
		return nil
	}
	if r.WindowSize != 0 {
		return &Error{Code: CodeInvalid, Op: "state_contract.retention", Err: fmt.Errorf("retention kind %q must not set window_size (%d)", r.Kind, r.WindowSize)}
	}
	return nil
}

// EffectiveHistory returns the retained history length for a sequence of length seqLen.
func (r RetentionBound) EffectiveHistory(seqLen int) int {
	if seqLen <= 0 {
		return 0
	}
	switch r.Kind {
	case RetentionNewestOnly:
		return 1
	case RetentionWindow:
		if r.WindowSize <= 0 {
			return 0
		}
		if seqLen < r.WindowSize {
			return seqLen
		}
		return r.WindowSize
	case RetentionFullPrefix:
		return seqLen
	case RetentionFixedCarry:
		return 1
	default:
		return 0
	}
}

// MergeRetention computes the union of two retention bounds.
// FullPrefix > Window(max) > NewestOnly; FixedCarry merges only with FixedCarry.
func MergeRetention(a, b RetentionBound) (RetentionBound, error) {
	if err := a.Validate(); err != nil {
		return RetentionBound{}, err
	}
	if err := b.Validate(); err != nil {
		return RetentionBound{}, err
	}
	if a.Kind == RetentionFixedCarry || b.Kind == RetentionFixedCarry {
		if a.Kind == RetentionFixedCarry && b.Kind == RetentionFixedCarry {
			return RetentionBound{Kind: RetentionFixedCarry}, nil
		}
		return RetentionBound{}, &Error{
			Code: CodeConflict,
			Op:   "state_contract.merge_retention",
			Err:  fmt.Errorf("cannot merge fixed_carry retention with %q", nonFixedKind(a.Kind, b.Kind)),
		}
	}
	if a.Kind == RetentionFullPrefix || b.Kind == RetentionFullPrefix {
		return RetentionBound{Kind: RetentionFullPrefix}, nil
	}
	if a.Kind == RetentionWindow && b.Kind == RetentionWindow {
		w := a.WindowSize
		if b.WindowSize > w {
			w = b.WindowSize
		}
		return RetentionBound{Kind: RetentionWindow, WindowSize: w}, nil
	}
	if a.Kind == RetentionWindow {
		return a, nil
	}
	if b.Kind == RetentionWindow {
		return b, nil
	}
	return RetentionBound{Kind: RetentionNewestOnly}, nil
}

func nonFixedKind(a, b RetentionKind) RetentionKind {
	if a != RetentionFixedCarry {
		return a
	}
	return b
}

// CoordinateSystem identifies the logical indexing frame of a state bank.
type CoordinateSystem string

const (
	CoordAbsolutePosition CoordinateSystem = "absolute_position"
	CoordRelativeWindow   CoordinateSystem = "relative_window"
	CoordBlockLocal       CoordinateSystem = "block_local"
	CoordStepInvariant    CoordinateSystem = "step_invariant"
)

// RecoverabilityClass classifies which prefix lengths can be directly restored from a state bank.
type RecoverabilityClass string

const (
	RecoverAnyPrefix     RecoverabilityClass = "any_prefix"
	RecoverSnapshotOnly  RecoverabilityClass = "snapshot_only"
	RecoverBlockBoundary RecoverabilityClass = "block_boundary"
)

// RecoverabilitySpec defines the directly recoverable prefix set R_i(S_i) of a state bank.
type RecoverabilitySpec struct {
	Class             RecoverabilityClass `json:"class"`
	BlockSize         int                 `json:"block_size,omitempty"`
	SnapshotPositions []int               `json:"snapshot_positions,omitempty"`
}

// Validate checks that the recoverability specification is well-formed.
func (r RecoverabilitySpec) Validate() error {
	if !isValidRecoverabilityClass(r.Class) {
		return &Error{Code: CodeInvalid, Op: "state_contract.recoverability", Err: fmt.Errorf("invalid recoverability class %q", r.Class)}
	}
	if r.Class == RecoverBlockBoundary {
		if r.BlockSize <= 0 {
			return &Error{Code: CodeInvalid, Op: "state_contract.recoverability", Err: errors.New("block_boundary recoverability requires block_size > 0")}
		}
	} else if r.BlockSize != 0 {
		return &Error{Code: CodeInvalid, Op: "state_contract.recoverability", Err: fmt.Errorf("recoverability class %q must not set block_size (%d)", r.Class, r.BlockSize)}
	}
	for _, pos := range r.SnapshotPositions {
		if pos < 0 {
			return &Error{Code: CodeInvalid, Op: "state_contract.recoverability", Err: fmt.Errorf("negative snapshot position %d", pos)}
		}
	}
	return nil
}

// CanRecover reports whether prefix length pos is directly recoverable given currentLen.
func (r RecoverabilitySpec) CanRecover(pos, currentLen int) bool {
	if pos < 0 || currentLen < 0 || pos > currentLen {
		return false
	}
	switch r.Class {
	case RecoverAnyPrefix:
		return true
	case RecoverBlockBoundary:
		return r.BlockSize > 0 && pos%r.BlockSize == 0
	case RecoverSnapshotOnly:
		return slices.Contains(r.SnapshotPositions, pos)
	default:
		return false
	}
}

func (r RecoverabilitySpec) clone() RecoverabilitySpec {
	out := r
	out.SnapshotPositions = slices.Clone(r.SnapshotPositions)
	return out
}

func (r RecoverabilitySpec) canonical() RecoverabilitySpec {
	out := r.clone()
	if len(out.SnapshotPositions) == 0 {
		out.SnapshotPositions = nil
		return out
	}
	slices.Sort(out.SnapshotPositions)
	out.SnapshotPositions = slices.Compact(out.SnapshotPositions)
	return out
}

// StateEntry describes a single producer-keyed persistent state bank.
type StateEntry struct {
	ProducerID       string             `json:"producer_id"`
	Kind             StateKind          `json:"kind"`
	Retention        RetentionBound     `json:"retention"`
	CoordinateSystem CoordinateSystem   `json:"coordinate_system"`
	Recoverability   RecoverabilitySpec `json:"recoverability"`
	DType            string             `json:"dtype,omitempty"`
	Consumers        []string           `json:"consumers,omitempty"`
}

func (e StateEntry) clone() StateEntry {
	out := e
	out.Recoverability = e.Recoverability.clone()
	out.Consumers = slices.Clone(e.Consumers)
	return out
}

func (e StateEntry) canonical() StateEntry {
	out := e.clone()
	out.Recoverability = out.Recoverability.canonical()
	if len(out.Consumers) == 0 {
		out.Consumers = nil
	} else {
		slices.Sort(out.Consumers)
		out.Consumers = slices.Compact(out.Consumers)
	}
	return out
}

// ExecutionMode indicates whether incremental state execution is sound or must fail closed to replay.
type ExecutionMode string

const (
	ExecutionModeIncremental ExecutionMode = "incremental"
	ExecutionModeReplay      ExecutionMode = "replay"
)

// StateContract is the declarative IR capturing persistent state banks, retention bounds,
// coordinate systems, and joint prefix recoverability for an engine.
type StateContract struct {
	SchemaVersion  string            `json:"schema_version"`
	ContractID     string            `json:"contract_id"`
	ExecutionMode  ExecutionMode     `json:"execution_mode"`
	FallbackReason string            `json:"fallback_reason,omitempty"`
	States         []StateEntry      `json:"states,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
}

// Clone returns a deep copy of the StateContract.
func (c StateContract) Clone() StateContract {
	out := c
	if len(c.States) > 0 {
		out.States = make([]StateEntry, len(c.States))
		for i, st := range c.States {
			out.States[i] = st.clone()
		}
	} else {
		out.States = nil
	}
	out.Metadata = maps.Clone(c.Metadata)
	return out
}

// Canonical returns a normalized, deterministically ordered copy of the StateContract.
func (c StateContract) Canonical() StateContract {
	out := c.Clone()
	if out.SchemaVersion == "" {
		out.SchemaVersion = StateContractSchemaVersion
	}
	if out.ExecutionMode == "" {
		out.ExecutionMode = ExecutionModeIncremental
	}
	if len(out.States) == 0 {
		out.States = nil
	} else {
		for i := range out.States {
			out.States[i] = out.States[i].canonical()
		}
		slices.SortFunc(out.States, func(a, b StateEntry) int {
			if cmp := strings.Compare(a.ProducerID, b.ProducerID); cmp != 0 {
				return cmp
			}
			if cmp := strings.Compare(string(a.CoordinateSystem), string(b.CoordinateSystem)); cmp != 0 {
				return cmp
			}
			return strings.Compare(string(a.Kind), string(b.Kind))
		})
	}
	if len(out.Metadata) == 0 {
		out.Metadata = nil
	}
	return out
}

// Validate checks the structural and semantic validity of the StateContract.
func (c StateContract) Validate() error {
	if c.SchemaVersion != "" && c.SchemaVersion != StateContractSchemaVersion {
		return &Error{Code: CodeUnsupported, Op: "state_contract.schema", Err: fmt.Errorf("unsupported schema version %q", c.SchemaVersion)}
	}
	if strings.TrimSpace(c.ContractID) == "" {
		return &Error{Code: CodeInvalid, Op: "state_contract.id", Err: errors.New("contract_id is required")}
	}
	if c.ExecutionMode != "" && c.ExecutionMode != ExecutionModeIncremental && c.ExecutionMode != ExecutionModeReplay {
		return &Error{Code: CodeInvalid, Op: "state_contract.mode", Err: fmt.Errorf("invalid execution mode %q", c.ExecutionMode)}
	}
	type producerKey struct {
		producerID string
		coord      CoordinateSystem
	}
	seen := make(map[producerKey]bool, len(c.States))
	for _, st := range c.States {
		if err := validateStateEntry(st); err != nil {
			return err
		}
		key := producerKey{producerID: st.ProducerID, coord: st.CoordinateSystem}
		if seen[key] {
			return &Error{
				Code: CodeConflict,
				Op:   "state_contract.states",
				Err:  fmt.Errorf("duplicate state entry for producer %q in coordinate system %q", st.ProducerID, st.CoordinateSystem),
			}
		}
		seen[key] = true
	}
	return nil
}

// Digest computes the deterministic SHA-256 digest of the canonicalized StateContract.
func (c StateContract) Digest() (string, error) {
	if err := c.Validate(); err != nil {
		return "", err
	}
	canon := c.Canonical()
	raw, err := json.Marshal(canon)
	if err != nil {
		return "", &Error{Code: CodeInvalid, Op: "state_contract.digest", Err: err}
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// IsJointlyRecoverable reports whether pos is in the joint recoverability set R(S) = intersection_i R_i(S_i).
func (c StateContract) IsJointlyRecoverable(pos, currentLen int) bool {
	if pos < 0 || currentLen < 0 || pos > currentLen {
		return false
	}
	for _, st := range c.States {
		if !st.Recoverability.CanRecover(pos, currentLen) {
			return false
		}
	}
	return true
}

// JointRecoverablePositions returns all sorted prefix lengths in [0, currentLen] that belong to R(S).
func (c StateContract) JointRecoverablePositions(currentLen int) []int {
	if currentLen < 0 {
		return nil
	}
	for _, st := range c.States {
		if st.Recoverability.Class == RecoverSnapshotOnly {
			snaps := st.Recoverability.canonical().SnapshotPositions
			var out []int
			for _, p := range snaps {
				if p > currentLen {
					break
				}
				if c.IsJointlyRecoverable(p, currentLen) {
					out = append(out, p)
				}
			}
			return out
		}
	}
	step := 1
	for _, st := range c.States {
		if st.Recoverability.Class == RecoverBlockBoundary {
			if st.Recoverability.BlockSize <= 0 {
				return nil
			}
			step = lcmInt(step, st.Recoverability.BlockSize)
		}
	}
	out := make([]int, 0, currentLen/step+1)
	for p := 0; p <= currentLen; p += step {
		if c.IsJointlyRecoverable(p, currentLen) {
			out = append(out, p)
		}
	}
	return out
}

// LatestRecoverablePrefix returns the largest legal r in R(S) with r < targetLen and r <= currentLen.
func (c StateContract) LatestRecoverablePrefix(targetLen, currentLen int) (int, bool) {
	if targetLen <= 0 || currentLen < 0 {
		return 0, false
	}
	limit := targetLen - 1
	if currentLen < limit {
		limit = currentLen
	}
	if limit < 0 {
		return 0, false
	}
	for _, st := range c.States {
		if st.Recoverability.Class == RecoverSnapshotOnly {
			snaps := st.Recoverability.canonical().SnapshotPositions
			for i := len(snaps) - 1; i >= 0; i-- {
				p := snaps[i]
				if p > limit {
					continue
				}
				if c.IsJointlyRecoverable(p, currentLen) {
					return p, true
				}
			}
			return 0, false
		}
	}
	step := 1
	for _, st := range c.States {
		if st.Recoverability.Class == RecoverBlockBoundary {
			if st.Recoverability.BlockSize <= 0 {
				return 0, false
			}
			step = lcmInt(step, st.Recoverability.BlockSize)
		}
	}
	r := (limit / step) * step
	if c.IsJointlyRecoverable(r, currentLen) {
		return r, true
	}
	return 0, false
}

// MergeProducerState merges entry into the contract keyed by (ProducerID, CoordinateSystem).
// Retention bounds and consumers are unioned; recoverability is conservatively intersected.
func (c *StateContract) MergeProducerState(entry StateEntry) error {
	if c == nil {
		return &Error{Code: CodeInvalid, Op: "state_contract.merge", Err: errors.New("nil state contract")}
	}
	if err := validateStateEntry(entry); err != nil {
		return err
	}
	for i := range c.States {
		existing := c.States[i]
		if existing.ProducerID != entry.ProducerID || existing.CoordinateSystem != entry.CoordinateSystem {
			continue
		}
		if existing.DType != "" && entry.DType != "" && existing.DType != entry.DType {
			return &Error{
				Code: CodeConflict,
				Op:   "state_contract.merge",
				Err:  fmt.Errorf("producer %q dtype mismatch: %q vs %q", entry.ProducerID, existing.DType, entry.DType),
			}
		}
		mergedRetention, err := MergeRetention(existing.Retention, entry.Retention)
		if err != nil {
			return err
		}
		mergedKind, err := mergeStateKind(existing.Kind, entry.Kind, mergedRetention)
		if err != nil {
			return err
		}
		mergedRec := intersectRecoverability(existing.Recoverability, entry.Recoverability)
		merged := StateEntry{
			ProducerID:       existing.ProducerID,
			Kind:             mergedKind,
			Retention:        mergedRetention,
			CoordinateSystem: existing.CoordinateSystem,
			Recoverability:   mergedRec,
			DType:            existing.DType,
			Consumers:        append(slices.Clone(existing.Consumers), entry.Consumers...),
		}
		if merged.DType == "" {
			merged.DType = entry.DType
		}
		merged = merged.canonical()
		if err := validateStateEntry(merged); err != nil {
			return err
		}
		c.States[i] = merged
		return nil
	}
	c.States = append(c.States, entry.canonical())
	return nil
}

func validateStateEntry(st StateEntry) error {
	if strings.TrimSpace(st.ProducerID) == "" {
		return &Error{Code: CodeInvalid, Op: "state_contract.entry", Err: errors.New("producer_id is required")}
	}
	if !isValidStateKind(st.Kind) {
		return &Error{Code: CodeInvalid, Op: "state_contract.entry", Err: fmt.Errorf("invalid state kind %q", st.Kind)}
	}
	if err := st.Retention.Validate(); err != nil {
		return err
	}
	if !isValidCoordinateSystem(st.CoordinateSystem) {
		return &Error{Code: CodeInvalid, Op: "state_contract.entry", Err: fmt.Errorf("invalid coordinate system %q", st.CoordinateSystem)}
	}
	if err := st.Recoverability.Validate(); err != nil {
		return err
	}
	if st.Retention.Kind == RetentionFixedCarry && st.Recoverability.Class == RecoverAnyPrefix {
		return &Error{
			Code: CodeInvalid,
			Op:   "state_contract.entry",
			Err:  fmt.Errorf("producer %q with fixed_carry retention cannot use any_prefix recoverability", st.ProducerID),
		}
	}
	for _, consumer := range st.Consumers {
		if strings.TrimSpace(consumer) == "" {
			return &Error{Code: CodeInvalid, Op: "state_contract.entry", Err: fmt.Errorf("producer %q has empty consumer id", st.ProducerID)}
		}
	}
	return nil
}

func mergeStateKind(a, b StateKind, mergedRetention RetentionBound) (StateKind, error) {
	if a == b {
		return a, nil
	}
	isKVFamily := func(k StateKind) bool {
		return k == StateKindKVHistory || k == StateKindSlidingWindowKV || k == StateKindBlockHistory
	}
	if isKVFamily(a) && isKVFamily(b) {
		if mergedRetention.Kind == RetentionFullPrefix || a == StateKindKVHistory || b == StateKindKVHistory {
			return StateKindKVHistory, nil
		}
		if a == StateKindBlockHistory || b == StateKindBlockHistory {
			return StateKindBlockHistory, nil
		}
		return StateKindSlidingWindowKV, nil
	}
	return "", &Error{
		Code: CodeConflict,
		Op:   "state_contract.merge",
		Err:  fmt.Errorf("incompatible state kinds %q and %q for shared producer", a, b),
	}
}

func intersectRecoverability(a, b RecoverabilitySpec) RecoverabilitySpec {
	a = a.canonical()
	b = b.canonical()
	if a.Class == RecoverAnyPrefix {
		return b
	}
	if b.Class == RecoverAnyPrefix {
		return a
	}
	if a.Class == RecoverBlockBoundary && b.Class == RecoverBlockBoundary {
		return RecoverabilitySpec{
			Class:     RecoverBlockBoundary,
			BlockSize: lcmInt(a.BlockSize, b.BlockSize),
		}
	}
	if a.Class == RecoverSnapshotOnly && b.Class == RecoverSnapshotOnly {
		var out []int
		for _, p := range a.SnapshotPositions {
			if slices.Contains(b.SnapshotPositions, p) {
				out = append(out, p)
			}
		}
		return RecoverabilitySpec{
			Class:             RecoverSnapshotOnly,
			SnapshotPositions: out,
		}
	}
	snap, block := a, b
	if b.Class == RecoverSnapshotOnly {
		snap, block = b, a
	}
	var out []int
	for _, p := range snap.SnapshotPositions {
		if block.BlockSize > 0 && p%block.BlockSize == 0 {
			out = append(out, p)
		}
	}
	return RecoverabilitySpec{
		Class:             RecoverSnapshotOnly,
		SnapshotPositions: out,
	}
}

func gcdInt(a, b int) int {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

func lcmInt(a, b int) int {
	if a <= 0 || b <= 0 {
		return 0
	}
	return (a / gcdInt(a, b)) * b
}

func isValidStateKind(k StateKind) bool {
	switch k {
	case StateKindKVHistory,
		StateKindSlidingWindowKV,
		StateKindRecurrentCarry,
		StateKindSummaryAccumulator,
		StateKindConvRing,
		StateKindRawProjection,
		StateKindBlockHistory:
		return true
	default:
		return false
	}
}

func isValidRetentionKind(k RetentionKind) bool {
	switch k {
	case RetentionNewestOnly,
		RetentionWindow,
		RetentionFullPrefix,
		RetentionFixedCarry:
		return true
	default:
		return false
	}
}

func isValidCoordinateSystem(c CoordinateSystem) bool {
	switch c {
	case CoordAbsolutePosition,
		CoordRelativeWindow,
		CoordBlockLocal,
		CoordStepInvariant:
		return true
	default:
		return false
	}
}

func isValidRecoverabilityClass(c RecoverabilityClass) bool {
	switch c {
	case RecoverAnyPrefix,
		RecoverSnapshotOnly,
		RecoverBlockBoundary:
		return true
	default:
		return false
	}
}
