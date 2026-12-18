package modeldescriptor

import (
	"fmt"
	"sort"
	"strings"
)

type CoordSystem string

const (
	CoordSystemTokenPosition CoordSystem = "token_position"
	CoordSystemWindowOffset  CoordSystem = "window_offset"
	CoordSystemRecurrentStep CoordSystem = "recurrent_step"
	CoordSystemBlockIndex    CoordSystem = "block_index"
)

type RetentionKind string

const (
	RetentionNewestOnly RetentionKind = "newest_only"
	RetentionWindow     RetentionKind = "window"
	RetentionFullPrefix RetentionKind = "full_prefix"
)

type RecoverabilityKind string

const (
	RecoverabilityCompleteHistory     RecoverabilityKind = "complete_history"
	RecoverabilitySnapshotOnly        RecoverabilityKind = "snapshot_only"
	RecoverabilityClosedBlockBoundary RecoverabilityKind = "closed_block_boundary"
)

type RetentionSpec struct {
	Kind       RetentionKind `json:"kind"`
	WindowSize int           `json:"window_size,omitempty"`
}

type StateConsumerDemand struct {
	ConsumerID string        `json:"consumer_id"`
	Retention  RetentionKind `json:"retention"`
	WindowSize int           `json:"window_size,omitempty"`
}

type StateContract struct {
	ProducerID         string                `json:"producer_id"`
	Kind               string                `json:"kind,omitempty"`
	CoordSystem        CoordSystem           `json:"coord_system"`
	Consumers          []StateConsumerDemand `json:"consumers"`
	EffectiveRetention RetentionSpec         `json:"effective_retention"`
	RecoverabilityKind RecoverabilityKind    `json:"recoverability_kind"`
}

func validCoordSystem(c CoordSystem) bool {
	switch c {
	case CoordSystemTokenPosition, CoordSystemWindowOffset, CoordSystemRecurrentStep, CoordSystemBlockIndex:
		return true
	default:
		return false
	}
}

func validRecoverabilityKind(r RecoverabilityKind) bool {
	switch r {
	case RecoverabilityCompleteHistory, RecoverabilitySnapshotOnly, RecoverabilityClosedBlockBoundary:
		return true
	default:
		return false
	}
}

func validateConsumerDemand(c StateConsumerDemand) error {
	if strings.TrimSpace(c.ConsumerID) == "" {
		return fmt.Errorf("%w: empty consumer_id", ErrMismatch)
	}
	switch c.Retention {
	case RetentionNewestOnly, RetentionFullPrefix:
		if c.WindowSize != 0 {
			return fmt.Errorf("%w: consumer %q has non-zero window_size %d for %s", ErrMismatch, c.ConsumerID, c.WindowSize, c.Retention)
		}
	case RetentionWindow:
		if c.WindowSize <= 0 {
			return fmt.Errorf("%w: consumer %q requires positive window_size, got %d", ErrMismatch, c.ConsumerID, c.WindowSize)
		}
	default:
		return fmt.Errorf("%w: consumer %q has unknown retention %q", ErrMismatch, c.ConsumerID, c.Retention)
	}
	return nil
}

func DeriveEffectiveRetention(consumers []StateConsumerDemand) (RetentionSpec, error) {
	if len(consumers) == 0 {
		return RetentionSpec{}, fmt.Errorf("%w: state contract requires at least one consumer demand", ErrMismatch)
	}
	eff := RetentionSpec{Kind: RetentionNewestOnly}
	for _, c := range consumers {
		if err := validateConsumerDemand(c); err != nil {
			return RetentionSpec{}, err
		}
		switch c.Retention {
		case RetentionFullPrefix:
			eff = RetentionSpec{Kind: RetentionFullPrefix}
		case RetentionWindow:
			if eff.Kind != RetentionFullPrefix {
				if eff.Kind != RetentionWindow || c.WindowSize > eff.WindowSize {
					eff = RetentionSpec{Kind: RetentionWindow, WindowSize: c.WindowSize}
				}
			}
		case RetentionNewestOnly:
		}
	}
	return eff, nil
}

func NormalizeStateContracts(contracts []StateContract) ([]StateContract, error) {
	if len(contracts) == 0 {
		return nil, nil
	}
	byProducer := make(map[string]StateContract, len(contracts))
	for _, raw := range contracts {
		pid := strings.TrimSpace(raw.ProducerID)
		if pid == "" {
			return nil, fmt.Errorf("%w: empty producer_id", ErrMismatch)
		}
		if !validCoordSystem(raw.CoordSystem) {
			return nil, fmt.Errorf("%w: producer %q has invalid coord_system %q", ErrMismatch, pid, raw.CoordSystem)
		}
		if !validRecoverabilityKind(raw.RecoverabilityKind) {
			return nil, fmt.Errorf("%w: producer %q has invalid recoverability_kind %q", ErrMismatch, pid, raw.RecoverabilityKind)
		}
		eff, err := DeriveEffectiveRetention(raw.Consumers)
		if err != nil {
			return nil, fmt.Errorf("%w: producer %q: %v", ErrMismatch, pid, err)
		}
		if raw.EffectiveRetention.Kind != "" && raw.EffectiveRetention != eff {
			return nil, fmt.Errorf("%w: producer %q effective_retention %+v does not match derived union %+v", ErrMismatch, pid, raw.EffectiveRetention, eff)
		}
		if prev, exists := byProducer[pid]; exists {
			if prev.CoordSystem != raw.CoordSystem {
				return nil, fmt.Errorf("%w: duplicate producer_id %q with incompatible coord_system %q vs %q", ErrMismatch, pid, prev.CoordSystem, raw.CoordSystem)
			}
			if prev.RecoverabilityKind != raw.RecoverabilityKind {
				return nil, fmt.Errorf("%w: duplicate producer_id %q with incompatible recoverability_kind %q vs %q", ErrMismatch, pid, prev.RecoverabilityKind, raw.RecoverabilityKind)
			}
			if prev.Kind != "" && raw.Kind != "" && prev.Kind != raw.Kind {
				return nil, fmt.Errorf("%w: duplicate producer_id %q with incompatible kind %q vs %q", ErrMismatch, pid, prev.Kind, raw.Kind)
			}
			merged := prev
			if merged.Kind == "" {
				merged.Kind = raw.Kind
			}
			merged.Consumers = append(append([]StateConsumerDemand(nil), prev.Consumers...), raw.Consumers...)
			byProducer[pid] = merged
			continue
		}
		cp := raw
		cp.ProducerID = pid
		cp.Consumers = append([]StateConsumerDemand(nil), raw.Consumers...)
		byProducer[pid] = cp
	}

	out := make([]StateContract, 0, len(byProducer))
	for _, sc := range byProducer {
		sort.Slice(sc.Consumers, func(i, j int) bool {
			if sc.Consumers[i].ConsumerID != sc.Consumers[j].ConsumerID {
				return sc.Consumers[i].ConsumerID < sc.Consumers[j].ConsumerID
			}
			if sc.Consumers[i].Retention != sc.Consumers[j].Retention {
				return sc.Consumers[i].Retention < sc.Consumers[j].Retention
			}
			return sc.Consumers[i].WindowSize < sc.Consumers[j].WindowSize
		})
		dedup := sc.Consumers[:0]
		for _, c := range sc.Consumers {
			if len(dedup) > 0 && dedup[len(dedup)-1] == c {
				continue
			}
			dedup = append(dedup, c)
		}
		sc.Consumers = dedup
		eff, err := DeriveEffectiveRetention(sc.Consumers)
		if err != nil {
			return nil, err
		}
		sc.EffectiveRetention = eff
		out = append(out, sc)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].ProducerID < out[j].ProducerID
	})
	return out, nil
}
