package phasetime

import (
	"context"
	"io"
	"sync"
	"time"
)

const (
	EnginePhaseAdmissionWait = "admission_wait"

	EngineKindDecodeStep   = "decode_step"
	EngineKindPrefillChunk = "prefill_chunk"
	EngineKindCohort       = "cohort"
	EngineKindPhase        = "phase"
)

type EngineRequestPhaseObservation struct {
	DurationNS int64  `json:"duration_ns"`
	Count      uint64 `json:"count"`
}

type EngineRequestPhaseObservations struct {
	Prefill *EngineRequestPhaseObservation `json:"prefill,omitempty"`
	Decode  *EngineRequestPhaseObservation `json:"decode,omitempty"`
}

type EngineSnapshot interface {
	Compact() string
}

type EngineStepBridge interface {
	ObservePhase(phase string, d time.Duration)
	WritePrometheus(w io.Writer)
	Snapshot(recent int, kind string) EngineSnapshot
	WithRequestObservation(ctx context.Context, requestID, loadID string) context.Context
	RequestPhaseObservationsFromContext(ctx context.Context) EngineRequestPhaseObservations
	RequestPhaseEndFromContext(ctx context.Context) (time.Time, bool)
	SetStepObserver(fn func(path string, lanes int, d time.Duration))
}

var (
	engineBridgeMu sync.RWMutex
	engineBridge   EngineStepBridge
)

func RegisterEngineStepBridge(b EngineStepBridge) {
	engineBridgeMu.Lock()
	engineBridge = b
	engineBridgeMu.Unlock()
}

func currentEngineBridge() EngineStepBridge {
	engineBridgeMu.RLock()
	b := engineBridge
	engineBridgeMu.RUnlock()
	return b
}

func ObserveEnginePhase(phase string, d time.Duration) {
	if b := currentEngineBridge(); b != nil {
		b.ObservePhase(phase, d)
	}
}

func WriteEnginePrometheus(w io.Writer) {
	if b := currentEngineBridge(); b != nil {
		b.WritePrometheus(w)
	}
}

func EngineSnapshotFor(recent int, kind string) EngineSnapshot {
	if b := currentEngineBridge(); b != nil {
		return b.Snapshot(recent, kind)
	}
	return emptyEngineSnapshot{}
}

type emptyEngineSnapshot struct{}

func (emptyEngineSnapshot) Compact() string { return "" }

func WithEngineRequestObservation(ctx context.Context, requestID, loadID string) context.Context {
	if b := currentEngineBridge(); b != nil {
		return b.WithRequestObservation(ctx, requestID, loadID)
	}
	return ctx
}

func EngineRequestPhaseObservationsFromContext(ctx context.Context) EngineRequestPhaseObservations {
	if b := currentEngineBridge(); b != nil {
		return b.RequestPhaseObservationsFromContext(ctx)
	}
	return EngineRequestPhaseObservations{}
}

func EngineRequestPhaseEndFromContext(ctx context.Context) (time.Time, bool) {
	if b := currentEngineBridge(); b != nil {
		return b.RequestPhaseEndFromContext(ctx)
	}
	return time.Time{}, false
}

func SetEngineStepObserver(fn func(path string, lanes int, d time.Duration)) {
	if b := currentEngineBridge(); b != nil {
		b.SetStepObserver(fn)
	}
}
