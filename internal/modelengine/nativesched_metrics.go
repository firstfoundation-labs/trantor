package modelengine

import (
	"strings"

	"firstfoundation.si/trantor/internal/model"
	"firstfoundation.si/trantor/internal/modelperfobs"
)

// WorkerCouplingStats returns telemetry for this scheduler's worker coupler.
func (s *NativeScheduler) WorkerCouplingStats() WorkerCouplingStats {
	coupler := s.WorkerCoupler()
	if coupler == nil {
		return WorkerCouplingStats{}
	}
	return coupler.Stats()
}

// WriteWorkerCouplingMetrics renders Prometheus-format metrics for the worker coupler.
func (s *NativeScheduler) WriteWorkerCouplingMetrics(b *strings.Builder) {
	coupler := s.WorkerCoupler()
	if coupler != nil {
		coupler.WriteMetrics(b)
	}
}

// Qwen35MetalStateIdentityReceipts returns independent copies captured after
// fresh P32 prefills and before any scheduler preemption.
func (s *NativeScheduler) Qwen35MetalStateIdentityReceipts() []model.Qwen35MetalStateIdentityReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]model.Qwen35MetalStateIdentityReceipt, len(s.qwenStateReceipts))
	for i, receipt := range s.qwenStateReceipts {
		out[i] = receipt
		out[i].States = append([]model.Qwen35MetalStateDigest(nil), receipt.States...)
	}
	return out
}

// MaxObservedRunning reports the peak running-set size the loop reached — the witness
// that a maxRunning cap actually gated admission (peak == cap), or that an uncapped
// scheduler co-batched every lane (peak == #admitted). Safe to read after draining.
func (s *NativeScheduler) MaxObservedRunning() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.maxObservedRunning
}

// ActiveLanes reports the live lane population: non-terminal lanes across the
// WAITING, RUNNING, and preempted sets. The P/D gateway router reads it as the
// peer load counter behind fewest-active-lanes selection; zero means no work
// is queued or running on this scheduler.
func (s *NativeScheduler) ActiveLanes() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, ln := range s.lanes {
		if !ln.terminal {
			n++
		}
	}
	for _, ln := range s.waiting {
		if !ln.terminal {
			n++
		}
	}
	for _, ln := range s.preempted {
		if !ln.terminal {
			n++
		}
	}
	return n
}

// MaxObservedKVBlocks reports the peak live paged-KV block estimate observed
// before pressure enforcement. It proves the ON arm crossed its configured
// budget rather than merely carrying a nonzero swap counter.
func (s *NativeScheduler) MaxObservedKVBlocks() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.maxObservedKVBlocks
}

// SharedWorkReceipt reports model work that actually crossed a shared BatchSession
// panel. Running-set size alone is admission evidence; nonzero Panels and MACs are
// the execution receipt that one set of weights served at least two live lanes.
type SharedWorkReceipt struct {
	Steps  uint64
	Panels uint64
	MACs   uint64
}

// CachePhaseLatencyReceipt reports trantor-native KV-bearing prefill/decode latency
// with a bounded pipeline-phase label and a reconciling unlabeled total.
func (s *NativeScheduler) CachePhaseLatencyReceipt() modelperfobs.CachePhaseLatencyReceipt {
	return s.cachePhaseLatency.Receipt()
}

func (s *NativeScheduler) SharedWorkReceipt() SharedWorkReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return SharedWorkReceipt{
		Steps:  s.sharedBatchSteps,
		Panels: s.sharedPanels,
		MACs:   s.sharedMACs,
	}
}

// SpecAdmissionPadReceipt reports pad_spec_decode admission activity: how many
// promotions reserved placeholder draft slots and how many slots were reserved
// in total. All-zero means no padded admission ever ran.
type SpecAdmissionPadReceipt struct {
	Pads  uint64
	Slots uint64
}

func (s *NativeScheduler) SpecAdmissionPadReceipt() SpecAdmissionPadReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return SpecAdmissionPadReceipt{Pads: s.specAdmissionPads, Slots: s.specAdmissionPadSlots}
}

// DrainDonationReceipt is the execution witness for await-caller donation. Each
// iteration represents native scheduler work executed by a blocked Complete caller,
// not by a substitute engine or runtime.
type DrainDonationReceipt struct {
	Iterations uint64
}

func (s *NativeScheduler) DrainDonationReceipt() DrainDonationReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return DrainDonationReceipt{Iterations: s.donatedIterations}
}

// NativeSchedulerMetrics is the counter snapshot the gateway serves on its
// existing metrics endpoint (SGLang scheduler /metrics exposure, #43942). It
// adds no HTTP server; the gateway renders these three numbers.
type NativeSchedulerMetrics struct {
	Waiting    int // lanes admitted but not yet running
	Running    int // lanes in the running set
	QueueDepth int // waiting plus preempted lanes
}

// MetricsSnapshot returns the current queue and run counts under one lock so
// the three numbers are mutually consistent and a scrape never blocks decode
// longer than that critical section.
func (s *NativeScheduler) MetricsSnapshot() NativeSchedulerMetrics {
	s.mu.Lock()
	defer s.mu.Unlock()
	return NativeSchedulerMetrics{
		Waiting:    len(s.waiting),
		Running:    len(s.lanes),
		QueueDepth: len(s.waiting) + len(s.preempted),
	}
}

func (s *NativeScheduler) stepLatencySnapshot() LatencyHistogramSnapshot {
	if s == nil || s.stepLatencyHist == nil {
		return LatencyHistogramSnapshot{}
	}
	return s.stepLatencyHist.Collect()
}

func (s *NativeScheduler) inferStatsSnapshot() []ModelInferStatsSnapshot {
	if s == nil || s.inferStats == nil {
		return nil
	}
	return s.inferStats.Snapshot()
}
